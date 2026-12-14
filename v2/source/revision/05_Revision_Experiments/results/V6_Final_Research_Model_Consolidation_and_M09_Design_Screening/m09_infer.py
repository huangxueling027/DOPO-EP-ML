"""Score the frozen M09-A library under one signed, no-measured-base formulation."""
from collections import Counter
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FINAL = HERE.with_name("V6_Final_Research_Model_Reliability_and_Interpretation")
LB = HERE.with_name("V6_M07_M09_Literature_Benchmark_And_Final_Screening_Preparation")
SCENARIO = "TPD_E51_DDM_4_1_3wt_Additive_NoMeasuredBase"
LOCK = "M09B_Prediction_Lock.json"
SEAL = "M09B_Prediction_Seal.json"
CHECKPOINT = "M09B_Inference_Checkpoint.sqlite3"
FORM = "M09B_Final_Formulation_And_Condition_Contract.csv"
ELIG = "M09B_Prediction_Eligibility.csv"
PRED = "M09B_Research_Model_Predictions.csv"
SUPPORT = "M09B_AD_And_Interval_Registry.csv"
DDM = "Nc1ccc(Cc2ccc(N)cc2)cc1"
MATERIAL = dict(curing_mass_per_100_resin=25., cure_isothermal_dwell_h=5., resin_class="DGEBA")
ROUTES = dict(LOI="Direct", PHRR="Full_Fallback", THR="Full_Fallback", UL94_V0="Pred-A",
              Tg="Direct", TS_MPa="Full_Fallback")
CONES = {"PHRR", "THR"}
F02_MODIFIED = "Modified_No_Measured_Fallback"
PRED_FIELDS = (
    "Prediction_ID", "Structure_ID", "Candidate_ID", "Scenario_ID", "Role", "Task", "Flux_kW_m2",
    "Model_ID", "Model_SHA256", "Protocol_ID", "Resolver_SHA256", "Payload_SHA256", "Conditions_JSON",
    "Runtime_Status", "Actual_Route", "Baseline_Tier", "Prediction", "Probability_Positive", "Threshold",
    "Components_JSON", "Component_Weights_JSON", "Lower", "Upper", "AD_Status", "Runtime_Reason",
)


def need(test, message):
    if not test:
        raise ValueError(message)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def hash_value(value):
    return hashlib.sha256(encoded(value).encode("utf-8")).hexdigest()


def digest(path):
    need(path.resolve().is_relative_to(ROOT) and path.is_file(), f"Missing or out-of-scope file: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    csv.field_size_limit(10_000_000)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(name, value):
    path = HERE / name
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(name, rows, fields=()):
    columns = list(dict.fromkeys((*fields, *(key for row in rows for key in row))))
    path = HERE / name
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def recipe(smiles, conditions):
    return dict(material_role="Modified", loading_wt_pct=3.0, preparation="additive",
                curing_class="aromatic_diamine", cure_temp_c=150., conditions=conditions,
                main=dict(state="Present", smiles=smiles, share=1.),
                co=dict(state="Absent", smiles=None, share=0.),
                curing=dict(state="Present", smiles=DDM))


def interval_trace(task, route, prediction, ref, ul94):
    if task == "UL94_V0":
        return dict(Lower=None, Upper=None, Interval_Cohort="Pred-A",
                    Interval_Status="Calibrated_Probability_Only",
                    Interval_Reason="F02 publishes no per-sample UL94 probability interval.",
                    Interval_Calibration_Group_B=ul94.get("Calibration_Group_B"),
                    UL94_Calibration_Evidence_JSON=encoded({k: ul94.get(k) for k in
                        ("Threshold", "Historical_Brier", "Historical_ECE_M06_10bin",
                         "Calibration_Contract", "Calibration_Components", "Calibration_Component_SHA256s")}))
    groups = int(ref.get("Calibration_Group_B") or 0)
    has_width = (ref.get("Cohort") == F02_MODIFIED and ref.get("Actual_External_Route") == route
                 and ref.get("Interval_Status") == "Empirical_Only" and ref.get("Half_Width") and groups >= 8)
    width = float(ref["Half_Width"]) if has_width else None
    if width is not None:
        need(math.isfinite(width) and width > 0, "Invalid signed F02 interval width")
    return dict(Lower=prediction - width if width is not None else None,
                Upper=prediction + width if width is not None else None, Half_Width=width,
                Interval_Cohort=F02_MODIFIED, Interval_Calibration_Group_B=groups if ref else None,
                Interval_Status="Published_Empirical_Width" if has_width else "Missing_Evidence",
                Interval_Reason=ref.get("Reason") or ("Same-model modified no-measured-base F02 cohort or actual-route width is absent"
                                                    if not has_width else "Frozen F02 empirical only"))


def joint_structural_support(components):
    """Role conjunction alongside the unchanged F03 component-level domain rule."""
    active = [row for row in components if row["Weight"] > 0]
    if not active or any(row["Reference_Groups"] < 5 for row in active):
        return "Joint_Reference_Insufficient"
    states = [item for row in active for item in json.loads(row["Role_Support_JSON"]).values()]
    for item in states:
        if item["State"] == "Absent" and item["State_Groups"]:
            continue
        if (item["State"] != "Present" or item["Smax"] is None or item["Training_Q10"] is None
                or item["Scaffold_Seen"] is None):
            return "Joint_Evidence_Incomplete"
    if any(item["State"] == "Present" and
           (item["Smax"] < item["Training_Q10"] - 1e-12 or not item["Scaffold_Seen"]) for item in states):
        return "Joint_Scaffold_Or_Similarity_Warning"
    return "Joint_Supported"


class Checkpoint:
    """Persist each signed gateway result before empirical support is evaluated."""
    def __init__(self, path, signature):
        self.path, self.signature = path, signature

    def __enter__(self):
        self.db = sqlite3.connect(self.path, timeout=60)
        try:
            with self.db:
                self.db.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, signature TEXT NOT NULL)")
                self.db.execute("CREATE TABLE IF NOT EXISTS events (key TEXT PRIMARY KEY, result TEXT NOT NULL)")
                self.db.execute("INSERT OR IGNORE INTO metadata VALUES (1, ?)", (self.signature,))
                stored = self.db.execute("SELECT signature FROM metadata WHERE id=1").fetchone()[0]
                need(stored == self.signature, "M09-B checkpoint lock signature differs")
        except BaseException:
            self.db.close()
            raise
        return self

    def __exit__(self, *exc):
        self.db.close()

    def once(self, key, evaluate):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            saved = self.db.execute("SELECT result FROM events WHERE key=?", (key,)).fetchone()
            if saved is not None:
                return json.loads(saved[0])
            result = evaluate()
            self.db.execute("INSERT INTO events VALUES (?, ?)", (key, encoded(result)))
            return result


def conditions_contract():
    fp = LB / "LB02_Experimental_Formulation_Registry.csv"
    cp = LB / "LB02_Experimental_Condition_Registry.csv"
    formulation = {r["Specimen_ID"]: r for r in read_csv(fp)}
    ep = {(r["Specimen_ID"], r["Task"]): r for r in read_csv(cp)}
    chosen, first = formulation["LIT01-F02"], formulation["LIT02-F01"]
    for row, weights in ((chosen, (77.6, 19.4, 3)), (first, (75.2, 18.8, 6))):
        need(row["Evidence_Status"] == "Confirmed_Compliant" and
             [float(row[f"Original_{col}_wt_pct"]) for col in ("EP", "DDM", "FR")] == list(weights) and
             math.isclose(weights[0] / weights[1], 4.) and math.isclose(sum(weights), 100.) and
             json.loads(row["Cure_Stages_C_h_JSON"]) == [[100, 2], [150, 3]] and
             json.loads(row["Material_Evidence_JSON"]) == MATERIAL and
             "DGEBA" in row["Resin"] and json.loads(row["Payload_Core_JSON"])["curing"]["smiles"] == DDM,
             "Accepted source does not support the E-51/DDM common formulation")
    contract, scenarios = [], []
    for source, id_, state in ((chosen, SCENARIO, "Selected"), (first, "CTD_E51_DDM_4_1_6wt_Checked", "Audited_Alternative")):
        for task in ROUTES:
            row = ep[source["Specimen_ID"], task]
            method = json.loads(row["Endpoint_Evidence_JSON"])
            details = json.loads(row["Condition_Details_JSON"])
            measured = json.loads(row["Conditions_JSON"])
            for flux in (35, 50) if task in CONES else ("",):
                settings = dict(measured, flux_kW_m2=flux) if flux != "" else measured
                reason = ("Source-backed technique and recorded parameters transferred to one common virtual recipe."
                          if flux != 50 else "Prospective engineering flux sensitivity at source-backed 3.2 mm on TPD. No 50-kW/m² measurement is used.")
                if state != "Selected":
                    reason = "CTD recipe reviewed. Its reported DSC Tg cannot establish a DMA Tg common test."
                need(state != "Selected" or row["Evidence_Status"] == "Confirmed_Compliant", f"Unverified {task} condition")
                gap = {"Tg": "DMA tan delta peak verified for TPD. Frequency, ramp, mode and specimen dimensions unavailable.",
                       "TS_MPa": "TPD tensile rate and dimensions verified. Tensile standard unavailable.",
                       "PHRR": "Cone backing unavailable.", "THR": "Cone backing unavailable."}.get(task, "")
                contract.append(dict(Scenario_ID=id_, Selection_Status=state, Role="Additive", Task=task,
                    Flux_kW_m2=flux, Thickness_mm=settings.get("thickness_mm",
                        (details.get("dimensions_mm") or ["", "", ""])[-1] if task == "TS_MPa" else ""),
                    Formulation_Anchor=source["Specimen_ID"], DOI=source["DOI"], Resin=source["Resin"],
                    Curing_Agent=source["Hardener"], EP_DDM_Mass_Ratio="4:1", EP_wt_pct=source["Original_EP_wt_pct"],
                    DDM_wt_pct=source["Original_DDM_wt_pct"], FR_wt_pct=source["Original_FR_wt_pct"],
                    Loading_Denominator="Total formulation", Mixing_Evidence=source["Preparation_Evidence"],
                    Cure_Stages_C_h_JSON=source["Cure_Stages_C_h_JSON"], Cure_Temp_Max_C=150,
                    Formulation_Locator=f"{fp.name} [{source['Specimen_ID']}] | {source['Formulation_Evidence']}",
                    Test_Method=method["method"] if state == "Selected" or task != "Tg" else "DSC reported",
                    Test_Standard=details.get("standard"), Original_Test_Conditions_JSON=encoded(measured),
                    Screen_Conditions_JSON=encoded(settings) if state == "Selected" else "",
                    Test_Condition_Details_JSON=encoded(details), Test_Source=f"{cp.name} [{source['Specimen_ID']}/{task}] | {row['Condition_Locator']}",
                    Model_Route=ROUTES[task] if state == "Selected" else "", Baseline_Tier="Unavailable",
                    Statistical_Use="Exploratory modeled condition" if state == "Selected" else "Reviewed only",
                    Audit_Status=row["Evidence_Status"], Scientific_Limit=gap if state == "Selected" else row["Admission_Reason"],
                    Reason=reason))
                if state == "Selected":
                    endpoint = {"method": "DMA", "evidence_id": method["evidence_id"]} if task == "Tg" else None
                    scenarios.append(dict(Task=task, Flux_kW_m2=flux, Conditions=settings, Endpoint=endpoint,
                                          Test_Standard=details.get("standard") or "", Test_Details=details))
    history_files = []
    for f in (35, 50):
        path = ROOT / f"results/06_ReverseDesign/FINAL_fixed/combined_flux{f}/candidate_formulation_condition_audit.csv"
        history_files.append(path)
        historical = [r for r in read_csv(path) if r["Preparation_Method"] == "DOPO-based (additive)"]
        keys = ("condition_source", "loadings_wt_percent", "Curing_Agent", "Cure_Temp_Max",
                "LOI_Thickness_mm", "UL94_Thickness_mm", "Cone_Thickness_mm", "cone_fluxes_kW_m2")
        history = Counter(tuple(r[key] for key in keys) for r in historical)
        need(history, "Archived V5 additive endpoint scenario evidence unavailable")
        for values, count in sorted(history.items()):
            cond = dict(zip(keys, values, strict=True))
            contract.append(dict(Scenario_ID="V5_Historical_Ordinary_Additive", Role="Additive",
                Selection_Status="Historical_Comparator_Conditions_Only", Task="Historical_Grid", Flux_kW_m2=f,
                Thickness_mm=cond["Cone_Thickness_mm"], Curing_Agent=cond["Curing_Agent"],
                Cure_Temp_Max_C=cond["Cure_Temp_Max"], Original_Test_Conditions_JSON=encoded(cond),
                Historical_Candidates=count, Audit_Status="Confirmed_Compliant",
                Formulation_Locator=path.relative_to(ROOT).as_posix(),
                Reason="Historical data-conditioned recipe differs from published TPD. Full cure schedule and DMA/TS methods not established from this grid."))
    for role in ("Reactive", "Ionic"):
        contract.append(dict(Scenario_ID=role + "_Requires_Independent_Contract", Role=role, Task="All",
                        Selection_Status="Blocked", Audit_Status="Missing_Evidence",
                        Reason="Separate resin participation, validated reaction-equivalent or full-salt recipe, test conditions and signed raw route required."))
    return contract, scenarios, [fp, cp, *history_files]


def model_rows(pins, runtime):
    f01 = {row["Task"]: row for row in read_csv(pins.pin(FINAL / "F01_Final_12_Task_Model_Identity_Registry.csv"))}
    r01 = {row["Task"]: row for row in read_csv(HERE / "R01_Final_12_Research_Model_Registry.csv")}
    need(len(f01) == len(r01) == 12, "Final model release roster differs")
    models = {}
    for task in ROUTES:
        row, signed, p549 = r01[task], f01[task], runtime.model.loc[task]
        need((row["Model_ID"], row["Model_SHA256"], row["Protocol_ID"]) ==
             (signed["Research_Deployment_ID"], signed["Research_Deployment_SHA256"], signed["Historical_Research_Protocol_ID"]) ==
             (p549.Research_Deployment_ID, p549.Research_Deployment_SHA256, p549.Historical_Research_Protocol_ID),
             f"R01/F01/P549 model identity mismatch for {task}")
        need(row["Resolver"] == signed["Bound_Resolver"] and row["Resolver_SHA256"] == signed["Bound_Resolver_SHA256"],
             f"Native resolver identity mismatch for {task}")
        pins.pin(ROOT / row["Resolver"], row["Resolver_SHA256"])
        pins.pin(ROOT / row["Bundle"], row["Model_SHA256"])
        models[task] = {k: row[k] for k in ("Model_ID", "Model_SHA256", "Protocol_ID", "Resolver",
                                            "Resolver_SHA256", "Bundle", "Raw_And_Selected_Ordered_Feature_Contract_JSON")}
    return models


def candidate_disposition(row):
    from rdkit import Chem

    smiles, role = row["Canonical_SMILES"], row["Material_Role"]
    if role != "Additive":
        return "Blocked_Material_Role", f"{role} lacks a separate legal formulation, reaction-equivalent or salt route contract"
    if row.get("Admission_Identity_Status", "Confirmed_Compliant") != "Confirmed_Compliant":
        return "Blocked_Structure", "M09-A did not confirm candidate identity and DOPO-core validity"
    if row["Ordinary_Additive_Pathway"] != "Eligible_For_Formulation_Review":
        return "Blocked_Material_Role", row.get("Admission_Reason", "") or "Frozen M09-A additive gate did not admit this candidate"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "Blocked_Structure", "RDKit sanitization rejected full graph"
    if (len(Chem.GetMolFrags(mol)) != 1 or
            any(a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in mol.GetAtoms())):
        return "Blocked_Structure", "Ordinary additive common recipe requires a single neutral, nonradical molecule"
    return "Passed_Preflight", ""


def entries_for(candidates, scenarios, models):
    rows = []
    for candidate in candidates:
        status, reason = candidate_disposition(candidate)
        for scenario in scenarios:
            task, flux = scenario["Task"], scenario["Flux_kW_m2"]
            payload = recipe(candidate["Canonical_SMILES"], scenario["Conditions"]) if status == "Passed_Preflight" else None
            key = [candidate["Structure_ID"], SCENARIO, task, flux]
            data = {name: candidate[name] for name in ("Structure_ID", "Candidate_ID")}
            offered = dict(Payload=payload, Comparator=None, Endpoint_Evidence=scenario["Endpoint"],
                           Material_Evidence=MATERIAL if payload is not None else None)
            rows.append(dict(**data, Scenario_ID=SCENARIO, Task=task, Flux_kW_m2=flux,
                   Role=candidate["Material_Role"], Prediction_ID=hash_value(key),
                   **{k: models[task][k] for k in ("Model_ID", "Model_SHA256", "Protocol_ID", "Resolver_SHA256")},
                   Native_Route=ROUTES[task], Preflight_Status=status, Preflight_Reason=reason,
                   Role_Evidence=candidate.get("Role_Evidence", ""),
                   Payload_SHA256=hash_value(offered) if payload is not None else "",
                   Conditions_JSON=encoded(scenario["Conditions"]), Test_Standard=scenario["Test_Standard"],
                   **offered))
    return rows


def gateway(runtime, row):
    task, payload, endpoint = row["Task"], row["Payload"], row["Endpoint_Evidence"]
    blocked = ("disconnected", "molecule", "smiles", "descriptor", "invalid planned", "nonfinite",
               "requires an evidence-backed", "out-of-contract", "outside physical", "outside the",
               "invalid main", "invalid co ", "invalid curing", "out of scope")
    try:
        if task == "UL94_V0":
            from unittest.mock import patch
            import joblib
            with patch.object(joblib, "load", runtime.ul94_load):
                result = runtime.p1.predict_raw(task, "Pred-A", payload)[0]
        elif task in {"LOI", "Tg"}:
            result = runtime.b1.predict_raw(task, payload, comparator=None, endpoint_evidence=endpoint)
        else:
            result = runtime.b2.predict_raw(task, payload, comparator=None, material_evidence=row["Material_Evidence"])
    except ValueError as exc:
        message = str(exc)
        if not any(reason in message.lower() for reason in blocked):
            raise
        return dict(Runtime_Status="Rejected_By_Frozen_Gateway", Runtime_Reason=message)
    need(result["Model_ID"] == row["Model_ID"], f"Live model identity mismatch: {task}")
    actual = result.get("Route") or result.get("Scenario")
    need(actual == row["Native_Route"], f"Live route differs from locked route: {task}/{actual}")
    if task != "UL94_V0":
        need((result["Model_SHA256"], result["Protocol_ID"], result["Baseline_Tier"]) ==
             (row["Model_SHA256"], row["Protocol_ID"], "Unavailable"), f"Unexpected live identity/baseline: {task}")
    point = float(result["Prediction"])
    need(math.isfinite(point), f"Nonfinite frozen prediction: {task}")
    probability = result.get("Probability_Positive")
    threshold = result.get("Threshold")
    if task == "UL94_V0":
        need(threshold == .5 and probability is not None and 0. <= probability <= 1.
             and point == int(probability >= .5), "UL94 threshold/probability identity changed")
        point = int(point)
    return dict(Runtime_Status="Predicted", Runtime_Reason="", Prediction=point, Actual_Route=actual,
                Probability_Positive=probability, Threshold=threshold, Baseline_Tier="Unavailable",
                Components_JSON=encoded(result.get("Component_Predictions", {})),
                Component_Weights_JSON=encoded(result.get("Component_Weights", {})))


def support_for(ad, assess, context, row, out, interval):
    task = row["Task"]
    observed = ad.external_observation(task, dict(Record_ID=row["Structure_ID"], DOI="",
                 Payload=row["Payload"], Comparator=None, Endpoint_Evidence=row["Endpoint_Evidence"],
                 Material_Evidence=row["Material_Evidence"], Source_Test_Conditions={"Standard": row["Test_Standard"]}))
    routes, training, geometry, rules = context
    route = ad.route_name(task, observed["Categories"]["Role"], observed["Tier"], routes)
    need(route == out["Actual_Route"] or (task == "UL94_V0" and route == "Exact_UL94_Reuse" and
        out["Actual_Route"] == "Pred-A"), f"Frozen F03 route mismatch: {task}/{route}")
    decision = assess(task, route, observed, routes, training, geometry, rules["Minimum_Groups"])
    parts = json.loads(decision["Component_AD_JSON"])
    active = [item for item in parts if item["Weight"] > 0]
    coneparts = [json.loads(item["Cone_Joint_Support_JSON"]) for item in active if item["Cone_Joint_Support_JSON"]]
    joint = joint_structural_support(parts)
    gap = decision["AD_Status"] != "Within_Observed_Support" or joint != "Joint_Supported" or decision["Evidence_Gaps"]
    return dict(**decision, **interval, F03_Route=route, F03_Rule_ID=rules["Rule_ID"],
        F03_Material_Scenario=observed["Material_Scenario"], R3_08_Multi_Role_Smax_And_Murcko=joint,
        Same_Route_Reference_Min_Group_B=min(k["Reference_Groups"] for k in active),
        Cone_Exact_Flux_Thickness_Min_Group_B=min((c["Exact_Pair_Groups"] for c in coneparts), default=None),
        Cone_Same_Flux_Min_Group_B=min((c["Groups"] for c in coneparts), default=None),
        Descriptor_Support="Signed raw extractor and ordered feature gate accepted",
        Domain_Use="Exploratory_Gaps_Or_Warnings" if gap else "Within_Observed_Computational_Support",
        Advisory_Qualification="All active components must support each present role's Smax at/above frozen Q10 "
              "and exact nonempty Murcko scaffold. Absent co-agent is assessed by its observed absence state. "
              "This R3-08 evidence conjunction is advisory; F03 status is retained.")


def context():
    sys.path.insert(0, str(FINAL))
    from final_explanations import Runtime
    from final_inputs import ProtectedInputs
    from F03_apply_to_F05 import supports
    import F03_ad as ad

    pins = ProtectedInputs()
    pins.add_index(pins.pin(FINAL / "Artifacts_SHA256.csv", basis="Accepted final reliability manifest"))
    pins.pin(FINAL / "final_explanations.py")
    pins.pin(FINAL / "final_inputs.py")
    pins.pin(FINAL / "F03_apply_to_F05.py")
    pins.pin(FINAL / "F03_ad.py")
    pins.pin(FINAL / "F03_Final_Model_AD_Contract.csv")
    rules = pins.json(ad.RULE_FILE)
    for name, sha in pins.json(FINAL / "F03_AD_Prescore_Seal.json")["Files"].items():
        ad.source(FINAL / name, sha)
    runtime = Runtime(pins)
    import joblib
    ordinary_load = joblib.load
    signed_ul94 = {ROOT / asset["Model_Path"]: asset["Model_SHA256"]
                  for component in runtime.ul_components for asset in (component, component["Calibrator"])}

    @lru_cache(maxsize=len(signed_ul94))
    def load_signed_ul94(path, sha):
        need(digest(path) == sha, f"UL94 artifact checksum changed: {path.name}")
        return ordinary_load(path)

    def ul94_load(filename, *args, **kwargs):
        path = Path(filename)
        if path in signed_ul94 and not args and not kwargs:
            return load_signed_ul94(path, signed_ul94[path])
        return ordinary_load(filename, *args, **kwargs)

    # The unchanged P1 gateway verifies each signed artifact before every load.
    runtime.ul94_load = ul94_load
    pins.pin(Path(runtime.p1.__file__))
    pins.pin(Path(sys.modules["p5b1_raw"].__file__))
    pins.pin(Path(sys.modules["p5b2_raw"].__file__))
    registry, routes = ad.catalog()
    training = ad.observations(registry, routes)
    for source, (sha, _) in ad.INPUTS.items():
        pins.pin(ROOT / source, sha)
    intervals = {(row["Task"], row["Cohort"]): row for row in
                 pins.csv(FINAL / "F02_Research_Model_Interval_Registry.csv").to_dict("records")}
    return pins, runtime, ad, supports, (routes, training, {}, rules), intervals


def preflight_fixture(runtime, scenarios):
    dummy_adduct = "O=P1(c2ccccc2)Oc2ccccc2-c2ccccc21"
    payloads = []
    for scenario in scenarios:
        case = recipe(dummy_adduct, scenario["Conditions"])
        task = scenario["Task"]
        runtime.b1.raw.normalize_payload(task, "Pred-A", case)
        if task in {"LOI", "Tg"}:
            sys.modules["p5b1_raw"].require_endpoint(task, scenario["Endpoint"])
        if task in {*CONES, "TS_MPa"}:
            runtime.b2.verify_condition_gate(task, case)
        payloads.append({"Task": task, "Flux_kW_m2": scenario["Flux_kW_m2"], "Status": "Signed_Parser_Accepted"})
    return payloads


def candidate_inputs():
    freeze_path = HERE / "M09A_Candidate_Freeze.json"
    frozen = read_json(freeze_path)
    need((frozen["Status"], frozen["Checkpoint"]) == ("Confirmed_Compliant", "M09A_CANDIDATE_LIBRARY_FROZEN"),
         "M09-A did not pass the candidate freeze checkpoint")
    wanted = "M09A_Combined_Candidate_Library.csv"
    role_file = "M09A_Candidate_Role_And_Admission.csv"
    artifacts = frozen["Artifact_SHA256"]
    need({wanted, role_file}.issubset(artifacts), "Candidate freeze omits library or role contract")
    for key, expected in artifacts.items():
        path = HERE / key
        need(path.resolve().is_relative_to(HERE), f"M09-A artifact outside stage: {key}")
        need(digest(path) == expected, f"M09-A frozen input changed: {key}")
    for key, expected in frozen["Input_SHA256"].items():
        need(digest(ROOT / key) == expected, f"M09-A consumed input changed: {key}")
    rows = read_csv(HERE / wanted)
    roles = {row["Structure_ID"]: row for row in read_csv(HERE / role_file)}
    need(rows and len({row["Structure_ID"] for row in rows}) == len(rows), "M09-A has absent or duplicate structure keys")
    need({row["Structure_ID"] for row in rows} == set(roles), "M09-A role ledger differs from candidate library")
    for row in rows:
        evidence = roles[row["Structure_ID"]]
        need(row["Material_Role"] == evidence["Material_Role"], "M09-A role identity conflict")
        row["Ordinary_Additive_Pathway"] = evidence["Ordinary_Additive_Pathway"]
        row["Admission_Reason"] = evidence.get("Admission_Reason", "")
    return rows


def lock_input(contract, scenarios, models, pins):
    stage_inputs = ["R01_Registry_Checkpoint.json", "R01_Final_12_Research_Model_Registry.csv",
        "R02_External_Prediction_Lock.json", "R02_Additional_Research_External_Predictions.csv",
        "R03_External_Statistics_Checkpoint.json", "R03_Final_Research_External_Predictions.csv",
        "R03_Final_External_Reliability_Statistics.csv",
        "R04_Final_Screening_Contract.md", "M09A_Candidate_Freeze.json", "M09B_Ranking_Rules.json",
        "m09_rank.py", "m09_infer.py", "test_m09_infer.py"]
    dependencies = {n: digest(HERE / n) for n in stage_inputs}
    entries = entries_for(candidate_inputs(), scenarios, models)
    manifest = dict(Status="Locked_Before_Model_Inference", Scenario_ID=SCENARIO,
        Selection_Rule="Source-backed all-six endpoint method coverage. TPD at 3 wt% resolves CTD at 6 wt% DMA evidence gap.",
        Cone_Context="TPD original 3.2-mm method geometry held fixed for 35 and 50 kW/m². 50 is prospective virtual sensitivity.",
        Fits=dict(Performance=0, Calibration=0, AD=0), Threshold_UL94_V0=.5,
        Input_Hash_Definition="SHA-256 of canonical JSON over exact raw payload, comparator, endpoint and material evidence.",
        Stage_Files_SHA256=dependencies, Contract_Data_SHA256=hash_value(contract), Input_Receipts=pins.used,
        Models=models, Entries=entries)
    if (HERE / LOCK).is_file():
        existing = read_json(HERE / LOCK)
        created = existing.pop("Created_UTC")
        need(hash_value(existing) == hash_value(manifest) and bool(created), "Previously locked M09-B inputs changed")
        need(hash_value(read_csv(HERE / FORM)) == manifest_csv_digest(contract), "Frozen formulation CSV changed")
    else:
        need(not (HERE / CHECKPOINT).exists() and not (HERE / SEAL).exists(), "Inference state exists without its input lock")
        write_csv(FORM, contract)
        write_json(LOCK, dict(Created_UTC=datetime.now(timezone.utc).isoformat(), **manifest))
    return entries


def manifest_csv_digest(rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    return hash_value([{k: "" if row.get(k) is None else str(row[k]) for k in columns} for row in rows])


def validate_seal():
    receipt = read_json(HERE / SEAL)
    for path, sha in receipt["Files_SHA256"].items():
        need(digest(HERE / path) == sha, f"Sealed output changed: {path}")
    print(encoded(receipt["Counts"]), flush=True)


def run_score(entries, runtime, ad, assessor, ad_context, intervals):
    from threadpoolctl import threadpool_limits

    eligibility, predictions, support = [], [], []
    n = len(entries)
    with threadpool_limits(limits=1), Checkpoint(HERE / CHECKPOINT, digest(HERE / LOCK)) as checkpoint:
        for idx, row in enumerate(entries, 1):
            task, key = row["Task"], row["Prediction_ID"]
            common = {k: row[k] for k in ("Prediction_ID", "Structure_ID", "Candidate_ID", "Scenario_ID", "Role",
                                          "Task", "Flux_kW_m2", "Model_ID", "Model_SHA256", "Protocol_ID",
                                          "Resolver_SHA256", "Payload_SHA256", "Conditions_JSON")}
            outcome = dict(Runtime_Status="Not_Attempted", Runtime_Reason=row["Preflight_Reason"])
            extra = {}
            if row["Preflight_Status"] == "Passed_Preflight":
                outcome = checkpoint.once(f"gateway/{key}", lambda: gateway(runtime, row))
                if outcome["Runtime_Status"] == "Predicted":
                    def apply_support():
                        interval = interval_trace(task, outcome["Actual_Route"], outcome["Prediction"],
                            intervals.get((task, F02_MODIFIED), {}), intervals.get(("UL94_V0", "Pred-A"), {}))
                        if task == "UL94_V0" or intervals.get((task, F02_MODIFIED)):
                            ref = intervals[task, "Pred-A" if task == "UL94_V0" else F02_MODIFIED]
                            need((ref["Research_Deployment_ID"], ref["Research_Deployment_SHA256"]) ==
                                 (row["Model_ID"], row["Model_SHA256"]), f"F02 identity mismatch: {task}")
                        return support_for(ad, assessor, ad_context, row, outcome, interval)
                    extra = checkpoint.once(f"support/{key}", apply_support)
                    predictions.append(dict(**common, **outcome, **{k: extra[k] for k in ("Lower", "Upper", "AD_Status")}))
            if not extra:
                extra = dict(AD_Status="Not_Applicable_Hard_Gate", Descriptor_Support="Not_Established",
                    Domain_Use="Excluded_Hard_Gate", Interval_Status="Not_Applicable_Hard_Gate",
                    Interval_Reason=outcome["Runtime_Reason"])
            support.append(dict(**common, Runtime_Status=outcome["Runtime_Status"], **extra))
            eligibility.append(dict(**common, Native_Route=row["Native_Route"], Test_Standard=row["Test_Standard"],
                    Role_Evidence=row["Role_Evidence"],
                    Preflight_Status=row["Preflight_Status"], Preflight_Reason=row["Preflight_Reason"],
                    Runtime_Status=outcome["Runtime_Status"], Runtime_Reason=outcome["Runtime_Reason"],
                    Hard_Gate="Passed" if outcome["Runtime_Status"] == "Predicted" else "Excluded",
                    Gateway_Attempted=int(outcome["Runtime_Status"] != "Not_Attempted"),
                    Audit_Status="Confirmed_Compliant" if outcome["Runtime_Status"] == "Predicted" else "Missing_Evidence"))
            if idx % 250 == 0 or idx == n:
                print(f"M09-B resolved {idx}/{n} candidate/endpoint/flux entries, predicted {len(predictions)}", flush=True)
    write_csv(ELIG, eligibility)
    write_csv(PRED, predictions, PRED_FIELDS)
    write_csv(SUPPORT, support)
    need(len(eligibility) == len(support) == n and len({v["Prediction_ID"] for v in predictions}) == len(predictions),
         "M09-B output keys do not reconcile")
    attempts = sum(row["Gateway_Attempted"] for row in eligibility)
    counts = dict(Registered_Structures=len({r["Structure_ID"] for r in eligibility}), Eligibility_Rows=n,
        Gateway_Attempts=attempts, Prediction_CSV_Rows=len(predictions), AD_Interval_Rows=len(support),
        Gateway_Rejections=attempts-len(predictions), Skipped_At_Preflight=n-attempts,
        Reused_Exact_UL94_Research_Model_Calls=sum(r["Task"] == "UL94_V0" for r in predictions),
        Gateway_Attempts_By_Task=dict(Counter(r["Task"] for r in eligibility if r["Gateway_Attempted"])),
        Predictions_By_Task=dict(Counter(r["Task"] for r in predictions)),
        Preflight_Dispositions=dict(Counter(r["Preflight_Status"] for r in eligibility)),
        AD_Dispositions=dict(Counter(r["AD_Status"] for r in support)),
        New_Performance_Fits=0, New_Calibrator_Fits=0, New_AD_Estimator_Fits=0)
    write_json(SEAL, dict(Completed_UTC=datetime.now(timezone.utc).isoformat(), Counts=counts,
        Files_SHA256={name: digest(HERE / name) for name in (LOCK, FORM, CHECKPOINT, ELIG, PRED, SUPPORT)}))
    validate_seal()


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fixture", "lock", "score", "verify"))
    phase = parser.parse_args().phase
    if phase == "verify":
        validate_seal()
        return
    if phase == "score" and (HERE / SEAL).is_file():
        validate_seal()
        return
    contract, scenarios, source_paths = conditions_contract()
    pins, runtime, ad, assessor, ad_context, intervals = context()
    for path in source_paths:
        pins.pin(path)
    models = model_rows(pins, runtime)
    result = preflight_fixture(runtime, scenarios)
    if phase == "fixture":
        print(encoded(dict(Signed_Preflight=result, Performance_Predictions=0,
                           Selected_Scenario=SCENARIO)), flush=True)
        return
    if phase == "score":
        need((HERE / LOCK).is_file(), "Run the lock phase before candidate inference")
    entries = lock_input(contract, scenarios, models, pins)
    if phase == "lock":
        print(encoded(dict(Entries=len(entries), Performance_Predictions=0, Lock_SHA256=digest(HERE / LOCK))), flush=True)
        return
    run_score(entries, runtime, ad, assessor, ad_context, intervals)


if __name__ == "__main__":
    main()
