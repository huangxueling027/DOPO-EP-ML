"""Audit F03 multi-role support without changing any frozen candidate scores."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = HERE.parents[3]
M09 = RESULTS / "V6_Final_Research_Model_Consolidation_and_M09_Design_Screening"
M10 = RESULTS / "V6_M10_Synthesis_Feasibility_and_Final_Scientific_Release"
F03 = RESULTS / "V6_Final_Research_Model_Reliability_and_Interpretation"
DIMENSIONS = (
    "Descriptor_Space", "Physical_Input_Distance", "Same_Role_Morgan", "Murcko_Scaffold",
    "Formulation_And_Role", "Curing_And_Test", "Route_And_Independent_Groups",
)
STATES = ("Out_of_Domain", "Missing_Evidence", "Domain_Warning", "In_Domain")
ROLES = ("Main", "Co", "Curing")
MODEL_KEYS = ("Task", "Model_ID", "Model_SHA256", "Protocol_ID")
IDENTITY = ("Prediction_ID", "Structure_ID", "Candidate_ID", "Task", "Flux_kW_m2", "Model_ID", "Model_SHA256",
            "Protocol_ID", "Scenario_ID", "F03_Route", "F03_Material_Scenario", "F03_Rule_ID")
MIN_GROUPS = 5
USED = {}
EXPECTED = {}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scoped(path):
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError(f"Outside workspace: {path}")
    return path.relative_to(ROOT).as_posix()


def pin(path, expected=None):
    path = Path(path)
    name = scoped(path)
    size = path.stat().st_size
    digest = sha(path)
    if expected is not None and digest != expected:
        raise ValueError(f"Signed checksum mismatch: {name}")
    if name in EXPECTED and EXPECTED[name] != (digest, size):
        raise ValueError(f"Frozen artifact mismatch: {name}")
    USED[name] = (digest, size)
    return path


def rows(path):
    with pin(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_json(path):
    return json.loads(pin(path).read_text(encoding="utf-8-sig"))


def write_csv(name, data, fields=()):
    fields = list(dict.fromkeys((*fields, *(k for row in data for k in row))))
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def write_json(name, data):
    (HERE / name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def register_manifests():
    for folder in (F03, M09, M10):
        for entry in rows(folder / "Artifacts_SHA256.csv"):
            name = entry["Path"]
            pair = entry["SHA256"], int(entry["Bytes"])
            if name in EXPECTED and EXPECTED[name] != pair:
                raise ValueError(f"Conflicting frozen manifests: {name}")
            EXPECTED[name] = pair


def combine(states):
    states = set(states)
    if not states or states - set(STATES):
        raise ValueError(f"Unknown dimensional states: {states}")
    return next(state for state in STATES if state in states)


def physical_state(data):
    if data["Query"] is None or data["Minimum"] is None or data["Maximum"] is None:
        return "Missing_Evidence"
    if data["Minimum"] - 1e-9 <= data["Query"] <= data["Maximum"] + 1e-9:
        return "In_Domain"
    return "Out_of_Domain"


def categorical_state(data):
    if not data["Raw"] or not data["Known_Training_Groups"]:
        return "Missing_Evidence"
    return "In_Domain" if data["Exact_Training_Groups"] else "Domain_Warning"


def role_states(data, enough_groups):
    if not enough_groups:
        return "Missing_Evidence", "Missing_Evidence"
    if data["State"] == "Absent":
        state = "In_Domain" if data["State_Groups"] else "Domain_Warning"
        return state, state
    if data["State"] != "Present":
        return "Missing_Evidence", "Missing_Evidence"
    score, cutoff, scaffold = data["Smax"], data["Training_Q10"], data["Scaffold_Seen"]
    similarity = ("Missing_Evidence" if score is None or cutoff is None else
                  "In_Domain" if score >= cutoff - 1e-12 else "Out_of_Domain")
    murcko = ("Missing_Evidence" if scaffold is None else "In_Domain" if scaffold else "Domain_Warning")
    return similarity, murcko


def component_dimensions(component, task, kind):
    roles = json.loads(component["Role_Support_JSON"])
    numbers = json.loads(component["Physical_Range_JSON"])
    categories = json.loads(component["Categorical_Support_JSON"])
    cone = json.loads(component["Cone_Joint_Support_JSON"])
    enough = component["Reference_Groups"] >= MIN_GROUPS
    distance = component["Physical_Nearest_Distance"]
    cutoff = component["Physical_Training_Q90"]
    dimensions = dict(
        Descriptor_Space="Missing_Evidence",  # Signed feature acceptance is not a descriptor-space statistic.
        Route_And_Independent_Groups="In_Domain" if enough else "Missing_Evidence",
        Physical_Input_Distance=("Missing_Evidence" if distance is None or cutoff is None or not enough else
                                 "In_Domain" if distance <= cutoff + 1e-12 else "Out_of_Domain"),
    )
    per_role = {k: role_states(v, enough) for k,v in roles.items()}
    for position, name in enumerate(("Same_Role_Morgan", "Murcko_Scaffold")):
        dimensions[name] = combine(v[position] for v in per_role.values())
    cat_form = ("Role", "Preparation", "Resin_Class")
    num_form = ("Loading_wtPct", "Main_FR_Mass_Share", "Co_FR_Mass_Share", "Curing_Mass_Per_100_Resin")
    dimensions["Formulation_And_Role"] = combine(
        [categorical_state(categories[k]) for k in cat_form]
        + [physical_state(numbers[k]) for k in num_form]
    )
    tests = [physical_state(numbers[k]) for k in ("Cure_Temp_C", "Cure_Isothermal_Dwell_h") + kind]
    tests.extend(categorical_state(v) for k, v in categories.items() if k not in cat_form)
    if cone:
        # No exact heat-flux support is an observed gap when other known cone levels exist.
        levels = numbers["Heat_Flux_kW_m2"]["Groups"]
        tests.append(physical_state(cone) if cone["Groups"] else
                     "Out_of_Domain" if levels and cone["Heat_Flux"] is not None else "Missing_Evidence")
    dimensions["Curing_And_Test"] = combine(tests)
    return dimensions


def member_min(parts):
    return min(int(p["Reference_Groups"]) for p in parts)


def kinematics(task):
    return {
        "PHRR": ("Heat_Flux_kW_m2", "Thickness_mm"), "THR": ("Heat_Flux_kW_m2", "Thickness_mm"),
        "LOI": ("Thickness_mm",), "UL94_V0": ("Thickness_mm",),
        "Tg": ("DMA_Frequency_Hz", "DMA_Heating_C_min"), "TS_MPa": ("TS_Loading_Rate_mm_min",),
    }[task]


def dimensional_rows(parts, task):
    calculated = [component_dimensions(p, task, kinematics(task)) for p in parts]
    return {d: combine(part[d] for part in calculated) for d in DIMENSIONS}


def key(row, fields):
    return tuple(row[c] for c in fields)


def index(data, field):
    indexed = {r[field]: r for r in data}
    if len(indexed) != len(data):
        raise ValueError(f"Duplicate key: {field}")
    return indexed


def active_components(data):
    values = json.loads(data)
    if not values or abs(sum(p["Weight"] for p in values) - 1) > 1e-10:
        raise ValueError("Invalid frozen active-component weights")
    return [p for p in values if p["Weight"] > 0]


def audit_frozen():
    rule = load_json(F03 / "F03_AD_Predeclared_Rules.json")
    assert rule["Minimum_Groups"] == MIN_GROUPS
    assert all(k in rule["Structure"] for k in ("radius 2", "2048 bits", "Q10"))
    contract = rows(F03 / "F03_Final_Model_AD_Contract.csv")
    roles = index(rows(M10 / "M10A_Material_Role_Chemical_Review.csv"), "Structure_ID")
    elig = index(rows(M09 / "M09B_Prediction_Eligibility.csv"), "Prediction_ID")
    pred = index(rows(M09 / "M09B_Research_Model_Predictions.csv"), "Prediction_ID")
    support = index(rows(M09 / "M09B_AD_And_Interval_Registry.csv"), "Prediction_ID")
    assert set(elig) == set(support)
    assert {p for p, r in elig.items() if r["Hard_Gate"] == "Passed"} == set(pred)
    assert len(elig) == 463 * 8
    signed = {(key(e, MODEL_KEYS), e["Route"], e["Material_Scenario"], e["Component"]): e for e in contract}
    outputs, excluded = [], []
    for predid, item in support.items():
        gate = elig[predid]
        fields = ("Structure_ID", "Task", "Flux_kW_m2", "Model_ID", "Model_SHA256", "Protocol_ID", "Payload_SHA256")
        assert key(item, fields) == key(gate, fields)
        if gate["Hard_Gate"] == "Excluded":
            assert not item["Component_AD_JSON"] and predid not in pred
            excluded.append({k: gate[k] for k in ("Prediction_ID", "Structure_ID", "Candidate_ID", "Task", "Flux_kW_m2",
                                                   "Hard_Gate", "Preflight_Status", "Preflight_Reason", "Runtime_Status")})
            continue
        source = pred[predid]
        assert key(item, fields) == key(source, fields)
        assert source["Runtime_Status"] == item["Runtime_Status"] == "Predicted"
        parts = active_components(item["Component_AD_JSON"])
        assert member_min(parts) == int(item["Same_Route_Reference_Min_Group_B"])
        for component in parts:
            binding = signed.get((key(item, MODEL_KEYS), item["F03_Route"], item["F03_Material_Scenario"],
                                  component["Component"]))
            if binding is not None:
                assert abs(component["Weight"] - float(binding["Component_Prediction_Weight"])) < 1e-10
                assert component["Reference_Groups"] <= int(binding["Component_Fit_Groups"])
            elif component["Reference_Groups"] != 0:
                raise ValueError(f"Unsupported active reference: {predid}")
        role = roles[item["Structure_ID"]]
        assert item["F03_Rule_ID"] == rule["Rule_ID"]
        line = {k: item[k] for k in IDENTITY}
        line.update(Conditions_JSON=item["Conditions_JSON"], Actual_Route=source["Actual_Route"],
                    Runtime_Status=source["Runtime_Status"], Runtime_Input_Contract="Signed raw extractor and feature order passed",
                    Prediction=source["Prediction"], Probability_Positive=source["Probability_Positive"],
                    Original_F03_AD_Status=item["AD_Status"], Original_F03_Warnings=item["Warning_Reasons"],
                    Original_F03_Evidence_Gaps=item["Evidence_Gaps"], Original_Role_Conjunction=item["R3_08_Multi_Role_Smax_And_Murcko"],
                    Original_Min_Route_Group_B=member_min(parts), Original_Exact_Cone_Pair_Group_B=item["Cone_Exact_Flux_Thickness_Min_Group_B"],
                    Original_Same_Flux_Group_B=item["Cone_Same_Flux_Min_Group_B"], Original_Active_Components_JSON=encode(parts),
                    M10_Material_Role_Evidence=role["Chemical_Role_Review"],
                    M10_Potential_Epoxy_Reactivity=(role["Chemical_Role_Review"] == "Potential_Epoxy_Reactivity"),
                    **dimensional_rows(parts, item["Task"]))
        line["Joint_Dimensional_Review"] = combine(line[d] for d in DIMENSIONS)
        outputs.append(line)
    assert len(outputs) == 248 * 8 and len(excluded) == 215 * 8
    assert len({r["Structure_ID"] for r in outputs if r["M10_Potential_Epoxy_Reactivity"]}) == 149
    return outputs, excluded, support, contract


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def before_after(candidate_rows, overlay, explanations):
    comparison = []
    for item in candidate_rows:
        predid = item["Prediction_ID"]
        adjusted = overlay.get(predid)
        entry = {k: item[k] for k in IDENTITY}
        entry.update(Original_F03_AD_Status=item["Original_F03_AD_Status"],
                     Retained_F03_AD_Status=item["Original_F03_AD_Status"], Official_F03_Status_Changed=False,
                     Original_Min_Route_Group_B=item["Original_Min_Route_Group_B"],
                     M11_Counterfactual_F03_Status=adjusted["F03_Status"] if adjusted else "",
                     M11_Counterfactual_Dimensional_Review=adjusted["Dimensional_Review"] if adjusted else "",
                     M11_Counterfactual_Min_Route_Group_B=adjusted["Min_Groups"] if adjusted else "",
                     M11_Counterfactual_Cone_Exact_Pair_Group_B=adjusted["Cone_Exact"] if adjusted else "",
                     M11_Counterfactual_Cone_Same_Flux_Group_B=adjusted["Cone_Same_Flux"] if adjusted else "",
                     M11_Counterfactual_Murcko_And_Morgan_Conjunction=adjusted["Role_Conjunction"] if adjusted else "",
                     M11_Counterfactual_Warnings=adjusted["Warnings"] if adjusted else "",
                     M11_Counterfactual_Missing=adjusted["Missing"] if adjusted else "",
                     M11_Counterfactual_Active_Components_JSON=adjusted["Component_JSON"] if adjusted else "",
                     Candidate_Still_Exploratory=True,
                     Reason=explanations.get(item["Task"], "No certified no-measured reference overlay"),
                     **{f"Before_{d}": item[d] for d in DIMENSIONS},
                     **{f"Counterfactual_{d}": adjusted[d] if adjusted else "" for d in DIMENSIONS})
        comparison.append(entry)
    return comparison


def summarize(candidate_rows, comparison):
    totals = defaultdict(Counter)
    lookup = index(comparison, "Prediction_ID")
    for r in candidate_rows:
        new = lookup[r["Prediction_ID"]]
        base = r["Task"], r["Flux_kW_m2"] or "Same prediction at 35 and 50"
        for dim in DIMENSIONS:
            totals[(*base, dim, "Frozen_Dimensional_Review")][r[dim]] += 1
            if new[f"Counterfactual_{dim}"]:
                totals[(*base, dim, "M11_Counterfactual_Reference")][new[f"Counterfactual_{dim}"]] += 1
    return [dict(Task=task, Heat_Flux_kW_m2=flux, Dimension=dim, Evidence_Cohort=cohort,
                 **{state: ct[state] for state in STATES})
            for (task, flux, dim, cohort), ct in sorted(totals.items())]


def summarize_reference_changes(comparison):
    groups = defaultdict(list)
    for row in comparison:
        groups[row["Task"], row["Flux_kW_m2"]].append(row)
    output = []
    for (task, flux), part in sorted(groups.items()):
        sample = part[0]
        status = Counter(r["M11_Counterfactual_F03_Status"] for r in part)
        assert len(part) == 248
        output.append(dict(Task=task, Flux_kW_m2=flux, Candidate_Keys=len(part),
                           Original_Reference_Min_Group_B=sample["Original_Min_Route_Group_B"],
                           Counterfactual_Reference_Min_Group_B=sample["M11_Counterfactual_Min_Route_Group_B"],
                           Counterfactual_Cone_Exact_Pair_Group_B=sample["M11_Counterfactual_Cone_Exact_Pair_Group_B"],
                           Counterfactual_Cone_Same_Flux_Group_B=sample["M11_Counterfactual_Cone_Same_Flux_Group_B"],
                           Counterfactual_F03_Supported=status["Within_Observed_Support"],
                           Counterfactual_Morgan_And_Murcko_Supported=sum(r["M11_Counterfactual_Murcko_And_Morgan_Conjunction"]
                                                                          == "Joint_Supported" for r in part),
                           Counterfactual_Joint_Domain_Complete=sum(r["M11_Counterfactual_Dimensional_Review"] == "In_Domain"
                                                                   for r in part),
                           Official_Status_Changes=0, Reason=sample["Reason"]))
    return output


def main():
    csv.field_size_limit(10_000_000)
    register_manifests()
    candidates, exclusions, _, contract = audit_frozen()
    explanations = {}
    overlay, reference = {}, []
    if "--initial-audit" not in sys.argv:
        from m11d_reference import supplementary_reference
        overlay, reference, explanations = supplementary_reference(candidates, contract)
    comparison = before_after(candidates, overlay, explanations)
    outputs = {
        "M11D_Multi_Dimensional_AD_Registry.csv": candidates,
        "M11D_AD_Before_After_Comparison.csv": comparison,
        "M11D_Dimensional_Counts_Figure_Data.csv": summarize(candidates, comparison),
        "M11D_Reference_Change_Summary.csv": summarize_reference_changes(comparison),
        "M11D_Excluded_Candidates.csv": exclusions,
    }
    if reference:
        outputs["M11D_Supplementary_Reference_Membership.csv"] = reference
    for name, data in outputs.items():
        write_csv(name, data)
    receipts = "M11D_Consumed_Inputs_SHA256.csv"
    write_csv(receipts, [dict(Path=p, SHA256=digest, Bytes=size) for p,(digest,size) in sorted(USED.items())])
    print(f"Audited {len(candidates)} scored keys and {len(exclusions)} exclusions. "
          f"{len(overlay)} score-blind candidate support projections. Official AD status changes: 0.")
    if "--initial-audit" not in sys.argv:
        signed_outputs = list(outputs) + [receipts, "M11D_Supplementary_Methods.md", "M11D_Supplementary_Contract.json"]
        if reference:
            signed_outputs.append("M11D_Held_Fold_AD_Evidence.csv")
        write_json("M11D_Checkpoint.json", dict(
            Stage="M11-D", Candidate_Structures=248, Candidate_Prediction_Keys=len(candidates),
            Excluded_Structures=215, Potential_Epoxy_Reactivity_Structures=149,
            Counterfactual_Projections=len(overlay), F03_Native_Status_Changes=0,
            Statistical_AD_Estimator_Fits=0, Performance_Estimator_Fits=0, Inference_Calls=0,
            Files_SHA256={name: sha(HERE / name) for name in signed_outputs}))


if __name__ == "__main__":
    # The helper shares the same pin registry when called from this CLI.
    sys.modules["m11d_domain"] = sys.modules[__name__]
    main()
