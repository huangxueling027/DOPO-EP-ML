"""F03 empirical support replay. No estimator fitting or prediction calls."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = HERE.parents[3]
B1 = RESULTS / "V6_M07_P5_B1_Research_Model_Recovery_and_External_Evaluation"
B2 = RESULTS / "V6_M07_P5_B2_CCI_Research_Model_Recovery_and_External_Evaluation"
B3 = RESULTS / "V6_M07_P5_B3_S202_Research_Model_Recovery_and_External_Evaluation"
P1 = RESULTS / "V6_Final_Model_Release_HC05_P1"
FROZEN = RESULTS / "V6_Final_Frozen_Modeling_Data"
HIST = RESULTS / "V6_Historical_Config_Nested_Optimization"
MI = RESULTS / "V6_Material_Information_Enhancement" / "MI02P1_MI03_MI04"
TARGETED = RESULTS / "V6_Targeted_Model_Optimization"
ROLES = ("Main", "Co", "Curing")
CONE = {"PHRR", "THR", "Delta_PHRR", "Delta_THR"}
COMMON = ("Loading_wtPct", "Reactive_Resin_Mass_Fraction_wtPct", "Cure_Temp_C",
          "Main_FR_Mass_Share", "Co_FR_Mass_Share", "Curing_Mass_Per_100_Resin", "Cure_Isothermal_Dwell_h")
TASK_AXES = {"LOI": ("Thickness_mm",), "Delta_LOI": ("Thickness_mm",), "UL94_V0": ("Thickness_mm",),
             "Tg": ("DMA_Frequency_Hz", "DMA_Heating_C_min"), "TS_MPa": ("TS_Loading_Rate_mm_min",),
             "FS_MPa": ("FS_Loading_Rate_mm_min",), "Char_yield": ("TGA_Heating_C_min",),
             "Delta_CY": ("TGA_Heating_C_min",)}
TIERS = {"Historical_Conditional", "Strict_Preknown"}
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
INPUTS = {}
RULE_FILE = HERE / "F03_AD_Predeclared_Rules.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def js(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(path, expected=None):
    if not path.is_absolute():
        path = ROOT / path
    rel = path.relative_to(ROOT)
    require(path.resolve().is_relative_to(ROOT), f"Path escapes workspace: {rel}")
    value = digest(path)
    require(expected is None or value == expected, f"Changed signed file: {rel}")
    INPUTS[rel.as_posix()] = (value, path.stat().st_size)
    return path


def json_source(path, expected=None):
    return json.loads(source(path, expected).read_text(encoding="utf-8-sig"))


def csv_source(path):
    with source(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def payload_sha(payload):
    return hashlib.sha256(js(payload).encode("utf-8")).hexdigest()


def index(rows):
    result = {(r["Task"], r["Record_ID"]): r for r in rows}
    require(len(result) == len(rows), "Duplicate task/record key")
    return result


@dataclass(frozen=True)
class Component:
    name: str
    weight: float
    path: str
    ids: tuple
    input_columns: tuple
    selected: tuple
    artifact: str
    sha256: str
    baseline_term: str


def fit_component(name, weight, component, *, full_ids=None):
    if full_ids is not None:
        import joblib
        import p1_ul94
        model = joblib.load(source(Path(component["Model_Path"]), component["Model_SHA256"]))
        source(Path(component["Calibrator"]["Model_Path"]), component["Calibrator"]["Model_SHA256"])
        require(list(model.prep["Selector"].columns) == component["Applied_Columns"], "UL94 raw order differs")
        return Component(name, weight, "UL94", tuple(full_ids), tuple(component["Applied_Columns"]),
                         tuple(model.prep["Core_Columns"]) + tuple(model.prep["Extra_Stats"]),
                         component["Model_Path"], component["Model_SHA256"], "None")
    selection = component.get("Selection", {})
    spec = component.get("Spec") or component.get("Winner") or component["Recipe"]["Spec"]
    ids = component.get("Training_Used_IDs") or component.get("Fitted") or component["Fit_IDs"]
    if "Features" in component:
        features = component["Features"]
    elif selection.get("Features"):
        features = selection["Features"]
    else:
        features = selection["Selected_Features"]
        if len(features) != selection["Input_Dimensions"]:
            import joblib
            import p5b2_recovery
            predictor = joblib.load(source(Path(component["Model_Path"]), component["Model_SHA256"]))
            prep = predictor["Preprocessing"]
            require(list(prep["Selector"].columns) == component["Input_Columns"], "Focused raw order differs")
            features = list(prep["Core_Columns"]) + list(prep["Extra_Stats"])
        require(len(features) == selection["Input_Dimensions"], "Focused selected dimension differs")
    source(Path(component["Model_Path"]), component["Model_SHA256"])
    path = spec.get("Path", selection.get("Branch", "Base"))
    if path in {"R1", "R2", "R3", "RelativeDelta", "Known_additive"}:
        term = "Measured comparator required by route or target restoration"
    elif path in {"H", "C", "D"}:
        term = "Legal optional comparator feature block or availability flags; report defaults separately"
    else:
        term = "No measured comparator in this component"
    return Component(name, weight, path, tuple(ids), tuple(component["Input_Columns"]), tuple(features),
                     component["Model_Path"], component["Model_SHA256"], term)


def catalog():
    for p in (B1, B2, P1):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    official = {r["Task"]: r for r in csv_source(B3 / "P549_Final_12_Task_Model_Registry.csv")}
    sources = ((B1 / "P513_Research_Model_Deployment_Manifest.json", B1 / "P512_B1_Training_Member_Registry.csv"),
               (B2 / "P534_CCI_Deployment_Manifest.json", B2 / "P534_CCI_Training_Member_Registry.csv"),
               (B3 / "P546_S202_Deployment_Manifest.json", B3 / "P546_S202_Training_Member_Registry.csv"))
    registry, routes = {}, {}
    for manifest_path, roster_path in sources:
        roster = csv_source(roster_path)
        for task, entry in json_source(manifest_path)["Tasks"].items():
            rows = [r for r in roster if r["Task"] == task]
            actual_roster = roster_path
            file = entry.get("Bundle_Path") or entry["Native_Manifest_Path"]
            expected = entry.get("Bundle_SHA256") or entry["Native_Manifest_SHA256"]
            require((entry["Model_ID"], entry["Protocol_ID"], expected) ==
                    (official[task]["Research_Deployment_ID"], official[task]["Historical_Research_Protocol_ID"],
                     official[task]["Research_Deployment_SHA256"]), f"Final identity mismatch: {task}")
            bundle = json_source(Path(file), expected)
            if task == "UL94_V0":
                actual_roster = P1 / "P105_UL94_Deployment_Preregistration.json"
                rows = json_source(actual_roster, bundle["Plan_SHA256"])["Full_Training_Members"]
                ids = [r["Record_ID"] for r in rows]
                mapping = {"Exact_UL94_Reuse": tuple(
                    fit_component(c["Selection"]["ID"], weight, c, full_ids=ids)
                    for c, weight in zip(bundle["Components"], (bundle["Weight"], 1 - bundle["Weight"]), strict=True))}
            elif manifest_path.parent == B1:
                mapping = {c["Branch"]: (fit_component(c["Winner"]["ID"], 1., c),)
                           for c in bundle["Components"]}
            elif manifest_path.parent == B2:
                comps = bundle["Components"]
                winners = bundle["Bank_Winners"]
                def single(winner):
                    return (fit_component(winner, 1., comps[winner]),)
                if task in {"PHRR", "THR"}:
                    w = bundle["Donor_Weight"]
                    fusion = tuple(fit_component(winners[k], weight, comps[winners[k]])
                                   for k, weight in (("Anchor", 1 - w), ("Donor", w)))
                    mapping = ({"Full_Fallback": single(winners["Fallback"]), "Matched_CCI_Fusion": fusion}
                               if task == "PHRR" else {"Neat_CCI_Fusion": fusion,
                               "Full_Fallback": single(winners["Anchor"]), "Matched_R3": single(winners["Known"])})
                else:
                    mapping = {"Full_Fallback": single(winners["Fallback"]),
                               "Matched_Bank_Winner": single(bundle["Routed_Winner"])}
            else:
                mapping = {branch: (fit_component(c["Spec"]["ID"], 1., c),)
                           for branch, c in bundle["Components"].items()}
            signed = {r["Record_ID"]: r["Group_B_ID"] for r in rows}
            require(len(signed) == len(rows), f"Duplicate signed roster {task}")
            for route, components in mapping.items():
                require(np.isclose(sum(c.weight for c in components), 1), f"Invalid route weights {task}/{route}")
                for c in components:
                    require(len(c.ids) == len(set(c.ids)) and set(c.ids) <= signed.keys(), f"Invalid component roster {task}/{route}/{c.name}")
                routes[(task, route)] = components
            registry[task] = (entry, signed, actual_roster, manifest_path, file)
    require(set(registry) == set(official), "Final research protocols missing")
    return registry, routes


def kinematic_axes(task):
    return ("Heat_Flux_kW_m2", "Thickness_mm") if task in CONE else TASK_AXES[task]


def number(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def kind(value):
    return re.sub(r"[\W_]+", "", value.casefold()) if value else ""


def one_hot(row, prefix, names):
    return next((n for n in names if row.get(prefix + n) == "1"), "")


def scenario(role, tier):
    if role == "Neat":
        return "Neat_EP"
    actual_role = role if role in {"Modified", "Reactive_Resin_Replacement"} else "Unverified_Material_Role"
    return actual_role + ("_With_Measured_Comparator" if tier in TIERS else "_No_Measured_Comparator")


def route_name(task, role, tier, routes):
    available = tier in TIERS and role != "Neat"
    if task == "UL94_V0":
        return "Exact_UL94_Reuse"
    if task == "PHRR":
        return "Matched_CCI_Fusion" if available else "Full_Fallback"
    if task == "THR":
        return "Neat_CCI_Fusion" if role == "Neat" else ("Matched_R3" if available else "Full_Fallback")
    if task == "TS_MPa":
        return "Matched_Bank_Winner" if available else "Full_Fallback"
    if task in {"FS_MPa", "Delta_CY", "Delta_LOI"}:
        return "Primary" if available or task == "Delta_LOI" else "Fallback"
    return "Known" if available and (task, "Known") in routes else "Direct"


def structure_states(row, structures):
    result = {}
    for role in ROLES:
        key = row[role + "_Key"]
        require(not (row[role + "_Present"] == row[role + "_Absent"] == "1"), f"Invalid role flags {role}")
        if row[role + "_Absent"] == "1":
            result[role] = ("Absent", "")
        elif row[role + "_Present"] == "1":
            require(not key or key in structures, f"Unknown signed structure key {key}")
            result[role] = ("Present", structures[key]) if key else ("Unknown_Structure", "")
        else:
            result[role] = ("Unknown_Role", "")
    return result


def observations(registry, routes):
    sys.path.insert(0, str(TARGETED))
    import targeted_features
    for path in (TARGETED / "targeted_features.py", FROZEN / "data_v6_final_frozen.csv",
                 targeted_features.features.IDENTITY,
                 targeted_features.frozen.APPROVED / "Domain_Material_Feature_Contract.csv",
                 RESULTS / "V6_Minimal_Revision" / "V6_Molecular_Features.csv"):
        source(path)
    structures = targeted_features.structure_options()
    eligible = index(csv_source(FROZEN / "V6_Final_Task_Eligibility.csv"))
    features = index(csv_source(FROZEN / "V6_Final_Task_Feature_Values.csv"))
    baseline = index(csv_source(HIST / "Historical_Baseline_Eligibility.csv"))
    material = index(csv_source(MI / "MI02P1_Updated_Material_Features.csv"))
    data = {}
    for task, (_, roster, *_other) in registry.items():
        for rid, group in roster.items():
            key = task, rid
            e, f, b, m = eligible[key], features[key], baseline.get(key, {}), material.get(key, {})
            require(e["Formal_Admission"] == f["Formal_Admission"] == "Yes" and e["Group_B_ID"] == group,
                    f"Frozen authorization or signed Group-B mismatch for {key}")
            role = e["Role"] or "Unverified_Material_Role"
            require(role in {"Modified", "Neat", "Unverified_Material_Role"}, f"Unexpected signed physical role: {key}/{role}")
            if f["Reactive_Resin_Replacement"] == "1" and role == "Modified":
                role = "Reactive_Resin_Replacement"
            tier = b.get("Evidence_Stratum", "Unavailable") if task != "UL94_V0" else "Unavailable"
            comparator = number(b.get("Baseline_Value")) if tier in TIERS else None
            if role == "Neat":
                require(comparator is None, f"Neat comparator leakage: {key}")
            require((tier in TIERS) == (comparator is not None), f"Baseline tier/value mismatch: {key}")
            nums = {x: number(f.get(x, m.get("MI_" + x))) for x in (*COMMON, *kinematic_axes(task))}
            conditions = json.loads(e["Conditions_JSON"] or "{}")
            cats = {"Role": role,
                    "Preparation": one_hot(f, "Preparation_", ("additive", "reactive", "co_curing", "secondary_crosslink")),
                    "Curing_Class": one_hot(f, "Curing_Class_", ("AromaticDiamine", "Anhydride")),
                    "Resin_Class": m.get("MI_Matrix_Resin_Class", ""),
                    "Mechanical_Standard": m.get("MI_Mechanical_Standard_Family", ""),
                    "DMA_Mode": next((c.removeprefix("DMA_Mode_") for c in f if c.startswith("DMA_Mode_")
                                      and c != "DMA_Mode_Unknown" and f[c] == "1"), ""),
                    "TGA_Atmosphere": one_hot(f, "TGA_Atmosphere_", ("N2", "Air", "Other")),
                    "Endpoint_Standard": conditions.get("standard", "")}
            data[key] = {"ID": rid, "Group": group, "Numbers": nums, "Categories": cats,
                         "Structures": structure_states(f, structures), "Tier": tier, "Baseline": comparator,
                         "Baseline_Record_ID": b.get("Baseline_Record_ID", "") if comparator is not None else "",
                         "Route": route_name(task, role, tier, routes), "Material_Scenario": scenario(role, tier)}
    return data


def normalized_resin(row):
    v = row.get("Matrix", "").upper()
    if "DGEBA" in v or re.search(r"\bE[ -]?51\b", v):
        return "DGEBA"
    if "TGDDM" in v or "TGDDM" in v.replace("-", ""):
        return "TGDDM"
    return ""


def normalized_role_atom(item):
    state, smiles = item["state"], item.get("smiles") or ""
    return ("Unknown_Structure" if state == "Present" and not smiles else
            "Unknown_Role" if state == "Unknown" else state, smiles)


def external_observation(task, row):
    p = row["Payload"]
    c = p["conditions"]
    comp = row.get("Comparator")
    tier = comp["tier"] if comp else "Unavailable"
    if comp:
        require(comp.get("matched_conditions", comp.get("conditions")) ==
                (dict(c, temperature_C=700) if task == "Delta_CY" else c), f"External comparator/test mismatch: {task}/{row['Record_ID']}")
    require(p["material_role"] != "Neat" or not comp, "External Neat target cannot be comparator")
    material = row.get("Material_Evidence") or {}
    nums = {"Loading_wtPct": p.get("loading_wt_pct"),
            "Reactive_Resin_Mass_Fraction_wtPct": p.get("reactive_resin_mass_fraction_wt_pct"),
            "Cure_Temp_C": p.get("cure_temp_c"), "Main_FR_Mass_Share": p["main"].get("share"),
            "Co_FR_Mass_Share": p["co"].get("share"),
            "Curing_Mass_Per_100_Resin": material.get("curing_mass_per_100_resin"),
            "Cure_Isothermal_Dwell_h": material.get("cure_isothermal_dwell_h"),
            "Thickness_mm": c.get("thickness_mm"), "Heat_Flux_kW_m2": c.get("flux_kW_m2"),
            "TS_Loading_Rate_mm_min": c.get("rate_mm_min"), "FS_Loading_Rate_mm_min": c.get("rate_mm_min"),
            "DMA_Frequency_Hz": c.get("frequency_Hz"), "DMA_Heating_C_min": c.get("ramp_C_min"),
            "TGA_Heating_C_min": c.get("ramp_C_min")}
    if p["co"]["state"] == "Absent" and p["main"]["state"] == "Present":
        nums["Co_FR_Mass_Share"] = 0.
    if p["main"]["state"] == "Absent" and p["co"]["state"] == "Absent":
        nums["Main_FR_Mass_Share"] = nums["Co_FR_Mass_Share"] = 0.
    cats = {"Role": p["material_role"], "Preparation": p.get("preparation", ""),
            "Curing_Class": p.get("curing_class", ""), "Resin_Class": material.get("resin_class") or normalized_resin(row),
            "Mechanical_Standard": c.get("standard", ""), "DMA_Mode": c.get("mode", ""),
            "TGA_Atmosphere": c.get("atmosphere", ""),
            "Endpoint_Standard": row.get("Source_Test_Conditions", {}).get("Standard", "")}
    return {"ID": row["Record_ID"], "Group": row["DOI"], "Numbers": {n: number(nums[n]) for n in (*COMMON, *kinematic_axes(task))},
            "Categories": cats, "Structures": {role: normalized_role_atom(p[role.lower()]) for role in ROLES},
            "Tier": tier, "Baseline": number(comp["value"]) if comp else None,
            "Baseline_Record_ID": comp["control_id"] if comp else "",
            "Material_Scenario": scenario(p["material_role"], tier)}

def distances(left, right, scales):
    scales = np.array(scales, dtype=float)
    use = np.isfinite(scales) & (scales > 0)
    if np.count_nonzero(use) < 2:
        return np.full((len(left), len(right)), np.nan)
    diffs = np.abs(left[:, None, use] - right[None, :, use]) / scales[use]
    counts = np.isfinite(diffs).sum(axis=2)
    result = np.full(counts.shape, np.nan)
    return np.divide(np.nansum(diffs, axis=2), counts, out=result,
                     where=counts >= max(2, int(np.ceil(use.sum() / 2))))


def extremum(matrix, *, minimize):
    fill = np.inf if minimize else -np.inf
    reduction = np.min if minimize else np.max
    result = reduction(np.where(np.isfinite(matrix), matrix, fill), axis=1, initial=fill)
    return np.where(np.isfinite(result), result, np.nan)


def leave_group_out(matrix, groups, *, minimize):
    groups = np.asarray(groups)
    return extremum(np.where(groups[:, None] != groups[None, :], matrix, np.nan), minimize=minimize)


def threshold(values, groups, q, min_groups):
    per_group = defaultdict(list)
    for group, value in zip(groups, values, strict=True):
        if np.isfinite(value):
            per_group[group].append(value)
    return (float(np.quantile([np.median(v) for v in per_group.values()], q))
            if len(per_group) >= min_groups else None, len(per_group))


@lru_cache(maxsize=None)
def encode(smiles):
    mol = Chem.MolFromSmiles(smiles)
    require(mol is not None, f"Signed structure cannot be parsed: {smiles}")
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return FINGERPRINT.GetFingerprint(mol), scaffold


def n_groups(rows):
    return len({r["Group"] for r in rows})


def numeric_array(rows, axes):
    return np.array([[r["Numbers"].get(x) if x != "Measured_Baseline" else r["Baseline"] for x in axes] for r in rows],
                    dtype=float).reshape(len(rows), len(axes))


def cat_columns(task):
    names = ["Role", "Preparation", "Curing_Class", "Resin_Class"]
    if task in {"TS_MPa", "FS_MPa"}:
        names += ["Mechanical_Standard"]
    if task in {"LOI", "UL94_V0", "Delta_LOI"}:
        names += ["Endpoint_Standard"]
    if task == "Tg":
        names += ["DMA_Mode"]
    if task in {"Char_yield", "Delta_CY"}:
        names += ["TGA_Atmosphere"]
    return names


def observed_numbers(rows, key, value):
    obs = [(r["Numbers"].get(key) if key != "Measured_Baseline" else r["Baseline"], r["Group"]) for r in rows]
    obs = [(v, g) for v, g in obs if v is not None]
    return {"Query": value, "Minimum": min((v for v, _ in obs), default=None),
            "Maximum": max((v for v, _ in obs), default=None), "Groups": len({g for _, g in obs})}


def cone_summary(rows, q):
    flux, thickness = q["Numbers"]["Heat_Flux_kW_m2"], q["Numbers"]["Thickness_mm"]
    joint = [r for r in rows if r["Numbers"]["Heat_Flux_kW_m2"] == flux and
             r["Numbers"]["Thickness_mm"] is not None and flux is not None]
    stats = observed_numbers(joint, "Thickness_mm", thickness)
    stats.update(Heat_Flux=flux, Exact_Pair_Groups=n_groups(
        [r for r in joint if r["Numbers"]["Thickness_mm"] == thickness]))
    return stats


def bounds_warning(key, stats, warnings, missing):
    if stats["Query"] is None:
        missing.append(f"{key}:query_missing_or_inapplicable")
    elif stats["Minimum"] is None:
        missing.append(f"{key}:training_evidence_missing")
    elif not stats["Minimum"] - 1e-9 <= stats["Query"] <= stats["Maximum"] + 1e-9:
        warnings.append(f"{key}:outside_observed_extent")


def group_geometry(rows, axes, min_groups):
    groups = [r["Group"] for r in rows]
    values = numeric_array(rows, axes)
    scales = np.asarray([np.ptp(col[np.isfinite(col)]) if np.isfinite(col).any() else np.nan for col in values.T])
    held = leave_group_out(distances(values, values, scales), groups, minimize=True)
    numeric_q, numeric_n = threshold(held, groups, .90, min_groups)
    role_ref = {}
    for role in ROLES:
        # Repeat structures within a paper count once for each observed role and Group-B.
        pairs = sorted({(r["Group"], r["Structures"][role][1]) for r in rows if r["Structures"][role][0] == "Present"})
        if pairs:
            fps = [encode(smiles)[0] for _, smiles in pairs]
            similarities = np.array([DataStructs.BulkTanimotoSimilarity(fp, fps) for fp in fps])
            role_groups = [g for g, _ in pairs]
            held = leave_group_out(similarities, role_groups, minimize=False)
            cutoff, n = threshold(held, role_groups, .10, min_groups)
        else:
            cutoff, n = None, 0
        role_ref[role] = {"Cutoff": cutoff, "Cross_Group_Medians": n,
                          "Present_Groups": len({g for g, _ in pairs}),
                          "Structures": len({s for _, s in pairs}),
                          "Absent_Groups": n_groups([r for r in rows if r["Structures"][role][0] == "Absent"])}
    return scales, numeric_q, numeric_n, role_ref


def assess(query, rows, task, axes, geometry, min_groups, *, held):
    scales, numeric_q, numeric_n, role_ref = geometry
    ref = [r for r in rows if not held or r["Group"] != query["Group"]]
    warnings, missing = [], []
    threshold_only = []
    independent = n_groups(ref)
    if independent < min_groups:
        missing.append("route_scenario:insufficient_Group_B")
    out = {"Reference_Groups": independent, "Reference_Rows": len(ref)}
    details = {}
    for role in ROLES:
        state, smiles = query["Structures"][role]
        peers = [r for r in ref if r["Structures"][role][0] == state]
        diag = {"State": state, "State_Groups": n_groups(peers), "Smax": None, "Training_Q10": role_ref[role]["Cutoff"],
                "Scaffold_Seen": None, "Nearest_Training_Groups": 0}
        if state == "Present" and peers:
            fp, scaffold = encode(smiles)
            others = [encode(p["Structures"][role][1]) for p in peers]
            sim = DataStructs.BulkTanimotoSimilarity(fp, [fp2 for fp2, _ in others])
            diag.update(Smax=max(sim), Scaffold_Seen=bool(scaffold and scaffold in {s for _, s in others}),
                        Nearest_Training_Groups=len({p["Group"] for p, k in zip(peers, sim, strict=True) if k == max(sim)}))
            if diag["Training_Q10"] is None:
                threshold_only.append(role + ":cross_Group_B_similarity_threshold_unavailable")
            elif diag["Smax"] < diag["Training_Q10"] - 1e-12:
                warnings.append(role + ":below_train_only_similarity_Q10")
        elif state.startswith("Unknown"):
            missing.append(role + ":" + state)
        elif not peers:
            warnings.append(role + ":state_unobserved")
        details[role] = diag
    nums = {}
    for name, value in zip(axes, numeric_array([query], axes)[0], strict=True):
        nums[name] = observed_numbers(ref, name, number(value))
        if name in kinematic_axes(task) or value == value:
            bounds_warning(name, nums[name], warnings, missing)
    for name in ("Loading_wtPct", "Cure_Temp_C"):
        if nums[name]["Query"] is None:
            missing.append(name + ":query_missing_or_inapplicable")
    numeric_dist = number(extremum(distances(numeric_array([query], axes), numeric_array(ref, axes), scales),
                                   minimize=True)[0])
    if numeric_q is None or numeric_dist is None:
        threshold_only.append("physical_distance:group_threshold_or_common_axes_insufficient")
    elif numeric_dist > numeric_q + 1e-12:
        warnings.append("physical_distance:above_train_only_Q90")
    cat = {}
    for key in cat_columns(task):
        value = query["Categories"][key]
        observed = [r for r in ref if r["Categories"][key]]
        exact = [r for r in observed if kind(r["Categories"][key]) == kind(value)]
        cat[key] = {"Raw": value, "Known_Training_Groups": n_groups(observed), "Exact_Training_Groups": n_groups(exact)}
        applicable = not (key == "Preparation" and query["Categories"]["Role"] == "Neat")
        if applicable and (not value or not observed):
            missing.append(key + ":query_or_training_evidence_incomplete")
        elif applicable and not exact:
            warnings.append(key + ":category_unobserved")
    joint = cone_summary(ref, query) if task in CONE else {}
    if joint:
        if joint["Heat_Flux"] is None:
            missing.append("Cone_joint:heat_flux_missing")
        elif not joint["Groups"]:
            warnings.append("Cone_joint:heat_flux_level_unobserved")
        else:
            bounds_warning("Cone_joint:thickness_at_same_heat_flux", joint, warnings, missing)
    if "Measured_Baseline" in axes:
        if query["Tier"] not in TIERS:
            missing.append("Baseline:legal_matched_measurement_unavailable")
        elif not nums["Measured_Baseline"]["Groups"]:
            missing.append("Baseline:no_measured_route_reference")
        out["Reference_Baseline_Tier_Groups_JSON"] = js(
            {t: n_groups([r for r in ref if r["Tier"] == t]) for t in sorted(TIERS)})
    computational = ("Missing_Route_Reference" if independent < min_groups else
                     "Domain_Warning" if warnings else
                     "Incomplete_Core_Support" if threshold_only or any(d["State"].startswith("Unknown") for d in details.values()) else
                     "Within_Observed_Support")
    out.update(Domain=computational, Warning_Reasons="|".join(sorted(set(warnings))),
               Evidence_Gaps="|".join(sorted(set(missing + threshold_only))),
               Audit_Status="Missing_Evidence" if warnings == [] and (missing or threshold_only) else
                            "Potential_Risk" if warnings else "Confirmed_Compliant",
               Physical_Nearest_Distance=numeric_dist, Physical_Training_Q90=numeric_q, Physical_Threshold_Groups=numeric_n,
               Role_Support_JSON=js(details), Physical_Range_JSON=js(nums), Categorical_Support_JSON=js(cat),
               Cone_Joint_Support_JSON=js(joint))
    return out


STAGES = (
    (B1 / "P516_B1_External_Frozen_Inputs.json", B1 / "P517_B1_External_Predictions.csv"),
    (B2 / "P536_CCI_External_Frozen_Inputs.json", B2 / "P536_CCI_External_Predictions.csv"),
    (B3 / "P547_S202_External_Frozen_Inputs.json", B3 / "P547_S202_External_Predictions.csv"),
)


def external_inputs(registry, routes):
    rows = []
    for raw_path, pre_path in STAGES:
        raw = json_source(raw_path)
        raw = index(raw["Rows"] if isinstance(raw, dict) else raw)
        for line, pre in enumerate(csv_source(pre_path), 2):
            if pre["Runtime_Status"] not in {"Predicted", "Inherited_Exact_UL94"}:
                continue
            task, rid = pre["Task"], pre["Record_ID"]
            entry, _, *_ = registry[task]
            expected = entry.get("Bundle_SHA256") or entry["Native_Manifest_SHA256"]
            require((pre["Model_ID"], pre["Model_SHA256"], pre["Protocol_ID"]) ==
                    (entry["Model_ID"], expected, entry["Protocol_ID"]), f"Pre-score identity mismatch for {task}/{rid}")
            record = raw[(task, rid)]
            require(pre["Raw_Input_SHA256"] == record["Raw_Input_SHA256"] == payload_sha(record["Payload"]),
                    f"Sealed raw payload mismatch for {task}/{rid}")
            obs = external_observation(task, record)
            route = route_name(task, obs["Categories"]["Role"], obs["Tier"], routes)
            require(route == (pre["Route"] or "Exact_UL94_Reuse"), f"Prescore route mismatch for {task}/{rid}")
            rows.append({"Task": task, "Route": route, "Observation": obs, "Model_ID": entry["Model_ID"],
                         "Model_SHA256": expected, "Protocol_ID": entry["Protocol_ID"], "Raw_Input_SHA256": pre["Raw_Input_SHA256"],
                         "Input_Record_SHA256": pre["Input_Record_SHA256"], "Source_ID": pre["Source_ID"],
                         "Hard_Gate": pre["Runtime_Status"], "Prescore_Receipt": pre_path.relative_to(ROOT).as_posix() + f":{line}",
                         "Source_Conditions_JSON": js(record.get("Source_Test_Conditions")),
                         "Source_Formulation": record.get("Formulation", ""), "Source_Cure_Schedule": record.get("Cure_Schedule", ""),
                         "Evidence_Receipt": record.get("Source_Evidence", ""), "Baseline_Receipt": (record.get("Comparator") or {}).get("evidence_id", ""),
                         "DOI": pre["DOI"], "Endpoint_Unit": pre["Endpoint_Unit"]})
    return rows


def prescore():
    rule = json_source(RULE_FILE)
    minimum = rule["Minimum_Groups"]
    registry, routes = catalog()
    training = observations(registry, routes)
    external = external_inputs(registry, routes)
    contract, members, assessments, external_components = [], [], [], []
    held_fields = ("Observation", "Route", "Task")
    for (task, route), components in routes.items():
        entry, roster, roster_source, manifest, bundle = registry[task]
        for role, tier in (("Modified", "Historical_Conditional"), ("Neat", "Unavailable"), ("Modified", "Unavailable"),
                           ("Reactive_Resin_Replacement", "Historical_Conditional"),
                           ("Reactive_Resin_Replacement", "Unavailable"), ("Unverified_Material_Role", "Unavailable")):
            if route_name(task, role, tier, routes) != route:
                continue
            scene = scenario(role, tier)
            ext = [r for r in external if (r["Task"], r["Route"], r["Observation"]["Material_Scenario"]) == (task, route, scene)]
            for component in components:
                rows = [training[(task, rid)] for rid in component.ids]
                selected = [r for r in rows if r["Material_Scenario"] == scene and r["Route"] == route]
                match = tier in TIERS
                axes = (*COMMON, *kinematic_axes(task), *(("Measured_Baseline",) if match else ()))
                geometry = group_geometry(selected, axes, minimum)
                fields = {"Rule_ID": rule["Rule_ID"], "Task": task, "Route": route, "Material_Scenario": scene,
                          "Model_ID": entry["Model_ID"], "Protocol_ID": entry["Protocol_ID"], "Component": component.name,
                          "Component_Prediction_Weight": component.weight}
                for r in rows:
                    members.append({**fields, "Record_ID": r["ID"], "Group_B_ID": r["Group"], "Baseline_Tier": r["Tier"],
                                    "Role": r["Categories"]["Role"],
                                    "Actual_Training_Route": r["Route"], "Actual_Material_Scenario": r["Material_Scenario"],
                                    "Used_In_Route_Scenario_Reference": r["Material_Scenario"] == scene and r["Route"] == route})
                for r in selected:
                    evidence = assess(r, selected, task, axes, geometry, minimum, held=True)
                    assessments.append({**fields, "Evaluation_Population": "Training_Group_Held_Descriptive",
                                        "Record_ID": r["ID"], "Group_B_ID": r["Group"], "Baseline_Tier": r["Tier"],
                                        "Baseline_Value": r["Baseline"], "Baseline_Record_ID": r["Baseline_Record_ID"], **evidence})
                for r in ext:
                    query = r["Observation"]
                    evidence = assess(query, selected, task, axes, geometry, minimum, held=False)
                    external_components.append({**{k: v for k, v in r.items() if k not in held_fields}, **fields,
                                                "Evaluation_Population": "P5_Prescore_External_Component", "Record_ID": query["ID"],
                                                "Baseline_Tier": query["Tier"], "Baseline_Value": query["Baseline"],
                                                "Baseline_Record_ID": query["Baseline_Record_ID"], **evidence})
                scales, q90, distance_groups, role_ref = geometry
                contract.append({**fields, "Model_SHA256": entry.get("Bundle_SHA256") or entry["Native_Manifest_SHA256"],
                                 "Full_Signed_Task_Member_Count": len(roster), "Component_Fit_Count": len(rows),
                                 "Component_Fit_Groups": n_groups(rows), "Route_Scenario_Member_Count": len(selected),
                                 "Route_Scenario_Group_B_Count": n_groups(selected),
                                 "Independent_Group_Coverage_JSON": js(dict(Counter(r["Group"] for r in selected))),
                                 "Route_Training_Baseline_Tiers_JSON": js({t: n_groups([r for r in selected if r["Tier"] == t])
                                                                             for t in (*sorted(TIERS), "Unavailable")}),
                                 "Signed_Roster": roster_source.relative_to(ROOT).as_posix(), "Signed_Bundle": bundle,
                                 "Signed_Release_Manifest": manifest.relative_to(ROOT).as_posix(),
                                 "Component_Artifact": component.artifact, "Component_SHA256": component.sha256,
                                 "Component_Raw_Ordered_Columns_JSON": js(component.input_columns),
                                 "Component_Selected_Ordered_Features_JSON": js(component.selected),
                                 "Component_Selected_Feature_Count": len(component.selected),
                                 "Training_Role_Support_JSON": js(role_ref), "Physical_Training_Q90": q90,
                                 "Physical_Threshold_Groups": distance_groups, "Physical_Axes_JSON": js(axes),
                                 "Physical_Training_Scale_JSON": js({a: number(x) for a, x in zip(axes, scales, strict=True)}),
                                 "Cone_Joint_Training_Support_JSON": js({
                                     str(q): {str(t): n_groups([r for r in selected if
                                             (r["Numbers"]["Heat_Flux_kW_m2"], r["Numbers"]["Thickness_mm"]) == (q, t)])
                                              for t in sorted({r["Numbers"]["Thickness_mm"] for r in selected
                                                               if r["Numbers"]["Heat_Flux_kW_m2"] == q and
                                                               r["Numbers"]["Thickness_mm"] is not None})}
                                     for q in sorted({r["Numbers"]["Heat_Flux_kW_m2"] for r in selected
                                                      if r["Numbers"]["Heat_Flux_kW_m2"] is not None})}) if task in CONE else "",
                                 "Baseline_Model_Term": component.baseline_term, "Native_Path": component.path,
                                 "External_Prescore_Rows": len(ext), "Strict_Independent_Preprediction_External_Rows": 0,
                                 "Audit_Status": "Not_Applicable" if not component.weight else "Confirmed_Compliant"
                                     if n_groups(selected) >= minimum else "Missing_Evidence",
                                 "Interpretation": "Zero-weight component retained for runtime scope" if not component.weight else
                                     "Descriptive route and scenario support; retain evidence gaps. No independent accuracy claim."})
    save_csv("F03_Final_Model_AD_Contract.csv", contract)
    save_csv("F03_AD_Component_Membership.csv", members)
    save_csv("F03_AD_External_Prescore_Component_Evidence.csv", external_components)
    seals = {n: digest(HERE / n) for n in ("F03_AD_Predeclared_Rules.json", "F03_Final_Model_AD_Contract.csv",
                                           "F03_AD_Component_Membership.csv", "F03_AD_External_Prescore_Component_Evidence.csv")}
    (HERE / "F03_AD_Prescore_Seal.json").write_text(js({"Files": seals, "External_Outcome_Files_Read": 0,
                                                       "Estimator_Fits": 0, "Inference_Calls": 0, "AD_Fits": 0}) + "\n",
                                                   encoding="utf-8")
    return assessments, external_components, contract


def review_scores(assessments, ext, contracts):
    seal = json.loads((HERE / "F03_AD_Prescore_Seal.json").read_text(encoding="utf-8"))
    for f, value in seal["Files"].items():
        require(digest(HERE / f) == value, f"Changed prescore artifact {f}")
    scores_path = B3 / "P549_Final_Research_External_Predictions.csv"
    scores = index(csv_source(scores_path))
    by_key = defaultdict(list)
    for record in ext:
        by_key[(record["Task"], record["Record_ID"])].append(record)
    require(len(scores) == 147 and set(scores) == set(by_key), "Prescore predictions and P549 score keys do not match")
    external = []
    for key, rows in by_key.items():
        active = [r for r in rows if r["Component_Prediction_Weight"] > 0]
        require(active, f"No prediction-effective component for {key}")
        score = scores[key]
        first = active[0]
        for r in rows:
            require(all(score[k] == r[k] for k in ("Model_ID", "Model_SHA256", "Protocol_ID", "Raw_Input_SHA256",
                                                  "Input_Record_SHA256", "DOI")), f"P549 join mismatch for {key}")
        statuses = {r["Domain"] for r in active}
        domain = next(s for s in ("Missing_Route_Reference", "Domain_Warning", "Incomplete_Core_Support",
                                  "Within_Observed_Support") if s in statuses)
        def union(field):
            return "|".join(sorted({v for r in active for v in r[field].split("|") if v}))
        residual = number(score["Residual_Prediction_Minus_Observed"])
        if first["Task"] != "UL94_V0":
            require(np.isclose(residual, float(score["Prediction"]) - float(score["Observed"])),
                    f"Non-original-unit score or residual for {key}")
        details = {r["Component"]: {"Status": r["Domain"], "Weight": r["Component_Prediction_Weight"],
                  "Physical_NN": r["Physical_Nearest_Distance"], "Physical_Q90": r["Physical_Training_Q90"],
                  "Main": json.loads(r["Role_Support_JSON"])["Main"],
                  "Curing": json.loads(r["Role_Support_JSON"])["Curing"],
                  "Cure_Temperature": json.loads(r["Physical_Range_JSON"])["Cure_Temp_C"],
                  "Loading": json.loads(r["Physical_Range_JSON"])["Loading_wtPct"],
                  "Cone_Joint": json.loads(r["Cone_Joint_Support_JSON"])} for r in rows}
        external.append({k: first[k] for k in ("Task", "Record_ID", "Route", "Material_Scenario", "Model_ID", "Protocol_ID",
                                                "Model_SHA256", "Raw_Input_SHA256", "Input_Record_SHA256", "Baseline_Tier",
                                                "Baseline_Value", "Baseline_Record_ID", "Source_ID", "DOI", "Endpoint_Unit",
                                                "Hard_Gate", "Prescore_Receipt", "Evidence_Receipt", "Baseline_Receipt")})
        external[-1].update(Evaluation_Population="P549_Paired_External_Endpoint", Domain=domain,
                            Warning_Reasons=union("Warning_Reasons"), Evidence_Gaps=union("Evidence_Gaps"),
                            Audit_Status="Potential_Risk" if domain == "Domain_Warning" else
                                "Missing_Evidence" if domain != "Within_Observed_Support" or union("Evidence_Gaps") else
                                "Confirmed_Compliant", Reference_Groups=min(r["Reference_Groups"] for r in active),
                            Component_Support_JSON=js(details), Prediction=score["Prediction"], Observed=score["Observed"],
                            Residual_Prediction_Minus_Observed=residual,
                            Absolute_Residual=abs(residual) if residual is not None else None,
                            Score_Receipt=score["Score_Receipt"],
                            Original_Historical_AD_Status=score["AD_Status"],
                            Development_Boundary=score["Evaluation_Boundary"])
    save_csv("F03_Training_And_External_AD_Evaluation.csv", [*external, *assessments])
    mechanical = []
    for task in ("TS_MPa", "FS_MPa"):
        selected = [r for r in external if r["Task"] == task]
        grouped = defaultdict(list)
        for r in selected:
            grouped[("Task", "All", r["Domain"])].append(r)
            grouped[("Route", r["Route"], r["Domain"])].append(r)
            grouped[("Route_And_Source", r["Route"] + "/" + r["Source_ID"], r["Domain"])].append(r)
        for (view, stratum, domain), block in grouped.items():
            err = np.array([r["Residual_Prediction_Minus_Observed"] for r in block])
            mechanical.append({"Task": task, "View": view, "Stratum": stratum, "Domain": domain, "N": len(block),
                               "Distinct_DOI": len({r["DOI"] for r in block}), "Mean_Signed_Error_MPa": np.mean(err),
                               "MAE_MPa": np.mean(np.abs(err)), "RMSE_MPa": np.sqrt(np.mean(err**2)),
                               "Min_Absolute_Residual_MPa": np.min(np.abs(err)), "Max_Absolute_Residual_MPa": np.max(np.abs(err)),
                               "Row_Keys": "|".join(r["Record_ID"] for r in block),
                               "Design_Boundary": "Descriptive only; route and source clustering; tiny cohort and development exposure."})
    save_csv("F03_TS_FS_Residual_By_AD.csv", mechanical)
    save_csv("F03_AD_Consumed_Inputs.csv", [{"Path": p, "SHA256": a, "Bytes": b} for p, (a, b) in sorted(INPUTS.items())])
    print(f"{len(contracts)} contracts; {len(assessments)} training Group-B-held component/scene cases; {len(external)} "
          f"scored external keys; {len(ext)} external component/scene cases; 0 fits; 0 inference calls")
    print(Counter((r["Task"], r["Domain"]) for r in external))


if __name__ == "__main__":
    review_scores(*prescore())
