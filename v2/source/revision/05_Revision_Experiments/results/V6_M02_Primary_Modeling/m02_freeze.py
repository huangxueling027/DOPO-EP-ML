"""Freeze the authorized M02 cohorts, revised views and main search before fitting."""
from collections import defaultdict
import copy
import csv
from datetime import datetime, timedelta, timezone
import io
import itertools
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
PREP = HERE.with_name("V6_Final_Modeling_Preparation")
ROOT = HERE.parents[3]
sys.path.insert(0, str(PREP))
import final_features as features
import final_folds as accepted


folds = accepted.prior
existing = features.prior
ABSOLUTE = {"LOI": (590, 125), "PHRR": (372, 103), "THR": (367, 101),
            "UL94_V0": (587, 125), "TS_MPa": (251, 62), "FS_MPa": (224, 53)}
THERMAL = {"Tg", "Char_yield"}
DELTA = set(existing.BASE_ENDPOINT)
SOURCE_LEDGER_TASKS = {"M02_Thermal_Ledger.csv": THERMAL, "M02_Delta_Ledger.csv": DELTA}
THERMAL_EVIDENCE = "M02_Thermal_Evidence.csv"
DELTA_EVIDENCE = "M02_Delta_Pairing_Evidence.csv"
ADMISSION_INPUTS = (*SOURCE_LEDGER_TASKS, THERMAL_EVIDENCE, DELTA_EVIDENCE, "m02_thermal.py", "m02_delta.py")
SCHEMA_FILE = accepted.MATRIX_SCHEMA
MATRICES_FILE = "V6_Model_Matrices.npz"
STATS_FILE = "V6_Fold_Statistics.csv"
INFO_SOURCE = "Paired_Info_Source_ABC"
THEORETICAL_COLUMNS = ("FR_Element_Profile_Unknown",
                       *(f"FR_Theoretical_{element}_wtPct" for element in existing.ELEMENTS),
                       *existing.ELEMENT_RATIOS)
ATMOSPHERE_COLUMNS = tuple(f"TGA_Atmosphere_{label}" for label in ("N2", "Air", "Other", "Unknown"))
MOLECULAR_PREFIXES = ("RDKit_", *(f"{mode}_" for mode in (*existing.FINGERPRINT_SIZE, *features.R3_BITS)))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value, *, indent=2):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


def write_rows(path, rows, columns):
    folds.write_csv(path, rows, columns)


def scene_for(task):
    return "Pred-C" if task in DELTA else "Pred-A"


def view_columns(task, view, scope, scene, *, bde=False):
    columns = features.view_columns(task, view, scope, scene, bde=bde)
    if scope == "molecular_only":
        return columns
    if view == "formulation_only":
        columns = tuple(name for name in columns if name not in {
            f"{role}_Structure_Unknown" for role in existing.ROLE_NAMES})
    structured = list(THEORETICAL_COLUMNS)
    if view.endswith("_interaction"):
        structured.extend(features.INTERACTION_COLUMNS)
    if existing.BASE_ENDPOINT.get(task, task) == "Char_yield":
        structured.extend(ATMOSPHERE_COLUMNS)
    return tuple(dict.fromkeys((*columns, *structured)))


def atmosphere_features(conditions):
    value = str(conditions.get("atmosphere", "")).strip().casefold().replace("₂", "2")
    label = {"n2": "N2", "nitrogen": "N2", "air": "Air"}.get(value)
    if label is None:
        label = "Unknown" if value in {"", "unknown", "unreported", "not reported", "unspecified", "none", "na", "n/a"} else "Other"
    return {column: int(column == f"TGA_Atmosphere_{label}") for column in ATMOSPHERE_COLUMNS}


def check_targets(rows, groups):
    thermal = folds.keyed_rows(folds.read_csv(HERE / THERMAL_EVIDENCE), "Record_ID", "Task")
    delta = folds.keyed_rows(folds.read_csv(HERE / DELTA_EVIDENCE), "Record_ID", "Task")
    if {key for key, row in delta.items() if row["Admission"] == "Yes"} != {
            key for key, row in rows.items() if key[1] in DELTA and row["Formal_Admission"] == "Yes"}:
        raise ValueError("Delta evidence and ledger have different admitted keys")
    if {key for key, row in thermal.items() if row["Formal_Admission"] == "Yes"} != {
            key for key, row in rows.items() if key[1] in THERMAL and row["Formal_Admission"] == "Yes"}:
        raise ValueError("Thermal evidence and ledger have different admitted keys")
    for (record, task), row in rows.items():
        if not folds.is_yes(row["Formal_Admission"]):
            continue
        target = existing.numeric(row["Target_Usable"])
        if target is None:
            raise ValueError(f"Admitted nonfinite target: {record}/{task}")
        if task in DELTA:
            proof = delta[record, task]
            baseline = row["Baseline_Record_ID"]
            modified_value, baseline_value, recomputed = (existing.numeric(proof[x]) for x in
                ("Final_Modified_Value", "Final_Baseline_Value", "Recomputed_Delta"))
            if (row["Role"] == "Neat" or row["Pred_C"] != "Yes" or not baseline or baseline == record
                    or groups.get(baseline) != groups[record] or proof["Candidate_Control"] != baseline
                    or proof["Pair_Group_Check"] != "Same_Frozen_Group" or proof["Audit_Status"] != "Confirmed_Compliant"
                    or not proof["Pair_Evidence_Locators"]):
                raise ValueError(f"Incompatible Delta baseline or scenario: {record}/{task}")
            if (None in (modified_value, baseline_value, recomputed)
                    or not math.isclose(target, modified_value - baseline_value, rel_tol=1e-12, abs_tol=1e-9)
                    or not math.isclose(recomputed, target, rel_tol=1e-12, abs_tol=1e-9)
                    or not folds.same_number(row["Baseline_Value"], proof["Final_Baseline_Value"])):
                raise ValueError(f"Inconsistent signed Delta target: {record}/{task}")
        elif task in THERMAL:
            proof = thermal[record, task]
            known = json.loads(row["Conditions_JSON"] or "{}")
            if (proof["Primary_Cohort"] != row["Condition_Stratum"] or not row["Condition_Stratum"]
                    or known != json.loads(proof["Conditions_JSON"])):
                raise ValueError(f"Thermal evidence differs from frozen protocol: {record}/{task}")
            if task == "Tg" and known.get("criterion") != "tan_delta_peak":
                raise ValueError(f"Incompatible DMA endpoint: {record}/{task}")
            if task == "Char_yield" and (existing.numeric(known.get("temperature_C")) != 700
                                         or not atmosphere_features(known)["TGA_Atmosphere_N2"]):
                raise ValueError(f"Incompatible CY700 endpoint or atmosphere: {record}/{task}")


def compose_ledger(groups):
    accepted_rows = folds.read_csv(PREP / accepted.LEDGER_FILE)
    keys = ("Record_ID", "Task")
    source = folds.keyed_rows(accepted_rows, *keys)
    for filename, tasks in SOURCE_LEDGER_TASKS.items():
        refreshed = folds.keyed_rows(folds.read_csv(HERE / filename), *keys)
        needed = {key for key in source if key[1] in tasks}
        if set(refreshed) != needed or any(set(row) != set(accepted_rows[0]) for row in refreshed.values()):
            raise ValueError(f"Unexpected task population or ledger fields in {filename}")
        for key, row in refreshed.items():
            if row["Group_B_ID"] != source[key]["Group_B_ID"]:
                raise ValueError(f"Proposed Group-B change for {key}")
            if key[1] in DELTA and source[key]["Formal_Admission"] == "Yes" and row["Formal_Admission"] != "Yes":
                raise ValueError(f"Previously proven Delta pairing removed: {key}")
        source.update(refreshed)
    check_targets(source, groups)
    formal = folds.check_admissions(source, groups)
    for task, counts in ABSOLUTE.items():
        rows = formal[task]
        if (len(rows), len({row["Group_B_ID"] for row in rows})) != counts:
            raise ValueError(f"Frozen absolute cohort changed: {task}")
    write_rows(HERE / accepted.LEDGER_FILE, source.values(), tuple(accepted_rows[0]))
    return source, formal


def revised_feature_row(row, ledger, groups):
    out = dict(row, Formal_Admission=ledger["Formal_Admission"])
    task = ledger["Task"]
    endpoint = existing.BASE_ENDPOINT.get(task, task)
    for name in ("Thickness_mm", "Heat_Flux_kW_m2"):
        value = existing.numeric(ledger.get(name))
        value = value if name in existing.FIELD_CONDITIONS.get(endpoint, ()) and value is not None and value > 0 else None
        out[name], out[f"{name}_Unknown"] = value, int(value is None)
    if task in DELTA and endpoint in existing.CONES and out["Formal_Admission"] == "Yes":
        if out["Thickness_mm"] is None or out["Heat_Flux_kW_m2"] is None:
            raise ValueError(f"Admitted Delta cone has missing source conditions: {row['Record_ID']}/{task}")
    baseline = existing.baseline_for_task(ledger, groups)
    if not (folds.is_yes(ledger["Pred_B_Conditional"]) and ledger["Baseline_Evidence_IDs"]):
        baseline = None
    out["Verified_Preknown_Baseline"] = baseline
    lineage = json.loads(out["Evidence_Lineage_JSON"])
    lineage["Baseline_Evidence"] = ledger["Baseline_Evidence_IDs"] if baseline is not None else ""
    out["Evidence_Lineage_JSON"] = json.dumps(lineage, ensure_ascii=False, sort_keys=True)
    features.append_conditions(out, ledger)
    if endpoint == "Char_yield":
        out.update(atmosphere_features(json.loads(ledger["Conditions_JSON"] or "{}")))
    return out


def molecular_cache(archive, schemas, feature_rows):
    """Recover the accepted descriptor and fingerprint columns by chemistry key."""
    cache = {}
    for task, schema in schemas.items():
        block = archive[task]
        for role in existing.ROLE_NAMES:
            columns = [(name[len(role)+1:], i) for i, name in enumerate(schema["Columns"])
                       if name.startswith(tuple(f"{role}_{p}" for p in MOLECULAR_PREFIXES))]
            for i, record in enumerate(schema["Record_ID"]):
                key = feature_rows[record, task].get(f"{role}_Key")
                if key and key not in cache:
                    cache[key] = {name: block[i, j] for name, j in columns}
    return cache


def revised_matrix(formals, columns, chemistry):
    molecular = {col: col.split("_", 1) for col in columns
                 if col.startswith(tuple(f"{role}_{p}" for role in existing.ROLE_NAMES for p in MOLECULAR_PREFIXES))}
    matrix = np.full((len(formals), len(columns)), np.nan, dtype=np.float64)
    for i, row in enumerate(formals):
        for j, col in enumerate(columns):
            if col in molecular:
                role, descriptor = molecular[col]
                key = row.get(f"{role}_Key")
                if key:
                    matrix[i, j] = chemistry[key][descriptor]
            else:
                value = existing.numeric(row.get(col))
                if value is not None:
                    matrix[i, j] = value
    return matrix


def updated_schema(task, old, formals):
    meta = copy.deepcopy(old)
    for arm, data in meta["Arms"].items():
        label, view, scope = arm.split("/")
        data["columns"] = view_columns(task, view, scope, label if label == "Pred-B" else scene_for(task),
                                       bde=(label == "BDE_With"))
    if task in ABSOLUTE:
        if any(set(arm["columns"]) - set(meta["Columns"]) for arm in meta["Arms"].values()):
            raise ValueError(f"Absolute numeric block would require new values: {task}")
        return meta
    columns = list(dict.fromkeys((*old["Columns"], *(c for data in meta["Arms"].values() for c in data["columns"]))))
    meta.update(Columns=columns, Record_ID=[r["Record_ID"] for r in formals], Shape=[len(formals), len(columns)],
                Row_Indexes={"preknown_baseline": [i for i, r in enumerate(formals)
                                                 if existing.numeric(r["Verified_Preknown_Baseline"]) is not None],
                             "vetted_BDE": [i for i, r in enumerate(formals)
                                            if existing.numeric(r["BDE_Aux_kJ_mol"]) is not None]})
    return meta


def freeze_features(ledger, groups):
    raw = folds.read_csv(PREP / accepted.FEATURE_FILE)
    prior_rows = folds.keyed_rows(raw, "Record_ID", "Task")
    if set(prior_rows) != set(ledger):
        raise ValueError("Accepted features have incompatible task keys")
    rows = {key: row if key[1] in ABSOLUTE else revised_feature_row(row, ledger[key], groups)
            for key, row in prior_rows.items()}
    schema = read_json(PREP / SCHEMA_FILE)
    with np.load(PREP / MATRICES_FILE, allow_pickle=False) as archive:
        selected = defaultdict(list)
        for key, row in rows.items():
            if folds.is_yes(row["Formal_Admission"]):
                selected[key[1]].append(row)
        chemistry = molecular_cache(archive, schema["Tasks"], prior_rows)
        arrays = {}
        for task, old in schema["Tasks"].items():
            revised = updated_schema(task, old, selected[task])
            schema["Tasks"][task] = revised
            arrays[task] = archive[task] if task in ABSOLUTE else revised_matrix(selected[task], revised["Columns"], chemistry)
            if revised["Record_ID"] != [r["Record_ID"] for r in selected[task]]:
                raise ValueError(f"Numeric matrix record ordering disagrees with features: {task}")
        with (HERE / MATRICES_FILE).open("wb") as stream:
            np.savez_compressed(stream, **arrays)
    schema["Condition_Parity"] = "Conditions-only and Combined share formulation, legitimate theoretical composition, ratios and prescribed test conditions per view."
    write_json(HERE / SCHEMA_FILE, schema, indent=None)
    write_rows(HERE / accepted.FEATURE_FILE, rows.values(), (*raw[0], *ATMOSPHERE_COLUMNS))
    return rows, schema


def keep_frozen_lines(source, destination, revised, columns):
    """Retain the six existing tasks' serialized memberships with original line endings."""
    frozen = {task.encode("ascii") for task in ABSOLUTE}
    with source.open("rb") as before, destination.open("wb") as out:
        out.write(next(before))
        for line in before:
            if line.partition(b",")[0] in frozen:
                out.write(line)
        with io.TextIOWrapper(out, encoding="utf-8", newline="") as wrapper:
            csv.DictWriter(wrapper, fieldnames=columns).writerows(revised)


def revised_stratum(row):
    if row["Task"] != "Delta_CY":
        return row["Condition_Stratum"]
    conditions = json.loads(row["Conditions_JSON"] or "{}")
    if existing.numeric(conditions.get("temperature_C")) != 700:
        raise ValueError(f"Delta_CY lacks an admitted 700 C endpoint: {row['Record_ID']}")
    atmosphere = atmosphere_features(conditions)
    if atmosphere["TGA_Atmosphere_N2"]:
        return "CY700_N2_Paired_as_reported"
    if atmosphere["TGA_Atmosphere_Air"]:
        return "CY700_Air_Paired_as_reported"
    value = str(conditions.get("atmosphere", "")).strip().casefold()
    return f"CY700_Matched_Atmosphere_{value}" if atmosphere["TGA_Atmosphere_Other"] else "CY700_Matched_Atmosphere_Unknown"


def freeze_folds(formal, groups, feature_rows, external_ids):
    previous = folds.read_csv(PREP / accepted.FEASIBILITY_FILE)
    decisions = [row for row in previous if row["Task"] in ABSOLUTE]
    members, stats = [], []
    for task in folds.TASKS:
        if task in ABSOLUTE:
            continue
        strata = defaultdict(list)
        for row in formal[task]:
            strata[revised_stratum(row)].append(row)
        for stratum, cohort in sorted(strata.items()) if strata else [("", [])]:
            m, s = len(members), len(stats)
            result = accepted.collect(task, accepted.PRIMARY, stratum, cohort, groups, groups, members, stats)
            decisions.append(result)
            if result["Audit_Status"] == "Confirmed_Compliant":
                decisions.append(dict(result, Analysis_Set=INFO_SOURCE))
                members.extend([dict(row, Analysis_Set=INFO_SOURCE) for row in members[m:]])
                stats.extend([dict(row, Analysis_Set=INFO_SOURCE) for row in stats[s:]])
        if task in existing.BASELINE_TASKS:
            paired = [row for row in formal[task] if existing.numeric(
                feature_rows[row["Record_ID"], task]["Verified_Preknown_Baseline"]) is not None]
            decisions.append(accepted.collect(task, "Paired_Pred_AB", "", paired, groups, groups, members, stats))
    keep_frozen_lines(PREP / accepted.FOLD_FILE, HERE / accepted.FOLD_FILE, members, folds.FOLD_MEMBER_FIELDS)
    keep_frozen_lines(PREP / STATS_FILE, HERE / STATS_FILE, stats, folds.FOLD_STAT_FIELDS)
    write_rows(HERE / accepted.FEASIBILITY_FILE, decisions, tuple(previous[0]))
    actual = folds.read_csv(HERE / accepted.FOLD_FILE)
    formal_keys = {(row["Record_ID"], task): row for task, cohort in formal.items() for row in cohort}
    checked = accepted.confirm_memberships(actual, formal_keys, feature_rows, external_ids)
    for row in actual:
        record, task = row["Record_ID"], row["Task"]
        if row["Group_B_ID"] != groups[record] or (row["Analysis_Set"] in {accepted.PRIMARY, INFO_SOURCE}
                                                  and row["Split_Group_ID"] != groups[record]):
            raise ValueError(f"Frozen member mapping differs from final Group-B: {record}/{task}")
    return decisions, actual, checked


def candidate_menu(rows, groups, families):
    low = max(2, min(16, rows // 5, groups))
    wide = rows >= 160 and groups >= 35
    high = max(low + 1, min(96 if wide else 48, rows // 3, 2 * groups))
    medium = (low + high) // 2
    morgan = "full" if wide else "compact"
    view_k = (("descriptors", None), (morgan, low), (morgan, high), ("maccs_descriptors", medium))
    return [{"View": view, "K_Max_Ranked_Numeric": k, "Family": family, "Parameter_Option": option}
            for (view, k), (family, option) in itertools.product(
                view_k, ((f, i) for f, options in families.items() for i in range(len(options))))]


def verify_views(schema):
    checked = 0
    for task, info in schema["Tasks"].items():
        arms = info["Arms"]
        for arm, spec in arms.items():
            columns = set(spec["columns"])
            if not columns <= set(info["Columns"]) or len(columns) != len(spec["columns"]):
                raise ValueError(f"Invalid frozen columns: {task}/{arm}")
            if any(c.startswith("Reported_Planned_") for c in columns) or columns & {"DOI", "Record_ID", "Target_Usable", *folds.TASKS}:
                raise ValueError(f"Target, metadata or raw composition entered a model arm: {task}/{arm}")
            label, view, scope = arm.split("/")
            if ("Verified_Preknown_Baseline" in columns) != (label == "Pred-B") or (
                    "BDE_Aux_kJ_mol" in columns) != (label == "BDE_With"):
                raise ValueError(f"Incompatible baseline or BDE feature: {task}/{arm}")
            if scope == "conditions_only":
                combined = set(arms[f"{label}/{view}/combined"]["columns"])
                molecular = set(arms.get(f"{scene_for(task)}/{view}/molecular_only", {"columns": []})["columns"])
                extras = {"BDE_Aux_kJ_mol"} if label == "BDE_With" else set()
                if not (set(THEORETICAL_COLUMNS) <= columns <= combined and combined - columns - extras <= molecular):
                    raise ValueError(f"Structured feature mismatch: {task}/{arm}")
            checked += 1
    return checked


def freeze_search(decisions, actual, checked, schema, m07, prior_config, observed_admission_hashes):
    family = prior_config["Family_Definitions"]
    outer = defaultdict(set)
    for row in actual:
        if row["Analysis_Set"] == accepted.PRIMARY and row["Split_Role"] == "outer_test":
            outer[row["Task"], row["Condition_Stratum"]].add(row["Record_ID"])
    cases, held = [], []
    for row in decisions:
        if row["Analysis_Set"] != accepted.PRIMARY:
            continue
        task, stratum = row["Task"], row["Condition_Stratum"]
        identity = {"Task": task, "Analysis_Set": accepted.PRIMARY, "Condition_Stratum": stratum}
        if row["Audit_Status"] != "Confirmed_Compliant":
            held.append({**identity, "Rows": int(row["Rows"]), "Groups": int(row["Groups"]),
                         "Reason_Or_Disposition": row["Reason_Or_Disposition"]})
            continue
        n_rows, n_groups = map(int, (row["Min_inner_train_Rows"], row["Min_inner_train_Groups"]))
        menu = candidate_menu(n_rows, n_groups, family["Classification" if task == "UL94_V0" else "Regression"])
        main = sorted({f"{scene_for(task)}/{c['View']}/combined" for c in menu})
        block = schema["Tasks"][task]
        if len(outer[task, stratum]) != int(row["Rows"]) or not outer[task, stratum] <= set(block["Record_ID"]):
            raise ValueError(f"Primary membership cannot be represented exactly: {task}/{stratum}")
        if any(block["Arms"][arm]["row_index"] != "all" for arm in main):
            raise ValueError(f"Primary arms have inconsistent record eligibility: {task}/{stratum}")
        cases.append({**identity, "Min_Inner_Train_Rows": n_rows, "Min_Inner_Train_Groups": n_groups,
                      "Candidates": menu, "Frozen_Matrix_Arms": main,
                      "Candidate_Assessments_Per_Arm": 25 * len(menu),
                      "Base_Estimator_Fits_Per_Arm_Before_Refit_And_Calibration":
                          25 * sum(3 if c["Family"] == "SoftVote" else 1 for c in menu)})
    if set(outer) != {(r["Task"], r["Condition_Stratum"]) for r in cases} or set(folds.TASKS) != {
            r["Task"] for r in (*cases, *held)}:
        raise ValueError("Not every primary fold and every declared task has a prespecified decision")
    now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    inputs = (accepted.LEDGER_FILE, accepted.GROUP_FILE, accepted.FEATURE_FILE, accepted.FOLD_FILE,
              accepted.FEASIBILITY_FILE, STATS_FILE, SCHEMA_FILE, MATRICES_FILE, "m02_freeze.py", *ADMISSION_INPUTS)
    bound = {name: accepted.sha256(HERE / name) for name in inputs}
    if observed_admission_hashes != {name: bound[name] for name in ADMISSION_INPUTS}:
        raise ValueError("Evidence artifacts changed while assembling the M02 freeze")
    upstream = dict(prior_config["Reused_Implementation_SHA256"])
    for name in ("final_features.py", "final_folds.py", accepted.LEDGER_FILE, accepted.GROUP_FILE,
                 accepted.FOLD_FILE, SCHEMA_FILE, MATRICES_FILE, accepted.FEATURE_FILE):
        path = PREP / name
        upstream[path.relative_to(ROOT).as_posix()] = accepted.sha256(path)
    selection = dict(prior_config["Candidate_Selection"])
    selection["Tie_Rule"] = "Within 1e-12 of best score, choose smaller configured K (ALL after finite K), then listed candidate order."
    if m07["Source_Hashes"] != prior_config["External_Admission_M07"]["Source_Hashes"]:
        raise ValueError("M07 frozen source hashes have changed")
    config = {"Version": "V6_M02_Primary_Search_Freeze_2", "Frozen_At": now,
              "Execution_Status": "Conditionally_Authorized_Pending_Local_Preflight", "Seed": prior_config["Seed"],
              "Random_Estimator_Threads": prior_config["Random_Estimator_Threads"],
              "Bound_Input_Artifact_SHA256": bound,
              "Reused_Implementation_SHA256": upstream,
              "AP13_Training_Source_SHA256": accepted.sha256(features.DERIVED),
              "Historical_Training_Source_SHA256": accepted.sha256(features.FROZEN),
              "Verified_Actual_Fold_Cases": checked, "Verified_Primary_Fold_Cases": len(cases),
              "Checked_Matrix_View_Arm_Bindings": verify_views(schema), "Family_Definitions": family,
              "Candidate_Selection": selection, "Cases": cases, "Held_Without_Feasible_Folds": held,
              "Search_Scope": "Primary Group-B nested 5x5. Combined without BDE. Pred-A for absolute endpoints and Pred-C for Delta.",
              "Feature_Menu_Rule": "Descriptors use ALL eligible low-dimensional numeric columns. The chosen Morgan view varies K by training capacity. MACCS with descriptors uses intermediate K. All family options cross every selected view/K pair. Wide ALL is excluded to keep correlated fingerprint dimensionality and fit cost bounded.",
              "Information_Source_Contract": "Where feasible, Conditions-only, Molecular-only and Combined use the same record and fold rows and each uses the same candidate menu size. No M02 fit for comparison arms.",
              "Paired_Pred_AB_Contract": "Preknown matched real baselines remain restricted to Pred-B on the same row indexes and folds as its Pred-A comparison. No M02 fit for comparison arms.",
              "Budget": {"Candidate_Assessments": sum(c["Candidate_Assessments_Per_Arm"] for c in cases),
                         "Constituent_Fits_Before_Outer_Refits": sum(c["Base_Estimator_Fits_Per_Arm_Before_Refit_And_Calibration"] for c in cases),
                         "Outer_Refits": 5 * len(cases)},
              "External_Admission_M07": {**m07, "Frozen_At": now}}
    write_json(HERE / accepted.FREEZE_FILE, config)
    return config


def main():
    if (HERE / accepted.FREEZE_FILE).exists() or (HERE / "M02_Formal_Run").exists():
        raise FileExistsError("This M02 freeze or formal run already exists. Preserve the version.")
    prior_config = read_json(PREP / accepted.FREEZE_FILE)
    for filename, digest in prior_config["Bound_Input_Artifact_SHA256"].items():
        if accepted.sha256(PREP / filename) != digest:
            raise ValueError(f"Accepted source artifact changed: {filename}")
    observed_admission_hashes = {name: accepted.sha256(HERE / name) for name in ADMISSION_INPUTS}
    group_file = PREP / accepted.GROUP_FILE
    groups = {row["Record_ID"]: row["Group_B_ID"] for row in folds.read_csv(group_file)}
    external_ids, m07 = accepted.external_freeze(groups)
    ledger, formal = compose_ledger(groups)
    shutil.copyfile(group_file, HERE / accepted.GROUP_FILE)
    feature_rows, schema = freeze_features(ledger, groups)
    decisions, actual, checked = freeze_folds(formal, groups, feature_rows, external_ids)
    config = freeze_search(decisions, actual, checked, schema, m07, prior_config, observed_admission_hashes)
    print(f"Frozen {len(config['Cases'])} primary cohorts. 12 task decisions. No estimator fitted.")
    for row in decisions:
        if row["Analysis_Set"] == accepted.PRIMARY:
            print(row["Task"], row["Condition_Stratum"], row["Rows"], row["Groups"], row["Audit_Status"],
                  row["Reason_Or_Disposition"], sep="\t")


if __name__ == "__main__":
    main()
