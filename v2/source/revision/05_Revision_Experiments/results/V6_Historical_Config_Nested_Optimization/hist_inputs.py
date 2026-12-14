"""Static historical feature and measured baseline inputs using only frozen V6 records."""
from collections import Counter
import csv
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FROZEN = HERE.with_name("V6_Final_Frozen_Modeling_Data")
TARGETED = HERE.with_name("V6_Targeted_Model_Optimization")
sys.path[:0] = [str(TARGETED), str(FROZEN)]
import targeted_baseline as previous
import targeted_features as chemistry

ADDITIONS = HERE / "Historical_Feature_Additions.csv"
BASELINES = HERE / "Historical_Baseline_Eligibility.csv"
PROVENANCE = HERE / "Historical_Feature_Provenance.csv"
SUMMARY = HERE / "Historical_Baseline_Coverage.csv"
BASE_COL = "Historical_Matched_Baseline"
BASE_FLAGS = ("Historical_Baseline_Strict", "Historical_Baseline_Conditional",
              "Historical_Baseline_Available")
EXPECTED = {"LOI": 599, "PHRR": 406, "THR": 397, "UL94_V0": 580, "Tg": 336, "TS_MPa": 256,
            "Char_yield": 196, "FS_MPa": 228, "Delta_LOI": 468, "Delta_PHRR": 289,
            "Delta_THR": 283, "Delta_CY": 148}
ABSOLUTE = {delta: endpoint for endpoint, delta in previous.DELTA.items()}
ALLOWED_STRATA = {"Strict_Preknown", "Historical_Conditional"}
TargetedFoldFeatureSelection = chemistry.TargetedFoldFeatureSelection


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def keyed(rows):
    keys = {(row["Task"], row["Record_ID"]): row for row in rows}
    if len(keys) != len(rows):
        raise ValueError("Dataset has repeated task-record identifiers")
    return keys


def baseline_entry(row, old, raw, ledger):
    task, rid = row["Task"], row["Record_ID"]
    base = ABSOLUTE.get(task, task)
    endpoint = previous.BASELINE[base]
    raw_field = f"EP_matrix_{endpoint}" if endpoint else ""
    old = old or {}
    recorded_control = row["Baseline_Record_ID"] if task in ABSOLUTE else old.get("Baseline_Record_ID", "")
    old_control = old.get("Baseline_Record_ID", "")
    control = ledger.get((base, recorded_control))
    observed = previous.finite(raw.get(raw_field))
    approved = old.get("Pair_Admission") == "Yes"
    protocol_conflict = old.get("Known_Protocol_Differences", "")
    raw_lineage = "Frozen absolute baseline qualification + directly recorded EP_matrix input"
    if task in ABSOLUTE:
        raw_lineage = "Frozen Delta comparator + absolute baseline qualification + directly recorded EP_matrix input"
    stratum, decision = "Unavailable", "No_Eligible_Recorded_Baseline"
    if endpoint is None:
        stratum, decision = "Not_Applicable", "UL94_No_Scientifically_Defined_Baseline_Arm"
    elif row["Role"] != "Modified":
        decision = "Neat_Self_Target_Masked" if row["Role"] == "Neat" else "Modified_Role_Not_Confirmed"
    elif not approved:
        decision = old.get("Status", decision)
    elif protocol_conflict:
        decision = "Known_Noncomparable_Protocol_" + protocol_conflict
    elif observed is None or not previous.matches(observed, old.get("Baseline_Value")):
        decision = "Direct_Measured_Baseline_Value_Unavailable_Or_Conflicting"
    elif recorded_control and (not control or previous.identity_conflict(row, control)):
        decision = "Control_Identity_Conflict_Or_Not_Frozen"
    elif task in ABSOLUTE and (
            not recorded_control or recorded_control != old_control or not row.get("Pair_Provenance")
            or not previous.matches(observed, row.get("Baseline_Value"))):
        decision = "Delta_No_Exact_Frozen_Matched_Comparator_And_Measured_Value"
    else:
        stratum = "Strict_Preknown" if old.get("Prior_Frozen_Pred_B") == "Yes" else "Historical_Conditional"
        decision = "Eligible_Only_If_Independently_Measured_And_Available_On_Prediction"
    return {"Task": task, "Record_ID": rid, "Group_B_ID": row["Group_B_ID"],
            "Baseline_Value": observed if stratum in ALLOWED_STRATA else "",
            "Evidence_Stratum": stratum, "Baseline_Eligibility_Reason": decision,
            "Role": row["Role"], "Reference": row["Reference"], "DOI": row.get("DOI", ""),
            "Baseline_Record_ID": recorded_control,
            "Measured_Field": raw_field, "Measured_Raw_Value": raw.get(raw_field, ""),
            "Prior_Baseline_Decision": old.get("Status", ""), "Prior_Frozen_Pred_B": old.get("Prior_Frozen_Pred_B", ""),
            "Prior_Evidence_Tier": old.get("Evidence_Tier", ""), "Prior_Protocol_Differences": protocol_conflict,
            "Unresolved_Protocol_Fields": old.get("Unresolved_Protocol_Fields", ""),
            "Frozen_Delta_Pair_Provenance": row.get("Pair_Provenance", "") if task in ABSOLUTE else "",
            "Evidence": row.get("Evidence", ""), "Source_Contract": raw_lineage}


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Cannot export empty required artifact {path}")
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def additions_for(rows):
    """Reuse previously verified exact feature values and compute only uncovered frozen keys."""
    existing = keyed(read_csv(TARGETED / "Feature_Additions.csv"))
    canonical = chemistry.structure_options()
    observed = []
    for row in rows:
        key = (row["Task"], row["Record_ID"])
        if key in existing:
            entry = {"Task": key[0], "Record_ID": key[1]}
            entry.update({column: chemistry.prior.numeric(existing[key][column]) for column in chemistry.ADDED})
        else:
            values = chemistry.make_feature_row(row, canonical)
            entry = {"Task": key[0], "Record_ID": key[1], **values}
        observed.append(entry)
    return observed


def prepare_inputs():
    ledger = keyed(read_csv(FROZEN / "V6_Final_Task_Eligibility.csv"))
    formal = {key: row for key, row in ledger.items() if row["Formal_Admission"] == "Yes"}
    if Counter(task for task, _ in formal) != EXPECTED:
        raise ValueError("Frozen formal task counts changed")
    database = {r["Record_ID"]: r for r in read_csv(FROZEN / "data_v6_final_frozen.csv")}
    if len(database) != 599 or len({r["Reference"] for r in database.values()}) != 130:
        raise ValueError("Original record count or reference count changed")
    old = keyed(read_csv(TARGETED / "Baseline_Eligibility.csv"))
    baselines = [baseline_entry(row, old.get((ABSOLUTE.get(task, task), rid)), database[rid], ledger)
                 for (task, rid), row in formal.items()]
    values = keyed([r for r in read_csv(FROZEN / "V6_Final_Task_Feature_Values.csv")
                    if r["Formal_Admission"] == "Yes"])
    if values.keys() != formal.keys():
        raise ValueError("Deterministic feature inputs do not cover approved formal keys")
    added = additions_for(list(values.values()))
    counts = Counter(c for row in added for c in chemistry.ADDED if row[c] is not None)
    counts.update(c for row in values.values() for c in chemistry.THEORETICAL_INTERACTIONS
                  if chemistry.prior.numeric(row.get(c)) is not None)
    sources = [chemistry.provenance_row(c, counts) for c in (*chemistry.ADDED, *chemistry.THEORETICAL_INTERACTIONS)]
    comparison = []
    for task, n in EXPECTED.items():
        for tier in ("Strict_Preknown", "Historical_Conditional", "Unavailable", "Not_Applicable"):
            cohort = [row for row in baselines if row["Task"] == task and row["Evidence_Stratum"] == tier]
            if cohort:
                comparison.append({"Task": task, "Evidence_Stratum": tier, "Rows": len(cohort),
                                   "Groups": len({r["Group_B_ID"] for r in cohort}), "Formal_Task_Rows": n})
    for path, rows in ((BASELINES, baselines), (ADDITIONS, added), (PROVENANCE, sources), (SUMMARY, comparison)):
        write_csv(path, rows)
        if len(read_csv(path)) != len(rows):
            raise ValueError(f"Row count failed on readback of {path}")
    inputs = read_input_tables()
    if set(inputs["features"].index) != formal.keys() or set(inputs["baseline"].index) != formal.keys():
        raise ValueError("Output feature keys failed readback")
    print(f"Verified four static historical input tables across {len(formal):,} approved keys", flush=True)
    return inputs


def read_input_tables():
    added = pd.read_csv(ADDITIONS, encoding="utf-8-sig", dtype={"Task": str, "Record_ID": str})
    baselines = pd.read_csv(BASELINES, encoding="utf-8-sig", keep_default_na=False, dtype=str)
    added = added.set_index(["Task", "Record_ID"], verify_integrity=True)
    baselines = baselines.set_index(["Task", "Record_ID"], verify_integrity=True)
    if tuple(added.columns) != chemistry.ADDED or set(added.index) != set(baselines.index):
        raise ValueError("Duplicate, missing, or illegally renamed historical inputs")
    if Counter(added.index.get_level_values("Task")) != EXPECTED:
        raise ValueError("Historical input tables do not precisely cover the approved tasks")
    return {"features": added, "baseline": baselines}


def baseline_frame(task, ids, input_tables):
    baselines = input_tables["baseline"].loc[task].loc[list(ids)]
    numeric = pd.to_numeric(baselines["Baseline_Value"], errors="coerce")
    strict = baselines["Evidence_Stratum"].eq("Strict_Preknown")
    conditional = baselines["Evidence_Stratum"].eq("Historical_Conditional")
    if not numeric.notna().equals(strict | conditional) or np.isinf(numeric).any():
        raise ValueError(f"Improperly masked measured baseline in {task}")
    return pd.DataFrame({BASE_COL: numeric, BASE_FLAGS[0]: strict.astype(float),
                         BASE_FLAGS[1]: conditional.astype(float), BASE_FLAGS[2]: (strict | conditional).astype(float)},
                        index=list(ids))


def baseline_strata(task, ids, input_tables):
    return input_tables["baseline"].loc[task].loc[list(ids), "Evidence_Stratum"]


def make_selector(columns, classified):
    return TargetedFoldFeatureSelection(columns, k=len(columns), classification=classified)


def allowed_restorations(case, view):
    if view in {"formulation_only", "ap13_low_dim"}:
        return ()
    advanced = str(case["Descriptors"]).strip().casefold() == "advanced"
    use_v7 = case["Use_V7"] is True or str(case["Use_V7"]).casefold() in {"yes", "true", "1"}
    return tuple(column for column in chemistry.ADDED
                 if (column not in chemistry.ROLE_ADDITIONS or advanced)
                 and (column not in chemistry.LOAD_ADDITIONS or use_v7))


def case_frames(case, archive, schema, ids, input_tables):
    task = case["Task"]
    prefix = "Pred-C" if task.startswith("Delta_") else "Pred-A"
    views = dict.fromkeys(c["View"] for c in case["Registry"].values())
    numeric = input_tables["features"].loc[task].loc[list(ids)]
    frames = {}
    for view in views:
        frame = chemistry.features.arm_frame(task, f"{prefix}/{view}/combined", archive, schema).loc[list(ids)]
        replacements = list(allowed_restorations(case, view))
        frame = pd.concat((frame, numeric.loc[:, replacements]), axis=1)
        prohibited = re.compile(r"baseline|ep_matrix|target|record_id|doi|bde", re.I)
        if not frame.columns.is_unique or any(prohibited.search(c) for c in frame.columns):
            raise ValueError(f"Illegal or duplicated column in {task}/{view}")
        if not frame.index.equals(pd.Index(ids)) or np.isinf(frame.to_numpy(dtype=float)).any():
            raise ValueError(f"Misaligned or nonfinite input in {task}/{view}")
        frames[view] = frame
    return frames


if __name__ == "__main__":
    prepare_inputs()

