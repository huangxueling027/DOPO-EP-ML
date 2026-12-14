"""Freeze and check the final V6 candidate menu without running fits."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
M02 = HERE.with_name("V6_M02_Primary_Modeling")
PREP = HERE.with_name("V6_Final_Modeling_Preparation")
PRIMARY = "Primary_Group_B_Final"
EXTENDED = "UL94_Extended_Sensitivity"
FILES = {
    "ledger": "V6_Final_Task_Eligibility.csv",
    "folds": "V6_Final_Fold_Membership.csv",
    "matrix": "V6_Final_Feature_Matrices.npz",
    "schema": "V6_Final_Feature_Matrix_Schema.json",
    "config": "V6_Train_Search_Freeze.json",
}
BOUND = ("data_v6_final_frozen.csv", "V6_Final_Frozen_Task_Statistics.csv", "Group_B_Final_Membership.csv",
         "freeze_training_search.py", "run_final_m02.py",
         *(filename for key, filename in FILES.items() if key != "config"))
EXPECTED = {"LOI": 599, "PHRR": 406, "THR": 397, "UL94_V0": 580, "Tg": 336, "TS_MPa": 256,
            "Char_yield": 196, "FS_MPa": 228, "Delta_LOI": 468, "Delta_PHRR": 289,
            "Delta_THR": 283, "Delta_CY": 148}
MARKER = "FROZEN_DATA_ONLY_AWAITING_SEPARATE_TRAINING_APPROVAL"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def mirror_implementation():
    sys.path[:0] = [str(M02), str(PREP)]
    import m02_freeze
    return m02_freeze


def bounded_hashes():
    return {filename: sha(HERE / filename) for filename in BOUND}


def inputs():
    members = read(HERE / FILES["folds"])
    ledger = read(HERE / FILES["ledger"])
    schema = read_json(HERE / FILES["schema"])
    groups = {r["Record_ID"]: r["Group_B_ID"] for r in read(HERE / "Group_B_Final_Membership.csv")}
    if len(groups) != 599 or len(set(groups.values())) != 121 or "" in groups.values():
        raise ValueError("Expected all approved 599 specimens in 121 nonempty Group-B components")
    indexed = {(r["Record_ID"], r["Task"]): r for r in ledger}
    if len(ledger) != 7188 or len(indexed) != 7188 or set(indexed) != {
        (rid, task) for rid in groups for task in EXPECTED
    }:
        raise ValueError("The eligibility table must cover the 599×12 key universe")
    for key, row in indexed.items():
        if row["Formal_Admission"] != row["Main_Admission"] or row["Group_B_ID"] != groups[key[0]]:
            raise ValueError(f"Runner eligibility aliases or group conflict at {key}")
    formal = {key: row for key, row in indexed.items() if row["Main_Admission"] == "Yes"}
    observed = {task: sum(t == task for r, t in formal) for task in EXPECTED}
    if observed != EXPECTED:
        raise ValueError(f"Approved main cohort counts differ: {observed}")
    if any(formal[k]["Admitted_Value"] != formal[k]["Target_Usable"] for k in formal):
        raise ValueError("The runner target alias differs from the approved value")
    return members, indexed, formal, schema, groups


def matrix_arm_records(info, name):
    spec = info["Arms"][name]
    ids = info["Record_ID"]
    index = spec["row_index"]
    return set(ids) if index == "all" else {ids[i] for i in info["Row_Indexes"][index]}


def arm_contract(members, indexed, formal, schema, groups):
    implementation = mirror_implementation()
    ext_ids, m07 = implementation.accepted.external_freeze(groups)
    primary = [r for r in members if r["Analysis_Set"] == PRIMARY]
    actual = defaultdict(list)
    for row in members:
        actual[row["Task"], row["Analysis_Set"], row["Condition_Stratum"]].append(row)
    if implementation.accepted.confirm_memberships(primary, formal, {}, ext_ids) != 12:
        raise ValueError("Main configuration needs one complete nested fold set per task")
    ext = {key: row for key, row in indexed.items() if key[1] == "UL94_V0" and
           (row["Main_Admission"] == "Yes" or row.get("UL94_Extended_Admission") == "Yes")}
    eligible = {**formal, **ext}
    implementation.accepted.confirm_memberships(members, eligible, {}, ext_ids)
    for (task, kind, stratum), rows in actual.items():
        if task == "UL94_V0":
            outer_eligible = formal if kind == PRIMARY else ext
            for r in rows:
                key = r["Record_ID"], task
                observed = outer_eligible[key].get("UL94_Extended_Target_Usable") or outer_eligible[key]["Target_Usable"]
                if r["UL94_V0_Class"] != observed:
                    raise ValueError(f"Fold-specific UL94 label differs from approved semantics at {key}")
        for r in rows:
            if r["Group_B_ID"] != groups[r["Record_ID"]] or r["Split_Group_ID"] != r["Group_B_ID"]:
                raise ValueError("A comparison case altered the approved Group-B mapping")
            baseline = r["Matched_Baseline_Record_ID"]
            if baseline and groups[baseline] != r["Group_B_ID"]:
                raise ValueError(f"Approved control escapes its shared experimental group: {r['Record_ID']} / {baseline}")
            if kind == PRIMARY and formal[r["Record_ID"], task]["Condition_Stratum"] != stratum:
                raise ValueError("Runner condition stratum differs from actual primary fold")
        if kind == "Paired_Pred_AB":
            info = schema["Tasks"][task]
            pred_b_arms = [name for name in info["Arms"] if name.startswith("Pred-B/")]
            ids = {r["Record_ID"] for r in rows if r["Split_Role"] == "outer_test"}
            if not pred_b_arms or any(matrix_arm_records(info, name) != ids for name in pred_b_arms):
                raise ValueError(f"Paired Pred-B views and approved common folds disagree: {task}")
            if any(not indexed[r, task]["Pred_B_Baseline_Record_ID"] for r in ids):
                raise ValueError(f"No named available baseline for authenticated Pred-B row in {task}")
    with np.load(HERE / FILES["matrix"], allow_pickle=False) as arrays:
        if set(arrays.files) != set(EXPECTED) or set(schema["Tasks"]) != set(EXPECTED):
            raise ValueError("Numeric blocks and schema must list exactly the 12 approved tasks")
        for task, spec in schema["Tasks"].items():
            values = arrays[task]
            keys = spec["Record_ID"]
            if len(set(keys)) != len(keys) or len(set(spec["Columns"])) != len(spec["Columns"]):
                raise ValueError(f"Repeated ID or column in {task}")
            if values.shape != (len(keys), len(spec["Columns"])) or np.isinf(values).any() or values.dtype.kind not in "fc":
                raise ValueError(f"Bad numeric shape, type or infinite feature in {task}")
            expected = ext if task == "UL94_V0" else formal
            if set(keys) != {r for r, t in expected if t == task}:
                raise ValueError(f"Feature matrix rows differ from the exact approved {task} roster")
    return actual, implementation.verify_views(schema), m07


def inner_capacity(rows):
    partitions = defaultdict(list)
    for row in rows:
        if row["Split_Role"] == "inner_train":
            partitions[row["Outer_Fold"], row["Inner_Fold"]].append(row)
    if len(partitions) != 25:
        raise ValueError("A search case needs all 25 actual inner fits")
    return min(map(len, partitions.values())), min(len({r["Group_B_ID"] for r in x}) for x in partitions.values())


def make_cases(actual, schema, m02):
    old_cases = {c["Task"]: c for c in m02["Cases"]}
    families = m02["Family_Definitions"]
    cases = []
    for (task, kind, stratum), rows in actual.items():
        if kind not in {PRIMARY, EXTENDED}:
            continue
        capacity = inner_capacity(rows)
        if task in old_cases:
            candidates = old_cases[task]["Candidates"]
            adjustment = "Inherited exact View, K, estimator options and their order from M02"
        elif task == "Delta_CY" and kind == PRIMARY:
            candidates = mirror_implementation().candidate_menu(*capacity, families["Regression"])
            adjustment = "New approved Delta_CY, unchanged M02 capacity rule using actual inner-training minima"
        else:
            raise ValueError(f"No approved candidate-space lineage for {task}/{kind}")
        scene = "UL94_Extended" if kind == EXTENDED else ("Pred-C" if task.startswith("Delta_") else "Pred-A")
        info = schema["Tasks"][task]
        views = list(dict.fromkeys(c["View"] for c in candidates))
        arms = [f"{scene}/{view}/combined" for view in views]
        membership = {r["Record_ID"] for r in rows if r["Split_Role"] == "outer_test"}
        for view in views:
            for scope in ("combined", "conditions_only", "molecular_only"):
                if matrix_arm_records(info, f"{scene}/{view}/{scope}") != membership:
                    raise ValueError(f"Matched comparison frame differs from outer roster: {task}/{scene}/{view}/{scope}")
        cases.append(dict(Task=task, Analysis_Set=kind, Condition_Stratum=stratum, Rows=len(membership),
                          Groups=len({r["Group_B_ID"] for r in rows}), Min_Inner_Train_Rows=capacity[0],
                          Min_Inner_Train_Groups=capacity[1], Candidates=candidates, Frozen_Matrix_Arms=arms,
                          Candidate_Lineage=adjustment, Candidate_Assessments_Per_Arm=25 * len(candidates),
                          Base_Estimator_Fits_Per_Arm_Before_Refit_And_Calibration=
                          25 * sum(3 if c["Family"] == "SoftVote" else 1 for c in candidates)))
    assert len([c for c in cases if c["Analysis_Set"] == PRIMARY]) == len(EXPECTED)
    return cases


def freeze():
    m02_path = M02 / FILES["config"]
    m02 = read_json(m02_path)
    if sha(m02_path) != "4b149b23e589eeec0d556583361d8ac890d2321292c81793b6313979c31d57d7":
        raise ValueError("Historical M02 search design differs from its approved fingerprint")
    hashes = bounded_hashes()
    members, indexed, formal, schema, groups = inputs()
    actual, views, m07 = arm_contract(members, indexed, formal, schema, groups)
    if m07["Source_Hashes"] != m02["External_Admission_M07"]["Source_Hashes"]:
        raise ValueError("M07 external admission changed after M02 integration")
    cases = make_cases(actual, schema, m02)
    main = [c for c in cases if c["Analysis_Set"] == PRIMARY]
    selection = dict(m02["Candidate_Selection"])
    source = dict(m02["Reused_Implementation_SHA256"])
    prior_manifest = {r["File"]: r["SHA256"] for r in read(M02 / "M02_Artifacts_SHA256.csv")}
    for path in (m02_path, M02 / "m02_train.py", M02 / "m02_freeze.py"):
        if sha(path) != prior_manifest[path.name]:
            raise ValueError(f"Historical runner package changed: {path.name}")
        source[path.relative_to(ROOT).as_posix()] = sha(path)
    if any(sha(ROOT / path) != digest for path, digest in {**source, **m07["Source_Hashes"]}.items()):
        raise ValueError("Historical runtime dependency or external source digest changed")
    if bounded_hashes() != hashes:
        raise ValueError("An input changed during static validation")
    now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    config = dict(
        Version="V6_Final_Frozen_Modeling_Search_1", Frozen_At=now, Execution_Status=MARKER,
        Seed=m02["Seed"], Random_Estimator_Threads=m02["Random_Estimator_Threads"],
        Bound_Input_Artifact_SHA256=hashes, Reused_Implementation_SHA256=source,
        Prior_M02_Freeze_SHA256=sha(m02_path), Verified_Actual_Fold_Cases=len(actual),
        Verified_Primary_Fold_Cases=len(main), Checked_Matrix_View_Arm_Bindings=views,
        Family_Definitions=m02["Family_Definitions"], Candidate_Selection=selection, Cases=cases,
        Search_Scope=m02["Search_Scope"], Feature_Menu_Rule=m02["Feature_Menu_Rule"],
        Information_Source_Contract=m02["Information_Source_Contract"],
        Paired_Pred_AB_Contract=m02["Paired_Pred_AB_Contract"],
        BDE_Contract="Main is without BDE. Any later BDE analysis requires applicable active material and matched common rows and folds.",
        Classification_Decision_Contract={
            "Raw_Positive_Probability_Threshold": 0.5, "Uncalibrated_Decision_Margin_Threshold": 0,
            "Calibration": "Not applied in the inherited primary runner. Any later calibration fits exclusively on outer-training group-isolated predictions and never on outer-test.",
            "Pooled_Mixed_Score_Ranking": "Omit pooled AP and ROC AUC when probability and margin score types are mixed.",
        },
        Budget={"Main_Candidate_Assessments": sum(c["Candidate_Assessments_Per_Arm"] for c in main),
                "Main_Constituent_Fits_Before_Outer_Refits": sum(
                    c["Base_Estimator_Fits_Per_Arm_Before_Refit_And_Calibration"] for c in main),
                "Main_Outer_Refits": 5 * len(main), "Executed_In_Freeze": 0},
        External_Admission_M07={**m07, "Frozen_At": now},
        Evaluation_Chronology="This user data-scope ruling followed historical M02; no old performance was read for this freeze.",
        Deferred_Analyses="Sensitive scopes, matched arms, BDE comparison and outer evaluation require distinct later authorization.",
    )
    path = HERE / FILES["config"]
    if path.exists():
        raise FileExistsError(f"Frozen search already exists: {path}")
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if read_json(path) != config:
        raise ValueError("Frozen search readback does not match the committed object")
    return config


def verify_frozen():
    path = HERE / FILES["config"]
    config = read_json(path)
    if config["Execution_Status"] != MARKER or config["Bound_Input_Artifact_SHA256"] != bounded_hashes():
        raise ValueError("Frozen preparation status or input fingerprint mismatch")
    upstream = {**config["Reused_Implementation_SHA256"], **config["External_Admission_M07"]["Source_Hashes"]}
    if any(sha(ROOT / filename) != digest for filename, digest in upstream.items()):
        raise ValueError("Frozen upstream implementation or M07 source changed")
    return config, sha(path)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        design, digest = verify_frozen()
    else:
        design = freeze()
        digest = sha(HERE / FILES["config"])
    print(f"{design['Verified_Primary_Fold_Cases']} primary search cases, no fits, SHA256 {digest}")
