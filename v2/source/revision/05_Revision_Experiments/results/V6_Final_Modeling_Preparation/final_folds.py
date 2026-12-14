"""Freeze group-isolated memberships and candidate search without fitting estimators."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = HERE.parents[3]
HISTORY = RESULTS / "V6_Historical_Admission"
MINIMAL = RESULTS / "V6_Minimal_Revision"
sys.path.insert(0, str(MINIMAL))
import v6_folds as prior  # noqa: E402


PRIMARY = "Primary_Group_B_Final"
BASE_GROUPING = "Historical_Admission_Group_B_v3"
REPROJECTED_HISTORICAL = "Historical_Cohort_On_Final_Group_B"
FOLD_FILE = "V6_Fold_Membership.csv"
FEASIBILITY_FILE = "V6_Fold_Feasibility.csv"
FEATURE_FILE = "V6_Task_Feature_Values.csv"
GROUP_FILE = "Group_B_Final_Membership.csv"
EDGE_FILE = "Group_B_Final_Edges.csv"
LEDGER_FILE = "V6_Task_Admission_And_Exclusion.csv"
FREEZE_FILE = "V6_Train_Search_Freeze.json"
MATRIX_SCHEMA = "V6_Model_Matrix_Schema.json"
GROUP_PARTITIONS = {"outer_train", "outer_test", "inner_train", "inner_validation"}
EDGE_KEYS = ("Record_ID", "Linked_Record_ID", "Edge_Type", "Evidence_ID_Or_Rule",
             "Evidence_Locator", "Endpoint_Match", "Physical_Specimen")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_closure(membership, edges, identities, historical, historical_edges):
    """Verify graph closure over all records before any task rows are selected."""
    groups = prior.check_graph(membership, edges, identities)
    if len(groups) != 599 or set(groups) != set(historical):
        raise ValueError("Final identity graph must contain the same 599 records as Group-B v3")
    signatures = {tuple(row[field] for field in EDGE_KEYS) for row in edges}
    protected = {tuple(row[field] for field in EDGE_KEYS) for row in historical_edges}
    if len(edges) != len(signatures) or len(protected) != prior.GRAPH_SIZE or protected - signatures:
        raise ValueError("Final graph is missing a protected edge or contains duplicate edge rows")

    parent = {record: record for record in groups}

    def root(record):
        while record != parent[record]:
            parent[record] = parent[parent[record]]
            record = parent[record]
        return record

    connected = {record for record, row in historical.items() if row["Group_B_ID"]}
    source_singletons = {record for record, row in membership.items()
                         if row.get("Final_Group_Evidence") == "Verified_Independent_Source_Control"
                         and row["Component_Size"] == "1"}
    connected.update(source_singletons)
    for edge in edges:
        a, b = edge["Record_ID"], edge["Linked_Record_ID"]
        if a == b:
            raise ValueError(f"Unexpected self-edge: {a}")
        connected.update((a, b))
        a, b = sorted((root(a), root(b)))
        parent[b] = a
    if connected != {record for record, group in groups.items() if group}:
        raise ValueError("A previously ungrouped specimen cannot become an unsupported singleton")
    assigned, closure, old_membership = defaultdict(set), defaultdict(set), defaultdict(set)
    for record in connected:
        assigned[groups[record]].add(root(record))
        closure[root(record)].add(groups[record])
        previous = historical[record]["Group_B_ID"]
        if previous:
            old_membership[previous].add(groups[record])
    if any(len(group) != 1 for mapping in (assigned, closure, old_membership) for group in mapping.values()):
        raise ValueError("Group-B membership must be the complete graph closure and preserve v3 components")
    return groups


def class_minima(rows):
    keys = [f"Min_{role}_{label}_{unit}" for role in sorted(GROUP_PARTITIONS)
            for label in ("Negative", "Positive") for unit in ("Rows", "Groups")]
    by_role = defaultdict(list)
    for row in rows:
        by_role[row["Split_Role"]].append(row)
    result = {}
    for key in keys:
        role, label, unit = key[4:].rsplit("_", 2)
        values = [int(row[f"{label}_{unit}"]) for row in by_role[role] if row[f"{label}_{unit}"] != ""]
        result[key] = min(values, default="")
    return result


def collect(task, analysis, stratum, rows, labels, groups, members, stats, emit=True):
    start = len(stats)
    result = prior.collect_diagnostics((task, analysis, stratum, rows, labels, emit), groups, members, stats)
    result["Condition_Stratum"] = result.pop("Condition_Stratum_JSON")
    sizes = Counter(labels[row["Record_ID"]] for row in rows)
    result["Max_Group_Size"] = max(sizes.values(), default=0)
    result["Singleton_Groups"] = sum(size == 1 for size in sizes.values())
    result.update(class_minima(stats[start:]))
    return result


def confirm_memberships(members, formal, features, external_ids):
    """Read the exported member key shape and independently verify all boundaries."""
    member_keys = prior.keyed_rows(members, "Task", "Analysis_Set", "Condition_Stratum",
                                  "Outer_Fold", "Inner_Fold", "Split_Role", "Record_ID")
    by_case = defaultdict(lambda: defaultdict(list))
    for (task, analysis, stratum, outer, inner, role, record), row in member_keys.items():
        key = record, task
        if key not in formal or (features and key not in features):
            raise ValueError(f"Fold member outside admitted model matrix: {record} / {task}")
        if record.casefold() in external_ids:
            raise ValueError(f"External record ID in development membership: {record}")
        by_case[task, analysis, stratum][outer, inner, role].append(row)
    for case, partitions in by_case.items():
        task = case[0]
        outer_ids = [index for (index, inner, role) in partitions if not inner and role == "outer_test"]
        if len(outer_ids) != 5 or len(partitions) != 60:
            raise ValueError(f"Expected 5 outer and 25 inner train/validation pairs: {case}")
        common = Counter()
        universe = {row["Record_ID"] for (outer, inner, role), rows in partitions.items()
                    if not inner and role == "outer_test" for row in rows}
        for outer in outer_ids:
            outer_train, outer_test = [partitions[outer, "", role] for role in ("outer_train", "outer_test")]
            train_records, test_records = verify_boundary(outer_train, outer_test, task)
            if train_records | test_records != universe:
                raise ValueError(f"Incomplete outer universe: {case} / {outer}")
            common.update(test_records)
            inner_ids = [inner for (index, inner, role) in partitions if index == outer and role == "inner_validation"]
            covers = Counter()
            if len(inner_ids) != 5:
                raise ValueError(f"Incomplete outer-training inner folds: {case} / {outer}")
            for inner in inner_ids:
                inner_train, inner_val = [partitions[outer, inner, role] for role in ("inner_train", "inner_validation")]
                fit, val = verify_boundary(inner_train, inner_val, task)
                if fit | val != train_records:
                    raise ValueError(f"Incomplete inner universe: {case} / {outer} / {inner}")
                covers.update(val)
            if covers != Counter(train_records):
                raise ValueError(f"Inner validation is not an exact partition: {case} / {outer}")
        if common != Counter(universe):
            raise ValueError(f"Outer test is not an exact partition: {case}")
    return len(by_case)


def verify_boundary(train, validation, task):
    fit, test = [{row["Record_ID"] for row in side} for side in (train, validation)]
    if not fit or not test or fit & test:
        raise ValueError("Empty or overlapping records in a frozen fold")
    for field in ("Group_B_ID", "Split_Group_ID"):
        a, b = [{row[field] for row in side} for side in (train, validation)]
        if "" in a | b or a & b:
            raise ValueError(f"Empty or overlapping {field} in a frozen fold")
    if task == "UL94_V0" and any({row["UL94_V0_Class"] for row in side} != {"0", "1"}
                               for side in (train, validation)):
        raise ValueError("UL94 split lacks real support for both classes")
    return fit, test


def make_search_cases(decisions, families):
    cases = []
    for row in decisions:
        analysis = row["Analysis_Set"]
        if row["Audit_Status"] != "Confirmed_Compliant" or not row["Min_inner_train_Rows"]:
            continue
        if analysis in {BASE_GROUPING, REPROJECTED_HISTORICAL, "Method_Strata_Overview"}:
            continue
        smallest = int(row["Min_inner_train_Rows"])
        groups = int(row["Min_inner_train_Groups"])
        low = max(2, min(16, smallest // 5, groups))
        high = max(low, min(64, smallest // 3, 2 * groups))
        if analysis == "Paired_Info_Source_ABC":
            menu = (("compact", low, 0), ("descriptors", high, 0), ("maccs_descriptors", low, 1),
                    ("compact", high, 1))
        elif analysis == "AP13_High_Evidence_Intersection":
            menu = (("ap13_low_dim", low, 0), ("descriptors", high, 0), ("maccs_descriptors", low, 1),
                    ("compact", high, 1))
        else:
            wide = ("morgan_r3" if smallest >= 250 and groups >= 50 else
                    "full" if smallest >= 100 and groups >= 20 else "compact")
            menu = (("descriptors", low, 0), ("compact", high, 0), ("maccs_descriptors", low, 1),
                    (wide, high, 1))
        names = families["Classification" if row["Task"] == "UL94_V0" else "Regression"]
        tuples = [{"View": view, "K_Max_Ranked_Numeric": k, "Family": family, "Parameter_Option": option}
                  for family in names for view, k, option in menu]
        units = sum(3 if item["Family"] == "SoftVote" else 1 for item in tuples)
        cases.append({"Task": row["Task"], "Analysis_Set": analysis,
                      "Condition_Stratum": row["Condition_Stratum"], "Min_Inner_Train_Rows": smallest,
                      "Min_Inner_Train_Groups": groups, "Candidates": tuples,
                      "Candidate_Assessments_Per_Arm": 25 * len(tuples),
                      "Base_Estimator_Fits_Per_Arm_Before_Refit_And_Calibration": 25 * units})
    return cases


def analysis_arms(task, analysis, view):
    scene = "Pred-C" if task.startswith("Delta_") else "Pred-A"
    if analysis == "Paired_Info_Source_ABC":
        return tuple(f"{scene}/{view}/{scope}" for scope in ("conditions_only", "molecular_only", "combined"))
    if analysis == "Paired_Pred_AB":
        return tuple(f"{label}/{view}/combined" for label in ("Paired_Pred_AB", "Pred-B"))
    if analysis == "Paired_BDE":
        return tuple(f"{label}/{view}/combined" for label in ("BDE_Without", "BDE_With"))
    return (f"{scene}/{view}/combined",)


def verify_matrix_binding(out, cases):
    matrix = json.loads((out / MATRIX_SCHEMA).read_text(encoding="utf-8-sig"))["Tasks"]
    eligibility = defaultdict(set)
    for row in prior.read_csv(out / LEDGER_FILE):
        if prior.is_yes(row["Formal_Admission"]):
            eligibility[row["Task"]].add(row["Record_ID"])
    grouped = defaultdict(set)
    for row in prior.read_csv(out / FOLD_FILE):
        if row["Split_Role"] == "outer_test":
            key = row["Task"], row["Analysis_Set"], row["Condition_Stratum"]
            grouped[key].add(row["Record_ID"])
    if set(matrix) != set(prior.TASKS) or set(grouped) != {
            (case["Task"], case["Analysis_Set"], case["Condition_Stratum"]) for case in cases}:
        raise ValueError("Matrix tasks or frozen search cases mismatch the fold manifest")
    for task, info in matrix.items():
        ids = info["Record_ID"]
        if len(set(ids)) != len(ids) or set(ids) != eligibility[task]:
            raise ValueError(f"Final matrix rows disagree with admission for {task}")
    checked = 0
    for case in cases:
        task, analysis, stratum = case["Task"], case["Analysis_Set"], case["Condition_Stratum"]
        info = matrix[task]
        ids, master = info["Record_ID"], set(info["Columns"])
        folded = grouped[task, analysis, stratum]
        matrix_arms = {arm for item in case["Candidates"] for arm in analysis_arms(task, analysis, item["View"])}
        for arm in sorted(matrix_arms):
            spec = info["Arms"][arm]
            selected = ids if spec["row_index"] == "all" else [ids[i] for i in info["Row_Indexes"][spec["row_index"]]]
            if not folded <= set(selected) or not set(spec["columns"]) <= master:
                raise ValueError(f"{task}/{analysis}/{stratum}: {arm} cannot serve every frozen member and feature")
            forbidden = {"Record_ID", "DOI", "Reference", "Group_B_ID", "Target_Usable", *prior.TASKS}
            if forbidden & set(spec["columns"]):
                raise ValueError(f"{task}/{arm}: target or record metadata entered model columns")
            if ("Verified_Preknown_Baseline" in spec["columns"]) != arm.startswith("Pred-B/"):
                raise ValueError(f"{task}/{arm}: incompatible baseline feature column")
            if ("BDE_Aux_kJ_mol" in spec["columns"]) != arm.startswith("BDE_With/"):
                raise ValueError(f"{task}/{arm}: incompatible BDE feature column")
            checked += 1
        case["Frozen_Matrix_Arms"] = sorted(matrix_arms)
    return checked


def external_freeze(groups):
    ap13 = prior.AP13
    protocol = ap13 / "M07_External_Admission_Freeze.md"
    registry = ap13 / "M07_External_Admission_Registry.csv"
    timeline = tuple(ROOT / "revision" / "02_M01_Audit" / name for name in (
        "M01_B_External_Validation_Traceability.csv", "M01_C_External_Data_Provenance.csv",
        "M01_D_External_Independence_Audit.csv"))
    inventory = prior.read_csv(registry)
    ids = {row["External_ID"].strip().casefold() for row in inventory}
    if len(ids) != 27 or "" in ids or ids & {record.casefold() for record in groups}:
        raise ValueError("M07 inventory must retain 26 historical records and 1 separately listed DDMP candidate")
    if any(row["Eligible_For_Training_Or_Selection"] != "No" for row in inventory):
        raise ValueError("An M07 record cannot be eligible for V6 training or selection")
    frozen = {str(path.relative_to(ROOT).as_posix()): sha256(path) for path in (protocol, registry, *timeline)}
    return ids, {"Version": "M07_AP13_Rules_Retained_At_V6_Final_Pretrain_1", "Source_Hashes": frozen,
                 "Historical_Inventory": 26, "DDMP_Pending": 1, "Development_Eligibility": "No",
                 "New_External_Rows_Or_Outcomes_Inspected": False,
                 "Scientific_Admission_Or_Prediction": "Pending_Authorization",
                 "Contact_Timeline": ["Historical development or evaluation contact cannot be excluded for the 26 records",
                                      "AP13 froze criteria and inventory while external predictions remained unauthorized",
                                      "V6 final pretraining rebinds unchanged M07 criteria and historical-contact evidence",
                                      "Before any external evaluation, complete prospective duplicate, source, batch and condition review with values isolated",
                                      "Release targets for one-time scoring only after the final deployment and outputs are frozen"]}


def run(out, use_features=True):
    def read(name):
        return prior.read_csv(out / name)

    ledger = prior.keyed_rows(read(LEDGER_FILE), "Record_ID", "Task")
    membership = prior.keyed_rows(read(GROUP_FILE), "Record_ID")
    identities = prior.keyed_rows(prior.read_csv(prior.P0 / "canonical_identity.csv"), "Record_ID")
    historical = prior.keyed_rows(prior.read_csv(prior.AP13 / "Group_B_v3_Membership.csv"), "Record_ID")
    old_edges = prior.read_csv(prior.AP13 / "Group_B_v3_Full_Graph.csv")
    groups = verify_closure(membership, read(EDGE_FILE), identities, historical, old_edges)
    formal = prior.check_admissions(ledger, groups)
    formal_keys = {(row["Record_ID"], row["Task"]): row for rows in formal.values() for row in rows}
    features = prior.keyed_rows(read(FEATURE_FILE), "Record_ID", "Task") if use_features else {}
    if use_features and set(formal_keys) != {key for key, row in features.items() if prior.is_yes(row["Formal_Admission"])}:
        raise ValueError("Final feature-eligible cohort differs from final admitted task keys")
    strict = prior.keyed_rows(prior.read_csv(prior.AP13 / "P1_Task_Eligibility.csv"), "Record_ID", "Task")
    frozen_pairs = prior.read_csv(prior.AP13 / "M03_F_Pair_Cohorts.csv")
    evidence = prior.keyed_rows(prior.read_csv(prior.AP13 / "Baseline_and_Group_Evidence_Registry.csv"), "Evidence_ID")
    paired, pair_audit = prior.checked_pairs(ledger, frozen_pairs, evidence, groups)
    scaffold, reference, mapping = prior.sensitivity_labels(groups, identities, prior.read_csv(prior.RECOVERY_SOURCE_INDEX))
    ext_ids, m07 = external_freeze(groups)

    members, stats, decisions = [], [], []
    for task in prior.TASKS:
        strata, held = prior.partitions_by_condition(task, formal[task])
        main = []
        for stratum, rows in strata:
            intersect = [row for row in rows if strict[row["Record_ID"], task]["P1_Strict_Grouped"] == "Yes"]
            plans = [(PRIMARY, rows, groups), ("AP13_High_Evidence_Intersection", intersect, groups),
                     ("Scaffold_Sensitivity_Group_B_Union", rows, scaffold),
                     ("Reference_Sensitivity_Group_B_Union", rows, reference)]
            if task in {"LOI", "UL94_V0"}:
                thickness = [row for row in rows if prior.is_yes(row.get("Known_Thickness_Sensitivity", ""))]
                plans.append(("Known_Thickness_Sensitivity", thickness, groups))
            if use_features:
                # All three views can encode true absence and optional unknowns on the same records.
                plans.append(("Paired_Info_Source_ABC", rows, groups))
                bde = [row for row in rows if features[row["Record_ID"], task]["BDE_Aux_kJ_mol"].strip()]
                plans.append(("Paired_BDE", bde, groups))
            for name, selected, labels in plans:
                result = collect(task, name, stratum, selected, labels, groups, members, stats)
                decisions.append(result)
                if name == PRIMARY:
                    main.append(result)
        if task in prior.STRATIFIED_METHODS:
            passed = sum(row["Audit_Status"] == "Confirmed_Compliant" for row in main)
            result = collect(task, "Method_Strata_Overview", "", formal[task], groups, groups, [], [], emit=False)
            result["Reason_Or_Disposition"] = (f"{passed}/{len(main)} prespecified strata pass strict nested 5x5. "
                                              f"{len(held)} candidates lack an approved stratum. No cross-stratum folds.")
            result["Audit_Status"] = "Confirmed_Compliant" if passed and passed == len(main) and not held else (
                "Potential_Risk" if passed else "Missing_Evidence")
            for field in result:
                if field.startswith("Min_"):
                    result[field] = ""
            decisions.append(result)
        if task in prior.PAIR_TASKS:
            pairs = paired[task]
            if use_features:
                unmatched = [row["Record_ID"] for row in pairs if not prior.same_number(
                    row["Baseline_Value"], features[row["Record_ID"], task]["Verified_Preknown_Baseline"])]
                if unmatched:
                    raise ValueError(f"Matched Pred-B features do not match baseline qualification: {task} {unmatched}")
            decisions.append(collect(task, "Paired_Pred_AB", "", pairs, groups, groups, members, stats))

    previous_stats, previous_by_case = defaultdict(list), defaultdict(list)
    old_groups = {record: row["Group_B_ID"] for record, row in historical.items()}
    historical_ledger = prior.keyed_rows(prior.read_csv(HISTORY / LEDGER_FILE), "Record_ID", "Task")
    for task, selected in prior.check_admissions(historical_ledger, old_groups).items():
        strata, _ = prior.partitions_by_condition(task, selected)
        for stratum, rows in strata:
            previous_by_case[task, stratum] = rows
            decisions.append(collect(task, REPROJECTED_HISTORICAL, stratum, rows, groups, groups, [], [], emit=False))
    for row in prior.read_csv(HISTORY / "V6_Fold_Statistics.csv"):
        if row["Analysis_Set"] == "Primary_Group_B_v3":
            previous_stats[row["Task"], row["Condition_Stratum"]].append(row)
    for row in prior.read_csv(HISTORY / FEASIBILITY_FILE):
        if row["Analysis_Set"] == "Primary_Group_B_v3":
            case = row["Task"], row["Condition_Stratum"]
            summaries = previous_stats[case]
            sizes = Counter(old_groups[item["Record_ID"]] for item in previous_by_case[case])
            if len(sizes) != int(row["Groups"]) or sum(sizes.values()) != int(row["Rows"]):
                raise ValueError(f"Historical freeze and cohort disagree: {case}")
            decisions.append({**row, "Analysis_Set": BASE_GROUPING, "Max_Group_Size": max(sizes.values(), default=0),
                              "Singleton_Groups": sum(size == 1 for size in sizes.values()),
                              **class_minima(summaries)})

    checked = confirm_memberships(members, formal_keys, features, ext_ids)
    prior.write_csv(out / FOLD_FILE, members, prior.FOLD_MEMBER_FIELDS)
    prior.write_csv(out / "V6_Fold_Statistics.csv", stats, prior.FOLD_STAT_FIELDS)
    prior.write_csv(out / FEASIBILITY_FILE, decisions)
    prior.write_csv(out / "V6_Fold_Pair_Cohorts.csv", pair_audit, prior.PAIR_FIELDS)
    prior.write_csv(out / "V6_Fold_Sensitivity_Grouping.csv", mapping)
    reread = confirm_memberships(read(FOLD_FILE), formal_keys, features, ext_ids)
    if reread != checked:
        raise ValueError("Fold case population altered during serialization")
    return decisions, m07, checked


def freeze(out, decisions, m07, checked):
    proposal = json.loads((MINIMAL / "V6_Model_Search_Proposal.json").read_text(encoding="utf-8-sig"))
    family = proposal["Family_Definitions"]
    now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    input_files = [out / name for name in (LEDGER_FILE, GROUP_FILE, EDGE_FILE, FEATURE_FILE, FOLD_FILE,
                                             FEASIBILITY_FILE, MATRIX_SCHEMA, "V6_Model_Matrices.npz",
                                             "final_features.py", "final_folds.py")]
    m07["Frozen_At"] = now
    cases = make_search_cases(decisions, family)
    matrix_config_bindings = verify_matrix_binding(out, cases)
    arms = {PRIMARY: ["Combined without BDE (Pred-A or matched Delta Pred-C)"],
            "Paired_Info_Source_ABC": ["Conditions-only", "Molecular-only", "Combined"],
            "Paired_Pred_AB": ["Pred-A no measured baseline", "Pred-B preknown matched endpoint baseline"],
            "Paired_BDE": ["Combined without BDE", "Combined with verified applicable BDE"],
            "AP13_High_Evidence_Intersection": ["Same-database high evidence sensitivity"],
            "Known_Thickness_Sensitivity": ["LOI or UL94 known thickness subset"],
            "Scaffold_Sensitivity_Group_B_Union": ["Group-B plus actual main Murcko connectivity"],
            "Reference_Sensitivity_Group_B_Union": ["Group-B plus audited source DOI connectivity"]}
    upper_assessments = sum(case["Candidate_Assessments_Per_Arm"] * len(arms[case["Analysis_Set"]]) for case in cases)
    upper_base_fits = sum(case["Base_Estimator_Fits_Per_Arm_Before_Refit_And_Calibration"]
                          * len(arms[case["Analysis_Set"]]) for case in cases)
    phases = {phase: {"Cases": 0, "Arms": 0, "Candidate_Assessments": 0, "Constituent_Estimator_Fits": 0}
              for phase in ("Primary_Absolute", "Auxiliary_Absolute", "Exploratory_Main", "Paired_And_Sensitivity")}
    for case in cases:
        if case["Analysis_Set"] != PRIMARY:
            phase = "Paired_And_Sensitivity"
        elif case["Task"] in {"LOI", "PHRR", "THR", "UL94_V0"}:
            phase = "Primary_Absolute"
        elif case["Task"] in {"Tg", "TS_MPa"}:
            phase = "Auxiliary_Absolute"
        else:
            phase = "Exploratory_Main"
        count = len(arms[case["Analysis_Set"]])
        phases[phase]["Cases"] += 1
        phases[phase]["Arms"] += count
        phases[phase]["Candidate_Assessments"] += case["Candidate_Assessments_Per_Arm"] * count
        phases[phase]["Constituent_Estimator_Fits"] += case["Base_Estimator_Fits_Per_Arm_Before_Refit_And_Calibration"] * count
    config = {
        "Version": "V6_Final_Model_Search_1", "Frozen_At": now,
        "Execution_Status": "Pending_Training_Authorization", "Graph": "Group-B final over full 599-record domain",
        "Fold_Allocation": "Prespecified deterministic AP13 group allocator, outer=5, inner=5. No resplit on scores.",
        "Verified_Actual_Fold_Cases": checked, "Checked_Matrix_View_Arm_Bindings": matrix_config_bindings,
        "Seed": 42, "Random_Estimator_Threads": 1,
        "Bound_Input_Artifact_SHA256": {path.name: sha256(path) for path in input_files},
        "Reused_Implementation_SHA256": {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for path in (MINIMAL / "v6_features.py", MINIMAL / "v6_folds.py",
                         prior.AP13 / "m03_f_splits.py", ROOT / "common/pipeline_core.py",
                         ROOT / "common/chem_standardization.py")},
        "AP13_Training_Source_SHA256": sha256(prior.AP13 / "data_v6_ap13_derived.csv"),
        "Historical_Training_Source_SHA256": sha256(ROOT / "data" / "DOPO_EP_new.csv"),
        "Dependency_Visibility_At_Freeze": {name: importlib.util.find_spec(name) is not None
                                          for name in ("sklearn", "xgboost", "lightgbm", "rdkit")},
        "Family_Definitions": family,
        "Candidate_Selection": {
            "Regression": "Minimize pooled inner OOF equal-group MAE on original endpoint units",
            "UL94_V0": ("Maximize the mean of the 5 inner-fold, equal-group-and-class weighted average precision values. "
                       "Give each class half its fold evaluation weight, equalize groups represented within each class, "
                       "equalize rows of that class within each group. Use sklearn.metrics.average_precision_score(y_true, y_score, "
                       "pos_label=1, sample_weight=weights), with unthresholded scores. AP sums precision weighted by recall increments. "
                       "Report ordinary pooled positive-class AP and equal-Group-B AP separately."),
            "Ranking": ("Refit FinalFoldFeatureSelection within each inner training partition. Use f_regression for continuous targets "
                        "and f_classif for UL94. Discard training-constant candidates and tie-break feature scores by frozen column order. "
                        "Semantic flags follow the view schema and are not counted toward ranked numeric K."),
            "Tie_Rule": "Within absolute 1e-12 of optimum choose smaller K, then deterministic listed candidate order",
            "Outer_Refit": "Refit selected view, ranking, top K and estimator on complete outer training before outer test evaluation",
            "Effective_K": "Clip to available eligible numeric columns and publish selected features and actual K per fit",
            "Unavailability": "Uninstalled family or insufficient feature/baseline/case support requires explicit failed candidate or held arm; no substitutions",
            "SVC": "Set probability=False and use decision_function; never use the estimator's internal ungrouped probability CV",
            "SVR": "Recompute target scaling within current training data only and inverse-transform before scoring",
            "Balance": "No global oversampling or class-weight estimation. Compute any deployment weights using current training only",
            "Comparison_Selection": "Same candidate count, row-ID set and output fold keys within each matched comparison; independently select each arm",
        },
        "Cases": cases,
        "Arms": arms,
        "Main_And_Comparison_Budget": {
            "Priority": ["Four primary absolute endpoints", "DMA Tg and tensile strength", "Prespecified auxiliary and sensitivity work"],
            "Budget_By_Phase": phases,
            "Candidate_Assessments_If_All_Eligible_Arms_Requested": upper_assessments,
            "Constituent_Estimator_Fits_If_All_Eligible_Arms_Requested": upper_base_fits,
            "Runtime_Estimation": "Measure fit durations only after authorization. Multiply per-family and per-view observed median elapsed fit time by constituent counts and add isolated ranking, calibration, diagnostics, refits and artifact I/O.",
            "Resume_And_Cache": ("Cache immutable row-level chemistry and raw matrix by input hashes. Cache fold-only transforms by artifact hashes, "
                                  "case, stratum, ordered train IDs, view, preprocessing version and unique validation mask. Supervised rank cache additionally keys target and scoring hashes. "
                                  "Checkpoint each completed fold/candidate, verify digest and all members before resume. Never reuse V5 models, stats or ranks."),
        },
        "Calibration_And_Intervals": {
            "Probability": ("Within each outer training set perform a disjoint Group-B cross-fit using the five frozen inner validation groups. "
                            "Each score must follow independent grouped inner selection using only its calibration-training groups. "
                            "Require five feasible selection folds and both classes for calibration fit. Logistic sigmoid on margins or clipped log odds, C=1. "
                            "Use threshold 0.5 and report AP, ROC AUC, Brier, ECE (10 prespecified equal-width bins), "
                            "macro-F1 and confusion matrix. Report unavailable if no valid cross-fit. Never use outer targets for calibration."),
            "Regression": ("Use group-disjoint three-way split conformal as the primary interval: reserve inner fold 1 validation groups for calibration, "
                           "and rebuild a group-disjoint fivefold selection inside the remaining proper training rows. Skip the interval pathway if it cannot allocate that selection. "
                           "Calibration unit is the maximum absolute residual per independent Group-B. Use k=ceil((G_cal+1)*0.9) at alpha=0.1. "
                           "If k exceeds G_cal, report finite interval unavailable. Same proper-training point model for interval center and half-width. "
                           "Keep this model's interval point predictions distinct from full outer-training refit outputs. Report per-record and simultaneous-group PICP and MPIW. "
                           "No general guarantee for shifted chemical, condition or external populations."),
            "Budget": ("UL94 calibration up to 5 cross-fit selections per outer fold with at most 4,000 additional candidate assessments per task-stratum-arm. "
                       "Regression exact same finite tuple menu, up to 800 additional interval-path candidate assessments per task-stratum-arm. "
                       "Record actual assessments, constituent fits, skips and all cohort support."),
        },
        "Evaluation": {"Regression": ["R²", "MAE", "RMSE", "Spearman", "residuals", "bias slope and intercept", "PICP", "MPIW"],
                       "UL94": ["Macro-F1", "class precision/recall/F1", "confusion matrix", "AP", "ROC AUC", "Brier", "ECE", "threshold"],
                       "Paired_Uncertainty": "Summarize paired per-record predictions and Group-B resampled effects with explicit independent group counts"},
        "External_Admission_M07": m07,
    }
    with (out / FREEZE_FILE).open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return config


def protocol_report(out, decisions, config):
    summary = {row["Task"]: row for row in decisions if row["Analysis_Set"] == PRIMARY and not row["Condition_Stratum"]}
    strata = [row for row in decisions if row["Analysis_Set"] == PRIMARY and row["Condition_Stratum"]]
    support = summary["UL94_V0"]
    members = prior.read_csv(out / FOLD_FILE)
    budget = config["Main_And_Comparison_Budget"]
    adjacency = {
        "仅Group-B v3历史队列": BASE_GROUPING,
        "同一历史队列投影至最终图": REPROJECTED_HISTORICAL,
        "最终Group-B及最新队列": PRIMARY,
    }
    progress_lines = []
    for name, label in adjacency.items():
        selected = [row for row in decisions if row["Analysis_Set"] == label]
        passed = sorted({row["Task"] for row in selected if row["Audit_Status"] == "Confirmed_Compliant"})
        progress_lines.append(f"- {name}有 {len(passed)} 项任务至少一个层通过，见 {FEASIBILITY_FILE} 的 `{label}`。")
    stratum_lines = [f"- `{row['Task']}` 层 `{row['Condition_Stratum']}` 为 {row['Rows']} 条、{row['Groups']} 组，"
                     f"{'通过实际5×5' if row['Audit_Status'] == 'Confirmed_Compliant' else row['Reason_Or_Disposition']}。"
                     for row in strata]
    paired = [row for row in decisions if row["Analysis_Set"] == "Paired_Pred_AB"]
    paired_lines = [f"- {row['Task']} 有 {row['Rows']} 条、{row['Groups']} 组，"
                    f"{'通过实际5×5' if row['Audit_Status'] == 'Confirmed_Compliant' else row['Reason_Or_Disposition']}。"
                    for row in paired]
    bde_passed = len([row for row in decisions if row["Analysis_Set"] == "Paired_BDE"
                      and row["Audit_Status"] == "Confirmed_Compliant"])
    bde_rows = sum(int(row["Rows"]) for row in decisions if row["Analysis_Set"] == "Paired_BDE")
    phase_names = {"Primary_Absolute": "四项主要绝对性能", "Auxiliary_Absolute": "辅助绝对性能（DMA Tg、TS）",
                   "Exploratory_Main": "探索性任务主队列", "Paired_And_Sensitivity": "配对及敏感性对照"}
    phase_lines = [f"- {phase_names[name]}有 {item['Cases']} 个可分折队列、{item['Arms']} 个臂，"
                   f"上限 {item['Candidate_Assessments']:,} 次候选评估、{item['Constituent_Estimator_Fits']:,} 次基础拟合。"
                   for name, item in budget["Budget_By_Phase"].items()]
    normal = [f"- {task} {row['Rows']} 条、{row['Groups']} 组、最大组 {row['Max_Group_Size']} 条"
              f"（{row['Max_Group_Fraction'] or '不可估'}）、单例组 {row['Singleton_Groups']}。"
              f"{'实际5×5通过' if row['Audit_Status'] == 'Confirmed_Compliant' else row['Reason_Or_Disposition']}。"
              for task, row in summary.items()]
    report = [
        "# V6最终折分、模型候选与M07冻结合同", "",
        f"冻结时间为 `{config['Frozen_At']}`。配置版本 `{config['Version']}`。本阶段运行了实际分组分配及回读验证，"
        "正式训练及外部评价等待人工授权。", "",
        "## 实际分组及可行性", "", *progress_lines, "", *normal, "", *stratum_lines, "",
        f"UL94主队列有负类 {support['Negative_Rows']} 条、{support['Negative_Groups']} 组，正类 {support['Positive_Rows']} 条、"
        f"{support['Positive_Groups']} 组。最小外测负/正类样本数为 {support['Min_outer_test_Negative_Rows']}/"
        f"{support['Min_outer_test_Positive_Rows']}，最小内验证为 {support['Min_inner_validation_Negative_Rows']}/"
        f"{support['Min_inner_validation_Positive_Rows']}。所有内外训练与留出侧均核对了两类支持。", "",
        f"`{FOLD_FILE}` 共 {len(members):,} 个成员角色行，涵盖 {config['Verified_Actual_Fold_Cases']} 个实际任务、分析和条件层组合。"
        "逐组合回读核对所有独立组边界、样本守恒、每条外测恰出现一次以及每个外训集的五个完整内折。"
        "AP13高证据、已知厚度、骨架并组和文献并组均为同库敏感性分析。独立组较少或条件层不满足要求时保留相应任务及失败原因。", "",
        "## 配对对照", "",
        "三种信息源比较固定同一实际成员表，组别和内外折完全共用。每种信息源按其白名单和相同的候选个数独立选型。"
        "合理缺失以组分状态和折内处理表示。配对Pred-A与Pred-B在共有的端点配对队列中使用同一成员表。"
        "Pred-B仅在推断前已取得同端点、同条件匹配基体时适用。Pred-C依赖经过核查的差值标签，输入禁止实测基体。", "", *paired_lines, "",
        f"BDE配对只允许通过实际主剂结构、键位、计算方法和单位核对的行。当前记录–任务键 {bde_rows} 个、通过5×5的队列"
        f" {bde_passed} 个。主线全程使用without BDE。", "",
        "## 训练与计算范围", "",
        "每个达到静态折分条件的任务、条件层和对照臂保留适用的八个历史模型家族。有限搜寻同时配置描述符、Morgan、"
        "MACCS、K和模型参数。小组队列使用较低K与容量，大队列保留宽Morgan候选视图。AP13低维视图进入高证据敏感性队列的内层候选。"
        "所有数据依赖处理和排序在相应拟合分区重新计算。外测只供一次性最终评价。", "",
        "UL94用五个内验证折的类别及分组等权平均精确率（AP）均值选型。正类为V-0，AP以召回率增量加权精确率。"
        "另行报告普通合并OOF正类AP和分组等权AP。候选评分等同到1e-12时依次选更小K和配置顺序更早的候选。"
        f"实测核对 {config['Checked_Matrix_View_Arm_Bindings']} 项矩阵视图和对照臂绑定。", "",
        f"每个臂最多800次内层候选评估。按当前所有可行臂计算，上限为 {budget['Candidate_Assessments_If_All_Eligible_Arms_Requested']:,} 次；"
        f"计入SoftVote的三个成员后，上限为 {budget['Constituent_Estimator_Fits_If_All_Eligible_Arms_Requested']:,} 次基础拟合。"
        "该上限单列重拟合、校准、区间和零模型，不代表全部对照同时启动。优先四项主要预测，其次Tg和TS等辅助任务，"
        "探索性方向维持预先规定的证据和组数门槛。缓存仅限可确定复用的信息，训练相关对象按实际训练成员及配置哈希隔离。", "",
        *phase_lines, "",
        "保留Dummy、Y-scrambling、学习曲线、SHAP及适用域的研究方向。Dummy使用同一外层成员与训练统计。"
        "置换可交换单位与统计量须在执行前固定，预选诊断与完整选型零分布分别报告。学习曲线按完整组抽取，测试成员固定。"
        "SHAP及适用域使用最终正式模型、真实组分与有版本的训练参照，分别报告解释尺度、域内外覆盖和局限。", "",
        "UL94阈值固定0.5。校准分组分离且须在校准训练侧独立完成选型。回归区间使用与选型完全分离的组校准残差，"
        "每组使用最大误差。校准组数不足时注明无法构建有限区间。校准、预测区间及适用域的有效范围以同端点和数据域为准。", "",
        "保留原409个候选和35/50 kW/m²场景，六目标筛选等待全部需要的模型通过相应可靠性验收。"
        "Tg如果无法覆盖正式折分，六目标正式排序保持待决。无模型结果用于决定本轮准入、分组或参数空间。", "",
        "## M07外部隔离", "",
        "继承AP13冻结准入和M01-B/C/D历史接触证据。26条为单列回顾性记录，DDMP继续单独待证。"
        "冻结文件仅绑定原规则、库存和接触证据的哈希。本轮核对了记录ID排他且没有读取新外部结局。"
        "原试样、来源及配方级独立性和逐端点测试可比性须按既定M07协议核查。"
        "外部标签在部署模型、转换器、适用域、阈值与预测区间定版并封存输出前保持隔离。", "",
        f"机器可读参数、输入摘要、内部结果报告及时间线见 `{FREEZE_FILE}`。", "",
    ]
    (out / "V6_Final_Training_Protocol.md").write_text("\n".join(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE)
    args = parser.parse_args()
    decisions, m07, checked = run(args.run)
    config = freeze(args.run, decisions, m07, checked)
    protocol_report(args.run, decisions, config)
    print(f"Verified {checked} nested fold cases, {len(config['Cases'])} frozen search cases. No estimator fitted.")


if __name__ == "__main__":
    main()
