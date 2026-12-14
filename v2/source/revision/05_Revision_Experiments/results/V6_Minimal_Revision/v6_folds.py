"""Freeze literature cohorts on the existing Group-B graph. No estimator is fitted."""

from argparse import ArgumentParser
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
AP13 = HERE.parent / "AP13_M03_EF"
P0 = HERE.parent / "M03_CD_20261126T222630305606_UTC8" / "M03-CD"
RECOVERY_SOURCE_INDEX = HERE.parent / "M03_CD_R" / "M03_CD_R_Evidence_Recovery_Queue.csv"
sys.path.append(str(AP13))
from m03_f_splits import (
    InfeasibleSplit, SplitRow, allocate_nested, baseline_group_status, counts_for,
    feasibility, read_csv, record_folds, unique_index, write_csv,
)

TASKS = ("LOI", "PHRR", "THR", "UL94_V0", "Tg", "TS_MPa", "Char_yield", "FS_MPa",
         "Delta_LOI", "Delta_PHRR", "Delta_THR", "Delta_CY")
STRATIFIED_METHODS = {"Tg", "Char_yield"}
PAIR_TASKS = {"LOI", "PHRR", "THR"}
GRAPH_SIZE = 428
FOLD_MEMBER_FIELDS = ("Task", "Analysis_Set", "Condition_Stratum", "Outer_Fold",
                      "Inner_Fold", "Split_Role", "Record_ID", "Group_B_ID",
                      "Split_Group_ID", "Matched_Baseline_Record_ID", "UL94_V0_Class")
FOLD_STAT_FIELDS = FOLD_MEMBER_FIELDS[:6] + tuple(counts_for(()))
PAIR_FIELDS = ("Task", "Delta_Task", "Record_ID", "Matched_Baseline_Record_ID",
               "Group_B_ID", "Pair_Evidence_IDs", "Deployment_Availability",
               "Absolute_In_Formal_Cohort", "Delta_In_Formal_Cohort",
               "Group_Protection", "Paired_Comparison_Disposition")


def is_yes(value):
    return str(value).strip().casefold() in {"yes", "true", "1"}


def same_number(a, b):
    try:
        x, y = Decimal(str(a)), Decimal(str(b))
        return x.is_finite() and y.is_finite() and x == y
    except InvalidOperation:
        return False


def as_stratum(row):
    return (row.get("Condition_Stratum") or row.get("DMA_CY_Separate_Stratum") or "").strip()


def keyed_rows(rows, *fields):
    return {key[0] if len(key) == 1 else key: row
            for key, row in unique_index(rows, *fields).items()}


def check_graph(membership, edges, identities):
    groups = {record: row["Group_B_ID"] for record, row in membership.items()}
    if set(groups) != set(identities):
        raise ValueError("Canonical identities and v3 Group-B differ in Record_ID coverage")
    for row in edges:
        a, b = row["Record_ID"], row["Linked_Record_ID"]
        if a not in groups or b not in groups or not groups[a] or groups[a] != groups[b]:
            raise ValueError(f"Approved edge crosses or escapes its Group-B: {a}, {b}")
    by_structure = defaultdict(set)
    for record, row in identities.items():
        key = row["Actual_Main_Structure_ID"].strip()
        if key and groups[record]:
            by_structure[key].add(groups[record])
    if any(len(parts) > 1 for parts in by_structure.values()):
        raise ValueError("Same assigned actual positive main structure belongs to multiple Group-Bs")
    return groups


def merge_group_labels(groups, attributes, prefix):
    """Merge whole v3 components sharing a nonempty key, including transitive links."""
    parent = {g: g for g in groups.values() if g}

    def representative(g):
        root = g
        while parent[root] != root:
            root = parent[root]
        while g != root:
            following = parent[g]
            parent[g] = root
            g = following
        return root

    seen = {}
    for record in sorted(groups):
        g = groups[record]
        attr = attributes.get(record, "")
        if not g or not attr:
            continue
        first = seen.setdefault(attr, g)
        a, b = sorted((representative(first), representative(g)))
        parent[b] = a
    return {r: prefix + representative(g) if g else "" for r, g in groups.items()}


def sensitivity_labels(groups, identities, audited_sources):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    cache = {}
    scaffold_key, source_key, status, source_status = {}, {}, {}, {}
    restored = defaultdict(set)
    for item in audited_sources:
        doi = item["Normalized_DOI_Or_Local_Crosswalk"].strip().casefold()
        if doi.startswith("10."):
            restored[item["Record_ID"]].add(doi)
    for record, identity in identities.items():
        smiles = identity["Actual_Main_SMILES"].strip()
        key = ""
        state = "No_Actual_Main_Structure"
        if smiles and identity["Actual_Main_Structure_ID"].strip():
            if smiles not in cache:
                mol = Chem.MolFromSmiles(smiles)
                cache[smiles] = None if mol is None else MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
            key = cache[smiles] or ""
            state = "Computed_Murcko" if key else (
                "No_Ring_Scaffold_Retain_Group_B" if cache[smiles] == "" else "Unparsed_Retain_Group_B"
            )
        scaffold_key[record], status[record] = key, state
        doi = identity["DOI"].strip().casefold()
        status_for_source = "Canonical_Identity"
        if not doi:
            candidates = restored[record]
            doi = next(iter(candidates)) if len(candidates) == 1 else ""
            status_for_source = "Prior_Audited_Source_Crosswalk" if doi else "Unresolved_Source"
        source_key[record], source_status[record] = doi, status_for_source
    scaffold = merge_group_labels(groups, scaffold_key, "SCF|")
    reference = merge_group_labels(groups, source_key, "REF|")
    mappings = [
        {"Record_ID": r, "Group_B_ID": groups[r], "Scaffold_Sensitivity_Group_ID": scaffold[r],
         "Reference_Sensitivity_Group_ID": reference[r], "Actual_Main_Murcko_Key": scaffold_key[r],
         "Actual_Main_Scaffold_State": status[r], "Normalized_Source_Key": source_key[r],
         "Source_Key_Evidence": source_status[r]}
        for r in sorted(groups)
    ]
    return scaffold, reference, mappings


def split_rows(ledger, task, split_groups):
    result = []
    for row in ledger:
        record = row["Record_ID"]
        label = str(row["Target_Usable"]).strip() if task == "UL94_V0" else ""
        if task == "UL94_V0" and label not in {"0", "1"}:
            raise ValueError(f"Formally admitted UL94 target is not a verified binary label: {record}")
        result.append(SplitRow(record, split_groups[record], label))
    return tuple(result)


def partitions_by_condition(task, rows):
    if task not in STRATIFIED_METHODS:
        return [("", rows)], []
    buckets = defaultdict(list)
    held = []
    for row in rows:
        stratum = as_stratum(row)
        if stratum:
            buckets[stratum].append(row)
        else:
            held.append(row)
    return sorted(buckets.items()), held


def check_admissions(ledger, groups):
    if set(ledger) != {(r, task) for r in groups for task in TASKS}:
        raise ValueError("Expected one eligibility key for each of 599 records and each of 12 tasks")
    formal = defaultdict(list)
    for (record, task), row in ledger.items():
        if row["Group_B_ID"] != groups[record]:
            raise ValueError(f"Task projection changes Group-B v3 for {record} / {task}")
        if not is_yes(row["Formal_Admission"]):
            continue
        if not groups[record] or not str(row["Target_Usable"]).strip():
            raise ValueError(f"Formally admitted record lacks target or official group: {record} / {task}")
        formal[task].append(row)
    return formal


def checked_pairs(ledger, audited, evidence, groups):
    paired, rows = defaultdict(list), []
    known_deltas = {(pair["Record_ID"], pair["Delta_Task"]) for pair in audited}
    for key, row in ledger.items():
        if key[1].startswith("Delta_") and is_yes(row["Formal_Admission"]) and key not in known_deltas:
            raise ValueError(f"Formally admitted Delta lacks an existing verified endpoint pair: {key}")
    for pair in audited:
        task, delta, record = pair["Task"], pair["Delta_Task"], pair["Record_ID"]
        control = pair["Matched_Baseline_Record_ID"]
        base_row, delta_row = ledger[record, task], ledger[record, delta]
        group_state = baseline_group_status(record, control, groups)
        audit_ids = set(pair["Pair_Evidence_IDs"].split("|")) - {""}
        if not any(
            candidate in evidence
            and evidence[candidate]["Record_ID"] == record
            and evidence[candidate]["Baseline_Record_ID"] == control
            and evidence[candidate]["Task"] == task
            and evidence[candidate]["State"] == "Endpoint_Verified"
            and evidence[candidate]["Compatible_Conditions"] == "Yes"
            and evidence[candidate]["Pred_B_Availability"] == "User_must_supply_matched_measurement_before_inference"
            for candidate in audit_ids
        ):
            raise ValueError(f"Unverified evidence in frozen AP13 pair: {record} / {task}")
        base_in = is_yes(base_row["Formal_Admission"])
        delta_in = is_yes(delta_row["Formal_Admission"])
        pair_is_current = (
            group_state == "Same_Group"
            and base_row.get("Baseline_Record_ID") == control
            and same_number(base_row.get("Baseline_Value", ""), pair["Matched_Baseline_Observed_Outcome"])
            and same_number(base_row["Target_Usable"], pair["Modified_Observed_Outcome"])
        )
        if delta_in and (
            not pair_is_current
            or delta_row.get("Baseline_Record_ID") != control
            or not same_number(delta_row["Target_Usable"], pair["Observed_Delta_Modified_Minus_Baseline"])
        ):
            raise ValueError(f"Formally admitted Delta does not preserve the frozen same-group endpoint pair: {record} / {delta}")
        if task not in PAIR_TASKS:
            reason = "No_Absolute_Arm_Frozen_For_This_Endpoint"
        elif base_in and pair_is_current:
            paired[task].append(base_row)
            reason = "Both_Arms_Same_Group_If_Matched_Baseline_Available_At_Inference"
        elif not base_in:
            reason = "Absolute_Record_Outside_Formal_Cohort"
        else:
            reason = "Frozen_Endpoint_Pair_Not_Carried_Through_Current_Contract"
        rows.append({
            "Task": task, "Delta_Task": delta, "Record_ID": record,
            "Matched_Baseline_Record_ID": control, "Group_B_ID": groups[record],
            "Pair_Evidence_IDs": pair["Pair_Evidence_IDs"],
            "Deployment_Availability": pair["Baseline_Deployment_Availability"],
            "Absolute_In_Formal_Cohort": "Yes" if base_in else "No",
            "Delta_In_Formal_Cohort": "Yes" if delta_in else "No",
            "Group_Protection": group_state, "Paired_Comparison_Disposition": reason,
        })
    return paired, rows


def collect_diagnostics(plan, official_groups, member_rows, stat_rows):
    task, analysis, stratum, rows, split_groups, emit_members = plan
    inputs = split_rows(rows, task, split_groups)
    stats = []
    status = "Confirmed_Compliant"
    reason = "Actual_Nested_5x5_Feasible_Pending_Training_Review"
    matched_controls = {}
    if analysis == "Paired_Pred_AB" or task.startswith("Delta_"):
        matched_controls = {x["Record_ID"]: x["Baseline_Record_ID"] for x in rows}
    try:
        folds = allocate_nested(inputs, classification=task == "UL94_V0")
        members, stats = record_folds(folds, task, analysis, matched_controls)
        if emit_members:
            for m in members:
                official_id = official_groups[m["Record_ID"]]
                baseline = m["Matched_Baseline_Record_ID"]
                if baseline and baseline_group_status(m["Record_ID"], baseline, official_groups) != "Same_Group":
                    raise ValueError(f"Matched baseline escapes actual Group-B: {m['Record_ID']} / {baseline}")
                member_rows.append({**m, "Condition_Stratum": stratum,
                                    "Split_Group_ID": m["Group_B_ID"], "Group_B_ID": official_id})
            stat_rows.extend({**s, "Condition_Stratum": stratum} for s in stats)
        else:
            reason = "Actual_Nested_5x5_Feasible_Sensitivity_Not_Frozen_For_Main_Training"
    except InfeasibleSplit as error:
        status, reason = "Confirmed_Issue", str(error)
    return feasibility(task, analysis, inputs, status, reason, stats, stratum)


def generate(out):
    ledger = keyed_rows(read_csv(out / "V6_Task_Admission_And_Exclusion.csv"), "Record_ID", "Task")
    membership = keyed_rows(read_csv(AP13 / "Group_B_v3_Membership.csv"), "Record_ID")
    edges = read_csv(AP13 / "Group_B_v3_Full_Graph.csv")
    identities = keyed_rows(read_csv(P0 / "canonical_identity.csv"), "Record_ID")
    if len(membership) != 599 or len(edges) != GRAPH_SIZE:
        raise ValueError("Expected the frozen 599-record Group-B v3 with all 428 graph edges")
    groups = check_graph(membership, edges, identities)
    formal = check_admissions(ledger, groups)
    strict = keyed_rows(read_csv(AP13 / "P1_Task_Eligibility.csv"), "Record_ID", "Task")
    audited = read_csv(AP13 / "M03_F_Pair_Cohorts.csv")
    evidence = keyed_rows(read_csv(AP13 / "Baseline_and_Group_Evidence_Registry.csv"), "Evidence_ID")
    paired, pair_audit = checked_pairs(ledger, audited, evidence, groups)
    scaffold, reference, mapping = sensitivity_labels(groups, identities, read_csv(RECOVERY_SOURCE_INDEX))

    members, stats, decisions = [], [], []
    for task in TASKS:
        primary = formal[task]
        split_plans, held = partitions_by_condition(task, primary)
        primary_decisions = []
        for stratum, rows in split_plans:
            plans = [("Primary_Group_B_v3", rows, groups, True),
                     ("AP13_High_Evidence_Intersection", [r for r in rows if
                       strict[r["Record_ID"], task]["P1_Strict_Grouped"] == "Yes"], groups, False),
                     ("Scaffold_Sensitivity_Group_B_Union", rows, scaffold, False),
                     ("Reference_Sensitivity_Group_B_Union", rows, reference, False)]
            if task in {"LOI", "UL94_V0"} and any("Known_Thickness_Sensitivity" in row for row in rows):
                plans.append(("Known_Thickness_Sensitivity", [r for r in rows if
                              is_yes(r.get("Known_Thickness_Sensitivity", ""))], groups, False))
            for analysis, selected, split_groups, emit in plans:
                result = collect_diagnostics(
                    (task, analysis, stratum, selected, split_groups, emit), groups, members, stats,
                )
                decisions.append(result)
                if emit:
                    primary_decisions.append(result)
        if task in STRATIFIED_METHODS:
            passed = sum(x["Audit_Status"] == "Confirmed_Compliant" for x in primary_decisions)
            status = "Confirmed_Compliant" if passed and passed == len(primary_decisions) and not held else (
                "Potential_Risk" if passed else "Missing_Evidence"
            )
            reason = (f"{passed}/{len(primary_decisions)} condition strata pass strict nested 5x5; "
                      f"{len(held)} admitted rows have unresolved strata; no cross-stratum pool")
            decisions.append(feasibility(task, "Method_Strata_Overview",
                                         split_rows(primary, task, groups), status, reason))
        if task in PAIR_TASKS:
            pairs = paired[task]
            decisions.append(collect_diagnostics(
                (task, "Paired_Pred_AB", "", pairs, groups, True), groups, members, stats,
            ))
    write_csv(out / "V6_Fold_Membership.csv", members, FOLD_MEMBER_FIELDS)
    write_csv(out / "V6_Fold_Statistics.csv", stats, FOLD_STAT_FIELDS)
    decision_fields = tuple("Condition_Stratum" if name == "Condition_Stratum_JSON" else name
                            for name in decisions[0])
    for decision in decisions:
        decision["Condition_Stratum"] = decision.pop("Condition_Stratum_JSON")
    write_csv(out / "V6_Fold_Feasibility.csv", decisions, decision_fields)
    write_csv(out / "V6_Fold_Pair_Cohorts.csv", pair_audit, PAIR_FIELDS)
    write_csv(out / "V6_Fold_Sensitivity_Grouping.csv", mapping)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE)
    args = parser.parse_args()
    generate(args.run)


if __name__ == "__main__":
    main()

