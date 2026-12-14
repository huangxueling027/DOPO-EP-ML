"""Derive conditional baseline eligibility without changing the frozen cohorts or folds."""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE.with_name("V6_Final_Frozen_Modeling_Data")
PRIMARY = "Primary_Group_B_Final"
HISTORICAL = "Paired_Historical_Conditional"
APPROVED = "Paired_Approved_Preknown"
BASELINE = dict(LOI="LOI", PHRR="PHRR", THR="THR", Tg="Tg", TS_MPa="TS",
                Char_yield="CY", FS_MPa="FS", UL94_V0=None)
FOCUS = ("LOI", "PHRR", "THR", "Tg", "TS_MPa")
DELTA = dict(LOI="Delta_LOI", PHRR="Delta_PHRR", THR="Delta_THR", Char_yield="Delta_CY")
PROTOCOL = {
    "LOI": ("method", "standard", "thickness_mm"),
    "PHRR": ("method", "flux_kW_m2", "thickness_mm"),
    "THR": ("method", "flux_kW_m2", "thickness_mm", "interval_s"),
    "Tg": ("method", "criterion", "frequency_Hz", "mode", "ramp_C_min"),
    "TS_MPa": ("method", "standard", "rate_mm_min", "test_temperature", "thickness_mm"),
    "Char_yield": ("method", "temperature_C", "atmosphere", "ramp_C_min"),
    "FS_MPa": ("method", "standard", "rate_mm_min", "thickness_mm"),
}
UNKNOWN = {"", "unknown", "unreported", "unspecified", "not reported", "not stated", "n/a", "nan", "none", "null"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows, header):
    with path.with_suffix(".csv.tmp").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".csv.tmp").replace(path)
    assert len(read_csv(path)) == len(rows), path


def finite(value):
    try:
        num = float(value)
    except (ValueError, TypeError):
        return None
    return num if math.isfinite(num) else None


def normalized(value):
    return " ".join(str(value).strip().casefold().split())


def actual(value):
    text = normalized(value)
    return text not in UNKNOWN and not any(marker in text for marker in ("unknown", "unreported", "unresolved", "not_reported"))


def matches(a, b):
    x, y = finite(a), finite(b)
    if x is not None and y is not None:
        return math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-6)
    return normalized(a) == normalized(b)


def known_incompatible(task, row, conditions):
    method = normalized(conditions.get("method") or row.get("Method_Label", ""))
    if task == "Tg":
        return "dsc" in method and "dma" not in method
    if task in {"PHRR", "THR"}:
        return ("mcc" in method or "micro" in method or "pcfc" in method) and "cone" not in method
    if task == "Char_yield":
        t = finite(conditions.get("temperature_C"))
        return t is not None and not math.isclose(t, 700)
    return False


def protocol_value(key, value):
    norm = normalized(value)
    if key == "method":
        if "dynamic mechanical" in norm:
            return "dma"
        if "differential scanning" in norm:
            return "dsc"
        if "cone" in norm:
            return "cone"
        if "thermogravimet" in norm or norm == "tg":
            return "tga"
        if "oxygen index" in norm:
            return "loi"
        if "tensile" in norm:
            return "tensile"
        if "flexur" in norm or "bending" in norm:
            return "flexural"
    if key == "atmosphere":
        return {
            "nitrogen": "n2", "n₂": "n2", "argon": "ar", "flowing nitrogen": "n2",
            "flowing air": "air", "ambient air": "air",
        }.get(norm, norm)
    if key == "criterion":
        return norm.replace("δ", "delta").replace(" ", "_").replace("tanδ", "tan_delta")
    return norm


def protocol_conflict(task, sample, control):
    differences = []
    for key in PROTOCOL[task]:
        left, right = sample.get(key), control.get(key)
        if actual(left) and actual(right) and not matches(protocol_value(key, left), protocol_value(key, right)):
            # Parallel specimen standards can use compatible methods; record the
            # discrepancy but do not silently decide equivalence.
            differences.append(key)
    return "|".join(differences)


def identity_conflict(sample, control):
    if sample["Record_ID"] == control["Record_ID"]:
        return "Named_Control_Is_Prediction_Target"
    if sample["Group_B_ID"] != control["Group_B_ID"]:
        return "Named_Control_Outside_Frozen_Group"
    if control["Role"] != "Neat":
        return "Named_Control_Not_Actual_Neat"
    if sample["Reference"] != control["Reference"]:
        return "Named_Control_From_Different_Source"
    return ""


def qualify(row, database, groups_by_source, ledger, proxy_ids):
    task, rid = row["Task"], row["Record_ID"]
    endpoint = BASELINE[task]
    history = database[rid].get(f"EP_matrix_{endpoint}", "") if endpoint else ""
    value = finite(history)
    preapproved = row["Pred_B_Eligible"] == "Yes"
    prior_delta = ledger.get((DELTA.get(task), rid), {})
    observed_delta_pair = prior_delta.get("Main_Admission") == "Yes" and prior_delta.get("Role") == "Modified"
    condition = json.loads(row["Conditions_JSON"] or "{}")
    pair_routes = []
    # Direct artifact relation and already authorized Delta relation can corroborate
    # a sample-specific control. Neither an identical number nor a proxy creates a link.
    if preapproved:
        pair_routes.append(("Frozen_Pred_B_Approved", row["Pred_B_Baseline_Record_ID"],
                            row["Pred_B_Baseline_Value"]))
    if row["Baseline_Record_ID"]:
        pair_routes.append(("Frozen_Absolute_Pair_Ledger", row["Baseline_Record_ID"], row["Baseline_Value"]))
    if observed_delta_pair and prior_delta.get("Baseline_Record_ID"):
        pair_routes.append(("Frozen_Delta_Qualified_Pair", prior_delta["Baseline_Record_ID"],
                            prior_delta["Baseline_Value"]))
    ids = {i for _, i, _ in pair_routes if i}
    control_id = next(iter(ids)) if len(ids) == 1 else ""
    control = ledger.get((task, control_id))
    src = row["Reference"]
    source_groups = groups_by_source.get(src, set())
    corroboration = (
        "Frozen_Pred_B_Approval" if preapproved else
        "Frozen_Absolute_Or_Delta_Pair_Ledger" if pair_routes else
        "Authenticated_Historical_EP_matrix_Extraction"
    )
    control_protocol = json.loads(control["Conditions_JSON"] or "{}") if control else {}
    condition_diff = protocol_conflict(task, condition, control_protocol) if endpoint else ""
    unresolved = [key for key in PROTOCOL.get(task, ())
                  if not (actual(condition.get(key)) and actual(control_protocol.get(key)))]
    if not endpoint:
        status = "Not_Applicable_No_Matched_Endpoint_Column"
    elif row["Role"] == "Neat":
        status = "Excluded_Actual_Neat_Self_Target"
    elif row["Role"] != "Modified":
        status = "Excluded_Not_Confirmed_Modified"
    elif known_incompatible(task, row, condition):
        status = "Excluded_Incompatible_Outcome_Test"
    elif preapproved:
        # Preserve the 97 frozen core approvals (and the 9 auxiliary CY approvals).
        # Check identities before admitting any of these into a new paired run.
        if not control or identity_conflict(row, control) or finite(pair_routes[0][2]) is None:
            raise ValueError(f"Inconsistent approved comparator: {task} {rid}")
        value = finite(pair_routes[0][2])
        status = "Admitted_Frozen_Approved_Preknown"
    elif value is None:
        status = "Excluded_Historical_Baseline_Missing_Or_Nonfinite"
    elif task != "Tg" and value < 0 or task in {"LOI", "Char_yield"} and value > 100:
        status = "Excluded_Historical_Value_Out_Of_Physical_Range"
    elif not src or src != database[rid]["Reference"]:
        status = "Excluded_Unresolved_Extraction_Source"
    elif len(ids) > 1:
        status = "Excluded_Conflicting_Named_Control_Identity"
    elif control_id and not control:
        status = "Excluded_Named_Control_Unresolved"
    elif control and identity_conflict(row, control):
        status = "Excluded_" + identity_conflict(row, control)
    elif not control and source_groups != {row["Group_B_ID"]}:
        status = "Excluded_Anonymous_Control_Source_Crosses_Group_B"
    elif control and (known_incompatible(task, control, control_protocol) or condition_diff):
        status = "Excluded_Observed_Noncomparable_Control_Test"
    elif control and control["Main_Admission"] != "Yes" and actual(control["Original_Frozen_Value"]):
        status = "Excluded_Named_Control_Endpoint_Not_Qualified"
    elif any(actual(v) and not matches(v, value) for _, _, v in pair_routes):
        status = "Excluded_Observed_Pair_Value_Conflict"
    elif control and finite(control["Target_Usable"]) is not None and not matches(control["Target_Usable"], value):
        status = "Excluded_Observed_Named_Control_Value_Conflict"
    elif task == "Char_yield" and not observed_delta_pair:
        # CY700 is defined at 700 C, but thermal atmosphere/program must also
        # match the baseline. Retain unresolved cases as such, not as a conflict.
        status = "Held_CY700_Comparator_Program_Unknown"
    else:
        status = "Admitted_Named_History" if control else "Admitted_Historical_Conditional_Unnamed"
    admitted = status.startswith("Admitted")
    return dict(
        Task=task, Record_ID=rid, Group_B_ID=row["Group_B_ID"],
        Baseline_Value=value if admitted else "", Pair_Admission="Yes" if admitted else "No", Status=status,
        Historical_EP_matrix_Field=f"EP_matrix_{endpoint}" if endpoint else "", Historical_EP_matrix_Value=history,
        Role=row["Role"], Reference=src, DOI=row["DOI"], Source_Group_B_Count=len(source_groups),
        Prior_Frozen_Pred_B=row["Pred_B_Eligible"], Baseline_Record_ID=control_id,
        Named_Control_ID_Status=("Recorded" if control_id else "Conflicting" if len(ids) > 1 else "Not_Independently_Recorded"),
        Pair_List_Provenance="|".join(r for r, _, _ in pair_routes), Evidence_Tier=corroboration,
        New_Pair_Evidence_Status=("Existing_Pair_Evidence" if pair_routes else "No_New_Pair_Evidence_ID"),
        Domain_Assumption=("Measured_Independently_Before_Prediction" if admitted else ""),
        Sample_Conditions_JSON=row["Conditions_JSON"], Baseline_Conditions_JSON=control["Conditions_JSON"] if control else "",
        Known_Protocol_Differences=condition_diff, Unresolved_Protocol_Fields="|".join(unresolved),
        Control_Group_B_ID=control["Group_B_ID"] if control else "",
        Historical_Proxy_IDs_For_Review_Only="|".join(sorted(proxy_ids.get(rid, set()))),
        Prior_Delta_Provenance=prior_delta.get("Pair_Provenance", ""),
        Prior_Delta_Admitted=prior_delta.get("Main_Admission", ""),
        Endpoint_Evidence=row["Evidence"], Endpoint_Qualification_Reason=row["Reason"],
    )


def project_members(rows, keys, origin, destination):
    projected = []
    for row in rows:
        key = row["Task"], row["Record_ID"]
        if row["Analysis_Set"] != origin or key not in keys:
            continue
        control = keys[key]["Baseline_Record_ID"]
        projected.append(dict(row, Analysis_Set=destination,
                              Matched_Baseline_Record_ID=control or row["Matched_Baseline_Record_ID"]))
    return projected


def feasibility(rows, ids, membership):
    partitions = defaultdict(list)
    for r in rows:
        partitions[r["Outer_Fold"], r["Inner_Fold"], r["Split_Role"]].append(r)
    min_test = len(ids)
    min_validation = len(ids)
    seen_outer = Counter()

    def split(left, right, expected):
        assert left and right, "Empty inherited fold role after projection"
        x, y = [{m["Record_ID"] for m in role} for role in (left, right)]
        assert len(x) == len(left) and len(y) == len(right), "Duplicate records within inherited role"
        assert x.isdisjoint(y) and x | y == expected, "Inherited roles fail record isolation or coverage"
        lg, rg = [{m["Group_B_ID"] for m in role} for role in (left, right)]
        assert lg.isdisjoint(rg), "Group-B boundary violated"
        lc, rc = [{m["Matched_Baseline_Record_ID"] for m in role} - {""} for role in (left, right)]
        assert lc.isdisjoint(rc), "Named controls cross fold boundary"
        for m in left + right:
            ctrl = m["Matched_Baseline_Record_ID"]
            assert m["Group_B_ID"] == membership[m["Record_ID"]] == m["Split_Group_ID"], "Inherited grouping changed"
            assert not ctrl or ctrl != m["Record_ID"] and membership.get(ctrl) == m["Group_B_ID"], "Control crosses frozen Group-B"
        return x, y, len(rg)

    try:
        for outer in "12345":
            train, test, n_test = split(partitions[outer, "", "outer_train"],
                                        partitions[outer, "", "outer_test"], ids)
            seen_outer.update(test)
            min_test = min(min_test, n_test)
            seen_inner = Counter()
            for inner in "12345":
                _, valid, n_valid = split(partitions[outer, inner, "inner_train"],
                                          partitions[outer, inner, "inner_validation"], train)
                seen_inner.update(valid)
                min_validation = min(min_validation, n_valid)
            assert seen_inner == Counter(train), "Inherited inner folds fail complete unique validation coverage"
        assert seen_outer == Counter(ids), "Inherited outer folds fail complete unique test coverage"
    except AssertionError as exc:
        return False, str(exc), "", ""
    return True, "", min_test, min_validation


def run():
    db_file = FROZEN / "data_v6_final_frozen.csv"
    database = {r["Record_ID"]: r for r in read_csv(db_file)}
    group_rows = read_csv(FROZEN / "Group_B_Final_Membership.csv")
    membership = {r["Record_ID"]: r["Group_B_ID"] for r in group_rows}
    assert len(database) == len(membership) == 599 and set(database) == set(membership)
    assert len(set(membership.values())) == 121 and len(next(iter(database.values()))) == 66
    assert len({r["Reference"] for r in database.values()}) == 130
    groups_by_source = defaultdict(set)
    for rid, row in database.items():
        groups_by_source[row["Reference"]].add(membership[rid])
    raw_ledger = read_csv(FROZEN / "V6_Final_Task_Eligibility.csv")
    ledger = {(r["Task"], r["Record_ID"]): r for r in raw_ledger}
    assert len(ledger) == len(raw_ledger) and sum(r["Main_Admission"] == "Yes" for r in raw_ledger) == 4186
    audit = HERE.parents[2] / "02_M01_Audit" / "M01_D_Baseline_Matching_Audit.csv"
    proxy_ids = defaultdict(set)
    for r in read_csv(audit):
        if r["Record_Type"] == "Candidate_Link":
            proxy_ids[r["Record_ID"]].add(r["Neat_Record_ID"])
    records = [qualify(row, database, groups_by_source, ledger, proxy_ids)
               for row in raw_ledger if row["Task"] in BASELINE and row["Main_Admission"] == "Yes"]
    assert sum(r["Prior_Frozen_Pred_B"] == "Yes" and r["Task"] in FOCUS for r in records) == 97
    assert all(r["Pair_Admission"] == "Yes" for r in records if r["Prior_Frozen_Pred_B"] == "Yes")
    expected = dict(LOI=464, PHRR=273, THR=270, Tg=250, TS_MPa=190)
    assert {task: sum(r["Task"] == task and r["Role"] == "Modified"
                      and finite(r["Historical_EP_matrix_Value"]) is not None for r in records)
            for task in FOCUS} == expected
    fold_file = FROZEN / "V6_Final_Fold_Membership.csv"
    frozen_folds = read_csv(fold_file)
    scopes, drops, members = [], [], []
    for task in BASELINE:
        table = [r for r in records if r["Task"] == task]
        hist = [r for r in table if r["Role"] == "Modified" and finite(r["Historical_EP_matrix_Value"]) is not None]
        for name, origin in ((HISTORICAL, PRIMARY), (APPROVED, "Paired_Pred_AB")):
            candidates = {(task, r["Record_ID"]): r for r in table if r["Pair_Admission"] == "Yes"
                          and (name == HISTORICAL or r["Prior_Frozen_Pred_B"] == "Yes")}
            ids = {record for _, record in candidates}
            projected = project_members(frozen_folds, candidates, origin, name)
            ok, issue, min_test, min_validation = feasibility(projected, ids, membership) if ids else (
                False, "No eligible record for this existing fold design", "", ""
            )
            scopes.append(dict(Task=task, Analysis_Set=name, Rows=len(ids),
                               Group_B_Count=len({membership[rid] for rid in ids}),
                               Modified_Historical_Nonempty=len(hist),
                               Frozen_Pred_B_Count=sum(r["Prior_Frozen_Pred_B"] == "Yes" for r in table),
                               Named_Control_Count=len({r["Baseline_Record_ID"] for r in candidates.values()} - {""}),
                               Named_Control_Rows=sum(bool(r["Baseline_Record_ID"]) for r in candidates.values()),
                               Missing_Comparator_ID_Admitted=sum(not r["Baseline_Record_ID"] for r in candidates.values()),
                               Existing_Fold_Origin=origin, Feasible="Yes" if ok else "No", Reason=issue,
                               Min_Outer_Test_Groups=min_test, Min_Inner_Validation_Groups=min_validation))
            if ok:
                members.extend(projected)
            if name == HISTORICAL:
                drops.extend(dict(Task=task, Status=status, Rows=size)
                             for status, size in sorted(Counter(r["Status"] for r in table).items()))
    save_csv(HERE / "Baseline_Eligibility.csv", records, list(records[0]))
    save_csv(HERE / "Baseline_Paired_Folds.csv", members, list(frozen_folds[0]))
    save_csv(HERE / "Baseline_Scope_Statistics.csv", scopes, list(scopes[0]))
    save_csv(HERE / "Baseline_Status_Statistics.csv", drops, list(drops[0]))
    print(json.dumps({"qualification_rows": len(records), "projected_member_rows": len(members),
                      "scopes": [{k: row[k] for k in ("Task", "Analysis_Set", "Rows", "Group_B_Count", "Feasible")}
                                 for row in scopes]}, ensure_ascii=False))


if __name__ == "__main__":
    run()

