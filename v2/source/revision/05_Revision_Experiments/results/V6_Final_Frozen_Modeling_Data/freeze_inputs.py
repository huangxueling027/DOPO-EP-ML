"""Freeze user-approved records and deterministic, no-fit Group-B memberships."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.with_name("V6_Final_User_Approved_Data")
sys.path.insert(0, str(SOURCE))
import approve_data_scope as candidate

old = candidate.prior
ROOT, M02 = old.ROOT, old.M02
DB = "data_v6_final_frozen.csv"
ELIGIBILITY = "V6_Final_Task_Eligibility.csv"
GROUPS = "Group_B_Final_Membership.csv"
FOLDS = "V6_Final_Fold_Membership.csv"
STATISTICS = "V6_Final_Frozen_Task_Statistics.csv"
PRIMARY = "Primary_Group_B_Final"
UL_EXTENSION = "UL94_Extended_Sensitivity"
LOCK_DIGEST = "6277d1ea9883aef8b1c6e9de57878a8cbead1cdbc7480f17052404e3614fc89e"
EXPECTED = {"LOI": 599, "PHRR": 406, "THR": 397, "UL94_V0": 580, "Tg": 336,
            "TS_MPa": 256, "Char_yield": 196, "FS_MPa": 228, "Delta_LOI": 468,
            "Delta_PHRR": 289, "Delta_THR": 283, "Delta_CY": 148}


def write(name, data):
    path = HERE / name
    assert data
    old.save(path, data)
    result = old.read(path)
    assert result == [{k: str(row.get(k, "")) for k in result[0]} for row in data], name


def protect():
    checks = candidate.check_protected()
    checks[SOURCE / candidate.DB_NAME] = LOCK_DIGEST
    for name in ("V6_Final_Task_Eligibility.csv", GROUPS, "Group_B_Final_Edges.csv",
                 "V6_Final_Fold_Feasibility.csv", candidate.FOLDS, candidate.REMAIN,
                 "Domain_Material_Feature_Contract.csv", old.CORRECTIONS, "Endpoint_Decisions.csv",
                 "Tg_Decisions.csv", "Domain_Decisions.csv"):
        path = SOURCE / name
        checks[path] = old.sha(path)
    assert all(old.sha(p) == h for p, h in checks.items())
    return checks


def approved_scalars(raw):
    expected = {
        "DOPO_EP_0531": {"Tg_℃": 164, "EP_matrix_Tg": 159, "Delta_Tg": 5},
        "DOPO_EP_0461": {"TS_MPa": 48, "EP_matrix_TS": 51.6, "Delta_TS": -3.6},
    }
    for rid, fields in expected.items():
        for field, value in fields.items():
            assert old.same(raw[rid][field], value), (rid, field, raw[rid][field])
    assert raw["DOPO_EP_0016"]["UL94"] == "HB" and raw["DOPO_EP_0016"]["UL94_num"] == ""


def inherit_pred_b(raw, rows, groups):
    registry = old.keyed(old.read(M02 / "V6_Task_Admission_And_Exclusion.csv"), "Record_ID", "Task")
    for row in old.read(M02 / "V6_Task_Feature_Values.csv"):
        value = row["Verified_Preknown_Baseline"]
        if not value:
            continue
        rid, task = key = row["Record_ID"], row["Task"]
        item = rows[key]
        control = registry[key]["Baseline_Record_ID"]
        if item["Main_Admission"] != "Yes" or not control:
            continue
        assert groups[rid] == groups[control] and control != rid
        if old.same(value, raw[control][old.TARGETS[task]]):
            item.update(Pred_B_Eligible="Yes", Pred_B_Baseline_Value=value, Pred_B_Baseline_Record_ID=control,
                        Pred_B_Provenance="M02 verified preknown named comparator, same observed value and final group")


def freeze_eligibility(raw, groups):
    source = old.keyed(old.read(SOURCE / ELIGIBILITY), "Record_ID", "Task")
    risk = {r["Record_ID"]: r for r in old.read(HERE / "V6_UL94_Program_Risk.csv")}
    assert len(risk) == 19 and risk["DOPO_EP_0016"]["Extended_Label_Eligible"] == "No"
    holds = old.read(SOURCE / candidate.REMAIN)
    only_dsc = {r["Record_ID"]: r for r in holds if r["Task"] == "Tg" and r["Record_ID"] != "DOPO_EP_0531"}
    assert len(only_dsc) == 21 and all(r["Actual_Limitation"].lower().find("dsc") >= 0 for r in only_dsc.values())
    for (rid, task), row in source.items():
        assert row["Group_B_ID"] == groups[rid]
        row.update(Prior_Candidate_Admission=row["Admission"], Main_Admission=row["Admission"],
                   UL94_Extended_Admission="No", UL94_Risk_Key="No", UL94_Risk_Limit="",
                   Method_Label="", Approval_Decision="Inherit_Previous_User_Scope",
                   Pred_B_Eligible="No", Pred_B_Baseline_Value="", Pred_B_Baseline_Record_ID="", Pred_B_Provenance="")
        if task == "UL94_V0":
            row["Main_Admission"] = "Yes" if row["Admission"] == "Yes" and rid not in risk else "No"
            row["UL94_Extended_Admission"] = row["Main_Admission"]
            if rid in risk:
                record = risk[rid]
                row.update(UL94_Risk_Key="No" if rid == "DOPO_EP_0016" else "Yes",
                           UL94_Risk_Limit=record["Reason"], Reported_UL94_Grade=record["Reported_Grade"],
                           Conditions_JSON=record["Conditions_JSON"], Evidence=record["Evidence"],
                           Approval_Decision="HB_Excluded" if rid == "DOPO_EP_0016" else "Program_Risk_Sensitivity_Only",
                           Human_Decision="No", UL94_Extended_Admission=record["Extended_Label_Eligible"],
                           Admitted_Value=record["Effective_Binary_Label"])
        if task == "Tg":
            cond = candidate.conditions(row)
            if rid in only_dsc:
                assert row["Main_Admission"] == "No"
                cond.update(method="DSC")
                row.update(Method_Label="DSC_confirmed", Approval_Decision="Keep_Observed_DSC_Outside_DMA",
                           Human_Decision="No")
            elif rid == "DOPO_EP_0531":
                cond.update(method="DMA", basis="User_selected_PTDoB_Table_1")
                for name in ("frequency_Hz", "ramp_C_min", "mode", "criterion"):
                    if not cond.get(name):
                        cond[name] = "Unknown"
                row.update(Main_Admission="Yes", Admitted_Value=raw[rid]["Tg_℃"],
                           Method_Label="DMA_Table1_User_Approved", Human_Decision="No",
                           Evidence=row["Evidence"]+" | Final user approval §1.2; Table 1 selected over prose",
                           Approval_Decision="Table_1_164C_159C_5C", Reason="User_Approved_Exact_Table1_DMA_Tg")
            elif row["Main_Admission"] == "Yes":
                cond["method"] = "DMA"
                row["Method_Label"] = "DMA_historical_or_source_verified"
            row["Conditions_JSON"] = candidate.compact(cond)
        if (rid, task) == ("DOPO_EP_0461", "TS_MPa"):
            cond = candidate.conditions(row)
            cond.update(user_approved_historical_curve_extraction=True,
                        endpoint_limit="Plotted terminal stress and maximum stress differ; historical digitization, not printed exact value")
            row.update(Main_Admission="Yes", Admitted_Value=raw[rid]["TS_MPa"], Human_Decision="No",
                       Method_Label="Tensile_Curve_Historical_Endpoint_Limited", Conditions_JSON=candidate.compact(cond),
                       Evidence=row["Evidence"]+" | Final user approval §1.5; original historical 48 MPa, matched 51.6 MPa",
                       Approval_Decision="Historical_Curve_48MPa", Reason="User_Approved_Historical_Tensile_Curve_Extraction")
        row["Formal_Admission"] = row["Main_Admission"]
        row["Admission"] = row["Main_Admission"]
        row["Condition_Stratum"] = ""
        row["Target_Usable"] = row["Admitted_Value"] if (
            row["Main_Admission"] == "Yes" or row["UL94_Extended_Admission"] == "Yes") else ""
        if row["Main_Admission"] == "Yes" or row["UL94_Extended_Admission"] == "Yes":
            assert groups[rid] and old.num(row["Admitted_Value"]) is not None
            if task.startswith("Delta_"):
                assert old.num(raw[rid]["Loading_total_FR wt%"]) > 0
                absolute, matrix = candidate.DX[task]
                assert old.same(row["Admitted_Value"], old.num(raw[rid][absolute])-old.num(raw[rid][matrix]))
                assert row["Pred_C_Baseline_As_Model_Input"] == "Prohibited"
                if row["Baseline_Record_ID"]:
                    assert groups[rid] == groups[row["Baseline_Record_ID"]]
            elif task != "UL94_V0":
                assert old.same(row["Admitted_Value"], raw[rid][old.TARGETS[task]])
            elif row["Main_Admission"] == "Yes":
                assert old.ul_binary(raw[rid]["UL94"]) == row["Admitted_Value"]
    actual = Counter(t for (_, t), r in source.items() if r["Main_Admission"] == "Yes")
    if actual != EXPECTED:
        ids = {t: [r["Record_ID"] for (rid, task), r in source.items() if t == task and r["Main_Admission"] == "Yes"]
               for t in EXPECTED if actual[t] != EXPECTED[t]}
        raise ValueError(f"User-approved population mismatch: {actual}; expected {EXPECTED}; actual member IDs {ids}")
    assert sum(actual.values()) == 4186 and len(source) == 7188
    assert sum(r["Main_Admission"] == "Yes" and r["V5_Historical_Key"] == "No" for r in source.values()) == 4
    inherit_pred_b(raw, source, groups)
    return source


def build_inputs():
    hashes = protect()
    source_db = SOURCE / candidate.DB_NAME
    raw = {r["Record_ID"]: r for r in old.read(source_db)}
    grouped = old.read(SOURCE / GROUPS)
    groups = {r["Record_ID"]: r["Group_B_ID"] for r in grouped}
    assert len(raw) == len(groups) == 599 and set(raw) == set(groups) and all(groups.values())
    assert len({r["Reference"] for r in raw.values()}) == 130 and len(set(groups.values())) == 121
    assert all(len(row) == 66 for row in raw.values())
    approved_scalars(raw)
    for delta, (absolute, matrix) in candidate.DX.items():
        for rid, row in raw.items():
            y, base, delta_y = (old.num(row[f]) for f in (absolute, matrix, delta))
            if all(v is not None for v in (y, base, delta_y)):
                assert abs(y-base-delta_y) <= candidate.Decimal("0.001"), (rid, delta)
    ledger = freeze_eligibility(raw, groups)
    (HERE / DB).write_bytes(source_db.read_bytes())
    (HERE / GROUPS).write_bytes((SOURCE / GROUPS).read_bytes())
    assert old.sha(HERE / DB) == LOCK_DIGEST and old.sha(HERE / GROUPS) == hashes[SOURCE / GROUPS]
    write(ELIGIBILITY, list(ledger.values()))
    return ledger, groups, hashes


def known(row, condition_key):
    return (old.num(candidate.conditions(row).get(condition_key)) or 0) > 0


def case_populations(rows):
    main = {t: [r for (rid, task), r in rows.items() if task == t and r["Main_Admission"] == "Yes"]
            for t in EXPECTED}
    cases = {(task, PRIMARY): pop for task, pop in main.items()}
    cases["UL94_V0", UL_EXTENSION] = [r for (rid, task), r in rows.items()
                                       if task == "UL94_V0" and r["UL94_Extended_Admission"] == "Yes"]
    cases["Tg", "DMA_TanDelta"] = [r for r in main["Tg"] if candidate.conditions(r).get("criterion") == "tan_delta_peak"]
    cases["Tg", "DMA_Known_Conditions"] = [r for r in main["Tg"] if known(r, "frequency_Hz") and known(r, "ramp_C_min")
                                           and str(candidate.conditions(r).get("mode") or "Unknown").casefold() not in
                                           {"unknown", "fixture_unconfirmed", "unknown_or_not_reported"}]
    cases["Tg", "DMA_Unknown_Criterion"] = [
        r for r in main["Tg"] if str(candidate.conditions(r).get("criterion") or "Unknown").casefold() == "unknown"]
    for task in ("PHRR", "THR", "Delta_PHRR", "Delta_THR"):
        cases[task, "Verified_Flux_Thickness"] = [r for r in main[task] if known(r, "flux_kW_m2") and known(r, "thickness_mm")]
    for task in ("Char_yield", "Delta_CY"):
        for gas in ("N2", "Air", "Unknown"):
            cases[task, f"Atmosphere_{gas}"] = [r for r in main[task] if (
                str(candidate.conditions(r).get("atmosphere") or "Unknown").casefold().replace("₂", "2") == gas.casefold())]
        for temp_rate in (10, 20):
            cases[task, f"N2_{temp_rate}Cmin"] = [r for r in cases[task, "Atmosphere_N2"]
                                                if old.same(candidate.conditions(r).get("ramp_C_min"), temp_rate)]
    for task in ("LOI", "PHRR", "THR", "Char_yield"):
        cases[task, "Paired_Pred_AB"] = [
            {**r, "Baseline_Record_ID": r["Pred_B_Baseline_Record_ID"], "Baseline_Value": r["Pred_B_Baseline_Value"]}
            for r in main[task] if r["Pred_B_Eligible"] == "Yes"]
    return cases


def published_memberships():
    dirs = (SOURCE / candidate.FOLDS, candidate.BASE / old.MEMBERSHIP,
            M02 / "V6_Fold_Membership.csv")
    masters = {}
    for file in dirs:
        cases = defaultdict(list)
        for row in old.read(file):
            cases[row["Task"], row["Analysis_Set"], row["Condition_Stratum"]].append(row)
        for (task, _, _), data in cases.items():
            masters.setdefault((task, candidate.roster(data)), (file, data))
    return masters


def fold_details(rows):
    result = {}
    for role, key in (("outer_test", "Outer_Test"), ("inner_validation", "Inner_Validation")):
        sets = defaultdict(list)
        for row in rows:
            if row["Split_Role"] == role:
                sets[row["Outer_Fold"], row["Inner_Fold"]].append(row)
        result[f"Min_{key}_Rows"] = min(len(v) for v in sets.values())
        result[f"Min_{key}_Groups"] = min(len({x["Group_B_ID"] for x in v}) for v in sets.values())
    return result


def static_folds(ledger, groups):
    published = published_memberships()
    external_ids, _ = old.splits.external_freeze(groups)
    outputs, stats = [], []
    for (task, scope), pop in case_populations(ledger).items():
        delta = task.startswith("Delta_")
        binary = task == "UL94_V0"
        matched = delta or scope == "Paired_Pred_AB"
        expected = frozenset((r["Record_ID"], r["Group_B_ID"], r["Baseline_Record_ID"] if matched else "",
                              r["Target_Usable"] if binary else "") for r in pop)
        hist = sum(r["V5_Historical_Key"] == "Yes" for r in pop)
        groups_in_scope = Counter(r["Group_B_ID"] for r in pop)
        summary = dict(Task=task, Analysis_Set=scope, Condition_Stratum="", Records=len(pop), Groups=len(groups_in_scope),
                       Exact_V5_Keys=hist, Corrected_Transfer_Keys=len(pop)-hist,
                       Max_Group_Size=max(groups_in_scope.values(), default=0), Static_5x5="No",
                       Min_Outer_Test_Rows="", Min_Outer_Test_Groups="", Min_Inner_Validation_Rows="",
                       Min_Inner_Validation_Groups="", UL94_Labels_JSON=candidate.compact(
                           Counter(r["Target_Usable"] for r in pop) if binary else {}),
                       Previous_Fold_Source="", Limit="", Member_Rows=0)
        must_generate = scope == UL_EXTENSION or scope == PRIMARY and task in {"UL94_V0", "TS_MPa", "Tg"}
        if (task, expected) in published and not must_generate:
            path, saved = published[task, expected]
            data = [{**r, "Analysis_Set": scope, "Condition_Stratum": ""} for r in saved]
            summary["Previous_Fold_Source"] = path.relative_to(ROOT).as_posix()
        else:
            data = []
            actual = old.splits.collect(task, scope, "", pop, groups, groups, data, [])
            if actual["Audit_Status"] != "Confirmed_Compliant":
                assert not data
                summary["Limit"] = actual["Reason_Or_Disposition"]
                stats.append(summary)
                continue
            if not binary:
                aux = []
                perturb = [{**r, "Target_Usable": str(i*13-19)} for i, r in enumerate(pop)]
                old.splits.collect(task, scope, "", perturb, groups, groups, aux, [])
                assert aux == data
        assert candidate.roster(data) == expected
        qualified = {(r["Record_ID"], task): r for r in pop}
        assert old.splits.confirm_memberships(data, qualified, {}, external_ids) == 1
        assert all(x["Group_B_ID"] == groups[x["Record_ID"]] for x in data)
        assert all(not x["Matched_Baseline_Record_ID"] or groups[x["Matched_Baseline_Record_ID"]] == x["Group_B_ID"]
                   for x in data)
        summary.update(Static_5x5="Yes", Member_Rows=len(data), **fold_details(data))
        if task in {"PHRR", "THR", "Delta_PHRR", "Delta_THR"} and scope == PRIMARY:
            summary["Limit"] = "Reported cone range; heat flux and specimen thickness may be unknown"
        elif task in {"Char_yield", "Delta_CY"} and scope == PRIMARY:
            summary["Limit"] = "Reported 700 C char; atmosphere strata are not interchangeable fixed-condition predictions"
        elif scope == UL_EXTENSION:
            summary["Limit"] = "Explicit reported vertical grades or explicitly observed Unrated; procedure-risk sensitivity"
        outputs.extend(data)
        stats.append(summary)
    assert sum(r["Records"] for r in stats if r["Analysis_Set"] == PRIMARY) == 4186
    assert all(r["Static_5x5"] == "Yes" for r in stats if r["Analysis_Set"] == PRIMARY)
    write(FOLDS, outputs)
    write(STATISTICS, stats)
    return stats, outputs


def main():
    ledger, groups, checks = build_inputs()
    results, members = static_folds(ledger, groups)
    assert protect() == checks
    for item in results:
        print(item["Task"], item["Analysis_Set"], item["Records"], item["Groups"], item["Static_5x5"])
    print("Frozen 4,186 approved specimen-task keys with", len(members), "actual fold role rows")


if __name__ == "__main__":
    main()
