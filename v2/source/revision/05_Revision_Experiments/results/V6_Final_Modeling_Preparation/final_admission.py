"""Recover controls from recorded material identity, then project the full graph."""
from collections import defaultdict
from pathlib import Path
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
HIST = HERE.with_name("V6_Historical_Admission")
sys.path.insert(0, str(HIST))
import historical_admission as history

old = history.old
DOSE = "Loading_total_FR wt%"
SYNERGY = "Synergy_flag(single=0&synergy=1)"
SOURCE_EDGE = "Conservative_Source_Isolation"


class Inputs(NamedTuple):
    current: dict
    submitted: dict
    bound: dict
    lineage: dict
    identities: dict
    prior: dict
    sources: dict
    holds: set
    historical: list
    minimal: dict
    old_edges: list


def get_inputs():
    submitted = old.read(history.SUBMITTED)
    book = history.xlrd.open_workbook(str(history.WORKBOOK), on_demand=True)
    try:
        bound, lineage = history.reconcile(book, submitted)
    finally:
        book.release_resources()
    identities = old.idx(old.read(old.P0 / "canonical_identity.csv"), "Record_ID")
    prior = old.idx(old.read(old.AP13 / "Group_B_v3_Membership.csv"), "Record_ID")
    edges = old.read(old.AP13 / "Group_B_v3_Full_Graph.csv")
    groups = history.splits.check_graph(prior, edges, identities)
    _, _, sources = history.splits.sensitivity_labels(groups, identities, old.read(old.QUEUE))
    return Inputs(old.idx(old.read(old.DATA), "Record_ID"), old.idx(submitted, "Record_ID"), bound,
                  old.idx(lineage, "Record_ID"), identities, prior, old.idx(sources, "Record_ID"),
                  history.source_holds(old.read(history.UNRESOLVED)),
                  old.read(HIST / "V6_Task_Admission_And_Exclusion.csv"),
                  old.idx(old.read(history.PREV / "V6_Task_Admission_And_Exclusion.csv"), "Record_ID", "Task"),
                  edges)


def control_issue(record, data):
    raw, src = data.current[record], data.submitted[record]
    excel, unique = data.bound[record]
    canonical = data.identities[record]
    if not unique:
        return "Workbook_Identity_Ambiguous"
    expected = {DOSE: 0, SYNERGY: 0, "Synergy_type": "Neat EP"}
    if any(not history.same(row[k], value, k) for row in (raw, src, excel) for k, value in expected.items()):
        return "Zero_Dose_Or_Control_Role_Not_Concordant"
    if canonical["Actual_Main_Name"] or canonical["Actual_Co_Name"]:
        return "Recorded_Actual_Additive_Conflicts_With_Neat_Role"
    if not data.sources[record]["Normalized_Source_Key"] or len({row["Reference"] for row in (raw, src, excel)}) != 1:
        return "Source_Identity_Unresolved"
    return ""


def recover_groups(data):
    """Add only source isolation links for well identified historical zero controls."""
    controls, existing, all_source_records = defaultdict(list), defaultdict(dict), defaultdict(list)
    undecided = {}
    for r, row in data.prior.items():
        source = data.sources[r]["Normalized_Source_Key"]
        all_source_records[source].append(r)
        if row["Group_B_ID"]:
            existing[source].setdefault(row["Group_B_ID"], r)
        elif data.identities[r]["Record_Identity_State"] == "No_Actual_Main_Neat":
            undecided[r] = control_issue(r, data)
            if not undecided[r]:
                controls[source].append(r)

    edges = list(data.old_edges)
    retained = set(r for r, row in data.prior.items() if row["Group_B_ID"])
    independent = set()
    for source, records in sorted(controls.items()):
        anchors = sorted(existing[source].values())
        if not anchors and len(records) == 1:
            r = records[0]
            other = [data.identities[q] for q in all_source_records[source] if q != r]
            if (data.identities[r]["Loading_State"] == "True_Zero" and other and
                    all(x["Record_Identity_State"] == "No_Actual_Main_Intrinsic_Or_Non_DOPO" for x in other)):
                retained.add(r)
                independent.add(r)
            else:
                undecided[r] = "No_Corroborating_Source_Context"
            continue
        for linked in [*records[1:], *anchors]:
            edges.append(dict(Record_ID=records[0], Linked_Record_ID=linked, Edge_Type=SOURCE_EDGE,
                              Evidence_ID_Or_Rule="Concordant workbook/frozen/AP13 Neat; full source block",
                              Evidence_Locator=f"{source}; Sheet1 row {data.lineage[records[0]]['Excel_Row']}",
                              Endpoint_Match="Not_Asserted", Physical_Specimen="Not_Asserted"))
        retained.update(records)

    parent = {r: r for r in data.current}

    def root(record):
        while parent[record] != record:
            parent[record] = parent[parent[record]]
            record = parent[record]
        return record

    # All approved physical-identity/series edges and the conservative extensions
    # enter this graph before the task filter. Prior singleton components survive.
    for edge in edges:
        parent[root(edge["Record_ID"])] = root(edge["Linked_Record_ID"])
    components = defaultdict(list)
    for r in sorted(retained):
        components[root(r)].append(r)
    labels, sizes, previous = {}, {}, {}
    for members in components.values():
        prior_ids = sorted({data.prior[r]["Group_B_ID"] for r in members} - {""})
        label = prior_ids[0] if prior_ids else f"GB_NEAT_SOURCE_{members[0]}"
        labels.update(dict.fromkeys(members, label))
        sizes.update(dict.fromkeys(members, len(members)))
        previous.update(dict.fromkeys(members, "|".join(prior_ids)))
    # Verify all 124 previously defined components are preserved whole.
    crosswalk = defaultdict(set)
    for r in retained:
        if data.prior[r]["Group_B_ID"]:
            crosswalk[data.prior[r]["Group_B_ID"]].add(labels[r])
    assert len(crosswalk) == 124 and all(len(groups) == 1 for groups in crosswalk.values())

    membership = []
    for r, row in data.prior.items():
        membership.append({**row, "Group_B_ID": labels.get(r, ""), "Component_Size": sizes.get(r, ""),
                           "Prior_Group_B_ID": row["Group_B_ID"], "Previous_Group_IDs_In_Component": previous.get(r, ""),
                           "Final_Group_Evidence": "Verified_Independent_Source_Control" if r in independent else
                           SOURCE_EDGE if r in undecided and r in retained else
                           ("Prior_AP13_Component" if row["Group_B_ID"] else "Unresolved_Or_Out_Of_Domain")})
    decisions = []
    for r, issue in undecided.items():
        identity = data.identities[r]
        raw = data.current[r]
        source = data.sources[r]["Normalized_Source_Key"]
        decisions.append(dict(
            Record_ID=r, DOI=source, Reference=raw["Reference"], Workbook_Sheet="Sheet1",
            Workbook_Row=data.lineage[r]["Excel_Row"], Historical_Series_Main_Label=raw["FR_main"],
            Historical_Series_Co_Label=raw["FR_co"], Nominal_Main_Share=raw["Main_FR_fraction"],
            Nominal_Co_Share=raw["Co_FR_fraction"], Curing_Agent=identity["Curing_Name"],
            Preparation_Method=raw["Preparation_Method"], Total_Loading=raw[DOSE], Source_Key_Evidence=data.sources[r]["Source_Key_Evidence"],
            Identity_Evidence="Previously_Evidence_Verified_Zero" if identity["Loading_State"] == "True_Zero"
            else ("Concordant_Historical_Workbook_Frozen_AP13" if not issue else "Unresolved"),
            Decision="Grouped_Verified_Independent_Source" if r in independent else
            ("Grouped_Source_Isolation" if r in retained else "Pending"),
            Group_B_ID=labels.get(r, ""), Linked_Prior_Source_Components="|".join(sorted(existing[source])),
            Final_Component_Prior_Groups=previous.get(r, ""),
            Reason=issue or ("All_Other_Source_Records_Outside_Domain" if r in independent else SOURCE_EDGE),
            Experiment_Pair_Claim="None", Prior_Identity_Evidence_IDs=identity["Identity_Evidence_IDs"]))
    return decisions, membership, edges


def build_ledger(data, decisions, membership, dma_evidence):
    groups = {r["Record_ID"]: r["Group_B_ID"] for r in membership}
    new_controls = {r["Record_ID"] for r in decisions if r["Decision"].startswith("Grouped_")}
    correction_keys = old.difference(data.submitted, data.current)
    eligible_neat = []
    for (r, t), row in data.minimal.items():
        if r in new_controls and t not in old.DELTA and t not in history.THERMAL:
            eligible_neat.append({**row, "Group_B_ID": groups[r], "Group_Status": "Assigned_Source_Isolation",
                                  "Role": "Neat", "Actual_Role_Confirmed": "Yes",
                                  "Loading_Value": "0", "Loading_State": "True_Zero"})
    restored = old.idx(history.restore(eligible_neat, data.current, data.submitted, data.bound, data.identities,
                                      data.holds, correction_keys), "Record_ID", "Task")
    dma = old.idx(dma_evidence, "Record_ID")
    rows = []
    for previous in data.historical:
        r, t = previous["Record_ID"], previous["Task"]
        row = dict(previous)
        if r in new_controls:
            row.update(Group_Status="Assigned_Source_Isolation", Role="Neat", Actual_Role_Confirmed="Yes",
                       Loading_Value="0", Loading_State="True_Zero")
            row.update(restored.get((r, t), {}))
            if t in history.THERMAL:
                previous_thermal = data.minimal[r, t]
                original_holds = set(previous_thermal["Exclusion_Or_Review_Reason"].split("|"))
                if (previous_thermal["Target_Evidence_State"] == "Direct_Verified" and previous_thermal["Target_Usable"] and
                        previous_thermal["Condition_Stratum"] and
                        original_holds <= {"Actual_Material_Identity_Not_Verified", "Group_B_Unassigned"}):
                    row.update(Formal_Admission="Yes", Pred_A="Yes", Target_Observation_Candidate="Yes",
                               Disposition="Proposed_Formal", Exclusion_Or_Review_Reason="",
                               View_Eligibility="Conditions-only|Combined|Molecular-only",
                               Admission_Route="Existing_Verified_Thermal_Method_Control_Identity_Released")
        row.update(Group_B_ID=groups[r], Historical_Admission=previous["Formal_Admission"], Final_DMA_Source_State="")
        if t == "Tg" and r in dma:
            apply_dma(row, dma[r], data)
        rows.append(row)
    assert len(old.idx(rows, "Record_ID", "Task")) == 7188
    return rows


def apply_dma(row, evidence, data):
    r = row["Record_ID"]
    row["Final_DMA_Source_State"] = evidence["State"]
    if row["Formal_Admission"] == "Yes":
        assert evidence["State"] != "Hold", f"Conflicting new DMA evidence for a prior candidate: {r}"
        return
    if evidence["State"] != "Admit":
        if evidence["State"] == "Hold" and row["Target_Evidence_State"] != "Confirmed_Conflict_Or_Hold":
            reason = evidence.get("Evidence_Class") or "Directed_DMA_Evidence_Hold"
            row.update(Disposition=reason, Exclusion_Or_Review_Reason=reason, Target_Usable="",
                       Target_Evidence_State="Confirmed_Conflict_Or_Hold", Admission_Route=reason)
        for k, v in (("Method_Evidence", evidence["Evidence_Locator"]), ("Conditions_JSON", dma_conditions(evidence))):
            if not row[k] or row[k] == "{}":
                row[k] = v
        row["Evidence_IDs"] = "|".join(filter(None, (row["Evidence_IDs"], evidence["DOI"], evidence["Asset_SHA256"])))
        return
    raw = data.current[r]
    excel, unique = data.bound[r]
    field = old.TASK_FIELDS["Tg"]
    value = raw[field]
    role = history.historical_role(data.identities[r], raw, excel, row["Group_B_ID"])
    if (not role or not unique or not row["Group_B_ID"] or
            row["Target_Evidence_State"] in {"Confirmed_Conflict_Or_Hold", "Candidate_Observation_Not_Applied"} or
            not old.physical("Tg", value) or
            not history.same(excel[field], value, field) or not history.same(data.submitted[r][field], value, field)):
        row["Final_DMA_Source_State"] = "Source_Method_Reported_Specimen_Eligibility_Unreleased"
        return
    assert evidence["Condition_Stratum"] and evidence["Evidence_Locator"] and evidence["Asset_SHA256"]
    assert evidence["Criterion"] == "tan_delta_peak"
    row.update(Formal_Admission="Yes", Role=role, Actual_Role_Confirmed="Yes", Target_Observation_Candidate="Yes",
               Target_Usable=value, Pred_A="Yes", Pred_B_Conditional="No", Pred_C="No", Disposition="Proposed_Formal",
               View_Eligibility="Conditions-only|Combined|Molecular-only", Exclusion_Or_Review_Reason="",
               Target_Evidence_State="Historical_Workbook_Target_DMA_Source_Method_Rechecked",
               Method_Evidence=evidence["Evidence_Locator"], Conditions_JSON=dma_conditions(evidence),
               Evidence_IDs="|".join(filter(None, (row["Evidence_IDs"], evidence["DOI"], evidence["Asset_SHA256"]))),
               Condition_Stratum=evidence["Condition_Stratum"], Admission_Route="Final_Directed_DMA_Source_Method",
               Protocol_Scope="Directed_DMA_Source_Method")


def dma_conditions(evidence):
    return old.js({key: evidence[field] for key, field in (("criterion", "Criterion"), ("frequency_Hz", "Frequency_Hz"),
                  ("ramp_C_min", "Ramp_C_min"), ("mode", "Mode")) if evidence[field]})


def write(name, rows):
    """Write in the final run only and verify that the full table round-trips."""
    import csv
    path = HERE / name
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert old.read(path) == [{k: "" if v is None else str(v) for k, v in r.items()} for r in rows]


def main():
    data = get_inputs()
    decisions, membership, edges = recover_groups(data)
    evidence_path = HERE / "V6_DMA_Admission_Evidence.csv"
    dma = old.read(evidence_path) if evidence_path.exists() else []
    write("V6_Neat_Group_Decisions.csv", decisions)
    write("Group_B_Final_Membership.csv", membership)
    write("Group_B_Final_Edges.csv", edges)
    write("V6_Task_Admission_And_Exclusion.csv", build_ledger(data, decisions, membership, dma))


if __name__ == "__main__":
    main()
