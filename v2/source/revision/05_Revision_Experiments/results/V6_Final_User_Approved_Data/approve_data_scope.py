"""Apply the final user data rulings and verify proposed static Group-B folds."""
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.with_name("V6_Final_Database_Correction")
sys.path.insert(0, str(BASE))
import finalize_database as prior

ROOT = prior.ROOT
PREP = prior.PREP
STATE = "V6_FINAL_USER_DATA_SCOPE_READY_FOR_HUMAN_APPROVAL"
SOURCE = BASE / prior.DATABASE
SOURCE_SHA = "59dc87abbb280bc9925173d4c575b90798b84435e78d99687f51670598a9d9b3"
DX = {f"Delta_{end}": (field, f"EP_matrix_{end}") for field, end in prior.DEPENDENT.items()}
HISTORICAL_COUNTS = {"PHRR": 13, "THR": 13, "Tg": 150, "Delta_LOI": 10,
                     "Delta_PHRR": 12, "Delta_THR": 12, "Delta_CY": 50}
GROUP_PAIRS = {"DOPO_EP_0159": "DOPO_EP_0156", "DOPO_EP_0276": "DOPO_EP_0273",
               "DOPO_EP_0386": "DOPO_EP_0385", "DOPO_EP_0470": "DOPO_EP_0466"}
USER_EVIDENCE = "2026-12-01 user rulings §§1, 3–5; original manually extracted Excel/CSV and EP_matrix"
OLD_EDGES = PREP / "Group_B_Final_Edges.csv"
GROUP_TABLE = "Group_B_Final_Membership.csv"
EDGE_TABLE = "Group_B_Final_Edges.csv"
DB_NAME = "data_v6_final_user_approved_candidate.csv"
REMAIN = "V6_Remaining_Human_Decisions.csv"
FOLDS = "V6_Final_Proposed_Fold_Membership.csv"
AUDIT = "V6_Final_Data_Acceptance_Report.md"


def load(name):
    return prior.read(HERE / name)


def write(name, rows, fields=None):
    path = HERE / name
    prior.save(path, rows, fields)
    entries = prior.read(path)
    keys = list(entries[0]) if entries else fields
    assert entries == [{k: str(r.get(k, "")) for k in keys} for r in rows], name


def conditions(row):
    return json.loads(row.get("Conditions_JSON") or "{}")


def compact(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def check_protected():
    checks = prior.protected()
    checks[SOURCE] = SOURCE_SHA
    for p in (OLD_EDGES, BASE / prior.LEDGER, BASE / prior.REMAINING, BASE / prior.CORRECTIONS,
              BASE / prior.FEASIBILITY, BASE / prior.MEMBERSHIP):
        checks[p] = prior.sha(p)
    assert all(prior.sha(p) == h for p, h in checks.items())
    return checks


def reviews():
    reviews, changes = [], []
    for stage in ("Tg", "Endpoint", "Domain"):
        reviews.extend({**r, "Review_Module": stage} for r in load(f"{stage}_Decisions.csv"))
        if (HERE / f"{stage}_Corrections.csv").is_file():
            changes.extend({**r, "Review_Module": stage} for r in load(f"{stage}_Corrections.csv"))
    return prior.keyed(reviews, "Record_ID", "Task"), prior.keyed(changes, "Record_ID", "Field")


def get_source_rows():
    source = prior.read(SOURCE)
    raw = {r["Record_ID"]: r for r in source}
    _, _, groups = prior.get_previous()
    before = prior.keyed(prior.read(BASE / prior.LEDGER), "Record_ID", "Task")
    waiting = prior.keyed(prior.read(BASE / prior.REMAINING), "Record_ID", "Task")
    assert len(raw) == len(groups) == 599 and len(before) == 7188
    assert all(r["Group_B_ID"] == groups[rid] for (rid, _), r in before.items())
    assert len(waiting) == 333 and Counter(r["Audit_Status"] for r in waiting.values()) == {
        "Missing_Evidence": 260, "Confirmed_Issue": 54, "Not_Applicable": 11, "Potential_Risk": 8}
    assert Counter(r["Task"] for r in waiting.values() if r["Audit_Status"] == "Missing_Evidence") == HISTORICAL_COUNTS
    return raw, groups, before, waiting


def update_row(old, changes, raw):
    r, t = old["Record_ID"], old["Task"]
    field = prior.TARGETS[t]
    target = raw[r][field]
    new = dict(old)
    new.update(Previous_Group_B_ID=old["Group_B_ID"], Previous_Correction_Admission=old["Admission"],
               Previous_Correction_Reason=old["Reason"], Previous_Correction_Value=old["Final_Database_Value"],
               Final_Database_Value=target, Cell_Correction="Yes" if (r, field) in changes else "No",
               Evidence_Class=("Existing_Approved_Qualification" if old["Admission"] == "Yes" else "Pending_From_Previous"),
               Alternative_State="", Pair_Provenance="", Human_Decision="No",
               Study_Scope="Primary", Material_Class="Historical_DOPO_Experimental_Domain")
    if "asreported" in old["Cohort"].lower():
        new["Study_Scope"] = "Reported_UL94_Protocol_Sensitivity" if t == "UL94_V0" else "Reported_Cone_Wide"
    if r == "DOPO_EP_0333":
        new["Material_Class"] = "Reactive_DOPO_Derived_Epoxy_TEBA"
    if r == "DOPO_EP_0461":
        new["Material_Class"] = "Non_DOPO_NPPh3_Only_Control"
    return new


def history_admission(row, raw, old):
    r, task = row["Record_ID"], row["Task"]
    cond = conditions(row)
    if task == "Tg":
        cond.update(method="DMA", criterion=cond.get("criterion") or "Unknown")
        for k in ("frequency_Hz", "ramp_C_min", "mode"):
            cond.setdefault(k, "Unknown")
        evidence = "Historical_DMA_Extraction"
        scope = "Reported_DMA_Wide"
    elif task == "Delta_CY":
        cond.setdefault("temperature_C", 700)
        cond.setdefault("atmosphere", "Unknown")
        cond.setdefault("ramp_C_min", "Unknown")
        evidence = "Historical_Matched_Delta_Extraction"
        scope = "Reported_CY700_Delta_Wide"
    elif task in {"PHRR", "THR", "Delta_PHRR", "Delta_THR"}:
        cond.update(method="Cone_Calorimetry_Historical")
        for f, k in (("Cone_flux_kW_m2", "flux_kW_m2"), ("Cone_Thickness_mm", "thickness_mm")):
            # Physical geometry/flux only used if the previous review retained them
            # as effective; explicitly unresolved placeholders never become inputs.
            old_v = cond.get(k)
            if prior.num(old_v) is None:
                cond[k] = "Unknown"
        evidence = "Historical_Matched_Delta_Extraction" if task.startswith("Delta") else "Historical_Cone_Extraction"
        scope = "Reported_Cone_Wide"
    else:
        evidence = "Historical_Matched_Delta_Extraction"
        scope = "Reported_Delta_Wide"
    admit(row, raw, evidence, USER_EVIDENCE + " | " + (old["Evidence"] or old["Reason"]), cond, scope)
    if task in DX:
        row["Pair_Provenance"] = "Historical_EP_matrix_With_Known_Control_ID" if row["Baseline_Record_ID"] else (
                                 "Historical_EP_matrix_Control_ID_Not_Recorded_Source_Isolation")


def admit(row, raw, category, evidence, cond, scope):
    r, task = row["Record_ID"], row["Task"]
    target = raw[r][prior.TARGETS[task]]
    if task == "UL94_V0":
        target = prior.ul_binary(target)
        assert target in {"0", "1"}
    elif task in DX:
        absolute, baseline = DX[task]
        obs, ctrl = prior.num(raw[r][absolute]), prior.num(raw[r][baseline])
        existing = prior.num(target)
        assert obs is not None and ctrl is not None and existing is not None
        assert abs(obs - ctrl - existing) <= Decimal("0.001"), (r, task)
        assert prior.num(raw[r]["Loading_total_FR wt%"]) > 0, (r, task)
        target = format((obs-ctrl).normalize(), "f")
        row["Baseline_Value"] = raw[r][baseline]
        if not row["Role"]:
            row["Role"] = "Modified"
    else:
        assert prior.num(target) is not None
    row.update(Admission="Yes", Admitted_Value=target, Evidence_Class=category, Evidence=evidence,
               Reason=category, Conditions_JSON=compact(cond), Study_Scope=scope, Audit_Status="Confirmed_Compliant",
               Human_Decision="No")


def review_priority(row, attested, raw):
    r, task = row["Record_ID"], row["Task"]
    if attested["Decision"] == "Hold":
        row.update(Admission="No", Admitted_Value="", Human_Decision="Yes",
                   Evidence=attested["Evidence"], Reason=attested["Reason"],
                   Alternative_State=attested["Alternative_State"], Evidence_Class="Targeted_Source_Review_Held")
        if attested.get("Conditions_JSON"):
            row["Conditions_JSON"] = attested["Conditions_JSON"]
        return
    assert attested["Decision"] == "Admit"
    cond = conditions(attested)
    row["Baseline_Record_ID"] = attested.get("Baseline_Record_ID", "") or row["Baseline_Record_ID"]
    row["Role"] = attested.get("Role", "") or row["Role"]
    use = attested.get("Scope", "") or attested.get("Cohort", "") or "Primary"
    admit(row, raw, "Targeted_Source_Review_Admitted", attested["Evidence"], cond, use)
    assert row["Admitted_Value"] == attested["Value"] or prior.same(row["Admitted_Value"], attested["Value"]), (r, task)
    row.update(Reason=attested["Reason"], Alternative_State=attested["Alternative_State"])
    if attested.get("Pair_Relation"):
        row["Source_Pair_Relation"] = attested["Pair_Relation"]
    if task in DX:
        row["Pair_Provenance"] = "Direct_Source_Pair" if row["Baseline_Record_ID"] else "Historical_Control_No_Record_ID"


def assemble(raw, before, waiting, direct, changes):
    rows = {}
    for key, old in before.items():
        r, task = key
        row = update_row(old, changes, raw)
        if key in direct:
            review_priority(row, direct[key], raw)
        elif key in waiting and old["Audit_Status"] == "Missing_Evidence":
            history_admission(row, raw, old)
        elif key in waiting and r in GROUP_PAIRS and task in {"Delta_LOI", "Delta_PHRR", "Delta_THR"}:
            row["Baseline_Record_ID"] = GROUP_PAIRS[r]
            cond = conditions(row)
            if task in {"Delta_PHRR", "Delta_THR"}:
                cond.setdefault("method", "Cone_Calorimetry")
                cond.setdefault("flux_kW_m2", "Unknown")
                cond.setdefault("thickness_mm", "Unknown")
            admit(row, raw, "Source_Confirmed_Pair_Group_Repair", old["Evidence"], cond,
                  "Reported_Cone_Wide" if task != "Delta_LOI" else "Primary")
            row["Pair_Provenance"] = "Source_Named_Control_User_Approved_Group_Closure"
        elif key in waiting and r == "DOPO_EP_0426" and task in {"PHRR", "THR", "Delta_PHRR", "Delta_THR"}:
            row.update(Evidence_Class="Resolved_AP04_Transfer", Alternative_State="Corrected_Endpoint_DOPO_EP_0427")
        elif key in waiting:
            row.update(Human_Decision="Yes", Alternative_State="No_Validated_Replacement_At_This_Stage")
        elif row["Admission"] == "Yes" and (r, prior.TARGETS[task]) in changes:
            cond = conditions(row)
            admit(row, raw, "Recalculated_After_Observed_Correction", row["Evidence"], cond, row["Study_Scope"])
        if row["Admission"] == "Yes" and task in DX and not row["Pair_Provenance"]:
            row["Pair_Provenance"] = "Prior_Qualified_Control_ID" if row["Baseline_Record_ID"] else "Historical_Control_No_Record_ID"
        if row["Admission"] == "Yes" and task == "UL94_V0":
            row["Reported_UL94_Grade"] = raw[r]["UL94"]
        rows[key] = row
    return rows


def graph(raw, old, rows):
    parent = {rid: rid for rid in old}
    def find(r):
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        return r
    def union(a, b):
        a, b = sorted((find(a), find(b)))
        parent[b] = a
    previous_edges = prior.read(OLD_EDGES)
    edges = list(previous_edges)
    prior_anchor = {}
    for r, group in old.items():
        if group:
            union(r, prior_anchor.setdefault(group, r))
    def connect(a, b, kind, evidence):
        assert a in old and b in old and a != b and evidence
        union(a, b)
        edges.append(dict(Record_ID=a, Linked_Record_ID=b, Edge_Type=kind,
                          Evidence_ID_Or_Rule=evidence, Evidence_Locator="",
                          Endpoint_Match="Evidence_Qualified" if kind != "Historical_Source_Conservative_Isolation" else "Not_Asserted",
                          Physical_Specimen="Not_Asserted"))
    for edge in load("Domain_Edges.csv"):
        connect(edge["Record_ID"], edge["Linked_Record_ID"], edge["Edge_Type"], edge["Evidence"])
    for a, b in GROUP_PAIRS.items():
        if find(a) != find(b):
            evidence = rows[a, "Delta_LOI"]["Evidence"]
            connect(a, b, "Source_Qualified_Historical_Shared_Control", evidence)
    sources = defaultdict(list)
    for rid, data in raw.items():
        # The same historic Reference block, with existing per-record DOI as a
        # canonical alias when present. Source contact is split governance only.
        source = rows[rid, "LOI"]["DOI"].strip().lower() or data["Reference"].strip()
        sources[source].append(rid)
    bucket = {r: (src, refs) for src, refs in sources.items() for r in refs}
    prior_connected = {rid for edge in edges for rid in (edge["Record_ID"], edge["Linked_Record_ID"])}
    anonymous = {}
    for (r, t), row in rows.items():
        if row["Admission"] != "Yes" or t not in DX:
            continue
        baseline = row["Baseline_Record_ID"]
        if baseline and find(r) != find(baseline):
            connect(r, baseline, "Qualified_Delta_Control", row["Evidence"])
        if not baseline:
            src, candidates = bucket[r]
            anonymous[r, t] = candidates
            row["Conservative_Isolation_Source"] = src
            row["Conservative_Source_Block_Rows"] = len(candidates)
            for q in candidates:
                if find(r) != find(q):
                    connect(r, q, "Historical_Source_Conservative_Isolation",
                            f"{src} | User §5. Control identity unrecorded; source block, no numerical or physical identity claim.")
    connected = {r for edge in edges for r in (edge["Record_ID"], edge["Linked_Record_ID"])} | prior_connected
    components = defaultdict(list)
    for r, group in old.items():
        if group or r in connected:
            components[find(r)].append(r)
    result = []
    labels = {}
    former_size = Counter(old.values())
    for component in components.values():
        former = sorted({old[r] for r in component} - {""})
        label = former[0] if former else f"GB_USER_{min(component)}"
        bases = " | ".join(former)
        for r in component:
            labels[r] = label
            result.append(dict(Record_ID=r, Previous_Group_B_ID=old[r], Group_B_ID=label, Component_Size=len(component),
                Previous_Groups_In_Component=bases, Scope_Change="Closure_Changed" if label != old[r] or len(former)>1
                or len(component) != former_size[old[r]] else "Inherited"))
    for r in old:
        if r not in labels:
            labels[r] = ""
            result.append(dict(Record_ID=r, Previous_Group_B_ID=old[r], Group_B_ID="", Component_Size=0,
                               Previous_Groups_In_Component="", Scope_Change="No_Qualified_Group"))
    assert all(labels[e["Record_ID"]] == labels[e["Linked_Record_ID"]] != "" for e in edges)
    assert all(len({labels[r] for r in old if old[r] == g}) == 1 for g in set(old.values()) - {""})
    assert all(len({labels[r], *(labels[q] for q in peers)}) == 1 for (r, _), peers in anonymous.items())
    ordered = {r["Record_ID"]: r for r in result}
    old_structure = {r["Record_ID"]: r["Actual_Main_Structure_ID"] for r in prior.read(PREP / GROUP_TABLE)}
    domains = {r["Record_ID"]: r for r in load("Domain_Material_Feature_Contract.csv")}
    for r, record in ordered.items():
        record["Previous_Actual_Main_Structure_ID"] = old_structure[r]
        if r in domains:
            contract = domains[r]
            record.update(Material_Domain=contract["Material_Domain"], Actual_Material=contract["Active_Material_Name"],
                          Actual_Material_SMILES=contract["Active_Material_SMILES"],
                          Material_Identity_Evidence=contract["Evidence"])
    return labels, [ordered[r] for r in raw], edges


def corrections(original, changes, before, direct):
    raw = {rid: dict(row) for rid, row in original.items()}
    journal = dict(changes)
    for (rid, field), entry in journal.items():
        assert field in raw[rid] and field not in {"Record_ID", "Reference"}
        assert original[rid][field] == entry["Old_Value"] != entry["New_Value"]
        assert entry["Evidence"] and entry["Reason"] and entry["Transaction_ID"]
        raw[rid][field] = entry["New_Value"]
    by_task = {field: task for task, field in prior.TARGETS.items() if field in prior.DEPENDENT}
    # Propagation uses previously named controls, never a numerical value to invent a
    # match. Prior matrix values may represent another experiment or atmosphere.
    new_observations = [(key, row) for key, row in journal.items() if key[1] in by_task]
    for (ctrl, field), event in new_observations:
        task = by_task[field]
        end = prior.DEPENDENT[field]
        delta = f"Delta_{end}"
        matrix = f"EP_matrix_{end}"
        for (rid, t), row in before.items():
            named = direct.get((rid, t), {}).get("Baseline_Record_ID") or row["Baseline_Record_ID"]
            if t != delta or ctrl != named or rid == ctrl or (rid, matrix) in journal:
                continue
            accepted = row["Admission"] == "Yes" or direct.get((rid, t), {}).get("Decision") == "Admit"
            if accepted and prior.same(original[rid][matrix], event["Old_Value"]):
                raw[rid][matrix] = event["New_Value"]
                journal[rid, matrix] = dict(Record_ID=rid, Field=matrix, Old_Value=original[rid][matrix],
                    New_Value=raw[rid][matrix], Evidence=event["Evidence"] + f" | approved named control {ctrl}",
                    Reason="Synced corrected named control", Transaction_ID=event["Transaction_ID"],
                    Review_Module="Dependent_Arithmetic")
    for rid in {r for r, _ in journal}:
        for tgt, (absfield, matrix) in DX.items():
            if not any((rid, f) in journal for f in (absfield, matrix)):
                continue
            a, b = (prior.num(raw[rid][f]) for f in (absfield, matrix))
            if a is None or b is None or not (original[rid][tgt] or (rid, tgt) in journal):
                continue
            recomputed = a-b
            if (rid, tgt) in journal:
                assert prior.same(raw[rid][tgt], recomputed), (rid, tgt)
            elif not prior.same(raw[rid][tgt], recomputed):
                event = journal.get((rid, absfield)) or journal[rid, matrix]
                value = format(recomputed.normalize(), "f")
                raw[rid][tgt] = value
                journal[rid, tgt] = dict(Record_ID=rid, Field=tgt, Old_Value=original[rid][tgt],
                    New_Value=value, Evidence=event["Evidence"], Reason=f"Recomputed {absfield} minus {matrix}",
                    Transaction_ID=event["Transaction_ID"], Review_Module="Dependent_Arithmetic")
    assert set(journal) == {(r, f) for r in raw for f, value in original[r].items() if raw[r][f] != value}
    return raw, journal


def validate(rows, raw, groups):
    for (r, t), row in rows.items():
        row["Group_B_ID"] = groups[r]
        if row["Admission"] != "Yes":
            continue
        assert groups[r] and row["Evidence"]
        cond = conditions(row)
        if t == "Tg":
            cond.setdefault("method", "DMA")
            for k in ("criterion", "frequency_Hz", "ramp_C_min", "mode"):
                if cond.get(k) in ("", None):
                    cond[k] = "Unknown"
        if t in {"PHRR", "THR", "Delta_PHRR", "Delta_THR"}:
            for k in ("flux_kW_m2", "thickness_mm"):
                if cond.get(k) in ("", None):
                    cond[k] = "Unknown"
        if t in {"Char_yield", "Delta_CY"}:
            for k in ("atmosphere", "ramp_C_min"):
                if cond.get(k) in ("", None):
                    cond[k] = "Unknown"
        row["Conditions_JSON"] = compact(cond)
        if t in DX:
            field, matrix = DX[t]
            target, ctrl = prior.num(raw[r][field]), prior.num(row["Baseline_Value"])
            assert target is not None and ctrl is not None and prior.same(row["Admitted_Value"], target-ctrl)
            assert prior.num(raw[r]["Loading_total_FR wt%"]) > 0 and row["Role"].strip().lower() not in {"neat", "neat_ep"}
            if row["Baseline_Record_ID"]:
                assert r != row["Baseline_Record_ID"] and groups[r] == groups[row["Baseline_Record_ID"]]
            else:
                assert row["Pair_Provenance"]
            assert abs(prior.num(raw[r][t]) - (target-prior.num(raw[r][matrix]))) <= Decimal(".001")
            row["Pred_C_Baseline_As_Model_Input"] = "Prohibited"
        elif t == "UL94_V0":
            assert prior.ul_binary(raw[r]["UL94"]) in {"0", "1"}
            assert prior.ul_binary(raw[r]["UL94"]) == row["Admitted_Value"]
        else:
            assert prior.same(raw[r][prior.TARGETS[t]], row["Admitted_Value"])


def populations(ledger):
    result = {}
    for task in prior.EXPECTED:
        active = [r for r in ledger.values() if r["Task"] == task and r["Admission"] == "Yes"]
        if task == "UL94_V0":
            main = [r for r in active if r["Study_Scope"] != "Reported_UL94_Protocol_Sensitivity"]
            result[task, "Primary_Vertical"] = main
            result[task, "Reported_Protocol_Sensitivity"] = [r for r in active if r not in main]
            result[task, "All_Reported_Allocation_Only"] = active
        else:
            result[task, "Wide_Candidate"] = active
        if task in {"PHRR", "THR", "Delta_PHRR", "Delta_THR"}:
            result[task, "Verified_Flux_Thickness"] = [r for r in active if all(
                (prior.num(conditions(r).get(k)) or 0) > 0 for k in ("flux_kW_m2", "thickness_mm"))]
        if task == "Tg":
            result[task, "DMA_TanDelta"] = [r for r in active if conditions(r).get("criterion") == "tan_delta_peak"]
            result[task, "DMA_Unknown_Criterion"] = [r for r in active if str(
                conditions(r).get("criterion") or "Unknown").casefold() == "unknown"]
        if task in {"Char_yield", "Delta_CY"}:
            n2 = [r for r in active if str(conditions(r).get("atmosphere")).strip().casefold().replace("₂", "2") == "n2"]
            result[task, "N2"] = n2
            for rate in (10, 20):
                result[task, f"N2_{rate}Cmin"] = [r for r in n2 if prior.same(conditions(r).get("ramp_C_min"), rate)]
            result[task, "Air"] = [r for r in active if str(conditions(r).get("atmosphere")).casefold() == "air"]
    return result


def acceptance(summary, journal, groups, edges, cases, members, human, checks, arithmetic, aux):
    def total(k):
        return sum(int(r[k]) for r in summary)
    scopes = []
    for r in summary:
        status = "通过" if r["Main_Scope_5x5"] == "Yes" else "未通过"
        scopes.append(f"- {r['Task']}，{r['Final_Candidate_Samples']} 条、{r['Final_Group_B']} 组，"
                      f"原 V5 键覆盖 {r['Final_V5_Keys_Restored']}/{r['V5_Original_Samples']}。候选主范围实际 5×5 {status}。")
    counts = Counter(r["Review_Module"] for r in journal.values())
    old_edges = len(prior.read(OLD_EDGES))
    edges_changed = Counter(r["Edge_Type"] for r in edges[old_edges:])
    n = len({x for x in groups.values() if x})
    ungrouped = "、".join(r for r, g in groups.items() if not g) or "无"
    passes = sum(r["Static_5x5"] == "Yes" for r in cases)
    reused = sum(r["Reused_Existing_Folds"] == "Yes" and not r["Same_Roster_As"] for r in cases)
    failures = [f"- {r['Task']} / {r['Scope']}，{r['Samples']} 条、{r['Groups']} 组。{r['Checks']}。"
                for r in cases if r["Static_5x5"] != "Yes"]
    human_counts = Counter(r["Task"] for r in human)
    scopes_text = "\n".join(scopes)
    failures_text = "\n".join(failures) or "无。"
    checksum = prior.sha(HERE / DB_NAME)
    text = f"""# ACS V6 最终用户裁决数据验收

**{STATE}**

候选库保留 599 个唯一 Record_ID、原始顺序、66 个历史字段及 130 个文献来源。94 处已批准修订及上一轮 10 处更正经逐格复核。候选库 SHA-256 为 {checksum}。本轮定向校验 {len(checks)} 项既有关键工件，Git 状态沿用已验收记录。

## 资格恢复及实际修正

260 个原缺证键全部按用户裁决继承历史提取依据，包括 150 条 DMA。历史继承与原文独立核实分开登记。未知判据、频率、速率、气氛或试样夹具留存明确状态。已证 DSC 只有同一试样有兼容 DMA 替代值时才能恢复该键。

修正日志包含 {len(journal)} 处单元格变化，涉及 {len({r for r, _ in journal})} 条母库记录。变更按模块为 {compact(counts)}。原位保留来源复核或曲线读数精度。DDP 四条原 DSC 数值改用同一样品在 DMA 曲线的校准读值。BADO 的温度冲突用 700 ℃ 氮气曲线取值解决。DOA 的 600 ℃ 氮气值改用同样品 700 ℃ 空气曲线，因此只适用于空气分层。两批包括同气氛基体及传播后的差值精度。DE-1 0016 更正为 HB，清除垂直等级编码。

Δ 的定义为改性值减对应基体。四个正式 Δ 任务的可复算值通过 0.001 容限，七个历史差值字段的可复算行数为 {compact(arithmetic)}。受修改数值影响的差值已同步检查。独立检查发现 {len(aux)} 个其他辅助历史差值算术待核键，具体值和操作数单列。Pred-C 实测基体只用于追溯和定义标签。

TEBA 纳入反应型 DOPO 衍生环氧范围，85.9 wt% 明确为树脂质量占比。其历史差值解释为整套树脂替代。原文实测 ICP-AES 磷含量仅保留为分析来源，Pred-A 禁止使用该后验实测值。NPPh3 纳入非 DOPO 单剂对照，实际 DOPO 份额为 0。其理论 P、N 贡献和 NPPh3 输入使用实际份额，DOPO 主剂描述符、P–H BDE 和主辅相互作用需屏蔽。 [材料与特征合同](Domain_Material_Feature_Contract.csv)

## 样本范围和分组

当前拟准入 {total('Final_Candidate_Samples'):,} 个记录–任务键。其中 {total('Final_V5_Keys_Restored'):,} 个属于原 V5 的 4,226 个键，另有 {total('Final_Outside_V5_Keys')} 个转归键。本轮新增纳入 301 个 V5 键。DE-1 与 NPPh3 的同批 UL94 方法冲突涉及 9 个上一轮已准入键，现统一转人工裁决，因此净增覆盖 {total('Newly_Restored_V5_Keys')} 个 V5 键。AP04 将 0426 的四个锥形及差值键转归 0427，旧归属不重复计数。

{scopes_text}

新 Group-B 共 {n} 组，归组 {sum(bool(g) for g in groups.values())} 条，未归组 {ungrouped}。全局闭包先继承原组件及 {old_edges} 条边，再纳入有证对照与无单独基体 ID 的保守来源隔离。新增边为 {compact(edges_changed)}。无独立基体 ID 的来源隔离不宣称物理对照试样身份。锥形量热宽口径与实际热流、厚度均有据的子集分开报告。五条程序存疑的报告垂直等级仍列敏感性，HB 及未报告结果不编码为失败。明确的程序冲突逐键保留。

## 实际静态分折和剩余裁决

{len(cases)} 个范围中有 {passes} 个通过外 5、每外训内 5。其中 {reused} 个完全相同的成员集直接保留原工件引用。新计算 {len(members):,} 行逐折成员角色。组别、已命名对照、外部样本与所有层覆盖均经过核验。连续目标扰动得到相同的成员。以下范围未通过。

{failures_text}

实际待人工裁决 {len(human)} 个键，按任务为 {compact(human_counts)}。原缺证键已按历史依据恢复，已解决转归不重复列出。全部原始记录及历史工件继续保留。

本轮未拟合、调参、评分、运行 SHAP、外部预测或候选排序。等待用户确认最终数据库、12 项任务范围及剩余问题。

[候选库]({DB_NAME}) · [12 项任务对照]({prior.COMPARISON}) · [逐格修正日志]({prior.CORRECTIONS}) · [剩余人工裁决]({REMAIN}) · [完整资格台账]({prior.LEDGER}) · [新版 Group-B 成员]({GROUP_TABLE}) · [分组证据边]({EDGE_TABLE}) · [静态分折可行性]({prior.FEASIBILITY}) · [新增逐折成员]({FOLDS})
"""
    (HERE / AUDIT).write_text(text, encoding="utf-8")


def main():
    checks = check_protected()
    original, old_groups, before, waiting = get_source_rows()
    direct, proposed = reviews()
    raw, journal = corrections(original, proposed, before, direct)
    rows = assemble(raw, before, waiting, direct, journal)
    groups, members, edges = graph(raw, old_groups, rows)
    validate(rows, raw, groups)
    arithmetic, aux = source_verification(original, raw, journal, rows, waiting)
    cases, folds = static(rows, groups)
    summary = compare(rows, cases)
    human = pending_rows(rows, aux, raw)
    assert set(checks.items()) == set(check_protected().items())
    write(DB_NAME, list(raw.values()))
    write(prior.CORRECTIONS, list(journal.values()), fields=list(dict.fromkeys(
        ["Record_ID", "Field", "Old_Value", "New_Value", "Evidence", "Reason", "Transaction_ID", "Review_Module"] +
        [k for r in journal.values() for k in r])))
    write(prior.LEDGER, list(rows.values()))
    write(GROUP_TABLE, members)
    write(EDGE_TABLE, edges)
    write(prior.COMPARISON, summary)
    write(REMAIN, human)
    write(prior.FEASIBILITY, cases)
    write(FOLDS, folds)
    acceptance(summary, journal, groups, edges, cases, folds, human, checks, arithmetic, aux)
    print(STATE, "cells", len(journal), "human", len(human), "groups", len(set(groups.values())-{""}),
          "candidate", sum(x["Final_Candidate_Samples"] for x in summary))
    for row in summary:
        print(row["Task"], row["Final_Candidate_Samples"], row["Final_Group_B"], row["Main_Scope_5x5"])


def roster(rows):
    return frozenset((r["Record_ID"], r["Group_B_ID"], r["Matched_Baseline_Record_ID"], r["UL94_V0_Class"])
                     for r in rows if r["Split_Role"] == "outer_test")


def static(ledger, groups):
    reused = {}
    for path, members in list(prior.existing_folds().values()):
        task, key = members[0]["Task"], roster(members)
        reused[task, key] = (path, members)
    correction = defaultdict(list)
    path = BASE / prior.MEMBERSHIP
    for row in prior.read(path):
        correction[row["Task"], row["Analysis_Set"], row["Condition_Stratum"]].append(row)
    for (task, _, _), members in correction.items():
        reused[task, roster(members)] = (path, members)
    ext, _ = prior.splits.external_freeze(groups)
    all_cases, output = [], []
    seen = {}
    for (task, scope), rows in populations(ledger).items():
        key = (task, frozenset((r["Record_ID"], r["Group_B_ID"],
                              r["Baseline_Record_ID"] if task in DX else "",
                              r["Admitted_Value"] if task == "UL94_V0" else "") for r in rows))
        group_sizes = Counter(r["Group_B_ID"] for r in rows)
        summary = dict(Task=task, Scope=scope, Samples=len(rows), Groups=len(group_sizes),
                       Max_Group_Size=max(group_sizes.values(), default=0), Static_5x5="No",
                       Reused_Existing_Folds="No", Membership_File="", Membership_Analysis="",
                       Membership_Condition_Stratum="", Checks="", Same_Roster_As="", Member_Row_Count=0,
                       Min_Outer_Test_Rows="", Min_Outer_Test_Groups="", Min_Inner_Validation_Rows="",
                       Min_Inner_Validation_Groups="")
        if key in seen:
            prev = seen[key]
            all_cases.append({**prev, "Scope": scope, "Same_Roster_As": prev["Scope"],
                              "Member_Row_Count": 0})
            continue
        seen[key] = summary
        formal = {(r["Record_ID"], task): r for r in rows}
        if key in reused:
            file, members = reused[key]
            summary["Reused_Existing_Folds"] = "Yes"
            summary["Checks"] = "Exact record/group/control/class roster and frozen splits revalidated"
        else:
            observations = [{**r, "Target_Usable": r["Admitted_Value"]} for r in rows]
            members = []
            result = prior.splits.collect(task, scope, "", observations, groups, groups, members, [])
            if result["Audit_Status"] != "Confirmed_Compliant":
                assert not members
                summary["Checks"] = result["Reason_Or_Disposition"]
                all_cases.append(summary)
                continue
            if task != "UL94_V0":
                alternate = [{**r, "Target_Usable": str(i * 31 - 6)} for i, r in enumerate(observations)]
                deidentified = []
                prior.splits.collect(task, scope, "", alternate, groups, groups, deidentified, [])
                assert deidentified == members
            file = HERE / FOLDS
            summary["Checks"] = "Actual nested allocation verified with unchanged targets for class stratification only"
            output.extend(members)
        assert prior.splits.confirm_memberships(members, formal, {}, ext) == 1
        assert all(groups[r["Record_ID"]] == r["Group_B_ID"] for r in members)
        if task in DX:
            assert all(not r["Matched_Baseline_Record_ID"] or
                       groups[r["Matched_Baseline_Record_ID"]] == r["Group_B_ID"] for r in members)
        summary.update(Static_5x5="Yes", Membership_File=file.relative_to(ROOT).as_posix(),
                       Membership_Analysis=members[0]["Analysis_Set"], Member_Row_Count=len(members),
                       Membership_Condition_Stratum=members[0]["Condition_Stratum"])
        for prop, role in (("Outer_Test", "outer_test"), ("Inner_Validation", "inner_validation")):
            parts = defaultdict(list)
            for r in members:
                if r["Split_Role"] == role:
                    parts[r["Outer_Fold"], r["Inner_Fold"]].append(r)
            summary[f"Min_{prop}_Rows"] = min(len(p) for p in parts.values())
            summary[f"Min_{prop}_Groups"] = min(len({r["Group_B_ID"] for r in p}) for p in parts.values())
        all_cases.append(summary)
    return all_cases, output


def compare(rows, cases):
    earlier = {r["Task"]: r for r in prior.read(BASE / prior.COMPARISON)}
    fold = {(r["Task"], r["Scope"]): r for r in cases}
    data = []
    for task, goal in prior.EXPECTED.items():
        scope = "Primary_Vertical" if task == "UL94_V0" else "Wide_Candidate"
        primary = fold[task, scope]
        current = [r for r in rows.values() if r["Task"] == task]
        historic = [r for r in current if r["V5_Historical_Key"] == "Yes"]
        accepted = [r for r in current if r["Admission"] == "Yes"]
        prior_historical = int(earlier[task]["Proposed_Historical_Coverage"])
        count_hist = sum(r["V5_Historical_Key"] == "Yes" for r in accepted)
        human = sum(r["Human_Decision"] == "Yes" for r in historic)
        transfer = sum(r["Evidence_Class"] == "Resolved_AP04_Transfer" for r in historic)
        assert len(historic) == goal and human + transfer + count_hist == goal, task
        data.append(dict(Task=task, V5_Original_Samples=goal, M02_Samples=earlier[task]["M02_Samples"],
                         M02_Group_B=earlier[task]["M02_Group_B"], Previous_Samples=earlier[task]["Proposed_Samples"],
                         Previous_Group_B=earlier[task]["Proposed_Group_B"], Prior_Historical_Coverage=prior_historical,
                         Final_Candidate_Samples=len(accepted), Final_Group_B=len({r["Group_B_ID"] for r in accepted}),
                         Final_V5_Keys_Restored=count_hist, Final_Outside_V5_Keys=len(accepted)-count_hist,
                         Newly_Restored_V5_Keys=count_hist-prior_historical, V5_Keys_Still_Outside=goal-count_hist,
                         Resolved_Transfer_Not_Duplicated=transfer, Human_Decision_Keys=human,
                         Main_Scope=scope, Main_Scope_Samples=primary["Samples"], Main_Scope_5x5=primary["Static_5x5"]))
    return data


def source_verification(original, raw, edits, ledger, waiting):
    assert list(original) == list(raw) and len(raw) == 599
    assert all(len(r) == 66 for r in raw.values())
    assert len({r["Reference"] for r in raw.values()}) == 130
    assert all(original[r][c] == raw[r][c] for r in raw for c in ("Record_ID", "Reference"))
    base = {r["Record_ID"]: r for r in prior.read(prior.AP13)}
    prior.verify_prior_corrections(base, raw)
    existing_edits = prior.read(BASE / prior.CORRECTIONS)
    assert len(existing_edits) == 10 and all(raw[r["Record_ID"]][r["Field"]] == r["New_Value"] for r in existing_edits)
    restored = {key for key, row in waiting.items() if row["Audit_Status"] == "Missing_Evidence"}
    assert len(restored) == 260 and all(ledger[key]["Admission"] == "Yes" for key in restored)
    assert all(ledger[key]["Evidence_Class"].startswith("Historical_") for key in restored)
    assert sum(ledger[key]["Evidence_Class"] == "Resolved_AP04_Transfer" for key in waiting) == 4
    assert set(edits) == {(rid, f) for rid, row in original.items() for f in row if raw[rid][f] != row[f]}
    arithmetic = Counter()
    remaining_arithmetic = []
    for row in raw.values():
        for delta, (field, matrix) in DX.items():
            vals = [prior.num(row[k]) for k in (delta, field, matrix)]
            if all(x is not None for x in vals):
                arithmetic[delta] += 1
                if abs(vals[0] - vals[1] + vals[2]) > Decimal(".001"):
                    assert delta not in prior.DELTA_ENDPOINT, (row["Record_ID"], delta)
                    assert not any((row["Record_ID"], k) in edits for k in (delta, field, matrix))
                    remaining_arithmetic.append((row["Record_ID"], delta))
    return dict(arithmetic), remaining_arithmetic


def pending_rows(ledger, arithmetic_holds, raw):
    result = []
    for row in ledger.values():
        if row["Human_Decision"] != "Yes":
            continue
        result.append(dict(Record_ID=row["Record_ID"], Task=row["Task"], Group_B_ID=row["Group_B_ID"],
                           Historical_Value=row["Original_Workbook_Value"], Frozen_CSV_Value=row["Original_Frozen_Value"],
                           Previous_DB_Value=row["Previous_Correction_Value"], Candidate_DB_Value=row["Final_Database_Value"],
                           Actual_Limitation=row["Reason"], Source_Review_Or_Locator=row["Evidence"],
                           Correct_Alternative=row["Alternative_State"], Only_Unknown_Optional_Conditions="No",
                           User_Decision_Required="Yes", Conditions_JSON=row["Conditions_JSON"]))
    for rid, field in arithmetic_holds:
        a, b = DX[field]
        row = raw[rid]
        result.append(dict(Record_ID=rid, Task=field, Group_B_ID=ledger[rid, "LOI"]["Group_B_ID"],
                           Historical_Value=row[field], Frozen_CSV_Value="", Previous_DB_Value=row[field],
                           Candidate_DB_Value=row[field], Actual_Limitation="Auxiliary historical formula and operands disagree",
                           Source_Review_Or_Locator=f"{a}={row[a]}; {b}={row[b]}; {field}={row[field]}",
                           Correct_Alternative="Verify underlying endpoint and baseline before correction",
                           Only_Unknown_Optional_Conditions="No", User_Decision_Required="Yes", Conditions_JSON="{}"))
    return result


if __name__ == "__main__":
    main()
