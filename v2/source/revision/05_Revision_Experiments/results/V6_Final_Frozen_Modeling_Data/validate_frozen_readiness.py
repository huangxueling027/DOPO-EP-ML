"""Validate frozen no-fit artifacts and compare the previous M02 contract."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

import freeze_inputs as f


HERE, M02, ROOT = f.HERE, f.M02, f.ROOT
SCHEMA = "V6_Final_Feature_Matrix_Schema.json"
MATRIX = "V6_Final_Feature_Matrices.npz"
SEARCH = "V6_Train_Search_Freeze.json"
REUSE = "V6_M02_Reuse_Assessment.csv"
SHA_LOG = "V6_Final_Artifacts_SHA256.csv"
APPROVAL = "V6_Final_Scientific_Approval.md"
REPORT = "V6_Final_Training_Readiness_Report.md"
STOP = "V6_FINAL_FROZEN_MODELING_READY_FOR_TRAINING_APPROVAL"
USER_SIGNOFF = Path("LOCAL_INPUT_REQUIRED")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def primary_ledgers():
    final = f.old.keyed(f.old.read(HERE / f.ELIGIBILITY), "Record_ID", "Task")
    m02 = f.old.keyed(f.old.read(M02 / "V6_Task_Admission_And_Exclusion.csv"), "Record_ID", "Task")
    assert len(final) == len(m02) == 7188 and final.keys() == m02.keys()
    return final, m02


def arm_ids(task_schema, arm):
    n = task_schema["Record_ID"]
    selection = task_schema["Arms"][arm]["row_index"]
    if selection == "all":
        return n
    return [n[i] for i in task_schema["Row_Indexes"][selection]]


def scene(task):
    return "Pred-C" if task.startswith("Delta_") else "Pred-A"


def matrix_checks(ledger, schema, archive):
    assert set(schema["Tasks"]) == set(archive.files) == set(f.EXPECTED)
    sizes = {}
    for task, item in schema["Tasks"].items():
        key_order, columns = item["Record_ID"], item["Columns"]
        keys, cols = set(key_order), set(columns)
        data = archive[task]
        primary = {rid for (rid, t), r in ledger.items() if task == t and r["Main_Admission"] == "Yes"}
        union = {rid for (rid, t), r in ledger.items() if task == t and r["UL94_Extended_Admission"] == "Yes"} if task == "UL94_V0" else primary
        paired = {rid for (rid, t), r in ledger.items() if task == t and r["Pred_B_Eligible"] == "Yes"}
        assert keys == union and len(keys) == len(key_order) and len(cols) == len(columns)
        assert data.shape == (len(keys), len(cols)) and np.issubdtype(data.dtype, np.number)
        assert not np.isinf(data).any()
        primary_arms = 0
        for name, value in item["Arms"].items():
            authorized = set(value["columns"])
            assert len(authorized) == len(value["columns"]) and authorized <= cols
            fields = {"Record_ID", "Reference", "DOI", "Group_B_ID", "Target_Usable", "Admitted_Value", *f.EXPECTED}
            assert not (authorized & fields)
            assert not any(x.startswith(("EP_matrix", "Delta_", "Reported_Planned_")) for x in authorized)
            context = name.split("/")
            assert len(context) == 3
            mode, view, block = context
            ids = set(arm_ids(item, name))
            if mode == scene(task):
                assert ids == primary
                primary_arms += 1
                assert "Verified_Preknown_Baseline" not in authorized and "BDE_Aux_kJ_mol" not in authorized
            elif mode in {"Paired_Pred_AB", "Pred-B"}:
                assert ids == paired
                assert ("Verified_Preknown_Baseline" in authorized) == (mode == "Pred-B")
            elif mode in {"UL94_Extended_PredA", "UL94_Extended", "Pred-A_UL94_Extended"} or "extended" in mode.casefold():
                assert task == "UL94_V0" and ids == union
                assert "Verified_Preknown_Baseline" not in authorized and "BDE_Aux_kJ_mol" not in authorized
            if block == "conditions_only":
                assert not any(("morgan" in x.lower() and "tanimoto" not in x.lower()) or
                               "_RDKit_" in x or "_maccs" in x.lower() for x in authorized)
                combined = f"{mode}/{view}/combined"
                if combined in item["Arms"]:
                    expected = {x for x in item["Arms"][combined]["columns"] if x.startswith("FR_Theoretical_")}
                    assert expected <= authorized
        assert primary_arms
        role = {x: i for i, x in enumerate(columns)}
        for i, rid in enumerate(key_order):
            row = ledger[rid, task]
            if row["Role"] == "Neat":
                assert data[i, role["Main_Absent"]] == data[i, role["Co_Absent"]] == 1
            if rid == "DOPO_EP_0461":
                assert data[i, role["Main_Absent"]] == data[i, role["Co_Present"]] == 1
                assert data[i, role["Main_FR_Mass_Share"]] == 0 and data[i, role["Co_FR_Mass_Share"]] == 1
            if rid == "DOPO_EP_0333":
                assert data[i, role["Main_Present"]] == data[i, role["Co_Absent"]] == 1
                assert data[i, role["Additive_Loading_Not_Applicable"]] == 1
                assert data[i, role["Loading_wtPct"]] == 0
                assert any("resin" in k.casefold() and np.isclose(data[i, j], 85.9) for k, j in role.items())
        sizes[task] = (len(primary), len(keys), len(cols))
    return sizes


def memberships(path):
    output = defaultdict(list)
    for row in f.old.read(path):
        if row["Analysis_Set"] == f.PRIMARY:
            output[row["Task"]].append(row)
    return output


def fold_signature(rows):
    return {(r["Outer_Fold"], r["Inner_Fold"], r["Split_Role"], r["Record_ID"], r["Group_B_ID"],
             r["Matched_Baseline_Record_ID"], r["UL94_V0_Class"]) for r in rows}


def view_checks(old_task, new_task, old_data, new_data, task, common):
    olds, news = old_task["Arms"], new_task["Arms"]
    old_views = {a for a in olds if a.startswith(scene(task)+"/") and a.endswith("/combined")}
    new_views = {a for a in news if a.startswith(scene(task)+"/") and a.endswith("/combined")}
    old_r = {k: i for i, k in enumerate(old_task["Record_ID"])}
    new_r = {k: i for i, k in enumerate(new_task["Record_ID"])}
    old_c = {k: i for i, k in enumerate(old_task["Columns"])}
    new_c = {k: i for i, k in enumerate(new_task["Columns"])}
    same_columns = old_views == new_views
    exact_overlap = True
    deltas = []
    ordered = sorted(common)
    for view in sorted(old_views & new_views):
        a, b = olds[view]["columns"], news[view]["columns"]
        if a != b:
            same_columns = False
            deltas.append(view+" column definition/order")
        b_set = set(b)
        names = [n for n in a if n in b_set]
        left = old_data[np.ix_([old_r[k] for k in ordered], [old_c[k] for k in names])]
        right = new_data[np.ix_([new_r[k] for k in ordered], [new_c[k] for k in names])]
        if not np.array_equal(left, right, equal_nan=True):
            exact_overlap = False
            deltas.append(view+" numeric overlap")
    return same_columns, exact_overlap, " | ".join(deltas)


def candidate_signature(case):
    if case:
        return [tuple((r["View"], r["K_Max_Ranked_Numeric"], r["Family"], r["Parameter_Option"]))
                for r in case["Candidates"]]
    return []


def compare_m02(ledger, earlier, new_schema, archive, search):
    old_schema = read_json(M02 / "V6_Model_Matrix_Schema.json")
    previous = read_json(M02 / SEARCH)
    prior_folds = memberships(M02 / "V6_Fold_Membership.csv")
    new_folds = memberships(HERE / f.FOLDS)
    old_cases = {r["Task"]: r for r in previous["Cases"] if r["Analysis_Set"] == f.PRIMARY}
    new_cases = {r["Task"]: r for r in search["Cases"] if r["Analysis_Set"] == f.PRIMARY}
    out = []
    yes = lambda value: "Yes" if value else "No"
    with np.load(M02 / "V6_Model_Matrices.npz", allow_pickle=False) as past:
        for task in f.EXPECTED:
            exact_old = {r for (r,t), z in earlier.items() if t == task and z["Formal_Admission"] == "Yes"}
            exact_new = {r for (r,t), z in ledger.items() if t == task and z["Main_Admission"] == "Yes"}
            shared = exact_old & exact_new
            same_ids = exact_old == exact_new
            same_targets = all(f.old.num(earlier[r, task]["Target_Usable"]) == f.old.num(ledger[r, task]["Target_Usable"])
                               for r in shared)
            same_groups = all(earlier[r, task]["Group_B_ID"] == ledger[r, task]["Group_B_ID"] for r in shared)
            old_array = past[task]
            new_array = archive[task]
            same_cols, same_numbers, changed_views = view_checks(old_schema["Tasks"][task], new_schema["Tasks"][task],
                                                                old_array, new_array, task, shared)
            old_case, new_case = old_cases.get(task), new_cases.get(task)
            same_models = previous["Family_Definitions"] == search["Family_Definitions"]
            same_search = candidate_signature(old_case) == candidate_signature(new_case)
            same_folds = bool(prior_folds[task]) and fold_signature(prior_folds[task]) == fold_signature(new_folds[task])
            exact = bool(old_case) and all((same_ids, same_targets, same_groups, same_cols, same_numbers, same_models, same_search, same_folds))
            assert not exact  # The human-approved final cohorts all differ from the old formal rosters.
            out.append(dict(Task=task, M02_Completed_Training=yes(bool(old_case)), M02_Eligible_Roster=len(exact_old),
                Final_Primary_Roster=len(exact_new), Old_Final_Overlap=len(shared),
                Final_Added_IDs=len(exact_new-exact_old), Final_Removed_IDs=len(exact_old-exact_new),
                Record_ID_Roster_Exact=yes(same_ids), Observed_Targets_Exact_On_Common_Keys=yes(same_targets),
                Group_B_Exact_On_Common_Keys=yes(same_groups), Matrix_View_And_Column_Definitions_Exact=yes(same_cols),
                Common_Columns_Values_Exact_On_Common_Keys=yes(same_numbers), Changed_Combined_Views=changed_views,
                Outer_Inner_Memberships_Exact=yes(same_folds), Model_Families_And_Hyperparameters_Exact=yes(same_models),
                Per_Task_Candidate_Menu_Exact=yes(same_search),
                Preprocessing_Review="New deterministic input/role contract; legacy train-fold-only selector lineage, final hooks in frozen hashes",
                Reuse_Recommend="No", Basis=("No previous fitted main case" if not old_case else
                                             "Final formal Record_ID roster differs; exact complete artifact equivalence fails"),
                Action="Train only after separate user authorization"))
    f.write(REUSE, out)
    return out


def confirm_saved_folds(ledger, groups):
    by_case = defaultdict(list)
    for row in f.old.read(HERE / f.FOLDS):
        by_case[row["Task"], row["Analysis_Set"]].append(row)
    proposals = f.case_populations(ledger)
    statistics = {(r["Task"], r["Analysis_Set"]): r for r in f.old.read(HERE / f.STATISTICS)}
    assert set(statistics) == set(proposals)
    authorized_cases = {k for k, r in statistics.items() if r["Static_5x5"] == "Yes"}
    assert set(by_case) == authorized_cases
    external, m07 = f.old.splits.external_freeze(groups)
    for (task, scope), members in by_case.items():
        allowed = {(r["Record_ID"], task): r for r in proposals[task, scope]}
        assert f.old.splits.confirm_memberships(members, allowed, {}, external) == 1
        assert {r["Record_ID"] for r in members if r["Split_Role"] == "outer_test"} == {r for r,t in allowed}
        for r in members:
            key = r["Record_ID"], task
            assert r["Group_B_ID"] == r["Split_Group_ID"] == groups[key[0]]
            if r["Matched_Baseline_Record_ID"]:
                assert groups[r["Matched_Baseline_Record_ID"]] == groups[key[0]]
            if task == "UL94_V0":
                assert r["UL94_V0_Class"] == allowed[key]["Target_Usable"]
    assert all((task, f.PRIMARY) in by_case for task in f.EXPECTED)
    assert (("UL94_V0", f.UL_EXTENSION) in by_case and
            len(proposals["UL94_V0", f.UL_EXTENSION]) == 598)
    assert sum(len(r) for r in by_case.values()) == 176450
    return statistics, m07, len(external), sum(len(r) for r in by_case.values())


def current_rulings(raw, ledger):
    assert len(raw) == 599 and len({r["Reference"] for r in raw.values()}) == 130
    assert all(len(r) == 66 for r in raw.values())
    assert f.old.sha(HERE / f.DB) == f.LOCK_DIGEST
    assert (HERE / f.DB).read_bytes() == (f.SOURCE / f.candidate.DB_NAME).read_bytes()
    f.approved_scalars(raw)
    prior_base = {r["Record_ID"]: r for r in f.old.read(f.old.AP13)}
    f.old.verify_prior_corrections(prior_base, raw)
    for protected in (f.candidate.BASE / f.old.CORRECTIONS, f.SOURCE / f.old.CORRECTIONS):
        for row in f.old.read(protected):
            assert raw[row["Record_ID"]][row["Field"]] == row["New_Value"], row["Record_ID"]
    dsc = [r for (rid,t), r in ledger.items() if t == "Tg" and r["Method_Label"] == "DSC_confirmed"]
    assert len(dsc) == 21 and all(r["Main_Admission"] == "No" and
        f.candidate.conditions(r)["method"] == "DSC" and r["Final_Database_Value"] for r in dsc)
    assert ledger["DOPO_EP_0531", "Tg"]["Main_Admission"] == "Yes"
    assert ledger["DOPO_EP_0461", "TS_MPa"]["Main_Admission"] == "Yes"
    assert ledger["DOPO_EP_0016", "UL94_V0"]["Target_Usable"] == ""
    risks = [r for (rid,t), r in ledger.items() if t == "UL94_V0" and r["UL94_Risk_Key"] == "Yes"]
    assert len(risks) == 18 and all(r["UL94_Extended_Admission"]=="Yes" and r["Main_Admission"]=="No" for r in risks)
    assert ledger["DOPO_EP_0017", "UL94_V0"]["Reported_UL94_Grade"] == "V-2"
    assert f.candidate.conditions(ledger["DOPO_EP_0017", "UL94_V0"])["first_reported_burning_time_s"] == 53
    yield_arithmetic = Counter()
    for delta, (a,b) in f.candidate.DX.items():
        for rid, row in raw.items():
            val, modified, control = (f.old.num(row[k]) for k in (delta,a,b))
            if all(v is not None for v in (val, modified, control)):
                assert abs(val-modified+control) <= f.candidate.Decimal(".001"), (rid, delta)
                yield_arithmetic[delta] += 1
    return dict(yield_arithmetic)


def static_tools():
    commands = ([sys.executable, "-X", "utf8", "-B", "-m", "unittest", "discover", "-s", str(HERE),
                  "-p", "test_frozen*.py", "-v"],
                [sys.executable, "-X", "utf8", "-B", str(HERE / "run_final_m02.py"), "--check"])
    logs = []
    for command in commands:
        result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8")
        print(result.stdout, end="")
        result.check_returncode()
        logs.append(result.stdout)
    return int(re.search(r"Ran (\d+) tests?", logs[0]).group(1)), logs[1].strip()


def reports(statistics, sizes, upstream, arithmetic, signature, search, tests, cli, n_ext, members, reuse):
    main = [statistics[t, f.PRIMARY] for t in f.EXPECTED]
    extended = statistics["UL94_V0", f.UL_EXTENSION]
    assert len(main) == 12 and sum(int(r["Records"]) for r in main) == 4186
    scopes = "\n".join(f"- {z['Task']}，{z['Records']} 条、{z['Groups']} 组，V5 键 {z['Exact_V5_Keys']}，"
                       f"转归键 {z['Corrected_Transfer_Keys']}，静态 5×5 通过。" for z in main)
    small = "\n".join(f"- {z['Task']} / {z['Analysis_Set']}，{z['Records']} 条、{z['Groups']} 组。{z['Limit']}。"
                      for z in statistics.values() if z["Static_5x5"] == "No")
    approval = f"""# ACS V6 最终科学审批记录

审批来源为本轮用户提交的《最终数据库人工审批、正式冻结及M02训练前准备》。授权文本 SHA-256 为 {f.old.sha(USER_SIGNOFF)}。生效范围为数据冻结、静态分折及训练前工件。

1. 21 条明确 DSC 的原始 Tg 数值、记录和方法标签保留在母库与资格账本。主 Tg 队列为 336 条 DMA 宽口径观测。四条 DDP 曲线替代的精度与不确定性保持，未知判据与条件保持未知。
2. PTDOB DOPO_EP_0531 以用户指定的原文 Table 1 恢复，Tg 164 ℃、基体 159 ℃、ΔTg 5 ℃。数据库中上述值已一致。
3. UL94 垂直燃烧主队列固定 580 条。扩展范围有 18 条程序风险增补，合计 {extended['Records']} 条。仅使用已报告且语义明确的 V 等级或明确实施测试的 Unrated。0017 保留 V-2 和首次报告燃烧时间 53 s。保留 ASTM D635-77 和 FMVSS 302 等方法引用冲突。
4. DE-1 DOPO_EP_0016 保留 HB 和空白垂直等级编码，在两个垂直分类范围外。
5. NPPh3 DOPO_EP_0461 进入 TS 历史宽口径队列，48 MPa、基体 51.6 MPa、ΔTS −3.6 MPa 均继承。曲线末端与峰值存在差异，按人工曲线提取和端点限制记录。

PHRR 与 THR 按文献报告宽范围冻结，实际测试条件明确的子集单列。CY700 的 BADO 为 N₂、DOA 为空气，气氛未知保持分开。正式 Δ 按改性值减基体，Neat EP 零值继续在母库，Pred-C 禁用构成目标的实测基体。TEBA 85.9 为反应型树脂质量占比，NPPh3 单剂按实际组分治理。身份信息仅用于追溯与分组。正式拟合须等待单独训练授权。
"""
    (HERE / APPROVAL).write_text(approval, encoding="utf-8")
    matrix_count = sum(v[1] for v in sizes.values())
    budget = search["Budget"]
    text = f"""# ACS V6 最终冻结及训练前验收

**{STOP}**

数据库与已批准输入逐字节一致，SHA-256 为 {f.LOCK_DIGEST}。保留全部 599 个唯一 Record_ID、原顺序、66 个历史字段和 130 个来源。核对了五项最终审批、94 处前期修订、上一轮 10 处及本轮输入的 27 处更正。新冻结阶段无需改写单元格。

## 正式任务与敏感性范围

{scopes}

主队列合计 4,186 键，含已批准转归 0427 的 4 个键。所有记录继续使用最终 121 组。UL94 扩展 {extended['Records']} 条、{extended['Groups']} 组，类别分布 {extended['UL94_Labels_JSON']}，实际 5×5 通过，与主队列分别保存。较窄范围的分折限制如下。

{small}

## 静态验收结果

- 按记录和任务回读了 {matrix_count:,} 个数值矩阵行及完整目标、组别和场景索引。4,186 行属于主队列。检查了 Neat EP、TEBA 和 NPPh3 的主辅剂角色、份额、理论元素及无关结构屏蔽。TEBA 的添加剂量为 0，附不适用标志，反应型树脂质量分数字段单列。
- 回读 {members:,} 行实际分折成员，检查外层、每个外训集内层、组间与同一基体隔离、UL94 类别支持及 {n_ext} 个 M07 出库标识隔离。
- 七个历史差值字段的逐行算术核验容限为 0.001，可复算键数为 {f.candidate.compact(arithmetic)}。填补、缩放、特征选择和模型选型保留在训练折内。
- {tests} 项定向单测全部通过。启动器静态校验输出为 {cli}。
- 冻结了 12 项主搜索及 UL94 扩展搜索，主线未来内层预算上限为 {budget['Main_Candidate_Assessments']:,} 次候选评估。实际执行 {budget['Executed_In_Freeze']} 次。旧 M02 的 11 项候选搜索配置逐项继承，ΔCY 采用相同容量规则。早期 8 类回归和 8 类分类家族照常保留。主模型 without BDE。
- 旧 M02 复用评估覆盖 {len(reuse)} 项任务。所有最终主队列的 Record_ID 集合均有差异。组、特征列或数值、折成员等差异按任务列出。旧结果继续作为其冻结范围下的历史评价。

最终搜索 SHA-256 为 {signature}。验收前后重新核查 {len(upstream)} 项受保护上游输入摘要与既有 Git 状态。矩阵无 Record_ID、DOI、实验序号或目标派生特征。正式拟合、候选评估、评分、SHAP、外部预测及候选排序均未执行。

获得新的正式训练授权后，主线命令为：

```powershell
python -X utf8 -B 'revision/05_Revision_Experiments/results/V6_Final_Frozen_Modeling_Data/run_final_m02.py' --run-authorized --workers 4
```

[冻结库]({f.DB}) · [审批记录]({APPROVAL}) · [任务统计]({f.STATISTICS}) · [资格台账]({f.ELIGIBILITY}) · [Group-B]({f.GROUPS}) · [实际折成员]({f.FOLDS}) · [原始特征矩阵]({MATRIX}) · [Schema]({SCHEMA}) · [搜索配置]({SEARCH}) · [M02 复用评估]({REUSE}) · [摘要清单]({SHA_LOG})
"""
    (HERE / REPORT).write_text(text, encoding="utf-8")


def main():
    upstream = f.protect()
    fields = f.old.read(HERE / f.DB)
    raw = {r["Record_ID"]: r for r in fields}
    group_list = f.old.read(HERE / f.GROUPS)
    groups = {r["Record_ID"]: r["Group_B_ID"] for r in group_list}
    assert fields and len(groups) == len(raw) == 599 and set(groups) == set(raw) and all(groups.values())
    assert len(set(groups.values())) == 121 and (HERE/f.GROUPS).read_bytes() == (f.SOURCE/f.GROUPS).read_bytes()
    final, earlier = primary_ledgers()
    actual = Counter(t for (_,t), r in final.items() if r["Main_Admission"] == "Yes")
    assert actual == f.EXPECTED
    arithmetic = current_rulings(raw, final)
    statistics, m07, n_ext, member_count = confirm_saved_folds(final, groups)
    schema, search = read_json(HERE / SCHEMA), read_json(HERE / SEARCH)
    assert m07["Source_Hashes"] == search["External_Admission_M07"]["Source_Hashes"]
    tests, cli = static_tools()
    with np.load(HERE / MATRIX, allow_pickle=False) as arrays:
        sizes = matrix_checks(final, schema, arrays)
        reuse = compare_m02(final, earlier, schema, arrays, search)
    signature = f.old.sha(HERE / SEARCH)
    assert f.protect() == upstream
    reports(statistics, sizes, upstream, arithmetic, signature, search, tests, cli, n_ext, member_count, reuse)
    files = {p: "Frozen_Output" for p in sorted(HERE.iterdir()) if p.is_file() and p.name != SHA_LOG}
    files.update({p: "Protected_Upstream" for p in upstream})
    files[USER_SIGNOFF] = "User_Approval_Source"
    receipt = [dict(Role=tag, Path=str(p), SHA256=f.old.sha(p), Bytes=p.stat().st_size) for p,tag in files.items()]
    f.write(SHA_LOG, receipt)
    assert all(f.old.sha(Path(x["Path"])) == x["SHA256"] for x in receipt)
    print(STOP, "keys", sum(actual.values()), "union", sum(x[1] for x in sizes.values()),
          "fold roles", member_count, "protected and output hashes", len(receipt))


if __name__ == "__main__":
    main()
