"""Reproduce only the selected outer-trained, no-measurement prediction routes."""
import json
from math import nan
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from m11_common import (HERE, ROOT, RESULTS, FINAL, FROZEN, M09, ROUTES, TASKS, UNITS,
                        checkpoint, dump, identity_hash, index, metric, receipt, rel, save, sha, table, use)

B1 = RESULTS / "V6_M07_P5_B1_Research_Model_Recovery_and_External_Evaluation"
B2 = RESULTS / "V6_M07_P5_B2_CCI_Research_Model_Recovery_and_External_Evaluation"
P1 = RESULTS / "V6_Final_Model_Release_HC05_P1"
CCI = RESULTS / "V6_Champion_Component_Integration"
HC = RESULTS / "V6_Historical_Champion_Integration" / "HC03_HC04"
MI = RESULTS / "V6_Material_Information_Enhancement" / "MI02P1_MI03_MI04"
HC05 = RESULTS / "V6_Final_Model_Release_MI05_HC05"
P5A = RESULTS / "V6_M07_P5_A_Research_Model_Deployment_Recovery_Audit"
STABILITY = RESULTS / "V6_Numerical_Stability_Correction"
LOCK = "M11B_Route_Replay_Freeze.json"
FIG_OOF = "Figure_Research_OOF_Points.csv"
MATERIAL = "Modified"
OUTPUTS = (
    "M11B_Route_Replay_Feasibility.csv", "M11B_No_Baseline_OOF_Predictions.csv",
    "M11B_Route_Replay_Performance.csv", "M11B_Outer_Fit_Membership.csv",
    "M11B_Excluded_Record_Registry.csv", "M11B_Actual_Execution_Budget.csv",
    "M11B_Input_Contract_And_Findings.md", "M11B_Consumed_Inputs_SHA256.csv", LOCK,
    "M11B_Prediction_Lock.json",
)

sys.path[:0] = [str(B1), str(B2)]
from p5b1_raw import build_raw, raw, stable
from p5b1_recovery import endpoint_fixture, fixtures
from p5b2_raw import build as build_cci
from p5b2_thr import MI_FIELDS, raw_extras


def load(path, digests):
    path = use(path, digests[rel(path)])
    return json.loads(path.read_text(encoding="utf-8-sig"))


def collect_indices():
    items = (
        (FINAL, "Artifacts_SHA256.csv"),
        (M09, "Artifacts_SHA256.csv"),
        (P1, "Final_HC05_P1_Artifacts_SHA256.csv"),
        (B1, "P5B1_Artifacts_SHA256.csv"),
        (B2, "P5B2_Artifacts_SHA256.csv"),
        (HC, "HC04_Artifacts_SHA256.csv"),
        (CCI, "CCI_Artifacts_SHA256.csv"),
        (MI, "MI_Updated_Artifacts_SHA256.csv"),
        (P5A, "P5A_Artifacts_SHA256.csv"),
    )
    digests = {}
    for folder, name in items:
        manifest = use(folder / name)
        for key, value in index(manifest).items():
            key = str(key).replace("\\","/")
            if not key.startswith("revision/"):
                key = rel(folder / key)
            if key in digests and digests[key] != value:
                raise ValueError(f"Conflicting signed evidence for {key}")
            digests[key] = value
    return digests


def isolated(expected_fit, expected_test, fold_map):
    fit, test = set(expected_fit), set(expected_test)
    groups = fold_map.loc[list(fit), "Group_B_ID"]
    held_groups = fold_map.loc[list(test), "Group_B_ID"]
    assert fit and test and not fit & test and not set(groups) & set(held_groups)
    return groups.nunique()


def historical_record(task, fold, frozen_train, frozen_test, digests):
    folder = HC / "Runs" / task / f"outer_{fold}"
    protocol = {"LOI": "Historical_Input_Compatible", "Tg": "Support_Residual_R3",
                "TS_MPa": "Stable_Residual_R1"}[task]
    path = folder / "checkpoint.json"
    select = load(path, digests)
    candidates = [s for s in select["Selections"] if (s["Protocol"], s["Phase"], s["Branch"]) ==
                  (protocol, "Outer", "Direct")]
    assert len(candidates) == 1 and candidates[0]["Status"] == "Success"
    row = candidates[0]
    details = folder / "Outer" / "Models" / f"{row['Candidate_ID']}.json"
    fit = load(details, digests)
    assert fit["Freeze_SHA256"] == select["Freeze_SHA256"] == digests[rel(HC / "HC04_Search_Freeze.json")]
    assert set(fit["Train"]) == frozen_train and set(fit["Held"]) == frozen_test
    result = fit["Result"]
    assert set(row["Train_IDs"]) == set(result["Training_Used_IDs"]) == frozen_train
    assert row["Model_SHA256"] == result["Model_SHA256"] and row["Model_Path"] == result["Model_Path"]
    assert row["Path"] == ("H" if task == "LOI" else "Fallback")
    for candidate in row["Tuning_Details"]:
        for inner in candidate["Tune_Folds"]:
            parent_train, parent_held = set(inner["Parent_Train_IDs"]), set(inner["Parent_Held_IDs"])
            assert parent_train | parent_held == frozen_train and not parent_train & parent_held
            assert set(inner["Train_IDs"]) <= parent_train and set(inner["Held_IDs"]) <= parent_held
    return dict(Candidate=row["Candidate_ID"], Model_Artifact=row["Model_Path"], Model_SHA256=row["Model_SHA256"],
                Source_Checkpoint=rel(details), Selection_Checkpoint=rel(path), Path=row["Path"],
                Fit_IDs=result["Training_Used_IDs"], Archived_Selected_Component_Test_IDs=result["Prediction_IDs"],
                Mode=row["Stability_Mode"], Family=row["Family"], View=row["View"],
                Configuration=None)


def cci_confirmation(task, fold, frozen_train, frozen_test, oof, digests):
    path = CCI / "Runs" / task / f"outer_{fold}" / "selection.json"
    obj = load(path, digests)
    assert obj["Freeze"] == digests[rel(CCI/"CCI_Search_Freeze.json")]
    assert set(obj["Train"]) == frozen_train and set(obj["Held"]) == frozen_test
    arm = "B_Routed" if task == "TS_MPa" else "C_Inner_Weight"
    archived = pd.Series(obj["Predictions"][arm], dtype=float)
    assert set(archived.index) == frozen_test
    assert np.allclose(archived.loc[oof.index],oof.Prediction,atol=1.e-9,rtol=1.e-11)
    return path, obj


def component(task, fold, frozen_train, frozen_test, oof, digests):
    cci_path = cci = None
    if task in {"PHRR", "THR", "TS_MPa"}:
        cci_path, cci = cci_confirmation(task, fold, frozen_train, frozen_test, oof, digests)
    if task in {"LOI", "Tg", "TS_MPa"}:
        data = historical_record(task, fold, frozen_train, frozen_test, digests)
        if cci is not None:
            receipt = cci["Components"]["Historical_Untouched_Fallback"]
            assert data["Model_SHA256"] == receipt["Model_SHA256"]
            assert data["Source_Checkpoint"] == receipt["Source_Path"]
            assert set(receipt["Training_Used_IDs"]) == frozen_train
            data["CCI_Route_Checkpoint"] = rel(cci_path)
        return data
    arm = "A" if task == "PHRR" else "B"
    source = cci["Components"][cci["Anchor"]]["Source_Path"]
    path = ROOT / source
    archive = load(path, digests)
    assert archive["Freeze_SHA256"] == digests[rel(MI/"MI03_Search_Freeze.json")]
    assert set(archive["Train"]) == frozen_train and set(archive["Held"]) == frozen_test
    row = archive["Components"][arm]["Fallback"]
    assert row["Training_Rows"] == len(frozen_train)
    if task == "THR":
        assert cci["Components"][cci["Anchor"]]["Model_SHA256"] == row["Model_SHA256"]
        assert cci["Components"][cci["Anchor"]]["Scope"] == "Fallback"
    return dict(Candidate=row["Candidate_ID"], Model_Artifact=row["Model_Path"], Model_SHA256=row["Model_SHA256"],
                Source_Checkpoint=source, Selection_Checkpoint=rel(cci_path), Path="Fallback",
                Fit_IDs=archive["Train"], Archived_Selected_Component_Test_IDs=archive["Held"],
                Mode=row["Stability_Mode"], Family=row["Family"], View=row["View"],
                Configuration=arm, Number_Recorded_Training_Groups=row["Training_Groups"])


def signed_roster():
    digests = collect_indices()
    use(HC/"HC04_Search_Freeze.json", digests[rel(HC/"HC04_Search_Freeze.json")])
    use(CCI/"CCI_Search_Freeze.json", digests[rel(CCI/"CCI_Search_Freeze.json")])
    use(MI/"MI03_Search_Freeze.json", digests[rel(MI/"MI03_Search_Freeze.json")])
    for name in ("V6_Final_Fold_Membership.csv", "V6_Final_Task_Feature_Values.csv",
                 "V6_Final_Task_Eligibility.csv", "V6_Final_Feature_Matrix_Schema.json"):
        use(FROZEN / name)
    for path in (P1/"p1_ul94.py", B1/"p5b1_recovery.py", B1/"p5b1_raw.py", B2/"p5b2_raw.py",
                 B2/"p5b2_thr.py", HC05/"hc05_input_fixtures.py", HC05/"hc05_input.py",
                 STABILITY/"stability_runner.py", STABILITY/"stability_descriptor.py",
                 STABILITY/"stability_preprocessor.py"):
        use(path, digests.get(rel(path)))
    identities = table(use(FINAL / "F01_Final_12_Task_Model_Identity_Registry.csv",
                       digests[rel(FINAL / "F01_Final_12_Task_Model_Identity_Registry.csv")])).set_index("Task")
    oof = table(use(FINAL / FIG_OOF, digests[rel(FINAL / FIG_OOF)]))
    assert len(oof) == 4186 and not oof.duplicated(["Task", "Record_ID"]).any()
    membership = table(FROZEN / "V6_Final_Fold_Membership.csv")
    outer = membership.loc[membership.Analysis_Set.eq("Primary_Group_B_Final") & membership.Inner_Fold.isna()]
    pairs_path = P5A / "P503_Baseline_Availability_And_Leakage_Audit.csv"
    pairs = table(use(pairs_path, digests[rel(pairs_path)])).set_index(["Task", "Record_ID"],verify_integrity=True)
    deploy_path = M09 / "M09B_Research_Model_Predictions.csv"
    deploy = table(use(deploy_path, digests[rel(deploy_path)]))
    contracts = {}
    for task in TASKS:
        ref = identities.loc[task]
        assert ref.Release_Status == "Equivalent_Released"
        use(ROOT / ref.Signed_Native_Bundle, ref.Research_Deployment_SHA256)
        use(ROOT / ref.Bound_Resolver, ref.Bound_Resolver_SHA256)
        limited = deploy.loc[(deploy.Task==task) & deploy.Actual_Route.notna()]
        assert set(limited.Actual_Route) == {ROUTES[task]}
        assert set(limited.Model_SHA256) == {ref.Research_Deployment_SHA256}
        case = oof[oof.Task.eq(task)].set_index("Record_ID",verify_integrity=True)
        assert case.Model_ID.eq(ref.Historical_Research_Protocol_ID).all()
        for fold in range(1,6):
            fold_map=outer[(outer.Task == task) & (outer.Outer_Fold == fold)].set_index("Record_ID",verify_integrity=True)
            assert set(case.index) == set(fold_map.index)
            assert fold_map.Group_B_ID.loc[case.index].eq(case.Group_B_ID).all()
            train = set(fold_map.index[fold_map.Split_Role.eq("outer_train")])
            test = set(fold_map.index[fold_map.Split_Role.eq("outer_test")])
            held = case.loc[case.Outer_Fold.eq(fold)]
            assert set(held.index) == test
            group_count = isolated(train, test, fold_map)
            item = component(task, fold, train, test, held, digests)
            assert len(item["Fit_IDs"]) == len(train) and set(item["Fit_IDs"]) == train
            assert group_count == item.get("Number_Recorded_Training_Groups", group_count)
            use(ROOT / item["Model_Artifact"], item["Model_SHA256"])
            assert item["Model_SHA256"] == digests[item["Model_Artifact"]]
            assert "Full" not in Path(item["Model_Artifact"]).parent.name
            eligible = held.loc[held.Frozen_Material_Role.eq(MATERIAL)].sort_index()
            paired = pairs.loc[task].loc[eligible.index]
            assert paired.Effective_Uses_Measured_Baseline.eq(eligible.Uses_Measured_Baseline).all()
            assert paired.Group_B_ID.eq(eligible.Group_B_ID).all()
            assert paired.Outer_Fold.eq(fold).all()
            contracts[task,fold] = dict(**item, Task=task, Outer_Fold=fold, Route=ROUTES[task],
                                        Planned_Modified_IDs=list(eligible.index), Outer_Test_IDs=sorted(test),
                                        Outer_Training_Group_Count=int(group_count),
                                        Historical_Research_Protocol_ID=ref.Historical_Research_Protocol_ID,
                                        Research_Deployment_ID=ref.Research_Deployment_ID,
                                        Research_Deployment_SHA256=ref.Research_Deployment_SHA256)
    return contracts, oof, pairs


def checked_predictor(item):
    model = joblib.load(use(ROOT/item["Model_Artifact"],item["Model_SHA256"]))
    if item["Configuration"]:
        assert model["Arm"] == item["Configuration"]
        assert list(model["New_Features"]) == (list(MI_FIELDS) if item["Task"]=="THR" else [])
        model = model["Predictor"]
    assert isinstance(model, stable.StabilityPredictor)
    assert not model.classified and model.spec["ID"] == item["Candidate"] and model.mode == item["Mode"]
    assert model.spec["Path"] == item["Path"]
    forbidden = ("EP_matrix_", "Delta_", "BDE_", "Reported_Planned_")
    core_names = model.prep["Selector"].columns
    assert all(not str(column).startswith(forbidden) for column in core_names)
    extra_names = list(model.prep["Extra_Stats"])
    assert all(not str(column).startswith(forbidden) for column in extra_names)
    if item["Path"] == "Fallback":
        assert not any("baseline" in str(column).lower() for column in (*core_names, *extra_names))
    return model


def make_inputs(task, rid, columns, path, payload):
    # Input construction receives only pre-test formulation fields and a null comparator.
    if task in {"LOI", "Tg"}:
        core, extra, fragments, baseline, tier = build_raw(task, columns, path, payload, None, endpoint_fixture(task,rid))
    else:
        core, extra, fragments, baseline, tier = build_cci(task, columns, path, payload, None)
        if task == "THR":
            extra = raw_extras(dict(MI_Arm="B",MI_Features=list(MI_FIELDS)),payload,core,extra)
    assert np.isnan(baseline) and tier == "Unavailable"
    if path == "H":
        assert np.isnan(extra.iloc[0]["J2_Matched_Baseline"])
        assert (extra.iloc[0].drop("J2_Matched_Baseline") == 0).all()
    else:
        assert not any("baseline" in column.lower() for column in extra.columns)
    return core, extra, fragments


def mask_predict(item, source, structures):
    model = checked_predictor(item)
    task, ids = item["Task"], item["Planned_Modified_IDs"]
    columns = list(model.prep["Selector"].columns)
    core_parts, extra_parts, fragments = [], [], []
    available, rejected = [], []
    for rid in ids:
        row = source.loc[(task,rid)].to_dict()
        try:
            payload = fixtures.to_payload(task,row,structures)
            if payload["material_role"] == "Neat":
                raise ValueError("Frozen modified flag conflicts with Neat formulation")
            if model.mode not in stable.MASKED_MODES:
                raw.verify_s1_scope(payload,model.prep["Core_Columns"])
            one, extra, frag = make_inputs(task,rid,columns,item["Path"],payload)
            assert all(name in extra for name in model.prep["Extra_Stats"])
        except (ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
            rejected.append(dict(Task=task,Record_ID=rid,Outer_Fold=item["Outer_Fold"],Reason=str(exc),
                                 Gate="Runtime_Predictor_Input_or_S1_Gate"))
            continue
        one.index = extra.index = [rid]
        core_parts.append(one)
        extra_parts.append(extra)
        fragments.append({role:part.iloc[0] for role,part in frag.items()})
        prep = payload.get("preparation")
        subgroup = (
            "Reactive_Resin_Replacement" if payload["material_role"] == "Reactive_Resin_Replacement" else
            "Ordinary_Additive" if prep == "additive" else f"Modified_Preparation_{prep or 'Unknown'}"
        )
        available.append(dict(Record_ID=rid,Material_Subgroup=subgroup,
                              Preparation=prep, Heat_Flux_kW_m2=payload["conditions"].get("flux_kW_m2",nan),
                              Thickness_mm=payload["conditions"].get("thickness_mm",nan)))
    if not available:
        return pd.DataFrame(), rejected, 0
    core = pd.concat(core_parts)
    extra = pd.concat(extra_parts)
    nans = pd.Series(np.nan,index=core.index)
    frag = {role:pd.Series([part[role] for part in fragments],index=core.index)
            for role in fragments[0]}
    predictions, kind = model.predict(core,extra,nans,applicability=frag)
    assert kind == "original_units" and len(predictions)==len(core) and np.isfinite(predictions).all()
    out = pd.DataFrame(available)
    assert out.Record_ID.to_list() == core.index.to_list()
    out["Y_Pred"] = predictions
    return out,rejected,1


def input_freeze(contracts):
    payload = dict(Stage="M11-B", Policy="Exact signed fold model; comparator absent from raw payload; "
                   "same outer memberships; no fitted components replaced; native parity required when supported",
                   Cohort="Frozen modified samples; raw endpoint and role validity enforced; original OOF sealed",
                   Model_Fits=0, Allowed_Inference_Batches=25, Specifications=list(contracts.values()))
    existing = HERE / LOCK
    if existing.exists():
        assert json.loads(existing.read_text(encoding="utf-8")) == payload
    else:
        dump(LOCK,payload)


def snapshot_outputs(contracts,oof,pairs):
    features, _, structures = fixtures.source_data()
    features = features.set_index(["Task","Record_ID"],verify_integrity=True)
    rosters, feasibility, exclusions, budgets, all_outputs = [], [], [], [], []
    for (task,fold),item in contracts.items():
        out,rejected,calls = mask_predict(item,features,structures)
        held = oof.loc[(oof.Task==task) & (oof.Outer_Fold==fold)].set_index("Record_ID")
        original_fit_groups = oof.loc[(oof.Task==task)&oof.Record_ID.isin(item["Fit_IDs"])].set_index("Record_ID").Group_B_ID
        rosters.extend(dict(Task=task,Outer_Fold=fold,Record_ID=rid,Group_B=original_fit_groups[rid],
                            Model_SHA256=item["Model_SHA256"]) for rid in item["Fit_IDs"])
        exclusions.extend(rejected)
        exclusions.extend(dict(Task=task,Outer_Fold=fold,Record_ID=rid,Reason="Neat or unresolved frozen material role",
                               Gate="Modified_Cohort") for rid in held.index.difference(item["Planned_Modified_IDs"]))
        parity_count = 0
        parity_max = nan
        if not out.empty:
            native = held.loc[out.Record_ID]
            no_b = ~native.Uses_Measured_Baseline.to_numpy(dtype=bool)
            if no_b.any():
                parity_max = np.max(np.abs(out.Y_Pred.to_numpy()[no_b] - native.Prediction.to_numpy()[no_b]))
                assert np.allclose(out.Y_Pred.to_numpy()[no_b],native.Prediction.to_numpy()[no_b],rtol=1.e-10,atol=1.e-8), (task,fold,parity_max)
                parity_count = int(no_b.sum())
            paired = pairs.loc[task].loc[out.Record_ID]
            out["Original_Baseline_Stratum"] = paired.Baseline_Stratum.to_numpy()
            out["Prediction_Provenance"] = np.where(no_b,"Native_Reused_Parity_Verified","Replay_Matched_Baseline_Masked")
            out["Original_OOF_Prediction"] = native.Prediction.to_numpy()
            out["Y_True"] = native.Target.to_numpy()
            out["Group_B"] = native.Group_B_ID.to_numpy()
            out["Group_B_ID"] = out.Group_B
            out["Original_Route"] = native.Routing.to_numpy()
            out["Scenario"] = "Modified_No_Measured_Baseline_Route"
            out["Material"] = MATERIAL
            fields=("Task","Outer_Fold","Route","Model_Artifact","Model_SHA256","Outer_Training_Group_Count",
                    "Historical_Research_Protocol_ID","Research_Deployment_ID","Research_Deployment_SHA256")
            for f in fields:
                out[f]=item[f]
            out["Runtime_Input_Contract"] = ("B1_Direct_Neutral_Baseline_Value_And_Zero_Flags" if task=="LOI" else
                                              "B1_DMA_Confirmed_Direct" if task=="Tg" else
                                              "B2_CCI_Full_Fallback_No_Comparator")
            all_outputs.append(out)
        budgets.append(dict(Task=task,Outer_Fold=fold,New_Fits=0,Inference_Calls=calls,
                            Inference_Rows=len(out),Actual_New_Replay_Rows=len(out)-parity_count,
                            Diag_Natural_Parity_Rows=parity_count,Max_Native_Parity_Error=parity_max))
        feasibility.append({key:value for key,value in item.items() if not isinstance(value,list)} |
                           dict(Audit_Status="Confirmed_Compliant", New_Fits=0, Raw_Admitted_Modified=len(out),
                                Frozen_Modified=len(item["Planned_Modified_IDs"]), Excluded_Raw_Gates=len(rejected),
                                Group_Overlap=0, Exact_Training_Rows=len(item["Fit_IDs"]),
                                Native_Parity_Rows=parity_count, Native_Parity_Max_Difference=parity_max,
                                Fit_IDs_SHA256=identity_hash(item["Fit_IDs"])))
        print(task,fold,"admitted",len(out),"native parity",parity_count,"rejected",len(rejected),flush=True)
    return pd.concat(all_outputs,ignore_index=True),rosters,feasibility,exclusions,budgets


def performance(replay):
    summary=[]
    for task, group in replay.groupby("Task",sort=False):
        cohorts = {"All_Admitted_Modified":group,
                   "Ordinary_Additive":group[group.Material_Subgroup.eq("Ordinary_Additive")],
                   "Baseline_Masked":group[group.Prediction_Provenance.str.startswith("Replay")],
                   "Native_No_Measurement":group[group.Prediction_Provenance.str.startswith("Native")]}
        for name,rows in cohorts.items():
            if rows.empty:
                summary.append(dict(Task=task, Cohort=name, Outer_Fold="Pooled", N=0, Group_B_N=0,
                                    R2=nan,MAE=nan,RMSE=nan,Bias=nan,Audit_Status="Missing_Evidence"))
                continue
            for fold,part in [("Pooled",rows),*list(rows.groupby("Outer_Fold"))]:
                values=metric(part.Y_True,part.Y_Pred)
                original=metric(part.Y_True,part.Original_OOF_Prediction)
                if fold=="Pooled":
                    values["R2_Five_Fold_Mean"]=part.groupby("Outer_Fold")[["Y_True","Y_Pred"]].apply(
                        lambda chunk:metric(chunk.Y_True,chunk.Y_Pred)["R2"]).mean()
                summary.append(dict(Task=task,Cohort=name,Outer_Fold=fold,Route=ROUTES[task],
                                    N=len(part),Group_B_N=part.Group_B.nunique(),Unit=UNITS[task],
                                    Audit_Status="Confirmed_Compliant",**values,
                                    **{f"Original_{key}":value for key,value in original.items()}))
    return summary


def report(replay):
    groups = replay.groupby("Task",sort=False)
    rows = [
        "# M11-B 无实测基体分路重放",
        "",
        "各任务沿用五个原 Group-B 外折。读取 HC04 和 CCI 选中的外折组件，并核对原绑定及每折训练成员。",
        "PHRR 复用 MI03 A 后备，THR 复用 MI03 B 后备并重建两个冻结配方派生量，"
        "TS 复用 CCI 保留的 HC04 后备。DMA Tg 走原 HC04 后备，LOI 对原 H 直接模型仅提供缺失基体值及全零可用标记。",
        "校验锥形端点真实热流和厚度、DMA 端点以及材料角色和冻结 S1 描述符适用性。所有预测用同折只读状态变换、原量纲逆变换以及组隔离的历史估计器。",
        "Full_Fallback 和 Direct 指活动分路，历史外折实例和最终全库实例各自单独签名。",
        "",
        "## 实际支持",
        "",
    ]
    for task,chunk in groups:
        count=chunk.Prediction_Provenance.str.startswith("Replay").sum()
        additive=chunk.Material_Subgroup.eq("Ordinary_Additive")
        rows.append(f"- {task} 重放同路 {len(chunk)} 条、{chunk.Group_B.nunique()} 组，其中屏蔽原实测基体 {count} 条，"
                    f"普通添加型材料 {additive.sum()} 条、{chunk.loc[additive,'Group_B'].nunique()} 组。")
    rows.extend(["","自然无基体改性记录与冻结 OOF 在数值允差内一致。新增结果是主动移除输入的组隔离反事实技术评价，"
                  "可能包含原来能够测得基体的文献样品。其样品、人为缺失机制及部署条件与真正前瞻应用仍可能不同。",
                  "普通添加型也不必然等价于固定 E51/DDM/3 wt% 候选配方。M11-C、D 保留材料、条件与独立组门禁。",
                  "原全场景 OOF 保留原值。比较表使用相同记录，原场景常含匹配实测基体。",
                  "新增估计器拟合为 0。逐折调用和覆盖已列入实际预算。"])
    (HERE/"M11B_Input_Contract_And_Findings.md").write_text("\n".join(rows)+"\n",encoding="utf-8")


def run():
    contracts, oof, pairs = signed_roster()
    input_freeze(contracts)
    with threadpool_limits(limits=1):
        replay,rosters,feasibility,exclusions,budgets=snapshot_outputs(contracts,oof,pairs)
    assert not replay.duplicated(["Task","Record_ID"]).any()
    assert replay.Material.eq("Modified").all()
    assert len(feasibility)==25 and all(row["New_Fits"]==0 for row in budgets)
    save(OUTPUTS[1], replay)
    dump(OUTPUTS[-1], dict(Predictions_SHA256=sha(HERE/OUTPUTS[1]),Configuration_SHA256=sha(HERE/LOCK),
                          Record_Task_Keys=len(replay),All_Original_OOF_Retained=True))
    for name,records in ((OUTPUTS[0],feasibility),(OUTPUTS[2],performance(replay)),(OUTPUTS[3],rosters),
                         (OUTPUTS[4],exclusions),(OUTPUTS[5],budgets)):
        save(name,records)
    report(replay)
    receipt("B")
    checkpoint("B",OUTPUTS, New_Performance_Model_Fits=0, Inference_Calls=sum(row["Inference_Calls"] for row in budgets),
               Prediction_Rows=len(replay),New_Replay_Rows=sum(row["Actual_New_Replay_Rows"] for row in budgets))


if __name__=="__main__":
    run()
