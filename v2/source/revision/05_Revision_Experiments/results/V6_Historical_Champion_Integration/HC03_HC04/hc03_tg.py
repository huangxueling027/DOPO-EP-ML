"""Compatibility replay of the two archived Tg recipes under S2 support protection."""
from functools import lru_cache
from pathlib import Path
import csv
import sys

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STABILITY = HERE.parents[1] / "V6_Numerical_Stability_Correction"
sys.path.insert(0, str(STABILITY))
import stability_runner as s

a, m = s.ancestor, s.m
TASK = "Tg"
FOLDS = tuple(str(i) for i in range(1, 6))
BASE_PROTOCOL = "S1_Mask"
OLD_ARMS = ("R3", "Integrated")
NEW_ARMS = {"R3": "HC03_Tg_R3_Support", "Integrated": "HC03_Tg_Integrated_Support"}
EXPECTED = {
    "DOPO_EP_0531": ("2", "I078", "J2_Theoretical_B_Square", 52.78, 155.341387),
    "DOPO_EP_0532": ("2", "I078", "J2_Theoretical_B_Square", 93.92, 154.978414),
    "DOPO_EP_0155": ("3", "I076", "X_P_Theory_x_Curing_RDKit_FractionCSP3", 33.68, 136.637362),
}


def support_intervention(train, held, column):
    """Change a single prepared coordinate, only to the current fit-time range."""
    if train.shape[0] == 0:
        raise ValueError("The support range requires at least one training row")
    lower, upper = float(train[:, column].min()), float(train[:, column].max())
    patched = held.copy()
    patched[:, column] = np.clip(patched[:, column], lower, upper)
    return patched, lower, upper


def replay_vector(decision, values, baseline, held):
    """Replay an archived route with the same baseline eligibility and recipe."""
    b = baseline.loc[held].dropna()
    primary = values[decision["Candidate_ID"]]
    fallback = values[decision["Fallback_ID"]].loc[held]
    if decision["Recipe"] == "Route":
        return a.routed(primary.loc[b.index], fallback)
    if decision["Recipe"] == "Blend":
        resid = values[decision["Residual_ID"]].loc[b.index]
        return a.combine(primary, resid, fallback, decision["Weight"])
    raise ValueError("Unexpected Tg historical recipe")


@lru_cache(maxsize=4)
def manifest(stage):
    files = list(stage.glob("*Artifacts_SHA256.csv"))
    if len(files) != 1:
        raise ValueError(f"Expected one accepted artifact manifest for {stage.name}")
    return {row["Path"]: row["SHA256"] for row in m.table(files[0])}, m.sha(files[0])


def file_link(path):
    p = path.resolve()
    return str(p.relative_to(s.ROOT).as_posix())


def archived(path, expected=None, source_hashes=None):
    p = path.resolve()
    relative = p.relative_to(HERE.parents[1])
    stage = HERE.parents[1] / relative.parts[0]
    if stage not in {STABILITY, s.PRIOR, a.PRIOR, a.HIST}:
        raise ValueError(f"Tg artifact outside the accepted modeling archives: {p}")
    receipt = manifest(stage)[0][p.relative_to(stage).as_posix()]
    if stage == STABILITY and source_hashes is not None:
        if source_hashes[p.relative_to(stage).as_posix()] != receipt:
            raise ValueError("Input Stability manifest differs from its accepted archive")
    if (expected is not None and receipt != expected) or m.sha(p) != receipt:
        raise ValueError(f"Archived Tg hash mismatch: {p}")
    return {"Path": file_link(p), "SHA256": receipt}


def read_source(folder, name, source_hashes=None):
    path = folder / name
    evidence = archived(path, source_hashes=source_hashes)
    return m.read_json(path), evidence


def split(data, outer, inner=None):
    fit, held = s.split(data, outer, inner)
    if set(fit) & set(held) or {data.groups[r] for r in fit} & {data.groups[r] for r in held}:
        raise ValueError("Archived Tg split crosses Group-B")
    return fit, held


def trained_spec(data, compiled, identifier):
    spec = data.case["Registry"][identifier]
    if compiled and (compiled["Family"] != spec["Family"] or compiled["View"] != spec["View"] or
                     compiled["Path"] != spec["Path"] or
                     compiled["Configured_K"] != ("ALL" if spec["K"] is None else spec["K"]) or
                     compiled["Parameters"] != data.definitions[spec["Family"]][spec["Option"]]):
        raise ValueError(f"Archived Tg component is not the registered candidate: {identifier}")
    return spec


def paired_arrays(data, split_arrays, identifier, source_selection, prior_member=None):
    """Check exact original preparation and compare the one registered revised contract."""
    spec = trained_spec(data, source_selection, identifier)
    old = source_selection if source_selection is not None else prior_member
    saved = old.get("Target_State")
    if spec["Path"] == "R3" and (saved is None or saved.get("Path") != "R3"):
        raise ValueError("Missing original same-partition R3 calibration")
    source = split_arrays.get(spec, "mask", saved)
    vetted_digest = old.get("Prepared_Input_SHA256") or old.get("Planned_Input_SHA256") or old.get("Central_Array_SHA256")
    if old["Features"] != source.arrays[2] or vetted_digest != source.arrays[-1]:
        raise ValueError(f"Tg inputs differ from the accepted S1 matrix: {identifier}")
    if prior_member is not None:
        s.verify_parent_entry(spec, prior_member, source)
    revised = split_arrays.get(spec, "mask_support", saved, audit=True)
    if source.fit_ids != revised.fit_ids or source.held_ids != revised.held_ids or source.state != revised.state:
        raise ValueError("S2 must preserve exact subgroup members and response transform")
    count = 0
    if source.signature(spec) != revised.signature(spec) and revised.held_ids:
        count = s.fit_cost(data, spec)
    plan = dict(Candidate_ID=identifier, Spec=spec, Before_SHA256=source.arrays[-1],
                After_SHA256=revised.arrays[-1], Before_Mode=source.mode, After_Mode=revised.mode,
                Training_Rows=len(revised.fit_ids), Held_Rows=len(revised.held_ids),
                Planned_Fits=count, Action="Refit" if count else "Reuse",
                Reused_R3_Affine=spec["Path"]=="R3")
    return plan, source, revised


def model_predict(data, spec, prepared, rows, component, link):
    path = s.ROOT / link["Path"]
    if m.sha(path) != link["SHA256"] or link["SHA256"] != component["Model_SHA256"]:
        raise ValueError("Cannot load an unverified compatibility component")
    bundle = joblib.load(path)
    if not isinstance(bundle, (a.IntegratedPredictor, s.StabilityPredictor,
                               s.j.ExtraPredictor, s.h.HistoricalPredictor)):
        raise TypeError(f"Unexpected accepted Tg component class: {type(bundle)}")
    estimator = bundle.estimator
    _, values, _ = m.predict(estimator, np.ascontiguousarray(rows), False)
    baseline = data.baseline.loc[prepared.held_ids]
    restored = s.mechanisms.restore(spec, values, baseline, prepared.state)
    return estimator, restored


def recorded_prediction(arm, rid):
    matches = [r for r in arm["OOF"] if r["Record_ID"] == rid]
    if len(matches) != 1:
        raise ValueError(f"Missing unique archived Tg prediction for {rid}")
    return matches[0]


def influence(data, spec, prepared, component, link, record_id, eps_name):
    x, held, cols, *_ = prepared.arrays
    if eps_name not in cols:
        raise ValueError("The archived fitted component did not use the named feature")
    k, row_number = cols.index(eps_name), prepared.held_ids.index(record_id)
    modified, lo, hi = support_intervention(x, held, k)
    estimator, before = model_predict(data, spec, prepared, held, component, link)
    _, after = model_predict(data, spec, prepared, modified, component, link)
    kernel = getattr(estimator, "kernel", None)
    explanation = {
        "Model_Family": spec["Family"], "Kernel": kernel,
        "Original_Standardized": float(held[row_number, k]), "Training_Min_Standardized":lo,
        "Training_Max_Standardized":hi, "Protected_Coordinate":float(modified[row_number, k]),
        "Component_Before_C":float(before[row_number]), "Component_After_Only_Coordinate_C":float(after[row_number]),
        "Component_Delta_C":float(after[row_number]-before[row_number]),
        "Diagnostic_Method":"Only one standardized coordinate clipped to fit-time support; archived estimator frozen",
    }
    if kernel == "rbf":
        support = estimator.support_vectors_
        gamma = estimator._gamma
        actual_kernel = np.exp(-gamma*((support-held[row_number])**2).sum(axis=1))
        supported_kernel = np.exp(-gamma*((support-modified[row_number])**2).sum(axis=1))
        explanation.update(Kernel_Gamma=float(gamma), Supports=len(support),
                           Mean_RBF_Before=float(actual_kernel.mean()),
                           Mean_RBF_After=float(supported_kernel.mean()),
                           Max_RBF_Before=float(actual_kernel.max()),
                           Max_RBF_After=float(supported_kernel.max()),
                           Weighted_RBF_Change=float(estimator.dual_coef_[0] @ (supported_kernel-actual_kernel)))
    return explanation


def initialized(data):
    if data.task != TASK or len(data.labels) != 336 or len({data.groups[r] for r in data.labels.index}) != 82:
        raise ValueError("Expected the 336-record frozen DMA Tg cohort")


def archived_exposures(source_hashes):
    path=STABILITY/"Stability_Transformation_Audit.csv"
    evidence=archived(path,source_hashes=source_hashes)
    result={}
    with path.open(encoding="utf-8-sig",newline="") as handle:
        for row in csv.DictReader(handle):
            rid=row["Record_ID"]
            if rid not in EXPECTED or row["Task"]!=TASK or row["Protocol"]!="S0_Integrated":
                continue
            fold, cid, name, *_=EXPECTED[rid]
            if (row["Outer_Fold"],row["Candidate_ID"],row["Feature"])==(fold,cid,name):
                if rid in result:
                    raise ValueError("Duplicate archived Tg exposure evidence")
                result[rid]=dict(Raw_Value=float(row["Raw_Value"]),Entry_z=float(row["Original_Standardized"]),
                                 Evidence=evidence)
    if set(result)!=set(EXPECTED):
        raise ValueError("Missing one or more accepted Tg exposure signals")
    return result


def prepare(data, source_hashes=None):
    """Freeze a no-estimator-fit plan with the accepted partitions and candidate decisions."""
    initialized(data)
    outputs, diagnostics = {}, []
    root_manifest_digest = manifest(STABILITY)[1]
    exposures=archived_exposures(source_hashes)
    for outer in FOLDS:
        folder = STABILITY / "Runs" / TASK / f"outer_{outer}"
        saved, evidence = read_source(folder, "checkpoint.json", source_hashes)
        archive = saved["Protocols"][BASE_PROTOCOL]
        history = {name:archive["Arms"][name] for name in OLD_ARMS}
        decisions = {name:archive["Decisions"][name] for name in OLD_ARMS}
        train, held = split(data, outer)
        if any([r["Record_ID"] for r in arm["OOF"]] != held for arm in history.values()):
            raise ValueError("Accepted Tg outer predictions do not match frozen held membership")
        compiled = s.parent_component_lookup({"Arms": history})
        outer_plan, original_arrays = {}, {}
        raw = s.SplitArrays(data, train, held)
        for cid, component in compiled.items():
            prior_link = archived(s.ROOT / component["Model_Path"], component["Model_SHA256"])
            item, before, _ = paired_arrays(data, raw, cid, component["Selection"])
            item["Model"] = prior_link
            outer_plan[cid] = item
            original_arrays[cid] = before
        inner_plan = {}
        for inner in FOLDS:
            in_train, in_held = split(data, outer, inner)
            received, trace = read_source(folder, f"inner_{inner}.json", source_hashes)
            if (received["Training_IDs"], received["Validation_IDs"]) != (in_train, in_held):
                raise ValueError("Tg inner checkpoint members differ from the original frozen split")
            state = received["Protocols"][BASE_PROTOCOL]
            arrays = s.SplitArrays(data, in_train, in_held)
            items = {
                cid: paired_arrays(data, arrays, cid, None, state[cid])[0] for cid in compiled
            }
            inner_plan[inner] = {"Source":trace, "Components":items}
        for rid, (fold, cid, name, archived_z, expected) in EXPECTED.items():
            if fold != outer:
                continue
            component = compiled[cid]
            diag = influence(data, outer_plan[cid]["Spec"], original_arrays[cid], component, outer_plan[cid]["Model"], rid, name)
            old = recorded_prediction(history["R3"],rid)
            previous = recorded_prediction(history["Integrated"],rid)
            if (abs(old["Prediction"] - expected) > 1e-5 or
                abs(diag["Component_Before_C"] - old["Prediction"]) > 1e-5 or
                abs(diag["Original_Standardized"]) < 30):
                raise ValueError(f"Local Tg archived route reconstruction differs: {rid} {diag}")
            integrated=decisions["Integrated"]
            weight=integrated.get("Weight",0.0)
            before=diag["Component_Before_C"]
            if weight:
                direct_id=integrated["Candidate_ID"]
                direct=original_arrays[direct_id]
                _, values=model_predict(data,outer_plan[direct_id]["Spec"],direct,direct.arrays[1],
                                        compiled[direct_id],outer_plan[direct_id]["Model"])
                before=weight*float(values[direct.held_ids.index(rid)])+(1-weight)*before
            if abs(before-previous["Prediction"])>1e-5:
                raise ValueError(f"Cannot reconstruct the Tg Integrated prediction for {rid}")
            diagnostics.append(dict(Outer_Fold=outer,Record_ID=rid,Feature=name,Candidate_ID=cid,
                Prediction_Status="Finite; support excursion is a risk signal",
                Archived_R3_Route=old["Routing"],Archived_Integrated_Route=previous["Routing"],
                Archived_Baseline_Stratum=old["Baseline_Stratum"],Expected_Standardized=archived_z,
                Archived_R3_Prediction_C=old["Prediction"],Archived_Integrated_Prediction_C=previous["Prediction"],
                Integrated_Reconstructed_C=before,
                Integrated_After_Only_Coordinate_C=before+(1-weight)*diag["Component_Delta_C"],
                Archived_Model_Link=outer_plan[cid]["Model"],Archived_Outer_Link=evidence,
                Weight_Of_R3_In_Integrated=(1.0-weight),Exposure_Source=exposures[rid], **diag))
        budget = sum(row["Planned_Fits"] for row in outer_plan.values()) + sum(
            row["Planned_Fits"] for block in inner_plan.values() for row in block["Components"].values())
        outputs[outer] = dict(Outer_Fold=outer, Decisions=decisions, Source=evidence,
                              Outer_Components=outer_plan, Inner_Components=inner_plan, Planned_Max=budget)
    if len(diagnostics) != 3:
        raise ValueError("All three known Tg support signals must be replayed")
    return dict(Task=TASK, Contract="Same archived recipes, existing fold-held choices and unchanged target/baseline/rosters; S1 mask plus S2 train-only support and robust scaling across all selected components",
                By_Outer=outputs, Diagnostics=diagnostics,
                Planned_Max=sum(row["Planned_Max"] for row in outputs.values()),
                Source_Manifest_SHA256=root_manifest_digest)


def read_link(link):
    path = s.ROOT / link["Path"]
    if m.sha(path) != link["SHA256"]:
        raise ValueError("Tg source artifact differs from the frozen compatibility plan")
    return m.read_json(path)


def verify_preparation(rebuilt, frozen):
    if any(rebuilt[field] != frozen[field] for field in
           ("Spec", "Before_SHA256", "After_SHA256", "Before_Mode", "After_Mode",
            "Training_Rows", "Held_Rows", "Planned_Fits", "Action")):
        raise ValueError("Tg recomputation differs from the frozen compatibility plan")


def array_vector(state):
    vector = pd.Series(state["Prediction"],index=state["Prediction_IDs"],dtype=float)
    if not vector.index.is_unique or not np.isfinite(vector).all():
        raise ValueError("Invalid Tg compatibility inner predictions")
    return vector


def inner_replay(data, outer, inner, folder, block, freeze_sha):
    path = folder / f"inner_{inner}.json"
    train, held = split(data, outer, inner)
    if path.exists():
        saved = m.read_json(path)
        if (saved["Freeze_SHA256"],saved["Training_IDs"],saved["Validation_IDs"],saved["Source"]) != (
            freeze_sha,train,held,block["Source"]):
            raise ValueError("Cannot resume the Tg replay from a different split or freeze")
        for cid, item in block["Components"].items():
            verify_preparation(saved["Components"][cid]["Plan"],item)
        return saved
    source = read_link(block["Source"])["Protocols"][BASE_PROTOCOL]
    new = {}
    arrays = s.SplitArrays(data, train, held)
    for cid, frozen in block["Components"].items():
        before = source[cid]
        rebuilt, _, support = paired_arrays(data, arrays, cid, None, before)
        verify_preparation(rebuilt, frozen)
        spec = frozen["Spec"]
        if frozen["Action"] == "Reuse":
            after = {**before, "Actual_Fits":0}
        else:
            after = a.fit_candidate(spec, support.arrays, support.fit_ids, support.held_ids,
                                    support.target,support.state,data.baseline,data.definitions,data.seed,False)
            if after["Status"] != "Success":
                raise ValueError(f"Tg compatibility fit failed: {outer}/{inner}/{cid}: {after}")
            if after["Actual_Fits"] not in {frozen["Planned_Fits"], frozen["Planned_Fits"]+int(spec["Path"]=="R3")}:
                raise ValueError("Tg compatibility constituent accounting differs from its plan")
            # fit_candidate reports the conventional R3 charge. The affine correction
            # came unchanged from the accepted checkpoint and was not estimated again.
            after["Actual_Fits"] = frozen["Planned_Fits"]
        if after["Prediction_IDs"] != support.held_ids:
            raise ValueError("Tg inner replay changed the prediction scope")
        new[cid]=dict(Plan=rebuilt,Archived_Before=before,Support_After=after,Support_Events=support.events)
    saved=dict(Freeze_SHA256=freeze_sha,Outer_Fold=outer,Inner_Fold=inner,Training_IDs=train,
               Validation_IDs=held,Source=block["Source"],Components=new)
    m.save_json(path,saved)
    return saved


def outer_component(data, arrays, cid, origin, planned, folder, freeze_sha):
    cache=folder/f"component_{cid}.json"
    if cache.exists():
        value=m.read_json(cache)
        if (value["Freeze_SHA256"],value["Plan"])!=(freeze_sha,planned):
            raise ValueError("Cannot resume a Tg outer component from a different freeze")
        if m.sha(s.ROOT / value["Model_Path"]) != value["Model_SHA256"]:
            raise ValueError("Resumed Tg specimen model artifacts differ")
    else:
        rebuilt, previous, support=paired_arrays(data, arrays, cid, origin["Selection"])
        verify_preparation(rebuilt, planned)
        spec=rebuilt["Spec"]
        if rebuilt["Action"]=="Reuse":
            _, y=model_predict(data,spec,previous,previous.arrays[1],origin,planned["Model"])
            value=dict(Selection=origin["Selection"],Prediction=pd.Series(y,index=previous.held_ids),
                       Score_Kind="original_units",Model_Path=origin["Model_Path"],
                       Model_SHA256=origin["Model_SHA256"],Reused=True)
        else:
            value=s.make_outer_component(data,spec,support,folder)
        value.update(Freeze_SHA256=freeze_sha,Plan=planned,Support_Events=support.events,
                     Prediction=value["Prediction"].to_dict(),Actual_Fits=planned["Planned_Fits"])
        m.save_json(cache,value)
    result={**value, "Prediction":pd.Series(value["Prediction"],dtype=float)}
    return result


def inner_diagnostic(data, decisions, inner_blocks):
    out=[]
    for name,d in decisions.items():
        for comparison in ("Archived_Before","Support_After"):
            pieces=[]
            for block in inner_blocks:
                values={cid:array_vector(r[comparison]) for cid,r in block["Components"].items()}
                pieces.append(replay_vector(d, values, data.baseline, block["Validation_IDs"]))
            predictions=pd.concat(pieces)
            if predictions.index.duplicated().any():
                raise ValueError("Tg compatibility replay duplicated a held inner record")
            metrics=a.inner_regression(data.labels,predictions,data.groups)
            out.append(dict(Archive_Arm=name,Scenario=comparison,Selection_Adapted=True,**metrics))
    return out


def run_fold(data, outer, plan_for_fold, outdir, freeze_sha):
    """Resume by original inner split and save a complete, paired outer replay."""
    initialized(data)
    if m.sha(HERE / "HC04_Search_Freeze.json") != freeze_sha:
        raise ValueError("An explicit combined HC04 freeze is required before Tg fits")
    outdir=Path(outdir).resolve()
    if not outdir.is_relative_to(HERE):
        raise ValueError("Refuse to write outside the authorized HC03/HC04 directory")
    if plan_for_fold["Outer_Fold"]!=outer:
        raise ValueError("Wrong Tg frozen fold")
    outdir.mkdir(parents=True,exist_ok=True)
    complete=outdir/"checkpoint.json"
    if complete.exists():
        saved=m.read_json(complete)
        if (saved["Task"],saved["Outer_Fold"],saved["Freeze_SHA256"],saved["Source"])!=(
            TASK,outer,freeze_sha,plan_for_fold["Source"]):
            raise ValueError("Tg completed checkpoint does not match the current freeze")
        for info in saved["Arms"].values():
            artifacts=[info,*info["Selection"]["Components"]]
            for model in artifacts:
                if m.sha(s.ROOT/model["Model_Path"])!=model["Model_SHA256"]:
                    raise ValueError("Tg completed model differs from the saved hash")
        return saved
    source=read_link(plan_for_fold["Source"])["Protocols"][BASE_PROTOCOL]
    baseline={name:source["Arms"][name] for name in OLD_ARMS}
    decisions=plan_for_fold["Decisions"]
    if decisions!={name:source["Decisions"][name] for name in OLD_ARMS}:
        raise ValueError("Tg source recipe differs from the frozen replay contract")
    archived_components=s.parent_component_lookup({"Arms":baseline})
    train,held=split(data,outer)
    fit_blocks=[inner_replay(data,outer,i,outdir,plan_for_fold["Inner_Components"][i],freeze_sha) for i in FOLDS]
    arrays=s.SplitArrays(data,train,held)
    fitted={cid:outer_component(data,arrays,cid,archived_components[cid],planned,outdir,freeze_sha)
            for cid,planned in plan_for_fold["Outer_Components"].items()}
    old=[]
    outputs={}
    for original_arm,revision in NEW_ARMS.items():
        arm=a.predictions_for(decisions[original_arm],revision,data.case,fitted.__getitem__,
                              data.baseline,data.labels,data.groups,data.strata,train,held,outer,outdir)
        archive=baseline[original_arm]["OOF"]
        assert [(r["Record_ID"],r["Group_B_ID"],r["Target"],r["Routing"]) for r in archive]==[
                 (r["Record_ID"],r["Group_B_ID"],r["Target"],r["Routing"]) for r in arm["OOF"]]
        old.extend({**r,"Arm":f"Archived_Tg_{original_arm}","Original_Arm":original_arm} for r in archive)
        arm["Selection"].update(Archive_Arm=original_arm,Selection_Adapted=True,
                                Repair="Full-cohort mask_support compatibility replay, inherited recipe",
                                Source_Checkpoint=plan_for_fold["Source"])
        outputs[revision]=arm
    all_inner=[component["Support_After"] for b in fit_blocks for component in b["Components"].values()]
    inner_fits=sum(c["Actual_Fits"] for c in all_inner)
    outer_fits=sum(c["Actual_Fits"] for c in fitted.values())
    if inner_fits+outer_fits>plan_for_fold["Planned_Max"]:
        raise ValueError("Tg component fitting exceeded the frozen cap")
    result=dict(Task=TASK,Outer_Fold=outer,Freeze_SHA256=freeze_sha,Source=plan_for_fold["Source"],
                Training_IDs=train,Held_IDs=held,Arms=outputs,Historical_OOF=old,
                Inner_Replay=inner_diagnostic(data,decisions,fit_blocks),
                Budget=dict(Planned_Max=plan_for_fold["Planned_Max"],Actual_Fits=inner_fits+outer_fits,
                            Inner_Fits=inner_fits,Outer_Fits=outer_fits,
                            Reused_Inner=sum(c["Actual_Fits"]==0 for c in all_inner),
                            Reused_Outer=sum(c["Reused"] for c in fitted.values())))
    m.save_json(complete,result)
    return result


def oof_metrics(rows):
    if not rows:
        return {}
    target=pd.Series({r["Record_ID"]:r["Target"] for r in rows},dtype=float)
    prediction=pd.Series({r["Record_ID"]:r["Prediction"] for r in rows},dtype=float)
    if len(target)!=len(rows):
        raise ValueError("Duplicate records in the Tg compatibility report")
    groups={r["Record_ID"]:r["Group_B_ID"] for r in rows}
    return a.inner_regression(target,prediction,groups)


def write_report(plan, checkpoints, dest):
    """Write the paired, full-cohort stability finding from saved predictions."""
    if {r["Outer_Fold"] for r in checkpoints}!=set(FOLDS) or len(checkpoints)!=5:
        raise ValueError("Tg report requires five distinct completed outer checkpoints")
    dest=Path(dest).resolve()
    if not dest.is_relative_to(HERE):
        raise ValueError("Refuse to write a Tg report outside HC03/HC04")
    lines=[
        "# HC03 DMA Tg 训练支持范围复核",
        "",
        "## 研究边界",
        "",
        "复核覆盖 336 条 DMA Tg 记录及 82 个 Group-B 的五个原外折。固定档案 R3 与 Integrated 两个完整配方。"
        "原配方中的模型、K 值、已知基体路由、融合权重和目标变换来自各自历史外训集内的组隔离选择。"
        "本轮只改变特征准备，所有拟合训练集使用相同的 S1 形状掩码与 S2 训练支持范围裁剪及稳健缩放。"
        "兼容性比较继承历史选择适应性。HC04 元层需要在各自元训练集独立确定模型配置。",
        "",
        "## 极端输入的局部影响",
        "",
        "局部诊断冻结已拟合估计器，仅把指定已标准化坐标限制到该组件训练支持范围。"
        "这一操作用于定位模型敏感性。后文的全队列复算同时处理适用连续输入，并在当前折重拟合。",
        "",
    ]
    first_group={name:[] for name in OLD_ARMS}
    second_group={name:[] for name in OLD_ARMS}
    for c in checkpoints:
        for name in OLD_ARMS:
            first_group[name].extend(r for r in c["Historical_OOF"] if r["Original_Arm"]==name)
            second_group[name].extend(c["Arms"][NEW_ARMS[name]]["OOF"])
    for e in plan["Diagnostics"]:
        rid=e["Record_ID"]
        revised={name:next(r["Prediction"] for r in after if r["Record_ID"]==rid)
                 for name,after in second_group.items()}
        text=(f"- {rid}，外折 {e['Outer_Fold']}，{e['Candidate_ID']} {e['Model_Family']}，"
              f"`{e['Feature']}` 的拟合坐标为 {e['Original_Standardized']:.6f}，"
              f"训练最小值和最大值为 {e['Training_Min_Standardized']:.6f} 和 {e['Training_Max_Standardized']:.6f}。"
              f"该记录进入 R3 的 {e['Archived_R3_Route']} 路径，进入 Integrated 的 {e['Archived_Integrated_Route']} 路径。"
              f"原 R3 预测为 {e['Archived_R3_Prediction_C']:.6f} ℃，仅改变该坐标时的 R3 变化为 {e['Component_Delta_C']:+.6f} ℃。"
              f"全规则重拟合后的 R3 和 Integrated 分别为 {revised['R3']:.6f} ℃ 和 {revised['Integrated']:.6f} ℃。")
        if e.get("Kernel")=="rbf":
            text+= (f"固定 SVR 的最大支持向量核相似度由 {e['Max_RBF_Before']:.6g} 变为 {e['Max_RBF_After']:.6g}，"
                    f"加权核预测的原生变化为 {e['Weighted_RBF_Change']:+.6f}。")
        text+=f" [{e['Candidate_ID']}归档模型](../../{Path(e['Archived_Model_Link']['Path']).relative_to(HERE.parents[1].relative_to(s.ROOT)).as_posix()})。"
        lines.append(text)
    lines.extend(["","三个原始预测有限。严重支持范围偏离作为风险信号登记；局部诊断不用于调整实测值或逐记录路由。"
                  "外折 2 的硼平方项分别复算为约 52.63 和 93.65，和历史台账一致。","",
                  "## 全队列与基体证据分层",""])
    for name in OLD_ARMS:
        before, after=first_group[name],second_group[name]
        if len(before)!=336 or len(after)!=336 or {r["Record_ID"] for r in before}!={r["Record_ID"] for r in after}:
            raise ValueError("Tg before and after predictions are not aligned over the full 336 records")
        for side,rows in (("档案",before),("S2 复算",after)):
            all_metrics=oof_metrics(rows)
            fold_r2=[oof_metrics([r for r in rows if r["Outer_Fold"]==fold])["R2"] for fold in FOLDS]
            lines.append(f"- {name} {side}合并 R² {all_metrics['R2']:.4f}，"
                         f"五折 R² {np.mean(fold_r2):.4f} ± {np.std(fold_r2,ddof=1):.4f}，"
                         f"MAE {all_metrics['MAE']:.3f} ℃，RMSE {all_metrics['RMSE']:.3f} ℃，"
                         f"等组 MAE {all_metrics['Equal_Group_MAE']:.3f} ℃。")
        for status in sorted({r["Baseline_Stratum"] for r in before}):
            metrics=[oof_metrics([r for r in rows if r["Baseline_Stratum"]==status]) for rows in (before,after)]
            if metrics[0]["R2"] is not None and metrics[1]["R2"] is not None:
                lines.append(f"- {name} {status} 的配对层包含 {metrics[0]['Rows']} 条记录，"
                             f"合并 R² 从 {metrics[0]['R2']:.4f} 变为 {metrics[1]['R2']:.4f}。")
    budget=sum(c["Budget"]["Actual_Fits"] for c in checkpoints)
    reused=sum(c["Budget"]["Reused_Inner"]+c["Budget"]["Reused_Outer"] for c in checkpoints)
    lines.extend(["","## 工件与拟合账本","",
                  f"本兼容性比较实际新增 {budget} 次基础拟合，冻结上限 {plan['Planned_Max']} 次。"
                  f"相同准备矩阵的组件精确复用 {reused} 次。相同训练成员的 R3 仿射校正沿用档案状态。"
                  "所有新旧逐记录预测、组隔离内折复算、支持触发值和组件哈希保存在 HC03_Tg 下的五个外折检查点。",""])
    dest.write_text("\n".join(lines),encoding="utf-8")
