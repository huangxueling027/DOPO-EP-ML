"""Group-isolated, bounded integration of archived PHRR/THR/TS component recipes."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
RESULTS=OUT.parent
FOCUSED=RESULTS/"V6_PHRR_THR_TS_Focused_Optimization"
sys.path.insert(0,str(FOCUSED))
import focused_runner as f

ROOT=f.ROOT
MI=f.MI
HC=f.HC
WEIGHTS=(0.,.25,.5,.75,1.)
ORDER=("THR","TS_MPa","PHRR")
ROUTE_SCOPE={"THR":"Neat","PHRR":"Measured_Conditional","TS_MPa":"Measured_Conditional"}
BASE={"PHRR":"A_MI03_Control","THR":"A_MI03_Material","TS_MPa":"A_HC04_Stable_Residual_R1"}
ALT={"PHRR":"A_Stability_R2","THR":"A_MI03_Control","TS_MPa":"A_MI03_Control"}
SPLICE={"PHRR":"A_Stability_R2","THR":"B_Neat_Fallback","TS_MPa":"C_Known_Additive"}
CAP=600
LOGS={}


def read(path,**kwargs):
    return f.read(path,**kwargs)


def sha(path):
    return f.sha(path)


def reference(path):
    return f.rel(path)


def load(path):
    return f.load(path)


def dump(path,record):
    f.save_json(path,record)


def save(name,rows):
    path=OUT/name
    temp=path.with_suffix(".tmp")
    table=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    table.to_csv(temp,index=False,encoding="utf-8-sig")
    temp.replace(path)


def require_members(groups,train,held,actual_train,actual_held):
    if (list(train)!=list(actual_train) or list(held)!=list(actual_held)
            or len(set(train))!=len(train) or len(set(held))!=len(held)):
        raise ValueError("Checkpoint members differ from the frozen split")
    if set(groups.loc[train]).intersection(groups.loc[held]):
        raise ValueError("Group-B overlap")


def replace_route(control,donor,scope,weight):
    if (not control.index.is_unique or not donor.index.is_unique or
            len(set(scope))!=len(scope) or set(donor.index)!=set(scope) or not set(scope).issubset(control.index)):
        raise ValueError("Donor alignment differs from registered route membership")
    if not 0.<=weight<=1. or not np.isfinite(donor).all() or not np.isfinite(control).all():
        raise ValueError("Prediction/weight contract violation")
    answer=control.copy()
    answer.loc[scope]=(1.-weight)*control.loc[scope]+weight*donor.loc[scope]
    return answer


def inner_error(y, pred):
    assert len(pred)>0 and pred.index.is_unique and set(pred.index).issubset(y.index)
    observed=y.loc[pred.index]
    error=observed-pred
    sse=float(np.square(error).sum())
    sst=float(np.square(observed-observed.mean()).sum())
    return dict(R2=1-sse/sst if sst else None,SSE=sse,MAE=float(abs(error).mean()),Rows=len(error))


def select_weight(anchor, donor, y):
    if set(anchor.index)!=set(donor.index):
        raise ValueError("Fusion candidates must have identical eligible rows")
    local={w:inner_error(y,replace_route(anchor,donor,list(anchor.index),w)) for w in WEIGHTS}
    best=min(WEIGHTS,key=lambda w:(local[w]["SSE"],w))
    return best,local


def check_budget(plan):
    total=sum(plan.values())
    if total>CAP or any(n<0 for n in plan.values()):
        raise ValueError("Cumulative fitting limit exceeded")
    return total


class CounterLedger:
    def __init__(self,path,fingerprint,upper):
        self.path,self.fingerprint,self.upper=path,fingerprint,upper
        payload=load(path) if path.is_file() else dict(Freeze=fingerprint,Receipts=[])
        assert payload["Freeze"]==fingerprint
        self.receipts=payload["Receipts"]
        self.phase=""

    def charge(self,kind):
        if len(self.receipts)>=self.upper:
            raise RuntimeError("Frozen per-task limit reached")
        if kind not in {"Estimator","Preprocess","Affine"}:
            raise ValueError(f"Unspecified fit kind {kind}")
        self.receipts.append(dict(Phase=self.phase,Kind=kind))
        dump(self.path,dict(Freeze=self.fingerprint,Receipts=self.receipts))

    def count(self,phase,branch,candidate,kind="Estimator"):
        self.charge(kind)


def scope_ids(data,ids):
    labels=data.meta
    mask=labels.Role.eq("Neat") if data.task=="THR" else (labels.Role.eq("Modified")&labels.Baseline.notna())
    return f.subset(ids,mask)


def source_manifest(directory,manifest):
    return {(directory/Path(row.Path)).resolve():row.SHA256 for row in read(directory/manifest).itertuples(index=False)}


def checked(path,collection):
    resolved=path.resolve()
    fingerprint=sha(resolved)
    if collection[resolved]!=fingerprint:
        raise ValueError(f"Accepted archive changed: {resolved}")
    return fingerprint


def original_archives():
    return {
        "MI":source_manifest(MI,"MI_Updated_Artifacts_SHA256.csv"),
        "Focused":source_manifest(FOCUSED,"Focused_Artifacts_SHA256.csv"),
        "HC04":source_manifest(HC,"HC04_Artifacts_SHA256.csv"),
    }


def predictor_receipt(entry,digests):
    path=ROOT/entry["Model_Path"]
    fingerprint=checked(path,digests)
    assert fingerprint==entry["Model_SHA256"]
    return dict(Model_Path=reference(path),Model_SHA256=fingerprint)


def component_contract(entry):
    keys=("Family","View","Configured_K","Effective_K","Parameters","Features","Selected_Features",
          "Selected_New_Columns","Training_Rows","Training_Count","Training_Groups","Stability_Mode",
          "Target_Transform","Target_State","Weighting","Input_Dimensions","Held_Support_Events")
    return {key:entry[key] for key in keys if key in entry}


def mi_candidate(task):
    return dict(ID="MI03_B_Neat_Reference" if task=="THR" else "MI03_A_Known_Reference",
                Side="Anchor",Stage="MI",MI_Arm="B" if task=="THR" else "A",
                Config="Legally fixed MI recipe; no inner selection; S1 and S2 protected.")


def mi_vector(data,candidate,o,i,train,held,maps):
    arm=candidate["MI_Arm"]
    reference_path=MI/"MI03_Search_Freeze.json"
    freeze_hash=checked(reference_path,maps["MI"])
    accepted=load(reference_path)
    path=MI/"Runs"/data.task/f"outer_{o}"/(f"inner_{o}_{i}.json" if i is not None else f"outer_{o}.json")
    checksum=checked(path,maps["MI"])
    receipt=load(path)
    assert receipt["Freeze_SHA256"]==freeze_hash
    require_members(data.g,train,held,receipt["Train"],receipt["Held"])
    chosen="Fallback" if data.task=="THR" else "R2"
    part=receipt["Components"][arm][chosen]
    contract=next(p for p in accepted["Tasks"][data.task]["Recipes"] if p["Path"]==chosen)
    assert part["Candidate_ID"]==contract["ID"] and part["Parameters"]==contract["Parameters"]
    assert part["View"]==contract["View"] and part["Stability_Mode"] in {"mask_support","support"}
    actual_train=train if chosen=="Fallback" else scope_ids(data,train)
    val_scope=scope_ids(data,held)
    assert part["Training_Rows"]==len(actual_train)
    assert part["Training_Groups"]==data.g.loc[actual_train].nunique()
    actual=pd.Series(receipt["Predictions"][arm],index=held,dtype=float).loc[val_scope]
    details=dict(Source_Path=reference(path),Source_SHA256=checksum,Scope=chosen,Decision="Reuse_Fixed_Exact",
                 Training_IDs=actual_train,Prediction_IDs=val_scope,Contract=component_contract(part),
                 Selection_Level="Protocol fixed before inner fitting")
    if i is None:
        full_control={}
        for route_id,entry in receipt["Components"][arm].items():
            local=predictor_receipt(entry,maps["MI"])
            full_control[route_id]=local|component_contract(entry)
            if route_id==chosen:
                details.update(local)
        details["Control_Components"]=full_control
    return actual,details


def focused_options(task,maps):
    source=FOCUSED/"F04_Search_Freeze.json"
    checked(source,maps["Focused"])
    block=load(source)["Tasks"][task]["Menu"]
    if task=="THR":
        return [dict(ID="Focused_"+spec["ID"],Stage="Focused",Side="Donor",
                     Branch="Base",Recipe=spec) for spec in block["Base"]]
    return [dict(ID="Focused_"+spec["ID"],Stage="Focused",Side="Donor",
                 Branch="Known_additive",Recipe=spec) for spec in block["Conditional"]["additive"]]


def focused_vector(data,candidate,o,i,train,held,maps,folder=None,ledger=None):
    fixed=FOCUSED/"F04_Search_Freeze.json"
    path=FOCUSED/"Runs"/data.task/f"outer_{o}"/(f"inner_{i}.json" if i is not None else "final.json")
    old=load(path)
    checksum=checked(path,maps["Focused"])
    assert old["Freeze"]==checked(fixed,maps["Focused"])
    require_members(data.g,train,held,old["Train"],old["Held"])
    branch,spec=candidate["Branch"],candidate["Recipe"]
    key=branch+"__"+spec["ID"]
    fit_ids=scope_ids(data,train)
    held_ids=scope_ids(data,held)
    if key in old["Components"]:
        entry=old["Components"][key]
        assert entry["Candidate"]==spec["ID"] and entry["Parameters"]==spec["Parameters"]
        assert entry["View"]==spec["View"] and entry["Configured_K"]==spec["K"]
        assert entry["Training_Count"]==len(fit_ids) and entry["Training_Groups"]==data.g.loc[fit_ids].nunique()
        result=pd.Series(old["Predictions"][key],dtype=float)
        if branch=="Base":
            assert set(result.index)==set(held)
        else:
            assert set(result.index)==set(held_ids)
        details=dict(Source_Path=reference(path),Source_SHA256=checksum,Decision="Reuse_Fixed_Exact",
                     Contract=component_contract(entry))
        if i is None:
            details.update(predictor_receipt(entry,maps["Focused"]))
    else:
        if i is not None or folder is None or ledger is None:
            raise ValueError(f"No fixed declared inner prediction {data.task}/{key}/{o}/{i}")
        ledger.charge("Preprocess")
        trial=f.Trial(data,train,held,f"CCI_{data.task}_Outer{o}",folder,ledger,outer=True)
        if branch=="Base":
            result=trial.estimate(spec,branch,fit_ids,held_ids)
        else:
            response,state=f.effect_target(data.y.loc[fit_ids],data.meta.loc[fit_ids,"Baseline"],"additive")
            raw=trial.estimate(spec,branch,fit_ids,held_ids,target=response,state=state)
            result=pd.Series(f.effect_prediction(raw,data.meta.loc[held_ids,"Baseline"],state),index=held_ids)
        entry=trial.details[key]
        details=dict(Source_Path=reference(path),Source_SHA256=checksum,Decision="Exact_Frozen_Recipe_Refitted",
                     Contract=component_contract(entry),Model_Path=entry["Model_Path"],Model_SHA256=entry["Model_SHA256"])
    assert set(held_ids).issubset(result.index)
    details.update(Training_IDs=fit_ids,Prediction_IDs=held_ids,
                   Selection_Level="Fixed candidate on the original scoped training split",
                   Scope=branch)
    return result.loc[held_ids],details


def menus(maps):
    import cci_phrr
    import cci_ts

    tasks={
        "THR":[mi_candidate("THR"),*focused_options("THR",maps)],
        "TS_MPa":[*(dict(x,Stage="HC04",Side="Anchor") for x in cci_ts.specs()),*focused_options("TS_MPa",maps)],
        "PHRR":[mi_candidate("PHRR"),*(dict(x,Stage="Stability_Protected",Side="Donor") for x in cci_phrr.specs())],
    }
    for opts in tasks.values():
        assert {r["Side"] for r in opts}=={"Anchor","Donor"}
        assert len({r["ID"] for r in opts})==len(opts)
    return tasks


def fixed_archive(data,c,o,i,train,held,maps,folder=None,ledger=None):
    stage=c["Stage"]
    if stage=="MI":
        return mi_vector(data,c,o,i,train,held,maps)
    if stage=="Focused":
        return focused_vector(data,c,o,i,train,held,maps,folder,ledger)
    if stage=="HC04":
        import cci_ts as adapter
    elif stage=="Stability_Protected":
        import cci_phrr as adapter
    else:
        raise ValueError(f"Unregistered source {stage}")
    if i is not None:
        return adapter.inner(data,c,o,i,train,held,folder,None if ledger is None else ledger.charge)
    return adapter.outer(data,c,o,train,held,folder,ledger.charge)


def donor_bound(tasks):
    import cci_phrr
    import cci_ts
    sources={
        "THR":dict(Archived_Inner=150,New_Inner=0,New_Outer_At_Most=5,Full_Fit_Units=10),
        "TS_MPa":dict(Archived_Inner=100,New_Inner=0,New_Outer_At_Most=10,Full_Fit_Units=20),
        "PHRR":dict(Archived_Inner=25,New_Inner=25,New_Outer_At_Most=5,Full_Fit_Units=60),
    }
    assert sum(s["Archived_Inner"]+s["New_Inner"] for s in sources.values())==sum(len(v)*25 for v in tasks.values())
    return sources,dict(cci_phrr.bound_files())|dict(cci_ts.bound_files())


def dmt_decision():
    accepted=FOCUSED/"F03_DMT_THR_Evidence_Resolution.md"
    body=[
        "# CCI DMT 历史提取值科研决定","",
        "DOI 10.1016/j.polymdegradstab.2016.07.013，涉及 DOPO_EP_0230 至 DOPO_EP_0235。","",
        "本轮用户接受原始历史提取值作为当前建模依据。保留六个 THR 目标 80、58、54、53、52、50 MJ/m²"
        "及五个 ΔTHR 目标 −22、−26、−27、−28、−30 MJ/m²。任务资格、基体资格、样本及分折沿用冻结版本。","",
        "原文 490 s 的 27.4% 降幅与历史提取值隐含的 37.5% 差异继续保留。"
        "差异尚无独立证据解释。依据人工裁决，此事项由阻塞改为 **用户接受历史取值，保留证据差异**。"
        "本轮沿用既有复核结果和冻结标签。","",
        f"既有证据 {reference(accepted)}，SHA-256 {sha(accepted)}。","",
        "裁决依据为本轮用户授权第 9 节。原证据报告和既有运行仍保留当时的待审标记。",
    ]
    (OUT/"CCI_DMT_Research_Decision.md").write_text("\n".join(body)+"\n",encoding="utf-8")


def validate_route_members(data,train,held,predicted,details):
    target_ids=scope_ids(data,held)
    if len(predicted)!=len(target_ids) or not predicted.index.is_unique or set(predicted.index)!=set(target_ids):
        raise ValueError(f"Unexpected predictions for {data.task} route")
    assert np.isfinite(predicted).all()
    use=details.get("Training_IDs",details.get("Training_Record_IDs"))
    if use is not None:
        assert set(use).issubset(train)
        assert set(data.g.loc[use]).isdisjoint(data.g.loc[target_ids])
    return predicted.loc[target_ids]


def freeze():
    import cci_phrr
    maps=original_archives()
    data=f.sources()
    bound=f.bind_inputs()
    options=menus(maps)
    limits,donors=donor_bound(options)
    bound.update(donors)
    for name,expected in donors.items():
        assert sha(ROOT/name)==expected,name
    for name in ("cci_runner.py","cci_phrr.py","cci_ts.py"):
        bound[reference(OUT/name)]=sha(OUT/name)
    for directory,key,paths in (
        (MI,"MI",("MI03_Search_Freeze.json","MI04_12_Task_Comparison.csv")),
        (FOCUSED,"Focused",("F04_Search_Freeze.json","F04_OOF.csv","F05_12_Task_Updated_Comparison.csv",
                           "F03_DMT_THR_Evidence_Resolution.md","focused_runner.py")),
        (HC,"HC04",("HC04_Search_Freeze.json","HC04_OOF.csv")),
    ):
        for filename in paths:
            path=directory/filename
            bound[reference(path)]=checked(path,maps[key])
    registry=[]
    compatibility=[]
    for t in ORDER:
        d=data[t]
        for c in options[t]:
            stage=c["Stage"]
            tag="B" if stage=="Stability_Protected" else "A"
            recipes=c.get("Recipe",c.get("Spec",c.get("Config",c)))
            registry.append(dict(Task=t,Component_ID=c["ID"],Stage=stage,Selection_Bank=c["Side"],
                                 Compatibility_Class=tag,Prediction_Route=ROUTE_SCOPE[t],
                                 Implementation=json.dumps(recipes,ensure_ascii=False),
                                 Input_Contract="Measured comparator required" if t!="THR" else "Neat, no measured comparator",
                                 Historical_Control=BASE[t],Use="Candidate in fixed-config group-isolated comparison"))
            for o in range(1,6):
                for i in range(1,6):
                    tr,va=f.split_partition(d,o,i)
                    expected=scope_ids(d,va)
                    assert expected and scope_ids(d,tr)
                    if stage=="Stability_Protected":
                        ft,va_actual,proof=cci_phrr.audit(d,c,o,i,tr,va)
                        assert set(va_actual)==set(expected) and set(ft).issubset(tr)
                        continue
                    vector,info=fixed_archive(d,c,o,i,tr,va,maps)
                    validate_route_members(d,tr,va,vector,info)
                    location=info.get("Source_Path",info.get("Checkpoint_Path",""))
                    checksum=info.get("Source_SHA256",info.get("Checkpoint_SHA256",""))
                    if location and checksum:
                        bound[location]=checksum
            compatibility.append(dict(Task=t,Component_ID=c["ID"],Compatibility_Class=tag,
                                      Selection_Level="Fixed candidate within original inner splits",
                                      Input_Route=ROUTE_SCOPE[t],Expected_Inner_Splits=25,
                                      Actual_Feature_Contract=("Use current train-support replay of historical fixed I061"
                                          if tag=="B" else "Exact saved fold-local mask, feature columns, and transform"),
                                      Reason="Prior mask-only predictions require latest support transform" if tag=="B" else
                                      "Found exact fixed candidate predictions and checked original train/validation membership",
                                      Outer_Refit="Exact selected saved model first; one legal refit only when unavailable"))
        for o in range(1,6):
            tr,va=f.split_partition(d,o)
            assert scope_ids(d,va)
            assert set(d.g.loc[tr]).isdisjoint(d.g.loc[va])
        registry.append(dict(Task=t,Component_ID=BASE[t],Stage="Accepted_Focused_Historical_Controls",Selection_Bank="",
                             Compatibility_Class="A",Prediction_Route="Whole incumbent protocol",Input_Contract="Archival control",
                             Use="Reuse full outer protocol as control and preserve predictions outside selected route"))
        compatibility.extend([
            dict(Task=t,Component_ID="Adaptive_Winner_As_Inner_Fixed",Compatibility_Class="C",Selection_Level="Adaptive",
                 Reason="A historical winner selected from these validations cannot supply its own independent inner predictions"),
            dict(Task=t,Component_ID="Diagnostic_Outer_Splice",Compatibility_Class="C",Selection_Level="Observed outer history",
                 Reason="Only a retrospective reference. Not an available choice in nested selection or promotion."),
            dict(Task=t,Component_ID="Whole_Model_Mixed_Scenario_Fusion",Compatibility_Class="C",
                 Reason="Baseline-dependent and baseline-free predictions can only combine on compatible declared routes."),
        ])
    check_budget({t:v["Full_Fit_Units"] for t,v in limits.items()})
    freeze=dict(Version="CCI_V6_1",Status="Frozen_Before_Added_Training",Seed=f.SEED,Cap=CAP,
                Authorized_Ceiling=CAP,Planned_Upper_Bound=sum(v["Full_Fit_Units"] for v in limits.values()),
                Tasks={t:dict(Route=ROUTE_SCOPE[t],Candidates=options[t],Budget=limits[t],Control=BASE[t],
                              Fixed_Outer_Splice=SPLICE[t]) for t in ORDER},
                Source_SHA256=bound,Weight_Grid=list(WEIGHTS),
                Selection="For every outer train, select the best fixed recipe from each side by pooled original-unit SSE on matched route IDs of the five accepted inner validations. Compare the two winners for routed B. C uses equal weight or a frozen nonnegative grid minimizing the same inner SSE. Stable CSV order resolves ties. Never use an outer label. Scores are internal selection scores.",
                Fit_Accounting="Count each newly fitted preprocessing pipeline and estimator separately; shared or reused fits cost zero. Before choosing any outer route bind all inputs and freeze the menus.",
                Route="For each task start from the verified full incumbent outer protocol. Update only prediction-time legal known-baseline rows for PHRR/TS and only Neat EP for THR. Reuse incumbent on every unaffected row. No_Measured archival path remains a separate reported scenario.",
                Reuse="A: fixed original folds/checkpoints can be reused. B: I061 fixed R2 uses new fold-local S1/S2 stable processing on the same original fold. C: adaptive wins and outer splices are excluded from internal selection. No extra meta splits required for predeclared fixed candidates.",
                DMT="User accepted frozen extraction; discrepancy remains on record, without blocking THR/Delta_THR.",
                Development_Candidate_Policy="Only predeclared B_Routed is promotion-eligible as supplemental. Require A improvement in pooled R2, 95% upper fixed OOF equal-group MAE delta below zero, and no newly negative predictions. Retain the incumbent. C and outer splice are descriptive.",
                No_External_Targets=True)
    plan_path=OUT/"CCI_Search_Freeze.json"
    if plan_path.is_file():
        assert load(plan_path)==freeze,"Existing preregistration differs"
    else:
        dump(plan_path,freeze)
    save("CCI_Component_Registry.csv",registry)
    save("CCI_Component_Compatibility_Check.csv",compatibility)
    dmt_decision()
    print("Frozen fit units:",freeze["Planned_Upper_Bound"],{t:limits[t] for t in ORDER},flush=True)


def archive_rows(frame,data,outer,arm):
    _,test=f.split_partition(data,outer)
    s=frame[frame.Task.eq(data.task)&frame.Arm.eq(arm)&frame.Outer_Fold.eq(outer)].set_index("Record_ID")
    assert s.index.is_unique and set(s.index)==set(test)
    s=s.loc[test]
    assert np.allclose(s.Target,data.y.loc[test],rtol=1e-11,atol=1e-10)
    assert s.Group_B_ID.equals(data.g.loc[test]) and s.Role.equals(data.meta.loc[test,"Role"])
    assert s.Baseline_Stratum.equals(data.meta.loc[test,"Baseline_Stratum"])
    return s


def read_frozen():
    file=OUT/"CCI_Search_Freeze.json"
    cfg=load(file)
    for name,expected in cfg["Source_SHA256"].items():
        assert sha(ROOT/name)==expected,name
    return cfg,sha(file)


def exact_checkpoint(path,fingerprint,groups,fit,held):
    value=load(path)
    assert value["Freeze"]==fingerprint
    require_members(groups,fit,held,value["Train"],value["Held"])
    return value


def run_fold(data,plan,o,folder,ledger,maps,archive,fp):
    t=data.task
    train,held=f.split_partition(data,o)
    final_path=folder/"selection.json"
    if final_path.is_file():
        exact_checkpoint(final_path,fp,data.g,train,held)
        return
    incumbent=archive_rows(archive,data,o,BASE[t]).Prediction
    legal_scope=scope_ids(data,held)
    metrics={}
    tapes={}
    options=plan["Candidates"]
    candidate_scope={}
    for c in options:
        cid=c["ID"]
        blocks=[]
        for i in range(1,6):
            tr,va=f.split_partition(data,o,i)
            path=folder/f"{cid}_inner{i}.json"
            ledger.phase=f"Outer{o}_Inner{i}_{cid}"
            if path.is_file():
                saved=exact_checkpoint(path,fp,data.g,tr,va)
                vector=pd.Series(saved["Prediction"],dtype=float)
                details=saved["Receipt"]
            else:
                vector,details=fixed_archive(data,c,o,i,tr,va,maps,folder,ledger)
                vector=validate_route_members(data,tr,va,vector,details)
                dump(path,dict(Freeze=fp,Train=tr,Held=va,Prediction=f.serialize_vector(vector),Receipt=details))
            blocks.append(validate_route_members(data,tr,va,vector,details))
        complete=pd.concat(blocks)
        assert complete.index.is_unique and set(complete.index)==set(scope_ids(data,train))
        tapes[cid]=complete
        candidate_scope[cid]=c
        metrics[cid]=inner_error(data.y,complete)
    anchor=min((c["ID"] for c in options if c["Side"]=="Anchor"),key=lambda name:metrics[name]["SSE"])
    donor=min((c["ID"] for c in options if c["Side"]=="Donor"),key=lambda name:metrics[name]["SSE"])
    winner=min((anchor,donor),key=lambda name:metrics[name]["SSE"])
    weight,grid=select_weight(tapes[anchor],tapes[donor],data.y)
    comps={}
    held_predict={}
    for cid in (anchor,donor):
        ledger.phase=f"Outer{o}_Refit_{cid}"
        path=folder/f"{cid}_outer.json"
        if path.is_file():
            recorded=exact_checkpoint(path,fp,data.g,train,held)
            vals=pd.Series(recorded["Prediction"],dtype=float)
            info=recorded["Receipt"]
        else:
            vals,info=fixed_archive(data,candidate_scope[cid],o,None,train,held,maps,folder,ledger)
            vals=validate_route_members(data,train,held,vals,info)
            dump(path,dict(Freeze=fp,Train=train,Held=held,Prediction=f.serialize_vector(vals),Receipt=info))
        comps[cid]=info
        held_predict[cid]=validate_route_members(data,train,held,vals,info)
    if t=="TS_MPa":
        from cci_ts import fallback_proof
        checked_fallback,fallback=fallback_proof(data,o,train,held)
        assert np.allclose(incumbent.loc[checked_fallback.index],checked_fallback,rtol=1e-12,atol=1e-10)
        comps["Historical_Untouched_Fallback"]=fallback
    else:
        assert np.allclose(incumbent.loc[legal_scope],held_predict[anchor],rtol=1e-12,atol=1e-10)
    average=replace_route(held_predict[anchor],held_predict[donor],legal_scope,.5)
    learned=replace_route(held_predict[anchor],held_predict[donor],legal_scope,weight)
    arch_donor=archive_rows(archive,data,o,SPLICE[t]).Prediction
    result={
        "A_Historical":incumbent,"A_Compatibility":archive_rows(archive,data,o,ALT[t]).Prediction,
        "B_Routed":replace_route(incumbent,held_predict[winner],legal_scope,1.),
        "C_Equal":replace_route(incumbent,average,legal_scope,1.),
        "C_Inner_Weight":replace_route(incumbent,learned,legal_scope,1.),
        "Diagnostic_Outer_Splice":replace_route(incumbent,arch_donor.loc[legal_scope],legal_scope,1.),
        "No_Measured_Full_Cohort":archive_rows(archive,data,o,"Focused_Inner_Choice").Prediction,
    }
    if t=="TS_MPa":
        result["A_Simple_Residual"]=archive_rows(archive,data,o,"A_Simple_Residual").Prediction
    meta=[dict(Candidate=cid,Side=candidate_scope[cid]["Side"],Chosen_Within_Bank=cid in {anchor,donor},
               Chosen_Route=cid==winner,**s) for cid,s in metrics.items()]
    dump(final_path,dict(Freeze=fp,Train=train,Held=held,Scope=legal_scope,
                         Anchor=anchor,Donor=donor,Winner=winner,Donor_Weight=weight,
                         Candidate_Scores=meta,Weight_Scores=[dict(Donor_Weight=w,Selected=w==weight,**s)
                                                             for w,s in grid.items()],
                         Components=comps,Predictions={key:f.serialize_vector(v) for key,v in result.items()}))


def fit(task):
    full,fp=read_frozen()
    data=f.sources()[task]
    maps=original_archives()
    bank=read(FOCUSED/"F04_OOF.csv")
    root=OUT/"Runs"/task
    root.mkdir(parents=True,exist_ok=True)
    lock=root/"active.lock"
    with lock.open("x",encoding="utf-8") as h:
        h.write(str(os.getpid()))
    try:
        plan=full["Tasks"][task]
        ledger=CounterLedger(root/"FitLedger.json",fp,plan["Budget"]["Full_Fit_Units"])
        with threadpool_limits(limits=1):
            for o in range(1,6):
                dest=root/f"outer_{o}"
                dest.mkdir(exist_ok=True)
                run_fold(data,plan,o,dest,ledger,maps,bank,fp)
                print(f"{task}: outer {o}/5 saved, cumulative {len(ledger.receipts)} counted fits",flush=True)
    finally:
        lock.unlink()


def outer_description(info,task,fold,key,final):
    report=dict(Task=task,Outer_Fold=fold,Component=key,Anchor=final["Anchor"],Donor=final["Donor"],
                Selected_B=final["Winner"],Donor_Weight=final["Donor_Weight"])
    report.update(info)
    if info.get("Contract"):
        report.update({k:v for k,v in info["Contract"].items() if k not in report})
    if report.get("Model_Path"):
        assert sha(ROOT/report["Model_Path"])==report["Model_SHA256"]
    return {k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in report.items()}


def export():
    cfg,fp=read_frozen()
    data=f.sources()
    bank=read(FOCUSED/"F04_OOF.csv")
    oofs,meta,reuse,ins,outs,budget,inner_vectors,fit_log=[],[],[],[],[],[],[],[]
    for task in ORDER:
        d=data[task]
        folder=OUT/"Runs"/task
        planned=cfg["Tasks"][task]
        ledger=load(folder/"FitLedger.json")
        assert ledger["Freeze"]==fp
        used=len(ledger["Receipts"])
        assert used<=planned["Budget"]["Full_Fit_Units"]
        fit_log.extend(dict(Task=task,**entry) for entry in ledger["Receipts"])
        counts=Counter(r["Kind"] for r in ledger["Receipts"])
        budget.append(dict(Task=task,Actual_Fits=used,Estimator_Fits=counts["Estimator"],
                           Preprocess_Fits=counts["Preprocess"],Other_Fits=counts["Affine"],
                           Planned_Upper_Bound=planned["Budget"]["Full_Fit_Units"],Outer_Folds=5))
        for o in range(1,6):
            outer=folder/f"outer_{o}"
            train,test=f.split_partition(d,o)
            report=exact_checkpoint(outer/"selection.json",fp,d.g,train,test)
            route=scope_ids(d,test)
            assert route==report["Scope"]
            for i in range(1,6):
                tr,va=f.split_partition(d,o,i)
                route_members=set(scope_ids(d,tr))|set(scope_ids(d,va))
                for role,members in (("inner_train",tr),("inner_validation",va)):
                    meta.extend(dict(Task=task,Outer_Fold=o,Inner_Fold=i,Split_Role=role,Record_ID=k,
                                     Group_B_ID=d.g.loc[k],Eligible_Route=k in route_members,
                                     Proof="Original formal split used for fixed-candidate assessment; no adaptive winner reuse")
                                for k in members)
                for c in planned["Candidates"]:
                    key=c["ID"]
                    local=outer/f"{key}_inner{i}.json"
                    entry=exact_checkpoint(local,fp,d.g,tr,va)
                    vector=pd.Series(entry["Prediction"],dtype=float)
                    proof=entry["Receipt"]
                    vector=validate_route_members(d,tr,va,vector,proof)
                    status=proof.get("Decision",proof.get("Artifact_Status",
                                                         proof.get("Archive_Inner_Reuse","Recomputed_Stable_Contract")))
                    used_ids=proof.get("Training_IDs",proof.get("Training_Used_IDs",scope_ids(d,tr)))
                    assert set(used_ids).issubset(tr) and set(d.g.loc[used_ids]).isdisjoint(d.g.loc[vector.index])
                    reuse.append(dict(Task=task,Outer_Fold=o,Inner_Fold=i,Component=key,Stage=c["Stage"],
                                      Decision=status,Receipt=reference(local),Receipt_SHA256=sha(local),
                                      Source_Path=proof.get("Source_Path",""),Source_SHA256=proof.get("Source_SHA256",""),
                                      Training_Rows=len(used_ids),Prediction_Rows=len(vector),
                                      Training_Record_IDs=json.dumps(used_ids),Validation_Record_IDs=json.dumps(vector.index.to_list()),
                                      Group_Overlap=0,Selection_Layer="Fixed candidate before inner evaluation",
                                      Fold_Contract=json.dumps(proof.get("Contract",proof),ensure_ascii=False)))
                    inner_vectors.extend(dict(Task=task,Outer_Fold=o,Inner_Fold=i,Component=key,Record_ID=k,
                                              Group_B_ID=d.g.at[k],Prediction=float(v),Target=float(d.y.at[k]))
                                         for k,v in vector.items())
            ins.extend(dict(Task=task,Outer_Fold=o,Selection_Kind="Fixed_Component",**r) for r in report["Candidate_Scores"])
            ins.extend(dict(Task=task,Outer_Fold=o,Selection_Kind="Convex_Weight",**r) for r in report["Weight_Scores"])
            for key,proof in report["Components"].items():
                outs.append(outer_description(proof,task,o,key,report))
                for branch, control in proof.get("Control_Components",{}).items():
                    outs.append(outer_description(control,task,o,f"Historical_{branch}",report))
            routes=set(route)
            for arm,vals in report["Predictions"].items():
                assert set(vals)==set(test) and all(math.isfinite(x) for x in vals.values())
                old=archive_rows(bank,d,o,"Focused_Inner_Choice") if arm=="No_Measured_Full_Cohort" else None
                is_diagnostic=arm=="Diagnostic_Outer_Splice"
                is_archive=arm.startswith("A_") or arm=="No_Measured_Full_Cohort"
                status="Diagnostic_Outer_Splice" if is_diagnostic else "Archived_Control" if is_archive else "Nested_Development"
                for rid in test:
                    row=d.meta.loc[rid]
                    measured=bool(pd.notna(row.Baseline))
                    if old is not None:
                        mode=old.at[rid,"Route"]
                    elif arm=="A_Compatibility" and task=="PHRR":
                        mode="Archived_Conditional" if measured else "Archived_Unavailable"
                    elif rid in routes and not arm.startswith("A_"):
                        mode="Neat_No_Measured" if task=="THR" else "Conditional_Measured"
                    else:
                        mode="Historical_Conditional_Path" if measured else "Historical_No_Measured_Path"
                    recipe=report["Winner"] if arm=="B_Routed" else (
                        f"{report['Anchor']}|{report['Donor']}" if arm in {"C_Equal","C_Inner_Weight"} else
                        SPLICE[task] if is_diagnostic else BASE[task] if arm=="A_Historical" else arm)
                    oofs.append(dict(Task=task,Arm=arm,Outer_Fold=o,Record_ID=rid,Group_B_ID=row.Group_B_ID,
                                     Target=float(d.y.at[rid]),Prediction=vals[rid],Role=row.Role,Frozen_Role=row.Frozen_Role,
                                     Role_Source=row.Role_Source,Baseline_Stratum=row.Baseline_Stratum,Baseline_Usable=measured,
                                     Route=mode,Recipe=recipe,Status=status,Unit=row.Unit,In_Replacement_Scope=rid in routes))
    table=pd.DataFrame(oofs)
    assert not table.duplicated(["Task","Arm","Record_ID"]).any()
    assert check_budget({r["Task"]:r["Actual_Fits"] for r in budget})<=cfg["Planned_Upper_Bound"]
    save("CCI_OOF.csv",table)
    save("CCI_Meta_Fold_Membership.csv",meta)
    save("CCI_Inner_OOF_Reuse_Check.csv",reuse)
    save("CCI_Inner_Selections.csv",ins)
    save("CCI_Outer_Selections.csv",outs)
    save("CCI_Run_Budget.csv",budget)
    save("CCI_Fit_Receipts.csv",fit_log)
    save("CCI_Inner_Route_OOF.csv",inner_vectors)
    print(f"Exported {len(table)} full-cohort OOF keys, {len(reuse)} inner component receipts, "
          f"and {sum(x['Actual_Fits'] for x in budget)} new fitted units.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    command=parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--freeze",action="store_true")
    command.add_argument("--fit",choices=ORDER)
    command.add_argument("--export",action="store_true")
    args=parser.parse_args()
    if args.freeze:
        freeze()
    elif args.fit:
        fit(args.fit)
    else:
        export()
