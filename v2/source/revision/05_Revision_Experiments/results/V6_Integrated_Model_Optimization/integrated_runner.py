"""Execute the bounded integrated search against the approved, frozen Group-B roster."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
PRIOR=HERE.with_name("V6_Final_Targeted_Refinement")
HIST=HERE.with_name("V6_Historical_Config_Nested_Optimization")
TARGETED=HERE.with_name("V6_Targeted_Model_Optimization")
FROZEN=HERE.with_name("V6_Final_Frozen_Modeling_Data")
CONFIG=HERE/"Integrated_Search_Freeze.json"
PRIOR_SHA="987c20d740765b19c0d90bf363f2d26b75a18f130d2e342c4abbff9a23705184"
CLASS="UL94_V0"
PRIORITY=("PHRR","THR","Tg","TS_MPa","FS_MPa","LOI","Delta_LOI","Delta_THR",
          "Char_yield","Delta_PHRR","Delta_CY","UL94_V0")
RESIDUAL={"R1","R2","R3"}
KNOWN_PATHS=RESIDUAL|{"RelativeDelta"}
WEIGHTS=(0.,.25,.5,.75,1.)
WEIGHT_PREFERENCE=(1.,0.,.5,.75,.25)
COUNTS=("Inherited","New_Logical","New_Fits","Equivalent","Inner_Failed","Outer_Fits",
        "UL94_Threshold_Trials","Fusion_Weight_Evals")

sys.path.insert(0,str(PRIOR))
import j_runner as j
import j_features as jf
h,jh,m=j.h,j.hist_inputs,j.m

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits


def routed(known,fallback):
    if not known.index.is_unique or not fallback.index.is_unique or not set(known.index)<=set(fallback.index):
        raise ValueError("Routed predictions are not subsets of the full fold")
    out=fallback.copy()
    out.loc[known.index]=known
    return out


def combine(direct,residual,fallback,weight):
    if not 0<=weight<=1 or not set(residual.index)<=set(direct.index):
        raise ValueError("Illegal blend inputs or weight")
    return routed(weight*direct.loc[residual.index]+(1.-weight)*residual,fallback)


def inner_regression(target,pred,groups):
    y=target.loc[pred.index].to_numpy(dtype=float)
    p=pred.to_numpy(dtype=float)
    if not len(y) or not np.isfinite(p).all() or not np.isfinite(y).all():
        return dict(Score=None,R2=None,MAE=None,RMSE=None,Equal_Group_MAE=None,Rows=len(y))
    err=y-p
    denom=float(np.sum((y-y.mean())**2))
    r2=1.-float(np.sum(err**2))/denom if denom>0 else None
    group_mae=pd.Series(np.abs(err),index=pred.index).groupby([groups[rid] for rid in pred.index]).mean()
    return dict(Score=r2,R2=r2,MAE=float(np.mean(np.abs(err))),RMSE=float(np.sqrt(np.mean(err**2))),
                Equal_Group_MAE=float(group_mae.mean()),Rows=len(y))


def winner(order,scores):
    valid=[k for k in order if scores[k]["Score"] is not None and math.isfinite(scores[k]["Score"])]
    if not valid:
        raise ValueError("No valid group-isolated inner score")
    best=max(scores[k]["Score"] for k in valid)
    return next(k for k in valid if scores[k]["Score"]>=best-1e-12)


def source():
    previous,digest,ledger,groups,partitions=j.verify_config()
    if digest!=PRIOR_SHA or len(ledger)!=4186:
        raise ValueError("Accepted refinement inputs no longer match")
    receipt=m.read_json(PRIOR/"Refinement_Run_Receipt.json")
    if receipt["Status"]!="V6_FINAL_TARGETED_REFINEMENT_READY_FOR_REVIEW" or receipt["Freeze_SHA256"]!=digest:
        raise ValueError("Accepted refinement results changed")
    return previous,ledger,groups,partitions


def ancestor_digests():
    return {base.name:{r["Path"]:r["SHA256"] for r in m.table(base/name)} for base,name in
            ((PRIOR,"Refinement_Artifacts_SHA256.csv"),(HIST,"Historical_Artifacts_SHA256.csv"))}


def read_checked(path,base,digests):
    known=digests[base.name][path.relative_to(base).as_posix()]
    if m.sha(path)!=known:
        raise ValueError(f"Ancestor artifact does not match checked manifest: {path}")
    return m.read_json(path),known


def arm_registry(case):
    task=case["Task"]
    if task==CLASS:
        return ["New_AP","New_MacroF1","Integrated"]
    paths={c["Path"] for c in case["Menu"]}
    arms=["Direct","Fallback_Unknown"]
    arms.extend(key for key in ("C","D","R1","R2","R3","RelativeDelta") if key in paths)
    if paths&{"C","D"}:
        arms.append("Conditional_Direct")
    if paths&RESIDUAL:
        arms.extend(("Residual_Select","Blend_Select","Baseline_Reference","Mean_Residual_Correction","Shrink_Residual"))
    return arms+["Integrated"]


def add_anchors(case,prior):
    path_to_bank={"Fallback":"J2_Direct","C":"J2_Value","D":"J2_Derived","R1":"J3_Residual"}
    prior_registry=prior["Registry"]
    paths={x["Path"] for x in case["Menu"]}
    add=[]
    if case["Task"]==CLASS:
        for key in prior["Fixed"]:
            c=prior_registry[key]
            if c["Family"] in {"GBDT","ExtraTrees","Logistic"} and c["Option"]==0:
                add.append({**c,"ID":f"PrevCls_{key}","Path":"UL94","Transform":"native",
                            "Ancestor":{"Bank":"Without","Candidate_ID":key,"Arm":"H1"}})
    else:
        for path,bank in path_to_bank.items():
            if path in paths and (path!="R1" or prior["J3_Enabled"]):
                for key in prior["J2_Menu"]:
                    add.append({**prior_registry[key],"ID":f"Prev_{path}_{key}","Path":path,"Transform":"native",
                                "Ancestor":{"Bank":bank,"Candidate_ID":key,"Arm":bank}})
    def signature(c):
        return (c["Path"],c["View"],c["K"],c["Family"],c["Option"],c["Transform"],
                c.get("Shrink",1.),c.get("Alpha"))
    anchor_signature={signature(c) for c in add}
    new=[c for c in case["Menu"] if signature(c) not in anchor_signature]
    # Prefer an exact inherited input in a numerical tie.
    case["Menu"]=add+new
    case["Registry"]={c["ID"]:c for c in case["Menu"]}
    if len(case["Registry"])!=len(case["Menu"]):
        raise ValueError("Repeated integrated candidate ID")
    case["Views"]=list(dict.fromkeys(c["View"] for c in case["Menu"]))


def planned_cost(c,definitions):
    family,option=c["Family"],c["Option"]
    return m.constituent_count(family,definitions[family][option])+int(c["Path"]=="R3")


def make_config():
    import integrated_menu as menu
    prior,ledger,groups,partitions=source()
    defs=menu.family_definitions(prior)
    for category, families in prior["Family_Definitions"].items():
        for family, options in families.items():
            if defs[category][family][:len(options)]!=options:
                raise ValueError(f"Inherited estimator parameters changed: {category}/{family}")
    cases=sorted(menu.build_cases(prior),key=lambda c:PRIORITY.index(c["Task"]))
    ancestors={c["Task"]:c for c in prior["Cases"]}
    if {c["Task"] for c in cases}!=set(PRIORITY) or len(cases)!=12:
        raise ValueError("Integrated task list is not the frozen 12-task roster")
    raw=jh.read_input_tables()
    static=jf.read_inputs()
    schema=m.read_json(FROZEN/h.FILES["schema"])
    with np.load(FROZEN/h.FILES["matrix"],allow_pickle=False) as archive:
        for case in cases:
            task=case["Task"]
            ids=sorted(r for t,r in ledger if t==task)
            case["Records"]=len(ids)
            case["Groups"]=len({groups[r] for r in ids})
            add_anchors(case,ancestors[task])
            case["Arms"]={name:{"Role":"Primary" if name=="Integrated" else "Comparison"}
                          for name in arm_registry(case)}
            family=defs["Classification" if task==CLASS else "Regression"]
            new=[c for c in case["Menu"] if "Ancestor" not in c]
            case["Budget"]={"New_Logical":25*len(new),"New_Physical_Max":25*sum(planned_cost(c,family) for c in new),
                            "Inherited":25*(len(case["Menu"])-len(new)),
                            "R3_Calibrations_Max":25*sum(c["Path"]=="R3" for c in new)}
            frames=jh.case_frames(case,{task:archive[task]},schema,ids,raw)
            assert set(frames)==set(case["Views"]) and all(list(x.index)==ids for x in frames.values())
            if task!=CLASS:
                baseline=jh.baseline_frame(task,ids,raw)[h.BASELINE]
                blocks=jf.baseline_blocks(task,ids,static)
                assert blocks["Value"]["J2_Matched_Baseline"].equals(baseline.rename("J2_Matched_Baseline"))
                assert all(list(x.index)==ids for x in [jf.physical_frame(task,ids,static),*blocks.values()])
                for (outer,inner,role),subset in partitions[task].items():
                    if role not in {"inner_train","outer_train"}:
                        continue
                    known=[r for r in subset if pd.notna(baseline[r])]
                    if any(c["Path"] in KNOWN_PATHS for c in new) and (
                            len(known)<8 or len({groups[r] for r in known})<3):
                        raise ValueError(f"Too little legally matched training support: {task}/{outer}/{inner}")
    budget=sum(c["Budget"]["New_Physical_Max"] for c in cases)
    if budget>20000:
        raise ValueError(f"Physical inner-fit ceiling would be exceeded: {budget}")
    source_files=[p for p in HERE.glob("*.py") if not p.name.startswith("test_") and p.name!="integrated_report.py"]
    source_files.extend((PRIOR/"Refinement_Freeze.json",PRIOR/"Refinement_Run_Receipt.json",
                         PRIOR/"Refinement_Artifacts_SHA256.csv",HIST/"Historical_Artifacts_SHA256.csv",
                         HIST/"Historical_Baseline_Eligibility.csv",FROZEN/"V6_Final_Fold_Membership.csv"))
    return dict(Status="FROZEN_BEFORE_INTEGRATED_FITS",Prior_Freeze_SHA256=PRIOR_SHA,Seed=prior["Seed"],
                Family_Definitions=defs,Cases=cases,Inputs_SHA256={p.relative_to(ROOT).as_posix():m.sha(p) for p in source_files},
                Weights=list(WEIGHTS),Weight_Tie_Order=list(WEIGHT_PREFERENCE),Thresholds=j.THRESHOLDS,
                New_Physical_Fit_Ceiling=20000,
                Study={"Feature_Inputs":"Frozen J1 structural representations and J2 physical transformations. C availability and matching measured value; D includes permitted derived block. Baseline evidence strata outside deployable X. R2 adds measured B; R1/R3 do not.",
                       "Fallback":"Select among Fallback candidates by pooled original-scale R2 on group-held records without measurement; if that evaluation has zero spread use full inner OOF. Never force the residual candidate's settings.",
                       "Residual":"Train on legally known rows within the current training fold; R3 affine calibration adds one fit to the resource budget. Fit scales on training only. Reference routes apply only when matching B is usable.",
                       "Selection":"Use pooled original-scale inner R2. Direct control uses full Fallback OOF; C/D full controls compare measured context. Known branches select by known-group-held inner R2, then use the fixed independent fallback for unavailable rows. Integrated chooses Direct_Routed, Conditional_Direct, residual, legal blend, or relative Delta on full group-held inner R2. Equal scores within 1e-12 prefer registered order, pure paths before blends. All branches reported.",
                       "Fusion":"Weights 0, .25, .5, .75, 1 on direct-plus-residual for known-B rows only. Unknown rows always use the independent fallback. Use exact group-held original-scale predictions, no outer observations.",
                       "UL94":"Two limited control protocols. AP averages prior equal-group/class weighted fold AP and uses group-held dev threshold. Macro uses fixed thresholds appropriate to each raw score type as inner hyperparameters. Prespecified Integrated=New_MacroF1. No calibration or ungrouped probability CV.",
                       "Chronology":"Same-database development after prior outcomes were observed. No M07 labels, reshuffling, early stop on outer, or selection by current outer scores."})


def read_config():
    cfg=m.read_json(CONFIG)
    for file,digest in cfg["Inputs_SHA256"].items():
        if m.sha(ROOT/file)!=digest:
            raise ValueError(f"Integrated input changed: {file}")
    _,ledger,groups,partitions=source()
    return cfg,m.sha(CONFIG),ledger,groups,partitions


def scope_ids(candidate,baseline,ids):
    return [r for r in ids if pd.notna(baseline[r])] if candidate["Path"] in KNOWN_PATHS else ids


def extra_frames(physical,blocks):
    out={"Fallback":physical,"C":pd.concat((physical,blocks["Value"]),axis=1),
         "D":pd.concat((physical,blocks["Derived"]),axis=1)}
    out.update(R1=physical,R2=out["C"],R3=physical,RelativeDelta=physical)
    return out


def select_arrays(candidate,frames,extras,baseline,train,val,labels,classified,shared,feature_cache):
    import integrated_mechanisms as mech
    key=candidate["Path"]
    fit_ids=scope_ids(candidate,baseline,train)
    val_ids=scope_ids(candidate,baseline,val)
    base_train=baseline.loc[fit_ids] if baseline is not None else None
    target,state=mech.training_target(candidate,labels.loc[fit_ids],base_train)
    view=candidate["View"]
    fingerprint=sha256(np.ascontiguousarray(target.to_numpy()).tobytes()).hexdigest()
    scope="known" if key in KNOWN_PATHS else "full"
    selector_key=(view,scope,fingerprint)
    if selector_key not in shared:
        shared[selector_key]=h.fit_features(frames[view],fit_ids,val_ids,target,classified)
    array_key=(selector_key,key,candidate["K"])
    if array_key not in feature_cache:
        x,xval,columns,semantic,prep=j.make_arrays(frames[view],extras.get(key),fit_ids,val_ids,target,classified,
                                                    candidate["K"],shared=shared[selector_key])
        feature_cache[array_key]=(x,xval,columns,semantic,prep,h.input_signature(x,xval,columns))
    return feature_cache[array_key],fit_ids,val_ids,target,state,fingerprint


def parent_source(outer,inner,task,train,val,digests):
    if task==CLASS:
        local=HIST/"Runs"/task/f"outer_{outer}"/"Without"/f"inner_{inner}.json"
        record,digest=read_checked(local,HIST,digests)
        expected=j.HIST_SHA
    else:
        local=PRIOR/"Runs"/task/f"outer_{outer}"/"J2"/f"inner_{inner}.json"
        record,digest=read_checked(local,PRIOR,digests)
        expected=PRIOR_SHA
    if (record["Training_IDs"],record["Validation_IDs"],record["Freeze_SHA256"])!=(train,val,expected):
        raise ValueError("Inherited candidate does not have the exact same split and original freeze")
    return record,digest


def inherited_entry(candidate,record,digest,baseline,train,val,classified):
    source=candidate["Ancestor"]
    bank,key=source["Bank"],source["Candidate_ID"]
    r=record["Results"][key] if classified else record["Banks"][bank][key]
    if r["Status"]!="Success" or len(r["Prediction"])!=len(val):
        raise ValueError("Inherited candidate does not have all expected group-held scores")
    if classified:
        contract=record["Feature_Contracts"][r["Column_Contract_SHA256"]]
        features=contract["Feature_List"]
        semantic=contract["Semantic_Columns"]
    else:
        features=r["Features"]
        semantic=r["Semantic_Columns"]
    kept=scope_ids(candidate,baseline,val)
    fitted=scope_ids(candidate,baseline,train)
    if bank=="J3_Residual" and (r["Train_Known_IDs"],r["Test_Known_IDs"])!=(fitted,kept):
        raise ValueError("Inherited residual used a different known-baseline subset")
    indexed=pd.Series(r["Prediction"],index=val)
    return dict(Status="Success",Effective_K=r["Effective_K"],Features=features,Semantic_Columns=semantic,
                Outside_K_Columns=r.get("Outside_K_Columns",[]),Prediction_IDs=kept,
                Prediction=indexed.loc[kept].tolist(),Training_Used_IDs=fitted,Score_Kind=r["Score_Kind"],
                Actual_Fits=0,Inherited=True,Equivalent_To=None,Source_SHA256=digest,Ancestor=source,
                Target_State={"Type":"InheritedNative"})


def fit_candidate(candidate,arrays,fit_ids,val_ids,target,state,baseline,definitions,seed,classified):
    import integrated_mechanisms as mech
    x,xval,cols,sem,prep,signature=arrays
    estimator=h.model_for(candidate,definitions,classified,seed)
    estimator.fit(x,target.to_numpy())
    _,score,kind=m.predict(estimator,xval,classified)
    if not classified:
        score=mech.restore(candidate,score,baseline.loc[val_ids] if baseline is not None else None,state)
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite original-unit predictions")
    extra=list(prep["Extra_Stats"])
    return dict(Status="Success",Effective_K=len(prep["Core_Columns"])-len(sem),
                Features=cols,Semantic_Columns=sem+[c for c in extra if j.available_flag(c)],Outside_K_Columns=extra,
                Prediction_IDs=val_ids,Prediction=np.asarray(score).tolist(),Training_Used_IDs=fit_ids,
                Score_Kind=kind,Actual_Fits=planned_cost(candidate,definitions),Inherited=False,
                Equivalent_To=None,Central_Array_SHA256=signature,Target_State=state)


def inner_fold(case,frames,extras,baseline,labels,definitions,seed,train,val,folder,outer,inner,digests,freeze):
    path=folder/f"inner_{inner}.json"
    if path.exists():
        done=m.read_json(path)
        if (done["Freeze_SHA256"],done["Training_IDs"],done["Validation_IDs"])!=(freeze,train,val):
            raise ValueError("Wrong integrated inner checkpoint")
        return done
    classified=case["Task"]==CLASS
    old,digest=parent_source(outer,inner,case["Task"],train,val,digests)
    previous={}
    results={}
    shared,feature_cache={},{}
    for c in case["Menu"]:
        cid=c["ID"]
        if "Ancestor" in c:
            results[cid]=inherited_entry(c,old,digest,baseline,train,val,classified)
            continue
        attempted=int(c["Path"]=="R3")
        try:
            arrays,fit_ids,val_ids,target,state,ys=select_arrays(c,frames,extras,baseline,train,val,labels,
                                                                 classified,shared,feature_cache)
            sig=(c["Family"],c["Option"],arrays[-1],ys,json.dumps(state,sort_keys=True),tuple(val_ids))
            if sig in previous:
                source_id=previous[sig]
                value={**results[source_id],"Actual_Fits":attempted,"Equivalent_To":source_id}
            elif not val_ids:
                # An empty matched validation subset has no predictions or fit cost.
                value=dict(Status="Success",Actual_Fits=attempted,Prediction=[],Prediction_IDs=[],Training_Used_IDs=fit_ids,
                           Effective_K=0,Features=[],Semantic_Columns=[],Outside_K_Columns=[],Score_Kind="original_units",
                           Inherited=False,Equivalent_To=None,Target_State=state)
            else:
                attempted=planned_cost(c,definitions)
                value=fit_candidate(c,arrays,fit_ids,val_ids,target,state,baseline,definitions,seed,classified)
                previous[sig]=cid
            results[cid]=value
        except Exception as exc:
            results[cid]=dict(Status="Failed",Actual_Fits=attempted,Inherited=False,Equivalent_To=None,
                 Prediction=[],Prediction_IDs=[],Error=f"{type(exc).__name__}: {exc}"[:450])
    done=dict(Freeze_SHA256=freeze,Training_IDs=train,Validation_IDs=val,Results=results)
    m.save_json(path,done)
    return done


def candidate_order(case,paths):
    return [c["ID"] for c in case["Menu"] if c["Path"] in paths]


def vectors(case,folds,known):
    val=[r for fold in folds for r in fold["Validation_IDs"]]
    if len(set(val))!=len(val):
        raise ValueError("Inner OOF repeats a specimen")
    preds={}
    kinds={}
    for c in case["Menu"]:
        rows=[f["Results"][c["ID"]] for f in folds]
        if any(r["Status"]!="Success" for r in rows):
            continue
        ids=[rid for r in rows for rid in r["Prediction_IDs"]]
        wanted=[rid for rid in val if rid in known] if c["Path"] in KNOWN_PATHS else val
        if ids!=wanted:
            raise ValueError(f"Wrong held-prediction roster for {case['Task']}/{c['ID']}")
        raw=[x for r in rows for x in r["Prediction"]]
        preds[c["ID"]]=pd.Series(raw,index=ids,dtype=float)
        domains={r["Score_Kind"] for r in rows}
        if len(domains)!=1:
            raise ValueError("Mixed raw score type inside a candidate")
        kinds[c["ID"]]=next(iter(domains))
    return val,preds,kinds


def regression_decisions(case,folds,labels,groups,baseline):
    val,pred,_=vectors(case,folds,set(baseline.index[baseline.notna()]))
    known=[r for r in val if pd.notna(baseline[r])]
    missing=[r for r in val if pd.isna(baseline[r])]
    scopes={"Full":val,"Known_Matched":known,"Unavailable":missing}
    empty=dict(Score=None,R2=None,MAE=None,RMSE=None,Equal_Group_MAE=None,Rows=0)
    candidate_scores={}
    for c in case["Menu"]:
        key=c["ID"]
        candidate_scores[key]={name:inner_regression(labels,pred[key].loc[ids],groups)
            if key in pred and set(ids)<=set(pred[key].index) else empty.copy() for name,ids in scopes.items()}

    def pick(paths,scope):
        return winner(candidate_order(case,paths),{k:v[scope] for k,v in candidate_scores.items()})

    direct=pick({"Fallback"},"Full")
    try:
        fallback=pick({"Fallback"},"Unavailable")
        scope_fallback="Unavailable"
    except ValueError:
        fallback=direct
        scope_fallback="Full"
    out={
      "Direct":dict(Recipe="Candidate",Candidate_ID=direct,Validation_Scope="Full"),
      "Fallback_Unknown":dict(Recipe="Candidate",Candidate_ID=fallback,Validation_Scope=scope_fallback)}
    for arm in ("C","D","R1","R2","R3","RelativeDelta"):
        if arm not in case["Arms"]:
            continue
        scoped="Known_Matched" if arm in KNOWN_PATHS else "Full"
        key=pick({arm},scoped)
        out[arm]=dict(Recipe="Route" if arm in KNOWN_PATHS else "Candidate",Candidate_ID=key,
                      Fallback_ID=fallback,Validation_Scope=scoped)

    direct_known=pick({"Fallback"},"Known_Matched")
    potential={"Direct_Routed":dict(Recipe="Route",Candidate_ID=direct_known,
                                    Fallback_ID=fallback,Validation_Scope="Known_Matched")}
    if "Conditional_Direct" in case["Arms"]:
        key=pick({"C","D"},"Known_Matched")
        d=dict(Recipe="Route",Candidate_ID=key,Fallback_ID=fallback,Validation_Scope="Known_Matched")
        out["Conditional_Direct"]=d
        potential["Conditional_Direct"]=d
    if "RelativeDelta" in out:
        potential["RelativeDelta"]=out["RelativeDelta"]
    weights={}
    if "Residual_Select" in case["Arms"]:
        residual=pick(RESIDUAL,"Known_Matched")
        known_direct=out.get("Conditional_Direct",potential["Direct_Routed"])["Candidate_ID"]
        selected=dict(Recipe="Route",Candidate_ID=residual,Fallback_ID=fallback,Validation_Scope="Known_Matched")
        out["Residual_Select"]=selected
        potential["Residual_Select"]=selected
        for w in WEIGHTS:
            combined=combine(pred[known_direct],pred[residual],pred[fallback],w)
            weights[str(w)]=inner_regression(labels,combined,groups)
        best=winner([str(w) for w in WEIGHT_PREFERENCE],weights)
        blend=dict(Recipe="Blend",Candidate_ID=known_direct,Residual_ID=residual,Fallback_ID=fallback,
                   Weight=float(best),Validation_Scope="Full")
        out["Blend_Select"]=blend
        potential["Blend_Select"]=blend
        for name,recipe in (("Baseline_Reference","Reference"),("Mean_Residual_Correction","Correction"),
                             ("Shrink_Residual","Shrink")):
            out[name]=dict(Recipe=recipe,Candidate_ID=residual if recipe=="Shrink" else None,
                           Fallback_ID=fallback,Validation_Scope="Full",Weight=.5 if recipe=="Shrink" else None)

    def evaluated(d):
        r=d["Recipe"]
        key=d["Candidate_ID"]
        if r=="Candidate":
            return pred[key]
        if r=="Route":
            return routed(pred[key].loc[known],pred[fallback])
        if r=="Blend":
            return combine(pred[key],pred[d["Residual_ID"]],pred[fallback],d["Weight"])
        if r=="Shrink":
            return routed(.5*pred[key]+.5*baseline.loc[known],pred[fallback])
        correction={}
        for fold in folds:
            tr=[x for x in fold["Training_IDs"] if pd.notna(baseline[x])]
            correction.update({x:float((labels.loc[tr]-baseline.loc[tr]).mean()) for x in fold["Validation_IDs"]
                               if x in known})
        result=baseline.loc[known]
        if r=="Correction":
            result=result+pd.Series(correction).loc[known]
        return routed(result,pred[fallback])

    eligible_scores={name:inner_regression(labels,evaluated(d),groups) for name,d in potential.items()}
    selected=winner(list(potential),eligible_scores)
    out["Integrated"]={**potential[selected],"Selected_Arm":selected,"Validation_Scope":"Full"}
    for name,d in out.items():
        values=evaluated(d)
        d["Inner_Metrics"]=inner_regression(labels,values,groups)
        scope=d["Validation_Scope"]
        d["Score"]=inner_regression(labels,values.loc[scopes[scope]],groups)["Score"]
    return out,candidate_scores,dict(Weights=weights,Integrated_Options=eligible_scores),[]


def classification_decisions(case,folds,labels,groups):
    val,pred,kinds=vectors(case,folds,set())
    y=labels.loc[val]
    scores={}
    trials=[]
    for c in case["Menu"]:
        key=c["ID"]
        if key not in pred:
            scores[key]=dict(AP={"Score":None},MacroF1={"Score":None})
            continue
        aps=[]
        for f in folds:
            ids=f["Validation_IDs"]
            ty=labels.loc[ids]
            w=m.group_weights([groups[r] for r in ids],ty)
            aps.append(float(average_precision_score(ty,pred[key].loc[ids],sample_weight=w)))
        tested,kind=j.class_trials(y,pred[key],{kinds[key]})
        for trial in tested:
            trials.append(dict(Candidate_ID=key,Score_Kind=kind,**trial))
        macro=j.macro_candidates(y,pred[key],{kind})
        scores[key]=dict(AP=dict(Score=float(np.mean(aps)),Threshold=float(h.dev_threshold(y,pred[key],kind))),
                         MacroF1=macro)
    out={}
    order=candidate_order(case,{"UL94"})
    for arm,obj in (("New_AP","AP"),("New_MacroF1","MacroF1")):
        key=winner(order,{k:v[obj] for k,v in scores.items()})
        out[arm]=dict(Recipe="Classification",Candidate_ID=key,Validation_Scope="Full",
                      Objective=obj,**scores[key][obj])
    out["Integrated"]={**out["New_MacroF1"],"Selected_Arm":"New_MacroF1"}
    return out,scores,{},trials


class IntegratedPredictor:
    """Postprocessing is paired with the actual fitted original or transformed estimator."""
    def __init__(self,candidate,prep,estimator,state,classified):
        self.candidate=candidate
        self.prep=prep
        self.estimator=estimator
        self.state=state
        self.classified=classified

    def predict(self,frame,extras=None,baseline=None):
        import integrated_mechanisms as mech
        core=self.prep["Selector"].transform(frame).loc[:,self.prep["Core_Columns"]].to_numpy()
        stat=self.prep["Extra_Stats"]
        if stat:
            if extras is None or not extras.index.equals(frame.index):
                raise ValueError("Integrated added inputs are not aligned")
            core=np.column_stack((core,j.transform_extras(extras,stat).to_numpy()))
        _,raw,kind=m.predict(self.estimator,np.ascontiguousarray(core),self.classified)
        if not self.classified:
            raw=mech.restore(self.candidate,raw,baseline,self.state)
        return raw,kind


def old_outer_result(candidate,case,outer,test,baseline,digests):
    if "Ancestor" not in candidate:
        return None
    info=candidate["Ancestor"]
    classified=case["Task"]==CLASS
    parent=HIST if classified else PRIOR
    ck,_=read_checked(parent/"Runs"/case["Task"]/f"outer_{outer}"/"checkpoint.json",parent,digests)
    names=("H0","H1") if classified else (info["Arm"],)
    match=next((ck["Arms"][a] for a in names if ck["Arms"][a]["Selection"]["Candidate_ID"]==info["Candidate_ID"]),None)
    if match is None:
        return None
    model=ROOT/match["Model_Path"]
    if m.sha(model)!=match["Model_SHA256"]:
        raise ValueError("Ancestor model changed")
    if [r["Record_ID"] for r in match["OOF"]]!=test:
        raise ValueError("Wrong prior outer held scores")
    scope=scope_ids(candidate,baseline,test)
    source=pd.Series({r["Record_ID"]:r["Score"] if classified else r["Prediction"] for r in match["OOF"]})
    choices=dict(match["Selection"],Candidate_ID=candidate["ID"],Path=candidate["Path"],Transform="native")
    return dict(Selection=choices,Prediction=source.loc[scope],Score_Kind=match["OOF"][0]["Score_Kind"],
                Model_Path=match["Model_Path"],Model_SHA256=match["Model_SHA256"],Reused=True)


def fit_outer_component(candidate,case,frames,extras,baseline,labels,train,test,defs,seed,folder):
    classified=case["Task"]==CLASS
    arrays,_,ids,target,state,_=select_arrays(candidate,frames,extras,baseline,train,test,labels,
                                                classified,{}, {})
    x,_,cols,sem,prep,_=arrays
    model=h.model_for(candidate,defs,classified,seed)
    model.fit(x,target.to_numpy())
    predictor=IntegratedPredictor(candidate,prep,model,state,classified)
    frame=frames[candidate["View"]].loc[ids]
    external=extras.get(candidate["Path"])
    preds,kind=predictor.predict(frame,None if external is None else external.loc[ids],
                                 None if baseline is None else baseline.loc[ids])
    if not np.isfinite(preds).all():
        raise ValueError("Nonfinite outer model output")
    file,digest=j.dump_model(predictor,folder/(candidate["ID"]+".joblib"))
    outside=list(prep["Extra_Stats"])
    selection=dict(Candidate_ID=candidate["ID"],View=candidate["View"],
                   Configured_K=candidate["K"] if candidate["K"] is not None else "ALL",
                   Effective_K=len(prep["Core_Columns"])-len(sem),Features=cols,
                   Semantic_Columns=sem+[x for x in outside if j.available_flag(x)],Outside_K_Columns=outside,
                   Family=candidate["Family"],Parameters=defs[candidate["Family"]][candidate["Option"]],
                   Path=candidate["Path"],Transform=candidate["Transform"],Target_State=state)
    return dict(Selection=selection,Prediction=pd.Series(preds,index=ids),Score_Kind=kind,
                Model_Path=file,Model_SHA256=digest,Reused=False)


def predictions_for(decision,arm,case,get_component,baseline,labels,groups,strata,train,test,outer,folder):
    task=case["Task"]
    classified=task==CLASS
    components={}
    for role,field in (("Primary","Candidate_ID"),("Residual","Residual_ID"),("Fallback","Fallback_ID")):
        if decision.get(field):
            components[role]=get_component(decision[field])
    p=components.get("Primary",components.get("Fallback"))
    primary=p["Prediction"]
    r=decision["Recipe"]
    threshold=decision.get("Threshold")
    kind=p["Score_Kind"]
    route=["Direct"]*len(test)
    if classified:
        guess=(primary>=threshold).astype(float)
        scores=primary
    elif r=="Candidate":
        guess=scores=primary
    else:
        b=baseline.loc[test].dropna()
        fallback=components["Fallback"]["Prediction"]
        if r=="Route":
            guess=routed(primary.loc[b.index],fallback)
        elif r=="Blend":
            guess=combine(primary,components["Residual"]["Prediction"],fallback,decision["Weight"])
        elif r=="Shrink":
            guess=routed(.5*primary+.5*b,fallback)
        elif r=="Reference":
            guess=routed(b,fallback)
        elif r=="Correction":
            bt=baseline.loc[train].dropna()
            fitted_shift=float((labels.loc[bt.index]-bt).mean())
            guess=routed(b+fitted_shift,fallback)
        else:
            raise ValueError("Unknown integrated prediction recipe")
        scores=guess
        route=[r if rid in b.index else "Direct_Fallback" for rid in test]
    if guess.index.tolist()!=test or scores.index.tolist()!=test or not np.isfinite(guess).all():
        raise ValueError("Outer composite changed held roster or original-scale prediction")
    meta=[dict(Role=role,Model_Path=item["Model_Path"],Model_SHA256=item["Model_SHA256"],
               Selection=item["Selection"]) for role,item in components.items()]
    chosen={**p["Selection"],"Candidate_ID":decision.get("Candidate_ID"),
            "Threshold":threshold,"Inner_Score":decision["Score"],"Weight":decision.get("Weight"),
            "Components":meta,"Path":r,"Selection_Scope":decision["Validation_Scope"],
            "Total_Input_Dimension":len(p["Selection"]["Features"])}
    if "Selected_Arm" in decision:
        chosen["Selected_Arm"]=decision["Selected_Arm"]
    if r=="Candidate":
        path,digest=p["Model_Path"],p["Model_SHA256"]
    else:
        description=dict(Recipe=r,Components=meta,Threshold=threshold,Weight=decision.get("Weight"),
                         Route="Legally matched baseline from prediction-time eligibility only")
        if r=="Correction":
            description["Mean_Training_Residual"]=fitted_shift
        path,digest=j.dump_model(description,folder/(arm+"_Recipe.joblib"))
    oof=[dict(Task=task,Arm=arm,Outer_Fold=outer,Record_ID=rid,Group_B_ID=groups[rid],
              Target=float(labels[rid]),Prediction=float(v),Score=float(s),Score_Kind=kind,
              Raw_Probability=float(s) if kind=="raw_probability" else None,Applied_Threshold=threshold,
              Routing=route[i],Baseline_Stratum=strata[rid])
         for i,(rid,v,s) in enumerate(zip(test,guess,scores,strict=True))]
    return dict(Selection=chosen,OOF=oof,Model_Path=path,Model_SHA256=digest,
                Reused=all(item["Reused"] for item in components.values()))


def run_outer(case,frames,extras,baseline,labels,indices,groups,strata,definitions,seed,outer,freeze,digests):
    started=perf_counter()
    task=case["Task"]
    folder=HERE/"Runs"/task/f"outer_{outer}"
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/"checkpoint.json"
    if done.exists():
        ck=m.read_json(done)
        if (ck["Task"],ck["Outer_Fold"],ck["Freeze_SHA256"])!=(task,outer,freeze):
            raise ValueError("Wrong integrated outer checkpoint")
        for name,arm in ck["Arms"].items():
            if m.sha(ROOT/arm["Model_Path"])!=arm["Model_SHA256"]:
                raise ValueError(f"Final model changed: {task}/{outer}/{name}")
        return ck
    folds=[]
    counters={n:0 for n in COUNTS}
    for i in h.SPLITS:
        train,val=(indices[outer,i,n] for n in ("inner_train","inner_validation"))
        result=inner_fold(case,frames,extras,baseline,labels,definitions,seed,train,val,folder,outer,i,digests,freeze)
        folds.append(result)
        for r in result["Results"].values():
            counters["Inherited"]+=r["Inherited"]
            counters["New_Logical"]+=not r["Inherited"]
            counters["New_Fits"]+=r["Actual_Fits"]
            counters["Equivalent"]+=r["Equivalent_To"] is not None
            counters["Inner_Failed"]+=r["Status"]!="Success"
    decisions,scores,choices,trials=(classification_decisions(case,folds,labels,groups) if task==CLASS
                            else regression_decisions(case,folds,labels,groups,baseline))
    counters["UL94_Threshold_Trials"]=len(trials)
    counters["Fusion_Weight_Evals"]=len(choices.get("Weights",{}))
    assert set(decisions)==set(case["Arms"])
    planned=case["Budget"]
    if counters["New_Fits"]>planned["New_Physical_Max"]//5 or counters["New_Logical"]!=planned["New_Logical"]//5:
        raise ValueError("Work exceeds the preregistered per-outer budget")
    tr,te=(indices[outer,"",k] for k in ("outer_train","outer_test"))
    by_id={}
    def get_component(key):
        if key not in by_id:
            candidate=case["Registry"][key]
            earlier=old_outer_result(candidate,case,outer,te,baseline,digests)
            if earlier is not None:
                by_id[key]=earlier
            else:
                by_id[key]=fit_outer_component(candidate,case,frames,extras,baseline,labels,tr,te,definitions,
                                               seed,folder)
                counters["Outer_Fits"]+=planned_cost(candidate,definitions)
        return by_id[key]
    outputs,failed={},{}
    for name,d in decisions.items():
        try:
            outputs[name]=predictions_for(d,name,case,get_component,baseline,labels,groups,strata,tr,te,outer,folder)
        except Exception as exc:
            failed[name]=f"{type(exc).__name__}: {exc}"[:500]
    result=dict(Task=task,Outer_Fold=outer,Freeze_SHA256=freeze,Arms=outputs,Failed_Arms=failed,
                Candidate_Scores=scores,Decisions=decisions,Fusion_Trials=choices.get("Weights",{}),
                Integrated_Options=choices.get("Integrated_Options",{}),UL94_Threshold_Trials=trials,Counters=counters,
                Elapsed_Seconds=round(perf_counter()-started,3))
    m.save_json(done,result)
    return result


@contextmanager
def lock_run():
    import msvcrt
    with (HERE/"Integrated_Run.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError("Another integrated runner holds the lock") from exc
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def run(workers):
    cfg,freeze,ledger,groups,parts=read_config()
    raw=jh.read_input_tables()
    static=jf.read_inputs()
    schema=m.read_json(FROZEN/h.FILES["schema"])
    digests=ancestor_digests()
    states=[]
    start=perf_counter()
    with np.load(FROZEN/h.FILES["matrix"],allow_pickle=False) as archive,threadpool_limits(limits=1):
        for case in cfg["Cases"]:
            task=case["Task"]
            ids=sorted(r for t,r in ledger if t==task)
            frames=jh.case_frames(case,{task:archive[task]},schema,ids,raw)
            y=pd.Series({r:float(ledger[task,r]["Target_Usable"]) for r in ids})
            strata=jh.baseline_strata(task,ids,raw)
            baseline=None if task==CLASS else jh.baseline_frame(task,ids,raw)[h.BASELINE]
            extras={} if task==CLASS else extra_frames(jf.physical_frame(task,ids,static),jf.baseline_blocks(task,ids,static))
            defs=cfg["Family_Definitions"]["Classification" if task==CLASS else "Regression"]
            print(f"TRAIN {task} rows={len(ids)} candidates={len(case['Menu'])} cap={case['Budget']['New_Physical_Max']}",flush=True)
            completed=[]
            try:
                with joblib.parallel_config(backend="loky",inner_max_num_threads=1):
                    jobs=(joblib.delayed(run_outer)(case,frames,extras,baseline,y,parts[task],groups,strata,
                           defs,cfg["Seed"],o,freeze,digests) for o in h.SPLITS)
                    for result in joblib.Parallel(n_jobs=workers,return_as="generator_unordered",max_nbytes=None)(jobs):
                        completed.append(result["Outer_Fold"])
                        print(f"SAVED {task}/{result['Outer_Fold']} failures={len(result['Failed_Arms'])}",flush=True)
                state=dict(Task=task,Status="Saved",Outer_Folds=sorted(completed))
            except Exception as exc:
                state=dict(Task=task,Status="Held",Outer_Folds=sorted(completed),Error=f"{type(exc).__name__}: {exc}")
                print(f"HELD {task} {exc}",flush=True)
            states.append(state)
            m.save_json(HERE/"Integrated_Run_Status.json",dict(Freeze_SHA256=freeze,Workers=workers,Cases=states,
                          Wall_Seconds=round(perf_counter()-start,3)))
    print("INTEGRATED RUN FINISHED",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare",action="store_true")
    modes.add_argument("--check",action="store_true")
    modes.add_argument("--run-authorized",action="store_true")
    parser.add_argument("--workers",type=int,default=5,choices=range(1,6))
    args=parser.parse_args()
    if args.prepare:
        if CONFIG.exists():
            raise FileExistsError("The preregistered integrated scope must not be overwritten")
        cfg=make_config()
        cfg["Frozen_At"]=datetime.now(timezone.utc).isoformat(timespec="seconds")
        m.save_json(CONFIG,cfg)
        keys=cfg["Cases"][0]["Budget"]
        total={k:sum(c["Budget"][k] for c in cfg["Cases"]) for k in keys}
        pd.DataFrame([dict(Task=c["Task"],**c["Budget"]) for c in cfg["Cases"]]+[dict(Task="TOTAL",**total)]
                     ).to_csv(HERE/"Integrated_Planned_Budget.csv",index=False,encoding="utf-8-sig")
        print("FROZEN "+m.sha(CONFIG)+" "+str(total),flush=True)
    elif args.check:
        cfg,digest,*_=read_config()
        print(f"PASS {len(cfg['Cases'])} cases, SHA256 {digest}; no fits",flush=True)
    else:
        with lock_run():
            run(args.workers)


