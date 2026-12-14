"""Predeclare and execute the final J1–J4 nested refinement on saved Group-B folds."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
HIST=HERE.with_name("V6_Historical_Config_Nested_Optimization")
TARGETED=HERE.with_name("V6_Targeted_Model_Optimization")
FROZEN=HERE.with_name("V6_Final_Frozen_Modeling_Data")
CONFIG=HERE/"Refinement_Freeze.json"
HIST_SHA="e23fea5c2d9a4c9c9e117f2ae301ed403aa61940c1b4f2c811abc9527d38cbe2"
CLASS="UL94_V0"
J3_TASKS={"Tg","TS_MPa","FS_MPa","PHRR","THR"}
FOCUS={"LOI":["GBDT","ExtraTrees","SoftVote"],"PHRR":["GBDT","LGBM","SoftVote"],
       "THR":["ExtraTrees","LGBM"],"UL94_V0":["GBDT"],"Tg":["XGB","SoftVote","GBDT"],
       "TS_MPa":["GBDT","XGB","RF","SoftVote"],"Char_yield":["LGBM","RF"],"FS_MPa":["RF","SoftVote"],
       "Delta_LOI":["GBDT","RF"],"Delta_PHRR":["RF","GBDT"],"Delta_THR":["GBDT","LGBM"],
       "Delta_CY":["RF","ExtraTrees","SoftVote"]}
THRESHOLDS={"raw_probability":[i/20 for i in range(4,17)],
            "decision_margin":[i/4 for i in range(-4,5)]}
J2_BANKS=("J2_Direct","J2_Availability","J2_Value","J2_Derived")
COUNT_NAMES=("Inherited_Inner_Results","J1_New_Logical","J1_New_Fits","J1_Equivalent",
             "J2_Logical","J2_Fits","J2_Equivalent","J3_Logical","J3_Fits","Inner_Failed","Outer_Fits")

sys.path.insert(0,str(HIST))
import hist_runner as h
import hist_inputs
m=h.m

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits


def add_missing(previous):
    active=[previous["Registry"][i] for i in previous["Search"]]
    exists={(c["View"],c["K"],c["Family"],c["Option"]) for c in active}
    grid=list(dict.fromkeys((c["View"],c["K"]) for c in active))
    result={}
    for view,k in grid:
        for family in FOCUS[previous["Task"]]:
            if (view,k,family,0) not in exists:
                ident=f"J{len(result)+1:03}"
                result[ident]=dict(ID=ident,View=view,K=k,Family=family,Option=0)
    return result


def class_trials(y,score,kinds):
    if len(kinds)!=1 or not kinds <= set(THRESHOLDS):
        raise ValueError("Macro-F1 candidate has mixed or invalid score scales")
    kind=next(iter(kinds))
    vector=np.asarray(score,dtype=float)
    if not np.isfinite(vector).all():
        raise ValueError("Threshold predictions must be finite")
    return [{"Score":float(f1_score(y,vector>=t,average="macro",zero_division=0)),"Threshold":t}
            for t in THRESHOLDS[kind]],kind


def macro_candidates(y,score,kinds):
    trials,kind=class_trials(y,score,kinds)
    default=.5 if kind=="raw_probability" else 0.
    return min(trials,key=lambda x:(-x["Score"],abs(x["Threshold"]-default),x["Threshold"]))


def select_joint(registered, scores):
    valid=[(k,scores[k]["Score"]) for k in registered if scores[k]["Score"] is not None]
    if not valid:
        raise ValueError("No valid inner candidate path")
    best=max(s for _,s in valid)
    return next(k for k,s in valid if s>=best-1e-12)


def available_flag(name):
    return name.lower().endswith("available")


def apply_extras(train, validation):
    """Screen and scale observed training values. Unknown terms remain neutral."""
    if list(train)!=list(validation) or not train.columns.is_unique:
        raise ValueError("Added feature contract differs between train and validation")
    states={}
    for name in train:
        values=train[name].dropna().to_numpy(dtype=float)
        if np.isinf(values).any() or np.isinf(validation[name].to_numpy(dtype=float)).any():
            raise ValueError(f"Nonfinite added feature {name}")
        if available_flag(name):
            if not train[name].isin((0.,1.)).all() or not validation[name].isin((0.,1.)).all():
                raise ValueError(f"Invalid availability flag {name}")
            states[name]=(0.,1.)
        elif len(values)>1:
            sd=float(np.std(values))
            if sd>1e-12:
                states[name]=(float(np.mean(values)),sd)
    return transform_extras(train,states),transform_extras(validation,states),states


def transform_extras(frame, states):
    return pd.DataFrame({c:((frame[c]-center)/scale).fillna(0.) for c,(center,scale) in states.items()},
                        index=frame.index)


def make_arrays(frame,extras,train,val,y,classified,k,shared=None):
    left,right,selector=h.fit_features(frame,train,val,y,classified) if shared is None else shared
    x,xv,cols,sem=h.sliced(left,right,selector,k)
    if extras is None:
        stats={}
    else:
        a,b,stats=apply_extras(extras.loc[train],extras.loc[val])
        x=np.ascontiguousarray(np.column_stack((x,a.to_numpy())))
        xv=np.ascontiguousarray(np.column_stack((xv,b.to_numpy())))
    prep=dict(Selector=selector,Core_Columns=cols,Extra_Stats=stats)
    return x,xv,cols+list(stats),sem,prep


class ExtraPredictor:
    def __init__(self,prep,estimator,classification,threshold):
        self.prep=prep
        self.estimator=estimator
        self.classification=classification
        self.threshold=threshold

    def predict(self,frame,extras=None):
        x=self.prep["Selector"].transform(frame).loc[:,self.prep["Core_Columns"]].to_numpy()
        stats=self.prep["Extra_Stats"]
        if stats:
            if extras is None or not frame.index.equals(extras.index):
                raise ValueError("Aligned permitted extra inputs are required")
            x=np.column_stack((x,transform_extras(extras,stats).to_numpy()))
        pred,raw,kind=m.predict(self.estimator,np.ascontiguousarray(x),self.classification)
        if self.classification:
            pred=(raw>=self.threshold).astype(int)
        return pred,raw,kind


def previous_hashes():
    return {r["Path"]:r["SHA256"] for r in m.table(HIST/"Historical_Artifacts_SHA256.csv")}


def read_prior(path,expected):
    location=path.relative_to(HIST).as_posix()
    if m.sha(path)!=expected[location]:
        raise ValueError(f"Previous historical artifact no longer matches its manifest: {location}")
    return m.read_json(path)


def source():
    cfg,digest,ledger,groups,parts=h.read_config()
    if digest!=HIST_SHA or len(ledger)!=4186:
        raise ValueError("Previous historical configuration no longer matches the user-approved version")
    receipt=m.read_json(HIST/"Historical_Run_Receipt.json")
    if receipt["Status"]!="V6_HISTORICAL_CONFIG_NESTED_OPTIMIZATION_READY_FOR_REVIEW" or receipt["Freeze_SHA256"]!=digest:
        raise ValueError("Prior approved output is incomplete or belongs to another freeze")
    return cfg,ledger,groups,parts


def mini_menu(case):
    # Three registered estimator families for each J2/J3 mechanism comparison at the submitted View/K.
    task=case["Task"]
    alternative=next((f for f in FOCUS[task] if f not in {"GBDT","SoftVote"}),"ExtraTrees")
    around={"Ridge","GBDT",alternative}
    ids=[k for k in case["Fixed"] if case["Registry"][k]["Family"] in around and case["Registry"][k]["Option"]==0]
    assert len(ids)==3
    return ids


def assemble():
    import j_features as jf
    import j_residual as jr
    cfg,ledger,groups,parts=source()
    old_sources=previous_hashes()
    tables=jf.read_inputs()
    historical=hist_inputs.read_input_tables()
    cases=[]
    for prev in cfg["Cases"]:
        task=prev["Task"]
        case=deepcopy(prev)
        added=add_missing(prev)
        case["Old_Search"]=list(case["Search"])
        case["Added"]=list(added)
        case["Registry"].update(added)
        case["Search"].extend(added)
        case["J2_Menu"]=[] if task==CLASS else mini_menu(case)
        case["J3_Enabled"]=task in J3_TASKS
        arms=["H1","J1_Without"]
        if task==CLASS:
            arms.extend(("J4_AP","J4_MacroF1","Joint"))
        else:
            arms.extend(("H3","J1_With",*J2_BANKS))
            if case["J3_Enabled"]:
                arms.append("J3_Residual")
            arms.append("Joint")
        case["Arms"]={key:{"Role":"ReportOnly_Control" if key in {"H1","H3","J1_With","J4_AP"} else "Comparison"}
                      for key in arms}
        case["Joint_Precedence"]=(list(("J4_MacroF1",)) if task==CLASS else
                                   ["J1_Without",*J2_BANKS, *(["J3_Residual"] if case["J3_Enabled"] else [])])
        ids=sorted(r for t,r in ledger if t==task)
        bank_defs=cfg["Family_Definitions"]["Classification" if task==CLASS else "Regression"]
        nominal=25*(1 if task==CLASS else 2)
        maxfit=lambda keys:sum(m.constituent_count(case["Registry"][k]["Family"],
                                          bank_defs[case["Registry"][k]["Family"]][case["Registry"][k]["Option"]]) for k in keys)
        case["Budget"]={"Inherited_Inner_Results":nominal*len(case["Old_Search"]),
                      "J1_New_Logical":nominal*len(added),"J1_Max_Fits":nominal*maxfit(added),
                      "J2_Logical":100*len(case["J2_Menu"]),"J2_Max_Fits":100*maxfit(case["J2_Menu"]),
                      "J3_Logical":25*len(case["J2_Menu"]) if case["J3_Enabled"] else 0,
                      "J3_Max_Fits":25*maxfit(case["J2_Menu"]) if case["J3_Enabled"] else 0,
                      "J4_Threshold_Max":len(case["Search"])*max(map(len,THRESHOLDS.values()))*5 if task==CLASS else 0}
        if task!=CLASS:
            physical=jf.physical_frame(task,ids,tables)
            bblocks=jf.baseline_blocks(task,ids,tables)
            baseline=hist_inputs.baseline_frame(task,ids,historical)[h.BASELINE]
            assert list(physical.index)==ids and set(bblocks)=={"Direct","Availability","Value","Derived"}
            assert all(list(frame.index)==ids for frame in bblocks.values())
            assert bblocks["Value"]["J2_Matched_Baseline"].equals(baseline.rename("J2_Matched_Baseline"))
            if case["J3_Enabled"]:
                for outer in h.SPLITS:
                    for inner in h.SPLITS:
                        jr.residual_partitions(parts[task][outer,inner,"inner_train"],
                                               parts[task][outer,inner,"inner_validation"],baseline,groups)
                    jr.residual_partitions(parts[task][outer,"","outer_train"],
                                           parts[task][outer,"","outer_test"],baseline,groups)
        for o in h.SPLITS:
            prefix=f"Runs/{task}/outer_{o}/"
            assert prefix+"checkpoint.json" in old_sources
            for bank in (("Without",) if task==CLASS else ("Without","With")):
                assert all(prefix+f"{bank}/inner_{i}.json" in old_sources for i in h.SPLITS)
        cases.append(case)
    sources=[key for key in HERE.glob("*.py") if not key.name.startswith("test_") and key.name!="j_report.py"]
    sources+=list(HERE.glob("*.csv"))
    sources.extend((HIST/"Historical_Artifacts_SHA256.csv",HIST/"Search_Freeze.json",
                    HIST/"Historical_Run_Receipt.json",HIST/"Historical_Baseline_Eligibility.csv",
                    FROZEN/"V6_Final_Fold_Membership.csv",FROZEN/"V6_Final_Task_Eligibility.csv",
                    FROZEN/"V6_Final_Feature_Matrix_Schema.json",FROZEN/"V6_Final_Feature_Matrices.npz"))
    return dict(Status="FROZEN_BEFORE_REFINEMENT_FITS",Historical_Config_SHA256=HIST_SHA,
                Seed=cfg["Seed"],Cases=cases,Family_Definitions=cfg["Family_Definitions"],
                Inputs_SHA256={key.relative_to(ROOT).as_posix():m.sha(key) for key in sources},
                Thresholds=THRESHOLDS,
                Study={"J1":"Extend each already registered View/K only for missing task-listed model-family option 0. Reuse equivalent observed arrays, previous scores and completed model/OOF where exact.",
                       "J2":"Common legal physical extras, three submitted View/K candidates, direct vs availability vs raw value vs five baseline derivatives. Extras outside ranked K; screened and scaled using observed training rows. No baseline evidence-tier flag in deployable inputs. J1_With/H3 retain historical flags solely as controls.",
                       "J3":"For each matching J2_Direct candidate, fit a residual model on observed matched train rows and add to legal baseline for known validation/test. Same-candidate J2_Direct fallback otherwise. Baseline-only reference limited to matched test records.",
                       "J4":"AP on group-isolated inner validation retained. Macro-F1 uses prespecified thresholds as candidate hyperparameters and pooled inner group-held scores in one score domain; no calibration. No outer labels in selection.",
                       "Joint":"Choose by pooled inner R2 between registered J1 no-baseline, J2 and J3 paths for regression, or J4 Macro-F1 for UL94. Evidence-tier H3/J1_With excluded. Near ties retain prespecified earlier path.",
                       "Chronology":"Same-database development following observed previous OOF. Keep all outcomes. M07 excluded."})


def old_outer(case,outer,expected):
    task=case["Task"]
    folder=HIST/"Runs"/task/f"outer_{outer}"
    record=read_prior(folder/"checkpoint.json",expected)
    if (record["Task"],record["Outer_Fold"],record["Freeze_SHA256"])!=(task,outer,HIST_SHA):
        raise ValueError("Previous fold identity changed")
    return folder,record


def complete_j1_inner(case,frames,baseline,labels,groups,definitions,seed,train,val,old_file,out,expected,freeze):
    old=read_prior(old_file,expected)
    if (old["Training_IDs"],old["Validation_IDs"],old["Freeze_SHA256"])!=(train,val,HIST_SHA):
        raise ValueError("Inherited inner split or fingerprint differs")
    if list(old["Results"])!=case["Old_Search"]:
        raise ValueError("Inherited candidate set differs")
    counts=dict(Inherited_Inner_Results=len(old["Results"]),J1_New_Logical=0,J1_New_Fits=0,J1_Equivalent=0,Inner_Failed=0)
    if out.is_file():
        saved=m.read_json(out)
        if (saved["Freeze_SHA256"],saved["Training_IDs"],saved["Validation_IDs"],saved["Previous_SHA256"])!=(
               freeze,train,val,expected[old_file.relative_to(HIST).as_posix()]):
            raise ValueError("Foreign J1 inner checkpoint")
    else:
        y,y_val=labels.loc[train],labels.loc[val]
        g_val=[groups[i] for i in val]
        if baseline is None:
            a,b=pd.DataFrame(index=train),pd.DataFrame(index=val)
        else:
            a,b,_=h.baseline_transform(baseline.loc[train],baseline.loc[val])
        classified=case["Task"]==CLASS
        registry=case["Registry"]
        known={(registry[key]["Family"],registry[key]["Option"],value["Column_Contract_SHA256"]):(key,value)
               for key,value in old["Results"].items()}
        views=defaultdict(list)
        for key in case["Added"]:
            views[registry[key]["View"]].append(key)
        observed={}
        contracts={}
        for view,keys in views.items():
            left,right,selector=h.fit_features(frames[view],train,val,y,classified)
            cached={}
            for key in keys:
                cand=registry[key]
                k=cand["K"]
                if k not in cached:
                    x,v,cols,semantic=h.sliced(left,right,selector,k)
                    x=np.ascontiguousarray(np.column_stack((x,a.to_numpy())))
                    v=np.ascontiguousarray(np.column_stack((v,b.to_numpy())))
                    digest=h.input_signature(x,v,cols+list(a))
                    contracts[digest]=dict(Feature_List=cols+list(a),Semantic_Columns=semantic+list(a))
                    cached[k]=(x,v,digest,len(cols)-len(semantic),len(semantic)+len(a.columns))
                x,v,digest,actual,semantic_n=cached[k]
                pair=(cand["Family"],cand["Option"],digest)
                source=known.get(pair)
                if source:
                    sid,value=source
                    actual_result={**value,"Actual_Fits":0,"Equivalent_To":sid}
                else:
                    actual_result=h.observe_candidate(cand,x,v,y,y_val,g_val,definitions,classified,seed)
                    actual_result["Equivalent_To"]=None
                result={**actual_result,"Column_Contract_SHA256":digest,
                        "Effective_K":actual,"Semantic_Columns":semantic_n}
                observed[key]=result
                known.setdefault(pair,(key,result))
        saved=dict(Freeze_SHA256=freeze,Training_IDs=train,Validation_IDs=val,
                   Previous_SHA256=expected[old_file.relative_to(HIST).as_posix()],
                   Results={k:observed[k] for k in case["Added"]},Feature_Contracts=contracts)
        m.save_json(out,saved)
    entries=list(saved["Results"].values())
    counts.update(J1_New_Logical=len(entries),J1_New_Fits=sum(r["Actual_Fits"] for r in entries),
                  J1_Equivalent=sum(r["Equivalent_To"] is not None for r in entries),
                  Inner_Failed=sum(r["Status"]!="Success" for r in entries))
    return {"Training_IDs":train,"Validation_IDs":val,"Results":old["Results"]|saved["Results"]},counts


def j2_inner(case,frames,physical,blocks,baseline,labels,groups,definitions,seed,train,val,out,freeze):
    import j_residual as jr
    if out.is_file():
        saved=m.read_json(out)
        if (saved["Freeze_SHA256"],saved["Training_IDs"],saved["Validation_IDs"])!=(freeze,train,val):
            raise ValueError("Foreign J2/J3 inner checkpoint")
    else:
        registry=case["Registry"]
        y,y_val=labels.loc[train],labels.loc[val]
        g_val=[groups[r] for r in val]
        view=case["View"]
        frame=frames[view]
        shared=h.fit_features(frame,train,val,y,False)
        predictions={}
        signatures={}
        for bank in J2_BANKS:
            extras=pd.concat((physical,blocks[bank.removeprefix("J2_")]),axis=1)
            results={}
            arrays={}
            for key in case["J2_Menu"]:
                cand=registry[key]
                k=cand["K"]
                if k not in arrays:
                    x,x_val,cols,sem,prep=make_arrays(frame,extras,train,val,y,False,k,shared=shared)
                    signature=h.input_signature(x,x_val,cols)
                    arrays[k]=(x,x_val,cols,sem,prep,signature)
                x,x_val,cols,sem,prep,signature=arrays[k]
                model_sig=(cand["Family"],cand["Option"],signature)
                previous=signatures.get(model_sig)
                if previous:
                    prev_bank,prev_key,result=previous
                    result={**result,"Actual_Fits":0,"Equivalent_To":f"{prev_bank}/{prev_key}"}
                else:
                    result=h.observe_candidate(cand,x,x_val,y,y_val,g_val,definitions,False,seed)
                    result["Equivalent_To"]=None
                results[key]={**result,"Effective_K":len(prep["Core_Columns"])-len(sem),"Features":cols,
                              "Semantic_Columns":sem+[c for c in prep["Extra_Stats"] if available_flag(c)],
                              "Outside_K_Columns":list(prep["Extra_Stats"]),
                              "Array_SHA256":signature}
                signatures.setdefault(model_sig,(bank,key,results[key]))
            predictions[bank]=results
        if case["J3_Enabled"]:
            residual={}
            for key in case["J2_Menu"]:
                direct=predictions["J2_Direct"][key]
                if direct["Status"]!="Success":
                    residual[key]=dict(Status="Failed",Actual_Fits=0,Error="Matched direct candidate failed",Prediction=[])
                    continue
                count=0
                try:
                    result=jr.fit_residual(registry[key],frame,baseline,train,val,labels,groups,
                                           definitions,seed,physical=physical,retain_model=False)
                    count=result["Actual_Fits"]
                    pred=jr.mix_predictions(val,dict(zip(val,direct["Prediction"],strict=True)),result["Prediction"])
                    residual[key]={**{k:v for k,v in result.items() if k not in {"Model","Prediction"}},
                                   "Status":"Success","Prediction":[pred[rid] for rid in val],
                                   "Score_Kind":"original_units"}
                except Exception as exc:
                    residual[key]=dict(Status="Failed",Actual_Fits=count,Prediction=[],
                                       Error=f"{type(exc).__name__}: {exc}"[:550])
            predictions["J3_Residual"]=residual
        saved=dict(Freeze_SHA256=freeze,Training_IDs=train,Validation_IDs=val,Banks=predictions)
        m.save_json(out,saved)
    direct=[x for bank in J2_BANKS for x in saved["Banks"][bank].values()]
    residual=list(saved["Banks"].get("J3_Residual",{}).values())
    counts=dict(J2_Logical=len(direct),J2_Fits=sum(r["Actual_Fits"] for r in direct),
                J2_Equivalent=sum(r["Equivalent_To"] is not None for r in direct),J3_Logical=len(residual),
                J3_Fits=sum(r["Actual_Fits"] for r in residual),
                Inner_Failed=sum(r["Status"]!="Success" for r in direct+residual))
    return saved,counts


def aggregate_j2(menu,folds,bank,labels):
    ids=[rid for fold in folds for rid in fold["Validation_IDs"]]
    y=labels.loc[ids].to_numpy()
    d=float(np.sum((y-y.mean())**2))
    scores={}
    for key in menu:
        records=[f["Banks"][bank][key] for f in folds]
        fail=sum(r["Status"]!="Success" for r in records)
        score=None
        if not fail and d>0:
            p=np.asarray([p for r in records for p in r["Prediction"]])
            score=1-float(np.sum((y-p)**2))/d
        scores[key]=dict(Score=score,Failed_Folds=fail)
    return scores


def predict_record(task,outer,ids,labels,groups,strata,pred,raw,kind,threshold,baseline=None):
    return [dict(Task=task,Outer_Fold=outer,Record_ID=r,Group_B_ID=groups[r],Target=float(labels[r]),
                 Prediction=float(y),Score=float(s),Score_Kind=kind,
                 Raw_Probability=float(s) if kind=="raw_probability" else None,Applied_Threshold=threshold,
                 Baseline_Stratum=strata[r],Routing=("Matched_Residual" if pd.notna(baseline[r]) else "Direct_Fallback")
                 if baseline is not None else "Direct")
            for r,y,s in zip(ids,pred,raw,strict=True)]


def use_old(result,expected):
    path=ROOT/result["Model_Path"]
    if path.is_relative_to(HIST):
        assert result["Model_SHA256"]==expected[path.relative_to(HIST).as_posix()]
    if m.sha(path)!=result["Model_SHA256"]:
        raise ValueError("Prior selected model differs from verified OOF provenance")
    selection=result["Selection"]
    outside=[x for x in selection["Features"] if x.startswith(("Historical_Baseline_","Historical_Matched_Baseline"))]
    return {**result,"Reused":True,"Selection":{**selection,"Outside_K_Columns":outside,
              "Total_Input_Dimension":len(selection["Features"])},
            "OOF":[{**r,"Routing":"Direct"} for r in result["OOF"]]}


def record_selection(result,decision):
    return {**result,"Selection":{**result["Selection"],"Candidate_ID":decision["Candidate_ID"],
                                  "Inner_Score":decision["Score"],"Threshold":decision.get("Threshold"),
                                  "Outside_K_Columns":result["Selection"].get("Outside_K_Columns",[]),
                                  "Total_Input_Dimension":len(result["Selection"]["Features"]),
                                  "Protocol":decision["Protocol"]}}


def dump_model(model,path):
    tmp=path.with_suffix(".joblib.tmp")
    joblib.dump(model,tmp,compress=3)
    tmp.replace(path)
    return str(path.relative_to(ROOT).as_posix()),m.sha(path)


def threshold_result(source,threshold,destination):
    """Reuse the already held raw scores and trained estimator across class cutoffs."""
    path,digest=dump_model(dict(Base_Model_Path=source["Model_Path"],Base_Model_SHA256=source["Model_SHA256"],
                                Decision_Threshold=threshold),destination)
    rows=[{**r,"Prediction":float(r["Score"]>=threshold),"Applied_Threshold":threshold} for r in source["OOF"]]
    selection={**source["Selection"],"Threshold":threshold,
               "Base_Model_Path":source["Model_Path"],"Base_Model_SHA256":source["Model_SHA256"]}
    return dict(Selection=selection,OOF=rows,Model_Path=path,Model_SHA256=digest,Reused=True)


def refit_j2(candidate,frame,extras,labels,groups,train,test,strata,definitions,seed,task,outer,folder,bank,
             physical=None,baseline=None,direct=None):
    import j_residual as jr
    family,option,k=candidate["Family"],candidate["Option"],candidate["K"]
    params=definitions[family][option]
    if bank=="J3_Residual":
        result=jr.fit_residual(candidate,frame,baseline,train,test,labels,groups,definitions,seed,physical=physical)
        full=jr.mix_predictions(test,{r["Record_ID"]:r["Prediction"] for r in direct["OOF"]},result["Prediction"])
        preds=np.asarray([full[r] for r in test])
        columns=result["Features"]
        semantic=result["Semantic_Columns"]
        outside=result.get("Outside_K_Columns",[])
        effective=result["Effective_K"]
        model=dict(Residual_Estimator=result["Model"],Direct_Fallback_Path=direct["Model_Path"],
                   Direct_Fallback_SHA256=direct["Model_SHA256"],Routing="Legally known baseline only")
        lineage=dict(Fallback_Model_Path=direct["Model_Path"],Fallback_Model_SHA256=direct["Model_SHA256"],
                     Residual_Training_Record_Count=len(result["Train_Known_IDs"]),
                     Residual_Test_Record_Count=len(result["Test_Known_IDs"]))
    else:
        x,_,columns,semantic,prep=make_arrays(frame,extras,train,test,labels.loc[train],False,k)
        estimator=h.model_for(candidate,definitions,False,seed)
        estimator.fit(x,labels.loc[train].to_numpy())
        model=ExtraPredictor(prep,estimator,False,None)
        preds,_,_=model.predict(frame.loc[test],extras.loc[test])
        outside=list(prep["Extra_Stats"])
        effective=len(prep["Core_Columns"])-len(semantic)
        semantic=semantic+[c for c in outside if available_flag(c)]
        lineage={}
    if not np.isfinite(preds).all():
        raise ValueError("Nonfinite final prediction")
    file,digest=dump_model(model,folder/f"{candidate['ID']}.joblib")
    oof=predict_record(task,outer,test,labels,groups,strata,preds,preds,"original_units",None,baseline)
    result=dict(Selection=dict(View=candidate["View"],Configured_K=k if k is not None else "ALL",
                             Effective_K=effective,Features=columns,Semantic_Columns=semantic,Family=family,
                             Parameters=params,Outside_K_Columns=outside,**lineage),
                OOF=oof,Model_Path=file,Model_SHA256=digest,Reused=False)
    return result,m.constituent_count(family,params)


def run_outer(case,frames,physical,blocks,baseline,saved_base,labels,indices,groups,strata,
              definitions,seed,outer,freeze,expected):
    start=perf_counter()
    task=case["Task"]
    p=HERE/"Runs"/task/f"outer_{outer}"
    p.mkdir(parents=True,exist_ok=True)
    checkpoint=p/"checkpoint.json"
    if checkpoint.exists():
        ck=m.read_json(checkpoint)
        if ck["Freeze_SHA256"]!=freeze or ck["Task"]!=task or ck["Outer_Fold"]!=outer:
            raise ValueError("Outer checkpoint from another run")
        for r in ck["Arms"].values():
            if m.sha(ROOT/r["Model_Path"])!=r["Model_SHA256"]:
                raise ValueError("Outer model changed after checkpoint")
        return ck
    previous_folder,old=old_outer(case,outer,expected)
    counters={k:0 for k in COUNT_NAMES}
    full={}
    decisions={}
    registry=case["Registry"]
    results={}
    failures={}
    bank_plan={"J1_Without":"Without"} if task==CLASS else {"J1_Without":"Without","J1_With":"With"}
    train,test=(indices[outer,"",f"outer_{side}"] for side in ("train","test"))
    for arm,bank in bank_plan.items():
        branch=p/arm
        branch.mkdir(exist_ok=True)
        folds=[]
        for i in h.SPLITS:
            fit,valid=(indices[outer,i,"inner_train"],indices[outer,i,"inner_validation"])
            chunk,counts=complete_j1_inner(case,frames,saved_base if bank=="With" else None,labels,groups,
                  definitions,seed,fit,valid,previous_folder/bank/f"inner_{i}.json",branch/f"inner_{i}.json",expected,freeze)
            folds.append(chunk)
            for k,v in counts.items():
                counters[k]+=v
        scores,ordered=h.aggregate(case,folds,labels,task==CLASS)
        full[arm]=scores
        cid=h.choose_winner(case["Search"],scores,registry)
        threshold=None
        if task==CLASS:
            raw=[p for fold in folds for p in fold["Results"][cid]["Prediction"]]
            kinds={f["Results"][cid]["Score_Kind"] for f in folds}
            if len(kinds)!=1:
                raise ValueError("Heterogeneous raw score domains in AP winner")
            threshold=float(h.dev_threshold(labels.loc[ordered],raw,next(iter(kinds))))
        decisions[arm]=dict(Bank=arm,Candidate_ID=cid,Score=scores[cid]["Score"],Threshold=threshold,
                             Protocol="Weighted_AP" if task==CLASS else "Pooled_Inner_R2")
        if task==CLASS:
            macro={}
            for key in case["Search"]:
                if scores[key]["Failed_Folds"]:
                    macro[key]={"Score":None,"Threshold":None}
                    continue
                raw=[x for fold in folds for x in fold["Results"][key]["Prediction"]]
                y=labels.loc[ordered]
                kinds={f["Results"][key]["Score_Kind"] for f in folds}
                macro[key]=macro_candidates(y,raw,kinds)
            full["J4_MacroF1"]=macro
            winner=h.choose_winner(case["Search"],macro,registry)
            decisions["J4_MacroF1"]=dict(Bank=arm,Candidate_ID=winner,Score=macro[winner]["Score"],
                         Threshold=macro[winner]["Threshold"],Protocol="Pooled_Inner_Macro_F1_Threshold_Grid")
    if task!=CLASS:
        branch=p/"J2"
        branch.mkdir(exist_ok=True)
        folds=[]
        for i in h.SPLITS:
            fit,valid=(indices[outer,i,"inner_train"],indices[outer,i,"inner_validation"])
            record,counts=j2_inner(case,frames,physical,blocks,baseline,labels,groups,definitions,seed,fit,valid,
                                   branch/f"inner_{i}.json",freeze)
            folds.append(record)
            for k,v in counts.items():
                counters[k]+=v
        banks=[*J2_BANKS, *(["J3_Residual"] if case["J3_Enabled"] else [])]
        for bank in banks:
            scores=aggregate_j2(case["J2_Menu"],folds,bank,labels)
            full[bank]=scores
            cid=h.choose_winner(case["J2_Menu"],scores,registry)
            decisions[bank]=dict(Bank=bank,Candidate_ID=cid,Score=scores[cid]["Score"],Threshold=None,
                                Protocol="Pooled_Inner_R2")
    joint=select_joint(case["Joint_Precedence"],decisions)
    decisions["Joint"]={**decisions[joint],"Selected_Arm":joint}
    fitted={}
    def get_fit(decision):
        bank,cid,threshold=(decision[k] for k in ("Bank","Candidate_ID","Threshold"))
        # Exclude threshold from the filenames for regression, but distinguish final classifiers
        # whose frozen model / K can coincide despite different recorded decision cutoffs.
        sig=(bank,cid,threshold)
        if sig in fitted:
            return {**fitted[sig],"Reused":True}
        candidate=registry[cid]
        parent=p/bank
        parent.mkdir(exist_ok=True)
        if bank in bank_plan:
            inherited=("H0","H1") if bank=="J1_Without" else ("H2","H3")
            matching=next((old["Arms"][a] for a in inherited if old["Arms"][a]["Selection"]["Candidate_ID"]==cid
                           and old["Arms"][a]["Selection"]["Threshold"]==threshold),None)
            same_train=next((r for (b,k,_),r in fitted.items() if b==bank and k==cid),None) if task==CLASS else None
            if task==CLASS and matching is None and same_train is None:
                prior_match=next((old["Arms"][a] for a in inherited if old["Arms"][a]["Selection"]["Candidate_ID"]==cid),None)
                if prior_match is not None:
                    same_train=use_old(prior_match,expected)
            if matching is not None:
                result=use_old(matching,expected)
            elif same_train is not None:
                suffix="AP" if decision["Protocol"]=="Weighted_AP" else "MacroF1"
                result=threshold_result(same_train,threshold,parent/f"{cid}_{suffix}_Cutoff.joblib")
            else:
                # Use distinct model file dirs for differing thresholds of the same candidate.
                destination=parent/("ap" if decision["Protocol"]=="Weighted_AP" else "refit")
                destination.mkdir(exist_ok=True)
                result=h.refit(candidate,frames[candidate["View"]],saved_base if bank=="J1_With" else None,case,
                               labels,indices,groups,strata,definitions,seed,outer,threshold,destination)
                result["Reused"]=False
                for row in result["OOF"]:
                    row["Routing"]="Direct"
                if bank=="J1_With":
                    result["Selection"]["Outside_K_Columns"]=list(saved_base.columns)
                counters["Outer_Fits"]+=m.constituent_count(candidate["Family"],definitions[candidate["Family"]][candidate["Option"]])
        elif bank=="J3_Residual":
            direct=get_fit(dict(Bank="J2_Direct",Candidate_ID=cid,Threshold=None,Protocol="Pooled_Inner_R2"))
            result,cost=refit_j2(candidate,frames[candidate["View"]],physical,labels,groups,train,test,strata,
                                 definitions,seed,task,outer,parent,bank,physical,baseline,direct)
            counters["Outer_Fits"]+=cost
        else:
            extras=pd.concat((physical,blocks[bank.removeprefix("J2_")]),axis=1)
            result,cost=refit_j2(candidate,frames[candidate["View"]],extras,labels,groups,train,test,strata,
                                  definitions,seed,task,outer,parent,bank)
            counters["Outer_Fits"]+=cost
        fitted[sig]=result
        return result
    for arm in case["Arms"]:
        try:
            if arm in {"H1","H3"}:
                results[arm]=use_old(old["Arms"][arm],expected)
            else:
                decision=decisions["J1_Without"] if arm=="J4_AP" else decisions[arm]
                results[arm]=record_selection(get_fit(decision),decision)
        except Exception as exc:
            failures[arm]=f"{type(exc).__name__}: {exc}"
    reference=[]
    if case["J3_Enabled"]:
        known=[r for r in test if pd.notna(baseline[r])]
        reference=predict_record(task,outer,known,labels,groups,strata,baseline.loc[known],baseline.loc[known],
                                 "original_units",None)
        for row in reference:
            row["Routing"]="Measured_Baseline_Reference"
    ck=dict(Task=task,Outer_Fold=outer,Freeze_SHA256=freeze,Arms=results,Reference=reference,
            Failed_Arms=failures,Counters=counters,Decisions=decisions,Bank_Scores=full,
            Elapsed_Seconds=round(perf_counter()-start,3))
    m.save_json(checkpoint,ck)
    return ck


def verify_config():
    cfg=m.read_json(CONFIG)
    for file,digest in cfg["Inputs_SHA256"].items():
        if m.sha(ROOT/file)!=digest:
            raise ValueError(f"Refinement input hash mismatch: {file}")
    _,ledger,groups,parts=source()
    return cfg,m.sha(CONFIG),ledger,groups,parts


@contextmanager
def run_lock():
    import msvcrt
    with (HERE/"Refinement_Run.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError("Another refinement process already owns the run lock") from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


def run(workers):
    import j_features as jf
    cfg,freeze,ledger,groups,partitions=verify_config()
    hist_tables=hist_inputs.read_input_tables()
    j_tables=jf.read_inputs()
    schema=m.read_json(FROZEN/h.FILES["schema"])
    hashes=previous_hashes()
    status=[]
    start=perf_counter()
    with np.load(FROZEN/h.FILES["matrix"],allow_pickle=False) as archive,threadpool_limits(limits=1):
        for case in cfg["Cases"]:
            task=case["Task"]
            ids=sorted(r for t,r in ledger if t==task)
            frames=hist_inputs.case_frames(case,{task:archive[task]},schema,ids,hist_tables)
            labels=pd.Series({r:float(ledger[task,r]["Target_Usable"]) for r in ids})
            classified=task==CLASS
            if classified:
                saved_base=baseline=physical=blocks=None
            else:
                saved_base=hist_inputs.baseline_frame(task,ids,hist_tables)
                baseline=saved_base[h.BASELINE]
                physical=jf.physical_frame(task,ids,j_tables)
                blocks=jf.baseline_blocks(task,ids,j_tables)
            strata=hist_inputs.baseline_strata(task,ids,hist_tables)
            defs=cfg["Family_Definitions"]["Classification" if classified else "Regression"]
            print(f"TRAIN {task}: {len(case['Added'])} missing J1 candidates per bank, {len(ids)} rows",flush=True)
            completed=[]
            try:
                with joblib.parallel_config(backend="loky",inner_max_num_threads=1):
                    jobs=(joblib.delayed(run_outer)(case,frames,physical,blocks,baseline,saved_base,labels,
                             partitions[task],groups,strata,defs,cfg["Seed"],o,freeze,hashes) for o in h.SPLITS)
                    for fold in joblib.Parallel(n_jobs=workers,return_as="generator_unordered",max_nbytes=None)(jobs):
                        completed.append(fold["Outer_Fold"])
                        print(f"SAVED {task}/{fold['Outer_Fold']} failed={len(fold['Failed_Arms'])}",flush=True)
                line=dict(Task=task,Status="Saved",Outer_Folds=sorted(completed))
            except Exception as exc:
                line=dict(Task=task,Status="Held",Error=f"{type(exc).__name__}: {exc}",Outer_Folds=sorted(completed))
                print(f"HELD {task} {exc}",flush=True)
            status.append(line)
            m.save_json(HERE/"Refinement_Run_Status.json",dict(Freeze_SHA256=freeze,Cases=status,
                        Workers=workers,Wall_Seconds=round(perf_counter()-start,3)))
    print("REFINEMENT RUN FINISHED",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare",action="store_true")
    modes.add_argument("--check",action="store_true")
    modes.add_argument("--run-authorized",action="store_true")
    parser.add_argument("--workers",type=int,default=5,choices=range(1,6))
    args=parser.parse_args()
    if args.prepare:
        import j_features as jf
        if CONFIG.exists():
            raise FileExistsError("The preregistered refinement may not be overwritten")
        try:
            jf.read_inputs()
        except FileNotFoundError:
            jf.prepare_inputs()
        cfg=assemble()
        cfg["Frozen_At"]=datetime.now(timezone.utc).isoformat(timespec="seconds")
        m.save_json(CONFIG,cfg)
        keys=cfg["Cases"][0]["Budget"]
        totals={k:sum(c["Budget"][k] for c in cfg["Cases"]) for k in keys}
        print("FROZEN "+m.sha(CONFIG)+" "+str(totals),flush=True)
    elif args.check:
        cfg,digest,*_=verify_config()
        print(f"PASS {len(cfg['Cases'])} cases, SHA256 {digest}; no fits",flush=True)
    else:
        with run_lock():
            run(args.workers)

