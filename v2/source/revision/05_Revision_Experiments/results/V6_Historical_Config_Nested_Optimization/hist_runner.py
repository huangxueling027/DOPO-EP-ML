"""Run historical View/K development comparisons using only frozen Group-B memberships."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import warnings

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
FROZEN=HERE.with_name("V6_Final_Frozen_Modeling_Data")
TARGETED=HERE.with_name("V6_Targeted_Model_Optimization")
PRIOR=HERE.with_name("V6_M02_Primary_Modeling")
SUBMITTED=ROOT.with_name("ML_DOPO_Project_Submitted_Repository")
CONFIG=HERE/"Search_Freeze.json"
SPLITS=("1","2","3","4","5")
BASELINE="Historical_Matched_Baseline"

sys.path[:0]=[str(FROZEN),str(PRIOR),str(TARGETED)]
import m02_train as m
from freeze_training_search import FILES, verify_frozen

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, root_mean_squared_error
from threadpoolctl import threadpool_limits


def baseline_transform(train, validation):
    if train.empty and not len(train.index):
        raise ValueError("No training records for baseline preprocessing")
    left,right=train.copy(),validation.copy()
    if BASELINE not in left:
        return left,right,(0.,1.)
    observed=left[BASELINE].dropna().to_numpy()
    center=float(np.mean(observed)) if len(observed) else 0.
    sigma=float(np.std(observed)) if len(observed) else 0.
    scale=sigma if sigma>1e-12 else 1.
    for frame in (left,right):
        if np.isinf(frame[BASELINE]).any():
            raise ValueError("Nonfinite measured baseline")
        frame[BASELINE]=((frame[BASELINE]-center)/scale).fillna(0.)
        binary=frame.drop(columns=BASELINE)
        if not binary.isin((0.,1.)).all().all():
            raise ValueError("Invalid baseline availability flags")
    return left,right,(center,scale)


def choose_winner(ids, scores, registry):
    choices=[(i,k,scores[k]["Score"]) for i,k in enumerate(ids)
             if scores[k]["Score"] is not None and math.isfinite(scores[k]["Score"])]
    if not choices:
        raise ValueError("No candidate passed every inner split")
    best=max(x[2] for x in choices)
    return min((x for x in choices if x[2]>=best-1e-12),
               key=lambda x:(math.inf if registry[x[1]]["K"] is None else registry[x[1]]["K"],x[0]))[1]


def dev_threshold(y,scores,kind):
    default=.5 if kind=="raw_probability" else 0.
    cutoffs=[default,*np.unique(np.quantile(scores,np.linspace(.05,.95,19)))]
    return min(cutoffs,key=lambda x:(-f1_score(y,np.asarray(scores)>=x,average="macro",zero_division=0),
                                     abs(x-default),x))


def check_split(train,test,groups,expected):
    a,b=set(train),set(test)
    if (not a or not b or a & b or a|b!=expected or len(a)!=len(train) or len(b)!=len(test) or
            {groups[x] for x in a}&{groups[x] for x in b}):
        raise ValueError("Split is incomplete, non-unique or crosses Group-B")


def frozen_partitions():
    frozen,digest=verify_frozen()
    if digest!="335a68a855f591d2c3d2ad202ebc28046f96e2e333dd09f10dfebc562ff8f81b":
        raise ValueError("Unexpected original freeze")
    ledger={(r["Task"],r["Record_ID"]):r for r in m.table(FROZEN/FILES["ledger"]) if r["Formal_Admission"]=="Yes"}
    groups={r["Record_ID"]:r["Group_B_ID"] for r in m.table(FROZEN/"Group_B_Final_Membership.csv")}
    if len(ledger)!=4186 or len(groups)!=599 or len(set(groups.values()))!=121:
        raise ValueError("Frozen main roster changed")
    partitions=defaultdict(lambda:defaultdict(list))
    for r in m.table(FROZEN/FILES["folds"]):
        if r["Analysis_Set"]!=m.PRIMARY:
            continue
        t,rid=r["Task"],r["Record_ID"]
        assert groups[rid]==r["Group_B_ID"]==r["Split_Group_ID"]==ledger[t,rid]["Group_B_ID"]
        partitions[t][r["Outer_Fold"],r["Inner_Fold"],r["Split_Role"]].append(rid)
    for t,p in partitions.items():
        roster={rid for task,rid in ledger if task==t}
        outer_counts=Counter()
        for o in SPLITS:
            a,b=p[o,"","outer_train"],p[o,"","outer_test"]
            outer_counts.update(b)
            check_split(a,b,groups,roster)
            inner_counts=Counter()
            for i in SPLITS:
                train,val=p[o,i,"inner_train"],p[o,i,"inner_validation"]
                check_split(train,val,groups,set(a))
                inner_counts.update(val)
                if t=="UL94_V0":
                    assert all({ledger[t,r]["Target_Usable"] for r in side}=={"0","1"} for side in (train,val,a,b))
            assert inner_counts==Counter(a)
        assert outer_counts==Counter(roster) and len(p)==60
    return frozen,digest,ledger,groups,partitions


def model_for(candidate,definitions,classified,seed):
    import hist_menu
    return hist_menu.estimator(candidate["Family"],candidate["Option"],definitions,classified,seed)


def fit_features(frame,train,val,y,classified):
    import hist_inputs as h
    left,right=frame.loc[train],frame.loc[val]
    if not left.index.equals(y.index) or not left.index.intersection(right.index).empty:
        raise ValueError("Invalid fit indices")
    selector=h.make_selector(frame.columns,classified)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        selector.fit(left,y)
    return selector.transform(left),selector.transform(right),selector


def sliced(left,right,selector,k):
    columns=m.columns_for_k(left.columns,selector.ranks_,k)
    semantic=[c for c in columns if c not in selector.ranks_]
    return (np.ascontiguousarray(left.loc[:,list(columns)].to_numpy()),
            np.ascontiguousarray(right.loc[:,list(columns)].to_numpy()),list(columns),semantic)


def input_signature(left,right,columns):
    digest=sha256(json.dumps(columns,ensure_ascii=False,separators=(",",":")).encode("utf-8"))
    digest.update(left.tobytes())
    digest.update(right.tobytes())
    return digest.hexdigest()


def observe_candidate(c,x,x_val,y,y_val,g_val,definitions,classified,seed):
    family,option=c["Family"],c["Option"]
    out=dict(Status="Failed",Actual_Fits=0,Prediction=[],Score_Kind="",Fold_AP=None,Error="")
    try:
        model=model_for(c,definitions,classified,seed)
        model.fit(x,y.to_numpy())
        out["Actual_Fits"]=m.constituent_count(family,definitions[family][option])
        pred,raw,kind=m.predict(model,x_val,classified)
        if not np.isfinite(raw).all() or not np.isfinite(pred).all():
            raise ValueError("Nonfinite validation prediction")
        out.update(Status="Success",Prediction=raw.tolist(),Score_Kind=kind)
        if classified:
            out["Fold_AP"]=-m.candidate_loss(y_val,pred,raw,g_val,True)
    except Exception as exc:
        out["Error"]=f"{type(exc).__name__}: {exc}"[:500]
    return out


def inner_fold(case,frames,baseline,labels,groups,definitions,classified,seed,train,val,destination,freeze):
    if destination.is_file():
        record=m.read_json(destination)
        if (record["Freeze_SHA256"],record["Training_IDs"],record["Validation_IDs"])!=(freeze,train,val):
            raise ValueError(f"Inner checkpoint from a different freeze: {destination}")
        return record
    y,y_val=labels.loc[train],labels.loc[val]
    g_val=[groups[r] for r in val]
    if baseline is None:
        base_train=pd.DataFrame(index=train)
        base_val=pd.DataFrame(index=val)
        base_state=(0.,1.)
    else:
        base_train,base_val,base_state=baseline_transform(baseline.loc[train],baseline.loc[val])
    candidates=case["Registry"]
    views=defaultdict(list)
    for cid in case["Search"]:
        views[candidates[cid]["View"]].append(candidates[cid])
    observed={}
    exact={}
    contracts={}
    for view,menu in views.items():
        left,right,selector=fit_features(frames[view],train,val,y,classified)
        cache={}
        for c in menu:
            k=c["K"]
            if k not in cache:
                x,x_val,columns,semantic=sliced(left,right,selector,k)
                x=np.ascontiguousarray(np.column_stack((x,base_train.to_numpy())))
                x_val=np.ascontiguousarray(np.column_stack((x_val,base_val.to_numpy())))
                full=columns+list(base_train.columns)
                digest=input_signature(x,x_val,full)
                cache[k]=(x,x_val,full,semantic+list(base_train.columns),digest)
            x,x_val,columns,semantic,digest=cache[k]
            n_ranked=len(columns)-len(semantic)
            base=dict(Effective_K=n_ranked,Semantic_Columns=len(semantic),
                      Column_Contract_SHA256=digest,Equivalent_To=None)
            contracts[digest]=dict(Feature_List=columns,Semantic_Columns=semantic)
            signature=(c["Family"],c["Option"],digest)
            cid=c["ID"]
            if signature in exact:
                source=exact[signature]
                observed[cid]={**observed[source],**base,"Equivalent_To":source,"Actual_Fits":0}
            else:
                exact[signature]=cid
                observed[cid]={**observe_candidate(c,x,x_val,y,y_val,g_val,definitions,classified,seed),**base}
    record=dict(Freeze_SHA256=freeze,Training_IDs=train,Validation_IDs=val,
                Baseline_Training_Center_Scale=list(base_state),Results={cid:observed[cid] for cid in case["Search"]},
                Feature_Contracts=contracts)
    m.save_json(destination,record)
    return record


def aggregate(case,inner,labels,classified):
    ordered=[rid for fold in inner for rid in fold["Validation_IDs"]]
    y=labels.loc[ordered].to_numpy()
    denom=float(np.sum((y-y.mean())**2))
    scores={}
    for cid in case["Search"]:
        entries=[fold["Results"][cid] for fold in inner]
        failures=sum(e["Status"]!="Success" for e in entries)
        source={fold["Results"][cid]["Equivalent_To"] for fold in inner}
        item=dict(Score=None,MAE=None,RMSE=None,Failed_Folds=failures,
                  All_Folds_Same_Equivalent_ID=next(iter(source)) if len(source)==1 else None)
        if not failures:
            series=np.asarray([v for row in entries for v in row["Prediction"]])
            if classified:
                item["Score"]=float(np.mean([e["Fold_AP"] for e in entries]))
            else:
                if denom>0:
                    item["Score"]=1-float(np.sum((y-series)**2))/denom
                item["MAE"]=float(mean_absolute_error(y,series))
                item["RMSE"]=float(root_mean_squared_error(y,series))
        scores[cid]=item
    return scores,ordered


class HistoricalPredictor:
    """Persist fold preprocessing, measurements transform and estimator under a stable module name."""
    def __init__(self,selector,ranked_columns,baseline_columns,baseline_state,estimator,classification,threshold):
        self.selector=selector
        self.ranked_columns=ranked_columns
        self.baseline_columns=baseline_columns
        self.baseline_state=baseline_state
        self.estimator=estimator
        self.classification=classification
        self.threshold=threshold

    def predict(self,frame,baseline=None):
        x=self.selector.transform(frame).loc[:,self.ranked_columns].to_numpy()
        if self.baseline_columns:
            if baseline is None or not frame.index.equals(baseline.index) or list(baseline.columns)!=self.baseline_columns:
                raise ValueError("Known-baseline arm requires aligned availability fields")
            b=baseline.copy()
            center,scale=self.baseline_state
            b[BASELINE]=((b[BASELINE]-center)/scale).fillna(0.)
            x=np.column_stack((x,b.to_numpy()))
        pred,raw,kind=m.predict(self.estimator,np.ascontiguousarray(x),self.classification)
        if self.classification:
            pred=(raw>=self.threshold).astype(int)
        return pred,raw,kind


def refit(c,frame,baseline,case,labels,index,groups,strata,definitions,seed,outer,threshold,folder):
    task,classified=case["Task"],case["Task"]=="UL94_V0"
    train,test=(index[outer,"",name] for name in ("outer_train","outer_test"))
    left,right,selector=fit_features(frame,train,test,labels.loc[train],classified)
    x,_,columns,semantic=sliced(left,right,selector,c["K"])
    if baseline is not None:
        b,_,state=baseline_transform(baseline.loc[train],baseline.loc[test])
        extra=list(b.columns)
        x=np.ascontiguousarray(np.column_stack((x,b.to_numpy())))
    else:
        extra=[]
        state=(0.,1.)
    est=model_for(c,definitions,classified,seed)
    est.fit(x,labels.loc[train].to_numpy())
    predictor=HistoricalPredictor(selector,columns,extra,state,est,classified,threshold)
    pred,raw,kind=predictor.predict(frame.loc[test],None if baseline is None else baseline.loc[test])
    if not np.isfinite(raw).all() or not np.isfinite(pred).all():
        raise ValueError("Invalid refit output")
    dest=folder/(c["ID"]+".joblib")
    temp=dest.with_name(dest.name+".tmp")
    joblib.dump(predictor,temp,compress=3)
    temp.replace(dest)
    oof=[dict(Task=task,Outer_Fold=outer,Record_ID=rid,Group_B_ID=groups[rid],Target=float(labels[rid]),
              Prediction=float(yp),Score=float(s),Score_Kind=kind,
              Raw_Probability=float(s) if kind=="raw_probability" else None,
              Applied_Threshold=threshold,Baseline_Stratum=strata[rid])
         for rid,yp,s in zip(test,pred,raw,strict=True)]
    return dict(Selection=dict(Candidate_ID=c["ID"],View=c["View"],Configured_K=c["K"] if c["K"] is not None else "ALL",
                  Effective_K=len(columns)-len(semantic), Semantic_Columns=semantic+extra, Features=columns+extra,
                  Family=c["Family"],Parameters=definitions[c["Family"]][c["Option"]],Threshold=threshold),
                OOF=oof,Model_Path=dest.relative_to(ROOT).as_posix(),Model_SHA256=m.sha(dest))


def run_outer(case,frames,baseline,labels,index,groups,strata,definitions,seed,outer,freeze):
    started=perf_counter()
    task=case["Task"]
    classified=task=="UL94_V0"
    folder=HERE/"Runs"/task/f"outer_{outer}"
    folder.mkdir(parents=True,exist_ok=True)
    checkpoint=folder/"checkpoint.json"
    if checkpoint.exists():
        data=m.read_json(checkpoint)
        if data["Freeze_SHA256"]!=freeze or (data["Task"],data["Outer_Fold"])!=(task,outer):
            raise ValueError(f"Outer checkpoint from another run: {checkpoint}")
        for a in data["Arms"].values():
            if m.sha(ROOT/a["Model_Path"])!=a["Model_SHA256"]:
                raise ValueError("Model does not match completed checkpoint")
        return data
    saved,failures,banks={},{},{}
    counts=dict(Inner_Assessments=0,Inner_Fits=0,Inner_Failed=0,Inner_Reused_Equivalent=0,Outer_Fits=0)
    for bank in dict.fromkeys(s["Bank"] for s in case["Arms"].values()):
        here=folder/bank
        here.mkdir(exist_ok=True)
        base=baseline if bank=="With" else None
        inner=[]
        for i in SPLITS:
            train,val=(index[outer,i,name] for name in ("inner_train","inner_validation"))
            record=inner_fold(case,frames,base,labels,groups,definitions,classified,seed,train,val,here/f"inner_{i}.json",freeze)
            inner.append(record)
            entries=record["Results"].values()
            counts["Inner_Assessments"]+=len(entries)
            counts["Inner_Fits"]+=sum(a["Actual_Fits"] for a in entries)
            counts["Inner_Failed"]+=sum(a["Status"]!="Success" for a in entries)
            counts["Inner_Reused_Equivalent"]+=sum(a["Equivalent_To"] is not None for a in entries)
        scores,ordered=aggregate(case,inner,labels,classified)
        banks[bank]=scores
        selected={}
        for arm,spec in case["Arms"].items():
            if spec["Bank"]!=bank:
                continue
            try:
                cid=choose_winner(spec["Candidates"],scores,case["Registry"])
                c=case["Registry"][cid]
                threshold=None
                if classified:
                    predictions=[p for fold in inner for p in fold["Results"][cid]["Prediction"]]
                    kinds={fold["Results"][cid]["Score_Kind"] for fold in inner}
                    if len(kinds)!=1:
                        raise ValueError("Inconsistent class score domains")
                    threshold=float(dev_threshold(labels.loc[ordered].to_numpy(),predictions,next(iter(kinds))))
                reused=cid in selected
                if not reused:
                    selected[cid]=refit(c,frames[c["View"]],base,case,labels,index,groups,strata,definitions,seed,outer,threshold,here)
                    counts["Outer_Fits"]+=m.constituent_count(c["Family"],definitions[c["Family"]][c["Option"]])
                item=selected[cid]
                select=dict(item["Selection"],Inner_Score=scores[cid]["Score"],Inner_MAE=scores[cid]["MAE"],
                            Inner_RMSE=scores[cid]["RMSE"])
                saved[arm]={**item,"Selection":select,"Reused":reused}
            except Exception as exc:
                failures[arm]=f"{type(exc).__name__}: {exc}"
        print(f"BANK {task} outer={outer} {bank} assessments={counts['Inner_Assessments']}",flush=True)
    output=dict(Task=task,Outer_Fold=outer,Freeze_SHA256=freeze,Bank_Scores=banks,Arms=saved,Failed_Arms=failures,
                Elapsed_Seconds=round(perf_counter()-started,3),**counts)
    m.save_json(checkpoint,output)
    return output


def make_config():
    import hist_menu
    import hist_inputs
    frozen,digest,ledger,groups,indices=frozen_partitions()
    cases=hist_menu.make_cases(frozen)
    definitions=hist_menu.family_definitions()
    if {c["Task"] for c in cases}!=set(indices) or len(cases)!=12:
        raise ValueError("The submitted configuration must resolve all main tasks")
    schema=m.read_json(FROZEN/FILES["schema"])
    input_tables=hist_inputs.read_input_tables()
    with np.load(FROZEN/FILES["matrix"],allow_pickle=False) as archive:
        for case in cases:
            task=case["Task"]
            ids=sorted({r for t,r in ledger if t==task})
            case["Records"]=len(ids)
            case["Groups"]=len({groups[r] for r in ids})
            case["Arms"]={label:dict(Bank=bank,Candidates=case[k])
                         for label,bank,k in (("H0","Without","Fixed"),("H1","Without","Search"),
                                               ("H2","With","Fixed"),("H3","With","Search"))
                         if bank=="Without" or task!="UL94_V0"}
            banks=len({a["Bank"] for a in case["Arms"].values()})
            menu=case["Registry"]
            assert set(case["Fixed"])<=set(case["Search"])==set(menu)
            defs=definitions["Classification" if task=="UL94_V0" else "Regression"]
            assert {menu[i]["Family"] for i in case["Search"]}=={menu[i]["Family"] for i in case["Fixed"]}
            case["Budgets"]=dict(Inner_Logical_Assessments=25*banks*len(menu),
                Inner_Physical_Max_Fits=25*banks*sum(m.constituent_count(c["Family"],defs[c["Family"]][c["Option"]])
                                                   for c in menu.values()))
            all_frames=hist_inputs.case_frames(case,{task:archive[task]},schema,ids,input_tables)
            assert set(all_frames)=={c["View"] for c in menu.values()}
            for _, frame in all_frames.items():
                assert list(frame.index)==ids and frame.columns.is_unique and BASELINE not in frame
                assert not np.isinf(frame.to_numpy()).any()
            if task!="UL94_V0":
                bd=hist_inputs.baseline_frame(task,ids,input_tables)
                assert list(bd.index)==ids and BASELINE in bd and bd[BASELINE].notna().any()
    module_files=tuple(q for q in HERE.glob("*.py") if not q.name.startswith("test_") and q.name!="hist_report.py")
    input_files=tuple(HERE.glob("*.csv"))
    source_files=(*hist_menu.submission_sources(), SUBMITTED/"common"/"literature_feature_views.py")
    if not all(path.is_file() for path in source_files):
        raise ValueError("A source file for the historical candidate design is missing")
    bound={str(q.relative_to(ROOT.parent)):m.sha(q) for q in (*module_files,*input_files,*source_files)
           if q.is_file() and not q.name.startswith("V6_Historical_")}
    # Anchors outside the new directory remain read-only.
    lineage={}
    for q in (TARGETED/"Baseline_Eligibility.csv",TARGETED/"Feature_Additions_Provenance.csv",
              TARGETED/"targeted_features.py", ROOT/"revision/02_M01_Audit/M01_C_V4_View_K_Search_Audit.csv"):
        lineage[str(q.relative_to(ROOT.parent))]=m.sha(q)
    return dict(Status="FROZEN_BEFORE_HISTORICAL_FITS",Frozen_M02_Config_SHA256=digest,Seed=frozen["Seed"],
                Family_Definitions=definitions,Inputs_SHA256={**bound,**lineage},Input_Path_Base="parent_of_project",
                Cases=cases,
                Conditions={"Primary":"Frozen 4186 Group-B keys, exact saved inner/outer members",
                  "H0_H2":"Submitted fixed View and K, development reference, model selected inside",
                  "H1_H3":"Predeclared nested neighbourhood, same fit definitions",
                  "Baseline":"Legal measured match if available, observed-training mean/std and fixed availability outside K; null values mapped to 0 after scaling.",
                  "Regression":"Maximize actual pooled inner OOF R2. Report also MAE and RMSE, near ties lower K then registered order.",
                  "UL94":"Equal-group-and-class weighted AP averaged across existing inner folds. Winner threshold maximizes macro F1 over pooled group-held inner scores using 5-95% quantiles plus natural threshold, ties closest to natural. Probabilities and margins reported separately. No internal ungrouped SVC CV.",
                  "Independence":"Same-database development after observing historical and V6 outer results. No M07 use.",
                  "Budget":"25 logical inner assessments per candidate/bank. Reuse exact same fold arrays and estimator; two arms per bank share inner results."})


def read_config():
    cfg=m.read_json(CONFIG)
    for name,known in cfg["Inputs_SHA256"].items():
        if m.sha(ROOT.parent/name)!=known:
            raise ValueError(f"Frozen historical input changed: {name}")
    frozen,digest,ledger,groups,indices=frozen_partitions()
    if digest!=cfg["Frozen_M02_Config_SHA256"] or frozen["Seed"]!=cfg["Seed"]:
        raise ValueError("Previous freeze changed")
    return cfg,m.sha(CONFIG),ledger,groups,indices


@contextmanager
def run_lock():
    import msvcrt
    with (HERE/"Historical_Run.lock").open("a+b") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError("An existing historical optimization holds the run lock") from exc
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def run(workers):
    import hist_inputs
    cfg,digest,ledger,groups,indices=read_config()
    schema=m.read_json(FROZEN/FILES["schema"])
    input_tables=hist_inputs.read_input_tables()
    started=perf_counter()
    statuses=[]
    with np.load(FROZEN/FILES["matrix"],allow_pickle=False) as archive,threadpool_limits(limits=1):
        for case in cfg["Cases"]:
            task=case["Task"]
            ids=sorted({r for t,r in ledger if t==task})
            labels=pd.Series({r:float(ledger[task,r]["Target_Usable"]) for r in ids})
            defs=cfg["Family_Definitions"]["Classification" if task=="UL94_V0" else "Regression"]
            frames=hist_inputs.case_frames(case,{task:archive[task]},schema,ids,input_tables)
            baseline=hist_inputs.baseline_frame(task,ids,input_tables) if task!="UL94_V0" else None
            strata=hist_inputs.baseline_strata(task,ids,input_tables)
            print(f"TRAIN {task} rows={len(ids)} candidates={len(case['Search'])}",flush=True)
            completed=[]
            try:
                with joblib.parallel_config(backend="loky",inner_max_num_threads=1):
                    jobs=(joblib.delayed(run_outer)(case,frames,baseline,labels,indices[task],groups,strata,defs,
                                                    cfg["Seed"],o,digest) for o in SPLITS)
                    for fold in joblib.Parallel(n_jobs=workers,return_as="generator_unordered",max_nbytes=None)(jobs):
                        completed.append(fold["Outer_Fold"])
                        print(f"SAVED {task}/{fold['Outer_Fold']} failed={len(fold['Failed_Arms'])}",flush=True)
                state=dict(Task=task,Status="Saved",Outer_Folds=sorted(completed))
            except Exception as exc:
                state=dict(Task=task,Status="Held",Error=f"{type(exc).__name__}: {exc}",Outer_Folds=sorted(completed))
                print(f"HELD {task} {exc}",flush=True)
            statuses.append(state)
            m.save_json(HERE/"Historical_Run_Status.json",dict(Freeze_SHA256=digest,Workers=workers,
                         Cases=statuses,Wall_Seconds=round(perf_counter()-started,3)))
    print("HISTORICAL RUN FINISHED",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare",action="store_true")
    modes.add_argument("--check",action="store_true")
    modes.add_argument("--run-authorized",action="store_true")
    parser.add_argument("--workers",type=int,default=5,choices=range(1,6))
    args=parser.parse_args()
    if args.prepare:
        import hist_inputs
        if CONFIG.exists():
            raise FileExistsError("An existing freeze must not be overwritten")
        if (HERE/"Historical_Baseline_Eligibility.csv").exists() and (
                HERE/"Historical_Feature_Additions.csv").exists():
            hist_inputs.read_input_tables()
        else:
            hist_inputs.prepare_inputs()
        config=make_config()
        config["Frozen_At"]=datetime.now(timezone.utc).isoformat(timespec="seconds")
        m.save_json(CONFIG,config)
        print(f"FROZEN {len(config['Cases'])} cases, SHA256 {m.sha(CONFIG)}",flush=True)
    elif args.check:
        cfg,digest,*_=read_config()
        print(f"PASS {len(cfg['Cases'])} cases, SHA256 {digest}; no fits",flush=True)
    else:
        with run_lock():
            run(args.workers)

