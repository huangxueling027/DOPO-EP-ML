"""Freeze and execute narrowly scoped HC03/04 protocols."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"V6_Numerical_Stability_Correction"))
import stability_runner as stable
from hc03_setup import historical_review, h

FREEZE=HERE/"HC04_Search_Freeze.json"
WEIGHTS=[0.,.25,.5,.75,1.]
URGENCY=("Tg","LOI","UL94_V0","PHRR","THR","TS_MPa","Delta_THR","FS_MPa","Delta_LOI","Char_yield",
         "Delta_PHRR","Delta_CY")
MIXED="Eligible_Matched_Baseline_Or_Independent_No_Measurement_Fallback"
MEASURE="Matched_Measurement_Or_Neutral_Missing_Baseline"
NO_B="No_Measured_Baseline"
CLASS="Classification_Probabilities_No_Measured_Baseline"
OUTER=tuple(str(i) for i in range(1,6))


def menu_for(case, path, families, mode="mask", take_n=None):
    """Pick a small pre-existing family menu without reading any per-outer winner."""
    native=[c for c in case["Menu"] if c["Path"]==path and c["Transform"]==
            ("relative" if path=="RelativeDelta" else "native")]
    choices=[]
    for fam in families:
        candidates=[c for c in native if c["Family"]==fam and c["Option"]==0]
        if not candidates:
            candidates=[c for c in native if c["Family"]==fam]
        if candidates:
            ranked=sorted(candidates,key=lambda c:(not c["ID"].startswith("Prev"),
                          c["K"]!=case["Fixed_K"],c["View"]!=case["View"],c.get("Shrink",1.)!=1.,c["ID"]))
            choices.append({**ranked[0],"Mode":mode})
    return choices[:take_n] if take_n else choices


def source_candidate(spec, option, definitions, prefix, path, source):
    """Preserve the registered estimator exactly when folding two prior dictionaries together."""
    choices=definitions[spec["Family"]]
    if option not in choices:
        choices.append(option)
    return dict(ID=prefix+spec["ID"],View=spec["View"],K=spec["K"],Family=spec["Family"],
                Option=choices.index(option),Path=path,Transform="native",Mode="mask_support",Provenance=source)


def set_protocols(cfg):
    targeted=h.read_json(h.SPECS["Targeted"][0]/"Targeted_Search_Freeze.json")
    historical=h.read_json(h.SPECS["Historical"][0]/"Search_Freeze.json")
    j_cfg=h.read_json(h.SPECS["J"][0]/"Refinement_Freeze.json")
    targets={}
    for case in cfg["Cases"]:
        t=case["Task"]
        defs=cfg["Family_Definitions"]["Classification" if t=="UL94_V0" else "Regression"]
        no_b=menu_for(case,"Fallback",("GBDT","ExtraTrees","Ridge","RF","XGB"),mode="mask_support",take_n=2)
        tree=("GBDT","ExtraTrees","RF","XGB","LGBM","Ridge")
        prot={}
        def add(name,direct,known=(),scene=NO_B):
            if not direct or name in prot:
                raise ValueError(f"Invalid candidate set {t}/{name}")
            prot[name]=dict(Direct=list(direct),Known=list(known),Scenario=scene)
        def conditional(name,path,mode="mask",families=tree):
            known=menu_for(case,path,families,mode=mode,take_n=2)
            if not known:
                raise ValueError(f"No registered candidate for {t}/{path}")
            add(name,no_b,known,MIXED)
        pair=[]
        if t=="LOI":
            prior=next(c for c in historical["Cases"] if c["Task"]==t)
            keep=["C021","C057"]
            old=[]
            for cid in keep:
                p=prior["Registry"][cid]
                old.append(source_candidate(p,historical["Family_Definitions"]["Regression"][p["Family"]][p["Option"]],
                                            defs,"LOIH_","H","Historical H3 lawful baseline block via HC guard"))
            add("Historical_Input_Compatible",old,scene=MEASURE)
            add("Derived_Conditional",menu_for(case,"D",("GBDT","ExtraTrees","XGB"),"mask_support",2),scene=MEASURE)
            primary="Derived_Conditional"
        elif t=="UL94_V0":
            target=next(c for c in targeted["Cases"] if c["Task"]==t and c["Cohort"]=="Core")
            needed={"C025","C004","C005","B044"}
            pool=[c for c in target["Candidates"] if c["ID"] in needed]
            assert len(pool)==4 and needed<=set(target["Arms"]["C"]["Candidate_IDs"])
            archive=[source_candidate(c,targeted["Family_Definitions"]["Classification"][c["Family"]][c["Option"]],
                                      defs,"UC_","UL94","Targeted C registered candidate menu subset") for c in pool]
            j_case=next(c for c in j_cfg["Cases"] if c["Task"]==t)
            jd=j_case["Registry"]["J005"]
            j_option=j_cfg["Family_Definitions"]["Classification"][jd["Family"]][jd["Option"]]
            alternate=[source_candidate(jd,j_option,defs,"UJ_","UL94","J4 AP registered GBDT profile")]
            alternate+=menu_for(case,"UL94",("ExtraTrees","Logistic"),"mask_support",2)
            add("Targeted_C_Profiles",archive,scene=CLASS)
            add("J4_AP_Lineage_Profiles",alternate,scene=CLASS)
            pair=list(prot)
        elif t=="PHRR":
            conditional("Residual_R2","R2",families=("GBDT","XGB","LGBM","Ridge"))
            conditional("Residual_R1","R1",families=("GBDT","XGB","LGBM","Ridge"))
            pair=list(prot)
        elif t=="THR":
            conditional("Calibrated_Residual_R3","R3")
            conditional("Matched_Direct","C")
            primary="Calibrated_Residual_R3"
        elif t=="Tg":
            conditional("Support_Residual_R3","R3","mask_support",("GBDT","XGB","Ridge"))
            conditional("Support_Residual_R1","R1","mask_support",("GBDT","XGB","Ridge"))
            pair=list(prot)
        elif t=="TS_MPa":
            conditional("Stable_Residual_R1","R1","mask_support")
            conditional("Stable_Conditional_D","D","mask_support")
            primary="Stable_Residual_R1"
        elif t=="FS_MPa":
            conditional("Residual_R3","R3")
            conditional("Conditional_C","C")
            primary="Residual_R3"
        elif t=="Delta_LOI":
            add("Matched_C_Protected",menu_for(case,"C",tree,"mask_support",2),scene=MEASURE)
            add("Direct_Delta",no_b)
            primary="Matched_C_Protected"
        elif t=="Delta_THR":
            source=[{**c,"Mode":"mask_support"} for c in case["Menu"] if c["ID"].startswith("Prev_D_")]
            assert len(source)==3
            add("J2_Derived_Compatible",source,scene=MEASURE)
            conditional("Conditional_Relative","RelativeDelta","mask_support")
            primary="J2_Derived_Compatible"
        elif t=="Delta_PHRR":
            conditional("Conditional_Relative","RelativeDelta","mask_support")
            add("Direct_Delta",no_b)
            primary="Conditional_Relative"
        elif t=="Char_yield":
            add("Direct_CY700",no_b)
            add("Conditional_CY700",menu_for(case,"C",("GBDT","LGBM","Ridge"),"mask_support",2),scene=MEASURE)
            primary="Conditional_CY700"
        elif t=="Delta_CY":
            add("Direct_Delta_CY",no_b)
            add("Matched_Delta_CY",menu_for(case,"C",tree,"mask_support",2),scene=MEASURE)
            primary="Matched_Delta_CY"
        else:
            raise ValueError(f"Unknown task {t}")
        all_candidates={x["ID"]:x for branches in prot.values() for b in ("Direct","Known") for x in branches[b]}
        case["Registry"].update(all_candidates)
        cases=list(all_candidates.values())
        for c in cases:
            if c["Family"]=="SVC" or c["K"] is not None and not isinstance(c["K"],int):
                raise ValueError(f"Incompatible candidate menu entry {t}/{c['ID']}")
        targets[t]=dict(Protocols=prot,Pair=pair,Weights=WEIGHTS,Primary="Selected_Fusion" if pair else primary,
                        Priority=URGENCY.index(t)+1,
                        Classification_Cutoff=.5 if t=="UL94_V0" else None)
    return targets


def configure_old_baseline(data,raw):
    if data.task=="LOI":
        base=stable.jh.baseline_frame(data.task,list(data.labels.index),raw)
        cols={stable.h.BASELINE:"J2_Matched_Baseline",
              **{name:name.removesuffix("_Available")+"_Available" for name in stable.jh.BASE_FLAGS}}
        data.extras["H"]=base.rename(columns=cols)
        if not data.extras["H"]["J2_Matched_Baseline"].equals(data.baseline):
            raise ValueError("Historic baseline provenance differs from the approved exposure contract")


def split_arrays(data,ids,num,seed,need_b):
    """Choose member lists based on groups and prospective support, without fitting a model."""
    if len({data.groups[r] for r in ids})<num:
        raise ValueError(f"Not enough distinct groups for {data.task}")
    groups=np.array([data.groups[r] for r in ids])
    y=data.labels.loc[ids].to_numpy() if data.classified else (
      data.baseline.loc[ids].notna().astype(int).to_numpy() if need_b else np.zeros(len(ids)))
    for attempt in range(31):
        if attempt==30 or not data.classified and not need_b:
            splitter=GroupKFold(n_splits=num)
        else:
            splitter=StratifiedGroupKFold(n_splits=num,shuffle=True,random_state=seed+attempt)
        folds=[]
        for tr,va in splitter.split(np.zeros(len(ids)),y,groups):
            train=[ids[i] for i in tr]
            held=[ids[i] for i in va]
            if data.classified and (set(y[tr])!={0.,1.} or set(y[va])!={0.,1.}):
                break
            if need_b and not data.classified and (
                    int(y[tr].sum())<8 or len(set(groups[tr][y[tr]==1]))<3 or not y[va].any()):
                break
            if set(groups[tr]) & set(groups[va]):
                raise ValueError("Group crosses new meta or tuning members")
            folds.append([train,held])
        if len(folds)==num:
            return folds
    raise ValueError(f"No legal meta partition for {data.task}/{seed}")


def make_partitions(data,task_spec,seed):
    use_b=any(p["Known"] for p in task_spec["Protocols"].values())
    result={}
    for outer in OUTER:
        tr,te=stable.split(data,outer)
        independent=split_arrays(data,tr,3,seed+100*int(outer),use_b)
        final=[list(stable.split(data,outer,i)) for i in OUTER]
        meta=[dict(ID=str(i),Train=a,Held=b,Tune=split_arrays(data,a,3,seed+100*int(outer)+10*i,use_b))
              for i,(a,b) in enumerate(independent,1)]
        result[outer]=dict(Outer_Train=tr,Outer_Test=te,Final_Inner=final,Meta=meta)
    return result


def cap(data,spec,parts):
    options={c["ID"]:c for menu in spec["Protocols"].values() for role in ("Direct","Known") for c in menu[role]}
    for menu in spec["Protocols"].values():
        for role in ("Direct","Known"):
            for spec_ in menu[role]:
                if options[spec_["ID"]]!=spec_:
                    raise ValueError("The same candidate ID has competing input contracts")
    def cost(c): return stable.fit_cost(data,c,outer=True)
    using_meta=bool(spec["Pair"]) or spec.get("Run_Meta",False)
    tunes=(sum(len(f["Tune"]) for f in parts["Meta"]) if using_meta else 0)+len(parts["Final_Inner"])
    refits=(len(parts["Meta"]) if using_meta else 0)+1
    tuning_cap=tunes*sum(cost(c) for c in options.values())
    refit_cap=refits*sum(max(map(cost,menu[r])) for menu in spec["Protocols"].values()
                         for r in ("Direct","Known") if menu[r])
    calibration_cap=refits*len(spec["Protocols"]) if data.classified else 0
    return dict(Planned_Max=tuning_cap+refit_cap+calibration_cap,Tune_Upper=tuning_cap,Refit_Upper=refit_cap,
                Unique_Menu_Candidates=len(options),Calibrator_Fits=calibration_cap)


def baseline_mem(data,parts):
    """Export exact meta/tuning/outer member tags and relevant non-target covariates."""
    rows=[]
    for o,partition in parts.items():
        def emit(ids,level,role,meta="",tune=""):
            rows.extend(dict(Task=data.task,Outer_Fold=o,Level=level,Meta_Fold=meta,Tune_Fold=tune,Role=role,
                            Record_ID=r,Group_B_ID=data.groups[r],Baseline_Tier=data.strata[r],
                            Target_Class=int(data.labels[r]) if data.classified else "") for r in ids)
        emit(partition["Outer_Train"],"Outer","Train")
        emit(partition["Outer_Test"],"Outer","Held")
        for i,(tr,va) in enumerate(partition["Final_Inner"],1):
            emit(tr,"Original_Inner","Train",tune=str(i))
            emit(va,"Original_Inner","Held",tune=str(i))
        for f in partition["Meta"]:
            emit(f["Train"],"Meta","Train",f["ID"])
            emit(f["Held"],"Meta","Held",f["ID"])
            for i,(tr,va) in enumerate(f["Tune"],1):
                emit(tr,"Meta_Tune","Train",f["ID"],str(i))
                emit(va,"Meta_Tune","Held",f["ID"],str(i))
    return rows


def domain_coverage(d):
    seen={}
    for frame in d.frames.values():
        for col in frame:
            if col in seen or col.endswith("_Unknown"):
                continue
            if (col.startswith(("FR_Theoretical_","DMA_","TGA_Atmosphere_","TGA_Heating","Curing_Class"))
                or col in {"Heat_Flux_kW_m2","Thickness_mm","Loading_wtPct","TS_Loading_Rate_mm_min",
                           "FS_Loading_Rate_mm_min","Cure_Temp_C"}):
                seen[col]=frame[col]
    if d.baseline is not None:
        seen["Legally_Matched_Baseline"]=d.baseline
    rows=[]
    for col,series in seen.items():
        observed=series.notna()
        if col.startswith(("DMA_Mode_","TGA_Atmosphere_")):
            observed=series.eq(1.)
        rows.append(dict(Task=d.task,Feature=col,Known_or_Present=int(observed.sum()),Total=len(series),
                         Groups_With_Values=len({d.groups[i] for i in series.index[observed]}),
                         Source="Frozen core frames or authorized baseline registry",
                         New_Covariate="No"))
    return rows


def protect_dependencies():
    for name,(path,prefix,freeze) in h.SPECS.items():
        archive=path/f"{prefix}_Artifacts_SHA256.csv"
        receipt=path/f"{prefix}_Run_Receipt.json"
        h.bind(archive)
        bound={x.get("Path",x.get("File")):x["SHA256"] for x in h.records(archive)}
        content=h.read_json(receipt)
        h.bind(receipt,bound[receipt.name])
        h.bind(path/freeze,content[h.RECEIPT_KEYS[name]])
    # Before calculations bind the exact preprocessed feature and split inputs, excluding external labels.
    for name in ("V6_Final_Fold_Membership.csv","V6_Final_Task_Eligibility.csv","V6_Final_Feature_Matrices.npz",
                 "V6_Final_Feature_Matrix_Schema.json","V6_Final_Task_Feature_Values.csv","data_v6_final_frozen.csv"):
        h.bind(h.FROZEN/name)


def prepare():
    if FREEZE.exists():
        raise FileExistsError("The preregistration already exists")
    import hc03_tg
    historical_review(stable.csv_file)
    protect_dependencies()
    cfg,ledger,groups,membership,integrated_hashes=stable.parent_inputs()
    tasks=set_protocols(cfg)
    parts,mem,coverage={},[],[]
    stability_manifest=stable.HERE/"Stability_Artifacts_SHA256.csv"
    stability_hashes={r["Path"]:r["SHA256"] for r in h.records(stability_manifest)}
    raw=stable.jh.read_input_tables()
    for data in stable.cases(cfg,ledger,groups,membership):
        name=data.task
        configure_old_baseline(data,raw)
        spec=tasks[name]
        fold_plan=make_partitions(data,spec,cfg["Seed"])
        parts[name]=fold_plan
        spec["Budget"]={o:cap(data,spec,contract) for o,contract in fold_plan.items()}
        mem+=baseline_mem(data,fold_plan)
        coverage+=domain_coverage(data)
        if name=="Tg":
            tg=hc03_tg.prepare(data,stability_hashes)
        print(f"PLANNED {name} 5 folds cap={sum(b['Planned_Max'] for b in spec['Budget'].values())}",flush=True)
    maximum=sum(x["Planned_Max"] for t in tasks.values() for x in t["Budget"].values())+tg["Planned_Max"]
    if maximum>8000:
        raise ValueError(f"Budget cap {maximum} exceeds 8,000")
    stable.csv_file(HERE/"HC04_Meta_Fold_Membership.csv",mem)
    stable.csv_file(HERE/"HC04_Frozen_Covariate_Coverage.csv",coverage)
    bindings={k:v[1] for k,v in h.SOURCE_READ.items()}
    for path in (HERE/"HC04_Meta_Fold_Membership.csv",HERE/"HC04_Frozen_Covariate_Coverage.csv",
                 HERE/"HC03_Corrected_Research_Target_Gap.csv",HERE/"HC03_Compatibility_Resolution.csv",
                 *[HERE/f for f in ("hc04_run.py","hc04_engine.py","hc03_setup.py","hc03_tg.py")]):
        bindings[h.rel(path)]=h.digest(path)
    result=dict(Status="FROZEN_BEFORE_NEW_MODEL_FITS",Frozen_At=datetime.now(timezone.utc).isoformat(),
                Tasks=tasks,Partitions=parts,Tg=tg,Input_SHA256=bindings,
                Seed=cfg["Seed"],Family_Definitions=cfg["Family_Definitions"],
                Budget=dict(Planned_Max=maximum,Authorized_Max=8000,Tg_Max=tg["Planned_Max"]),
                Contracts=dict(Split="Existing 5 outer and existing inner held memberships. Three group-held meta folds per outer train; three nested tuning folds per meta train.",
                 Selection="Within legal training level. Original-unit pooled R2, classification Macro-F1 at fixed p>=0.5. For new UL94 each phase fits a sigmoid map on training-only group-held tune OOF; meta and outer fusion only use those calibrated probabilities.",
                 Reference="Older entire task protocols are explicit development controls. Meta menu entries are competitive candidates from announced historical parameter families. No historical per-outer winner is fixed in meta.",
                 Scenarios="Use eligible independently measured or archive-conditional baseline only. Available and historical tier flagged separately. No Neat own-target input. Delta base is a mathematical coupling; preserve labels.",
                 Physical="No added response clipping beyond inherited transforms. S1 masks throughout new menus; explicit train-support protection is selected before scoring. M07 isolated.",
                 Estimators="Budget counts all constituent fits, R3 affine maps and UL94 calibrators. Cache may reduce actual usage.",
                 Priorities=list(URGENCY)))
    stable.m.save_json(FREEZE,result)
    print(f"FROZEN {h.digest(FREEZE)} planned={maximum} Tg={tg['Planned_Max']}",flush=True)


def checked_freeze():
    f=h.read_json(FREEZE)
    for rel,digest in f["Input_SHA256"].items():
        if h.digest(h.ROOT/rel)!=digest:
            raise ValueError(f"Input differs from registered SHA256: {rel}")
    if f["Budget"]["Planned_Max"]>8000 or set(f["Tasks"])!=set(h.TASK_N):
        raise ValueError("Frozen scope exceeds authorization")
    return f,h.digest(FREEZE)


def run_job(data,mode,outer,spec,parts,digest):
    if mode=="Tg":
        import hc03_tg
        path=HERE/"HC03_Tg"/f"outer_{outer}"
        result=hc03_tg.run_fold(data,outer,spec,path,digest)
    else:
        import hc04_engine
        path=HERE/"Runs"/data.task/f"outer_{outer}"
        result=hc04_engine.run_fold(data,outer,spec,parts,path,digest)
    return outer,result["Budget"]["Actual_Fits"]


def run(workers):
    f,digest=checked_freeze()
    cfg,ledger,groups,parts,_=stable.parent_inputs()
    # Rebuild exact scoped views from frozen archive, including the two prior UL94 descriptor views.
    cfg["Family_Definitions"]=f["Family_Definitions"]
    for case in cfg["Cases"]:
        for menu in f["Tasks"][case["Task"]]["Protocols"].values():
            for c in menu["Direct"]+menu["Known"]:
                case["Registry"][c["ID"]]=c
    data={d.task:d for d in stable.cases(cfg,ledger,groups,parts)}
    raw=stable.jh.read_input_tables()
    for item in data.values():
        configure_old_baseline(item,raw)
    total=0
    status={}
    for mode,task in [("Tg","Tg"),*(("HC04",t) for t in URGENCY)]:
        values=joblib.Parallel(n_jobs=workers,return_as="generator_unordered",max_nbytes=None)(
            joblib.delayed(run_job)(data[task],mode,o,f["Tg"]["By_Outer"][o] if mode=="Tg" else f["Tasks"][task],
                                    None if mode=="Tg" else f["Partitions"][task][o],digest) for o in OUTER)
        status[mode+":"+task]={}
        for outer,cost in values:
            total+=cost
            if total>f["Budget"]["Planned_Max"]:
                raise ValueError("HC fit budget exceeded")
            print(f"SAVED {mode} {task}/{outer} counted_fits={cost}",flush=True)
            status[mode+":"+task][outer]=cost
            stable.m.save_json(HERE/"HC04_Run_Status.json",dict(Freeze_SHA256=digest,Actual_Fits=total,Completed=status))
    print(f"HC03/04 FITS SAVED {total}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--run-authorized",action="store_true")
    mode.add_argument("--targets-only",action="store_true")
    parser.add_argument("--workers",type=int,default=5,choices=range(1,6))
    args=parser.parse_args()
    with threadpool_limits(limits=1),joblib.parallel_config(backend="loky",inner_max_num_threads=1):
        if args.targets_only:
            if FREEZE.exists():
                raise FileExistsError("The corrected target file is already frozen")
            historical_review(stable.csv_file)
        elif args.prepare:
            prepare()
        elif args.check:
            cfg,sha=checked_freeze()
            print("FREEZE_CHECKED",sha,cfg["Budget"])
        else:
            old=stable.HERE
            stable.HERE=HERE
            try:
                with stable.run_lock():
                    stable.HERE=old
                    run(args.workers)
            finally:
                stable.HERE=old
