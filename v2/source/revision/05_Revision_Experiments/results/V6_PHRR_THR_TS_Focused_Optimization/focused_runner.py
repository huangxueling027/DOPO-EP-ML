"""Frozen PHRR/THR/TS controls and group-isolated baseline reconstruction."""
import argparse
from dataclasses import dataclass
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
ROOT = RESULTS.parents[2]
STABLE = RESULTS/"V6_Numerical_Stability_Correction"
MI = RESULTS/"V6_Material_Information_Enhancement/MI02P1_MI03_MI04"
HC = RESULTS/"V6_Historical_Champion_Integration/HC03_HC04"
HIST = RESULTS/"V6_Historical_Config_Nested_Optimization"
FROZEN = RESULTS/"V6_Final_Frozen_Modeling_Data"
sys.path[:0] = [str(MI),str(STABLE)]
TASKS = ("PHRR","THR","TS_MPa")
CAPS = dict(zip(TASKS,(800,900,700)))
SIZES = dict(zip(TASKS, ((406,108),(397,106),(256,60))))
SEED = 42
NEAT_CORE = ("Cure_Temp_C","Cure_Temp_Unknown","Curing_Class_AromaticDiamine","Curing_Class_Anhydride",
             "Curing_Identity_Unknown","Curing_Present","Curing_Absent","Curing_Presence_Unknown",
             "Curing_Structure_Unknown","Thickness_mm","Thickness_mm_Unknown","Heat_Flux_kW_m2",
             "Heat_Flux_kW_m2_Unknown","TS_Loading_Rate_mm_min","TS_Loading_Rate_mm_min_Unknown")
MATERIAL = ("MI_Matrix_Resin_Class","MI_Curing_Mass_Per_100_Resin","MI_Cure_Isothermal_Dwell_h")
CONTROLS = {
    "PHRR": (("A_MI03_Control","MI","A",""),("A_MI03_Material","MI","B",""),("A_Stability_R2","Stability","R2","S1_Mask")),
    "THR": (("A_MI03_Control","MI","A",""),("A_MI03_Material","MI","B",""),("A_Stability_R3","Stability","R3","S1_Mask")),
    "TS_MPa": (("A_HC04_Stable_Residual_R1","HC04","Stable_Residual_R1",""),
               ("A_MI03_Control","MI","A",""),("A_MI03_Material","MI","B",""),
               ("A_Simple_Residual","Stability","Mean_Residual_Correction","S3_StableFallback")),
}


def read(path, **kwargs):
    return pd.read_csv(path,encoding="utf-8-sig",low_memory=False,**kwargs)


def sha(path):
    with path.open("rb") as h:
        return file_digest(h,"sha256").hexdigest()


def rel(path):
    return path.resolve().relative_to(ROOT).as_posix()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, body):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(body,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)


def save_csv(name, rows):
    path=OUT/name
    temp=path.with_suffix(path.suffix+".tmp")
    pd.DataFrame(rows).to_csv(temp,index=False,encoding="utf-8-sig")
    temp.replace(path)


def group_weights(groups):
    sizes=groups.map(groups.value_counts()).to_numpy(float)
    result=1/sizes
    return result/result.mean()


def scoped_folds(ids, groups):
    if groups.loc[ids].nunique()<3:
        raise ValueError("Three-group crossfit requires at least three groups")
    splits=[]
    for train,val in GroupKFold(3).split(ids,groups=groups.loc[ids].to_numpy()):
        a,b=[ids[i] for i in train],[ids[i] for i in val]
        assert not set(groups.loc[a]).intersection(groups.loc[b])
        splits.append((a,b))
    return splits


def route(first, specialist, mask):
    if not first.index.is_unique or not specialist.index.is_unique or not mask.index.is_unique:
        raise ValueError("A routing key was duplicated")
    expected=mask.reindex(first.index)
    if expected.isna().any() or set(first.index[expected])!=set(specialist.index):
        raise ValueError("Specialist predictions do not match the declared prediction-time route")
    result=first.copy()
    result.loc[specialist.index]=specialist
    return result


def effect_target(y, baseline, mode, weights=None, alpha=4.):
    y,b=np.asarray(y,float),np.asarray(baseline,float)
    if len(y)==0 or not np.isfinite(y).all() or not np.isfinite(b).all() or len(y)!=len(b):
        raise ValueError("A training decomposition requires finite paired inputs")
    state=dict(mode=mode)
    offset=b
    if mode=="calibrated":
        center=float(np.average(b,weights=weights))
        std=float(np.sqrt(np.average((b-center)**2,weights=weights)))
        z=(b-center)/max(std,1e-8)
        response_center=float(np.average(y,weights=weights))
        wt=np.ones(len(y)) if weights is None else weights
        slope=float(np.dot(wt*z,y-response_center)/(np.dot(wt,z**2)+alpha))
        state.update(center=center,std=max(std,1e-8),intercept=response_center,slope=slope,alpha=alpha)
        offset=response_center+slope*z
    answer=y-offset
    if mode=="relative":
        positive=b[b>0]
        state["floor"]=max(1e-8,.05*float(np.median(positive))) if len(positive) else 1.
        answer=answer/np.maximum(np.abs(b),state["floor"])
    if mode=="shrink":
        state["shrink"]=.65
    return answer,state


def effect_prediction(residual, baseline, state):
    p,b=np.asarray(residual,float),np.asarray(baseline,float)
    if state["mode"]=="calibrated":
        return state["intercept"]+state["slope"]*(b-state["center"])/state["std"]+p
    if state["mode"]=="relative":
        p=p*np.maximum(np.abs(b),state["floor"])
    return b+state.get("shrink",1.)*p


def recipe(key,family,view,k,weight=False,transform="native",material=False,**params):
    return dict(ID=key,Family=family,View=view,K=k,Group_Weights=weight,
                Transform=transform,Material=material,Parameters=params)


def menus(task):
    base=[
        recipe("B_Ridge","Ridge","base",None,True,alpha=10.),
        recipe("B_Ridge_Material","Ridge","base",None,True,material=True,alpha=10.),
        recipe("B_RF","RF","base",None,True,n_estimators=64,max_depth=4,min_samples_leaf=3,max_features=.8),
        recipe("B_ExtraTrees","ExtraTrees","base",None,False,n_estimators=64,max_depth=6,min_samples_leaf=3,max_features=.8),
        recipe("B_GBDT","GBDT","base",None,True,n_estimators=72,max_depth=2,min_samples_leaf=4,learning_rate=.04,loss="huber"),
    ]
    if task=="PHRR":
        base[3]=recipe("B_LGBM_Log","LGBM","base",None,False,"log1p",
                       n_estimators=72,num_leaves=9,max_depth=4,min_child_samples=5,learning_rate=.045,reg_lambda=2.)
    k=96 if task=="PHRR" else 64 if task=="TS_MPa" else 48
    direct=[
        recipe("U_GBDT","GBDT","compact",k,True,n_estimators=110,max_depth=2,min_samples_leaf=5,learning_rate=.045,loss="huber"),
        recipe("U_ET","ExtraTrees","descriptors",None,False,n_estimators=80,max_depth=8,min_samples_leaf=3,max_features=.75),
    ]
    if task=="PHRR":
        direct.append(recipe("U_LGBM_Log","LGBM","descriptors",None,False,"log1p",
                             n_estimators=112,num_leaves=13,max_depth=6,min_child_samples=6,learning_rate=.045,reg_lambda=2.))
    elif task=="TS_MPa":
        direct.append(recipe("U_Ridge","Ridge","compact",k,True,alpha=12.))
    conditional={
        "additive":[recipe("K_RF","RF","compact",k,n_estimators=80,max_depth=9,min_samples_leaf=3,max_features=.75),
                    recipe("K_GBDT_MAE","GBDT","descriptors",None,True,n_estimators=105,max_depth=2,min_samples_leaf=5,
                           learning_rate=.045,loss="absolute_error")],
        "relative":[recipe("K_GBDT_Rel","GBDT","compact",330 if task=="PHRR" else k,True,n_estimators=105,
                           max_depth=2,min_samples_leaf=5,learning_rate=.045,loss="huber")],
        "calibrated":[recipe("K_ET_Cal","ExtraTrees","compact",k,True,n_estimators=80,max_depth=8,
                             min_samples_leaf=3,max_features=.75)]
    }
    if task=="TS_MPa":
        del conditional["relative"]
    d=recipe("D_RF" if task=="TS_MPa" else "D_GBDT","RF" if task=="TS_MPa" else "GBDT","compact",k,True,
             **(dict(n_estimators=80,max_depth=7,min_samples_leaf=4,max_features=.75) if task=="TS_MPa" else
                dict(n_estimators=100,max_depth=2,min_samples_leaf=5,learning_rate=.045,loss="huber")))
    return dict(Base=base,Direct=direct,Conditional=conditional,Decomposition=d)


@dataclass
class TaskData:
    task: str
    case: object
    stable: object
    meta: pd.DataFrame
    base_frame: pd.DataFrame
    material: pd.DataFrame
    roles: pd.DataFrame

    @property
    def y(self):
        return self.case.labels

    @property
    def g(self):
        return self.meta.Group_B_ID


def material_role(frozen, values):
    label=frozen.Role.fillna("")
    zero=values.Loading_wtPct.eq(0)&values.Main_Absent.eq(1)&values.Co_Absent.eq(1)
    active=values.Loading_wtPct.gt(0)&(values.Main_Present.eq(1)|values.Co_Present.eq(1))
    semantic=label.replace("","Role_Unresolved")
    semantic=semantic.mask(label.eq("")&zero,"Neat").mask(label.eq("")&active,"Modified")
    source=pd.Series("Frozen_Explicit",index=label.index)
    source=source.mask(label.eq("")&zero,"Known_Zero_And_Both_Roles_Absent")
    source=source.mask(label.eq("")&active,"Known_Positive_And_Actual_FR_Present")
    source=source.mask(semantic.eq("Role_Unresolved"),"No_Positive_Or_Zero_Role_Proof")
    return semantic,source


def sources():
    import stability_runner as stable
    cfg,ledger,groups,splits,_=stable.parent_inputs()
    v=read(FROZEN/"V6_Final_Task_Feature_Values.csv")
    v=v[v.Formal_Admission.eq("Yes")].set_index(["Task","Record_ID"])
    f=read(FROZEN/"V6_Final_Task_Eligibility.csv")
    f=f[f.Formal_Admission.eq("Yes")].set_index(["Task","Record_ID"])
    base=read(HIST/"Historical_Baseline_Eligibility.csv").set_index(["Task","Record_ID"])
    mat=read(MI/"MI02P1_Updated_Material_Features.csv").set_index(["Task","Record_ID"])
    assert len(f)==4186 and len(groups)==599 and len(set(groups.values()))==121
    data={}
    for d in stable.cases(cfg,ledger,groups,splits):
        t=d.task
        if t not in TASKS:
            continue
        ids=list(d.labels.index)
        x=f.loc[t].reindex(ids)
        vv=v.loc[t].reindex(ids)
        bb=base.loc[t].reindex(ids)
        assert (len(ids),x.Group_B_ID.nunique())==SIZES[t]
        assert np.allclose(x.Target_Usable,d.labels,equal_nan=False)
        assert np.allclose(bb.Baseline_Value,d.baseline,equal_nan=True)
        x=x[["Group_B_ID","Role","Unit","Target_Usable"]].rename(columns={"Role":"Frozen_Role"}).copy()
        x["Role"],x["Role_Source"]=material_role(f.loc[t].reindex(ids),vv)
        x["Baseline"]=bb.Baseline_Value
        x["Baseline_Stratum"]=bb.Evidence_Stratum
        x["Comparator_ID"]=bb.Baseline_Record_ID.fillna("")
        x["Pair_Tier"]=bb.Prior_Evidence_Tier
        assert not x.loc[x.Role.eq("Neat"),"Baseline"].notna().any()
        assert not x.Baseline_Stratum.isna().any()
        x["Nominal_Matrix_Context"]=vv.Curing_Present.eq(1)&vv.Curing_Structure_Unknown.eq(0)
        if t in {"THR","PHRR"}:
            x["Nominal_Matrix_Context"] &= vv.Heat_Flux_kW_m2.gt(0)&vv.Thickness_mm.gt(0)
        x["Explicit_Effect_Pair"]=[
            bool(row.Role=="Modified" and row.Baseline_Stratum in {"Strict_Preknown","Historical_Conditional"}
                 and np.isfinite(row.Baseline) and row.Pair_Tier in {"Frozen_Absolute_Or_Delta_Pair_Ledger","Frozen_Pred_B_Approval"}
                 and row.Comparator_ID in x.index and x.at[row.Comparator_ID,"Role"]=="Neat"
                 and groups[row.Comparator_ID]==groups[rid] and row.Comparator_ID!=rid)
            for rid,row in x.iterrows()]
        raw=d.masked["descriptors"].reindex(ids)
        names=[name for name in raw if name.startswith("Curing_RDKit_") or name in NEAT_CORE]
        if t=="TS_MPa":
            names=[name for name in names if not name.startswith(("Heat_Flux","Thickness"))]
        assert names and all(not name.startswith(("Main_","Co_","FR_")) for name in names)
        legalmat=mat.loc[t].reindex(ids)
        af=pd.DataFrame({"J2_Focus_Role_Neat":x.Role.eq("Neat").astype(float),
                         "J2_Focus_Role_Modified":x.Role.eq("Modified").astype(float),
                         "J2_Focus_Role_Unresolved":x.Role.eq("Role_Unresolved").astype(float)},index=ids)
        data[t]=TaskData(t,d,stable,x,raw[names],legalmat,af)
    assert set(data)==set(TASKS)
    return data


def digest_manifest(path,manifest):
    for row in read(manifest).itertuples(index=False):
        if (manifest.parent/row.Path).resolve()==path.resolve():
            assert sha(path)==row.SHA256,path
            return row.SHA256
    raise ValueError(f"Manifest missing accepted artifact {path}")


def bind_inputs():
    entries={}
    stages=[
        (FROZEN,"V6_Final_Artifacts_SHA256.csv",("V6_Final_Fold_Membership.csv","V6_Final_Task_Eligibility.csv",
          "data_v6_final_frozen.csv","V6_Final_Feature_Matrices.npz","V6_Final_Task_Feature_Values.csv",
          "Group_B_Final_Membership.csv")),
        (MI,"MI_Updated_Artifacts_SHA256.csv",("MI03_MI04_OOF.csv","MI02P1_Updated_Material_Features.csv",
          "MI02P1_New_Evidence_Registry.csv","MI04_12_Task_Comparison.csv","MI03_Search_Freeze.json")),
        (STABLE,"Stability_Artifacts_SHA256.csv",("Stability_OOF.csv","stability_runner.py",
          "stability_descriptor.py","stability_preprocessor.py")),
        (HC,"HC04_Artifacts_SHA256.csv",("HC04_OOF.csv",)),
        (HIST,"Historical_Artifacts_SHA256.csv",("Historical_Baseline_Eligibility.csv",)),
    ]
    for folder,manifest,files in stages:
        for name in files:
            path=folder/name
            entries[rel(path)]=digest_manifest(path,folder/manifest)
    entries[rel(Path(__file__))]=sha(Path(__file__))
    return entries


def subset(ids,mask):
    return [r for r in ids if bool(mask.loc[r])]


def split_partition(data,outer,inner=None):
    return data.stable.split(data.case,str(outer),None if inner is None else str(inner))


def precise_budget(menu, named_pairs):
    conditional=sum(len(options) for options in menu["Conditional"].values())
    common=len(menu["Base"])+3*len(menu["Direct"])+conditional+1
    components=4 if named_pairs else 2  # D estimators, including one crossfit affine calibration
    inner=common+components+3
    outer=2+3+len(menu["Conditional"])+1+components
    return dict(Inner_Per_Split=inner,Outer_Per_Fold=outer,Planned_Maximum=5*(5*inner+outer))


def freeze():
    artifacts=bind_inputs()
    data=sources()
    tasks={}
    rows=[]
    for t,d in data.items():
        spec=menus(t)
        valid=d.meta
        named=bool(valid.Explicit_Effect_Pair.any())
        local=precise_budget(spec,named)
        assert local["Planned_Maximum"]<=CAPS[t]
        tasks[t]=dict(Menu=spec,Named_Deposition_Pairs=named,Budget=local,Cap=CAPS[t])
        for rid,r in valid.iterrows():
            rows.append(dict(Task=t,Record_ID=rid,Group_B_ID=r.Group_B_ID,Role=r.Role,Frozen_Role=r.Frozen_Role,
                             Role_Source=r.Role_Source,Measured_Stratum=r.Baseline_Stratum,
                             Matched_Control=r.Comparator_ID,Matched_Evidence_Tier=r.Pair_Tier,
                             Legal_Conditional=pd.notna(r.Baseline),Neat_Model_Training_Eligible=r.Role=="Neat",
                             Named_Independent_D1_D2_Target=r.Explicit_Effect_Pair,
                             Nominal_Matrix_Inference_Context=r.Nominal_Matrix_Context,
                             Neat_Model_Columns=json.dumps(d.base_frame.columns.to_list()),
                             Material_Optional_Columns="|".join(MATERIAL),
                             Scope="Predicted matrix is a nominal formulation-context surrogate; it is not a measured match."))
        for outer in range(1,6):
            splits=[split_partition(d,outer)]+[split_partition(d,outer,i) for i in range(1,6)]
            for train,test in splits:
                assert d.g.loc[subset(train,valid.Role.eq("Neat"))].nunique()>=3
                assert d.g.loc[subset(train,valid.Role.eq("Modified"))].nunique()>=3
                assert d.g.loc[subset(train,valid.Baseline.notna())].nunique()>=3
                if named:
                    assert d.g.loc[subset(train,valid.Explicit_Effect_Pair)].nunique()>=3
            for train,_ in splits[1:]:
                for left,right in scoped_folds(train,d.g):
                    assert d.g.loc[subset(left,valid.Role.eq("Neat"))].nunique()>=3
                    assert set(d.g.loc[left]).isdisjoint(d.g.loc[right])
    total=sum(v["Budget"]["Planned_Maximum"] for v in tasks.values())
    assert total<=2400
    body=dict(Version="Focused_PHRR_THR_TS_v1",Tasks=tasks,Milestone="Frozen_Before_New_Fit",
              Seed=SEED,Fits_Upper_Bound=total,Ceiling=2400,Source_SHA256=artifacts,
              Selection="Maximum pooled original-unit R2 of inner predictions, stable frozen ordering on ties. Group weighting only for candidate training. Final no-measured selector competes only no-measured arms.",
              Crossfit="One fixed Ridge (alpha 10, group weights, core Neat recipe). Within each original inner train, 3 GroupKFold blocks make fit-scope-only baseline predictions. For outer train reuse same fixed Ridge on the original 5 inner-training partitions. Each predicted row's whole group is held at that level; final held base uses original outer train Neat only.",
              Baseline="B routes to Neat identified by frozen role or zero loading plus both roles absent. Positive recovered blanks require actual present FR. D inference does not consume a measured baseline. C conditional may consume an explicitly eligible historical-conditional or strict baseline. All other samples have baseline-free coverage.",
              Residual="PHRR/THR application of D additive/relative uses fold-local observed modified minus measured baseline from named same-group pair ledger, evaluated only in known nominal contexts. TS has no named pairs and runs crossfit calibrated prediction only; no new Delta_TS. Relative floor is 5% of train-positive baseline median. No group or IDs are predictors.",
              Safety="Retain atom role masks, S1 disconnected shape mask and S2 train-support limit. Original label units for selection and metrics. Raw negative nominal matrix predictions are retained in crossfit receipts; a nonnegative baseline input is used in reconstruction consistently. No final performance clipping.",
              DMT="THR provisional development on frozen historical targets. DMT issue logged independently.",
              Decision="Protect all historic arms. No claim of independent validation. No external label access.")
    file=OUT/"F04_Search_Freeze.json"
    if file.exists():
        assert load(file)==body,"Existing freeze differs"
    else:
        save_json(file,body)
    save_csv("F03_Baseline_Model_Contract.csv",rows)
    print("Pre-fit bound:",total,{t:v["Budget"] for t,v in tasks.items()},
          {t:int(d.meta.Explicit_Effect_Pair.sum()) for t,d in data.items()},flush=True)


class FitLedger:
    def __init__(self,path,fingerprint,limit):
        self.path=path
        self.fingerprint=fingerprint
        self.limit=limit
        prior=load(path) if path.exists() else dict(Freeze=fingerprint,Entries=[])
        assert prior["Freeze"]==fingerprint
        self.entries=prior["Entries"]

    def count(self,phase,branch,candidate,kind="Estimator"):
        if len(self.entries)>=self.limit:
            raise RuntimeError("Task's frozen fit budget reached")
        self.entries.append(dict(Phase=phase,Branch=branch,Candidate=candidate,Kind=kind))
        save_json(self.path,dict(Freeze=self.fingerprint,Entries=self.entries))


def get_estimator(spec):
    family=spec["Family"]
    params=spec["Parameters"]
    if family=="Ridge":
        return Ridge(**params)
    tree={"RF":RandomForestRegressor,"ExtraTrees":ExtraTreesRegressor}
    if family in tree:
        return tree[family](random_state=SEED,n_jobs=1,**params)
    if family=="GBDT":
        return GradientBoostingRegressor(random_state=SEED,**params)
    if family=="LGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=SEED,n_jobs=1,verbosity=-1,**params)
    raise ValueError(f"Unexpected family {family}")


def material_extras(data,ids):
    m=data.material
    source=m.MI_Matrix_Resin_Class
    support=source.loc[ids].dropna()
    observed={v for v,s in support.groupby(support) if data.g.loc[s.index].nunique()>=2}
    categories=sorted(observed & {"DGEBA","TGDDM","DOPO_Derived_Epoxy"})
    columns={f"Foc_Resin_{c}":source.eq(c).astype(float).where(source.isin(categories)) for c in categories}
    for c in MATERIAL[1:]:
        values=m.loc[ids,c].dropna()
        if values.nunique()>1 and data.g.loc[values.index].nunique()>=3:
            columns[f"J2_Focus_{c}"]=pd.to_numeric(m[c],errors="raise")
    return pd.DataFrame(columns,index=m.index),categories


def assert_separated(data,train,held):
    assert len(set(train))==len(train) and len(set(held))==len(held)
    if set(data.g.loc[train]).intersection(data.g.loc[held]):
        raise ValueError("Group-B leakage")


class Trial:
    def __init__(self,data,train,held,phase,folder,ledger,outer=False):
        self.data,self.train,self.held=data,train,held
        self.phase,self.folder,self.ledger,self.outer=phase,folder,ledger,outer
        self.cache={}
        self.details={}
        self.proofs=[]
        assert_separated(data,train,held)

    def estimate(self,spec,branch,fit,held,target=None,extras=None,state=None):
        d=self.data
        assert_separated(d,fit,held)
        name=f"{branch}__{spec['ID']}"
        frame=d.base_frame if spec["View"]=="base" else d.case.masked[spec["View"]]
        y=d.y.loc[fit] if target is None else pd.Series(target,index=fit,dtype=float)
        if spec["Transform"]=="log1p":
            assert y.ge(0).all()
            y=np.log1p(y)
        key=(spec["View"],tuple(fit),tuple(held),y.to_numpy().tobytes())
        if key not in self.cache:
            self.cache[key]=d.stable.h.fit_features(frame,fit,held,y,False)
        assert not set(frame.columns).intersection({"Target","Group_B_ID","Record_ID","DOI","Baseline"})
        context=extras
        categories=[]
        if spec["Material"]:
            context,categories=material_extras(d,fit)
        x,xh,names,semantic,prep=d.stable.j.make_arrays(frame,context,fit,held,y,False,spec["K"],shared=self.cache[key])
        x=pd.DataFrame(x,index=fit,columns=names)
        xh=pd.DataFrame(xh,index=held,columns=names)
        orig=d.stable.actual_observations(frame,context,fit,names)
        origh=d.stable.actual_observations(frame,context,held,names)
        guard=d.stable.RobustSupport.fit(x,orig)
        x,_=guard.apply(x,orig,audit=False)
        xh,events=guard.apply(xh,origh,audit=True)
        self.ledger.count(self.phase,branch,spec["ID"])
        model=get_estimator(spec)
        w=group_weights(d.g.loc[fit]) if spec["Group_Weights"] else None
        model.fit(x.to_numpy(),y.to_numpy(),sample_weight=w)
        pred=model.predict(xh.to_numpy())
        if spec["Transform"]=="log1p":
            pred=np.expm1(pred)
        if not np.isfinite(pred).all():
            raise ValueError(f"Nonfinite estimates in {d.task}/{self.phase}/{name}")
        detail=dict(Candidate=spec["ID"],Branch=branch,Family=spec["Family"],View=spec["View"],
                    Parameters=spec["Parameters"],Configured_K=spec["K"],
                    Effective_K=len(prep["Core_Columns"])-len(semantic),Input_Dimensions=len(names),
                    Selected_Features=names,Weighting="Group_B" if spec["Group_Weights"] else "Row",
                    Target_Transform=spec["Transform"],Target_State=state or {},
                    Training_Count=len(fit),Training_Groups=int(d.g.loc[fit].nunique()),
                    Test_Count=len(held),Held_Support_Events=len(events),Held_Event_Detail=events,
                    Train_Labels_Nonfinite=0,Raw_Minimum=float(np.min(pred)),Raw_Maximum=float(np.max(pred)))
        if self.outer:
            import joblib
            path=self.folder/(name+".joblib")
            tmp=path.with_suffix(".tmp")
            payload=dict(Estimator=model,Preprocessing=prep,Support=guard,Spec=spec,Target_State=state,
                         Material_Categories=categories,Training_IDs=fit)
            joblib.dump(payload,tmp,compress=3)
            tmp.replace(path)
            detail.update(Model_Path=rel(path),Model_SHA256=sha(path))
        self.details[name]=detail
        return pd.Series(pred,index=held,dtype=float)

    def proof(self,branch,fit,held,prediction,source):
        d=self.data
        assert_separated(d,fit,held)
        assert d.meta.loc[fit,"Role"].eq("Neat").all()
        self.proofs.append(dict(Phase=self.phase,Layer=branch,Component="B_Ridge",
                                Training_Record_IDs=fit,Training_Group_IDs=sorted(set(d.g.loc[fit])),
                                Prediction_Record_IDs=held,Prediction_Group_IDs=sorted(set(d.g.loc[held])),
                                Predicted_Baseline_Raw=prediction.loc[held].to_list(),Source=source))


def score(y, prediction):
    aligned=y.reindex(prediction.index)
    if aligned.empty or not np.isfinite(prediction).all() or aligned.isna().any():
        raise ValueError("Inner predictions must be finite and keyed to validation")
    loss=np.square(aligned-prediction).sum()
    sst=np.square(aligned-aligned.mean()).sum()
    return dict(R2=float(1-loss/sst) if sst>0 else None,MAE=float(np.abs(aligned-prediction).mean()),
                RMSE=float(np.sqrt(loss/len(aligned))),N=len(aligned))


def grouped_best(options, scores):
    present=[o for o in options if scores[o]["R2"] is not None]
    if not present:
        return min(options,key=lambda a:scores[a]["MAE"])
    return max(present,key=lambda a:scores[a]["R2"])


def serialize_vector(pred):
    return {k:float(v) for k,v in pred.items()}


def vectors(bank):
    return {k:pd.Series(v,dtype=float) for k,v in bank.items()}


def split_components(trial,menu,named,selected=None,prior_base=None):
    d=trial.data
    train,held=trial.train,trial.held
    m=d.meta
    neat=m.Role.eq("Neat")
    modified=m.Role.eq("Modified")
    known=modified & m.Baseline.notna()
    context=modified & m.Nominal_Matrix_Context
    settings={}
    predictions={}
    baseline_fixed=None
    for spec in menu["Base"]:
        if selected and spec["ID"] not in {selected["Base"],"B_Ridge"}:
            continue
        fit=subset(train,neat)
        predicted=trial.estimate(spec,"Base",fit,held)
        predictions["Base__"+spec["ID"]]=predicted
        if spec["ID"]=="B_Ridge":
            baseline_fixed=predicted
            trial.proof("Validation_Or_Outer_Prediction",fit,held,predicted,trial.phase)
    assert baseline_fixed is not None
    admitted=baseline_fixed.clip(lower=0.)
    settings["Raw_Baseline_Negative_In_Held"]=int((baseline_fixed<0).sum())
    for branch in ("Unified","Role","Modified"):
        fit=subset(train,modified) if branch=="Modified" else train
        extras=d.roles if branch=="Role" else None
        for spec in menu["Direct"]:
            if selected and spec["ID"]!=selected[branch]:
                continue
            predictions[f"{branch}__{spec['ID']}"]=trial.estimate(spec,branch,fit,held,extras=extras)
    train_k,held_k=subset(train,known),subset(held,known)
    for method,options in menu["Conditional"].items():
        if not held_k:
            for spec in options:
                if not selected or spec["ID"]==selected[method]:
                    predictions[f"Known_{method}__{spec['ID']}"]=pd.Series(dtype=float)
                    if method=="additive":
                        predictions["Known_shrink__"+spec["ID"]]=pd.Series(dtype=float)
            continue
        if method=="calibrated":
            trial.ledger.count(trial.phase,"Known",method,"Affine")
        target,state=effect_target(d.y.loc[train_k],m.loc[train_k,"Baseline"],method,
                                   weights=group_weights(d.g.loc[train_k]))
        for spec in options:
            if selected and spec["ID"]!=selected[method]:
                continue
            br=f"Known_{method}"
            raw=trial.estimate(spec,br,train_k,held_k,target=target,state=state)
            predictions[f"{br}__{spec['ID']}"]=pd.Series(effect_prediction(raw,m.loc[held_k,"Baseline"],state),index=held_k)
            if method=="additive":
                predictions["Known_shrink__"+spec["ID"]]=pd.Series(
                    effect_prediction(raw,m.loc[held_k,"Baseline"],dict(state,shrink=.65)),index=held_k)
    held_d=subset(held,context)
    if held_d:
        decomp=menu["Decomposition"]
        if named:
            train_d=subset(train,m.Explicit_Effect_Pair)
            for method in ("additive","relative"):
                local,state=effect_target(d.y.loc[train_d],m.loc[train_d,"Baseline"],method)
                raw=trial.estimate(decomp,f"D_{method}",train_d,held_d,target=local,state=state)
                predictions[f"D_{method}"]=pd.Series(effect_prediction(raw,admitted.loc[held_d],state),index=held_d)
        if prior_base is None:
            train_blocks=[]
            for j,(left,right) in enumerate(scoped_folds(train,d.g),start=1):
                only_neat=subset(left,neat)
                raw=trial.estimate(menu["Base"][0],f"CrossfitTrain_{j}",only_neat,right)
                trial.proof("Inner_Train_Crossfit",only_neat,right,raw,f"{trial.phase}/block{j}")
                train_blocks.append(raw)
            predicted_train=pd.concat(train_blocks)
        else:
            predicted_train=pd.concat(prior_base)
        assert predicted_train.index.is_unique and set(predicted_train.index)==set(train)
        train_context=subset(train,context)
        raw_base=pd.concat([predicted_train,baseline_fixed])
        forecast=raw_base.clip(lower=0.)
        outer_model_feature=forecast.rename("J2_Focus_Predicted_Matrix").to_frame()
        assert outer_model_feature.index.is_unique
        weights=group_weights(d.g.loc[train_context])
        trial.ledger.count(trial.phase,"D_Crossfit","calibrated","Affine")
        offset_target,offset_state=effect_target(d.y.loc[train_context],forecast.loc[train_context],"calibrated",weights)
        raw=trial.estimate(decomp,"D_Crossfit",train_context,held_d,extras=outer_model_feature,
                           target=offset_target,state=offset_state)
        predictions["D_crossfit"]=pd.Series(effect_prediction(raw,forecast.loc[held_d],offset_state),index=held_d)
    else:
        for method in ("additive","relative","crossfit") if named else ("crossfit",):
            predictions[f"D_{method}"]=pd.Series(dtype=float)
    return dict(Freeze=trial.ledger.fingerprint,Train=train,Held=held,Components=trial.details,
                Proof=trial.proofs,Predictions={k:serialize_vector(v) for k,v in predictions.items()},
                Baseline_State=settings)


def all_arms(d,pred,chosen,menu,named,roster):
    m=d.meta.reindex(roster)
    clean_neat=m.Role.eq("Neat")
    mods=m.Role.eq("Modified")
    known=mods & m.Baseline.notna()
    context=mods & m.Nominal_Matrix_Context
    base=pred["Base__"+chosen["Base"]]
    uniform=pred["Unified__"+chosen["Unified"]].reindex(roster)
    role=pred["Role__"+chosen["Role"]].reindex(roster)
    modified=pred["Modified__"+chosen["Modified"]]
    base_path=route(role,base.loc[m.index[clean_neat]],clean_neat)
    split=route(base_path,modified.loc[m.index[mods]],mods)
    out=dict(B_Neat_Fallback=base_path,C_Unified=uniform,C_Explicit_Role=role,C_Split_No_Measured=split)
    for method in (*menu["Conditional"],"shrink"):
        sid=chosen["additive" if method=="shrink" else method]
        out["C_Known_"+method.title()]=route(split,pred[f"Known_{method}__{sid}"],known)
    for method in ("additive","relative","crossfit") if named else ("crossfit",):
        arm="D_Crossfit_Calibrated" if method=="crossfit" else "D_PredBase_"+method.title()
        out[arm]=route(split,pred[f"D_{method}"],context)
    return out


def inner_select(d,pack,menu,named):
    roster=[r for p in pack for r in p["Held"]]
    assert len(set(roster))==len(roster)
    aggregate={k:pd.concat([vectors(s["Predictions"])[k] for s in pack]) for k in pack[0]["Predictions"]}
    m=d.meta
    scopes={"Base":m.Role.eq("Neat"),"Unified":pd.Series(True,index=m.index),
            "Role":pd.Series(True,index=m.index),"Modified":m.Role.eq("Modified")}
    choices=dict(Base=menu["Base"],Unified=menu["Direct"],Role=menu["Direct"],Modified=menu["Direct"])
    choices.update(menu["Conditional"])
    result={}
    evaluations=[]
    for branch,options in choices.items():
        local={}
        for opt in options:
            key=branch if branch in scopes else f"Known_{branch}"
            p=aggregate[f"{key}__{opt['ID']}"]
            if branch in scopes:
                p=p[p.index.isin(subset(roster,scopes[branch]))]
            local[opt["ID"]]=score(d.y,p)
        chosen=grouped_best(list(local),local)
        result[branch]=chosen
        evaluations.extend(dict(Selection_Level="Component",Branch=branch,Candidate=c,Selected=c==chosen,**stats)
                           for c,stats in local.items())
    candidates=all_arms(d,aggregate,result,menu,named,roster)
    known_arms=[name for name in candidates if name.startswith("C_Known_")]
    alternatives=[name for name in candidates if not name.startswith("C_Known_")]
    all_scores={name:score(d.y,p) for name,p in candidates.items()}
    conditioning=grouped_best(known_arms,all_scores)
    alternative=grouped_best(alternatives,all_scores)
    evaluations.extend(dict(Selection_Level="Full_Training_Development",Branch="Conditional_or_No_Measurement",
                            Candidate=name,Selected=name in {conditioning,alternative},**item)
                       for name,item in all_scores.items())
    return result,conditioning,alternative,evaluations


def verify_receipt(done,fingerprint,train,held):
    assert (done["Freeze"],done["Train"],done["Held"])==(fingerprint,train,held)
    for component in done["Components"].values():
        if "Model_Path" in component:
            assert sha(ROOT/component["Model_Path"])==component["Model_SHA256"]


def fold_run(data,task_plan,outer,folder,fingerprint,ledger):
    menu,named=task_plan["Menu"],task_plan["Named_Deposition_Pairs"]
    train,held=split_partition(data,outer)
    if (folder/"final.json").exists():
        receipt=load(folder/"final.json")
        verify_receipt(receipt,fingerprint,train,held)
        return
    pack=[]
    for n in range(1,6):
        tr,va=split_partition(data,outer,n)
        inner_path=folder/f"inner_{n}.json"
        if inner_path.exists():
            local=load(inner_path)
            verify_receipt(local,fingerprint,tr,va)
        else:
            trial=Trial(data,tr,va,f"Outer{outer}_Inner{n}",folder,ledger)
            local=split_components(trial,menu,named)
            save_json(inner_path,local)
        pack.append(local)
    sel,conditional,direct,evaluations=inner_select(data,pack,menu,named)
    prior_base=[vectors(p["Predictions"])["Base__B_Ridge"] for p in pack]
    trial=Trial(data,train,held,f"Outer{outer}_Fit",folder,ledger,outer=True)
    local=split_components(trial,menu,named,selected=sel,prior_base=prior_base)
    out=all_arms(data,vectors(local["Predictions"]),sel,menu,named,held)
    out["C_Conditional_Inner"]=out[conditional]
    out["Focused_Inner_Choice"]=out[direct]
    local.update(Outer_Fold=outer,Arm_Predictions={k:serialize_vector(v) for k,v in out.items()},
                 Component_Choices=sel,Conditional_Choice=conditional,Development_Choice=direct,
                 Inner_Choices=evaluations)
    save_json(folder/"final.json",local)


def fit(task):
    config=OUT/"F04_Search_Freeze.json"
    plan=load(config)
    for file,value in plan["Source_SHA256"].items():
        assert sha(ROOT/file)==value,file
    fp=sha(config)
    d=sources()[task]
    task_dir=OUT/"Runs"/task
    task_dir.mkdir(parents=True,exist_ok=True)
    lock=task_dir/"active.lock"
    with lock.open("x",encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        limit=plan["Tasks"][task]["Budget"]["Planned_Maximum"]
        ledger=FitLedger(task_dir/"FitLedger.json",fp,limit)
        with threadpool_limits(limits=1):
            for outer in range(1,6):
                folder=task_dir/f"outer_{outer}"
                folder.mkdir(exist_ok=True)
                fold_run(d,plan["Tasks"][task],outer,folder,fp,ledger)
                print(f"{task} outer {outer}/5 verified. Fits: {len(ledger.entries)}/{limit}",flush=True)
    finally:
        lock.unlink()


def prediction_route(m,arm):
    if arm.startswith("C_Known_"):
        return np.where(m.Baseline.notna(),"Measured_Conditional",
                        np.where(m.Role.eq("Neat"),"Neat_No_Measured","Direct_Modified_Or_Unresolved"))
    if arm.startswith("D_"):
        return np.where(m.Role.eq("Modified")&m.Nominal_Matrix_Context,"Predicted_Matrix_No_Measured",
                        np.where(m.Role.eq("Neat"),"Neat_No_Measured","Direct_No_Measured"))
    if arm in {"B_Neat_Fallback","C_Split_No_Measured"}:
        return np.where(m.Role.eq("Neat"),"Neat_No_Measured",
                        "Modified_No_Measured" if arm=="C_Split_No_Measured" else "Unified_No_Measured")
    return ["Unified_No_Measured"]*len(m)


def held_rows(d,arm,roster,values,fold,recipe="",model_route=None):
    assert len(values)==len(roster) and set(values.index)==set(roster)
    z=d.meta.loc[roster].copy()
    z["Task"]=d.task
    z["Record_ID"]=roster
    z["Baseline_Usable"]=z.Baseline.notna()
    z["Target"]=d.y.loc[roster]
    z["Prediction"]=values.loc[roster]
    z["Arm"]=arm
    z["Outer_Fold"]=fold
    z["Route"]=prediction_route(z,recipe if recipe else arm) if model_route is None else model_route
    z["Recipe"]=recipe
    z["THR_DMT_Development_Pending"]=d.task=="THR"
    z["DMT_Record_Pending"]=z.Record_ID.isin([f"DOPO_EP_{i:04d}" for i in range(230,236)])&z.THR_DMT_Development_Pending
    return z.drop(columns=["Baseline","Target_Usable"]).to_dict("records")


def recover_control(d,archives,args):
    labeled,stage,key,protocol=args
    a=archives[stage]
    a=a[a.Task.eq(d.task)&a.Arm.eq(key)]
    if protocol:
        a=a[a.Protocol.eq(protocol)]
    assert len(a)==SIZES[d.task][0] and a.Record_ID.is_unique,(d.task,stage,key)
    out=[]
    for f in range(1,6):
        _,held=split_partition(d,f)
        local=a[a.Outer_Fold.eq(f)].set_index("Record_ID")
        assert set(local.index)==set(held),(d.task,stage,key,f)
        local=local.loc[held]
        assert np.allclose(local.Target,d.y.loc[held]) and local.Group_B_ID.equals(d.g.loc[held])
        markers=np.where(d.meta.loc[held,"Baseline"].notna(),"Archived_Conditional","Archived_Unavailable")
        out.extend(held_rows(d,labeled,held,local.Prediction,f,f"{stage}:{protocol}:{key}",markers))
    return out


def export():
    freeze_file=OUT/"F04_Search_Freeze.json"
    fp=sha(freeze_file)
    plan=load(freeze_file)
    for file,value in plan["Source_SHA256"].items():
        assert sha(ROOT/file)==value,file
    data=sources()
    archived={
        "MI":read(MI/"MI03_MI04_OOF.csv"),
        "Stability":read(STABLE/"Stability_OOF.csv"),
        "HC04":read(HC/"HC04_OOF.csv"),
    }
    rows,inner_log,outer_log,crossfit_log,ledgers,budget,support=[],[],[],[],[],[],[]
    for t,d in data.items():
        spec=plan["Tasks"][t]
        top=OUT/"Runs"/t
        ledger=load(top/"FitLedger.json")
        assert ledger["Freeze"]==fp
        actual=len(ledger["Entries"])
        assert 0<actual<=spec["Budget"]["Planned_Maximum"]
        ledgers.extend(dict(Task=t,**entry) for entry in ledger["Entries"])
        budget.append(dict(Task=t,Actual_Fits=actual,New_Estimator_Fits=sum(e["Kind"]=="Estimator" for e in ledger["Entries"]),
                           Affine_Fits=sum(e["Kind"]=="Affine" for e in ledger["Entries"]),
                           Planned_Maximum=spec["Budget"]["Planned_Maximum"],Authorized_Cap=spec["Cap"],
                           Historical_Reused_Arms=len(CONTROLS[t]),Outer_Folds_Complete=5))
        for cfg in CONTROLS[t]:
            rows.extend(recover_control(d,archived,cfg))
        for f in range(1,6):
            local=top/f"outer_{f}"
            candidate_file=local/"final.json"
            final=load(candidate_file)
            train,held=split_partition(d,f)
            verify_receipt(final,fp,train,held)
            for arm,result in final["Arm_Predictions"].items():
                effective=final["Conditional_Choice"] if arm=="C_Conditional_Inner" else (
                    final["Development_Choice"] if arm=="Focused_Inner_Choice" else arm)
                rows.extend(held_rows(d,arm,held,pd.Series(result),f,effective))
            for details in final["Components"].values():
                item={k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v
                      for k,v in details.items() if k!="Held_Event_Detail"}
                outer_log.append(dict(Task=t,Outer_Fold=f,Component_Table_Status="Fitted_Outer_Component",
                                      Conditional_Choice=final["Conditional_Choice"],No_Measured_Choice=final["Development_Choice"],
                                      Checkpoint=rel(candidate_file),**item))
                support.extend(dict(Task=t,Outer_Fold=f,Branch=details["Branch"],Candidate=details["Candidate"],**event)
                               for event in details["Held_Event_Detail"])
            inner_log.extend(dict(Task=t,Outer_Fold=f,Inner_Fold="",**line) for line in final["Inner_Choices"])
            receipts=[]
            for i in range(1,6):
                tr,va=split_partition(d,f,i)
                receipt=load(local/f"inner_{i}.json")
                verify_receipt(receipt,fp,tr,va)
                receipts.append((i,receipt))
            for i,r in receipts:
                for name,v in vectors(r["Predictions"]).items():
                    if len(v):
                        inner_log.append(dict(Task=t,Outer_Fold=f,Inner_Fold=i,Selection_Level="Single_Inner_Receipt",
                                              Candidate=name,Checkpoint=rel(local/f"inner_{i}.json"),**score(d.y,v)))
            for i,receipt in receipts+[(0,final)]:
                for proof in receipt["Proof"]:
                    fit,pred=proof["Training_Record_IDs"],proof["Prediction_Record_IDs"]
                    assert_separated(d,fit,pred)
                    assert set(fit).issubset(receipt["Train"])
                    assert d.meta.loc[fit,"Role"].eq("Neat").all()
                    assert len(pred)==len(proof["Predicted_Baseline_Raw"])
                    assert set(pred).issubset(receipt["Train"] if proof["Layer"]=="Inner_Train_Crossfit" else receipt["Held"])
                    crossfit_log.append(dict(Task=t,Outer_Fold=f,Inner_Fold=i,**{
                        k:json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v for k,v in proof.items()}))
    result=pd.DataFrame(rows)
    assert not result.duplicated(["Task","Arm","Record_ID"]).any()
    assert sum(x["Actual_Fits"] for x in budget)<=plan["Fits_Upper_Bound"]<=2400
    save_csv("F04_OOF.csv",result)
    save_csv("F04_Inner_Selections.csv",inner_log)
    save_csv("F04_Outer_Selections.csv",outer_log)
    save_csv("F03_Crossfit_Membership.csv",crossfit_log)
    save_csv("F04_Run_Budget.csv",budget)
    save_csv("F04_Fit_Ledger.csv",ledgers)
    save_csv("F04_Training_Support_Events.csv",support)
    print("Read back",len(result),"OOF rows;",len(crossfit_log),"crossfit sources;",len(ledgers),"counted components",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    command=parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--freeze",action="store_true")
    command.add_argument("--fit",choices=TASKS)
    command.add_argument("--export",action="store_true")
    args=parser.parse_args()
    if args.freeze:
        freeze()
    elif args.fit:
        fit(args.fit)
    else:
        export()
