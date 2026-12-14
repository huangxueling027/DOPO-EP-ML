"""MI02-P1 evidence reconciliation and frozen MI03–MI04 study."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
MI = OUT.parent
RESULTS = MI.parent
ROOT = RESULTS.parents[2]
FROZEN = RESULTS / "V6_Final_Frozen_Modeling_Data"
STABLE = RESULTS / "V6_Numerical_Stability_Correction"
HC = RESULTS / "V6_Historical_Champion_Integration/HC03_HC04"
HIST = RESULTS / "V6_Historical_Config_Nested_Optimization"
sys.path[:0] = [str(MI), str(STABLE)]

BLOCKS = {
    "FS_MPa": ("MI_Matrix_Resin_Class","MI_Curing_Mass_Per_100_Resin","MI_Cure_Stage_Count",
               "MI_Cure_Isothermal_Dwell_h","MI_Mechanical_Standard_Family","FS_Test_Crosshead_Speed"),
    "Tg": ("MI_Matrix_Resin_Class","MI_Curing_Mass_Per_100_Resin","MI_Cure_Stage_Count",
           "MI_Cure_Isothermal_Dwell_h"),
    "TS_MPa": ("MI_Matrix_Resin_Class","MI_Curing_Mass_Per_100_Resin","MI_Cure_Stage_Count",
               "MI_Cure_Isothermal_Dwell_h","MI_Mechanical_Standard_Family","TS_Test_Crosshead_Speed"),
    "PHRR": ("MI_Cone_Flux_Per_Thickness","MI_Theory_FR_P_N_S_B_Si_Total"),
    "THR": ("MI_Cone_Flux_Per_Thickness","MI_Theory_FR_P_N_S_B_Si_Total","THR_Integration_End_s"),
    "Delta_THR": ("MI_Cone_Flux_Per_Thickness","MI_Theory_FR_P_N_S_B_Si_Total","THR_Integration_End_s"),
    "Delta_PHRR": ("MI_Cone_Flux_Per_Thickness","MI_Theory_FR_P_N_S_B_Si_Total"),
    "Char_yield": ("MI_Theory_FR_P_N_S_B_Si_Total","MI_TGA_Linear_Ramp_Duration_min"),
    "Delta_CY": ("MI_Theory_FR_P_N_S_B_Si_Total","MI_TGA_Linear_Ramp_Duration_min"),
}
# One predeclared ancestor configuration per path. The same menu is used in all folds and both arms.
RECIPES = {
    "FS_MPa": ("I005","I073"), "Tg": ("Prev_Fallback_C005","I069"),
    "TS_MPa": ("Prev_Fallback_C005","I046"), "PHRR": ("I014","I065"),
    "THR": ("I006","I072"), "Delta_THR": ("Prev_D_C005",),
    "Delta_PHRR": ("I004","I022"), "Char_yield": ("Prev_C_C005",), "Delta_CY": ("I024",),
}
CATEGORICAL = {"MI_Matrix_Resin_Class","MI_Mechanical_Standard_Family","TGA_Atmosphere"}
EXTRA_CONE = {"Cone_Heat_Flux","Cone_Specimen_Thickness","THR_Integration_End_s"}
EXTRA_TGA = ("TGA_Program_Start_Temperature","TGA_End_Temperature","TGA_Atmosphere","TGA_Heating_Ramp",
             "MI_TGA_Linear_Ramp_Duration_min")
EVIDENCE = ["Track","DOI","Record_ID","Task","Requested_Field","Field","Value","Unit","Raw_Text",
            "Source_File","Source_SHA256","Page_Locator","Sample_Mapping","Derivation",
            "Prediction_Availability","Confidence","Status"]
TASK_BUDGET = dict(zip(BLOCKS, (180,180,120,120,180,60,120,60,60)))
KNOWN_PATHS = {"R1","R2","R3","RelativeDelta"}
EXPECTED_REQUESTS = {"Mechanical_Thermal":96,"Cone":88,"TGA":29}


def read(path, **kwargs):
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False, **kwargs)


def save(name, rows, columns=None):
    path = OUT/name
    frame = rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows,columns=columns)
    temp = path.with_suffix(path.suffix+".tmp")
    frame.to_csv(temp,index=False,encoding="utf-8-sig")
    temp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def dump(path, value):
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def reference(path):
    return path.resolve().relative_to(ROOT).as_posix()


def input_path(name):
    path=Path(name)
    return path if path.is_absolute() else ROOT/path


def finite(value):
    try:
        result=float(value)
        return result if np.isfinite(result) else np.nan
    except (ValueError,TypeError):
        return np.nan


def comparable(value):
    x=finite(value)
    return x if pd.notna(x) else str(value).strip()


def evidence_cell(previous, records):
    values={comparable(v) for v,_ in records}
    if not values:
        return previous,"No_New_Evidence"
    if len(values)>1 or (pd.notna(previous) and comparable(previous) not in values):
        return previous,"Pending_Conflict"
    return (previous,"Already_Supported") if pd.notna(previous) else (next(iter(values)),"Added")


def encode(frame, train, features, arm):
    """Use a training-only vocabulary. Unseen categories and missing values stay unknown."""
    result,vocabulary={},{}
    for key in features:
        name="J2_"+key
        col=frame[key]
        if arm=="M":
            available=col.notna().astype(float)
            if available.loc[train].nunique()>1:
                result[name+"_Only_Available"]=available
        elif key in CATEGORICAL:
            categories=sorted(col.loc[train].dropna().astype(str).unique())
            vocabulary[key]=categories
            observed=col.isin(categories)
            for category in categories:
                slug=re.sub(r"[^a-zA-Z0-9_]+","_",category)
                result["MI_Cat_"+key+"_"+slug]=col.eq(category).astype(float).where(observed)
        else:
            result[name]=pd.to_numeric(col,errors="raise")
    return pd.DataFrame(result,index=frame.index),vocabulary


def same_signal(left,right):
    if not left.index.equals(right.index) or not left.notna().equals(right.notna()):
        return False
    known=left.notna()
    if not known.any():
        return False
    a=pd.to_numeric(left[known],errors="coerce")
    b=pd.to_numeric(right[known],errors="coerce")
    if a.notna().all() and b.notna().all():
        return bool(np.allclose(a,b,rtol=1e-10,atol=1e-10))
    return bool(left[known].astype(str).equals(right[known].astype(str)))


def known_route(direct, conditional, baseline):
    expected=baseline.loc[direct.index].dropna().index
    if not conditional.index.is_unique or set(expected)!=set(conditional.index):
        raise ValueError("The conditional route must align exactly with legitimate measured-baseline availability")
    result=direct.copy()
    result.loc[conditional.index]=conditional
    return result


def statistics(frame):
    y=frame.Target.to_numpy(float)
    p=frame.Prediction.to_numpy(float)
    if not len(y) or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Missing or nonfinite response or prediction")
    e=p-y
    sst=np.sum(np.square(y-y.mean()))
    groups=pd.Series(abs(e)).groupby(frame.Group_B_ID.to_numpy()).mean()
    return dict(Records=len(y),Groups=len(groups),R2=float(1-np.square(e).sum()/sst) if sst>0 else None,
                MAE=float(np.mean(abs(e))),RMSE=float(np.sqrt(np.mean(e**2))),
                Equal_Group_MAE=float(groups.mean()),Bias=float(np.mean(e)),Max_AE=float(np.max(abs(e))))


def request_index():
    requests=read(MI/"MI02_Targeted_Literature_Requests.csv").fillna("")
    index={}
    for row in requests.itertuples(index=False):
        for item in json.loads(row.Per_Record_Task_Fields_JSON):
            key=(str(row.DOI).casefold(),item["Record_ID"],item["Task"])
            if key in index:
                raise ValueError(f"Duplicate targeted key {key}")
            index[key]=(row.Track,item["Group_B_ID"],item["Fields"])
    assert requests.DOI.nunique()==13 and len({r for _,r,_ in index})==73
    assert len({g for _,g,_ in index.values()})==13 and Counter(t for t,_,_ in index.values())==EXPECTED_REQUESTS
    return index


def parent_hashes():
    hashes={}
    for row in read(MI/"MI_Artifacts_SHA256.csv").itertuples(index=False):
        path=MI/row.Path
        actual=digest(path)
        if row.SHA256!=actual or path.stat().st_size!=row.Bytes:
            raise ValueError(f"Accepted MI input differs {path}")
        hashes[reference(path)]=actual
    return hashes


def accepted_hashes():
    sources=parent_hashes()
    for directory,prefix,files in [
        (FROZEN,"V6_Final",("data_v6_final_frozen.csv","V6_Final_Fold_Membership.csv",
                            "V6_Final_Task_Eligibility.csv","Group_B_Final_Membership.csv",
                            "V6_Final_Task_Feature_Values.csv","V6_Final_Feature_Matrices.npz")),
        (STABLE,"Stability",("Stability_OOF.csv",)),
        (HC,"HC04",("HC04_OOF.csv","HC04_12_Task_Comparison.csv"))]:
        manifest=directory/(prefix+"_Artifacts_SHA256.csv")
        hashes={(directory/Path(p)).resolve():s for p,s in
                read(manifest)[["Path","SHA256"]].itertuples(index=False,name=None)}
        for name in files:
            path=directory/name
            expected=hashes[path.resolve()]
            assert digest(path)==expected,name
            sources[reference(path)]=expected
    return sources


def merge_evidence():
    index=request_index()
    frames={kind:[] for kind in ("evidence","log","unresolved")}
    for prefix in ("mechanical","cone","tga"):
        for kind in frames:
            path=OUT/f"{prefix}_{kind}.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            frames[kind].append(read(path,dtype=str,keep_default_na=False))
    evidence=pd.concat(frames["evidence"],ignore_index=True).fillna("").reindex(columns=EVIDENCE,fill_value="")
    logs=pd.concat(frames["log"],ignore_index=True).fillna("")
    open_items=pd.concat(frames["unresolved"],ignore_index=True).fillna("")
    for row in evidence.itertuples(index=False):
        key=(row.DOI.casefold(),row.Record_ID,row.Task)
        if key not in index or row.Track!=index[key][0]:
            raise ValueError(f"Outside the targeted evidence scope: {key}")
        if row.Status=="Confirmed":
            if row.Requested_Field not in index[key][2]:
                raise ValueError(f"Outside the targeted field scope: {key} {row.Requested_Field}")
            if not all([row.Source_File,row.Source_SHA256,row.Page_Locator,row.Sample_Mapping,row.Raw_Text]):
                raise ValueError(f"Incomplete primary evidence: {key} {row.Field}")
    assets={}
    for path,checksum in evidence[["Source_File","Source_SHA256"]].drop_duplicates().itertuples(index=False,name=None):
        if path and checksum:
            original=input_path(path)
            if not original.is_file() and (OUT/path).is_file():
                original=OUT/path
            assert digest(original)==checksum,(path,checksum)
            assets[reference(original)]=checksum
    evidence.insert(0,"Evidence_ID",[f"MI-P1-{i:05d}" for i in range(1,len(evidence)+1)])
    return evidence,logs,open_items,assets


def prepare_layer(evidence):
    key=["Task","Record_ID"]
    old=read(MI/"MI02_Derived_Material_Features.csv").set_index(key)
    exp=read(FROZEN/"V6_Final_Task_Feature_Values.csv")
    exp=exp[exp.Formal_Admission.eq("Yes")].set_index(key).reindex(old.index)
    layer=old.copy()
    for col in sorted(EXTRA_CONE):
        layer[col]=exp[{"Cone_Heat_Flux":"Heat_Flux_kW_m2","Cone_Specimen_Thickness":"Thickness_mm"}[col]] if col!="THR_Integration_End_s" else np.nan
        old[col]=layer[col]
    for col in ("TS_Test_Crosshead_Speed","FS_Test_Crosshead_Speed"):
        layer[col]=np.nan
        old[col]=np.nan
    for col in EXTRA_TGA:
        layer[col]=pd.Series(index=layer.index,dtype=object if col=="TGA_Atmosphere" else float)
        old[col]=layer[col]
    audit=[]
    confirmed=evidence[evidence.Status.eq("Confirmed") & evidence.Field.isin(layer.columns.difference(["Group_B_ID"]))]
    for (task,rid,col),q in confirmed.groupby(key+["Field"]):
        previous=layer.at[(task,rid),col]
        proposed,decision=evidence_cell(previous,list(zip(q.Value,q.Evidence_ID)))
        if decision=="Added" and col not in CATEGORICAL and pd.isna(finite(proposed)):
            raise ValueError(f"Invalid candidate numerical feature {task}/{rid}/{col}")
        layer.at[(task,rid),col]=proposed
        audit.append(dict(Task=task,Record_ID=rid,Field=col,Previous=previous,Evaluated=proposed,
                          Decision=decision,Evidence_IDs="|".join(q.Evidence_ID)))
    for t in ("PHRR","THR","Delta_PHRR","Delta_THR"):
        subset=layer.loc[t]
        ready=subset.Cone_Heat_Flux.gt(0)&subset.Cone_Specimen_Thickness.gt(0)
        combo=(subset.Cone_Heat_Flux/subset.Cone_Specimen_Thickness).where(ready)
        current=subset.MI_Cone_Flux_Per_Thickness
        overlap=current.notna()&combo.notna()
        assert np.allclose(current[overlap],combo[overlap],atol=1e-10,rtol=1e-10)
        layer.loc[t,"MI_Cone_Flux_Per_Thickness"]=current.combine_first(combo).to_numpy()
    for t in ("Char_yield","Delta_CY"):
        q=layer.loc[t]
        complete=q.TGA_End_Temperature.eq(700)&q.TGA_Program_Start_Temperature.lt(700)&q.TGA_Heating_Ramp.gt(0)
        candidate=((q.TGA_End_Temperature-q.TGA_Program_Start_Temperature)/q.TGA_Heating_Ramp).where(complete)
        # Sources used here describe one explicit monotone heating ramp, not nominal exposure time.
        layer.loc[t,"MI_TGA_Linear_Ramp_Duration_min"]=candidate.to_numpy()
    assert layer.index.equals(old.index) and old.Group_B_ID.equals(layer.Group_B_ID) and len(old)==4186
    assert layer.index.is_unique
    return old,layer,exp,audit


def memberships():
    frame=read(FROZEN/"V6_Final_Fold_Membership.csv",dtype=str,keep_default_na=False)
    frame=frame[frame.Analysis_Set.eq("Primary_Group_B_Final")]
    split={}
    for task,q in frame.groupby("Task"):
        pieces={key:list(rows.Record_ID) for key,rows in q.groupby(["Outer_Fold","Inner_Fold","Split_Role"],sort=False)}
        split[task]=pieces
        for outer in map(str,range(1,6)):
            fit=pieces[outer,"","outer_train"]
            test=pieces[outer,"","outer_test"]
            group=q.drop_duplicates("Record_ID").set_index("Record_ID").Group_B_ID
            assert len(fit)+len(test)==len(group) and set(fit).isdisjoint(test)
            assert set(group.loc[fit]).isdisjoint(group.loc[test])
            validations=[]
            for inner in map(str,range(1,6)):
                left=pieces[outer,inner,"inner_train"]
                right=pieces[outer,inner,"inner_validation"]
                assert len(left)+len(right)==len(fit) and set(left).union(right)==set(fit)
                assert set(group.loc[left]).isdisjoint(group.loc[right])
                validations.extend(right)
            assert len(validations)==len(fit) and set(validations)==set(fit)
    return split


def support(series, groups, ids):
    x=series.loc[ids].dropna()
    return len(x),groups.loc[x.index].nunique(),x.nunique()


def coverage(old, layer, splits):
    rows=[]
    for task,split in splits.items():
        y=layer.loc[task]
        for feature in y.columns.drop("Group_B_ID"):
            partitions=[("","","All",list(y.index))]
            partitions.extend((o,i,s,ids) for (o,i,s),ids in split.items())
            for outer,inner,role,ids in partitions:
                before,_,_=support(old.loc[task,feature],y.Group_B_ID,ids)
                n,g,v=support(y[feature],y.Group_B_ID,ids)
                additions=y.loc[ids,feature].notna() & old.loc[task,feature].loc[ids].isna()
                rows.append(dict(Task=task,Feature=feature,Outer_Fold=outer,Inner_Fold=inner,Role=role,
                                 Total=len(ids),Prior_Observed=before,Observed=n,Groups=g,Distinct=v,
                                 Added=int(additions.sum()),Missing=len(ids)-n,Observed_Pct=100*n/len(ids)))
    return rows


def routes(task_data, cfg):
    family_def=cfg["Family_Definitions"]["Regression"]
    out={}
    for task,ids in RECIPES.items():
        data=task_data[task]
        menu={r["ID"]:r for r in data.case["Menu"]}
        options=[]
        for mid in ids:
            recipe={k:v for k,v in menu[mid].items() if k!="Ancestor"}
            if recipe["Family"] not in ("Ridge","RF","ExtraTrees","GBDT","LGBM","XGB"):
                raise ValueError("Unexpected constituent budget")
            recipe["Parameters"]=family_def[recipe["Family"]][recipe["Option"]]
            options.append(recipe)
        if len(options)==2:
            assert options[0]["Path"]=="Fallback" and options[1]["Path"] in KNOWN_PATHS
        out[task]=options
    return out


def admission(layer, prior, data, recipes, splits):
    rules,plans=[],{}
    for task,menu in recipes.items():
        material=layer.loc[task]
        group=material.Group_B_ID
        has_baseline=data[task].baseline.notna()
        admitted={}
        for spec in menu:
            path=spec["Path"]
            path_ids=list(material.index[has_baseline.reindex(material.index)]) if path in KNOWN_PATHS else list(material.index)
            route_list=[]
            for field in BLOCKS[task]:
                value=material[field]
                base=data[task].frames[spec["View"]].reindex(material.index)
                extra=data[task].extras.get(path)
                if extra is not None:
                    base=base.join(extra.reindex(material.index))
                # A hash/physical subset check cannot treat a source-missing value as an observed value.
                duplicate=next((c for c in base.columns
                                if base[c].notna().sum()==value.notna().sum() and same_signal(value,base[c])), "")
                full_rows,full_groups,_=support(value,group,material.index)
                outer_test=[]
                stable_fit=[]
                valid_count=0
                possible={rid for rid in path_ids if (len(menu)==1 or path in KNOWN_PATHS
                                                      or not has_baseline.loc[rid])}
                for (o,i,role),ids in splits[task].items():
                    if role in ("outer_train","inner_train"):
                        use=[r for r in ids if r in path_ids]
                        train=value.loc[use].dropna()
                        if field in CATEGORICAL:
                            diverse=train.groupby(train).apply(lambda a:group.loc[a.index].nunique()).ge(2).sum()>=2
                        else:
                            diverse=train.nunique()>1
                        stable_fit.append(bool(diverse))
                    if role=="outer_test":
                        n,_,_=support(value,group,[rid for rid in ids if rid in possible])
                        outer_test.append(n)
                        valid_count+=n
                route_groups=group.loc[list(possible & set(value.dropna().index))].nunique()
                pass_folds=sum(x>0 for x in outer_test)
                rounded=[str(n) for n in outer_test]
                if duplicate:
                    status="Excluded_Exact_Original_Signal"
                elif full_groups<10 or pass_folds<4:
                    status="Evidence_Only_Insufficient_Group_Or_Test_Support"
                elif not all(stable_fit):
                    status="Evidence_Only_Train_Variation_Or_Category_Replication"
                else:
                    status="Admitted_Candidate"
                    route_list.append(field)
                new=int((value.notna()&prior.loc[task,field].isna()).sum())
                rules.append(dict(Task=task,Path=path,View=spec["View"],Candidate_ID=spec["ID"],Feature=field,
                                  Decision=status,Observed=full_rows,Full_Groups=full_groups,Route_Groups=route_groups,
                                  Route_Test_Folds=pass_folds,Route_Held_Rows=valid_count,
                                  Outer_Test_Support="|".join(rounded),Variable_Train_Splits=sum(stable_fit),
                                  Checked_Train_Splits=len(stable_fit),P1_Added_Rows=new,Exact_Duplicate=duplicate,
                                  Detail="Route groups counted on actual usage, no target values used"))
            if task=="FS_MPa":
                pair=["MI_Curing_Mass_Per_100_Resin","MI_Cure_Isothermal_Dwell_h"]
                observed=material[pair].notna().any(axis=1)
                full_groups=group[observed].nunique()
                active=material.index.isin(possible)&observed
                test_support=[int(active.loc[ids].sum()) for (o,i,role),ids in splits[task].items()
                              if role=="outer_test"]
                train_blocks=[material.loc[[r for r in ids if r in path_ids],pair]
                              for (o,i,role),ids in splits[task].items() if role in {"inner_train","outer_train"}]
                weak=any(block.notna().sum().min()==0 or block.nunique().max()<2 for block in train_blocks)
                if full_groups>=10 and sum(n>0 for n in test_support)>=4 and not weak:
                    route_list.extend(field for field in pair if field not in route_list)
                    rules.append(dict(Task=task,Path=path,View=spec["View"],Candidate_ID=spec["ID"],
                                      Feature="|".join(pair),Decision="Admitted_Joint_Recipe_Cure_Block",
                                      Observed=int(observed.sum()),Full_Groups=full_groups,
                                      Route_Groups=group[active].nunique(),
                                      Route_Test_Folds=sum(n>0 for n in test_support),
                                      Route_Held_Rows=sum(test_support),Outer_Test_Support="|".join(map(str,test_support)),
                                      Variable_Train_Splits=len(train_blocks),Checked_Train_Splits=len(train_blocks),
                                      Detail="Predeclared joint material block. Preserve numeric missingness; constant member columns are removed within each fit."))
            admitted[path]=route_list
        changed=[path for path,fields in admitted.items() if fields]
        two_arms=bool(changed)
        # An unchanged component is exactly reused within the same fold. One affine state per R3 split.
        per_split=len(menu)+len(changed)+int(any(c["Path"]=="R3" for c in menu))
        diagnostic=task in {"FS_MPa","Tg","THR"} and bool(admitted.get("Fallback"))
        if two_arms:
            per_split+=int(diagnostic)
        fits=30*per_split if two_arms else 0
        assert fits<=TASK_BUDGET[task],(task,fits)
        plans[task]=dict(Recipes=menu,Features=admitted,Status="Paired" if two_arms else "Skip_Insufficient_Increment",
                         Missingness_Only_Fallback=diagnostic,Fit_Upper_Bound=fits,
                         Run_Arms=["A","B","Inner_Choice"]+(["M"] if diagnostic else []) if two_arms else [])
    assert sum(p["Fit_Upper_Bound"] for p in plans.values())<=1080
    return rules,plans


def get_ancestor():
    import stability_runner as stable
    cfg,ledger,groups,parts,_=stable.parent_inputs()
    data={d.task:d for d in stable.cases(cfg,ledger,groups,parts)}
    assert set(data)=={t for t,r in ledger}
    return stable,cfg,ledger,groups,parts,data


def prepare():
    sources=accepted_hashes()
    evidence,logs,unresolved,assets=merge_evidence()
    old,layer,exp,decisions=prepare_layer(evidence)
    splits=memberships()
    stable,cfg,ledger,groups,parts,data=get_ancestor()
    assert set(layer.index)==set(ledger) and {r for t,r in layer.index}==set(groups)
    assert len(groups)==599 and len(set(groups.values()))==121
    assert all(groups[r]==g for (_,r),g in layer.Group_B_ID.items())
    examples=coverage(old,layer,splits)
    recipe=routes(data,cfg)
    admission_rows,plans=admission(layer,old,data,recipe,splits)
    save("MI02P1_Literature_Extraction_Log.csv",logs)
    save("MI02P1_New_Evidence_Registry.csv",evidence)
    save("MI02P1_Unresolved_Information.csv",unresolved)
    save("MI02P1_Material_Value_Reconciliation.csv",decisions)
    save("MI02P1_Updated_Material_Features.csv",layer.reset_index())
    save("MI02P1_Feature_Coverage_Comparison.csv",examples)
    save("MI03_Feature_Admission_Decisions.csv",admission_rows)
    for p in (OUT/"mi_stage.py",OUT/"MI02P1_Updated_Material_Features.csv",STABLE/"stability_runner.py",
              STABLE/"stability_preprocessor.py",STABLE/"stability_descriptor.py",
              RESULTS/"V6_Integrated_Model_Optimization/Integrated_Search_Freeze.json",
              HIST/"Historical_Baseline_Eligibility.csv"):
        sources[reference(p)]=digest(p)
    sources.update(assets)
    freeze=dict(Study="MI03/MI04 matched development contrasts",Seed=cfg["Seed"],Fit_Absolute_Ceiling=1080,
                Actual_Fit_Upper_Bound=sum(p["Fit_Upper_Bound"] for p in plans.values()),
                Design="A historical-block restricted replay; B same fixed ancestral recipes plus admissible material inputs; optional M availability-only audit with same known route; Inner_Choice chooses A/B on paired pooled inner-validation R2, ties A.",
                Science="Development library previously observed; held external M07 not loaded. Paths and membership recorded in existing freeze. No target-dependent new covariates.",
                Fit_Notes="One fixed development recipe per path. Core feature ranks from that split only. Added features are outside K. S1 masks plus train-only S2 support on both arms. Shared R3 affine component accounted once per split.",
                Recommendation="Keep previously accepted incumbent. An Inner_Choice arm can be reported as a supplemental internal development candidate, even if its OOF metrics improve; this stage does not reselect or freeze a final model using outer labels.",
                Budget=TASK_BUDGET,Tasks=plans,Input_SHA256=sources)
    fpath=OUT/"MI03_Search_Freeze.json"
    if fpath.exists() and load(fpath)!=freeze:
        raise ValueError("Existing scientific freeze differs. Preserve the frozen run and diagnose before fitting.")
    if not fpath.exists():
        dump(fpath,freeze)
    print("Frozen paired programs:",[(t,p["Run_Arms"],p["Fit_Upper_Bound"]) for t,p in plans.items()],flush=True)


class FitCounter:
    def __init__(self, path, ceiling, fingerprint):
        self.path=path
        self.ceiling=ceiling
        self.fingerprint=fingerprint
        self.history=[]
        if path.is_file():
            payload=load(path)
            if payload["Freeze_SHA256"]!=fingerprint:
                raise ValueError(f"Run receipt belongs to another scientific freeze: {path}")
            self.history=payload["Fits"]

    def charge(self, **details):
        if len(self.history)>=self.ceiling:
            raise ValueError(f"Predeclared new-fit budget exhausted: {self.path}")
        self.history.append(details)
        dump(self.path,dict(Freeze_SHA256=self.fingerprint,Fits=self.history))


def baseline_stratum(data,rid):
    return str(data.strata.loc[rid])


def split_model(stable,data,material,plan,train,held,phase,folder,counter):
    import joblib

    responses={}
    shared={}
    entries={}
    predictions={}
    for arm in ("A","B","M") if plan["Missingness_Only_Fallback"] else ("A","B"):
        branch={}
        for spec in plan["Recipes"]:
            path=spec["Path"]
            fields=plan["Features"][path] if arm=="B" or (arm=="M" and path=="Fallback") else []
            inherited=("B",path) if arm=="M" and path!="Fallback" else ("A",path)
            if arm!="A" and not fields:
                predictions[arm,path]=predictions[inherited]
                branch[path]=dict(entries[inherited],Reused_From=inherited[0])
                entries[arm,path]=branch[path]
                continue
            fit_ids=stable.ancestor.scope_ids(spec,data.baseline,train)
            held_ids=stable.ancestor.scope_ids(spec,data.baseline,held)
            if not held_ids:
                predictions[arm,path]=pd.Series(dtype=float)
                branch[path]=dict(Status="No_Applicable_Held_Rows",Path=path,Features=[])
                entries[arm,path]=branch[path]
                continue
            if len({data.groups[r] for r in fit_ids})<2:
                raise ValueError(f"Fewer than two train groups for {data.task}/{path}/{phase}")
            key=(path,spec["Transform"],spec.get("Alpha"),spec.get("Shrink",1.))
            if key not in responses:
                if path=="R3":
                    counter.charge(Phase=phase,Arm="Shared",Path=path,Component="Affine")
                responses[key]=stable.response(data,spec,fit_ids)
            derived,vocabulary=encode(material,fit_ids,fields,arm)
            extras=dict(data.extras)
            if len(derived.columns):
                extras[path]=data.extras[path].join(derived)
            # Reuse the original selector/preprocessor. Only the extra block differs across arms.
            inputs=SimpleNamespace(**(vars(data)|dict(extras=extras,task=data.task,classified=False)))
            arrays=stable.SplitArrays(inputs,train,held)
            arrays.targets[key]=(*[fit_ids,held_ids],*responses[key],
                                 stable.sha256(responses[key][0].to_numpy().tobytes()).hexdigest())
            arrays.shared=shared
            fitted=arrays.get(spec,"mask_support",audit=True)
            x,x_held,cols,sem,prep,_=fitted.arrays
            counter.charge(Phase=phase,Arm=arm,Path=path,Component=spec["Family"])
            estimator=stable.h.model_for(spec,data.definitions,False,data.seed)
            estimator.fit(x,fitted.target.to_numpy())
            predictor=stable.StabilityPredictor(spec,prep,estimator,fitted.state,False,fitted.rules,fitted.mode)
            prediction=stable.mechanisms.restore(spec,estimator.predict(x_held),
                                                data.baseline.loc[held_ids],fitted.state)
            if not np.isfinite(prediction).all():
                raise ValueError(f"Nonfinite {data.task}/{path}/{phase}/{arm}")
            saved_path,saved_sha="",""
            if phase.startswith("outer"):
                model=folder/f"{arm}_{path}.joblib"
                tmp=model.with_suffix(".tmp")
                joblib.dump(dict(Predictor=predictor,New_Features=fields,Vocabulary=vocabulary,
                                 Arm=arm,Configuration=spec),tmp,compress=3)
                tmp.replace(model)
                saved_path,saved_sha=reference(model),digest(model)
            prediction=pd.Series(prediction,index=held_ids)
            selected=[c for c in cols if c.startswith(("J2_MI_","MI_Cat_","J2_THR_","J2_FS_Test","J2_TS_Test"))]
            summary=dict(Status="Success",Path=path,Candidate_ID=spec["ID"],Family=spec["Family"],
                         Parameters=spec["Parameters"],View=spec["View"],Configured_K=spec["K"],
                         Effective_K=len(prep["Core_Columns"])-len(sem),Features=cols,Selected_New_Columns=selected,
                         Vocabulary=vocabulary,Model_Path=saved_path,Model_SHA256=saved_sha,Training_Rows=len(fit_ids),
                         Training_Groups=len({data.groups[r] for r in fit_ids}),Held_Rows=len(held_ids),
                         Stability_Mode=fitted.mode,Training_Support_Events=sum(e["Partition"]=="Train" for e in fitted.events),
                         Held_Support_Events=sum(e["Partition"]=="Held" for e in fitted.events),
                         Held_Support_Detail=[e for e in fitted.events if e["Partition"]=="Held"],
                         Reused_From="")
            predictions[arm,path]=prediction
            entries[arm,path]=summary
            branch[path]=summary
        fallback=predictions[arm,plan["Recipes"][0]["Path"]]
        if len(plan["Recipes"])>1:
            final=known_route(fallback,predictions[arm,plan["Recipes"][1]["Path"]],data.baseline)
        else:
            final=fallback
        if list(final.index)!=list(held):
            raise ValueError(f"Prediction roster changed for {data.task}/{phase}/{arm}")
        yield arm,branch,final


def check_checkpoint(payload,freeze_sha,train,held):
    if (payload["Freeze_SHA256"],payload["Train"],payload["Held"])!=(freeze_sha,train,held):
        raise ValueError("Valid checkpoint must match its freeze and exact split")
    for components in payload["Components"].values():
        for entry in components.values():
            if entry.get("Model_Path") and digest(ROOT/entry["Model_Path"])!=entry["Model_SHA256"]:
                raise ValueError(f"Previously saved estimator differs: {entry['Model_Path']}")


def evaluate_split(stable,data,material,plan,train,held,phase,folder,counter,fingerprint):
    checkpoint=folder/(phase+".json")
    if checkpoint.is_file():
        existing=load(checkpoint)
        check_checkpoint(existing,fingerprint,train,held)
        return existing
    result=dict(Freeze_SHA256=fingerprint,Train=train,Held=held,Components={},Predictions={})
    for arm,components,prediction in split_model(stable,data,material,plan,train,held,phase,folder,counter):
        result["Components"][arm]=components
        result["Predictions"][arm]=prediction.to_list()
    dump(checkpoint,result)
    return result


def fit_task(task):
    from threadpoolctl import threadpool_limits
    path=OUT/"MI03_Search_Freeze.json"
    freeze=load(path)
    fp=digest(path)
    for name,d in freeze["Input_SHA256"].items():
        if digest(ROOT/name)!=d:
            raise ValueError(f"Bound input changed: {name}")
    plan=freeze["Tasks"][task]
    if plan["Status"]!="Paired":
        print(task,plan["Status"],flush=True)
        return
    stable,cfg,ledger,groups,parts,data=get_ancestor()
    material=read(OUT/"MI02P1_Updated_Material_Features.csv").set_index(["Task","Record_ID"]).loc[task]
    scope=OUT/"Runs"/task
    scope.mkdir(parents=True,exist_ok=True)
    lock=scope/"active.lock"
    with lock.open("x",encoding="utf-8") as handle:
        import os
        handle.write(str(os.getpid()))
    try:
        counter=FitCounter(scope/"fits.json",TASK_BUDGET[task],fp)
        task_data=data[task]
        with threadpool_limits(limits=1):
            for outer in range(1,6):
                folder=scope/f"outer_{outer}"
                folder.mkdir(exist_ok=True)
                selection_path=folder/"selection.json"
                inner=[]
                for i in range(1,6):
                    train,val=stable.split(task_data,str(outer),str(i))
                    inner.append(evaluate_split(stable,task_data,material,plan,train,val,f"inner_{outer}_{i}",folder,counter,fp))
                cert={}
                for arm in ("A","B"):
                    ids=[r for trial in inner for r in trial["Held"]]
                    predictions=[value for trial in inner for value in trial["Predictions"][arm]]
                    y=task_data.labels.loc[ids].to_numpy()
                    cert[arm]=statistics(pd.DataFrame(dict(Target=y,Prediction=predictions,
                                                           Group_B_ID=[groups[r] for r in ids])))
                chosen="B" if cert["B"]["R2"]>cert["A"]["R2"]+1e-12 else "A"
                train,test=stable.split(task_data,str(outer))
                result=evaluate_split(stable,task_data,material,plan,train,test,f"outer_{outer}",folder,counter,fp)
                dump(selection_path,dict(Freeze_SHA256=fp,Inner_Choice=chosen,Inner_Statistics=cert,
                                         Outer_Artifact_SHA256=digest(folder/f"outer_{outer}.json")))
                print(f"{task} fold {outer}/5 saved. Counted fits: {len(counter.history)}",flush=True)
    finally:
        lock.unlink()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    command=parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--prepare",action="store_true")
    command.add_argument("--fit-task",choices=list(BLOCKS))
    args=parser.parse_args()
    if args.prepare:
        prepare()
    else:
        fit_task(args.fit_task)
