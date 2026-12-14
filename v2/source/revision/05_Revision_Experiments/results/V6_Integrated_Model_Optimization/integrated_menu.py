"""Finite K01–K05 candidate design from the accepted J-study configuration."""
from collections import Counter
from copy import deepcopy


TASK_ORDER=("PHRR","THR","Tg","TS_MPa","FS_MPa",
            "LOI","Delta_LOI","Delta_THR",
            "Char_yield","Delta_PHRR","Delta_CY","UL94_V0")
CORE_MODELS={
    "LOI":("GBDT","ExtraTrees","Ridge","SoftVote"),
    "PHRR":("GBDT","LGBM","XGB","Ridge"),
    "THR":("GBDT","ExtraTrees","LGBM","Ridge"),
    "Tg":("XGB","GBDT","Ridge","SVR"),
    "TS_MPa":("XGB","GBDT","RF","Ridge"),
    "FS_MPa":("RF","GBDT","ExtraTrees","Ridge"),
}
RESIDUAL_TASKS={"PHRR","THR","Tg","TS_MPa","FS_MPa"}
RELATIVE_RESIDUAL_TASKS={"PHRR","THR","TS_MPa","FS_MPa"}

# The registered alternatives are coupled settings, not a Cartesian product.
# Index zero of each family remains the accepted submission-derived anchor.
TREE_OPTIONS={
    "RF":(
        dict(n_estimators=220,max_depth=4,min_samples_leaf=4,max_features="sqrt"),
        dict(n_estimators=250,max_depth=8,min_samples_leaf=2,max_features=.65),
        dict(n_estimators=260,max_depth=12,min_samples_leaf=1,max_features=.8),
        dict(n_estimators=240,max_depth=None,min_samples_leaf=4,max_features="sqrt"),
    ),
    "ExtraTrees":(
        dict(n_estimators=220,max_depth=4,min_samples_leaf=4,max_features="sqrt"),
        dict(n_estimators=270,max_depth=8,min_samples_leaf=2,max_features=.7),
        dict(n_estimators=280,max_depth=12,min_samples_leaf=1,max_features=.9),
        dict(n_estimators=260,max_depth=None,min_samples_leaf=4,max_features=.6),
    ),
    "GBDT":(
        dict(n_estimators=145,max_depth=1,learning_rate=.06,min_samples_leaf=4,subsample=.9),
        dict(n_estimators=185,max_depth=2,learning_rate=.045,min_samples_leaf=2,subsample=.85),
        dict(n_estimators=220,max_depth=3,learning_rate=.03,min_samples_leaf=3,subsample=.8),
        dict(n_estimators=190,max_depth=4,learning_rate=.025,min_samples_leaf=4,subsample=.9),
    ),
    "XGB":(
        dict(n_estimators=170,max_depth=2,learning_rate=.045,min_child_weight=5,
             reg_alpha=.5,reg_lambda=5.,subsample=.9,colsample_bytree=.7),
        dict(n_estimators=185,max_depth=3,learning_rate=.045,min_child_weight=3,
             reg_alpha=.2,reg_lambda=3.,subsample=.8,colsample_bytree=.85),
        dict(n_estimators=195,max_depth=4,learning_rate=.035,min_child_weight=4,
             reg_alpha=.4,reg_lambda=5.,subsample=.85,colsample_bytree=.8),
        dict(n_estimators=185,max_depth=5,learning_rate=.035,min_child_weight=6,
             reg_alpha=.6,reg_lambda=6.,subsample=.8,colsample_bytree=.7),
    ),
    "LGBM":(
        dict(n_estimators=155,num_leaves=7,min_child_samples=18,learning_rate=.055,
             reg_alpha=.35,reg_lambda=4.,subsample=.9,colsample_bytree=.8),
        dict(n_estimators=175,num_leaves=11,min_child_samples=9,learning_rate=.045,
             reg_alpha=.2,reg_lambda=2.,subsample=.85,colsample_bytree=.8),
        dict(n_estimators=200,num_leaves=15,min_child_samples=11,learning_rate=.04,
             reg_alpha=.4,reg_lambda=3.,subsample=.85,colsample_bytree=.8),
        dict(n_estimators=185,num_leaves=23,min_child_samples=16,learning_rate=.035,
             reg_alpha=.5,reg_lambda=5.,subsample=.8,colsample_bytree=.7),
    ),
}


def family_definitions(prior_j_config):
    banks=deepcopy(prior_j_config["Family_Definitions"])
    for kind, bank in banks.items():
        for family, settings in TREE_OPTIONS.items():
            for params in settings:
                option=deepcopy(params)
                if family in {"RF","ExtraTrees"} and kind=="Classification":
                    option["class_weight"]="balanced"
                if family=="XGB" and kind=="Regression":
                    option["objective"]="reg:squarederror"
                # The LightGBM wrapper requires a positive bagging frequency
                # for the registered row subsampling fraction to be effective.
                if family=="LGBM":
                    option["subsample_freq"]=1
                bank[family].append(option)
        if kind=="Regression":
            bank["Ridge"].extend([{"alpha":.25},{"alpha":30.},{"alpha":100.}])
            bank["SVR"].extend([
                {"kernel":"rbf","C":12.,"gamma":"scale","epsilon":.07},
                {"kernel":"rbf","C":8.,"gamma":"auto","epsilon":.15},
            ])
            bank["SoftVote"].append({"Members":["GBDT","ExtraTrees","RF"],"Member_Option":1,
                                     "Weights":[1.,1.,1.]})
        else:
            bank["Logistic"].append({"class_weight":"balanced","solver":"lbfgs","C":2.,"max_iter":5000})
            bank["SVC"].append({"kernel":"rbf","C":3.,"gamma":"auto","probability":False,
                                "class_weight":"balanced"})
    return banks


def profile(view,k,family,option=0,transform="native",**settings):
    return dict(View=view,K=k,Family=family,Option=option,Transform=transform,**settings)


def dims(case):
    view,k=case["View"],case["Fixed_K"]
    existing=[x for x in case["Historical_Grid"] if x is not None]
    low=min(existing)
    near=next(x for x in case["Full_Pool_Anchors"] if x not in {None,k,low})
    return view,k,low,near


def primary_profiles(case):
    task=case["Task"]
    a,b,c,d=CORE_MODELS[task]
    v,k,low,near=dims(case)
    alt="compact" if v in {"descriptors","morgan_r3"} else "morgan_r3"
    alternate_k=min(128,max(low,48))
    entries=[
        profile("descriptors",None,"Ridge"),
        profile(v,k,a),
        profile(v,k,b),
        profile(v,k,c),
        profile(v,low,a,1),
        profile(alt,alternate_k,b,1),
        profile("morgan_r3",min(192,max(low,96)),c,1),
        profile(v,near,a,2),
        profile("descriptors",None,b,2),
        profile(v,low,d,1),
        profile(alt,min(192,max(low+16,80)),c,2),
        profile("descriptors",None,a,3),
        profile(v,k,a,4),
        profile(v,near,d),
    ]
    # Place higher leaf-count LightGBM alternatives on the cone THR
    # representations, beside the 7- and 11-leaf PHRR alternatives.
    if task=="THR":
        entries[6]["Option"]=3
        entries[10]["Option"]=4
    if task=="LOI":
        entries[3]["Option"]=2
        entries[8]["Option"]=3
    if task=="Tg":
        entries[9]["Option"]=2
        entries[13]["Option"]=3
    if task=="TS_MPa":
        entries[13]["Option"]=3
    if task=="FS_MPa":
        entries[13]["Option"]=4
    return entries


def primary_banks(case):
    task=case["Task"]
    base=primary_profiles(case)
    for path in ("Fallback","C","D"):
        entries=[{**x} for x in base]
        if task in {"PHRR","THR"}:
            # Compare positive endpoint transforms against exactly matching
            # native model configurations already in each compact menu.
            entries[-2] = {**entries[4],"Transform":"log1p"}
            entries[-1] = {**entries[8],"Transform":"log1p"}
        yield path,entries
    if task not in RESIDUAL_TASKS:
        return
    baseline=base[:11]
    yield "R1",[*(dict(x) for x in baseline),{**baseline[1],"Shrink":.5}]
    if task in RELATIVE_RESIDUAL_TASKS:
        yield "R2",[*(dict(x) for x in baseline[:10]),{**baseline[1],"Transform":"relative"},
                    {**baseline[8],"Transform":"relative"}]
    else:
        yield "R2",[*(dict(x) for x in baseline),{**baseline[2],"Shrink":.5}]
    affine=[{**x,"Alpha":32. if i in {0,3,8} else 8.} for i,x in enumerate(baseline)]
    yield "R3",[*affine,{**affine[1],"Shrink":.5}]


def auxiliary_banks(case):
    task=case["Task"]
    v,k,low,near=dims(case)
    a,b={
        "Char_yield":("LGBM","ExtraTrees"),"Delta_LOI":("GBDT","RF"),
        "Delta_THR":("GBDT","LGBM"),"Delta_PHRR":("ExtraTrees","GBDT"),"Delta_CY":("ExtraTrees","Ridge"),
    }[task]
    native=[profile("descriptors",None,"Ridge"),profile(v,k,a),profile(v,k,b),
            profile(v,low,a,1),profile(v,near,b,1),profile("compact",min(96,max(48,low)),"Ridge",2)]
    if task in {"Char_yield","Delta_LOI","Delta_CY"}:
        transform="logit100" if task=="Char_yield" else "asinh"
        native.extend([{**native[0],"Transform":transform},{**native[3],"Transform":transform}])
    for path in ("Fallback","C","D"):
        # D shares the control-scale variants with C, with additional block
        # columns handled by the runner under the same split-local pipeline.
        yield path,[{**x} for x in native]
    if task in {"Delta_PHRR","Delta_THR"}:
        yield "RelativeDelta",[{**x,"Transform":"relative"} for x in native[:4]]


def classification_profiles(case):
    v,k,low,near=dims(case)
    return [
        profile("descriptors",None,"Logistic"),
        profile("descriptors",None,"Logistic",2),
        profile(v,k,"GBDT"),
        profile(v,low,"GBDT",1),
        profile(v,near,"GBDT",2),
        profile(v,k,"ExtraTrees",2),
        profile("compact",96,"RF",1),
        profile(v,near,"XGB",2),
        profile(v,low,"LGBM",1),
        profile("compact",128,"SVC",2),
    ]


def build_cases(prior_j_config):
    previous={case["Task"]:case for case in prior_j_config["Cases"]}
    if set(previous)!=set(TASK_ORDER) or len(previous)!=len(prior_j_config["Cases"]):
        raise ValueError("Accepted refinement freeze must cover the twelve distinct formal tasks")
    cases=[]
    for task in TASK_ORDER:
        case=deepcopy(previous[task])
        if task=="UL94_V0":
            banks=[("UL94",classification_profiles(case))]
        elif task in CORE_MODELS:
            banks=primary_banks(case)
        else:
            banks=auxiliary_banks(case)
        menu=[{"Path":path,**entry} for path,entries in banks for entry in entries]
        for i,candidate in enumerate(menu,1):
            key=f"I{i:03}"
            candidate["ID"]=key
            if key in case["Registry"]:
                raise ValueError(f"Integrated candidate ID already exists in {task}: {key}")
            case["Registry"][key]=candidate
        case["Views"]=list(dict.fromkeys(c["View"] for c in menu))
        case["Menu"]=menu
        case["Counts_By_Path"]=dict(Counter(c["Path"] for c in menu))
        cases.append(case)
    return cases

