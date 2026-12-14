"""Freeze and run the authorized targeted comparisons on existing Group-B memberships."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
from time import perf_counter
import warnings

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FROZEN = HERE.with_name("V6_Final_Frozen_Modeling_Data")
PRIOR = HERE.with_name("V6_M02_Primary_Modeling")
OLD_RUN = FROZEN / "M02_Formal_Run"
CONFIG = HERE / "Targeted_Search_Freeze.json"
BASE_VALUES = HERE / "Baseline_Eligibility.csv"
BASE_FOLDS = HERE / "Baseline_Paired_Folds.csv"
FEATURES = HERE / "Feature_Additions.csv"
CORES = ("LOI", "PHRR", "THR", "UL94_V0", "Tg", "TS_MPa")
OUTERS = ("1", "2", "3", "4", "5")
BASE_COL = "Extra_Known_Matched_Baseline"

sys.path[:0] = [str(FROZEN), str(PRIOR)]
import m02_train as m
from freeze_training_search import FILES, verify_frozen
from targeted_features import ADDED, SPECIAL, TargetedFoldFeatureSelection

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif, f_regression
from threadpoolctl import threadpool_limits


def case_rows_and_groups(rows):
    ids = {r["Record_ID"] for r in rows}
    return len(ids), len({r["Group_B_ID"] for r in rows})


def pooled_r2(target, prediction):
    y = np.asarray(target, dtype=float)
    error = y - np.asarray(prediction, dtype=float)
    spread = np.sum((y - y.mean()) ** 2)
    return 1 - float(np.sum(error ** 2) / spread) if spread > 0 else None


def pick_winner(menu, results, objective):
    scores = [(i, c, results[c["ID"]][objective]) for i, c in enumerate(menu)
              if results[c["ID"]][objective] is not None and math.isfinite(results[c["ID"]][objective])]
    if not scores:
        raise ValueError("No fully observed candidate for " + objective)
    floor = min(loss for _, _, loss in scores)
    return min((row for row in scores if row[2] <= floor + 1e-12),
               key=lambda row: (math.inf if row[1]["K"] is None else row[1]["K"], row[0]))[1]


def audited_partition(train, test, groups, expected):
    left, right = set(train), set(test)
    if (not left or not right or len(left) != len(train) or len(right) != len(test) or left & right
            or left | right != expected or {groups[r] for r in left} & {groups[r] for r in right}):
        raise ValueError("Empty, incomplete, repeated or overlapping record/Group-B split")


def compare_case_rows(left, right):
    def keys(rows):
        return [(r["Record_ID"], r["Group_B_ID"], r["Target"]) for r in rows]
    if keys(left) != keys(right):
        raise ValueError("Paired arms disagree on actual outer test rows, groups or labels")


class AugmentedSelector:
    """Transform observed deterministic additions separately to preserve the base preparation."""
    def __init__(self, base, extra_columns, train, y, classification):
        self.base = base
        self.extra_columns = tuple(extra_columns)
        self.fit_ids_ = tuple(train.index)
        self.ranks_ = dict(base.ranks_)
        self.extras = {}
        for name in self.extra_columns:
            valid = train[name].dropna()
            variance = float(valid.var(ddof=0)) if len(valid) else 0.
            if variance > base.variance_threshold:
                self.extras[name] = (float(valid.mean()), float(np.sqrt(variance)))
        if self.extras:
            values = self._extra_transform(train)
            ranked = [n for n in self.extras if n != BASE_COL]
            if ranked:
                scorer = f_classif if classification else f_regression
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    scores = scorer(values[ranked], y.to_numpy())[0]
                self.ranks_.update({n: float(s) if not np.isnan(s) else -np.inf
                                    for n, s in zip(ranked, scores, strict=True)})

    def _extra_transform(self, frame):
        return pd.DataFrame({n: ((frame[n] - mean) / std).fillna(0.)
                             for n, (mean, std) in self.extras.items()}, index=frame.index)

    def transform(self, frame):
        return pd.concat((self.base.transform(frame.loc[:, self.base.columns]),
                          self._extra_transform(frame)), axis=1)


def fit_transform(frame, train_ids, test_ids, labels, classification, extra_columns=None):
    cols = tuple(c for c in frame if c.startswith("Extra_")) if extra_columns is None else tuple(extra_columns)
    if not cols:
        if SPECIAL.intersection(frame.columns):
            train, test = frame.loc[list(train_ids)], frame.loc[list(test_ids)]
            if not train.index.equals(labels.index) or train.index.intersection(test.index).size:
                raise ValueError("Training and validation partitions disagree")
            selector=TargetedFoldFeatureSelection(frame.columns,k=len(frame.columns),classification=classification)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",RuntimeWarning)
                selector.fit(train,labels)
            return selector.transform(train),selector.transform(test),selector
        left, right, _, selector = m.make_selection(frame, train_ids, test_ids, labels, classification)
        return left, right, selector
    train, test = frame.loc[list(train_ids)], frame.loc[list(test_ids)]
    base_cols = [c for c in frame if c not in cols]
    _, _, base = fit_transform(frame[base_cols], train_ids, test_ids, labels, classification, ())
    if np.isinf(train[list(cols)].to_numpy()).any() or np.isinf(test[list(cols)].to_numpy()).any():
        raise ValueError("Nonfinite augmented input")
    selector = AugmentedSelector(base, cols, train, labels, classification)
    return selector.transform(train), selector.transform(test), selector


def selected_columns(frame, selector, k):
    cols = m.columns_for_k(frame.columns, selector.ranks_, k)
    return (*cols, BASE_COL) if BASE_COL in frame and BASE_COL not in cols else cols


def baseline_partition_files():
    for path in (BASE_VALUES, BASE_FOLDS, FEATURES):
        if not path.is_file():
            raise FileNotFoundError(path)


def helpers_fingerprints():
    paths = [HERE / name for name in ("targeted_runner.py", "targeted_baseline.py", "targeted_features.py")]
    paths.extend((BASE_VALUES, BASE_FOLDS, FEATURES, OLD_RUN / "V6_Final_M02_Artifacts_SHA256.csv"))
    return {path.relative_to(ROOT).as_posix(): m.sha(path) for path in paths}


def candidate(identifier, view, k, family, option, origin):
    return dict(ID=identifier, View=view, K=k, Family=family, Option=option, Origin=origin)


def menus(frozen, task):
    case = next(c for c in frozen["Cases"] if c["Task"] == task and c["Analysis_Set"] == m.PRIMARY)
    base = [candidate(f"B{n:03}", c["View"], c["K_Max_Ranked_Numeric"], c["Family"], c["Parameter_Option"], "B0")
            for n,c in enumerate(case["Candidates"], 1)]
    families = tuple(frozen["Family_Definitions"]["Classification" if task == "UL94_V0" else "Regression"])
    grids = {
        "LOI": (("compact", 64), ("compact", 160), ("compact", 260), ("maccs_descriptors", 128)),
        "PHRR": (("compact", 64), ("compact", 160), ("compact", 256), ("compact", 330)),
        "THR": (("descriptors", 32), ("compact", 64), ("full_interaction", 128), ("morgan_r3", 160)),
        "UL94_V0": (("compact", 64), ("morgan_r3", 96), ("morgan_r3", 192), ("morgan_r3", 384)),
        "Tg": (("compact", 48), ("morgan_r3", 48), ("morgan_r3", 128), ("morgan_r3", 270)),
        "TS_MPa": (("compact", 64), ("compact", 96), ("compact", 140), ("compact_interaction", 96)),
    }
    view_features = {t: v for t, v in zip(CORES, (("compact",128), ("compact",160),
                    ("descriptors",48), ("morgan_r3",128), ("morgan_r3",128), ("compact",96)),strict=True)}
    additions = [(v, k, family, n) for v,k in grids[task] for family in families for n in range(2)]
    # Exactly one restored-block view, evaluated at the predeclared mid-range K with two complementary learners.
    augmented_view, augmented_k = view_features[task]
    additions.extend((f"augmented:{augmented_view}", augmented_k, family, 0)
                     for family in ("Ridge" if task != "UL94_V0" else "Logistic", "ExtraTrees"))
    additions.append(("maccs",64,"ExtraTrees",0))
    f = [candidate(f"F{n:03}", *x, "F") for n,x in enumerate(additions,1)]
    existing_vk = list(dict.fromkeys((c["View"],c["K"]) for c in base))
    c = [candidate(f"C{n:03}", *x, "C") for n,x in enumerate(
        ((v,k,family,2) for v,k in existing_vk for family in families if family != "SoftVote"),1)]
    # Two mixed comparisons only for Tg/TS, with the restored mid-range block and capacity.
    joint = ([candidate(f"J{n}", f"augmented:{augmented_view}", augmented_k, family, 2, "U")
              for n,family in enumerate(("ExtraTrees", "XGB"),1)] if task in {"Tg","TS_MPa"} else [])
    all_candidates = base + f + c + joint

    def arm(menu, objective="V6_Loss"):
        return dict(Candidate_IDs=[x["ID"] for x in menu], Objective=objective)

    arms = dict(B0=arm(base), F=arm(base+f), C=arm(base+c))
    if task != "UL94_V0":
        arms["U_MAE"] = arm(all_candidates)
    arms["U"] = arm(all_candidates, "V6_Loss" if task == "UL94_V0" else "R2_Loss")
    return all_candidates, arms


def family_definitions(frozen):
    definitions = deepcopy(frozen["Family_Definitions"])
    custom = {
        "RF": dict(n_estimators=300,max_depth=8,min_samples_leaf=2),
        "ExtraTrees": dict(n_estimators=300,max_depth=8,min_samples_leaf=2),
        "GBDT": dict(n_estimators=150,max_depth=3,learning_rate=.035,subsample=.85),
        "XGB": dict(n_estimators=180,max_depth=3,learning_rate=.035,reg_alpha=.3,reg_lambda=2.,
                    subsample=.8,colsample_bytree=.75),
        "LGBM": dict(n_estimators=180,max_depth=4,num_leaves=11,min_child_samples=12,
                     learning_rate=.035,reg_alpha=.3,reg_lambda=2.,colsample_bytree=.75),
        "Ridge": dict(alpha=30.),
        "SVR": dict(C=5.,kernel="rbf",gamma="scale",epsilon=.1),
        "Logistic": dict(C=4.,penalty="l2",solver="liblinear"),
        "SVC": dict(C=5.,kernel="rbf",gamma="scale"),
    }
    for group in definitions.values():
        for family in group.keys() & custom.keys():
            group[family].append(custom[family])
    return definitions


def pair_arms():
    candidates = [candidate(f"P{n}", "descriptors", k, family, option, "Paired")
                  for n,(k,family,option) in enumerate(
                      ((k,family,option) for k in (8,16) for family,option in (("Ridge",1),("RF",0))),1)]
    arms = {name:dict(Candidate_IDs=[c["ID"] for c in candidates],Objective="V6_Loss") for name in ("A","B")}
    return candidates, arms


def source_members(frozen_rows, pairing_rows, admitted):
    grouped = defaultdict(lambda: defaultdict(list))
    groups = {r["Record_ID"]:r["Group_B_ID"] for r in admitted.values()}
    if any(r["Analysis_Set"] == m.PRIMARY for r in pairing_rows):
        raise ValueError("Pair fold name collides with the frozen main cohort")
    for r in [*(r for r in frozen_rows if r["Analysis_Set"] == m.PRIMARY and r["Task"] in CORES), *pairing_rows]:
        cohort = "Core" if r["Analysis_Set"] == m.PRIMARY else r["Analysis_Set"]
        task, record = r["Task"], r["Record_ID"]
        if (task,record) not in admitted or groups[record] != r["Group_B_ID"] or r["Split_Group_ID"] != groups[record]:
            raise ValueError("Fold outside formally admitted records or Group-B mapping")
        grouped[cohort,task][r["Outer_Fold"],r["Inner_Fold"],r["Split_Role"]].append(record)
    original = defaultdict(set)
    for r in frozen_rows:
        if r["Analysis_Set"] in {m.PRIMARY,"Paired_Pred_AB"}:
            original[r["Analysis_Set"],r["Task"],r["Outer_Fold"],r["Inner_Fold"],r["Split_Role"]].add(r["Record_ID"])
    for (cohort,task), index in grouped.items():
        if len(index) != 60:
            raise ValueError(f"Not exactly 60 split roles for {cohort}/{task}")
        outer_keys = Counter(r for o in OUTERS for r in index[o,"","outer_test"])
        expected = set(outer_keys)
        if any(n != 1 for n in outer_keys.values()):
            raise ValueError("Outer test rows are not exactly-once")
        if cohort=="Core":
            assert expected == {r for t,r in admitted if t==task}
        else:
            sources = {source for source in (m.PRIMARY,"Paired_Pred_AB") if all(
                set(ids) == original[source,task,*split] & expected for split,ids in index.items())}
            if not sources:
                raise ValueError(f"Pair membership is not an exact restriction of a saved protocol {cohort}/{task}")
        for outer in OUTERS:
            train, test = index[outer,"","outer_train"], index[outer,"","outer_test"]
            audited_partition(train,test,groups,expected)
            fold_valid = Counter()
            for inner in OUTERS:
                a,b=index[outer,inner,"inner_train"],index[outer,inner,"inner_validation"]
                audited_partition(a,b,groups,set(train))
                fold_valid.update(b)
                if task == "UL94_V0":
                    assert all({admitted[task,r]["Target_Usable"] for r in part} == {"0","1"} for part in (a,b,train,test))
            if fold_valid != Counter(train):
                raise ValueError("Inner validation rows are not exactly-once")
    return grouped, groups


def source_data():
    baseline_partition_files()
    frozen, sha = verify_frozen()
    if sha != "335a68a855f591d2c3d2ad202ebc28046f96e2e333dd09f10dfebc562ff8f81b":
        raise ValueError("Unexpected approved search freeze")
    ledger = m.table(FROZEN / FILES["ledger"])
    formal = {(r["Task"],r["Record_ID"]):r for r in ledger if r["Formal_Admission"]=="Yes"}
    if len(formal)!=4186 or len(ledger)!=7188:
        raise ValueError("Frozen approval keys changed")
    final_folds=m.table(FROZEN / FILES["folds"])
    paired=m.table(BASE_FOLDS)
    baselines={(r["Task"],r["Record_ID"]):r for r in m.table(BASE_VALUES)}
    for r in paired:
        member=baselines[r["Task"],r["Record_ID"]]
        control=r["Matched_Baseline_Record_ID"]
        if (member["Pair_Admission"]!="Yes" or member["Role"]!="Modified" or
                member["Group_B_ID"]!=r["Group_B_ID"] or not math.isfinite(float(member["Baseline_Value"])) or
                control and (control==r["Record_ID"] or member["Control_Group_B_ID"]!=r["Group_B_ID"])):
            raise ValueError("Baseline pair mixes self target, unauthorized rows or controls from a different group")
    index,groups=source_members(final_folds,paired,formal)
    return frozen,sha,formal,index,groups


def build_config():
    frozen,sha,formal,index,groups = source_data()
    definitions=family_definitions(frozen)
    cases=[]
    for cohort, task in sorted(index,key=lambda k:(k[0]!="Core",
                                    CORES.index(k[1]) if k[1] in CORES else 12,k[0],k[1])):
        ids={r for (o,i,role),rs in index[cohort,task].items() if role=="outer_test" for r in rs}
        candidates,arms=menus(frozen,task) if cohort=="Core" else pair_arms()
        plan=candidates if cohort!="Core" or task!="UL94_V0" else [x for x in candidates if x["Origin"]!="B0"]
        params=definitions["Classification" if task=="UL94_V0" else "Regression"]
        budget=25*sum(m.constituent_count(c["Family"],params[c["Family"]][c["Option"]]) for c in plan)
        multiplier=2 if cohort!="Core" else 1
        cases.append(dict(Task=task,Cohort=cohort,Records=len(ids),Groups=len({groups[r] for r in ids}),
            Candidates=candidates,Arms=arms,Inner_Max_Assessments=25*len(plan)*multiplier,
            Inner_Max_Base_Fits=budget*multiplier))
    return dict(Status="FROZEN_BEFORE_TARGETED_FITS",Frozen_M02_Config_SHA256=sha,Seed=frozen["Seed"],
        Family_Definitions=definitions,Inputs_SHA256=helpers_fingerprints(),Cases=cases,
        Rationale={"F":"Same B0 loss/capacity; augment View/K", "C":"Same B0 loss/views; augment capacity",
          "U":"Regression maximize pooled inner OOF R2 using actual predictions; UL94 unchanged weighted AP",
          "U_MAE":"Same union as U, selection by B0 equal-group MAE",
          "Pairs":"Actual frozen paired or restricted main members; add one independently measured matching baseline",
          "Chronology":"Development after submission and final M02 outer metrics were observed. M07 excluded."},
        Created_At=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def prepare():
    if CONFIG.exists():
        raise FileExistsError(f"Use existing locked configuration {CONFIG}")
    cfg=build_config()
    m.save_json(CONFIG,cfg)
    budget=sum(c["Inner_Max_Assessments"] for c in cfg["Cases"])
    print(f"FROZEN {len(cfg['Cases'])} cases and {budget} planned inner assessments, SHA256 {m.sha(CONFIG)}",
          flush=True)


def evaluate_inner(candidate_spec, package, y_train, y_val, group_val, definitions, classification, seed):
    train, val, selector = package
    started=perf_counter()
    family, option, k = (candidate_spec[n] for n in ("Family","Option","K"))
    columns=selected_columns(train,selector,k)
    result=dict(Status="Failed",Fitted_Constituents=0)
    try:
        model=m.estimator(family,option,definitions,classification,seed)
        model.fit(train.loc[:,list(columns)].to_numpy(),y_train.to_numpy())
        result["Fitted_Constituents"]=m.constituent_count(family,definitions[family][option])
        pred, score, _=m.predict(model,val.loc[:,list(columns)].to_numpy(),classification)
        if not np.isfinite(pred).all() or not np.isfinite(score).all():
            raise ValueError("Nonfinite predictions")
        loss=m.candidate_loss(y_val,pred,score,group_val,classification)
        if classification:
            result.update(V6_Loss=loss)
        else:
            result.update(Group_Error_Sum=loss*len(set(group_val)),Group_Count=len(set(group_val)),
                          Prediction=pred.tolist())
        result.update(Status="Success",Effective_K=sum(n in selector.ranks_ for n in columns))
    except Exception as exc:
        result["Error"]=f"{type(exc).__name__}: {exc}"[:500]
    result["Seconds"]=round(perf_counter()-started,5)
    return result


def inner_search(menu, index, outer, frames, labels, groups, definitions, seed, task, out, freeze):
    classified=task=="UL94_V0"
    all_results=defaultdict(list)
    all_val=[]
    for inner in OUTERS:
        train, val = (index[outer,inner,role] for role in ("inner_train","inner_validation"))
        y_train,y_val=labels.loc[train],labels.loc[val]
        all_val.extend(val)
        receipt=out/f"inner_{inner}.json"
        if receipt.is_file():
            saved=m.read_json(receipt)
            if saved["Freeze_SHA256"]!=freeze or saved["Validation_IDs"]!=val or saved["Training_IDs"]!=train or (
                    list(saved["Results"])!=[c["ID"] for c in menu]):
                raise ValueError(f"Inner checkpoint mismatch: {receipt}")
            entries=saved["Results"]
        else:
            by_view=defaultdict(list)
            for c in menu:
                by_view[c["View"]].append(c)
            entries={}
            for view,candidates in by_view.items():
                package=fit_transform(frames[view],train,val,y_train,classified)
                for c in candidates:
                    entries[c["ID"]]=evaluate_inner(c,package,y_train,y_val,[groups[r] for r in val],
                                                   definitions,classified,seed)
            entries={c["ID"]:entries[c["ID"]] for c in menu}
            m.save_json(receipt,dict(Freeze_SHA256=freeze,Training_IDs=train,Validation_IDs=val,
                                   Results=entries))
            print(f"INNER {task} {out.parent.parent.parent.name} outer={outer} inner={inner} evaluations={len(entries)}",flush=True)
        for cid,x in entries.items():
            all_results[cid].append(x)
    aggregate={}
    for cid,entries in all_results.items():
        assert len(entries)==5
        value=dict(V6_Loss=None,R2_Loss=None,Fail_Count=sum(r["Status"]!="Success" for r in entries))
        if not value["Fail_Count"]:
            if classified:
                value["V6_Loss"]=sum(r["V6_Loss"] for r in entries)/5
            else:
                value["V6_Loss"]=sum(r["Group_Error_Sum"] for r in entries)/sum(r["Group_Count"] for r in entries)
                predictions=[p for r in entries for p in r["Prediction"]]
                r2=pooled_r2(labels.loc[all_val],predictions)
                value["R2_Loss"]=None if r2 is None else -r2
        aggregate[cid]=value
    counter=dict(Evaluated_Inner=sum(len(x) for x in all_results.values()),
                 Base_Inner_Fits=sum(r["Fitted_Constituents"] for vals in all_results.values() for r in vals),
                 Failed_Inner=sum(r["Status"]!="Success" for vals in all_results.values() for r in vals))
    return aggregate,counter


def old_checkpoint(task,outer,sha, test):
    directory=OLD_RUN/f"{m.TASKS.index(task)+1:02}_{task}"/f"outer_{outer}"
    chk=m.read_json(directory/"checkpoint.json")
    model=directory/"model.joblib"
    if (chk["Task"]!=task or chk["Outer"]!=outer or chk["Freeze_SHA256"]!=sha or
            chk["Model_SHA256"]!=m.sha(model) or [r["Record_ID"] for r in chk["OOF"]]!=test):
        raise ValueError(f"Frozen baseline checkpoint disagrees for {task}/{outer}")
    return chk,model


def selection(c, fit, score, objective, definitions):
    return dict(Candidate_ID=c["ID"],View=c["View"],Configured_K=c["K"] if c["K"] is not None else "ALL",
                Effective_K=fit["Effective_K"],Features=fit["Features"],Family=c["Family"],
                Parameters=definitions[c["Family"]][c["Option"]],Inner_Loss=score,Objective=objective)


def refit_and_predict(c, task, outer, frame, index, labels, groups, definitions, seed, folder):
    classification=task=="UL94_V0"
    train,test=(index[outer,"",name] for name in ("outer_train","outer_test"))
    y_train=labels.loc[train]
    left,right,selector=fit_transform(frame,train,test,y_train,classification)
    cols=selected_columns(left,selector,c["K"])
    estimator=m.estimator(c["Family"],c["Option"],definitions,classification,seed)
    estimator.fit(left.loc[:,list(cols)].to_numpy(),y_train.to_numpy())
    pred,score,kind=m.predict(estimator,right.loc[:,list(cols)].to_numpy(),classification)
    if not np.isfinite(pred).all() or not np.isfinite(score).all():
        raise ValueError("Nonfinite outer predictions")
    model=folder/f"{c['ID']}.joblib"
    temp=model.with_suffix(".tmp")
    joblib.dump(dict(selector=selector,columns=cols,model=estimator,score_kind=kind),temp,compress=3)
    temp.replace(model)
    oof=[dict(Task=task,Condition_Stratum="",Outer_Fold=outer,Record_ID=r,Group_B_ID=groups[r],
              Target=float(labels[r]),Prediction=float(yhat),Score=float(raw),Score_Kind=kind,
              Raw_Probability=float(raw) if kind=="raw_probability" else None)
         for r,yhat,raw in zip(test,pred,score,strict=True)]
    fit=dict(Effective_K=sum(n in selector.ranks_ for n in cols),Features=list(cols))
    return dict(Fit=fit,OOF=oof,Model_Path=str(model.relative_to(ROOT)),Model_SHA256=m.sha(model),Reused=False)


def run_outer(case,index,frames,labels,groups,definitions,seed,outer,freeze,original_sha):
    started=perf_counter()
    task,cohort=case["Task"],case["Cohort"]
    folder=HERE/"Runs"/cohort/task/f"outer_{outer}"
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"checkpoint.json"
    if path.is_file():
        saved=m.read_json(path)
        if saved["Freeze_SHA256"]!=freeze or saved["Task"]!=task or saved["Cohort"]!=cohort or saved["Outer_Fold"]!=outer:
            raise ValueError(f"Foreign outer checkpoint: {path}")
        for entry in saved["Arms"].values():
            if m.sha(ROOT/entry["Model_Path"])!=entry["Model_SHA256"]:
                raise ValueError(f"Changed trained model: {path}")
        return saved
    all_candidates=case["Candidates"]
    by_id={c["ID"]:c for c in all_candidates}
    completed={}
    saved_arms={}
    failure={}
    counter=dict(Evaluated_Inner=0,Base_Inner_Fits=0,Failed_Inner=0,Outer_Refit_Fits=0)
    if cohort=="Core":
        old, model = old_checkpoint(task,outer,original_sha,index[outer,"","outer_test"])
        b0id=f"B{old['Winner']['Position']:03}"
        c=by_id[b0id]
        completed[b0id]=dict(Fit=old["Winner"],OOF=old["OOF"],Model_Path=str(model.relative_to(ROOT)),
                             Model_SHA256=old["Model_SHA256"],Reused=True)
        selected_menu=all_candidates if task!="UL94_V0" else [c for c in all_candidates if c["Origin"]!="B0"]
        scores, counts=inner_search(selected_menu,index,outer,frames,labels,groups,definitions,seed,task,folder,freeze)
        for old_c in old["Candidates"]:
            cid=f"B{old_c['Position']:03}"
            if cid not in scores:
                scores[cid]=dict(V6_Loss=None,R2_Loss=None,Fail_Count=0)
            loss=old_c.get("Aggregate_Loss")
            repro=scores[cid]["V6_Loss"]
            if task!="UL94_V0" and ((loss is None)!=(repro is None) or
               loss is not None and not math.isclose(loss,repro,rel_tol=1e-9,abs_tol=1e-9)):
                raise ValueError(f"B0 recomputed pipeline differs for {task}/{outer}/{cid}: {loss} versus {repro}")
            scores[cid]["V6_Loss"]=loss
        family_scores={arm:scores for arm in case["Arms"]}
        counter.update(counts)
    else:
        family_scores={}
        for arm in case["Arms"]:
            inner=folder/arm
            inner.mkdir(exist_ok=True)
            scores,counts=inner_search(all_candidates,index,outer,frames[arm],labels,groups,definitions,seed,
                                      task,inner,freeze)
            family_scores[arm]=scores
            for k,v in counts.items():
                counter[k]+=v
    for arm,spec in case["Arms"].items():
        scores=family_scores[arm]
        objective=spec["Objective"]
        try:
            c=pick_winner([by_id[key] for key in spec["Candidate_IDs"]],scores,objective)
            if arm=="B0" and c["ID"]!=b0id:
                raise ValueError("B0 selection verification failed")
            fit_key=c["ID"] if cohort=="Core" else (arm,c["ID"])
            reused_before=fit_key in completed
            if not reused_before:
                fit_path=folder if cohort=="Core" else folder/arm
                frame=frames[c["View"]] if cohort=="Core" else frames[arm][c["View"]]
                completed[fit_key]=refit_and_predict(c,task,outer,frame,index,labels,groups,definitions,seed,fit_path)
                counter["Outer_Refit_Fits"]+=m.constituent_count(c["Family"],definitions[c["Family"]][c["Option"]])
            result=completed[fit_key]
            if saved_arms:
                compare_case_rows(next(iter(saved_arms.values()))["OOF"],result["OOF"])
            sel=selection(c,result["Fit"],scores[c["ID"]][objective],objective,definitions)
            saved_arms[arm]={k:v for k,v in result.items() if k!="Fit"}|{"Selection":sel,"Reused":reused_before}
        except Exception as exc:
            failure[arm]=f"{type(exc).__name__}: {exc}"
    output=dict(Task=task,Cohort=cohort,Outer_Fold=outer, Freeze_SHA256=freeze,Arms=saved_arms,
                Failed_Arms=failure, Candidate_Results=(scores if cohort=="Core" else family_scores),
                Elapsed_Seconds=round(perf_counter()-started,3),**counter)
    m.save_json(path,output)
    return output


@contextmanager
def lock_run():
    import msvcrt
    with (HERE/"Targeted_Run.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError("A targeted optimization process already holds the lock") from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


def verify_config():
    cfg=m.read_json(CONFIG)
    expected=build_config()
    if {k:v for k,v in cfg.items() if k!="Created_At"} != {k:v for k,v in expected.items() if k!="Created_At"}:
        raise ValueError("Frozen config, implementation, actual members or feature inputs differ")
    return cfg,m.sha(CONFIG)


def frame_for(archive,schema,case,ids,extras,baseline):
    task,cohort=case["Task"],case["Cohort"]
    views={}
    for v in dict.fromkeys(c["View"] for c in case["Candidates"]):
        name=v.removeprefix("augmented:")
        frame=m.arm_frame(task,f"Pred-A/{name}/combined",archive,schema).loc[ids]
        if name!=v:
            addition=extras.xs(task,level="Task").loc[ids]
            if tuple(addition.columns)!=ADDED or set(addition)&set(frame):
                raise ValueError("Invalid augmented feature whitelist")
            frame=pd.concat((frame,addition),axis=1)
        views[v]=frame
    if cohort=="Core":
        return views
    known=baseline.xs(task,level="Task").loc[ids]
    if not np.isfinite(known["Baseline_Value"].astype(float)).all():
        raise ValueError("Invalid conditional baseline")
    with_b={v:x.assign(**{BASE_COL:known["Baseline_Value"].astype(float)}) for v,x in views.items()}
    return {"A":views,"B":with_b}


def run(workers):
    cfg,freeze=verify_config()
    _,sha,formal,indices,groups=source_data()
    schema=m.read_json(FROZEN / FILES["schema"])
    extras=pd.read_csv(FEATURES,encoding="utf-8-sig").set_index(["Task","Record_ID"],verify_integrity=True)
    baseline=pd.read_csv(BASE_VALUES,dtype=str,keep_default_na=False,encoding="utf-8-sig"
                        ).set_index(["Task","Record_ID"],verify_integrity=True)
    started=perf_counter()
    status=[]
    with np.load(FROZEN/FILES["matrix"],allow_pickle=False) as archive, threadpool_limits(limits=1):
        for case in cfg["Cases"]:
            task,cohort=case["Task"],case["Cohort"]
            index=indices[cohort,task]
            ids=sorted({r for rs in index.values() for r in rs})
            labels=pd.Series({r:float(formal[task,r]["Target_Usable"]) for r in ids})
            if not np.isfinite(labels).all():
                raise ValueError("Missing formal target")
            frames=frame_for({task:archive[task]},schema,case,ids,extras,baseline)
            defs=cfg["Family_Definitions"]["Classification" if task=="UL94_V0" else "Regression"]
            print(f"TRAIN {cohort}/{task} {len(ids)} rows",flush=True)
            done=[]
            try:
                with joblib.parallel_config(backend="loky",inner_max_num_threads=1):
                    jobs=(joblib.delayed(run_outer)(case,index,frames,labels,groups,defs,cfg["Seed"],o,freeze,sha)
                          for o in OUTERS)
                    for fold in joblib.Parallel(n_jobs=workers,return_as="generator_unordered",max_nbytes=None)(jobs):
                        done.append(fold["Outer_Fold"])
                        print(f"SAVED {cohort}/{task} outer={fold['Outer_Fold']} "
                              f"failed_arms={len(fold['Failed_Arms'])}",flush=True)
                status.append(dict(Task=task,Cohort=cohort,Saved_Outer=sorted(done),Status="Saved"))
            except Exception as exc:
                status.append(dict(Task=task,Cohort=cohort,Saved_Outer=sorted(done),Status="Failed",
                                   Error=f"{type(exc).__name__}: {exc}"))
                print(f"HELD {cohort}/{task} {exc}",flush=True)
            m.save_json(HERE/"Targeted_Run_Status.json",dict(Freeze_SHA256=freeze,Completed_Cases=status,
                         Workers=workers,Elapsed_Seconds=round(perf_counter()-started,3)))
    print("TARGETED RUN FINISHED",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--run-authorized",action="store_true")
    parser.add_argument("--workers",type=int,default=4,choices=range(1,6))
    args=parser.parse_args()
    if args.prepare:
        prepare()
    elif args.check:
        cfg,digest=verify_config()
        print(f"CHECK OK {len(cfg['Cases'])} cases at {digest}; no fits",flush=True)
    else:
        with lock_run():
            run(args.workers)

