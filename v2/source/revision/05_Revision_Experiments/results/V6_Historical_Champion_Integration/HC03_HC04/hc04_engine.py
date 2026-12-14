"""Nested group-held HC04 evaluation. Fit only from hash-bound frozen partitions."""
from dataclasses import dataclass
from pathlib import Path
import json
import math
import sys
from time import sleep

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"V6_Numerical_Stability_Correction"))
import stability_runner as stable


ROOT = stable.ROOT
m = stable.m
THRESHOLD = .5
PHASE_FITS = {"Tune":"Tuning_Fits","Meta":"Meta_Refit_Fits","Outer":"Outer_Refit_Fits"}


def atomic_json(path, payload):
    """Retry temporary Windows file sharing conflicts without changing the payload."""
    for retry in range(7):
        try:
            m.save_json(path,payload)
            return
        except PermissionError:
            if retry==6:
                raise
            sleep(.04*2**retry)


def validate_partitions(data, part):
    """Prove exact row coverage and Group-B exclusion at every selection layer."""
    def check_pair(train, held, roster, name):
        fit, val = set(train), set(held)
        if (not fit or not val or fit & val or fit | val != set(roster)
                or len(train) != len(fit) or len(held) != len(val)):
            raise ValueError(f"{name} has a wrong or duplicate record roster")
        if {data.groups[r] for r in fit} & {data.groups[r] for r in val}:
            raise ValueError(f"{name}: Group-B crosses training and held-out rows")
        if data.classified:
            for side, rows in (("train",train),("held",held)):
                if set(data.labels.loc[rows].tolist()) != {0.,1.}:
                    raise ValueError(f"{name}: {side} does not support both classes")

    def check_cv(pairs, roster, count, name):
        if len(pairs) != count:
            raise ValueError(f"{name} should contain exactly {count} folds")
        held = []
        for step, (tr,te) in enumerate(pairs, 1):
            check_pair(tr,te,roster,f"{name}/{step}")
            held.extend(te)
        if len(held) != len(set(held)) or set(held) != set(roster):
            raise ValueError(f"{name} partitions repeat or omit validation records")

    outer_train, outer_test = part["Outer_Train"], part["Outer_Test"]
    check_pair(outer_train,outer_test,data.labels.index,"Outer")
    check_cv(part["Final_Inner"],outer_train,5,"Final_Inner")
    meta = part["Meta"]
    if not meta:
        return
    if len({d["ID"] for d in meta}) != 3:
        raise ValueError("Meta fold IDs must be three distinct keys")
    check_cv([(d["Train"],d["Held"]) for d in meta],outer_train,3,"Meta")
    for d in meta:
        check_cv(d["Tune"],d["Train"],3,f"Meta/{d['ID']}/Tune")


def paired_protocols(spec):
    pair = spec.get("Pair", [])
    if not pair:
        return ()
    if len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= spec["Protocols"].keys():
        raise ValueError("Fusion requires exactly two distinct registered protocols")
    left, right = (spec["Protocols"][p] for p in pair)
    if not left.get("Scenario") or left["Scenario"] != right.get("Scenario"):
        raise ValueError("Fusion protocols must have the same declared prediction scene")
    if bool(left.get("Known")) != bool(right.get("Known")):
        raise ValueError("Fusion protocols must implement the same baseline availability route")
    return tuple(pair)


def check_probabilities(values):
    if not np.isfinite(values).all() or not np.logical_and(values >= 0., values <= 1.).all():
        raise ValueError("Comparable raw class probabilities in [0, 1] are required")


def score(labels, vector, classified):
    if not labels.index.equals(vector.index) or len(labels) == 0 or not np.isfinite(vector).all():
        raise ValueError("Selection requires complete finite predictions in the registered member order")
    if classified:
        check_probabilities(vector)
        return float(f1_score(labels,vector.ge(THRESHOLD),labels=[0,1],average="macro",zero_division=0)), "Macro_F1_at_0.5"
    error = vector - labels
    denom = float(np.square(labels-labels.mean()).sum())
    return ((1.-float(np.square(error).sum())/denom,"Pooled_R2") if denom>0 else
            (-float(error.abs().mean()),"Negative_MAE_Zero_Target_Spread"))


def choose_weight(labels, first, second, weights, classified):
    if not labels.index.equals(first.index) or not labels.index.equals(second.index):
        raise ValueError("Fusion requires exact eligible member alignment")
    if classified:
        check_probabilities(first)
        check_probabilities(second)
    if not weights or len(set(weights)) != len(weights) or any(w<0 or w>1 for w in weights):
        raise ValueError("Fusion weights must be distinct and in [0, 1]")
    trials = []
    for w in weights:
        value,metric = score(labels,w*first+(1.-w)*second,classified)
        trials.append(dict(Weight_First=w,Score=value,Objective=metric))
    best = max(row["Score"] for row in trials)
    selected = min((row["Weight_First"] for row in trials if best-row["Score"]<=1e-12),
                   key=lambda w:(abs(w-.5),w))
    return selected,trials


def apply_route(ids, baseline, direct, known=None):
    if list(direct.index) != list(ids) or not np.isfinite(direct).all():
        raise ValueError("Direct route changed the full held-out roster or forecast domain")
    if known is None:
        return direct.copy()
    if baseline is None:
        raise ValueError("Conditional route requires declared measured baseline eligibility")
    selected = [r for r in ids if pd.notna(baseline[r])]
    if not set(selected)<=set(known.index) or not np.isfinite(known.loc[selected]).all():
        raise ValueError("Known route omits legally matched rows or has nonfinite predictions")
    combined = direct.copy()
    combined.loc[selected] = known.loc[selected]
    return combined


def require_original_splits(data, outer, part):
    index = data.partitions
    wanted_train = index[outer,"","outer_train"]
    wanted_test = index[outer,"","outer_test"]
    if list(part["Outer_Train"]) != list(wanted_train) or list(part["Outer_Test"]) != list(wanted_test):
        raise ValueError("HC04 outer members or order differ from the approved partition")
    for i,(tr,te) in zip(stable.h.SPLITS,part["Final_Inner"],strict=True):
        if (list(tr)!=list(index[outer,i,"inner_train"]) or
                list(te)!=list(index[outer,i,"inner_validation"])):
            raise ValueError(f"HC04 existing stopping-fold members differ at outer {outer}, final inner {i}")


class BudgetExhausted(RuntimeError):
    pass


@dataclass
class FitLedger:
    path: Path
    fingerprint: str
    cap: int

    def __post_init__(self):
        if self.path.exists():
            self.rows = m.read_json(self.path)
            if self.rows["Freeze_SHA256"]!=self.fingerprint or self.rows["Planned_Fits"]!=self.cap:
                raise ValueError("Archived fit ledger belongs to a different freeze or budget")
        else:
            self.rows = dict(Freeze_SHA256=self.fingerprint,Planned_Fits=self.cap,Actual_Fits=0,
                             Tuning_Fits=0,Meta_Refit_Fits=0,Outer_Refit_Fits=0,Failed_Fits=0,
                             Exact_Cache_Hits=0,Affine_Fits=0,Calibration_Fits=0)

    def save(self):
        atomic_json(self.path,self.rows)

    def charge(self, stage, count, *, affine=False):
        if count+self.rows["Actual_Fits"]>self.cap:
            raise BudgetExhausted(f"Fit budget would exceed {self.cap}")
        self.rows["Actual_Fits"] += count
        self.rows[PHASE_FITS[stage]] += count
        if affine:
            self.rows["Affine_Fits"] += count
        self.save()

    def reuse(self):
        self.rows["Exact_Cache_Hits"] += 1

    def failed(self, count):
        self.rows["Failed_Fits"] += count
        self.save()


def planned_budget(spec, outer):
    budget = spec["Budget"]
    if isinstance(budget, dict) and str(outer) in budget:
        budget = budget[str(outer)]
    if isinstance(budget, dict):
        budget = next((budget[k] for k in ("Planned_Max","Planned_Fits","Total") if k in budget), None)
    if not isinstance(budget,int) or not 0 < budget <= 8000:
        raise ValueError(f"Invalid frozen outer budget {budget!r}")
    return budget


def frozen_menu(data,spec):
    menu = {}
    for name,protocol in spec["Protocols"].items():
        if name in {"Selected_Fusion","Fixed_Equal"} or not protocol.get("Direct"):
            raise ValueError(f"Invalid protocol key or missing direct branch: {name}")
        for branch in ("Direct","Known"):
            options = protocol.get(branch,[])
            if len({c["ID"] for c in options})!=len(options):
                raise ValueError("Candidate is repeated within a frozen branch")
            for c in options:
                key = c["ID"]
                if c.get("Mode") not in {"raw","mask","support","mask_support"}:
                    raise ValueError(f"Unknown preparation mode for {key}")
                if data.classified and (c["Path"]!="UL94" or branch=="Known"):
                    raise ValueError("UL94 must use a no-measured-baseline class-probability path")
                if branch=="Direct" and c["Path"] in stable.ancestor.KNOWN_PATHS:
                    raise ValueError("A full or fallback branch cannot depend on known baseline values")
                if branch=="Direct" and protocol.get("Known") and c["Path"]!="Fallback":
                    raise ValueError("Missing-baseline fallback branch must use no measured baseline")
                if branch=="Known" and c["Path"] not in stable.ancestor.KNOWN_PATHS|{"C","D","H"}:
                    raise ValueError("Known route is not a legal conditional feature path")
                if key in menu and menu[key]!=c:
                    raise ValueError(f"Candidate {key} is reused with conflicting contracts")
                menu[key] = c
    if not menu:
        raise ValueError("Empty frozen candidate menu")
    return menu


def prepared(data, spec, arrays, ledger, phase, audit=False):
    path = spec["Path"]
    train = stable.ancestor.scope_ids(spec,data.baseline,arrays.train)
    held = stable.ancestor.scope_ids(spec,data.baseline,arrays.held)
    if not held:
        return None
    if path in stable.ancestor.KNOWN_PATHS and (len(train)<2 or len({data.groups[r] for r in train})<2):
        raise ValueError("Known baseline fit has insufficient distinct training groups")
    state_key = (path,spec["Transform"],spec.get("Alpha"),spec.get("Shrink",1.))
    if path=="R3" and state_key not in arrays.targets:
        ledger.charge(phase,1,affine=True)
    return arrays.get(spec,spec["Mode"],audit=audit)


def recorded_selection_options(spec, prepared_result):
    return dict(Candidate_ID=spec["ID"],Path=spec["Path"],View=spec["View"],
                Configured_K=spec["K"],Mode=spec["Mode"],Effective_K=prepared_result["Effective_K"],
                Features=prepared_result["Features"],Parameters=prepared_result.get("Parameters"))


def validate_resume(body, freeze_sha, train, held):
    if (body.get("Freeze_SHA256")!=freeze_sha or body.get("Train")!=train or body.get("Held")!=held):
        raise ValueError("Saved checkpoint has invalid provenance or member order")


def tuning_fold(data, menu, folder, train, held, ledger, freeze_sha):
    """Evaluate each candidate at most once on the exact split and retain failures."""
    folder.mkdir(parents=True,exist_ok=True)
    arrays = stable.SplitArrays(data,train,held)
    outputs = {}
    for cid,spec in menu.items():
        target = folder/(cid+".json")
        if target.exists():
            info = m.read_json(target)
            validate_resume(info,freeze_sha,train,held)
            outputs[cid] = info["Result"]
            ledger.reuse()
            continue
        before = ledger.rows["Actual_Fits"]
        try:
            prep = prepared(data,spec,arrays,ledger,"Tune")
            if prep is None:
                result = dict(Status="No_Eligible_Held",Prediction_IDs=[],Training_Used_IDs=[],
                              Prediction=[],Score_Kind=None,Effective_K=None,Features=[])
            else:
                ledger.charge("Tune",stable.fit_cost(data,spec))
                result = stable.ancestor.fit_candidate(spec,prep.arrays,prep.fit_ids,prep.held_ids,
                  prep.target,prep.state,data.baseline,data.definitions,data.seed,data.classified)
                if data.classified:
                    if result["Score_Kind"]!="raw_probability":
                        raise ValueError("Candidate returned a score other than raw class probability")
                    check_probabilities(np.asarray(result["Prediction"]))
        except BudgetExhausted:
            raise
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            ledger.failed(ledger.rows["Actual_Fits"]-before)
            result = dict(Status="Failed",Error=f"{type(exc).__name__}: {exc}",Prediction_IDs=[],
                          Training_Used_IDs=[],Prediction=[],Score_Kind=None,Effective_K=None,Features=[])
        result.update(Fits_Charged=ledger.rows["Actual_Fits"]-before,
                      Mode=spec["Mode"],Path=spec["Path"],View=spec["View"],Configured_K=spec["K"],
                      Actual_Fits=ledger.rows["Actual_Fits"]-before)
        atomic_json(target,dict(Freeze_SHA256=freeze_sha,Train=train,Held=held,Result=result))
        outputs[cid] = result
    return outputs


def select_route(data, candidates, all_folds, tune_splits, scope):
    all_held = [r for _,held in tune_splits for r in held]
    if scope=="Known":
        required = [r for r in all_held if pd.notna(data.baseline[r])]
    elif scope=="Unavailable":
        required = [r for r in all_held if pd.isna(data.baseline[r])]
    else:
        required = all_held
    if not required:
        raise ValueError(f"No eligible inner held examples for {scope} selection")
    details = []
    winner = None
    best = -math.inf
    for spec in candidates:
        cid = spec["ID"]
        rows = [b[cid] for b in all_folds]
        failed = [r["Error"] for r in rows if r["Status"]=="Failed"]
        packed = {rid:p for row in rows for rid,p in zip(row["Prediction_IDs"],row["Prediction"],strict=True)}
        item = dict(Candidate_ID=cid,Mode=spec["Mode"],Family=spec["Family"],
                    Parameters=data.definitions[spec["Family"]][spec["Option"]],
                    View=spec["View"],Configured_K=spec["K"],Path=spec["Path"],Score=None,
                    Errors=failed,Tune_Folds=[dict(Index=i,Status=r["Status"],Effective_K=r["Effective_K"],
                        Train_IDs=r["Training_Used_IDs"],Held_IDs=r["Prediction_IDs"],
                        Parent_Train_IDs=tr,Parent_Held_IDs=te,
                        Array_SHA256=r.get("Central_Array_SHA256")) for i,(r,(tr,te)) in
                        enumerate(zip(rows,tune_splits,strict=True),1)])
        if not failed and set(required)<=packed.keys():
            pred = pd.Series({r:packed[r] for r in required})
            item["Score"],item["Objective"] = score(data.labels.loc[required],pred,data.classified)
            if item["Score"] > best+1e-12:
                best = item["Score"]
                winner = spec
        details.append(item)
    if winner is None:
        raise ValueError(f"No frozen candidate had complete tuning predictions for {scope}")
    return winner,best,details


def refit_component(data,spec,arr,stage,folder,ledger,freeze_sha):
    """Persist refit and predictions before any out-of-sample scoring."""
    folder.mkdir(exist_ok=True,parents=True)
    cpath=folder/f"{spec['ID']}.json"
    if cpath.exists():
        info=m.read_json(cpath)
        validate_resume(info,freeze_sha,arr.train,arr.held)
        result=info["Result"]
        if result["Model_Path"] and m.sha(ROOT/result["Model_Path"])!=result["Model_SHA256"]:
            raise ValueError("Saved HC04 refitted model hash differs")
        ledger.reuse()
        return result
    before = ledger.rows["Actual_Fits"]
    try:
        prep=prepared(data,spec,arr,ledger,stage,audit=stage=="Outer")
        if prep is None:
            # A matched-only route has no eligible examples in this held partition.
            result=dict(Model_Path=None,Model_SHA256=None,Selection={},Prediction_IDs=[],Prediction=[],
                        Training_Used_IDs=[],Score_Kind="original_units",Events=[],Status="No_Eligible_Held")
        else:
            ledger.charge(stage,stable.fit_cost(data,spec))
            fit=stable.make_outer_component(data,spec,prep,folder)
            if data.classified:
                if fit["Score_Kind"]!="raw_probability":
                    raise ValueError("UL94 outer refit did not produce raw comparable probabilities")
                check_probabilities(fit["Prediction"])
            result={k:fit[k] for k in ("Model_Path","Model_SHA256","Selection","Score_Kind")}
            result.update(Prediction_IDs=prep.held_ids,Prediction=fit["Prediction"].tolist(),
                          Training_Used_IDs=prep.fit_ids,Events=prep.events,Status="Success")
    except BudgetExhausted:
        raise
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        ledger.failed(ledger.rows["Actual_Fits"]-before)
        atomic_json(folder/f"{spec['ID']}.failure.json",dict(Freeze_SHA256=freeze_sha,Train=arr.train,Held=arr.held,
                  Candidate_ID=spec["ID"],Error=f"{type(exc).__name__}: {exc}"))
        raise
    atomic_json(cpath,dict(Freeze_SHA256=freeze_sha,Train=arr.train,Held=arr.held,Result=result))
    return result


def calibration_input(probability):
    check_probabilities(probability)
    p=np.clip(np.asarray(probability,dtype=float),1e-6,1.-1e-6)
    return np.log(p/(1.-p)).reshape(-1,1)


def cal_fold(data,cid,trials,train,held,raw,phase,folder,ledger,freeze_sha):
    """Fit the class-probability map exclusively on the current fit cohort's tune OOF."""
    from sklearn.linear_model import LogisticRegression
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/f"{cid}_calibration.json"
    if path.exists():
        saved=m.read_json(path)
        validate_resume(saved,freeze_sha,train,held)
        info=saved["Calibration"]
        if m.sha(ROOT/info["Model_Path"])!=info["Model_SHA256"] or list(raw)!=saved["Raw"]:
            raise ValueError("Calibrator hash or raw inputs changed")
        ledger.reuse()
        return pd.Series(saved["Calibrated"],index=held),info
    components=[r[cid] for r in trials]
    ids=[rid for r in components for rid in r["Prediction_IDs"]]
    values=[v for r in components for v in r["Prediction"]]
    if len(ids)!=len(set(ids)) or set(ids)!=set(train) or set(ids)&set(held):
        raise ValueError("Probability calibration requires exact group-held OOF for phase training")
    probs=pd.Series(values,index=ids).loc[train]
    y=data.labels.loc[train]
    if set(y)!={0.,1.}:
        raise ValueError("Calibration requires both classes")
    ledger.charge(phase,1)
    ledger.rows["Calibration_Fits"] += 1
    ledger.save()
    calibrator=LogisticRegression(C=1.,solver="lbfgs",random_state=data.seed)
    calibrator.fit(calibration_input(probs),y)
    calibrated=calibrator.predict_proba(calibration_input(raw))[:,1]
    check_probabilities(calibrated)
    model,digest=stable.j.dump_model(calibrator,folder/f"{cid}_calibrator.joblib")
    info=dict(Model_Path=model,Model_SHA256=digest,Train_IDs=train,Tune_OOF_IDs=ids,
              Method="Logistic sigmoid on clipped log-odds of chosen protocol group-held tune OOF",
              C=1.,Prob_Clip=1e-6,Coefficient=float(calibrator.coef_[0,0]),Intercept=float(calibrator.intercept_[0]))
    atomic_json(path,dict(Freeze_SHA256=freeze_sha,Train=train,Held=held,
                         Raw=raw.tolist(),Calibrated=calibrated.tolist(),Calibration=info))
    return pd.Series(calibrated,index=held),info


def evaluations(data, outer, phase, meta_fold, protocol, held, forecast, conditional,raw=None):
    if data.classified:
        check_probabilities(forecast)
    route = "Matched_If_Available" if conditional else "Unconditional"
    score_kind = "calibrated_probability" if data.classified else "original_units"
    return [dict(Part=phase,Task=data.task,Outer_Fold=str(outer),Meta_Fold=meta_fold,
              Protocol=protocol,Arm=protocol,Record_ID=rid,Group_B_ID=data.groups[rid],
              Target=float(data.labels[rid]),Prediction=float(x>=THRESHOLD) if data.classified else float(x),
              Score=float(x),Score_Kind=score_kind,Raw_Probability=float(raw[rid]) if raw is not None else None,
              Calibrated_Probability=float(x) if data.classified else None,
              Applied_Threshold=THRESHOLD if data.classified else None,Baseline_Stratum=str(data.strata[rid]),
              Routing=("Matched_Baseline" if pd.notna(data.baseline[rid]) else "No_Baseline_Fallback")
              if conditional else route) for rid,x in zip(held,forecast.loc[held],strict=True)]


def run_phase(data, outer, phase, meta_fold, protocol_specs, menu, train, held,
              tune_splits, folder, ledger, freeze_sha):
    trials = [tuning_fold(data,menu,folder/"Tune"/str(i),tr,te,ledger,freeze_sha)
              for i,(tr,te) in enumerate(tune_splits,1)]
    fit_arrays = stable.SplitArrays(data,train,held)
    model_cache = {}
    all_oof, selections, failures, events = [],[],[],[]
    predictions = {}
    for name,protocol in protocol_specs.items():
        approach = bool(protocol.get("Known"))
        chosen = {}
        raw_cls=None
        for role in ("Direct","Known"):
            if not protocol.get(role):
                continue
            scope = "Known" if role=="Known" else "Unavailable" if approach else "All"
            winner,ranking,trace = select_route(data,protocol[role],trials,tune_splits,scope)
            cid=winner["ID"]
            if cid in model_cache:
                fit=model_cache[cid]
                ledger.reuse()
            else:
                fit=refit_component(data,winner,fit_arrays,phase,folder/"Models",ledger,freeze_sha)
                model_cache[cid]=fit
                events += [dict(Task=data.task,Outer_Fold=str(outer),Phase=phase,Meta_Fold=meta_fold,
                           Candidate_ID=cid,**event) for event in fit["Events"]]
            chosen[role] = pd.Series(fit["Prediction"],index=fit["Prediction_IDs"],dtype=float)
            calibration=None
            if data.classified:
                raw_cls=chosen[role]
                chosen[role],calibration=cal_fold(data,cid,trials,train,held,raw_cls,phase,
                                                 folder/"Calibration",ledger,freeze_sha)
            sel=fit["Selection"]
            selections.append(dict(Task=data.task,Outer_Fold=str(outer),Phase=phase,Meta_Fold=meta_fold,
              Protocol=name,Branch=role,Scenario=protocol["Scenario"],Candidate_ID=cid,Score=ranking,
              View=winner["View"],Family=winner["Family"],Configured_K=winner["K"],Path=winner["Path"],
              Mode=winner["Mode"],Stability_Mode=sel.get("Stability_Mode",winner["Mode"]),
              Effective_K=sel.get("Effective_K"),Features=sel.get("Features",[]),Parameters=
              data.definitions[winner["Family"]][winner["Option"]],Model_Path=fit["Model_Path"],
              Model_SHA256=fit["Model_SHA256"],Train_IDs=fit["Training_Used_IDs"],
              Held_IDs=fit["Prediction_IDs"],Selection_Scope=scope,Tuning_Details=trace,
              Tune_Checkpoint_Root=str((folder/"Tune").relative_to(ROOT)),Status=fit["Status"],
              Calibration=calibration))
        result = apply_route(held,data.baseline,chosen["Direct"],chosen.get("Known"))
        predictions[name] = result
        all_oof.extend(evaluations(data,outer,phase,meta_fold,name,held,result,approach,raw_cls))
    for idx,trial in enumerate(trials,1):
        failures.extend(dict(Task=data.task,Outer_Fold=str(outer),Phase=phase,Meta_Fold=meta_fold,Tune_Fold=idx,
                        Candidate_ID=cid,Error=x["Error"],Fits_Charged=x["Fits_Charged"]) for cid,x in trial.items()
                        if x["Status"]=="Failed")
    return predictions,all_oof,selections,failures,events


def check_model_receipts(checkpoint):
    for row in checkpoint["Selections"]:
        if row.get("Model_Path") and m.sha(ROOT/row["Model_Path"])!=row["Model_SHA256"]:
            raise ValueError("Saved checkpoint model digest differs")
        calibration=row.get("Calibration")
        if calibration and m.sha(ROOT/calibration["Model_Path"])!=calibration["Model_SHA256"]:
            raise ValueError("Saved calibration digest differs")


def run_fold(data, outer, task_spec, frozen_partitions, outdir, freeze_sha):
    """Execute one authorized outer fold and keep it independently resumable."""
    outer=str(outer)
    output=Path(outdir).resolve()
    if not output.is_relative_to(HERE):
        raise ValueError("New training output must stay in the HC03_HC04 results directory")
    output.mkdir(parents=True,exist_ok=True)
    part=frozen_partitions
    validate_partitions(data,part)
    require_original_splits(data,outer,part)
    path=output/"checkpoint.json"
    if path.exists():
        ck=m.read_json(path)
        if (ck["Task"],ck["Outer_Fold"],ck["Freeze_SHA256"])!=(data.task,outer,freeze_sha):
            raise ValueError("Saved HC04 checkpoint belongs to a different task, fold or freeze")
        check_model_receipts(ck)
        return ck
    pair=paired_protocols(task_spec)
    do_meta=bool(pair) or task_spec.get("Run_Meta",False)
    if do_meta and len(part["Meta"])!=3:
        raise ValueError("Fusion requires exactly three frozen group-held meta folds")
    protocols=task_spec["Protocols"]
    menu=frozen_menu(data,task_spec)
    ledger=FitLedger(output/"fit_budget.json",freeze_sha,planned_budget(task_spec,outer))
    all_meta=[]
    selections=[]
    failures=[]
    corrective=[]
    meta_predictions={key:[] for key in protocols}
    for fold in part["Meta"] if do_meta else []:
        values,rows,sel,issues,events=run_phase(data,outer,"Meta",str(fold["ID"]),protocols,menu,
                 fold["Train"],fold["Held"],fold["Tune"],output/"Meta"/str(fold["ID"]),ledger,freeze_sha)
        for name,forecast in values.items():
            meta_predictions[name].append(forecast)
        all_meta+=rows
        selections+=sel
        failures+=issues
        corrective+=events
    weight,weight_trials=None,[]
    if pair:
        idx=part["Outer_Train"]
        meta_join={key:pd.concat(meta_predictions[key]).loc[idx] for key in pair}
        if any(not pred.index.is_unique or list(pred.index)!=idx for pred in meta_join.values()):
            raise ValueError("Weight selection encountered repeated or missing meta predictions")
        weight,weight_trials=choose_weight(data.labels.loc[idx],meta_join[pair[0]],meta_join[pair[1]],
                                            task_spec["Weights"],data.classified)
    values,oof,sel,issues,events=run_phase(data,outer,"Outer","",protocols,menu,
              part["Outer_Train"],part["Outer_Test"],part["Final_Inner"],output/"Outer",ledger,freeze_sha)
    selections+=sel
    failures+=issues
    corrective+=events
    if pair:
        for label,w in (("Fixed_Equal",.5),("Selected_Fusion",weight)):
            forecast=w*values[pair[0]]+(1.-w)*values[pair[1]]
            oof.extend(evaluations(data,outer,"Outer","",label,part["Outer_Test"],forecast,
                                   bool(protocols[pair[0]].get("Known"))))
            selections.append(dict(Task=data.task,Outer_Fold=outer,Phase="Outer",Meta_Fold="",Protocol=label,
              Branch="Fusion",Pair=list(pair),Weight_First=w,Trials=weight_trials,Model_Path=None,Model_SHA256=None,
              Scenario=protocols[pair[0]]["Scenario"],
              Selection_Scope="Cross-fitted Outer_Train meta predictions; development weight optimization"))
    ledger.save()
    ck=dict(Task=data.task,Outer_Fold=outer,Freeze_SHA256=freeze_sha,
            Meta_OOF=all_meta,Outer_OOF=oof,Selections=selections,Failures=failures,
            Corrective_Events=corrective,Budget=ledger.rows)
    atomic_json(path,ck)
    return ck
