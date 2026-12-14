"""Freeze and execute the authorized numerical correction without editing ancestor artifacts."""
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PRIOR = HERE.with_name("V6_Integrated_Model_Optimization")
sys.path.insert(0, str(PRIOR))

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import integrated_runner as ancestor
import integrated_mechanisms as mechanisms
import stability_descriptor as descriptor
from stability_preprocessor import RobustSupport, continuous_column, LIMIT, SCALE_FLOOR, IQR_TO_SIGMA

ROOT, FROZEN = ancestor.ROOT, ancestor.FROZEN
m, h, j, jh = ancestor.m, ancestor.h, ancestor.j, ancestor.jh
FREEZE = HERE / "Stability_Search_Freeze.json"
PARENT_FREEZE = "44b285b1076a7255fe988e61af5c48f7f30cdcbe9d218a117d09c2015c34ebc9"
TS = "TS_MPa"
CY = "Char_yield"
MASK, SUPPORT, JOINT = "S1_Mask", "S2_TrainSupport", "S3_StableFallback"
MASKED_MODES = {"mask", "mask_support"}
SUPPORT_MODES = {"support", "mask_support"}
COUNTERS = ("New_Fits", "Outer_Fits", "Inherited", "Equivalent", "Excluded_Inner")


def csv_file(path, rows, default=()):
    columns = list(dict.fromkeys(key for row in rows for key in row)) or list(default)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def read_parent(path, hashes):
    key = path.relative_to(PRIOR).as_posix()
    if m.sha(path) != hashes[key]:
        raise ValueError(f"Accepted integrated artifact differs: {key}")
    return m.read_json(path)


def parent_inputs():
    cfg, freeze, ledger, groups, parts = ancestor.read_config()
    if freeze != PARENT_FREEZE or len(ledger) != 4186 or len(groups) != 599 or len(set(groups.values())) != 121:
        raise ValueError("Unexpected parent freeze or task roster")
    manifest = PRIOR / "Integrated_Artifacts_SHA256.csv"
    hashes = {r["Path"]:r["SHA256"] for r in m.table(manifest)}
    receipt = read_parent(PRIOR / "Integrated_Run_Receipt.json", hashes)
    if receipt["Status"] != "V6_INTEGRATED_MODEL_OPTIMIZATION_READY_FOR_REVIEW" or receipt["Integrated_Unique_OOF"] != 4186:
        raise ValueError("Accepted integrated results have not been verified")
    return cfg, ledger, groups, parts, hashes


@dataclass
class CaseData:
    case: dict
    frames: dict
    applicability: dict
    extras: dict
    baseline: object
    labels: pd.Series
    partitions: dict
    groups: dict
    strata: pd.Series
    definitions: dict
    seed: int
    masked: dict = field(init=False)
    affected: dict = field(init=False)

    def __post_init__(self):
        self.masked = {v:descriptor.mask_frame(frame,self.applicability) for v,frame in self.frames.items()}
        self.affected = {v:set(frame.index[(frame.notna() & self.masked[v].isna()).any(axis=1)])
                         for v,frame in self.frames.items()}

    @property
    def task(self):
        return self.case["Task"]

    @property
    def classified(self):
        return self.task == ancestor.CLASS


def cases(cfg, ledger, groups, parts):
    raw = jh.read_input_tables()
    static = ancestor.jf.read_inputs()
    apply_to = descriptor.load_applicability(FROZEN, jh.chemistry)
    schema = m.read_json(FROZEN / h.FILES["schema"])
    with np.load(FROZEN / h.FILES["matrix"], allow_pickle=False) as archive:
        for case in cfg["Cases"]:
            task = case["Task"]
            ids = sorted(r for t,r in ledger if t==task)
            classified = task == ancestor.CLASS
            baseline = None if classified else jh.baseline_frame(task,ids,raw)[h.BASELINE]
            extras = {} if classified else ancestor.extra_frames(ancestor.jf.physical_frame(task,ids,static),
                                                                   ancestor.jf.baseline_blocks(task,ids,static))
            frames = jh.case_frames(case,{task:archive[task]},schema,ids,raw)
            labels = pd.Series({r:float(ledger[task,r]["Target_Usable"]) for r in ids})
            if set(apply_to[task]["Curing"].index) != set(ids):
                raise ValueError(f"Role contract does not match the formal roster: {task}")
            yield CaseData(case,frames,apply_to[task],extras,baseline,labels,parts[task],groups,
                           jh.baseline_strata(task,ids,raw),
                           cfg["Family_Definitions"]["Classification" if classified else "Regression"],cfg["Seed"])


def outer_path(data, outer):
    return Path("Runs") / data.task / f"outer_{outer}"


def split(data, outer, inner=None):
    names = ("outer_train","outer_test") if inner is None else ("inner_train","inner_validation")
    train, held = (data.partitions[outer,inner or "",name] for name in names)
    if set(train) & set(held) or {data.groups[x] for x in train} & {data.groups[x] for x in held}:
        raise ValueError("Record or Group-B crossed a frozen fold")
    return train,held


def parent_component_lookup(checkpoint):
    components = {}
    for arm in checkpoint["Arms"].values():
        for component in arm["Selection"]["Components"]:
            key = component["Selection"]["Candidate_ID"]
            if key in components and components[key]["Model_SHA256"] != component["Model_SHA256"]:
                raise ValueError(f"Parent candidate resolves to multiple model files: {key}")
            components[key] = component
    return components


def modes_for(task, candidate, protocols):
    requests = {}
    if MASK in protocols:
        requests[MASK] = "mask"
    if SUPPORT in protocols:
        if task == CY:
            requests[SUPPORT] = "mask_support" if candidate["ID"] == "I001" else "mask"
        else:
            requests[SUPPORT] = "support" if candidate["Path"] == "Fallback" else "raw"
    if JOINT in protocols:
        requests[JOINT] = "mask"
        if candidate["Path"] == "Fallback":
            requests[JOINT + "_Variant"] = "mask_support"
    return requests


def normalized_mode(data, mode, candidate, train, held):
    if mode not in MASKED_MODES:
        return mode
    affected = data.affected[candidate["View"]]
    use = ancestor.scope_ids(candidate,data.baseline,train+held)
    if affected.isdisjoint(use):
        return "support" if mode in SUPPORT_MODES else "raw"
    return mode


def response(data, candidate, fit_ids, saved=None):
    """Reuse unchanged R3 affine parameters from same-partition evidence when available."""
    y = data.labels.loc[fit_ids]
    baseline = None if data.baseline is None else data.baseline.loc[fit_ids]
    if candidate["Path"] != "R3" or not saved:
        return mechanisms.training_target(candidate,y,baseline)
    if saved["Path"] != "R3" or saved["Alpha"] != float(candidate.get("Alpha",8.)):
        raise ValueError("R3 offset differs from the registered affine training fit")
    local = y - mechanisms._offset(baseline,"R3",saved)
    transform = candidate["Transform"]
    if transform == "asinh":
        local = np.arcsinh(local/saved["Asinh_Scale"])
    elif transform == "relative":
        local = local/np.maximum(np.abs(baseline),saved["Relative_Floor"])
    elif transform != "native":
        raise ValueError("Unsupported saved affine target transform")
    return local,saved


def actual_observations(frame, extra, ids, columns):
    core = frame.loc[ids]
    used = {}
    for name in filter(continuous_column, columns):
        if name in core:
            used[name] = core[name].where(jh.chemistry.feature_gate(core,name))
        elif extra is not None and name in extra:
            used[name] = extra.loc[ids,name]
    return pd.DataFrame(used,index=ids).reindex(columns=columns)


@dataclass
class Prepared:
    arrays: tuple
    fit_ids: list
    held_ids: list
    target: pd.Series
    state: dict
    mode: str
    rules: object
    events: list

    def signature(self, spec):
        return (spec["Family"],spec["Option"],self.arrays[-1],
                sha256(self.target.to_numpy().tobytes()).hexdigest(),json.dumps(self.state,sort_keys=True),
                tuple(self.fit_ids),tuple(self.held_ids))


class SplitArrays:
    def __init__(self,data,train,held):
        self.data,self.train,self.held = data,train,held
        self.cache,self.shared,self.targets = {},{},{}

    def get(self, spec, requested, saved=None, audit=False):
        d = self.data
        mode = normalized_mode(d,requested,spec,self.train,self.held)
        view, path = spec["View"],spec["Path"]
        state_key = (path,spec["Transform"],spec.get("Alpha"),spec.get("Shrink",1.))
        if state_key not in self.targets:
            fit_ids = ancestor.scope_ids(spec,d.baseline,self.train)
            held = ancestor.scope_ids(spec,d.baseline,self.held)
            target,state = response(d,spec,fit_ids,saved)
            self.targets[state_key] = (fit_ids,held,target,state,sha256(target.to_numpy().tobytes()).hexdigest())
        fit_ids,held,target,state,y_hash = self.targets[state_key]
        if saved and path == "R3" and state != saved:
            raise ValueError("Conflicting saved affine targets for same split")
        key = (mode,view,path,spec["K"],y_hash,state_key)
        if key in self.cache:
            return self.cache[key]
        frame = (d.masked if mode in MASKED_MODES else d.frames)[view]
        extra = d.extras.get(path)
        share_key = (mode in MASKED_MODES,view,path in ancestor.KNOWN_PATHS,y_hash)
        if share_key not in self.shared:
            self.shared[share_key] = h.fit_features(frame,fit_ids,held,target,d.classified)
        x,x_held,cols,sem,prep = j.make_arrays(frame,extra,fit_ids,held,target,d.classified,spec["K"],
                                               shared=self.shared[share_key])
        robust,events = None,[]
        if mode in SUPPORT_MODES:
            left = pd.DataFrame(x,index=fit_ids,columns=cols)
            right = pd.DataFrame(x_held,index=held,columns=cols)
            original_train = actual_observations(frame,extra,fit_ids,cols)
            original_held = actual_observations(frame,extra,held,cols)
            robust = RobustSupport.fit(left,original_train)
            left,tr_events = robust.apply(left,original_train,audit)
            right,va_events = robust.apply(right,original_held,audit)
            events = [dict(Partition="Train",**r) for r in tr_events]+[dict(Partition="Held",**r) for r in va_events]
            x,x_held = np.ascontiguousarray(left.to_numpy()),np.ascontiguousarray(right.to_numpy())
        sig = h.input_signature(x,x_held,cols)
        out = Prepared((x,x_held,cols,sem,prep,sig),fit_ids,held,target,state,mode,robust,events)
        self.cache[key] = out
        return out


def verify_inner(checkpoint, train, held):
    if (checkpoint["Freeze_SHA256"],checkpoint["Training_IDs"],checkpoint["Validation_IDs"]) != (PARENT_FREEZE,train,held):
        raise ValueError("Parent inner checkpoint membership differs from the accepted fold")


def verify_parent_entry(spec, entry, prepared):
    if entry["Status"] != "Success" or (entry["Training_Used_IDs"],entry["Prediction_IDs"]) != (
            prepared.fit_ids,prepared.held_ids):
        raise ValueError(f"Wrong integrated training/prediction roster for {spec['ID']}")
    known = entry.get("Central_Array_SHA256")
    if entry["Features"] != prepared.arrays[2] or (known and known!=prepared.arrays[-1]):
        raise ValueError(f"Reconstructed original array differs for {spec['ID']}")


def mutate_id(spec, plate):
    return "Stable_"+spec["ID"] if plate.endswith("_Variant") else spec["ID"]


def actual_plate(plate):
    return JOINT if plate.endswith("_Variant") else plate


def fit_cost(data, spec, outer=False):
    return m.constituent_count(spec["Family"],data.definitions[spec["Family"]][spec["Option"]]) + (
           int(outer and spec["Path"]=="R3"))


def source_verified_component(checkpoint, component):
    if m.sha(ROOT/component["Model_Path"]) != component["Model_SHA256"]:
        raise ValueError("Accepted outer model has changed")
    return component


def original_outer_scan(data, outer, source, scan):
    """Scan only the selected, legal component matrices of the accepted S0 result."""
    findings = []
    for key,component in parent_component_lookup(source).items():
        spec = data.case["Registry"][key]
        prep = scan.get(spec,"raw",component["Selection"].get("Target_State"))
        if prep.arrays[2] != component["Selection"]["Features"]:
            raise ValueError(f"S0 outer feature reconstruction differs: {data.task}/{outer}/{key}")
        x_held,columns = prep.arrays[1:3]
        active = [i for i,c in enumerate(columns) if continuous_column(c)]
        ii,jj = np.where(np.abs(x_held[:,active]) > LIMIT)
        if not len(ii):
            continue
        raw = actual_observations(data.frames[spec["View"]],data.extras.get(spec["Path"]),prep.held_ids,columns)
        for a,b in zip(ii,jj,strict=True):
            idx = active[b]
            value = raw.iat[a,idx]
            if not np.isfinite(value):
                continue
            findings.append(dict(Task=data.task,Outer_Fold=outer,Inner_Fold="",Protocol="S0_Integrated",
                                 Candidate_ID=key,View=spec["View"],Partition="Held",Record_ID=prep.held_ids[a],
                                 Feature=columns[idx],Raw_Value=value,Original_Standardized=x_held[a,idx],
                                 Transformed_Value=x_held[a,idx],Reason="Absolute_Standardized_Value_Above_8",
                                 Block="Extra" if columns[idx].startswith("J2_") else "Core"))
    return findings


def plan_outer(data, outer, parent_hashes):
    rel = outer_path(data,outer)
    source = read_parent(PRIOR/rel/"checkpoint.json",parent_hashes)
    train,held = split(data,outer)
    scan = original_outer_scan(data,outer,source,SplitArrays(data,train,held))
    protocols = [MASK] if any(data.affected.values()) else []
    if data.task == TS:
        protocols += [SUPPORT,JOINT]
    elif data.task == CY:
        protocols += [SUPPORT]
    plan = {}
    rows = []
    for inner in h.SPLITS if protocols else ():
        train,held = split(data,outer,inner)
        saved = read_parent(PRIOR/rel/f"inner_{inner}.json",parent_hashes)
        verify_inner(saved,train,held)
        arrays = SplitArrays(data,train,held)
        signatures = {}
        entries = {}
        for spec in data.case["Menu"]:
            key = spec["ID"]
            old = saved["Results"][key]
            if old["Status"] != "Success":
                raise ValueError(f"Cannot inherit unfinished S0 candidate: {data.task}/{outer}/{inner}/{key}")
            requested = modes_for(data.task,spec,protocols)
            modes = {plate:normalized_mode(data,mode,spec,train,held) for plate,mode in requested.items()}
            original_hash = old.get("Central_Array_SHA256") or ""
            if not original_hash and any(mode != "raw" for mode in modes.values()):
                original = arrays.get(spec,"raw",old.get("Target_State"))
                verify_parent_entry(spec,old,original)
                original_hash = original.arrays[-1]
            for plate,mode in modes.items():
                identifier = mutate_id(spec,plate)
                action = "Reuse_S0"
                reuse = ""
                cost = 0
                expected = original_hash
                if mode != "raw":
                    prepared = arrays.get(spec,mode,old.get("Target_State"),audit=True)
                    expected = prepared.arrays[-1]
                    signature = prepared.signature(spec)
                    if (prepared.fit_ids,prepared.held_ids)!=(old["Training_Used_IDs"],old["Prediction_IDs"]):
                        raise ValueError(f"Affected candidate crosses the accepted response roster: {key}")
                    if expected != original_hash and prepared.held_ids:
                        if signature in signatures:
                            action = "Reuse_Recomputed"
                            reuse = signatures[signature]
                        else:
                            action = "Refit"
                            signatures[signature] = f"{plate}/{identifier}"
                            cost = fit_cost(data,spec)
                    if prepared.events and action == "Refit":
                        scan.extend(dict(Task=data.task,Outer_Fold=outer,Inner_Fold=inner,
                                         Protocol=actual_plate(plate),Candidate_ID=identifier,View=spec["View"],**event)
                                    for event in prepared.events)
                entry = dict(Task=data.task,Outer_Fold=outer,Inner_Fold=inner,Protocol=actual_plate(plate),
                             Plate=plate,Candidate_ID=identifier,Original_ID=key,Mode=mode,Path=spec["Path"],
                             View=spec["View"],Nominal_K=spec["K"] if spec["K"] is not None else "ALL",
                             Family=spec["Family"],Option=spec["Option"],Action=action,Reuse_Key=reuse,
                             Original_Input_SHA256=original_hash,Planned_Input_SHA256=expected,Planned_Fits=cost)
                entries[f"{plate}/{identifier}"] = entry
                rows.append(entry)
        plan[inner] = entries
    inner_cap = sum(r["Planned_Fits"] for r in rows)
    # Selection determines the actual outer model. Count every distinct registered path variant
    # as an upper bound without evaluating or fitting any outer forecast.
    outer_cap = sum(fit_cost(data,spec,outer=True) * len({
        normalized_mode(data,mode,spec,*split(data,outer))
        for mode in modes_for(data.task,spec,protocols).values()}) for spec in data.case["Menu"])
    budget = dict(Planned_Inner_Fit_Max=inner_cap,Planned_Outer_Fit_Max=outer_cap)
    return outer,dict(Protocols=protocols,Inner=plan,Budget=budget),rows,scan


def freeze(workers):
    if FREEZE.exists():
        raise FileExistsError("The authorized stability scope is already frozen")
    cfg, ledger, groups, parts, hashes = parent_inputs()
    plans, inventory, audit, contracts = {},[],[],[]
    source_token = m.sha(Path(__file__))
    for data in cases(cfg,ledger,groups,parts):
        contract = descriptor.contract_rows(data.frames,data.applicability,data.task)
        contracts.extend(contract)
        audit.extend(dict(r,Reason="Disconnected_Graph_Shape_Not_Applicable",
                          Protocol=MASK,Partition="Before_Folds",Block="Core") for r in contract)
        prepared_task = HERE/"Plan"/data.task
        prepared_task.mkdir(parents=True,exist_ok=True)
        built = []
        missing = []
        for o in h.SPLITS:
            path = prepared_task/f"outer_{o}.json"
            if path.exists():
                previous = m.read_json(path)
                if previous["Planner_SHA256"] == source_token:
                    rows = [item for one in previous["Inner"].values() for item in one.values()]
                    built.append((o,previous,rows,previous["Preparation_Audit"]))
                    continue
            missing.append(o)
        for o,content,rows,events in joblib.Parallel(n_jobs=workers,max_nbytes=None,return_as="generator_unordered")(
                joblib.delayed(plan_outer)(data,o,hashes) for o in missing):
            content.update(Planner_SHA256=source_token,Preparation_Audit=events)
            m.save_json(prepared_task/f"outer_{o}.json",content)
            built.append((o,content,rows,events))
        plans[data.task] = {}
        for o,content,rows,events in sorted(built):
            plans[data.task][o] = content
            inventory.extend(rows)
            audit.extend(events)
        print(f"SCOPE {data.task} applicability_rows={len(contract)} candidate_refits="
              f"{sum(row['Action']=='Refit' for _,_,rows,_ in built for row in rows)}",flush=True)
    paths = []
    protocols = {task:{o:d["Protocols"] for o,d in part.items()} for task,part in plans.items()}
    for task,outers in plans.items():
        for outer,content in outers.items():
            path = HERE/"Plan"/task/f"outer_{outer}.json"
            paths.append(path)
    csv_file(HERE/"Stability_Affected_Candidates.csv",inventory)
    csv_file(HERE/"Stability_Planned_Transformations.csv",audit)
    rules = descriptor.rule_rows() if hasattr(descriptor,"rule_rows") else []
    csv_file(HERE/"Stability_Descriptor_Contract.csv",
             [dict(Entry_Type="Descriptor_Rule",**row) for row in rules]+
             [dict(Entry_Type="Applied_Raw_Feature",**row) for row in contracts])
    paths.extend(HERE/f for f in ("Stability_Affected_Candidates.csv","Stability_Descriptor_Contract.csv"))
    paths.extend(p for p in HERE.glob("*.py") if p.stem in {
        "stability_runner","stability_descriptor","stability_preprocessor","run_stability"})
    paths.extend((PRIOR/"Integrated_Artifacts_SHA256.csv",PRIOR/"Integrated_Search_Freeze.json",
                  FROZEN/"V6_Final_Task_Feature_Values.csv",
                  HERE/"Stability_Planned_Transformations.csv"))
    budgets = {key:sum(c["Budget"][key] for part in plans.values() for c in part.values())
               for key in ("Planned_Inner_Fit_Max","Planned_Outer_Fit_Max")}
    frozen = dict(Status="FROZEN_BEFORE_STABILITY_MODEL_FITS",Frozen_At=datetime.now(timezone.utc).isoformat(),
                  Parent_Freeze_SHA256=PARENT_FREEZE,Parent_ROSTER=4186,Parent_Group_B=121,
                  Protocols_By_Task_Fold=protocols,Budget=budgets,Fusion_Weights=cfg["Weights"],
                  Input_SHA256={p.relative_to(ROOT).as_posix():m.sha(p) for p in paths},
                  Study={
                     "S0":"Accepted Integrated, historical raw OOF and model artifacts.",
                     MASK:"Mask Kappa1/2/3 and Phi, where present, for active disconnected roles before original fit/rank.",
                     SUPPORT:"TS Fallback with original feature eligibility. Separately for CY700 after S1, stabilize the already registered Ridge I001 across all five folds due to observed J2_Theoretical_Si_Square extrapolation. Other CY700 candidates remain S1.",
                     JOINT:"TS. S1 on all paths with optional S1+S2 only for Fallback; existing menu and weight grid.",
                     "Stabilization":{"Support":"Clip retained continuous observed values to current fit-partition observed min/max in inherited standardized coordinates.",
                         "Center":"Observed training median", "Scale":"max(training IQR / 1.349, 0.25 in original standardized units)",
                         "Robust_Z_Limit":LIMIT,"Scale_Floor":SCALE_FLOOR,"IQR_To_Sigma":IQR_TO_SIGMA,
                         "Scope":"Core and J2 quantitative extra features. Existing missing imputations and masked/semantic zeros are retained. Fingerprint and semantic inputs are untouched."},
                     "Joint_selection":"Reject any TS Fallback candidate with nonfinite or negative predictions on a group-held inner record; retain existing original-scale pooled R2 selection on unavailable rows, and unchanged known-branch scores and full OOF fusion selection. Numeric metrics recorded including MAE, equal-group MAE and maximum absolute error. Fused weights remain [0, .25, .5, .75, 1].",
                     "Primary_Protocols":{"TS_MPa":JOINT,"Char_yield":SUPPORT,"Other":"S1 wherever affected, else S0."},
                     "Output_Clamp":"None added. Inherited inverse transforms stay unchanged.",
                     "Reuse":"Original prepared bytes, column order, fit/held members, seed, family, option, response and restore state must agree. R3 affine state is unchanged by X and is reused for the same split.",
                     "Chronology":"Same-database development after observing historical external-fold scores. M07 labels remain isolated."})
    m.save_json(FREEZE,frozen)
    print("FROZEN",m.sha(FREEZE),json.dumps(budgets),flush=True)


def load_freeze():
    config = m.read_json(FREEZE)
    for rel,digest in config["Input_SHA256"].items():
        if m.sha(ROOT/rel) != digest:
            raise ValueError(f"Frozen stability input differs: {rel}")
    if config["Parent_Freeze_SHA256"] != PARENT_FREEZE:
        raise ValueError("Stability plan does not follow the approved Integrated inputs")
    return config,m.sha(FREEZE)


class StabilityPredictor:
    """Saved selected-feature model with its fit-only optional robust support transform."""
    def __init__(self, spec, prep, estimator, state, classified, support, mode):
        self.spec,self.prep,self.estimator,self.state = spec,prep,estimator,state
        self.classified,self.support,self.mode = classified,support,mode

    def predict(self, frame, extra=None, baseline=None, *, applicability=None):
        if self.mode in MASKED_MODES:
            if applicability is None:
                raise ValueError("Masked model requires effective-role fragment counts at prediction")
            frame = descriptor.mask_frame(frame,applicability)
        kept,stats = self.prep["Core_Columns"],self.prep["Extra_Stats"]
        core = self.prep["Selector"].transform(frame).loc[:,kept]
        if stats:
            if extra is None or not extra.index.equals(frame.index):
                raise ValueError("Stability predictor requires aligned extra columns")
            core = pd.concat((core,j.transform_extras(extra,stats)),axis=1)
        if self.support is not None:
            raw = actual_observations(frame,extra,list(frame.index),list(core.columns))
            core,_ = self.support.apply(core,raw,audit=False)
        _,score,kind = m.predict(self.estimator,np.ascontiguousarray(core.to_numpy()),self.classified)
        if not self.classified:
            score = mechanisms.restore(self.spec,score,baseline,self.state)
        if not np.isfinite(score).all():
            raise ValueError("Stability forecast is nonfinite")
        return score,kind


def inner_results(data, outer, number, folder, plan, hashes, freeze_id):
    destination = folder/f"inner_{number}.json"
    train,held = split(data,outer,number)
    if destination.is_file():
        checkpoint = m.read_json(destination)
        if (checkpoint["Freeze_SHA256"],checkpoint["Training_IDs"],checkpoint["Validation_IDs"]) != (freeze_id,train,held):
            raise ValueError("Wrong stability inner checkpoint membership")
        return checkpoint
    old = read_parent(PRIOR/outer_path(data,outer)/f"inner_{number}.json",hashes)
    verify_inner(old,train,held)
    arrays = SplitArrays(data,train,held)
    outputs = defaultdict(dict)
    cache = {}
    for row_id,item in plan.items():
        plate, identifier = item["Plate"],item["Candidate_ID"]
        protocol,source_id = item["Protocol"],item["Original_ID"]
        spec = data.case["Registry"][source_id]
        prior = old["Results"][source_id]
        state = prior.get("Target_State")
        action = item["Action"]
        if action == "Reuse_S0":
            val = {**prior,"Actual_Fits":0,"Inherited":True}
        elif action == "Reuse_Recomputed":
            val = {**cache[item["Reuse_Key"]],"Actual_Fits":0,"Inherited":False}
        else:
            prepared = arrays.get(spec,item["Mode"],state)
            if prepared.arrays[-1] != item["Planned_Input_SHA256"]:
                raise ValueError(f"Prepared input differs from the frozen candidate plan for {row_id}")
            val = ancestor.fit_candidate(spec,prepared.arrays,prepared.fit_ids,prepared.held_ids,
                                         prepared.target,prepared.state,data.baseline,data.definitions,data.seed,data.classified)
            val["Actual_Fits"] = item["Planned_Fits"]
            val["Support_Statistics"] = {} if prepared.rules is None else prepared.rules.serialized()
        val = {**val,"Stability_Mode":item["Mode"],"Reuse_Action":action,"Original_Candidate_ID":source_id,
               "Planned_Input_SHA256":item["Planned_Input_SHA256"]}
        cache[row_id] = val
        outputs[protocol][identifier] = val
    result = dict(Training_IDs=train,Validation_IDs=held,Freeze_SHA256=freeze_id,Protocols=dict(outputs))
    m.save_json(destination,result)
    return result


def experiment_case(data, protocol):
    original = data.case
    if protocol != JOINT:
        return original
    added = [{**c,"ID":"Stable_"+c["ID"],"Preprocessing":"mask_support"} for c in original["Menu"]
             if c["Path"] == "Fallback"]
    return {**original,"Menu":original["Menu"]+added,"Registry":{**original["Registry"],**{c["ID"]:c for c in added}}}


def inner_diagnostics(data, case, folds, protocol):
    if data.classified:
        return {},folds
    diagnostics = {}
    denied = set()
    for spec in case["Menu"]:
        key = spec["ID"]
        entries = [f["Results"][key] for f in folds]
        ids = [rid for e in entries for rid in e["Prediction_IDs"]]
        values = np.asarray([x for e in entries for x in e["Prediction"]],dtype=float)
        y = data.labels.loc[ids].to_numpy()
        absolute = data.task!="Tg" and not data.task.startswith("Delta_")
        bounded = data.task in {"LOI","Char_yield"}
        violation = (values < 0) if absolute else np.zeros(len(y),dtype=bool)
        if bounded:
            violation |= values > 100
        if data.task == "Tg":
            violation |= values < -273.15
        reason = int((~np.isfinite(values)).sum()) + int(violation.sum())
        diagnostics[key] = dict(Count=len(y),Physical_Violations=int(violation.sum()),
                               Nonfinite=int((~np.isfinite(values)).sum()),
                               Max_Absolute_Error=float(max(np.abs(y-values))) if len(y) else None,
                               Min_Prediction=float(values.min()) if len(y) else None,
                               Max_Prediction=float(values.max()) if len(y) else None)
        if protocol == JOINT and spec["Path"] == "Fallback" and reason:
            denied.add(key)
    rewritten = [{**f,"Results":{key:({**r,"Status":"Numerical_Ineligible"} if key in denied else r)
                                 for key,r in f["Results"].items()}} for f in folds]
    return diagnostics,rewritten


def parent_prediction(data, spec, prepared, component):
    """Rescore a checksum-verified, locally produced model with its identical frozen inputs."""
    saved = source_verified_component(None,component)
    object_path = (ROOT/saved["Model_Path"]).resolve()
    if not object_path.is_relative_to(ancestor.HIST.parent.resolve()):
        raise ValueError("Model path escapes the approved local experiment directory")
    bundle = joblib.load(object_path)
    if isinstance(bundle,dict) and set(bundle) >= {"Residual_Estimator","Direct_Fallback_Path"}:
        bundle = bundle["Residual_Estimator"]
    if not isinstance(bundle,(ancestor.IntegratedPredictor,j.ExtraPredictor,h.HistoricalPredictor)):
        raise TypeError(f"Unsupported trusted Integrated ancestor model: {type(bundle)}")
    _,prediction,kind = m.predict(bundle.estimator,prepared.arrays[1],data.classified)
    baseline = None if data.baseline is None else data.baseline.loc[prepared.held_ids]
    if not data.classified:
        prediction = mechanisms.restore(spec,prediction,baseline,prepared.state)
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite inherited model forecast")
    return prediction,kind


def stored_component(data, spec, prepared, source, component):
    previous_selection = component["Selection"]
    if previous_selection["Features"] != prepared.arrays[2]:
        raise ValueError("Model selection and equivalent input feature contracts differ")
    prediction,kind = parent_prediction(data,spec,prepared,component)
    selection = {**previous_selection,"Candidate_ID":spec["ID"],
                 "Stability_Mode":"Exact_Prepared_Inputs_Reuse", "Prepared_Input_SHA256":prepared.arrays[-1]}
    return dict(Selection=selection,Prediction=pd.Series(prediction,index=prepared.held_ids),
                Score_Kind=kind,Model_Path=component["Model_Path"],Model_SHA256=component["Model_SHA256"],Reused=True)


def make_outer_component(data, spec, prepared, dest):
    x,_,cols,sem,prep,sig = prepared.arrays
    model = h.model_for(spec,data.definitions,data.classified,data.seed)
    model.fit(x,prepared.target.to_numpy())
    predictor = StabilityPredictor(spec,prep,model,prepared.state,data.classified,prepared.rules,prepared.mode)
    ids = prepared.held_ids
    extras = data.extras.get(spec["Path"])
    predictions,kind = predictor.predict(data.frames[spec["View"]].loc[ids],
                 None if extras is None else extras.loc[ids],
                 None if data.baseline is None else data.baseline.loc[ids],applicability=data.applicability)
    filename,fingerprint = j.dump_model(predictor,dest/(spec["ID"]+".joblib"))
    outside = list(prep["Extra_Stats"])
    selection = dict(Candidate_ID=spec["ID"],View=spec["View"],Configured_K="ALL" if spec["K"] is None else spec["K"],
                     Effective_K=len(prep["Core_Columns"])-len(sem),Features=cols,
                     Semantic_Columns=sem+[c for c in outside if j.available_flag(c)],Outside_K_Columns=outside,
                     Family=spec["Family"],Parameters=data.definitions[spec["Family"]][spec["Option"]],
                     Path=spec["Path"],Transform=spec["Transform"],Target_State=prepared.state,
                     Stability_Mode=prepared.mode,Prepared_Input_SHA256=sig,
                     Support_Statistics={} if prepared.rules is None else prepared.rules.serialized())
    return dict(Selection=selection,Prediction=pd.Series(predictions,index=ids),Score_Kind=kind,
                Model_Path=filename,Model_SHA256=fingerprint,Reused=False)


def run_outer(data, outer, protocol_plan, hashes, freeze_id):
    planned = protocol_plan["Protocols"]
    if not planned:
        return outer,0,0
    rel = outer_path(data,outer)
    folder = HERE/rel
    folder.mkdir(parents=True,exist_ok=True)
    destination = folder/"checkpoint.json"
    if destination.exists():
        saved = m.read_json(destination)
        if (saved["Task"],saved["Outer_Fold"],saved["Freeze_SHA256"]) != (data.task,outer,freeze_id):
            raise ValueError("Unexpected numerical-stability checkpoint")
        for value in saved["Protocols"].values():
            for arm in value["Arms"].values():
                if m.sha(ROOT/arm["Model_Path"]) != arm["Model_SHA256"]:
                    raise ValueError("Existing post-correction model hash mismatch")
        return outer,sum(p["Counters"]["New_Fits"] for p in saved["Protocols"].values()),0
    source = read_parent(PRIOR/rel/"checkpoint.json",hashes)
    sources = parent_component_lookup(source)
    inner = [inner_results(data,outer,i,folder,protocol_plan["Inner"][i],hashes,freeze_id) for i in h.SPLITS]
    train,held = split(data,outer)
    arrays = SplitArrays(data,train,held)
    equivalents = {}
    rounds = {}
    post_audit = []
    for protocol in planned:
        case = experiment_case(data,protocol)
        folds = [dict(Training_IDs=i["Training_IDs"],Validation_IDs=i["Validation_IDs"],
                      Results=i["Protocols"][protocol]) for i in inner]
        counters = {key:0 for key in COUNTERS}
        counters["New_Fits"] = sum(r["Actual_Fits"] for fold in folds for r in fold["Results"].values())
        counters["Inherited"] = sum(r["Reuse_Action"]=="Reuse_S0" for fold in folds for r in fold["Results"].values())
        counters["Equivalent"] = sum(r["Reuse_Action"]=="Reuse_Recomputed" for fold in folds for r in fold["Results"].values())
        diagnostics,considered = inner_diagnostics(data,case,folds,protocol)
        counters["Excluded_Inner"] = len({key for f in considered for key,r in f["Results"].items()
                                           if r["Status"]=="Numerical_Ineligible"})
        if data.classified:
            decisions,scores,fusions,thresholds = ancestor.classification_decisions(
                case,considered,data.labels,data.groups)
        else:
            decisions,scores,fusions,thresholds = ancestor.regression_decisions(
                case,considered,data.labels,data.groups,data.baseline)
        path = folder/protocol
        path.mkdir(exist_ok=True)
        loaded = {}

        def component(identifier):
            if identifier in loaded:
                return loaded[identifier]
            spec = case["Registry"][identifier]
            original = identifier.removeprefix("Stable_")
            prior = sources.get(original)
            plate = protocol+"_Variant" if identifier.startswith("Stable_") else protocol
            mode = modes_for(data.task,spec,[protocol])[plate]
            prior_state = prior["Selection"].get("Target_State") if prior is not None else None
            prepared = arrays.get(spec,mode,prior_state,audit=True)
            if prepared.events:
                post_audit.extend(dict(Task=data.task,Outer_Fold=outer,Inner_Fold="",Protocol=protocol,
                                       Candidate_ID=identifier,View=spec["View"],**event) for event in prepared.events)
            signature = prepared.signature(spec)
            if signature in equivalents:
                existing = equivalents[signature]
                value = {**existing,"Reused":True,"Selection":{**existing["Selection"],"Candidate_ID":identifier}}
                counters["Equivalent"] += 1
            elif prior is not None and signature == arrays.get(spec,"raw",prior_state).signature(spec):
                value = stored_component(data,spec,prepared,source,prior)
            else:
                value = make_outer_component(data,spec,prepared,path)
                counters["Outer_Fits"] += fit_cost(data,spec,outer=prior_state is None)
            loaded[identifier] = value
            equivalents[signature] = value
            return value

        arms = {name:ancestor.predictions_for(decision,name,case,component,data.baseline,data.labels,
                                              data.groups,data.strata,train,held,outer,path)
                for name,decision in decisions.items()}
        rounds[protocol] = dict(Arms=arms,Decisions=decisions,Candidate_Scores=scores,
                                Fusion_Trials=fusions.get("Weights",{}),
                                Integrated_Options=fusions.get("Integrated_Options",{}),
                                UL94_Threshold_Trials=thresholds,Inner_Diagnostics=diagnostics,
                                Counters=counters,Failed_Arms={})
    actual_inner = sum(p["Counters"]["New_Fits"] for p in rounds.values())
    actual_outer = sum(p["Counters"]["Outer_Fits"] for p in rounds.values())
    budget = protocol_plan["Budget"]
    if actual_inner != budget["Planned_Inner_Fit_Max"] or actual_outer > budget["Planned_Outer_Fit_Max"]:
        raise ValueError("Executed stability fits differ from the frozen budget")
    out = dict(Task=data.task,Outer_Fold=outer,Freeze_SHA256=freeze_id,Budget=budget,Protocols=rounds)
    csv_file(folder/"Outer_Transformations.csv",post_audit,default=("Task","Protocol","Record_ID","Feature","Reason"))
    m.save_json(destination,out)
    return outer,actual_inner,actual_outer


def run(workers):
    config,digest = load_freeze()
    cfg,ledger,groups,parts,hashes = parent_inputs()
    receipt = {}
    for data in cases(cfg,ledger,groups,parts):
        task = data.task
        plans = {o:m.read_json(HERE/"Plan"/task/f"outer_{o}.json") for o in h.SPLITS}
        results = joblib.Parallel(n_jobs=workers,return_as="generator_unordered",max_nbytes=None)(
            joblib.delayed(run_outer)(data,o,plans[o],hashes,digest) for o in h.SPLITS)
        per_task = {}
        for o,inner,outer in results:
            per_task[o] = dict(New_Inner_Fits=inner,New_Outer_Fits=outer,Protocols=plans[o]["Protocols"])
            print(f"SAVED {task}/{o} inner={inner} outer={outer} protocols={per_task[o]['Protocols']}",flush=True)
        receipt[task] = per_task
        m.save_json(HERE/"Stability_Run_Status.json",dict(Freeze_SHA256=digest,Cases=receipt))
    audit = m.table(HERE/"Stability_Planned_Transformations.csv")
    for path in sorted((HERE/"Runs").glob("*/outer_*/Outer_Transformations.csv")):
        audit.extend(m.table(path))
    csv_file(HERE/"Stability_Transformation_Audit.csv",audit)
    print("STABILITY RUN FINISHED",flush=True)


@contextmanager
def run_lock():
    import msvcrt
    with (HERE/"Stability_Run.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError("Another process holds the stability run lock") from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare",action="store_true")
    modes.add_argument("--check",action="store_true")
    modes.add_argument("--run-authorized",action="store_true")
    cli.add_argument("--workers",type=int,choices=range(1,6),default=4)
    args = cli.parse_args()
    with threadpool_limits(limits=1),joblib.parallel_config(backend="loky",inner_max_num_threads=1):
        if args.prepare:
            freeze(args.workers)
        elif args.check:
            cfg,digest = load_freeze()
            parent_inputs()
            print("STABILITY FREEZE CHECKED",digest,cfg["Budget"],flush=True)
        else:
            with run_lock():
                run(args.workers)
