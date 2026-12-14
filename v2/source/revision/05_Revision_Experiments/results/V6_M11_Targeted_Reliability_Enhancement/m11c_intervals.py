"""Same-route empirical intervals and frozen UL94 probability reliability."""
import hashlib
import json
import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

from m11_common import (HERE, FINAL, FROZEN, M09, TASKS, ROUTES, UNITS, sha, rel, table,
                        use, dump, save, checkpoint, receipt, identity_hash)

LOCK = HERE / "M11C_Interval_Protocol_Lock.json"
B = HERE / "M11B_No_Baseline_OOF_Predictions.csv"
CONDITIONS = HERE / "M11B_Historical_Test_Condition_Coverage.csv"
R03 = M09 / "R03_Final_Research_External_Predictions.csv"
F02 = FINAL / "F02_Research_Model_Interval_Registry.csv"
OUTCOMES = FINAL / "Figure_Research_OOF_Points.csv"
COHORTS = ("Combined_Qualified_Route", "Native_Only", "Baseline_Withdrawn_Only", "Ordinary_Additive_Qualified_Route")
MIN_GROUPS = 8
QUANTILE = .90


def group_split(task, keys):
    groups = sorted(set(map(str, keys)),
                    key=lambda key: hashlib.sha256(f"M11C/v1/{task}/{key}".encode()).hexdigest())
    if len(groups) <= MIN_GROUPS:
        return groups, []
    n_cal = min(len(groups)-1, max(MIN_GROUPS, math.ceil(2*len(groups)/3)))
    return groups[:n_cal], groups[n_cal:]


def empirical_width(pool):
    if pool.empty:
        return np.nan
    ordered = pool.sort_values("Abs_Residual",kind="stable")
    assert np.isfinite(ordered.Abs_Residual).all() and ordered.Abs_Residual.ge(0).all()
    weights = 1 / ordered.groupby("Group_B").Abs_Residual.transform("size")
    index = np.searchsorted(weights.cumsum().to_numpy(), QUANTILE * weights.sum())
    return float(ordered.Abs_Residual.iloc[index])


def score_intervals(rows):
    supported = rows.dropna(subset=["Half_Width"]).copy()
    if supported.empty:
        return dict(Evaluation_N=len(rows), Evaluation_Groups=rows.Group_B.nunique(), With_Interval_N=0,
                    With_Interval_Groups=0, Covered_N=0, PICP_Row=np.nan, PICP_Equal_Group=np.nan,
                    PICP_All_Rows_In_Group=np.nan, MPIW_Row=np.nan, MPIW_Equal_Group=np.nan)
    supported["Covered"] = (supported.Y_True-supported.Y_Pred).abs().le(supported.Half_Width+1e-12)
    groups = supported.groupby("Group_B",sort=False)
    return dict(Evaluation_N=len(rows), Evaluation_Groups=rows.Group_B.nunique(), With_Interval_N=len(supported),
                With_Interval_Groups=supported.Group_B.nunique(), Covered_N=int(supported.Covered.sum()),
                PICP_Row=supported.Covered.mean(), PICP_Equal_Group=groups.Covered.mean().mean(),
                PICP_All_Rows_In_Group=groups.Covered.all().mean(),
                MPIW_Row=2*supported.Half_Width.mean(), MPIW_Equal_Group=2*groups.Half_Width.mean().mean())


def as_condition(value):
    if pd.isna(value):
        return "Unknown"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value).strip() or "Unknown"
    return f"{numeric:.10g}" if np.isfinite(numeric) else "Unknown"


def strata(task, frame):
    yield "All_Conditions", frame
    thick = frame.Thickness_mm.map(as_condition)
    flux = frame.Heat_Flux_kW_m2.map(as_condition)
    if task in ("PHRR","THR"):
        for f in sorted(set(flux)):
            yield f"Flux={f}", frame.loc[flux.eq(f)]
        for f, t in sorted(set(zip(flux,thick))):
            yield f"Flux={f}|Thickness={t}", frame.loc[flux.eq(f)&thick.eq(t)]
    elif task == "LOI":
        for t in sorted(set(thick)):
            yield f"Thickness={t}", frame.loc[thick.eq(t)]
    elif task == "TS_MPa" and "Test_Rate_mm_min" in frame:
        rates = frame.Test_Rate_mm_min.map(as_condition)
        for rate in sorted(set(rates)):
            yield f"TS_Rate={rate}", frame.loc[rates.eq(rate)]
    elif task == "Tg" and "DMA_Criterion" in frame:
        for field in ("DMA_Criterion","DMA_Frequency_Hz","DMA_Heating_C_min","DMA_Mode"):
            if field in frame:
                levels = frame[field].map(as_condition)
                for value in sorted(set(levels)):
                    yield f"{field}={value}", frame.loc[levels.eq(value)]


def load_replay():
    replay = table(B, dtype={"Record_ID":str,"Group_B":str})
    required = {"Task","Record_ID","Group_B","Outer_Fold","Y_True","Y_Pred","Route","Material",
                "Heat_Flux_kW_m2","Thickness_mm","Original_OOF_Prediction","Prediction_Provenance","Material_Subgroup"}
    assert required.issubset(replay.columns), required-set(replay.columns)
    assert not replay.duplicated(["Task","Record_ID"]).any()
    assert replay.Task.isin(TASKS).all() and replay.Material.str.contains("Modified",case=False,na=False).all()
    assert replay.Route.eq(replay.Task.map(ROUTES)).all(), replay[["Task","Route"]].drop_duplicates()
    frozen = table(OUTCOMES,dtype={"Group_B_ID":str})
    existing = frozen[frozen.Task.isin(TASKS)][["Task","Record_ID","Group_B_ID","Outer_Fold","Target","Prediction",
                                              "Frozen_Material_Role"]]
    validated = replay.merge(existing, on=["Task","Record_ID"], validate="one_to_one",
                             suffixes=("","_signed"),how="left",indicator=True)
    assert validated._merge.eq("both").all()
    assert validated.Frozen_Material_Role.eq("Modified").all()
    assert validated.Group_B.eq(validated.Group_B_ID).all()
    assert validated.Outer_Fold.eq(validated.Outer_Fold_signed).all()
    np.testing.assert_allclose(validated.Y_True,validated.Target,atol=1e-9,rtol=0)
    np.testing.assert_allclose(validated.Original_OOF_Prediction,validated.Prediction,atol=1e-8,rtol=0)
    assert np.isfinite(replay[["Y_Pred","Y_True"]]).all().all()
    assert replay.groupby(["Task","Group_B"]).Outer_Fold.nunique().le(1).all()
    conditions=table(CONDITIONS)
    overlapping=set(conditions.columns)&set(replay.columns)-{"Task","Record_ID"}
    conditions=conditions.drop(columns=sorted(overlapping))
    assert not conditions.duplicated(["Task","Record_ID"]).any()
    replay=replay.merge(conditions,on=["Task","Record_ID"],validate="one_to_one",how="left")
    native = replay.Prediction_Provenance.str.contains("native|reused",case=False,regex=True,na=False)
    replay["Evidence_Cohort"] = np.where(native,"Native_Only","Baseline_Withdrawn_Only")
    replay["Abs_Residual"] = (replay.Y_Pred-replay.Y_True).abs()
    return replay


def record_parameters(cal, task, cohort, condition, evaluation, fold, applies):
    n = cal.Group_B.nunique()
    enough = n >= MIN_GROUPS and applies
    prior = {"LOI":0,"TS_MPa":0,"PHRR":2,"THR":2,"Tg":1}
    return dict(Task=task, Route=ROUTES[task], Material="Modified", No_Measured_Baseline=True,
                Unit=UNITS[task], Calibration_Use=evaluation, Evidence_Cohort=cohort, Conditions=condition,
                Outer_Fold=fold, Calibration_N=len(cal), Calibration_Group_B=n,
                Previous_F02_Exact_Natural_Route_Group_B=prior[task],
                Calibration_Record_SHA256=identity_hash(cal.Record_ID),
                Calibration_Group_SHA256=identity_hash(cal.Group_B),
                Calibration_Case_Provenance="|".join(sorted(cal.Prediction_Provenance.unique())),
                Estimand="Group-equal empirical Q0.90 absolute error",
                Minimum_Calibration_Group_B=MIN_GROUPS,
                Half_Width=empirical_width(cal) if enough else np.nan,
                Status="Empirical_Width_Available" if enough else "Missing_Evidence",
                Reason="" if enough else ("No disjoint evaluation Group-B in original outer fold"
                                           if not applies else "Fewer than 8 same-route calibration Group-Bs"))


def add_bounds(block):
    return block.assign(Lower=block.Y_Pred-block.Half_Width,
                        Upper=block.Y_Pred+block.Half_Width,
                        Covered=np.where(block.Half_Width.notna(),
                                         (block.Y_True-block.Y_Pred).abs().le(block.Half_Width+1e-12),None))


def build_internal(replay):
    registry, aggregate, details, membership = [], [], [], []
    for task in TASKS:
        ordered = replay[replay.Task.eq(task)]
        for cohort in COHORTS:
            if cohort==COHORTS[0]:
                material=ordered
            elif cohort=="Ordinary_Additive_Qualified_Route":
                material=ordered[ordered.Material_Subgroup.eq("Ordinary_Additive")]
            else:
                material=ordered[ordered.Evidence_Cohort.eq(cohort)]
            for condition, frame in strata(task,material):
                registry.append(record_parameters(frame,task,cohort,condition,"Deployment_Transfer",0,True))
                partitions = []
                for fold in range(1,6):
                    block = frame[frame.Outer_Fold.eq(fold)]
                    cal, ev = group_split(task,block.Group_B)
                    assert not set(cal)&set(ev)
                    calibration = block[block.Group_B.isin(cal)]
                    evaluation = block[block.Group_B.isin(ev)].copy()
                    parameters = record_parameters(calibration,task,cohort,condition,"Same_Outer_Fold_Holdout",fold,bool(ev))
                    registry.append(parameters)
                    mapping = [dict(Task=task,Evidence_Cohort=cohort,Conditions=condition,Outer_Fold=fold,
                                    Group_B=g,Role=role)
                               for role,members in (("Calibration",cal),("Evaluation",ev)) for g in members]
                    membership.extend(mapping)
                    evaluation["Half_Width"] = parameters["Half_Width"]
                    label = dict(Task=task, Route=ROUTES[task], Material="Modified", Conditions=condition,
                                 Evidence_Cohort=cohort, Evaluation="Same_Outer_Fold_Holdout", Scope="Fold",
                                 Outer_Fold=fold,Unit=UNITS[task])
                    aggregate.append(label|score_intervals(evaluation)|
                                     dict(Available_Route_N=len(block),Calibration_N=len(calibration),
                                          Calibration_Groups=len(cal),
                                          Evaluation_Status="Descriptive" if len(ev) else "Missing_Evidence",
                                          Reason=parameters["Reason"]))
                    fields = ["Record_ID","Group_B","Y_True","Y_Pred","Half_Width","Prediction_Provenance"]
                    measured = add_bounds(evaluation[fields]).assign(**label,
                                    Calibration_Groups=len(cal),Calibration_Group_SHA256=identity_hash(cal))
                    details.append(measured)
                    partitions.append(evaluation)
                combined = pd.concat(partitions,ignore_index=True)
                aggregate.append(dict(Task=task,Route=ROUTES[task],Material="Modified",Conditions=condition,
                                      Evidence_Cohort=cohort,Evaluation="Same_Outer_Fold_Holdout",Scope="Pooled_Fold_Holdouts",
                                      Outer_Fold=0,Unit=UNITS[task],Available_Route_N=len(frame),
                                      Calibration_N=len(frame)-len(combined),
                                      Calibration_Groups=frame.Group_B.nunique()-combined.Group_B.nunique(),
                                      Evaluation_Status="Descriptive" if len(combined) else "Missing_Evidence",
                                      Reason="" if len(combined) else "No original held outer fold has both eight calibration groups and a separate evaluation group")
                                 |score_intervals(combined))
    return pd.DataFrame(registry), aggregate, pd.concat(details,ignore_index=True), pd.DataFrame(membership)


def external_intervals(registry):
    # Reserve labels for after the prediction positions, widths and receipt are locked.
    key = ["Task","Scenario","Source_ID","Specimen_ID"]
    cols = key + ["DOI","Role","Neat","Actual_Route","Model_ID","Model_SHA256","Prediction","Flow","Thickness"]
    path = use(R03)
    raw = pd.read_csv(path,encoding="utf-8-sig",usecols=cols)
    raw = raw[raw.Task.isin(TASKS)&raw.Scenario.eq("B_Research_No_Measured")].copy()
    assert raw[key].value_counts().eq(1).all()
    raw = raw.rename(columns={"Prediction":"Y_Pred","Flow":"Heat_Flux_kW_m2","Thickness":"Thickness_mm"})
    raw["Group_B"] = raw.Source_ID
    widths = registry[registry.Calibration_Use.eq("Deployment_Transfer")&
                      registry.Evidence_Cohort.eq("Combined_Qualified_Route")]
    lookup = widths.set_index(["Task","Conditions"],verify_integrity=True)
    roster = []
    for task in TASKS:
        local = raw[raw.Task.eq(task)]
        for condition, selected in strata(task,local):
            same_role = selected.Role.eq("Modified") & selected.Neat.eq(False)
            family = selected.Actual_Route.eq(ROUTES[task])
            selected = selected.assign(Conditions=condition,Material=selected.Role)
            has_condition = "Unknown" not in condition
            params = lookup.loc[(task,condition)] if (task,condition) in lookup.index and has_condition else None
            for role in ("Modified","Neat"):
                subset = selected[selected.Role.eq(role)].copy()
                compatible = (same_role&family).loc[subset.index]
                half = params.Half_Width if params is not None else np.nan
                subset["Half_Width"] = np.where(compatible,half,np.nan)
                subset["Calibration_N"] = params.Calibration_N if params is not None and role=="Modified" else 0
                subset["Calibration_Group_B"] = params.Calibration_Group_B if params is not None and role=="Modified" else 0
                subset["Calibration_Group_SHA256"] = params.Calibration_Group_SHA256 if params is not None and role=="Modified" else ""
                subset["Calibration_Reason"] = np.where(
                    compatible & subset.Half_Width.notna(),"Descriptive fold-to-deployment transfer",
                    np.where(~compatible,"Material or actual route outside M11-B calibration cohort",
                             "Below eight same-route Group-Bs or condition unknown/unrepresented"))
                roster.append(subset)
    locked = pd.concat(roster,ignore_index=True)
    locked_file = save("M11C_External_Interval_Before_Labels.csv",locked)
    dump("M11C_External_Interval_Seal.json",dict(Projection_SHA256=sha(locked_file),
         Interval_Registry_SHA256=sha(HERE/"M11C_Interval_Calibration_Registry.csv"),
         Source_Evaluation_Prediction_SHA256=sha(path),Outcome_Joined_After_Write=True,
         Limit="Previously scored literature; no claim of newly blind evaluation"))
    truth = pd.read_csv(path,encoding="utf-8-sig",usecols=key+["Observed"])
    finished = locked.merge(truth,on=key,validate="many_to_one",how="left").rename(columns={"Observed":"Y_True"})
    assert np.isfinite(finished.Y_True).all()
    finished = add_bounds(finished)
    rows = []
    for (task,condition,role),frame in finished.groupby(["Task","Conditions","Material"]):
        metrics = score_intervals(frame)
        rows.append(dict(Task=task,Route="|".join(sorted(frame.Actual_Route.unique())),Material=role,
                         Conditions=condition,Evidence_Cohort="Combined_Qualified_Route",
                         Evaluation="Frozen_Literature_Deployment_Transfer",Scope="DOI_Source_Clusters",
                         Outer_Fold=0,Unit=UNITS[task],Available_Route_N=len(frame),
                         Calibration_N=frame.Calibration_N.max(),Calibration_Groups=frame.Calibration_Group_B.max(),
                         Evaluation_Status="Descriptive" if metrics["With_Interval_N"] else "Missing_Evidence",
                         Reason="Historical development contact and fold-to-deployment transfer; Group-B weighting replaced by DOI-source weighting for evaluation." if metrics["With_Interval_N"] else " | ".join(sorted(frame.Calibration_Reason.unique())))
                    |metrics)
    for task in ("PHRR","THR"):
        key_50=(finished.Task.eq(task)&finished.Material.eq("Modified")&
                finished.Heat_Flux_kW_m2.map(as_condition).eq("50"))
        if not key_50.any():
            rows.append(dict(Task=task,Route=ROUTES[task],Material="Modified",Conditions="Flux=50",
                             Evidence_Cohort="Combined_Qualified_Route",Evaluation="Frozen_Literature_Deployment_Transfer",
                             Scope="DOI_Source_Clusters",Outer_Fold=0,Unit=UNITS[task],Available_Route_N=0,
                             Calibration_N=0,Calibration_Groups=0,Evaluation_Status="Missing_Evidence",
                             Reason="No scored no-measured modified literature observations at 50 kW/m²")
                        |score_intervals(finished.iloc[:0]))
    return finished, rows


def ul94():
    oof = table(OUTCOMES)
    oof=oof[oof.Task.eq("UL94_V0")].copy()
    assert len(oof)==580 and oof.Score_Kind.eq("calibrated_probability").all()
    out=oof[["Target","Score","Frozen_Material_Role","Group_B_ID","Record_ID"]].rename(
        columns=dict(Target="Observed",Score="Probability",Frozen_Material_Role="Material",Group_B_ID="Cluster",Record_ID="Case"))
    out["Evaluation"]="Frozen_Research_OOF"
    out["Threshold"]=.5
    raw=table(M09/"R03_UL94_Calibrated_Probability_By_Case.csv")
    raw=raw[raw.Scenario.eq("B_Research_No_Measured")].copy()
    assert len(raw)==37
    ext=raw[["Observed","Probability_Positive","Role","Source_ID","Specimen_ID","Threshold"]].rename(
        columns=dict(Probability_Positive="Probability",Role="Material",Source_ID="Cluster",Specimen_ID="Case"))
    ext["Evaluation"]="Frozen_Literature_No_Measured"
    cases=pd.concat([out,ext],ignore_index=True)
    assert cases.Threshold.eq(.5).all() and cases.Probability.between(0,1).all()
    assert cases.Observed.isin([0,1]).all()
    cases["Bin"]=np.minimum(np.floor(cases.Probability*10).astype(int),9)
    bins, metrics = [], []
    for evaluation, subset in cases.groupby("Evaluation"):
        for material, frame in [("All",subset),*subset.groupby("Material")]:
            p=frame.Probability.to_numpy()
            y=frame.Observed.to_numpy()
            both=len(set(y))==2
            grouped=[]
            for i in range(10):
                block=frame[frame.Bin.eq(i)]
                grouped.append(dict(Evaluation=evaluation, Material=material, Bin=i+1, Lower_Bin=i/10,
                                    Upper_Bin=(i+1)/10,N=len(block),Clusters=block.Cluster.nunique(),
                                    Mean_Probability=block.Probability.mean(),Observed_V0_Fraction=block.Observed.mean()))
            bins.extend(grouped)
            ece=sum(g["N"]*abs(g["Mean_Probability"]-g["Observed_V0_Fraction"])
                    for g in grouped if g["N"])/len(frame)
            metrics.append(dict(Evaluation=evaluation,Material=material,N=len(frame),Clusters=frame.Cluster.nunique(),
                                V0=int(y.sum()),Non_V0=int(len(y)-y.sum()),Threshold=.5,
                                Brier=((y-p)**2).mean(),ECE_10=ece,
                                Macro_F1=f1_score(y,p>=.5,labels=[0,1],average="macro",zero_division=0) if both else np.nan,
                                AP=average_precision_score(y,p) if both else np.nan,
                                ROC_AUC=roc_auc_score(y,p) if both else np.nan,
                                Uncertainty_Interpretation="Fixed calibrated probabilities; no per-record probability interval"))
    return cases,bins,metrics


def main():
    lock=json.loads(use(LOCK).read_text(encoding="utf-8"))
    assert lock["Minimum_Calibration_Groups"]==MIN_GROUPS and lock["Quantile"]==QUANTILE
    use(F02)
    replay=load_replay()
    registry,coverage,held,membership=build_internal(replay)
    path=save("M11C_Interval_Calibration_Registry.csv",registry)
    external,external_stats=external_intervals(registry)
    cases,bins,stats=ul94()
    products=[path.name,save("M11C_PICP_MPIW_Evaluation.csv",[*coverage,*external_stats]).name,
              save("M11C_Internal_Evaluation_Intervals.csv",held).name,
              save("M11C_Internal_Group_Membership.csv",membership).name,
              save("M11C_External_Evaluation_Intervals.csv",external).name,
              save("M11C_UL94_Frozen_Probability_Cases.csv",cases).name,
              save("M11C_UL94_Frozen_Probability_Bins.csv",bins).name,
              save("M11C_UL94_Frozen_Probability_Reliability.csv",stats).name,
              receipt("C").name,"M11C_External_Interval_Before_Labels.csv","M11C_External_Interval_Seal.json"]
    checkpoint("C",products,Calibration_Rule_SHA256=sha(LOCK),Frozen_Route_Keys=len(replay),
               Performance_Estimator_Fits=0,Calibrator_Fits=0,New_Model_Inference=0)
    primary=registry[(registry.Calibration_Use=="Deployment_Transfer")&(registry.Conditions=="All_Conditions")&
                     (registry.Evidence_Cohort==COHORTS[0])]
    print(primary[["Task","Calibration_N","Calibration_Group_B","Half_Width"]].to_string(index=False))


if __name__=="__main__":
    main()
