"""Deterministic stress of frozen Pareto rosters; no prediction or tuning."""
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from m11_common import HERE, M09, SCREEN, use, table, save, sha, receipt, checkpoint

sys.path.insert(0,str(M09))
from m09_rank import compare, ranking, NAMES  # unchanged M09 directed layers and tie handling

LOCK = HERE/"M11E_Ranking_Stress_Lock.json"
CALIBRATION = HERE/"M11C_Interval_Calibration_Registry.csv"
PRIORITY = M09/"M09B_Priority_Candidate_Registry.csv"
OBJECTIVES = ("LOI","UL94_V0","PHRR","THR","Tg","TS_MPa")
ROLE_COHORTS = ("Ordinary_Additive_Qualified_Route","Combined_Qualified_Route")


def perturbation_signs(values, salt):
    return np.array([1 if int(hashlib.sha256(f"{salt}/{value}".encode()).hexdigest()[0],16)%2 else -1
                     for value in values],dtype=int)


def load_scales():
    t=table(CALIBRATION)
    t=t[t.Calibration_Use.eq("Deployment_Transfer") & t.Evidence_Cohort.isin(ROLE_COHORTS)]
    registry=t.set_index(["Task","Conditions","Evidence_Cohort"],verify_integrity=True)
    out = []
    for flux in (35,50):
        for task in OBJECTIVES:
            if task=="UL94_V0":
                out.append(dict(Task=task, Flux_kW_m2=flux, Amplitude=.05, Calibration_N=0, Calibration_Group_B=0,
                                Source="Frozen_M09_Deterministic_Probability_Stress",Conditions="None",
                                Evidence_Cohort="Frozen_Probability",Reason="Fixed ±0.05; no probability interval"))
                continue
            if task in ("PHRR","THR"):
                conditions=(f"Flux={flux}|Thickness=3.2",f"Flux={flux}","All_Conditions")
            elif task=="LOI":
                conditions=("Thickness=3.2","All_Conditions")
            elif task=="TS_MPa":
                conditions=("TS_Rate=2","All_Conditions")
            else:
                conditions=("All_Conditions",)
            eligible=[registry.loc[(task,condition,cohort)] for condition in conditions
                      for cohort in ROLE_COHORTS if (task,condition,cohort) in registry.index]
            choice=next((r for r in eligible if pd.notna(r.Half_Width) and r.Calibration_Group_B>=8),None)
            if choice is None:
                out.append(dict(Task=task,Flux_kW_m2=flux,Amplitude=np.nan,Calibration_N=0,Calibration_Group_B=0,
                                Source="Missing_Evidence",Conditions="",Evidence_Cohort="",
                                Reason="No qualified same-route width. Endpoint held fixed for partial scenarios."))
            else:
                _,condition,cohort=choice.name
                out.append(dict(Task=task,Flux_kW_m2=flux,Amplitude=choice.Half_Width,
                                Calibration_N=choice.Calibration_N,Calibration_Group_B=choice.Calibration_Group_B,
                                Source="M11C_Deployment_Transfer_Empirical_Scale",Conditions=condition,
                                Evidence_Cohort=cohort,Calibration_Group_SHA256=choice.Calibration_Group_SHA256,
                                Reason="Stress scale; cross-formulation, source and condition transfer remain unverified."))
    return pd.DataFrame(out)


def comparable(base, objectives):
    rebuilt=ranking(base[["Structure_ID",*objectives]],objectives).set_index("Structure_ID").sort_index()
    original=base.set_index("Structure_ID").sort_index()
    assert rebuilt.Pareto_Layer.equals(original.Pareto_Layer)
    assert rebuilt.Competition_Rank.equals(original.Competition_Rank)
    np.testing.assert_allclose(rebuilt.Mean_Loss_Percentile,original.Mean_Loss_Percentile,atol=2e-12,rtol=0)


def shifts(base, objectives, scale, family, priority_group, scenario):
    if scenario.startswith("UL94_M09"):
        targets={"UL94_V0"}
        favorable=np.array([1 if int(hashlib.sha256(v.encode()).hexdigest()[0],16)%2 else -1
                            for v in base.Structure_ID])
    elif scenario.startswith("Priority"):
        targets=set(objectives)
        favorable=np.where(family.isin(priority_group),-1,1)
        if scenario=="Priority_Optimistic":
            favorable=-favorable
    else:
        targets=set(objectives) if scenario.startswith("Joint") else {scenario.split("_Family")[0]}
        salt="M11E/v2" if "Cone_Tradeoff" in scenario else "M11E/v1"
        favorable=perturbation_signs(family,salt)
    if scenario.endswith("_B"):
        favorable=-favorable
    trial=base[["Structure_ID",*objectives]].copy()
    applied=[]
    missing=[]
    for key, direction in objectives.items():
        if key not in targets:
            continue
        amplitude=scale.loc[key,"Amplitude"]
        if not np.isfinite(amplitude):
            missing.append(key)
            continue
        sign=-1 if direction=="min" else 1
        if "Cone_Tradeoff" in scenario and key=="THR":
            sign=-sign
        shifted=trial[key]+sign*favorable*amplitude
        trial[key]=shifted.clip(0,1) if key=="UL94_V0" else shifted
        applied.append(key)
    return trial,applied,missing


def adverse(frame, keys):
    out=pd.Series(False,index=frame.index)
    for key in keys:
        if key=="LOI":
            out |= ~frame[key].between(0,100)
        elif key=="Tg":
            out |= frame[key]<-273.15
        else:
            out |= frame[key]<0
    return out


def main():
    lock=json.loads(use(LOCK).read_text(encoding="utf-8"))
    rules=json.loads(use(M09/"M09B_Ranking_Rules.json").read_text(encoding="utf-8"))
    use(M09/"m09_rank.py")
    library=table(M09/"M09A_Combined_Candidate_Library.csv").set_index("Structure_ID",verify_integrity=True)
    family=library.Murcko_Scaffold.fillna("").where(library.Murcko_Scaffold.fillna("").ne(""),library.Canonical_SMILES)
    priority=table(PRIORITY)
    shared=set(priority.loc[priority.Top10_At_Both_Fluxes.eq(True),"Structure_ID"])
    assert len(shared)==6
    priority_groups=set(family.loc[list(shared)])
    scales=load_scales()
    result, comparisons, raw_fig = [], [], []
    for scope,objectives in rules["Objective_Sets"].items():
        frozen=table(M09/NAMES[scope])
        assert set(frozen.Scenario_ID)=={SCREEN},frozen.Scenario_ID.unique()
        assert frozen.groupby("Flux_kW_m2").size().to_dict()=={35.:248,50.:248}
        for flux, rows in frozen.groupby("Flux_kW_m2"):
            base=rows.copy().reset_index(drop=True)
            comparable(base,objectives)
            chosen=scales[scales.Flux_kW_m2.eq(flux)].set_index("Task")
            chem=base.Structure_ID.map(family)
            rely=any(pd.isna(chosen.loc[key,"Amplitude"]) for key in objectives)
            for scenario in lock["Scenarios"]:
                if not (scenario.startswith(("Joint","Priority","UL94")) or scenario.split("_Family")[0] in objectives):
                    continue
                trial,applied,missing=shifts(base,objectives,chosen,chem,priority_groups,scenario)
                keys=[k for k in applied if k!="UL94_V0"]
                trial["Induced_Physical_Range_Violation"]=adverse(trial,keys)
                compare_id=f"{scope}|{int(flux)}|{scenario}"
                if not applied:
                    comparisons.append(dict(Comparison=compare_id,Objective_Set=scope,Flux_kW_m2=flux,
                                            Scenario=scenario,Common_Candidates=len(base),Applied_Endpoints="",
                                            Missing_Endpoints="|".join(missing),Stress_Status="Missing_Evidence",
                                            Interpretation="No supported perturbation amplitude; ranking comparison withheld."))
                    continue
                pert=ranking(trial,objectives)
                assert set(pert.Structure_ID)==set(base.Structure_ID)
                diagnostics=compare(base,pert,compare_id,scope,"Identical frozen roster and M09 rule, deterministic stress")
                comparisons.append(diagnostics|dict(Objective_Set=scope,Flux_kW_m2=flux,Scenario=scenario,
                                    Applied_Endpoints="|".join(applied),Missing_Endpoints="|".join(missing),
                                    Stress_Status="Partial_Deterministic_Stress" if missing else "Deterministic_Stress",
                                    Any_Width_Missing_In_Objective_Set=rely,
                                    Induced_Physical_Range_Violations=int(trial.Induced_Physical_Range_Violation.sum()),
                                    Interpretation="Scenario sensitivity only. No probabilities or independent uncertainty estimates."))
                indexed=base.set_index("Structure_ID")
                for row in pert.to_dict("records"):
                    structure=row["Structure_ID"]
                    old=indexed.loc[structure]
                    data=dict(Comparison=compare_id,Objective_Set=scope,Flux_kW_m2=flux,Scenario=scenario,
                              Structure_ID=structure,Frozen_Competition_Rank=old.Competition_Rank,
                              Frozen_Pareto_Layer=old.Pareto_Layer,Stress_Competition_Rank=row["Competition_Rank"],
                              Stress_Pareto_Layer=row["Pareto_Layer"],Stress_Mean_Loss_Percentile=row["Mean_Loss_Percentile"],
                              Frozen_Top10=old.Competition_Rank<=10,Frozen_Top20=old.Competition_Rank<=20,
                              Stress_Top10=row["Competition_Rank"]<=10,Stress_Top20=row["Competition_Rank"]<=20,
                              Dependence_Proxy_SHA256=hashlib.sha256(str(family[structure]).encode()).hexdigest(),
                              Applied_Endpoints="|".join(applied),Unavailable_Endpoints="|".join(missing),
                              Induced_Physical_Range_Violation=row["Induced_Physical_Range_Violation"])
                    for task in objectives:
                        data[f"Frozen_{task}"]=old[task]
                        data[f"Stress_{task}"]=row[task]
                    result.append(data)
            if scope=="Primary-3":
                raw_fig.append(base[["Structure_ID","Scenario_ID","Flux_kW_m2","LOI","PHRR","UL94_V0",
                                     "Pareto_Layer","Competition_Rank","Overall_Use"]].assign(
                                         In_First_Pareto=base.Pareto_Layer.eq(1)))
    names=[save("M11E_Ranking_Uncertainty.csv",result).name,save("M11E_Top_K_Stability.csv",comparisons).name,
           save("M11E_Stress_Amplitudes.csv",scales).name,save("M11E_Fig9_Frozen_Pareto_Source.csv",pd.concat(raw_fig)).name,
           receipt("E").name]
    checkpoint("E",names,Rule_SHA256=sha(LOCK),Frozen_Rank_Changes=0,Scenarios=len(comparisons),
               Candidate_Scenario_Rows=len(result),New_Model_Inference=0)
    print(f"{len(comparisons)} comparisons and {len(result)} candidate stress rows. All six M09 rankings unchanged.")


if __name__=="__main__":
    main()
