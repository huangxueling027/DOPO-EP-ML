"""Correct the research targets and verify the selected historical evidence read-only."""
from dataclasses import asdict
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path.insert(0,str(PARENT))

import hc_sources as h

CORE_REGRESSION={"LOI","PHRR","THR","Tg","TS_MPa"}
BENCHMARK_UL94=.7803
PRIORITIES={
    "LOI":[("Historical","Original","H3"),("J","Original","J1_With"),("Stability","S1_Mask","D")],
    "PHRR":[("Stability","S1_Mask","R2")],
    "THR":[("Stability","S1_Mask","R3")],
    "UL94_V0":[("Targeted","Original","C"),("Targeted","Original","U"),("J","Original","J4_AP"),
               ("Stability","S1_Mask","New_AP")],
    "Tg":[("Stability","S1_Mask","R3"),("Stability","S1_Mask","Integrated"),("J","Original","J3_Residual")],
    "TS_MPa":[("Stability","S3_StableFallback","R1"),("Stability","S3_StableFallback","Mean_Residual_Correction"),
              ("Stability","S3_StableFallback","Shrink_Residual"),("Stability","S3_StableFallback","Baseline_Reference")],
    "FS_MPa":[("Stability","S1_Mask","R3")],
    "Delta_LOI":[("Stability","S1_Mask","C")],
    "Delta_PHRR":[("Stability","S1_Mask","RelativeDelta")],
    "Delta_THR":[("J","Original","J2_Derived"),("Stability","S1_Mask","D")],
}


def research_target(task):
    return BENCHMARK_UL94 if task=="UL94_V0" else .7 if task in CORE_REGRESSION else .5


def correct_gap(source):
    task=source["Task"]
    target=research_target(task)
    row={**source,"Previous_Research_Target":source["Research_Target"],"Research_Target":target,
         "Target_Interpretation":"Pooled Macro-F1 historical benchmark" if task=="UL94_V0"
                                  else "Pooled R2 aspiration",
         "Revision_Reason":"HC03 user approval. Tg and TS_MPa reassigned to core. Define UL94 comparison benchmark."}
    for field,value in source.items():
        if field.endswith("_Pooled") and value!="":
            row[field.removesuffix("_Pooled")+"_Target_Minus_Pooled"]=target-float(value)
    return row


def historical_review(write_csv):
    manifest=PARENT/"HC_Artifacts_SHA256.csv"
    for item in h.records(manifest):
        path=PARENT/item["Path"]
        if not path.resolve().is_relative_to(PARENT) or path.stat().st_size!=int(item["Bytes"]):
            raise ValueError("Unexpected HC01/02 input file")
        h.bind(path,item["SHA256"])
    h.bind(manifest)
    corrected=[correct_gap(r) for r in h.records(PARENT/"HC01_Research_Target_Gap.csv")]
    if {r["Task"] for r in corrected}!=set(h.TASK_N):
        raise ValueError("Research target table must cover all frozen tasks")
    write_csv(HERE/"HC03_Corrected_Research_Target_Gap.csv",corrected)

    intake={r["Historical_Arm_ID"]:r for r in h.records(PARENT/"HC02_Champion_Candidate_Registry.csv")}
    audit={r["Historical_Arm_ID"]:r for r in h.records(PARENT/"HC02_Eligibility_Stability_Check.csv")}
    rank={r["Historical_Arm_ID"]:r for r in h.records(PARENT/"HC01_Task_Performance_Ranking.csv")}
    priority={h.arm_id((stage,task,"Core",protocol,arm)) for task,rows in PRIORITIES.items()
              for stage,protocol,arm in rows}
    assert len(intake)==65 and priority<=audit.keys()
    eligible=intake.keys()|priority
    inv=h.read_csv(PARENT/"HC01_Historical_Model_Inventory.csv")
    inv=inv[inv.Historical_Arm_ID.isin(eligible)]
    found={}
    for key,rows in inv.groupby("Historical_Arm_ID",sort=False):
        # The HC01 inventory preserved exact per-component digest evidence.
        models={}
        for cell in rows.Model_Artifacts_JSON:
            models.update(h.parse(cell,{}))
        found[key]=(rows.Outer_OOF.iloc[0],sorted(models),sorted(rows.Outer_Checkpoint.unique()))
    earlier={r["Path"]:r["SHA256"] for r in h.records(PARENT/"HC_Source_Integrity.csv")}
    result=[]
    for key in sorted(eligible):
        row=audit[key]
        task,stage,arm=row["Task"],row["Stage"],row["Arm"]
        metrics=rank.get(key,{})
        vector="Pooled_Macro_F1" if task==h.CLASS else "Pooled_R2"
        oof,models,checkpoints=found[key]
        h.bind(h.ROOT/oof,earlier[oof])
        checked=[]
        for p in models:
            if p in earlier:
                h.bind(h.ROOT/p,earlier[p]);checked.append(p)
        use=row["Reuse_Status"]
        if arm in {"Mean_Residual_Correction","Shrink_Residual","Baseline_Reference"}:
            disposition="Retain_Low_Complexity_Reference"
        elif task=="Tg" and stage=="Stability" and arm in {"R3","Integrated"} and key in priority:
            disposition="HC03_Numeric_Support_Comparison"
        elif task=="Delta_THR" and stage=="J" and arm=="J2_Derived":
            disposition="HC04_same_registered_D_menu_with_support_protection"
        elif use=="Direct_Reuse_Verified":
            disposition="Reuse_Archived_Exact"
        elif key in priority and task in {"LOI","UL94_V0"}:
            disposition="Retain_Observed_And_Compare_Stable_Related_Protocol"
        else:
            disposition="Retain_Archive_No_New_Fit_In_Scope"
        result.append({**row,"HC02_Registry":key in intake,"User_Priority":key in priority,
                       "Role":intake.get(key,{}).get("Role","Priority_Additional_Reference"),
                       "Disposition":disposition,"Observed_Pooled":metrics.get(vector,""),
                       "Observed_Fold_Mean":metrics.get("Fold_Mean_"+vector[7:],""),
                       "Observed_Fold_SD":metrics.get("Fold_SD_"+vector[7:],""),
                       "Source_OOF":oof,"Source_OOF_SHA256":earlier[oof],
                       "Model_Artifacts":h.json_cell(models),"Model_Hashes_Verified":len(checked),
                       "Source_Checkpoints":h.json_cell(checkpoints),
                       "Validation_Interpretation":"Observed development on the full frozen Group-B data",
                       "Target_Revised_Without_Fit":True})
    write_csv(HERE/"HC03_Compatibility_Resolution.csv",result)
    return result
