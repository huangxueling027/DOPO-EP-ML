"""Build editable ACS tables using frozen values and descriptive recomputations."""
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor


OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
RUNS = ROOT / "revision/05_Revision_Experiments/results"
M10 = RUNS / "V6_M10_Synthesis_Feasibility_and_Final_Scientific_Release"
M11 = RUNS / "V6_M11_Targeted_Reliability_Enhancement"
M09 = RUNS / "V6_Final_Research_Model_Consolidation_and_M09_Design_Screening"
LB = RUNS / "V6_M07_M09_Literature_Benchmark_And_Final_Screening_Preparation/LB08_Additional_Statistical_Evidence"
EDIT = M10 / "Editable_Tables"
FIG = M10 / "Figure_Data"
LIT = M10 / "Publication_Data/Final_literature_scores"
FOLD = M10 / "Publication_Data/Dataset_and_split/V6_Final_Fold_Membership.csv"
DB = M10 / "Publication_Data/Dataset_and_split/data_v6_final_frozen.csv"
DATA = OUT / "08_Figure_Source_Data/Tables"
QC = OUT / "11_Quality_Control"
MAPPING = OUT / "10_Captions_And_Mapping"
MAIN = OUT / "02_Main_Text_Tables"
SI = OUT / "04_SI_Tables"
B = "B_Research_No_Measured"
C = "C_Research_Historical_Matched"
BASE = "All_Legal"
DATA_FILES = []
TABLES = []
RECEIPTS = {}
DISPLAY = dict(LOI="LOI", PHRR="PHRR", THR="THR", UL94_V0="UL94 V-0", Tg="DMA Tg",
               TS_MPa="TS", FS_MPa="FS", Char_yield="CY700",
               Delta_LOI="ΔLOI", Delta_PHRR="ΔPHRR", Delta_THR="ΔTHR", Delta_CY="ΔCY")
UNITS = dict(LOI="vol %", PHRR="kW/m²", THR="MJ/m²", UL94_V0="class", Tg="°C", TS_MPa="MPa",
             FS_MPa="MPa", Char_yield="wt %", Delta_LOI="vol %", Delta_PHRR="kW/m²", Delta_THR="MJ/m²",Delta_CY="wt %")
ORDER = list(DISPLAY)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def rel(path, root=OUT):
    return path.relative_to(root).as_posix()


def source(path, **options):
    record(path)
    return pd.read_csv(path,encoding="utf-8-sig",low_memory=False,**options)


def record(path):
    key=rel(path,ROOT)
    RECEIPTS[key]=dict(Path=key,Bytes=path.stat().st_size,SHA256=sha(path))


def save(path, table):
    path.parent.mkdir(parents=True,exist_ok=True)
    table.to_csv(path,encoding="utf-8-sig",index=False)
    return path


def data(name, frame):
    path=save(DATA/f"{name}.csv",frame)
    DATA_FILES.append(path)
    return path


def freeze(name, path, **opts):
    df=source(path,**opts)
    save_path=data(name,df)
    return df,save_path


def pnum(value, n=3):
    if pd.isna(value):
        return "NA"
    return f"{float(value):.{n}f}".replace("-", "−")


def pload(value):
    if pd.isna(value):
        return "NA"
    return str(int(value))


def order_by_task(df):
    return df.assign(_order=df.Task.map({t:i for i,t in enumerate(ORDER)})).sort_values("_order",kind="stable").drop(columns="_order")


def fields(df, mapping, formats=None):
    x=df[list(mapping)].copy().rename(columns=mapping)
    for key,fn in (formats or {}).items():
        x[key]=x[key].map(fn)
    return x


def text_value(item):
    if item is None or not isinstance(item,(str,list)) and pd.isna(item):
        return "NA"
    if isinstance(item, bool):
        return "Yes" if item else "No"
    return str(item)


def horizontal_border(table):
    props=table._tbl.tblPr
    borders=OxmlElement("w:tblBorders")
    for name in ("top","bottom","insideH","insideV","left","right"):
        val=OxmlElement(f"w:{name}")
        val.set(qn("w:val"),"single" if name in ("top","bottom") else "nil")
        val.set(qn("w:color"),"222222")
        val.set(qn("w:sz"),"8")
        borders.append(val)
    props.append(borders)


def cell_style(cell, value, header=False, numeric=False):
    par=cell.paragraphs[0]
    par.paragraph_format.space_after=Pt(3)
    par.paragraph_format.space_before=Pt(3)
    par.paragraph_format.line_spacing=1.03
    par.alignment=WD_ALIGN_PARAGRAPH.RIGHT if numeric and not header else WD_ALIGN_PARAGRAPH.LEFT
    cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP
    run=par.add_run(text_value(value))
    run.font.name="Times New Roman"
    run.font.size=Pt(9)
    run.bold=header
    run.font.color.rgb=RGBColor.from_string("153B5B" if header else "222222")


def width_weights(frame):
    raw=[]
    for col in frame:
        sample=frame[col].map(text_value)
        extent=max(len(col),float(np.quantile(sample.map(len),.90)) if len(sample) else 1.)
        raw.append(min(max(extent,6),82)**.7)
    weights=np.asarray(raw)
    return weights/weights.sum()


def title(doc,msg,small=False):
    p=doc.add_paragraph()
    p.paragraph_format.keep_with_next=True
    p.paragraph_format.space_after=Pt(7)
    r=p.add_run(msg)
    r.bold=True
    r.font.size=Pt(11 if small else 12)
    r.font.color.rgb=RGBColor.from_string("153B5B")


def make_docx(path, label, title_text, notes, segments, landscape=False):
    doc=Document()
    p=doc.core_properties
    p.title=f"{label}. {title_text}"
    p.author="ACS revision authors"
    p.subject="Editable scientific table using frozen V6 evidence"
    section=doc.sections[0]
    section.page_width=Mm(297 if landscape else 210)
    section.page_height=Mm(210 if landscape else 297)
    width=239 if landscape else 147
    margin=(section.page_width.mm-width)/2
    section.left_margin=section.right_margin=Mm(margin)
    section.top_margin=section.bottom_margin=Mm(20)
    style=doc.styles["Normal"]
    style.font.name="Times New Roman"
    style.font.size=Pt(10)
    style.paragraph_format.space_after=Pt(6)
    style.paragraph_format.line_spacing=1.05
    title(doc,f"{label}. {title_text}")
    validations=[]
    main_widths={"Table 1":[20,9,13,17,27,18,15,15,13],
                 "Table 2":[20,19,19,23,21,23,22], "Table 3":[42,11,11,15,16,16,14,12,10]}
    for subcaption,table_data in segments:
        if subcaption:
            title(doc,subcaption,small=True)
        table=doc.add_table(rows=1,cols=len(table_data.columns))
        table.autofit=False
        table.alignment=WD_TABLE_ALIGNMENT.CENTER
        horizontal_border(table)
        widths=main_widths.get(label,width_weights(table_data)*width)
        assert len(widths)==len(table_data.columns)
        for col,mm in zip(table.columns,widths):
            col.width=Mm(mm)
        table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for cell,heading,mm in zip(table.rows[0].cells,table_data.columns,widths):
            cell.width=Mm(mm)
            cell_style(cell,heading,header=True)
            borders=OxmlElement("w:tcBorders")
            b=OxmlElement("w:bottom")
            b.set(qn("w:val"),"single")
            b.set(qn("w:sz"),"5")
            b.set(qn("w:color"),"222222")
            borders.append(b)
            cell._tc.get_or_add_tcPr().append(borders)
            cell.paragraphs[0].paragraph_format.keep_with_next=True
        preserves=[]
        for row in table_data.itertuples(index=False,name=None):
            tr=table.add_row()
            tr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for cell,value,mm in zip(tr.cells,row,widths):
                cell.width=Mm(mm)
                number=isinstance(value,(int,float)) or bool(re.fullmatch(r"[−-]?\d+(?:\.\d+)?(?: ± \d+(?:\.\d+)?)?",str(value)))
                cell_style(cell,value,numeric=number)
            preserves.append(list(map(text_value,row)))
        validations.append((list(table_data.columns),preserves))
        doc.add_paragraph().paragraph_format.space_after=Pt(2)
    for note in notes:
        doc.add_paragraph(note)
    doc.save(path)
    check=Document(path)
    assert not len(check.inline_shapes)
    assert len(check.tables)==len(validations),path
    count=0
    for table,(header,rows) in zip(check.tables,validations):
        assert [[c.text for c in y.cells] for y in table.rows]==[header]+rows,path
        assert table.rows[0]._tr.xpath("./w:trPr/w:tblHeader")
        count+=len(rows)
    return dict(Path=rel(path),Tables=len(segments),Editable_Data_Rows=count,Width_mm=width,
                Cell_Font="Times New Roman 9.5 pt",Exact_OOXML_Readback="PASS",
                Scientific_Data_Readback="Full editable CSV accompanies presentation table")


QA = []


def publish(label, heading, old, table, segments, paths, notes, archive, placement, limit, landscape=False):
    out=MAIN if label in {"Table 1","Table 2","Table 3"} else SI
    path=out/(re.sub(r"[^\w]+","_",label).strip("_"))
    csv=save(path.with_suffix(".csv"),table)
    docx=path.with_suffix(".document")
    QA.append(make_docx(docx,label,heading,notes,segments,landscape))
    TABLES.append(dict(ID=label,Title=heading,Old_ID=old,CSV=rel(csv),DOCX=rel(docx),
                       Data=" | ".join(rel(p) for p in paths),Code="09_Plotting_Code/build_tables.py",
                       Caption=" ".join(notes),archive_IDs=archive,Placement=placement,Limitations=limit))


def eval_binary(df):
    Y=df.Observed.to_numpy(float)
    proba=df.Probability_Positive.to_numpy(float)
    assert np.isfinite(proba).all() and ((proba>=0)&(proba<=1)).all()
    assert set(Y)=={0,1} and df.Threshold.eq(.5).all()
    flag=proba>=.5
    tn=int(((Y==0)&~flag).sum())
    fp=int(((Y==0)&flag).sum())
    fn=int(((Y==1)&~flag).sum())
    tp=int(((Y==1)&flag).sum())
    ranked=pd.DataFrame(dict(Probability=proba,Actual=Y)).groupby("Probability").Actual.agg(["sum","size"]).sort_index(ascending=False)
    recalls=np.r_[0,ranked["sum"].cumsum()/Y.sum()]
    precisions=np.r_[1,ranked["sum"].cumsum()/ranked["size"].cumsum()]
    return dict(TN=tn,FP=fp,FN=fn,TP=tp,Macro_F1=(2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fp+fn))/2,
                Accuracy=(tp+tn)/len(Y),AP=float(np.sum(np.diff(recalls)*precisions[1:])),
                PR_AUC_Trapezoid=float(np.trapezoid(precisions,recalls)))


def reg_values(df):
    y=df.Observed.to_numpy(float)
    p=df.Prediction.to_numpy(float)
    err=p-y
    tss=np.sum((y-y.mean())**2)
    return dict(R2=1-np.sum(err**2)/tss if tss>0 else np.nan,MAE=np.abs(err).mean(),
                RMSE=np.mean(err**2)**.5,Bias=err.mean())


def summary_external():
    raw=source(LIT/"R03_Final_Research_External_Predictions.csv")
    assert len(raw)==328 and raw[["DOI","Specimen_ID"]].drop_duplicates().shape[0]==38
    assert raw[["DOI","Specimen_ID","Task"]].drop_duplicates().shape[0]==202
    ex=source(M10/"Final_External_Scenario_Performance.csv")
    all_legal=ex[ex.Scenario.eq(B)&ex.Scope.eq(BASE)].set_index("Task")
    output=[]
    for task,df in raw[raw.Scenario.eq(B)].groupby("Task"):
        vals=eval_binary(df) if task=="UL94_V0" else reg_values(df)
        assert all_legal.at[task,"Scored_Predictions"]==len(df)
        for name,value in vals.items():
            np.testing.assert_allclose(value,all_legal.at[task,name],rtol=0,atol=1e-10)
        output.append(dict(Task=task,Scenario=B,Scope=BASE,N=len(df),DOI_Sources=df.DOI.nunique(),
                           Neat=int(df.Neat.sum()),Modified=int((~df.Neat).sum()),**vals,
                           Source=rel(LIT/"R03_Final_Research_External_Predictions.csv",ROOT)))
    checked=pd.DataFrame(output)
    save(QC/"Tables_External_Primary_Recalculation.csv",checked)
    cls=checked[checked.Task.eq("UL94_V0")].iloc[0]
    assert (cls.N,cls.TN,cls.FP,cls.FN,cls.TP)==(37,14,6,7,10)
    assert checked.set_index("Task").at["THR","R2"]<0
    return raw,ex,checked


def main_performance():
    model,path=freeze("Final_12_Model_Performance",M10/"Final_12_Model_Performance.csv")
    model=order_by_task(model)
    assert len(model)==12 and model.Historical_OOF_N.sum()==4186
    f=fields(model,{"Task":"Task","Historical_OOF_N":"n","Historical_Group_B_N":"Group-B",
                    "Historical_OOF_Metric":"Metric","Historical_Pooled_OOF":"Pooled OOF",
                    "Historical_MAE":"MAE","Historical_RMSE":"RMSE"},
             {"Task":DISPLAY.get,"Pooled OOF":pnum,"MAE":pnum,"RMSE":pnum})
    f.insert(4,"Fold mean ± SD", [f"{pnum(x)} ± {pnum(y)}" for x,y in zip(model.Historical_Fold_Mean,model.Historical_Fold_SD)])
    f["Unit"]=[UNITS[x] for x in model.Task]
    f.Metric=f.Metric.replace({"R2":"R²","Macro_F1":"Macro-F1"})
    ul=model[model.Task.eq("UL94_V0")].iloc[0]
    cls_src,clsp=freeze("UL94_class_metrics_M10",M10/"M10E_UL94_Class_Oriented_Metrics.csv")
    hist=cls_src[(cls_src.Evaluation=="Historical_Group_Held_OOF") & (cls_src.Scope=="All")].copy()
    assert len(hist)==2 and hist.ECE_Bins.eq(10).all() and np.allclose(hist.Brier,ul.Brier)
    cl=fields(hist,{"Positive_Class":"Class","Positive_Class_N":"n","Precision":"Precision","Recall":"Recall",
                    "F1":"F1","AP":"AP","PR_AUC_Trapezoidal":"PR-AUC"},
              {v:pnum for v in ("Precision","Recall","F1","AP","PR-AUC")})
    notes=[
        "Pooled OOF combines held-out records across five outer folds. Fold mean ± SD describes variation among the five separately scored folds.",
        "Regression errors use the stated endpoint units. UL94 uses threshold 0.50 on historical calibrated P(V-0). "
        f"The overall accuracy, ROC-AUC and Brier score were {pnum(ul.Accuracy)}, {pnum(ul.ROC_AUC)} and {pnum(ul.Brier)}. "
        f"Ten-bin ECE on frozen P(V-0) was {pnum(hist.ECE.iloc[0])}.",
        "AP uses recall-step weighting. PR-AUC is the trapezoidal integral of the PR curve. See Table S3 for fold and class details."
    ]
    notes.extend(
        f"For {item['Class']} (n = {item['n']}), precision was {item['Precision']}, recall {item['Recall']}, "
        f"F1 {item['F1']}, AP {item['AP']} and trapezoidal PR-AUC {item['PR-AUC']}."
        for item in cl.to_dict("records")
    )
    publish("Table 1","Frozen baseline-inclusive research-model performance","Table 1",model,
            [("",f)],
            [path,clsp],notes,"R1-01 | R2-01 | R3-07","Results and Discussion, internal validation",
            "Group-held estimates depend on the dataset and protocol. Fold SD is descriptive.")


def main_reliability():
    paired,pp=freeze("Paired_diagnostics_all",EDIT/"Table2_Paired_Diagnostic_Results.csv")
    route,rp=freeze("M11_route_replay_all",M11/"M11B_Route_Replay_Performance.csv")
    intervals,ip=freeze("M11_coverage_all",M11/"M11C_PICP_MPIW_Evaluation.csv")
    ys,yp=freeze("M11_permutation_summary",M11/"M11A_YScrambling_P_Values.csv")
    prob,cp=freeze("M11_UL94_probability_reliability",M11/"M11C_UL94_Frozen_Probability_Reliability.csv")
    dummy,dummyp=freeze("Matched_frozen_Dummy_benchmark",M10/"Publication_Data/Benchmark_diagnostics/M05_Dummy_Model_Comparison.csv")
    interval=intervals.query("Material=='Modified' and Conditions=='All_Conditions' and Evidence_Cohort=='Combined_Qualified_Route' and Scope in ['Pooled_Fold_Holdouts','DOI_Source_Clusters']").copy()
    interval["Coverage"]=interval.apply(lambda r:f"{int(r.Covered_N)}/{int(r.With_Interval_N)}" if r.With_Interval_N else "NA",axis=1)
    withheld=route.query("Cohort=='All_Admitted_Modified' and Outer_Fold=='Pooled'")
    rr=fields(withheld,{"Task":"Task","N":"n","Group_B_N":"Groups","Original_R2":"Original R²","R2":"No-baseline R²","MAE":"MAE"},
              {"Task":DISPLAY.get,**{v:pnum for v in ("Original R²","No-baseline R²","MAE")}})
    pw=interval.pivot(index="Task",columns="Scope",values=["Coverage","MPIW_Row"])
    fs=pd.DataFrame({"Task":[DISPLAY[x] for x in pw.index],
                     "Internal covered/n":pw[("Coverage","Pooled_Fold_Holdouts")].values,
                     "Internal MPIW":pw[("MPIW_Row","Pooled_Fold_Holdouts")].map(pnum).values,
                     "Transfer covered/n":pw[("Coverage","DOI_Source_Clusters")].values,
                     "Transfer MPIW":pw[("MPIW_Row","DOI_Source_Clusters")].map(pnum).values})
    effort=paired[(paired.Diagnostic=="Information source") & (paired.Arm_A=="Conditions-only") &
                  (paired.Arm_B=="Combined") & paired.Task.isin(["LOI","PHRR","THR","UL94_V0"])]
    ablation=fields(effort,{"Task":"Task","Primary_Metric":"Metric","Delta_Primary":"Gain",
                           "Delta_Primary_CI95_Lower":"2.5th pct","Delta_Primary_CI95_Upper":"97.5th pct"},
                    {"Task":DISPLAY.get,**{v:pnum for v in ("Gain","2.5th pct","97.5th pct")}})
    diagnostics=fields(ys,{"Task":"Task","Observed_Primary":"Observed","Exploratory_Repeats":"Exploratory n",
                           "Exploratory_Q025":"2.5th pct","Exploratory_Q975":"97.5th pct","Formal_P_Value":"Formal p"},
                       {"Task":DISPLAY.get,**{v:pnum for v in ("Observed","2.5th pct","97.5th pct","Formal p")}})
    cal=prob[((prob.Evaluation=="Frozen_Research_OOF")&(prob.Material=="All")) |
            ((prob.Evaluation=="Frozen_Literature_No_Measured")&prob.Material.isin(["All","Modified"]))]
    cc=fields(cal,{"Evaluation":"Cohort","Material":"Material","N":"n","Brier":"Brier","ECE_10":"ECE (10 bins)"},
              {"Cohort":lambda x:x.replace("Frozen_Research_OOF","Internal OOF").replace("Frozen_Literature_No_Measured","Literature"),
               "Brier":pnum,"ECE (10 bins)":pnum})
    dummy_main=dummy.query("Scope=='Pooled_OOF' and Reference_Type=='Research_Archived_Outers'").copy()
    dummy_core=dummy_main[dummy_main.Task.isin(["LOI","PHRR","THR","UL94_V0"])]
    dummy_view=fields(dummy_core,{"Task":"Task","Model_N":"n","Model_Primary":"Archived OOF",
                                "Dummy_Primary":"Dummy OOF","Gain_Over_Dummy_Primary":"Gain"},
                      {"Task":DISPLAY.get,**{v:pnum for v in ("Archived OOF","Dummy OOF","Gain")}})
    notes=[
        "Paired gains compare combined features with conditions-only features under the same diagnostic learner, task cohort and outer folds. The two percentiles come from frozen Group-B resampling.",
        "No-baseline replay evaluates the same held-out modified records after masking the baseline input. Original and replay scores describe paired predictions on those records.",
        "Coverage is the number within observed interval bounds divided by the number with supported intervals. MPIW is the mean prediction interval width in endpoint units.",
        "The Dummy reference uses the fold-training mean for regression or the archived binary Dummy for UL94 in the same record and outer-fold roster.",
        "Formal p values are unavailable because exchangeability could not be established. UL94 probabilities are frozen, with the same ten-bin ECE definition across rows."
    ]
    numeric=lambda d,x:d.assign(Section=x)
    full=pd.concat([numeric(effort,"Paired information source"),numeric(withheld,"No-baseline replay"),numeric(interval,"Empirical intervals"),
                    numeric(ys,"Label perturbation"),numeric(cal,"Probability reliability"),numeric(dummy_core,"Dummy comparison")],ignore_index=True,sort=False)
    gains=ablation.set_index("Task")
    masked=rr.set_index("Task")
    bounds=fs.set_index("Task")
    compact=[]
    for task in ("LOI","PHRR","THR","DMA Tg","TS","UL94 V-0"):
        gain=gains.loc[task] if task in gains.index else None
        replay=masked.loc[task] if task in masked.index else None
        width=bounds.loc[task] if task in bounds.index else None
        compact.append({"Task":task,
                         "Paired gain [2.5th, 97.5th pct]":f"{gain['Gain']} [{gain['2.5th pct']}, {gain['97.5th pct']}]" if gain is not None else "NA",
                         "R² issued → masked":f"{replay['Original R²']} → {replay['No-baseline R²']}" if replay is not None else "NA",
                         "Held groups PICP and MPIW":f"{width['Internal covered/n']}\n{width['Internal MPIW']}" if width is not None else "NA",
                         "Literature PICP and MPIW":f"{width['Transfer covered/n']}\n{width['Transfer MPIW']}" if width is not None else "NA"})
    diagnostics_line=", ".join(f"{row['Task']} {row['Observed']}" for row in diagnostics.to_dict("records"))
    notes.append("Matched model-minus-Dummy scores appear in Figure S5 and the table data. "
                 f"True-label diagnostic scores were {diagnostics_line}, with pooled R² for regression and Macro-F1 for UL94.")
    cal_line=", ".join(f"{row['Cohort']} {row['Material']} ({row['Brier']}, {row['ECE (10 bins)']})"
                       for row in cc.to_dict("records"))
    notes.append(f"Frozen UL94 Brier and ten-bin ECE pairs were {cal_line}.")
    publish("Table 2","Information-source gains and predictive reliability","Table 2",full,
            [("",pd.DataFrame(compact))],
            [pp,rp,ip,yp,cp,dummyp],notes,"R2-04 | R3-02 | R3-06 | R3-07 | R3-11","Results and Discussion, reliability",
            "Paired gains include weak and negative effects. Replay is an internal diagnostic. Interval transfer remains descriptive.")


def main_candidates():
    ppath=M10/"M10D_Final_Candidate_Evidence_Grades.csv"
    grades=source(ppath)
    sub=grades[grades.Common_Primary_Top10.eq(True)].sort_values("Rank_3_35").copy()
    assert len(sub)==6 and sub.Candidate_ID.is_unique
    subp=data("Six_common_Top10_evidence",sub)
    win=source(EDIT/"Table3_Three_Objective_Common_Top10.csv")
    wp=data("Six_common_Top10_frozen_scores_both_fluxes",win)
    aligned=win.merge(sub[["Structure_ID","Candidate_ID","Candidate_Name","Frozen_Material_Role","Role_Evidence_Grade",
                           "Independent_Synthesis_Feasibility","Unassigned_Stereo","Experiment_Use"]],
                      on=["Structure_ID","Candidate_ID","Candidate_Name"],how="left",validate="many_to_one")
    assert len(aligned)==12 and aligned.Role_Evidence_Grade.notna().all()
    assert aligned.groupby("Candidate_ID").Flux_kW_m2.nunique().eq(2).all()
    scores=fields(aligned.sort_values(["Flux_kW_m2","Competition_Rank"]),{
        "Candidate_ID":"Candidate ID","Flux_kW_m2":"Flux","Competition_Rank":"Rank","LOI":"LOI (%)","PHRR":"PHRR (kW/m²)",
        "UL94_V0":"P(V-0)"},{"Flux":pload,"Rank":pload,"LOI (%)":pnum,"PHRR (kW/m²)":pnum,"P(V-0)":pnum})
    g=fields(sub,{"Candidate_Name":"Candidate","Candidate_ID":"Candidate ID","Independent_Synthesis_Feasibility":"Feasibility",
                  "Role_Evidence_Grade":"Role evidence"},
             {"Role evidence":lambda v:("Potential epoxy reactivity" if v=="Potential_Epoxy_Reactivity" else
                                        "Additive hypothesis supported by structure" if v=="Structure_Compatible_Additive_Hypothesis" else str(v).replace("_"," "))})
    notes=[
        "Both heat-flux scenarios use the frozen 3 wt % formulation. LOI, PHRR and P(V-0) are model predictions.",
        "Ranks belong to the original three-objective Pareto scoring. Table S6 retains the six-objective results, complete rank sensitivity and full identity evidence.",
        "The six structures lack direct experimental confirmation of their exact identities or performances. Material-role flags and unspecified stereochemistry accompany the route assessment."
    ]
    final_rows=[]
    for record in g.to_dict("records"):
        one=scores[scores["Candidate ID"]==record["Candidate ID"]].set_index("Flux")
        def flux_metrics(flux):
            s=one.loc[str(flux)] if str(flux) in one.index else one.loc[flux]
            return f"{s.Rank}\n{s['LOI (%)']} / {s['PHRR (kW/m²)']} / {s['P(V-0)']}"
        final_rows.append({"Candidate and ID":f"{record['Candidate']}\n{record['Candidate ID']}",
                           "35 kW/m²":flux_metrics(35),"50 kW/m²":flux_metrics(50),
                           "Route":record["Feasibility"],"Material role evidence":record["Role evidence"]})
    notes.append("Each flux cell gives the frozen rank on the first line and predicted LOI (vol %), PHRR (kW/m²), and calibrated P(V-0) on the second line.")
    publish("Table 3","Six common Top-10 structures across heat-flux scenarios","Table 3",aligned,
            [("",pd.DataFrame(final_rows))],
            [wp,subp],notes,"R1-05 | R2-02 | R2-03 | R3-12","Results and Discussion, screening and candidate selection",
            "All candidates are exploratory priorities. Full joint domain support was unavailable.")



def database_tables():
    db=source(DB)
    assert len(db)==599 and db.Reference.nunique()==130
    stats,sp=freeze("Dataset_task_support",M10/"Final_Dataset_And_Task_Statistics.csv")
    observed=source(FIG/"FigS3.csv")
    roles,rp=freeze("Role_scaffolds_by_record",LB/"R3_04_Scaffold_Per_Record_Role.csv")
    entropy,ep=freeze("Diversity_Shannon_Simpson",LB/"R3_04_Murcko_Shannon_And_Simpson.csv")
    _,freq=freeze("Diversity_nonempty_scaffold_frequencies",LB/"R3_04_Murcko_Scaffold_Frequencies.csv")
    _,comp=freeze("Two_component_formulation_entropy",LB/"R3_04_Formulation_Component_Share_Entropy.csv")
    main=roles[roles.Role.eq("Main")]
    scaffold=set(main.Murcko.dropna())
    assert scaffold==set(observed.Murcko_Scaffold.dropna()) and len(scaffold)==116
    assert main.Murcko.fillna("").nunique()==117
    assert observed.Canonical_SMILES.nunique()==138 and len(main)==599
    roster=source(M10/"Publication_Data/Research_evaluation/Figure_Research_OOF_Points.csv",
                  usecols=["Task","Record_ID","Frozen_Material_Role"])
    neat=int(roster[roster.Task.eq("LOI")].Frozen_Material_Role.eq("Neat").sum())
    assert neat==131
    ent=entropy.set_index(["Role","Basis"]).loc[("Main","Unique_Canonical_Molecule")]
    assert ent.N_Scaffold_Observations==137
    counts=pd.DataFrame({"Item":["Final master experimental records", "Training literature sources",
                                 "Final Group-B components", "Earlier preparation components",
                                 "Recorded main identity inventory", "Active main identities with a scaffold",
                                 "Distinct nonempty main Murcko scaffolds", "Scaffold-or-empty categories",
                                 "Active main structure unknown", "Main role absent", "Neat EP"],
                         "Value":[len(db),db.Reference.nunique(),121,125,138,137,116,117,3,
                                  main.Structure_Status.eq("Absent").sum(),neat],
                         "Scope":["Frozen dataset","Unique Reference values","Final grouping across all 599 records",
                                  "Prior grouping on 597 records","Recorded canonical SMILES inventory",
                                  "Unique active canonical molecules","Exact nonempty Bemis–Murcko scaffold set",
                                  "Technical count including empty/missing category",
                                  "Unresolved chemical identity","Role-level absence in the frozen active-role audit",
                                  "Final LOI roster covering the master dataset"]})
    cp=data("Structure_and_database_count_reconciliation",counts)
    task=stats[stats.Analysis_Set.eq("Primary_Group_B_Final")].copy()
    task=order_by_task(task)
    f=fields(task,{"Task":"Task","Records":"n","Groups":"Group-B","Min_Outer_Test_Rows":"Min. held n",
                   "Min_Outer_Test_Groups":"Min. held groups"},
             {"Task":DISPLAY.get,"Min. held n":pload,"Min. held groups":pload})
    e=fields(entropy,{"Role":"Role","Basis":"Basis","N_Scaffold_Observations":"n","N_Distinct_Scaffolds":"K",
                      "Shannon_Normalized":"H / ln K","Simpson_Concentration":"D","Gini_Simpson":"1 − D"},
             {"Basis":lambda s:s.replace("Unique_Canonical_Molecule","Unique molecule"),"H / ln K":pnum,"D":pnum,"1 − D":pnum})
    notes=[
        "Shannon entropy is H = −Σ pᵢ ln(pᵢ), using natural logarithms and 0 ln(0) = 0. Scaffold entropy divides by ln(K), where K is the number of distinct nonempty scaffolds. K = 1 gives 0. K = 0 is unavailable. Simpson concentration D = Σ pᵢ². Gini–Simpson diversity = 1 − D.",
        "The record-weighted denominator is the number of records with nonempty scaffolds. The molecule-weighted denominator is the number of unique canonical identities with a nonempty scaffold. Formulation entropy uses the actual two FR mass fractions as pᵢ, with ln(2) reserved for the explicitly normalized two-slot statistic. The archived FR_Share_Entropy column reports the unnormalized form.",
        "The frozen chemical-space data contain 116 nonempty main scaffolds. Counting LB08's empty role-level scaffold category yields 117 categories. The exact historical reason for the separate reported 117 was not established. Active-role absence and unknown structure remain separately flagged. The Neat EP count follows the full frozen LOI roster."
    ]
    full=pd.concat([counts.assign(Section="Dataset and structures"),stats.assign(Section="Task rosters"),
                    entropy.assign(Section="Diversity statistics")],ignore_index=True,sort=False)
    publish("Table S1(A)","Database, task coverage and scaffold diversity","Table S1(A)",full,
            [("Frozen inventory and scope",counts),("Primary evaluation cohorts",f),("Role-resolved scaffold diversity",e)],
            [sp,rp,ep,freq,comp,cp],notes,"R3-04 | R3-05","SI dataset and extraction methods",
            "Raw identity, active-role structure and technical missing-category counts are separately reported.")
    fields_all,fp=freeze("Database_field_availability",EDIT/"TableS1B_Frozen_Field_Availability.csv")
    dictionary,dp=freeze("Submitted_field_dictionary",EDIT/"TableS1B_Submitted_Field_Dictionary_Continuity.csv")
    old=dict(zip(dictionary["Database field"],dictionary.Description))
    fields_all["Submitted_dictionary_description"]=fields_all.Field.map(old)
    fields_all["Nonempty_percent"]=100*fields_all.Nonmissing/fields_all.Total_Records
    assert len(fields_all)==66
    fields_all["Display_definition"]=fields_all.Meaning_or_Scope.combine_first(fields_all.Submitted_dictionary_description)
    s=fields(fields_all,{"Field":"Frozen field","Nonmissing":"Present","Nonempty_percent":"Present (%)",
                         "Display_definition":"Scope or meaning"},{"Present (%)":lambda n:pnum(n,1)})
    notes=["Presence is a raw-field availability count across the 599-row master file. Task eligibility and legally encoded model inputs follow the task and model contracts in Table S2.",
           "Manuscript Methods data-variable references should point to Table S1(B). Dataset counts and structural diversity belong to Table S1(A). Original submitted long field definitions remain in the supplied dictionary CSV."]
    publish("Table S1(B)","Frozen database variables and field availability","Table S1(B)",fields_all,
            [("",s)],[fp,dp],notes,"R3-05","SI description of model input variables and target definitions",
            "Nonmissing fields may remain ineligible or unavailable for a particular route.",landscape=True)


def feature_tables():
    support,sp=freeze("R2_01_historical_outer_support",LB/"R2_01_Historical_Outer_Fold_Support.csv")
    feature,fp=freeze("R2_01_archive_component_columns",LB/"R2_01_Historical_Outer_Fold_Component_Features.csv")
    splits,sp2=freeze("Outer_test_partitions",EDIT/"TableS2_Outer_Test_Split_Summary.csv")
    signed,cp=freeze("Full_signed_model_contract",EDIT/"TableS2_Final_Model_Contract.csv")
    deployed,dp=freeze("R2_01_deployment_component_contract",LB/"R2_01_Final_Deployment_Component_Contract.csv")
    _,md=freeze("R2_01_M04_diagnostic_raw_dimensions",LB/"R2_01_M04_Raw_Dimensions_By_Fold.csv")
    _,mt=freeze("R2_01_M05_diagnostic_feature_support",LB/"R2_01_M05_Diagnostic_Feature_Support.csv")
    evidence=(
        "V6_Historical_Champion_Integration/HC03_HC04/HC04_Outer_Selections.csv",
        "V6_Material_Information_Enhancement/MI02P1_MI03_MI04/MI03_MI04_Selected_Features.csv",
        "V6_PHRR_THR_TS_Focused_Optimization/F04_Outer_Selections.csv",
        "V6_Champion_Component_Integration/CCI_Outer_Selections.csv",
    )
    names=["Task","Outer_Fold","Model_SHA256","Configured_K","Effective_K"]
    frames=[source(RUNS/name,usecols=names) for name in evidence]
    s202=RUNS/"V6_Final_BDE_and_S2_Optimization/S202_Runs"
    specs=[]
    for task in ("FS_MPa","Delta_LOI","Delta_CY"):
        for fold in range(1,6):
            for branch in ("Primary","Fallback"):
                receipt=s202/task/f"outer_{fold}"/f"{branch}.json"
                if not receipt.exists():
                    continue
                record(receipt)
                contents=json.loads(receipt.read_text(encoding="utf-8-sig"))
                assert contents["Fold"]==fold and contents["Task"]==task
                specs.append(dict(Task=task,Outer_Fold=fold,Model_SHA256=contents["New_Model_SHA256"],
                                  Configured_K=contents["Spec"]["K"],Effective_K=None))
    archive=pd.concat([*frames,pd.DataFrame(specs)],ignore_index=True,sort=False).dropna(subset=["Model_SHA256","Configured_K"])
    archive.Outer_Fold=pd.to_numeric(archive.Outer_Fold,errors="coerce")
    def widths(series):
        values={str(int(float(v))) if re.fullmatch(r"\d+(?:\.0+)?",str(v)) else str(v) for v in series.dropna()}
        return " | ".join(sorted(values))
    k=archive.groupby(
        ["Task","Outer_Fold","Model_SHA256"],as_index=False).agg(
        Nominal_K=("Configured_K",widths),Archived_Selection_Effective_K=("Effective_K",widths))
    assert k.Model_SHA256.notna().all()
    support=support.merge(k,on=["Task","Outer_Fold","Model_SHA256"],how="left",validate="many_to_one")
    support["Nominal_K_Trace"]=np.where(support.Nominal_K.notna(),"Exact task, fold and model SHA-256 join","NA — no recoverable matching K record")
    sk=data("Outer_component_nominal_and_effective_width",support)
    assert len(support)>0 and support.Outer_Fold.isin(range(1,6)).all()
    front=order_by_task(support).sort_values(["Task","Outer_Fold","Component"],kind="stable")
    shorten={"Task":"Task","Outer_Fold":"Fold","Component":"Archived component","Nominal_K":"Nominal K",
             "Archived_Selected_Columns":"Selected","Archived_Nonconstant_Observed_Columns":"Observed varying",
             "Record_Count_outer_train":"Train n","Group_B_Count_outer_train":"Train groups"}
    view=fields(front,shorten,{"Task":DISPLAY.get})
    foot=["Archived selected columns count actual received features. Observed varying columns were nonconstant in the archived training input. Configured K refers to the model-selection parameter where the exact archived component hash matched.",
          "Record and group counts describe the task's outer training partition. Component routes can use smaller training subsets. The deployment contract reports signed component fit counts and group counts separately.",
          "The final evaluators are identified by frozen protocol and model SHA-256. Historical archive omissions remain NA. Outer feature lists and fit membership are supplied as separate editable data."]
    publish("Table S2","Model identity, effective features and training support","Table S2",support,
            [("",view)],[sp,fp,sp2,cp,dp,md,mt,sk],foot,"R1-01 | R2-01","SI model contracts and feature selection",
            "Exact SHA-linked nominal K only. Task outer membership and route-specific deployment support are different denominators.",landscape=True)


def detailed_performance():
    v=order_by_task(source(M10/"Final_12_Model_Performance.csv"))
    folds,fp=freeze("Fold_metrics_full",EDIT/"TableS3_Fold_Metrics.csv")
    cls=source(M10/"M10E_UL94_Class_Oriented_Metrics.csv")
    hist=cls[cls.Evaluation.eq("Historical_Group_Held_OOF")]
    qp=data("UL94_historical_class_metrics",hist)
    assert folds.groupby("Task").size().eq(5).all()
    rr=folds[~folds.Task.eq("UL94_V0")].copy()
    reg=fields(rr,{"Task":"Task","Outer_Fold":"Fold","Records":"n","Groups":"Group-B","R2":"R²",
                   "MAE":"MAE","RMSE":"RMSE","Bias":"Bias","Spearman":"Spearman"},
               {"Task":DISPLAY.get,**{v:pnum for v in ("R²","MAE","RMSE","Bias","Spearman")}})
    h=fields(hist,{"Scope":"Scope","Positive_Class":"Class","Positive_Class_N":"Class n","Precision":"Precision",
                   "Recall":"Recall","F1":"F1","Brier":"Brier","ECE":"ECE","ECE_Bins":"Bins","AP":"AP",
                   "PR_AUC_Trapezoidal":"PR-AUC","ROC_AUC":"ROC-AUC"},
             {v:pnum for v in ("Precision","Recall","F1","Brier","ECE","AP","PR-AUC","ROC-AUC")})
    notes=["Regression fold errors are in the endpoint's natural units. Bias is prediction minus observation.",
           "Re-orienting observed labels and probabilities gives identical Brier scores for V-0 and non-V-0. Fixed equal-width ECE is reported for the explicitly named probability, with the bin number stated. Complementary probabilities can change bin membership at fixed edges. A single supported class cannot identify a two-class ranking metric.",
           "The full CSV includes both class-specific and aggregate metrics and all final model identities. AP uses recall-step weighting. PR-AUC uses trapezoidal integration."]
    full=pd.concat([v.assign(Section="Pooled OOF summary and model identity"),
                    folds.assign(Section="Per-fold metrics"),hist.assign(Section="Class-oriented probability metrics")],
                   ignore_index=True,sort=False)
    publish("Table S3","Grouped validation by fold and UL94 class","Table S3",full,
            [("Regression fold detail",reg),("UL94 probabilities and class metrics",h)],
            [fp,qp,DATA/"Final_12_Model_Performance.csv"],notes,"R1-01 | R3-07","SI internal validation results",
            "Fold statistics share grouped experimental sources. Separate identities are retained for historical and final releases.",landscape=True)


def interpretation_tables():
    bde,pp=freeze("BDE_eligibility_and_provenance",EDIT/"TableS4_BDE_Provenance.csv")
    pair,dp=freeze("BDE_paired_scoring",FIG/"FigS7_Paired_Increment.csv")
    count=bde.groupby(["Admission_Status","Raw_Source_Unit"],dropna=False).size().rename("n").reset_index()
    count=count.rename(columns={"Admission_Status":"Status","Raw_Source_Unit":"Original unit"})
    count.Status=count.Status.str.replace("_"," ",regex=False)
    d=pair[pair.Scope.eq("Common_Cohort")].copy()
    px=fields(d,{"Task":"Task","Cohort":"Cohort","N":"n","Groups":"Group-B","Primary_Metric":"Metric",
                 "Delta_Primary":"Gain","Primary_Delta_CI95_Low":"Lower 95%","Primary_Delta_CI95_High":"Upper 95%"},
              {"Task":DISPLAY.get,"Gain":pnum,"Lower 95%":pnum,"Upper 95%":pnum})
    bde_all=pd.concat([bde.assign(Section="BDE provenance and eligibility"),pair.assign(Section="Paired evaluation")],
                      sort=False,ignore_index=True)
    publish("Table S4","BDE provenance and paired incremental evaluation","Table S4",bde_all,
            [("Source and admission inventory",count),("Fixed common-cohort paired evaluation",px)],[pp,dp],
            ["DFT observations and historical model-derived BDE features have distinct eligibility and provenance.",
             "Performance gains and intervals are frozen same-cohort paired statistics. Full 599-row provenance retains excluded and noneligible records."],
            "R2-04","SI BDE and incremental feature evaluation","Eligibility and reported bond categories limit the paired endpoint set.",landscape=True)
    interp,still=freeze("Frozen_interpretation_scope",EDIT/"TableS5_Interpretation_Methods.csv")
    edit,editp=freeze("Frozen_pair_edit_response",FIG/"FigS9.csv")
    method=fields(interp,{"Task":"Task","Method":"Method","Whole_Function_SHAP_Status":"Full-function scope",
                          "N_Complete_Function_Contrasts":"Complete contrasts"},
                  {"Task":DISPLAY.get,"Method":lambda x:str(x).replace("_"," "),
                   "Full-function scope":lambda x:str(x).replace("_"," ")})
    scope=edit.groupby(["Task","Response_Status"],dropna=False).size().rename("n").reset_index()
    scope=fields(scope,{"Task":"Task","Response_Status":"Response status","n":"n"},{"Task":DISPLAY.get})
    full=pd.concat([interp.assign(Section="Interpretation methods"),edit.assign(Section="Paired structural edits")],ignore_index=True,sort=False)
    publish("Table S5","Interpretation methods and paired structure edits","Table S5",full,
            [("Task-specific interpretation scope",method),("Pair-level result inventory",scope)],[still,editp],
            ["Model component contributions, paired edits, and the finite-probe UL94 grouped Shapley evidence have separate identities and scopes.",
             "Prediction responses describe model behavior under fixed inputs. Molecular or causal conclusions require experimental evidence."],
            "R3-12","SI structural interpretation and response to molecular edits","Whole-function attribution is limited by the archived method and route.")



def screening_tables():
    grades,gp=freeze("Candidate_evidence_grades",M10/"M10D_Final_Candidate_Evidence_Grades.csv")
    ranks,fr=freeze("Full_frozen_six_rank_rosters",EDIT/"TableS6_All_Three_Four_Six_Objective_Pareto_Rows.csv")
    _,top=freeze("Frozen_flux_specific_Top20",EDIT/"TableS6_Flux_Specific_Top20_With_Ties.csv")
    _,all_lib=freeze("Candidate_master_and_admission",M10/"Final_Candidate_Design_And_Screening_Summary.csv")
    stress,st=freeze("84_stress_candidate_rank_records",M11/"M11E_Ranking_Uncertainty.csv")
    scenarios,ss=freeze("84_stress_scenario_comparisons",M11/"M11E_Top_K_Stability.csv")
    _,rx=freeze("Synthesis_feasibility_and_evidence",M10/"M10C_Synthesis_Feasibility_Registry.csv")
    _,rl=freeze("Published_literature_role_evidence",M10/"M10B_Direct_And_Indirect_Evidence_Comparison.csv")
    assert len(ranks)==1488 and len(stress)==20832 and len(scenarios)==84
    before=ranks.groupby(["Objectives","Flux_kW_m2"]).agg(
        Candidates=("Structure_ID","nunique"),First_Pareto=("Pareto_Layer",lambda s:s.eq(1).sum()),
        Top10=("Top10_With_Ties","sum"),Top20=("Top20_With_Ties","sum")).reset_index()
    pri=grades[grades.Common_Primary_Top10.eq(True)][["Structure_ID","Candidate_ID"]]
    pres=stress.merge(pri,on="Structure_ID",how="inner",validate="many_to_one")
    assert len(pres)==6*84
    summary=pres.groupby("Candidate_ID",as_index=False).agg(
        N_scenarios=("Comparison","nunique"),Min_Rank=("Stress_Competition_Rank","min"),
        Max_Rank=("Stress_Competition_Rank","max"),Top10_kept=("Stress_Top10","sum"),
        Top20_kept=("Stress_Top20","sum"),First_Pareto=("Stress_Pareto_Layer",lambda s:s.eq(1).sum()))
    audit=data("Six_priorities_stress_retention",summary)
    pr=data("Six_priorities_stress_records",pres)
    full=pd.concat([before.assign(Section="Frozen six scenario counts"),grades.assign(Section="Independent candidate evidence"),
                    summary.assign(Section="84-condition Top-10 retention summary")],sort=False,ignore_index=True)
    publish("Table S6","Virtual screening rosters and deterministic rank sensitivity","Table S6",full,
            [("Frozen primary and sensitivity ranking rosters",before),("Six shared priorities across 84 stress cases",summary)],
            [gp,fr,top,all_lib,st,ss,rx,rl,audit,pr],
            ["The source tables retain all 463 registered structures, original rankings and exclusion roles. The 248 screened structures are computational priorities.",
             "Top-10 and Top-20 counts include ties. The grouped deterministic stresses preserve the original roster and report retention counts across objectives, heat flux and perturbation choices. Counts describe scenario sensitivity."],
            "R1-05 | R2-02 | R2-03 | R3-08 | R3-12","SI screening, role evidence and synthesis feasibility",
            "No experimental success probability or direct candidate validation follows from ranks or retention counts.",landscape=True)


def empirical_cluster_intervals(raw):
    seed=20261212
    draws=2000
    rng=np.random.default_rng(seed)
    result=[]
    base=raw[raw.Scenario.eq(B)&~raw.Task.eq("UL94_V0")]
    for task,values in base.groupby("Task"):
        for role in ("All_Legal","Modified","Neat_EP"):
            df=(values if role=="All_Legal" else values[values.Neat.eq(role=="Neat_EP")]).copy()
            clusters=[part for _,part in df.groupby("DOI",sort=True)]
            m=len(clusters)
            if df.empty:
                continue
            nominal=reg_values(df)
            nominal.pop("R2")
            nominal["Spearman"]=(df.Observed.rank().corr(df.Prediction.rank())
                                 if df.Observed.nunique()>1 and df.Prediction.nunique()>1 else np.nan)
            outcome=dict(Task=task,Scenario=B,Scope=role,N=len(df),DOI_Sources=m,Draws=0,Seed=seed,
                         Status="NA: fewer than 5 observed source clusters",**nominal)
            if m>=5:
                pos=rng.integers(m,size=(draws,m))
                length=np.array([len(d) for d in clusters])
                e=[(d.Prediction-d.Observed).to_numpy(float) for d in clusters]
                n=length[pos].sum(axis=1)
                stat={
                    "Bias":np.array([i.sum() for i in e])[pos].sum(axis=1)/n,
                    "MAE":np.array([np.abs(i).sum() for i in e])[pos].sum(axis=1)/n,
                    "RMSE":(np.array([(i**2).sum() for i in e])[pos].sum(axis=1)/n)**.5,
                }
                for label,array in stat.items():
                    outcome[f"{label}_p025"],outcome[f"{label}_p975"]=np.quantile(array,[.025,.975])
                outcome.update(Draws=draws,Status="Descriptive whole-DOI bootstrap with replacement")
            result.append(outcome)
    return pd.DataFrame(result)


def external_tables(raw,scenarios,checked):
    conditions=scenarios[scenarios.Scope.isin(["All_Legal","Modified","Neat_EP"])].copy()
    conditions["Reported scenario"]=conditions.Scenario.map({
        B:"No measured baseline", C:"Retrospective matched",
        "D_Research_Prospective_Independent_Known":"Prospective comparator",
        "Descriptive_Mixed_Matched_Preferred_Else_Unknown":"Descriptive mixed"})
    assert conditions["Reported scenario"].notna().all()
    all_scope=data("Final_external_all_scopes",scenarios)
    a=data("External_primary_same_sealed_key_recalculation",checked)
    class_data,cp=freeze("External_UL94_class_oriented",M10/"M10E_UL94_Class_Oriented_Metrics.csv")
    _,proto=freeze("Frozen_external_predictions_per_key",LIT/"R03_Final_Research_External_Predictions.csv")
    _,res=freeze("External_residual_Bland_Altman_per_key",LIT/"R03_Residual_And_Bland_Altman_Per_Key.csv")
    _,stats=freeze("External_reliability_strata",FIG/"FigS13_Stratum_Statistics.csv")
    _,mix=freeze("Descriptive_mixed_external_metrics",EDIT/"TableS7_Descriptive_Mixed_Performance.csv")
    _,spe=freeze("External_Spearman_intervals_M10",M10/"M10E_External_Spearman_Source_Intervals.csv")
    _,prior=freeze("Prior_cluster_error_intervals_LB08",LB/"R3_09_Regression_Bias_And_Cluster_Intervals.csv")
    law=empirical_cluster_intervals(raw)
    li=data("External_primary_and_role_error_intervals_whole_DOI",law)
    f=fields(conditions[conditions.Scenario.eq(B)],{"Task":"Task","Scope":"Material cohort","Scored_Predictions":"n",
                     "DOI_Sources":"Sources","R2":"R²","MAE":"MAE","RMSE":"RMSE","Bias":"Bias",
                     "Spearman":"Spearman","Macro_F1":"Macro-F1"},
             {"Task":DISPLAY.get,**{v:pnum for v in ("R²","MAE","RMSE","Bias","Spearman","Macro-F1")}})
    cls=class_data[class_data.Evaluation.eq("Supplementary_External_No_Measured") & class_data.Scope.isin(["All","Modified","Neat_EP"])]
    assert len(cls)==6
    c=fields(cls,{"Scope":"Sample scope","Positive_Class":"Class","Positive_Class_N":"Class n",
                    "Threshold_On_Published_P_V0":"Threshold","Precision":"Precision","Recall":"Recall",
                    "F1":"F1","AP":"AP","PR_AUC_Trapezoidal":"PR-AUC","Brier":"Brier","ECE":"ECE","ECE_Bins":"Bins"},
             {v:pnum for v in ("Precision","Recall","F1","AP","PR-AUC","Brier","ECE")})
    others=conditions[(conditions.Scenario.ne(B)) & (conditions.Scope.eq("All_Legal"))].copy()
    alt=fields(others,{"Task":"Task","Reported scenario":"Scenario","Scored_Predictions":"n","DOI_Sources":"Sources",
                       "R2":"R²","MAE":"MAE","RMSE":"RMSE","Macro_F1":"Macro-F1","Evidence_Gap":"Gap"},
               {"Task":DISPLAY.get,**{v:pnum for v in ("R²","MAE","RMSE","Macro-F1")}})
    # Every cohort is retained in the machine-readable file. Keep archive-facing pages focused.
    alt=alt[(alt.n>0) | (alt.Scenario=="Prospective comparator")]
    notes=["Primary publication evaluation uses B_Research_No_Measured and All_Legal, with Neat EP and modified cohorts displayed as subdivisions of that scenario.",
           "Classification uses P(V-0) ≥ 0.50. AP and trapezoidal PR-AUC describe different integrations. ECE must be read with its bin count and probability orientation.",
           "The supplementary literature cohorts include prior development exposure and source/recipe clustering. Descriptive whole-DOI resampling uses 2,000 draws with at least five reported DOI sources. Fewer clusters give NA intervals. Captured source exposure remains attached to every prediction row.",
           "The complete CSV retains all scenario/condition strata and adverse scores. Primary THR pooled R² is below zero. There is no scored modified-case prospective evidence for an independently preknown comparator or for the 50 kW/m² heat-flux route."]
    large=pd.concat([scenarios.assign(Section="Reported scenario metrics"),class_data.assign(Section="Class-oriented metrics"),
                     law.assign(Section="Whole-source descriptive error intervals")],ignore_index=True,sort=False)
    publish("Table S7","Scenario-specific supplementary literature evaluation","Table S7",large,
            [("No measured baseline, overall and material strata",f),("UL94 class-specific metrics",c),
             ("Other scenarios, overall",alt)],
            [all_scope,a,cp,proto,res,stats,mix,spe,li,prior],notes,
            "R1-03 | R3-07 | R3-09 | R3-10 | R3-11","SI supplementary literature benchmark",
            "Descriptive clustered intervals measure historical sample composition. Prior development contact and sparse conditions limit transfer.",landscape=True)


def additional_tables():
    route=source(M11/"M11B_Route_Replay_Performance.csv")
    interval=source(M11/"M11C_PICP_MPIW_Evaluation.csv")
    adm,ap=freeze("Replay_outer_artifact_feasibility",M11/"M11B_Route_Replay_Feasibility.csv")
    _,rc=freeze("M11_interval_calibration_group_support",M11/"M11C_Interval_Calibration_Registry.csv")
    _,ps=freeze("M11_UL94_decile_probability_bins",M11/"M11C_UL94_Frozen_Probability_Bins.csv")
    _,it=freeze("M11_internal_interval_per_record",M11/"M11C_Internal_Evaluation_Intervals.csv")
    _,et=freeze("M11_external_interval_per_specimen",M11/"M11C_External_Evaluation_Intervals.csv")
    seq=route[route.Outer_Fold.eq("Pooled")]
    rr=fields(seq,{"Task":"Task","Cohort":"Replay cohort","N":"n","Group_B_N":"Group-B",
                    "Original_R2":"Original R²","R2":"Replay R²","MAE":"MAE","RMSE":"RMSE","Bias":"Bias"},
              {"Task":DISPLAY.get,**{v:pnum for v in ("Original R²","Replay R²","MAE","RMSE","Bias")}})
    sub=interval.query("Material=='Modified' and Conditions=='All_Conditions' and Evidence_Cohort=='Combined_Qualified_Route' and Scope in ['Pooled_Fold_Holdouts','DOI_Source_Clusters']").copy()
    s=fields(sub,{"Task":"Task","Scope":"Evaluation","Unit":"Unit","Calibration_Groups":"Cal. groups",
                  "With_Interval_N":"With interval","Covered_N":"Covered","PICP_Row":"PICP",
                  "MPIW_Row":"MPIW","PICP_Equal_Group":"Grouped PICP"},
             {"Task":DISPLAY.get,"Evaluation":lambda x:"Internal held groups" if x=="Pooled_Fold_Holdouts" else "Literature transfer",
              **{v:pnum for v in ("PICP","MPIW","Grouped PICP")}})
    full=pd.concat([route.assign(Section="Route replay"),interval.assign(Section="Empirical coverage")],sort=False,ignore_index=True)
    publish("Table S8","No-baseline replay and empirical interval evaluation","New from M11",full,
            [("Held-out replay and controls",rr),("Modified routes with interval denominators",s)],
            [DATA/"M11_route_replay_all.csv",DATA/"M11_coverage_all.csv",ap,rc,ps,it,et],
            ["Replay reused frozen outer training models and masked only legally unavailable baseline inputs. Fold and Group-B identities are preserved.",
             "PICP is coverage over records with finite supported bounds. MPIW is the mean full width in endpoint units. Lower coverage, wide intervals, and the minimum eight Group-B calibration condition remain visible."],
            "R1-05 | R3-02 | R3-07 | R3-11","SI empirical uncertainty and baseline-route comparison",
            "Same-route replay assesses internal sensitivity. External transfer uses existing literature evidence with prior contact.",landscape=True)
    ad,adp=freeze("M11_AD_all_candidate_prediction_keys",M11/"M11D_Multi_Dimensional_AD_Registry.csv")
    _,d2=freeze("M11_AD_before_and_after_same_route",M11/"M11D_AD_Before_After_Comparison.csv")
    excluded,ex=freeze("M11_excluded_candidates_all_keys",M11/"M11D_Excluded_Candidates.csv")
    counts,cp=freeze("M11_AD_dimension_support_counts",M11/"M11D_Dimensional_Counts_Figure_Data.csv")
    _,sup=freeze("M11_AD_reference_changes",M11/"M11D_Reference_Change_Summary.csv")
    assert ad.Structure_ID.nunique()==248 and excluded.Structure_ID.nunique()==215 and ad[ad.M10_Potential_Epoxy_Reactivity.eq(True)].Structure_ID.nunique()==149
    cc=fields(counts.query("Dimension in ['Same_Role_Morgan','Murcko_Scaffold','Route_And_Independent_Groups']"),
              {"Task":"Task","Heat_Flux_kW_m2":"Flux","Evidence_Cohort":"Evidence","Dimension":"Dimension","In_Domain":"Supported",
               "Domain_Warning":"Warning","Missing_Evidence":"Missing","Out_of_Domain":"Out of domain"},
              {"Task":DISPLAY.get,"Dimension":lambda x:x.replace("_"," "),"Evidence":lambda x:x.replace("_"," ")})
    publish("Table S9","Candidate support by applicability-domain evidence dimension","New from M11",counts,
            [("Structure, scaffold and route support",cc)],[adp,d2,ex,cp,sup],
            ["A support count describes one evidence dimension. The joint support count across the 248 screened candidates is zero.",
             "Missing evidence and out-of-domain findings use different states. F03 reference and decision IDs and all 215 exclusions have their own source records."],
            "R1-05 | R3-08","SI component applicability domains and coverage",
            "A deployment component may satisfy one dimension while remaining unsupported in another.",landscape=True)
    learn,lp=freeze("Group_B_learning_curve_summary",M11/"M11A_Learning_Curve_Evaluation.csv")
    _,lf=freeze("Learning_curve_foldwise",M11/"M11A_Learning_Curve_Foldwise_Summary.csv")
    _,null=freeze("Exploratory_perturbation_distribution",M11/"M11A_YScrambling_Null_Distribution.csv")
    _,hg=freeze("Historical_grouping_sensitivity",LB/"R3_06_Historical_Grouping_Sensitivity.csv")
    latter=learn[learn.Requested_Group_Fraction.eq(1.)]
    l=fields(latter,{"Task":"Task","Actual_Train_Groups_Min":"Min groups","Actual_Train_Groups_Max":"Max groups",
                    "Score_Mean":"Score mean","Score_SD":"Score SD","Last_Step_Signed_Gain":"75→100% gain",
                    "Last_Step_Gain_SD":"Change SD"},
              {"Task":DISPLAY.get,**{v:pnum for v in ("Score mean","Score SD","75→100% gain","Change SD")}})
    pr=source(M11/"M11A_YScrambling_P_Values.csv")
    p=fields(pr,{"Task":"Task","Observed_Primary":"Observed","Exploratory_Mean":"Exploratory mean","Exploratory_SD":"Exploratory SD",
                 "Exploratory_Q025":"2.5th pct","Exploratory_Q975":"97.5th pct","Formal_P_Value":"Formal p",
                 "Holm_Adjusted_P_Value":"Holm p"},
             {"Task":DISPLAY.get,**{v:pnum for v in ("Observed","Exploratory mean","Exploratory SD","2.5th pct","97.5th pct","Formal p","Holm p")}})
    full=pd.concat([learn.assign(Section="Learning curves"),pr.assign(Section="Exploratory perturbations")],sort=False,ignore_index=True)
    publish("Table S10","Learning-curve variation and exploratory label diagnostics","New from M11",full,
            [("Final learning-curve step",l),("Fixed-estimator label perturbations",p)],
            [lp,lf,null,hg,DATA/"M11_permutation_summary.csv"],
            ["Learning-curve SD is an observed repeat/fold summary. The 75% to 100% change uses paired fold means.",
             "Each task has 999 exploratory perturbations. Valid exchangeability was unavailable, so formal and Holm-adjusted p values remain NA."],
            "R3-06","SI learning curves and response to label perturbation","Observed increments do not imply a statistical learning plateau.",landscape=True)


def main():
    for directory in (DATA,QC,MAPPING,MAIN,SI):
        directory.mkdir(parents=True,exist_ok=True)
    raw,scenarios,checked=summary_external()
    main_performance()
    main_reliability()
    main_candidates()
    database_tables()
    feature_tables()
    detailed_performance()
    interpretation_tables()
    screening_tables()
    external_tables(raw,scenarios,checked)
    additional_tables()
    save(MAPPING/"Table_Records.csv",pd.DataFrame(TABLES))
    save(QC/"Tables_Editable_Readback.csv",pd.DataFrame(QA))
    save(QC/"Tables_Input_SHA256.csv",pd.DataFrame(sorted(RECEIPTS.values(),key=lambda row:row["Path"])))
    print(f"Verified {len(TABLES)} paired CSV/DOCX tables, {sum(row['Editable_Data_Rows'] for row in QA)} Word rows, and {len(RECEIPTS)} source receipts.")


if __name__=="__main__":
    main()

