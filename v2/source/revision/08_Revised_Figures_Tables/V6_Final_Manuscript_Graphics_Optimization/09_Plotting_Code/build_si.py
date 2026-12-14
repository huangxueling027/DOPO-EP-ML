"""Rebuild supplementary graphics from signed M10/M11 rows without inference."""
import hashlib
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.text import Text
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image
import pypdfium2 as pdfium
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.metrics import (average_precision_score, auc, confusion_matrix, f1_score,
                             precision_recall_curve, precision_recall_fscore_support, roc_auc_score)

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
RESULTS = ROOT / "revision/05_Revision_Experiments/results"
M10 = RESULTS / "V6_M10_Synthesis_Feasibility_and_Final_Scientific_Release"
M11 = RESULTS / "V6_M11_Targeted_Reliability_Enhancement"
LB = RESULTS / "V6_M07_M09_Literature_Benchmark_And_Final_Screening_Preparation/LB08_Additional_Statistical_Evidence"
D = M10 / "Figure_Data"
P = M10 / "Publication_Data"
EXT = P / "Final_literature_scores/R03_Final_Research_External_Predictions.csv"
NO = "B_Research_No_Measured"
MATCH = "C_Research_Historical_Matched"
FIG = OUT / "03_SI_Figures"
DATA = OUT / "08_Figure_Source_Data/SI"
QC = OUT / "11_Quality_Control"
MAP = OUT / "10_Captions_And_Mapping/SI_Figure_Records.csv"
CODE = "09_Plotting_Code/build_si.py"
WIDTH = 147/25.4
BLUE, TEAL, ORANGE, GRAY, RED = "#27577A","#3B817E","#A46237","#64717F","#A0443C"
FONT = font_manager.findfont("Arial", fallback_to_default=False)
read_paths, links, inventory, quality = set(), {}, [], []
CAPTIONS = {
1: ("Literature inclusion and extraction", "Fig. S1", "2.1, data collection", "R3-04",
    "Literature selection and extraction accounting from the submitted workflow. The original structural inventory contained 138 main structures and 117 scaffolds. The current active-role audit is reported in Fig. S3."),
2: ("Task targets and raw-field completeness", "Fig. S2", "2.1, database composition", "R3-04",
    "Frozen endpoint distributions and selected raw-field missingness. Endpoint counts describe legal group-held modeling records; the raw-field denominator is the 599-record database."),
3: ("Main-structure statistics and scaffold diversity", "Fig. S3", "2.1, chemical diversity", "R3-04",
    "Molecular weight and polar surface area summarize 138 unique parseable recorded main structures. The active, resolved main-role tally contains 137 canonical molecules and 116 nonempty scaffolds. Including a blank category gives 117 categories, the count reported in the historical workflow. Denominators and composition entropy are supplied separately."),
4: ("Feature support and training groups by fold", "Fig. S4", "2.2 and 3.1, Group-B modeling", "R2-01",
    "Past outer fold feature counts by archived component. Selected and observed nonconstant columns are plotted separately. Bars show actual task-level outer training Group-B counts. Raw input and selected sizes for the final signed deployment components are tabulated separately."),
5: ("Dummy and exploratory label perturbations", "Fig. S5, M11F1", "3.1, diagnostic robustness", "R3-06",
    "Paired archived OOF–Dummy contrasts and the 999 exploratory label perturbations per endpoint. Solid lines indicate the unperturbed fixed diagnostic score. Dashed lines bracket the empirical 2.5th and 97.5th percentiles. Formal permutation and Holm-adjusted p values are unavailable given unsupported exchangeability."),
6: ("Group-B learning curves", "Fig. S6, M11F2", "3.1, diagnostic learning curves", "R3-06",
    "Fixed-learner score means versus actual training Group-B counts. Vertical bars show descriptive SD across the preserved fold/subset runs. Horizontal bars show the range of training groups. The printed change is the paired 75% to 100% training fraction step. No plateau inference is implied."),
7: ("Paired BDE contrasts", "Fig. S7", "3.3, information-source diagnostics", "R2-04",
    "Paired BDE versus no-BDE deltas from the restricted diagnostic cohorts. Regression uses pooled R² and classification uses pooled Macro-F1. Intervals are the frozen Group-B bootstrap limits where available."),
8: ("Finite-probe UL-94 grouped Shapley", "Fig. S8", "3.4, interpretation", "R3-02 | R3-12",
    "Grouped Shapley contributions to the calibrated UL-94 V-0 probability of the exact reused function on finite frozen probes. Jitter reveals superimposed values."),
9: ("Frozen paired structure edits", "Fig. S9", "3.4, structure response", "R3-12",
    "Frozen paired changes in predictions (edited minus parent) for qualifying recipes. No recipe denotes a case without a qualified comparison. Effects are conditional model responses."),
10: ("Internal calibration and interval evidence", "Fig. S10", "3.2, empirical reliability", "R3-07 | R3-11",
    "Internal UL-94 reliability from ten equal-width probability bins and Group-B held coverage versus available case counts for the M11 screen-route interval diagnostic. Width in each physical unit, evaluated and covered counts, and earlier F02 empirical interval results are provided."),
11: ("Candidate library and screening", "Fig. S11", "3.6, virtual screen", "R1-05 | R3-12",
    "The frozen 463-structure library advances 248 structures to computational screening. The number of screened structures with complete joint domain or all required empirical interval support remains zero."),
12: ("Modified-only literature evaluation", "Fig. S12", "3.5, stratified external sensitivity", "R3-09 | R3-10",
    "Modified-only external predictions from Scenario B with no measured baseline and retrospective Scenario C where available. In regression panels the diagonal is equality. In UL-94 the dashed horizontal line is the 0.5 threshold. Panel n and metrics refer to Scenario B."),
13: ("Residuals and Bland–Altman agreement", "Fig. S13", "3.5, external residuals", "R3-09",
    "Predicted minus observed residuals for the five core regression endpoints in modified Scenario B cases. Bland–Altman x coordinates are the means of observed and predicted values. Descriptive agreement limits equal mean difference ±1.96 sample SD. All endpoint cases, bias, calibration slopes/intercepts, Spearman coefficients and supported cluster intervals are supplied."),
14: ("Dual-flux ranking sensitivity and priority retention", "Fig. S14, M11F6", "3.6, ranking sensitivity", "R2-03 | R1-05",
    "Frozen cross-flux Top 10, Top 20 and first Pareto-layer overlap for the three, four and six-objective screens. For each of the six original common priorities, bars count Top 10, Top 20 and layer 1 membership and line intervals give the ranges of rank across deterministic stresses. Counts are descriptive scenario tallies."),
16: ("Task and database coverage", "M10 Fig. 2", "2.1, database coverage", "R3-04",
    "Final tasks show their Group-B and record counts separately. The detailed tabulation retains all task strata, split minima and trace links."),
17: ("Group-B fold variability and historical split sensitivity", "M10 Fig. 4", "3.1, evaluation", "R3-06",
    "Frozen Group-B outer-fold means, individual scores and SD. A separate panel shows published-history grouping strategies with their archived five-fold SD. The historical comparisons have protocol and population differences."),
18: ("Frozen applicability-domain diagnostics", "M10 Fig. 8", "3.5 and 3.6, applicability domain", "R3-08",
    "Original frozen applicability-domain decisions on literature and M09 candidate prediction rows. Cone endpoints can contribute separately at both heat fluxes. The signed route/component reference contracts are supplied alongside the figure."),
19: ("No-measured-baseline OOF replay", "M11F3", "3.2 and 3.5, baseline dependence", "R3-11",
    "Held Group-B replay uses the unchanged outer estimators with the signed masked-baseline route. The original frozen OOF predictions and replay provenance are available for matched comparison."),
20: ("M11 coverage and empirical widths", "M11F4", "3.2 and 3.5, empirical intervals", "R3-07 | R3-11",
    "Empirical group-equal widths and row coverage for modified no-measured-baseline predictions. Internal calibrator and evaluation groups are separated within each outer fold. Literature transfer uses pooled widths. MPIW is in each endpoint unit."),
21: ("M11 joint applicability-domain evidence", "M11F5", "3.6, joint domain", "R3-08 | R1-05",
    "Counts per dimension are shown in the order Supported / Warning / Out of Domain / Missing Evidence. Frozen dimensional review and masked-route support overlays are separate. Zero of 248 screened candidates meet the complete joint gate."),
22: ("Deterministic rank and Pareto pressure tests", "M11F6", "3.6, ranking stress", "R2-03 | R1-05",
    "Scenario Jaccard overlap with the unchanged frozen rank sets. The full 84-scenario data include Spearman rank agreement and actual memberships. These stresses describe sensitivity to predeclared perturbations."),
23: ("UL-94 external probability reliability", "M11F8 plus R03", "3.5, external classification", "R3-07 | R3-10",
    "Frozen Scenario B probabilities against observed V-0 frequency for the overall and modified-only cohorts. Equal-width five-bin and ten-bin ECE are labeled separately. Circle area reflects bin size. Given p for V-0, using 1−p for non-V-0 yields the same Brier score."),
24: ("Overall THR literature evaluation", "New", "3.5, companion to Fig. 5", "R3-09",
    "Scenario B inclusive external THR observations and frozen predictions. Modified epoxy and Neat EP are identified separately. The diagonal is equality. Residuals are prediction minus observation."),
25: ("Overall auxiliary property literature evaluation", "New", "3.5, supplementary endpoints", "R3-09",
    "Scenario B inclusive external DMA Tg, TS, FS and CY700 observations and frozen predictions. Metrics remain descriptive given small source counts and development contact. The diagonal is equality."),
26: ("Delta endpoint literature evaluation", "New", "3.5, supplementary endpoints", "R3-09",
    "Scenario B Delta endpoint observations and frozen predictions. Delta labels remain measured modified-minus-Neat contrasts, while the Scenario B runtime has no supplied measured baseline. The diagonal is equality."),
27: ("Retrospective matched-baseline literature evaluation", "New", "3.5, baseline sensitivity", "R3-09 | R3-11",
    "Scenario C retrospective same-source matches are summarized separately from Scenario B. Regression R², UL-94 Macro-F1 and availability are presented across all tasks. Each panel’s cohort size is stated. Mixed descriptive statistics and all signed route receipts are supplied.")
}

plt.rcParams.update({"font.family":"Arial", "mathtext.fontset":"custom", "mathtext.rm":"Arial",
                     "mathtext.it":"Arial:italic", "mathtext.bf":"Arial:bold",
                     "font.size":8, "axes.labelsize":10, "axes.titlesize":9,
                     "legend.fontsize":8, "axes.spines.right":False,
                     "axes.spines.top":False,"pdf.fonttype":42,"savefig.facecolor":"white"})

sys.path.insert(0, str(M10))
import m10e_figures as old_fig
import m10e_tables as old_data
sys.path.insert(0, str(M11))
import m11f_figures as recent_fig
plt.rcParams.update({"font.size":8,"axes.labelsize":10,"axes.titlesize":9,"xtick.labelsize":8,
                     "ytick.labelsize":8,"legend.fontsize":8})

TASK = old_data.TASK_NAMES.copy()
TASK["Char_yield"] = "CY700"
TASK["Delta_CY"] = "ΔCY700"
UNIT = old_data.UNITS
CORE = old_data.CORE


def rel(path, root=ROOT):
    return path.relative_to(root).as_posix()


def read(path):
    path = Path(path)
    read_paths.add(path)
    return pd.read_csv(path,low_memory=False)


def save(number, frame, suffix="", source=None):
    path = DATA / f"Figure_S{number}{suffix}.csv"
    if source:
        frame = frame.assign(Frozen_Source=rel(Path(source)))
    frame.to_csv(path,index=False,encoding="utf-8-sig")
    links.setdefault(number, []).append(rel(path, OUT))
    return frame


def pull(number, source, suffix=""):
    return save(number, read(source), suffix, source)


def grid(rows, cols, height):
    fig, ax = plt.subplots(rows,cols,figsize=(WIDTH,height),squeeze=False,layout="constrained")
    return fig, ax.ravel()


def label(ax, text):
    ax.set_title(text,loc="left",fontweight="semibold")
    ax.grid(axis="y",alpha=.16)
    ax.set_axisbelow(True)


def parity(ax, cohort):
    lo = min(cohort.Observed.min(),cohort.Prediction.min())
    hi = max(cohort.Observed.max(),cohort.Prediction.max())
    margin = (hi-lo)*.04 if hi>lo else max(abs(hi)*.05,1e-3)
    ax.plot([lo-margin,hi+margin],[lo-margin,hi+margin],color=GRAY,lw=.8,ls="--")
    ax.set(xlim=(lo-margin,hi+margin),ylim=(lo-margin,hi+margin))
    ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(4))


def figure(number, fig, limit=""):
    raw_width, raw_height = fig.get_size_inches()
    if abs(raw_width-WIDTH)>.01:
        fig.set_size_inches(WIDTH,raw_height*max(.91,WIDTH/raw_width))
    titled=[]
    for ax in fig.axes:
        if ax.get_label() != "<colorbar>":
            titles=[t for t in (ax._left_title,ax.title,ax._right_title) if t.get_text()]
            if titles:
                titled.append(titles[0])
    if len(titled)>1:
        for index,item in enumerate(titled):
            name=re.sub(r"^\(?[a-z](?:\)|\s{2,})\s*","",item.get_text())
            item.set_text(f"({chr(97+index)}) {name}")
    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(10)
        ax.yaxis.label.set_fontsize(10)
        ax.xaxis.get_offset_text().set_fontsize(8)
        ax.yaxis.get_offset_text().set_fontsize(8)
        ax.tick_params(axis="both",labelsize=8)
        ax.title.set_fontsize(9)
        ax._left_title.set_fontsize(9)
        ax._right_title.set_fontsize(9)
        legend=ax.get_legend()
        if legend is not None:
            for entry in legend.get_texts():
                entry.set_fontsize(8)
            legend.get_title().set_fontsize(8)
    for item in fig.findobj(Text):
        item.set_fontfamily("Arial")
        item.set_fontsize(max(item.get_fontsize(),8))
    fig.canvas.draw()
    bounds = fig.bbox.expanded(1.005,1.005)
    outside=[]
    unused_ticks=set()
    for ax in fig.axes:
        for axis, limits in ((ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())):
            lo,hi=sorted(limits)
            for tick in [*axis.get_major_ticks(),*axis.get_minor_ticks()]:
                if not lo-1e-8<=tick.get_loc()<=hi+1e-8:
                    unused_ticks.update([tick.label1,tick.label2])
    for item in fig.findobj(Text):
        if item in unused_ticks or not item.get_visible() or not item.get_text().strip():
            continue
        box=item.get_window_extent()
        if not (bounds.contains(box.x0,box.y0) and bounds.contains(box.x1,box.y1)):
            outside.append(item.get_text())
    image = FIG / f"Figure_S{number}.png"
    pdf = FIG / f"Figure_S{number}.pdf"
    fig.savefig(pdf,metadata={"Title":f"Figure S{number}","CreationDate":None,"ModDate":None})
    fig.savefig(image,dpi=600)
    plt.close(fig)
    with Image.open(image) as raster:
        assert raster.mode=="RGBA"
        raster.verify()
    with pdfium.PdfDocument(pdf) as doc:
        assert len(doc)==1
        page=doc[0]
        assert abs(page.get_width()*25.4/72-147)<.03
        assert page.get_textpage().count_chars()>20
        embedded=[obj for obj in page.get_objects() if obj.type==3]
        assert not embedded, pdf
    quality.append(dict(ID=f"Figure S{number}",Arial_Font=str(FONT),Width_mm=147,
                        Axis_Title_pt=10,Minimum_Plot_Text_pt=8,PNG_dpi=600,PDF="Vector",
                        Text_Outside_Bounds=" | ".join(outside),Limitations=limit))
    title,old,placement,ids,caption=CAPTIONS[number]
    inventory.append(dict(ID=f"Figure S{number}",Title=title,Old_ID=old,
                          PDF=rel(pdf,OUT),PNG=rel(image,OUT),Data=" | ".join(links[number]),
                          Code=CODE,Caption=caption,archive_IDs=ids,Placement=placement,
                          Limitations=limit))
    print(f"Figure S{number}: {len(links[number])} data files, {len(outside)} text bounds flags",flush=True)


def extraction():
    counts=pull(1,D/"FigS1.csv","_Original_Counts").set_index("Submitted_Workflow_Count").Value
    stages=[f"Literature sources included · {counts['Included references']}",
            "Extract reported formulation, processing and test records",
            f"Standardized experimental records · {counts['Standardized experimental records']}",
            f"Original inventory · {counts['Main flame retardants']} main structures, {counts['Main molecular scaffolds']} scaffolds"]
    save(1,pd.DataFrame({"Stage":range(1,5),"Label":stages}),"_Reconstructed_Stages")
    fig,axs=grid(1,1,2.7)
    ax=axs[0]
    ax.axis("off")
    for i,stage in enumerate(stages):
        y=.88-i*.245
        ax.text(.5,y,stage,ha="center",va="center",transform=ax.transAxes,color=BLUE,fontsize=9)
        if i<len(stages)-1:
            ax.annotate("",(.5,y-.169),(.5,y-.076),xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->",color=GRAY,lw=1.1))
    figure(1,fig,"Vector redraw of the original extraction counts; currently active roles are reported in S3.")


def data_distributions():
    targets=pull(2,D/"FigS2_Targets.csv","_Targets")
    fullness=pull(2,D/"FigS2_Completeness.csv","_Completeness")
    fig,axs=grid(5,3,9.2)
    for ax,(task,g) in zip(axs,targets.groupby("Task",sort=False)):
        if task=="UL94_V0":
            ax.bar(["non-V-0","V-0"],[g.Target.eq(0).sum(),g.Target.eq(1).sum()],color=BLUE)
        else:
            ax.hist(g.Target,bins=15,color=BLUE)
            ax.set_xlabel(UNIT[task])
        ax.xaxis.set_major_locator(ticker.MaxNLocator(3)) if task!="UL94_V0" else None
        ax.yaxis.set_major_locator(ticker.MaxNLocator(3))
        label(ax,f"{TASK[task]} · n={len(g)}")
    x=fullness.set_index("Raw_Field")
    for ax,fields,names in zip(axs[12:14],
            [["SMILES_co","SMILES_Curing_Agent","Cure_Temp_Max"],["Cone_Thickness_mm","LOI_Thickness_mm","UL94_Thickness_mm"]],
            [["Co-FR structure","Curing structure","Cure temp."],["Cone thickness","LOI thickness","UL-94 thickness"]]):
        p=x.loc[fields]
        values=100*(1-p.Nonmissing/p.Total_Records)
        ax.barh(range(3),values,color=TEAL)
        ax.set(xlim=(0,100),xlabel="Missing (%)",yticks=range(3),yticklabels=names)
    label(axs[12],"Formulation fields")
    label(axs[13],"Test fields")
    axs[14].axis("off")
    fig.supylabel("Modeling records per target bin")
    figure(2,fig)


def diversity():
    raw=pull(3,D/"FigS3.csv","_Recorded")
    chemistry=raw[raw.Canonical_SMILES.notna()].drop_duplicates("Canonical_SMILES")
    pull(3,LB/"R3_04_Murcko_Shannon_And_Simpson.csv","_Metrics")
    ro=pull(3,LB/"R3_04_Scaffold_Per_Record_Role.csv","_Active_Roles")
    pull(3,LB/"R3_04_Formulation_Component_Share_Entropy.csv","_Composition_Entropy")
    active=ro[(ro.Role=="Main") & (ro.Structure_Status=="Nonempty_Murcko")]
    counts=active.drop_duplicates("Molecular_SHA256").Murcko.value_counts().head(10).rename("Count").reset_index()
    counts["Label"]=[f"B{i}" for i in range(1,len(counts)+1)]
    save(3,counts,"_Plotted_Scaffolds")
    active_all=ro[ro.Role=="Main"]
    compare=pd.DataFrame([
         dict(Scope="Recorded main structures",Unique=len(chemistry),Scaffolds=chemistry.Murcko_Scaffold.nunique(),
              Blank_Inclusive_Scaffold_Categories=raw.Murcko_Scaffold.nunique(dropna=False)),
         dict(Scope="Active resolved main roles",Unique=active.Molecular_SHA256.nunique(),Scaffolds=active.Murcko.nunique(),
              Blank_Inclusive_Scaffold_Categories=active_all.Murcko.nunique(dropna=False),
              Blank_Label_Population="All 599 main-role slots, including absent or unresolved")])
    save(3,compare,"_Scope_Reconciliation")
    assert list(compare.Unique)==[138,137] and list(compare.Scaffolds)==[116,116]
    assert active_all.Murcko.nunique(dropna=False)==117
    compare["Historical_Workflow_Scaffold_Categories"]=117
    fig,axs=grid(2,1,5.65)
    axs[0].scatter(chemistry.MolWt,chemistry.TPSA,s=11,c=BLUE,alpha=.65)
    axs[0].set(xlabel="Molecular weight (g/mol)",ylabel="Polar surface area (Å²)")
    label(axs[0],"a   Recorded main structures")
    axs[1].bar(counts.Label,counts.Count,color=TEAL)
    axs[1].set(ylabel="Unique active main structures",xlabel="Frequent active Murcko scaffolds")
    label(axs[1],"b   Active main-role inventory")
    figure(3,fig,"Shannon H=−Σ pᵢ ln(pᵢ); normalized H/ln(K) for K observed nonempty scaffolds, K=1 gives 0. Simpson concentration is Σ pᵢ² and Gini–Simpson is 1−Σ pᵢ². FR-share entropy is a distinct two-component formulation measure.")


def features():
    raw=pull(4,LB/"R2_01_Historical_Outer_Fold_Support.csv","_Archived_Fold_Features_And_Groups")
    pull(4,LB/"R2_01_Final_Deployment_Component_Contract.csv","_Final_Deployment_Raw_And_Selected")
    pull(4,LB/"R2_01_M04_Raw_Dimensions_By_Fold.csv","_M04_Nominal_And_Effective_Diagnostic")
    fig,axs=grid(4,3,8.4)
    for ax,task in zip(axs,TASK):
        g=raw[raw.Task.eq(task)]
        n=g.groupby("Outer_Fold").Group_B_Count_outer_train.first()
        ax.bar(n.index,n,color="#D1DFE5",width=.62,label="Training groups")
        ax.scatter(g.Outer_Fold-.09,g.Archived_Selected_Columns,color=BLUE,s=13,label="Selected")
        ax.scatter(g.Outer_Fold+.09,g.Archived_Nonconstant_Observed_Columns,color=ORANGE,s=14,marker="x",
                   label="Observed nonconstant")
        ax.set(xlabel="Outer fold",xticks=[1,2,3,4,5])
        label(ax,TASK[task])
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=3,frameon=False)
    figure(4,fig,"Nominal historical selector K is not uniformly documented for routed compound models. The tables distinguish observed archived selected features, selected nonconstant features, and the exact ordered raw and selected lists of final deployment components.")


def perturbations():
    observed=pull(5,M11/"M11A_YScrambling_P_Values.csv","_Formal_Status")
    records=pull(5,M11/"M11A_YScrambling_Null_Distribution.csv","_Replicates")
    dummy=pull(5,D/"FigS5_Dummy.csv","_Dummy")
    part=dummy.loc[dummy.Scope.eq("Pooled_OOF") & dummy.Reference_Type.eq("Research_Archived_Outers") &
                   dummy.Task.isin(CORE)].drop_duplicates("Task")
    fig,axs=grid(3,2,7.4)
    axs[0].barh(part.Task.map(TASK),part.Gain_Over_Dummy_Primary,color=BLUE)
    axs[0].axvline(0,lw=.8,c=GRAY)
    axs[0].set_xlabel("Archived score minus Dummy")
    label(axs[0],"a   Paired Dummy contrasts")
    axs[1].axis("off")
    axs[1].text(.05,.65,"999 exploratory label\nperturbations per task\n\nFormal p and Holm p\nNA for all four tasks",
                transform=axs[1].transAxes,va="center",fontsize=9)
    for i,(ax,row) in enumerate(zip(axs[2:],observed.itertuples(index=False)),start=1):
        g=records[(records.Task==row.Task)&~records.Kind.eq("Observed_Fixed_Model")]
        assert len(g)==999 and not np.isfinite(row.Formal_P_Value)
        ax.hist(g.Pooled_Primary,bins=22,color="#A6C2D2",edgecolor="white")
        ax.axvline(row.Observed_Primary,c=ORANGE,lw=1.2)
        ax.axvline(row.Exploratory_Q025,c=GRAY,ls="--",lw=.8)
        ax.axvline(row.Exploratory_Q975,c=GRAY,ls="--",lw=.8)
        ax.set(xlabel="Pooled Macro-F1" if row.Task=="UL94_V0" else "Pooled R²",ylabel="Replicates")
        label(ax,f"{chr(97+i)}   {TASK[row.Task]}, observed {row.Observed_Primary:.3f}")
    figure(5,fig)


def learning():
    curve=pull(6,M11/"M11A_Learning_Curve_Evaluation.csv","_Group_Counts_And_Gains")
    pull(6,M11/"M11A_Learning_Curve_Foldwise_Summary.csv","_Fold_Runs")
    fig,axs=grid(3,3,6.4)
    for ax,(task,g) in zip(axs,curve.groupby("Task",sort=False)):
        p=g.sort_values("Requested_Group_Fraction")
        x=p.Actual_Train_Groups_Mean
        ax.errorbar(x,p.Score_Mean,yerr=p.Score_SD,xerr=[x-p.Actual_Train_Groups_Min,p.Actual_Train_Groups_Max-x],
                    fmt="o-",c=BLUE,lw=.85,capsize=2,ms=3)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(3))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(4))
        ax.set(xlabel="Training groups",ylabel="Macro-F1" if task=="UL94_V0" else "R²")
        gain=p.Last_Step_Signed_Gain.dropna()
        label(ax,f"{TASK[task]}\n75→100% {gain.iloc[-1]:+.3f}" if len(gain) else TASK[task])
    for axis in axs[curve.Task.nunique():]:
        axis.axis("off")
    figure(6,fig)


def bde():
    raw=pull(7,D/"FigS7_Paired_Increment.csv","_Contrasts")
    pull(7,D/"FigS7_Source_Provenance.csv","_BDE_Provenance")
    fig,axs=grid(2,1,6.3)
    for ax, metric, title in zip(axs,["R2","Macro_F1"],["a   Regression diagnostic","b   Classification diagnostic"]):
        s=raw.loc[raw.Primary_Metric.str.replace("-","_",regex=False).eq(metric)&raw.Scope.eq("Common_Cohort")]
        ax.scatter(s.Delta_Primary,range(len(s)),c=BLUE,s=15,zorder=3)
        for i,row in enumerate(s.itertuples(index=False)):
            if np.isfinite(row.Primary_Delta_CI95_Low) and np.isfinite(row.Primary_Delta_CI95_High):
                ax.hlines(i,row.Primary_Delta_CI95_Low,row.Primary_Delta_CI95_High,color=GRAY,lw=1)
        ax.axvline(0,c=GRAY,lw=.8,ls="--")
        ax.set(yticks=range(len(s)),yticklabels=s.Task.map(TASK)+" / "+s.Cohort.str.replace("_"," "),xlabel="Δ R²" if metric=="R2" else "Δ Macro-F1")
        label(ax,title)
    figure(7,fig)


def original_explanations():
    def output(key, fig):
        number={"FigS8":8,"FigS9":9}.get(key)
        if number is None:
            plt.close(fig)
            return
        if number==9:
            fig.set_size_inches(WIDTH,5.1)
        figure(number,fig)
    def data(key, frame, suffix=""):
        number={"FigS8":8,"FigS9":9}.get(key)
        if number:
            src=(old_data.F/"F04_Final_Model_SHAP_And_Contribution_Evidence.csv" if number==8
                 else old_data.F/"F05_Final_Structure_Edit_Response.csv")
            save(number,frame,suffix,src)
    old_fig.output=output
    old_fig.data=data
    old_fig.explain()
    read_paths.update(old_data.READS)


def internal_reliability():
    probs=pull(10,M11/"M11C_UL94_Frozen_Probability_Bins.csv","_Bins")
    stats=pull(10,M11/"M11C_PICP_MPIW_Evaluation.csv","_Coverage_By_Condition")
    pull(10,D/"FigS10_Interval_Methods.csv","_Inherited_F02")
    fig,axs=grid(2,2,5.2)
    reliability_axes(axs[0],probs[(probs.Evaluation=="Frozen_Research_OOF")&(probs.Material=="All")],
                     "a   Internal UL-94, n=580")
    select=stats[(stats.Conditions=="All_Conditions") & (stats.Material=="Modified") &
                 (stats.Evidence_Cohort=="Combined_Qualified_Route") &
                 (stats.Scope=="Pooled_Fold_Holdouts")]
    p=select.sort_values("Task")
    axs[1].bar(p.Task.map(TASK),p.Evaluation_N,color="#D1DFE5",label="Eligible")
    axs[1].bar(p.Task.map(TASK),p.With_Interval_N,color=BLUE,label="With interval")
    axs[1].tick_params(axis="x",rotation=35)
    axs[1].set_ylabel("Records")
    axs[1].legend(frameon=False)
    label(axs[1],"b   Held interval availability")
    axs[2].scatter(p.Task.map(TASK),p.PICP_Row,c=BLUE)
    axs[2].axhline(.9,ls=":",lw=.9,color=GRAY)
    axs[2].set(ylim=(0,1.04),ylabel="PICP")
    axs[2].tick_params(axis="x",rotation=35)
    label(axs[2],"c   Held Group-B coverage")
    axs[3].axis("off")
    axs[3].text(.05,.7,"Ten equal-width bins\n90th percentile absolute error\nMinimum eight calibration groups",
                transform=axs[3].transAxes,va="center")
    figure(10,fig)


def candidate_funnel():
    funnel=pull(11,D/"FigS11_Funnel.csv","_Funnel")
    sources=pull(11,D/"FigS11_Source_Class.csv","_Source_Class")
    pull(11,D/"FigS11_Six_Screening_Contract_Counts.csv","_Contracts")
    fig,axs=grid(2,1,4.5)
    names=sources.Source_Class.map(old_fig.SOURCE_CLASS).fillna(sources.Source_Class)
    axs[0].barh(names,sources.Screened,color=TEAL,label="Screened")
    axs[0].barh(names,sources.Excluded,left=sources.Screened,color="#D1DFE5",label="Excluded")
    axs[0].legend(frameon=False)
    axs[0].set_xlabel("Unique structures")
    label(axs[0],"a   Registration and admission")
    axs[1].barh(funnel.Gate,funnel.Unique_Structures,color=BLUE)
    for i,n in enumerate(funnel.Unique_Structures):
        axs[1].text(n+8,i,str(n),va="center")
    axs[1].set(xlabel="Unique structures",xlim=(0,530))
    axs[1].invert_yaxis()
    label(axs[1],"b   Evidence after admission")
    figure(11,fig)


def external_metrics(points):
    rows=[]
    for (scene,task), g in points.groupby(["Scenario","Task"]):
        for scope,p in [("All legal",g),*list(g.groupby("Role"))]:
            truth=p.Observed.to_numpy()
            pred=p.Prediction.to_numpy()
            n=len(p)
            row={"Scenario":scene,"Task":task,"Scope":scope,"N":n,"Sources":p.DOI.nunique()}
            if task!="UL94_V0":
                row.update(R2=r2_score(truth,pred) if n>=2 and len(set(truth))>1 else np.nan,
                           MAE=mean_absolute_error(truth,pred),
                           RMSE=mean_squared_error(truth,pred)**.5,Bias=np.mean(pred-truth),
                           Spearman=p.Observed.corr(p.Prediction,method="spearman")
                           if n>=3 and p.Observed.nunique()>1 and p.Prediction.nunique()>1 else np.nan)
            else:
                prob=p.Probability_Positive.to_numpy()
                assert np.all(np.isfinite(prob)) and np.all(p.Threshold==.5)
                calculated=(prob>=.5).astype(int)
                np.testing.assert_array_equal(pred,calculated)
                tn,fp,fn,tp=confusion_matrix(truth,calculated,labels=[0,1]).ravel()
                pr,rc,fs,_=precision_recall_fscore_support(truth,calculated,labels=[0,1],zero_division=np.nan)
                row.update(TN=tn,FP=fp,FN=fn,TP=tp,Positive=int(truth.sum()),Negative=int(n-truth.sum()),
                           Threshold=.5,Accuracy=np.mean(truth==calculated),
                           Macro_F1=f1_score(truth,calculated,average="macro",labels=[0,1],zero_division=0)
                           if len(set(truth))==2 else np.nan,
                           Precision_NonV0=pr[0],Precision_V0=pr[1],Recall_NonV0=rc[0],Recall_V0=rc[1],F1_NonV0=fs[0],F1_V0=fs[1],
                           Brier=np.mean((prob-truth)**2), Brier_NonV0=np.mean(((1-prob)-(1-truth))**2))
                for k in (5,10):
                    _,ece=probability_bins(p,k)
                    row[f"ECE_{k}_V0"]=ece
                if len(set(truth))==2:
                    precision,recall,_=precision_recall_curve(truth,prob)
                    row.update(AP=average_precision_score(truth,prob),
                               PR_AUC_Trapezoid=auc(recall,precision),ROC_AUC=roc_auc_score(truth,prob))
                else:
                    row["Unsupported_Metrics_Reason"]="One observed class; macro-F1 and discrimination metrics unavailable"
            rows.append(row)
    return pd.DataFrame(rows)


def probability_bins(p,k):
    frame=p[["Observed","Probability_Positive"]].copy()
    frame["Bin"]=np.minimum((frame.Probability_Positive*k).astype(int),k-1)
    bins=frame.groupby("Bin").agg(N=("Observed","size"),Mean_Probability=("Probability_Positive","mean"),
                                  Observed_V0_Fraction=("Observed","mean")).reset_index()
    return bins,np.average(np.abs(bins.Mean_Probability-bins.Observed_V0_Fraction),weights=bins.N)


def reliability_axes(ax,p,title):
    ax.plot([0,1],[0,1],color=GRAY,ls="--",lw=.8)
    ax.scatter(p.Mean_Probability,p.Observed_V0_Fraction,s=12+3*p.N,c=BLUE,alpha=.8)
    ax.set(xlabel="Mean V-0 probability",ylabel="Observed V-0 fraction",xlim=(-.03,1.03),ylim=(-.03,1.03))
    label(ax,title)


def ext_panel(ax,g,row,task,colors=True):
    x,y=g.Observed,g.Prediction
    parity(ax,g)
    for role,z in g.groupby("Role"):
        neat=role=="Neat"
        ax.scatter(z.Observed,z.Prediction,marker="s" if neat else "o",s=21,c=ORANGE if neat else BLUE,
                   alpha=.72,label="Neat EP" if neat else "Modified EP")
    ax.set(xlabel=f"Observed ({UNIT[task]})",ylabel=f"Predicted ({UNIT[task]})")
    shown=f"{row.R2:.3f}" if np.isfinite(row.R2) else "NA"
    label(ax,f"{TASK[task]} · n={len(g)}, R²={shown}")


def modified_and_residuals(points,metrics):
    chosen=points[points.Role.eq("Modified")&points.Scenario.isin([NO,MATCH])]
    save(12,chosen,"_Predictions",EXT)
    save(12,metrics[metrics.Scope.eq("Modified")],"_Metrics",EXT)
    fig,axs=grid(3,2,7.1)
    for ax,task in zip(axs,CORE):
        g=chosen[chosen.Task==task]
        base=metrics[(metrics.Task==task)&(metrics.Scenario==NO)&(metrics.Scope=="Modified")].iloc[0]
        for scene,s in g.groupby("Scenario"):
            ref=scene==NO
            if task=="UL94_V0":
                xo=s.Observed+(-.055 if ref else .055)
                ax.scatter(xo,s.Probability_Positive,s=16,marker="o" if ref else "s",
                           color=BLUE if ref else ORANGE,alpha=.7)
            else:
                ax.scatter(s.Observed,s.Prediction,s=16,marker="o" if ref else "s",color=BLUE if ref else ORANGE,alpha=.7)
        if task=="UL94_V0":
            ax.axhline(.5,ls="--",lw=.8,c=GRAY)
            ax.set(xticks=[0,1],xticklabels=["non-V-0","V-0"],xlabel="Observed class",ylabel="Frozen V-0 probability",ylim=(-.03,1.03))
            label(ax,f"{TASK[task]} · n={base.N}, F1={base.Macro_F1:.3f}")
        else:
            parity(ax,g)
            ax.set(xlabel=f"Observed ({UNIT[task]})",ylabel=f"Predicted ({UNIT[task]})")
            label(ax,f"{TASK[task]} · n={base.N}, R²={base.R2:.3f}")
    fig.legend(handles=[Line2D([],[],color=BLUE,marker="o",linestyle="none",label="B: No measured baseline"),
                        Line2D([],[],color=ORANGE,marker="s",linestyle="none",label="C: Retrospective match")],
               loc="outside lower center",ncols=2,frameon=False)
    figure(12,fig)
    pieces=pull(13,D/"FigS13_Cases.csv","_All_Regressions")
    stats=pull(13,D/"FigS13_Stratum_Statistics.csv","_Bias_Error_And_Agreement")
    pull(13,M10/"M10E_External_Spearman_Source_Intervals.csv","_Spearman_Cluster_Intervals")
    fig,axs=grid(5,2,9.38)
    for i,task in enumerate(t for t in CORE if t!="UL94_V0"):
        p=pieces[(pieces.Task==task)&(pieces.Scenario==NO)&(pieces.Role=="Modified")]
        row=stats[(stats.Task==task)&(stats.Scenario==NO)&(stats.Scope=="Modified")].iloc[0]
        y=p.Residual_Prediction_Minus_Observed
        for a,x,l in [(axs[2*i],p.Observed,"Observed"),(axs[2*i+1],p.BA_Pair_Mean,"Pair mean")]:
            a.scatter(x,y,c=BLUE,s=15,alpha=.7)
            a.axhline(0,c=GRAY,lw=.8,ls="--")
            a.set(xlabel=f"{l} ({UNIT[task]})",ylabel="Residual" if l=="Observed" else "")
        for f,ls in [("BA_Bias","-"),("BA_Lower_Agreement","--"),("BA_Upper_Agreement","--")]:
            if np.isfinite(row[f]):
                axs[2*i+1].axhline(row[f],c=ORANGE,lw=.8,ls=ls)
        label(axs[2*i],f"{TASK[task]} residual")
        label(axs[2*i+1],f"{TASK[task]} Bland–Altman")
    figure(13,fig,"Group-B/DOI bootstrap limits only where source-cluster support is demonstrated. Smaller cohorts retain descriptive metrics and NA limits.")


def ranking():
    m09=pull(14,D/"FigS14.csv","_Frozen_Cross_Flux")
    allstress=pull(14,M11/"M11E_Top_K_Stability.csv","_Scenario_Overlap")
    stress=read(M11/"M11E_Ranking_Uncertainty.csv")
    pri=pull(14,M10/"Editable_Tables/Table3_Three_Objective_Common_Top10.csv","_Priority_IDs")
    labels=pri[["Structure_ID","Candidate_ID"]].drop_duplicates()
    focus=stress.merge(labels,on="Structure_ID",validate="many_to_one")
    assert len(focus)==6*84
    save(14,focus,"_Priority_Stress_Records",M11/"M11E_Ranking_Uncertainty.csv")
    focus["Stress_Front"] = focus.Stress_Pareto_Layer.eq(1)
    counts=focus.groupby("Candidate_ID").agg(Scenarios=("Comparison","nunique"),Top10=("Stress_Top10","sum"),
                        Top20=("Stress_Top20","sum"),Front=("Stress_Front","sum"),
                        Min_Rank=("Stress_Competition_Rank","min"),Max_Rank=("Stress_Competition_Rank","max")).reset_index()
    save(14,counts,"_Priority_Stress_Counts")
    fig,axs=grid(3,1,7.2)
    p=m09.loc[m09.Comparison.str.endswith("_vs_50")].copy()
    p["Objectives"]=p.Comparison.str.extract(r"-(\d)_")[0].fillna(p.Comparison)
    p.set_index("Objectives")[["Top10_Jaccard","Top20_Jaccard","Front_Jaccard"]].rename(columns={
        "Top10_Jaccard":"Top 10","Top20_Jaccard":"Top 20","Front_Jaccard":"Layer 1"}).plot.bar(ax=axs[0],rot=0,color=[BLUE,TEAL,ORANGE])
    axs[0].set(xlabel="Number of objectives",ylabel="Jaccard overlap",ylim=(0,1.04))
    handles,legend_labels=axs[0].get_legend_handles_labels()
    axs[0].get_legend().remove()
    label(axs[0],"a   Frozen 35 versus 50 kW/m²")
    counts.set_index("Candidate_ID")[["Top10","Top20","Front"]].rename(columns={"Top10":"Top 10","Top20":"Top 20","Front":"Layer 1"}).plot.barh(
        ax=axs[1],color=[BLUE,TEAL,ORANGE])
    axs[1].set(xlabel="Stress scenarios retaining candidate",ylabel="",xlim=(0,84))
    axs[1].get_legend().remove()
    label(axs[1],"b   Six priority candidates, 84 scenarios each")
    axs[2].hlines(counts.Candidate_ID,counts.Min_Rank,counts.Max_Rank,color=GRAY,lw=1)
    axs[2].scatter(counts.Min_Rank,counts.Candidate_ID,c=BLUE,s=14,marker="o")
    axs[2].scatter(counts.Max_Rank,counts.Candidate_ID,c=ORANGE,s=14,marker="s")
    axs[2].set_xlabel("Minimum to maximum competition rank")
    label(axs[2],"c   Ranges of descriptive stress ranks")
    fig.legend(handles,legend_labels,loc="outside lower center",ncols=3,frameon=False)
    figure(14,fig)


def dataset_and_variability():
    coverage=pull(16,D/"Fig2_Task_Cohorts.csv","_Task_Support")
    order=[q for q in TASK if q in set(coverage.Task)]
    primary=coverage[coverage.Analysis_Set.eq("Primary_Group_B_Final")].set_index("Task").reindex(order)
    labels=[TASK[q] for q in order]
    fig,axs=grid(1,2,3.9)
    for ax,key,title in [(axs[0],"Records","a   Modeling records"),(axs[1],"Groups","b   Group-B groups")]:
        ax.barh(labels,primary[key],color=BLUE if ax is axs[0] else TEAL)
        ax.invert_yaxis()
        ax.set_xlabel("Count")
        label(ax,title)
    figure(16,fig)
    folds=pull(17,M10/"Editable_Tables/TableS3_Fold_Metrics.csv","_Current_Group_B")
    archive=pull(17,P/"Benchmark_diagnostics/M05_Archived_Grouping_Sensitivity.csv","_Historical_Split_Protocols")
    fig,axs=grid(2,1,7.6)
    for i,task in enumerate(TASK):
        g=folds[folds.Task.eq(task)]
        y=g.Macro_F1 if task=="UL94_V0" else g.R2
        axs[0].scatter(y,[i]*len(y),s=12,c=BLUE,alpha=.7)
        axs[0].errorbar(y.mean(),i,xerr=y.std(ddof=1),fmt="D",color=ORANGE,ms=3,capsize=2)
    axs[0].set(yticks=range(len(TASK)),yticklabels=list(TASK.values()),xlabel="Outer-fold primary score")
    axs[0].invert_yaxis()
    label(axs[0],"a   Current Group-B folds, mean ± SD")
    levels=list(archive.Task.unique())
    for j,(protocol,g) in enumerate(archive.groupby("Archive_Split")):
        y=np.array([levels.index(k) for k in g.Task])+(.18*j-.18)
        axs[1].errorbar(g.Outer_Mean,y,xerr=g.Outer_SD,fmt=["o","s","D"][j%3],color=[BLUE,TEAL,ORANGE][j%3],
                        ms=3,capsize=2,label=protocol)
    axs[1].set(yticks=range(len(levels)),yticklabels=[TASK.get(k,k) for k in levels],xlabel="Archived primary score")
    axs[1].invert_yaxis()
    axs[1].legend(frameon=False,ncols=3)
    label(axs[1],"b   Historical group keys, mean ± SD")
    figure(17,fig,"R² for regression and Macro-F1 for UL-94. Historical grouping sensitivity has distinct protocols and may differ in membership; no paired comparison to current Group-B.")


def frozen_ad():
    outside=pull(18,D/"Fig8_External.csv","_External")
    candidate=pull(18,D/"Fig8_Candidates.csv","_Candidates")
    pull(18,D/"Fig8_Component_Contract.csv","_Signed_Component_Contract")
    fig,axs=grid(2,1,5.35)
    color_map={"Warning":ORANGE,"Incomplete":GRAY,"Supported":TEAL,"Missing reference":"#D1DFE5",
               "Outside support":RED}
    for ax,raw,title in [(axs[0],outside[outside.Scenario.eq(NO)],"a   Literature, no measured baseline"),
                         (axs[1],candidate,"b   Frozen screening predictions")]:
        p=raw[raw.Task.isin(CORE)].pivot(index="Task",columns="AD_Status",values="Cases").reindex(CORE).fillna(0)
        p.index=p.index.map(TASK)
        p=p.rename(columns={"Missing_Route_Reference":"Missing reference","Domain_Warning":"Warning",
                            "Within_Observed_Support":"Supported","Incomplete_Core_Support":"Incomplete",
                            "Out_Of_Observed_Support":"Outside support"})
        p.plot.barh(stacked=True,color=[color_map.get(col,BLUE) for col in p.columns],ax=ax)
        ax.set(xlabel="Prediction rows",ylabel="")
        ax.invert_yaxis()
        h,l=ax.get_legend_handles_labels()
        ax.legend(h,[x.replace("_"," ") for x in l],fontsize=8,ncols=2,frameon=False)
        label(ax,title)
    figure(18,fig)


def supplemental_m11():
    numbers={"M11F3_No_Baseline_OOF":19}
    def inputs(name):
        path=M11/name
        return read(path).assign(Figure_Source=rel(path))
    def render(key,placement,caption,fig,frames):
        number=numbers[key]
        for suffix,frame in frames.items():
            save(number,frame,suffix)
        if number==19:
            fig.set_size_inches(WIDTH,5.8)
        if number==19:
            for ax in fig.axes[:5]:
                ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
                ax.yaxis.set_major_locator(ticker.MaxNLocator(4))
        figure(number,fig)
    recent_fig.inputs=inputs
    recent_fig.figure=render
    recent_fig.parity()
    interval_widths()
    dimensional_ad()
    ranking_pressure()


def interval_widths():
    rows=pull(20,M11/"M11C_PICP_MPIW_Evaluation.csv","_All_Conditions_And_Cohorts")
    plotted=rows[(rows.Conditions=="All_Conditions") & (rows.Material=="Modified")
                 & (rows.Evidence_Cohort=="Combined_Qualified_Route")
                 & rows.Scope.isin(["Pooled_Fold_Holdouts","DOI_Source_Clusters"])]
    save(20,plotted,"_Plotted")
    fig,axs=grid(3,2,7.15)
    for ax,task in zip(axs,("LOI","PHRR","THR","Tg","TS_MPa")):
        frame=plotted[plotted.Task.eq(task)].set_index("Scope")
        labels=[]
        for x,(scope,name,color) in enumerate([("Pooled_Fold_Holdouts","Held groups",BLUE),
                                              ("DOI_Source_Clusters","Literature",TEAL)]):
            if scope in frame.index and pd.notna(frame.at[scope,"PICP_Row"]):
                row=frame.loc[scope]
                ax.bar(x,row.PICP_Row,color=color,width=.48)
                ax.text(x,1.055,f"MPIW {row.MPIW_Row:.2f}",ha="center",va="bottom",color=color)
                labels.append(f"{name}\n(n={int(row.With_Interval_N)})")
            else:
                labels.append(f"{name}\n(n=0)")
                ax.text(x,.08,"NA",ha="center",color=GRAY)
        ax.set(xlim=(-.55,1.55),ylim=(0,1.18),xticks=(0,1),xticklabels=labels,ylabel="PICP (rows)")
        ax.axhline(.9,ls=":",lw=.8,c=GRAY)
        label(ax,f"{TASK[task]} ({UNIT[task]})")
    axs[5].axis("off")
    axs[5].text(.1,.56,"0.90 coverage reference\n\nMPIW uses endpoint units.\nNA marks unsupported estimates.",
                transform=axs[5].transAxes,va="center",linespacing=1.3)
    figure(20,fig)


def dimensional_ad():
    data=pull(21,M11/"M11D_Dimensional_Counts_Figure_Data.csv","_Dimensions")
    pull(21,M11/"M11D_AD_Before_After_Comparison.csv","_Per_Candidate_Diagnostics")
    headers=dict(Descriptor_Space="Desc.",Physical_Input_Distance="Physical",Same_Role_Morgan="Morgan",
                 Murcko_Scaffold="Murcko",Formulation_And_Role="Role",Curing_And_Test="Cure/test",
                 Route_And_Independent_Groups="Route")
    columns=["In_Domain","Domain_Warning","Out_of_Domain","Missing_Evidence"]
    names=["Supported","Warning","Out of Domain","Missing Evidence"]
    colors=[BLUE,ORANGE,RED,"#D8E0E7"]
    cohort_labels={"Frozen_Dimensional_Review":"a   Frozen screening reference",
                   "M11_Counterfactual_Reference":"b   Masked-route support overlay"}
    fig,axs=grid(2,1,7.1)
    for ax,(cohort,frame) in zip(axs,data.groupby("Evidence_Cohort",sort=False)):
        frame=frame.copy()
        frame["Label"]=frame.Task.map(TASK)+frame.Heat_Flux_kW_m2.map(
            lambda x: "" if str(x).startswith("Same") else f" / {x}")
        axis_labels=list(frame.Label.unique())
        for row in frame.itertuples(index=False):
            y=axis_labels.index(row.Label)
            x=list(headers).index(row.Dimension)-.44
            n=sum(getattr(row,c) for c in columns)
            for key,color in zip(columns,colors):
                width=.88*getattr(row,key)/n if n else 0
                if width:
                    ax.barh(y,width,height=.60,left=x,color=color,linewidth=0)
                x+=width
        ax.set(xlim=(-.5,6.5),xticks=range(7),xticklabels=list(headers.values()),
               yticks=range(len(axis_labels)),yticklabels=axis_labels)
        ax.invert_yaxis()
        label(ax,cohort_labels[cohort])
    handles=[Line2D([],[],linestyle="none",marker="s",mfc=c,mec=c,label=name)
             for c,name in zip(colors,names)]
    fig.legend(handles=handles,loc="outside lower center",ncols=2,frameon=False)
    figure(21,fig,"Each vector cell bar encodes exact state proportions for up to 248 structures. Counts and unsatisfied joint support are provided in the source tables.")


def ranking_pressure():
    rows=pull(22,M11/"M11E_Top_K_Stability.csv","_All_Scenario_Rows")
    ordered=rows.groupby(["Objective_Set","Flux_kW_m2"],sort=False)
    fig,axs=grid(3,2,7.2)
    for ax,((objectives,flux),p) in zip(axs,ordered):
        columns=["Top10_Jaccard","Top20_Jaccard","Front_Jaccard"]
        for i,col in enumerate(columns):
            values=p[col].dropna().sort_values()
            ax.scatter(values,np.full(len(values),i)+np.linspace(-.12,.12,len(values)),
                       c=[BLUE,TEAL,ORANGE][i],s=12,alpha=.48)
        ax.set(yticks=range(3),yticklabels=["Top 10","Top 20","Layer 1"],xlim=(-.03,1.03),xlabel="Jaccard overlap")
        label(ax,f"{objectives} · {int(flux)} kW/m²")
    figure(22,fig)


def external_remaining(points,metrics):
    overall=points[points.Scenario.eq(NO)]
    ul=overall[overall.Task.eq("UL94_V0")]
    bframes=[]
    fig,axs=grid(1,2,3.05)
    for ax, (scope,g) in zip(axs,[("All legal",ul),("Modified",ul[ul.Role.eq("Modified")])]):
        for n in (5,10):
            bins,ece=probability_bins(g,n)
            bframes.append(bins.assign(Scope=scope,Bins=n,ECE_V0=ece))
        p=bframes[-1]
        reliability_axes(ax,p,f"{scope} · n={len(g)}")
    save(23,ul,"_Cases",EXT)
    save(23,pd.concat(bframes),"_Five_And_Ten_Bin_ECE",EXT)
    save(23,metrics[(metrics.Task=="UL94_V0")&(metrics.Scenario==NO)],"_Classification_Metrics",EXT)
    figure(23,fig)
    g=overall[overall.Task.eq("THR")]
    score=metrics[(metrics.Task=="THR")&(metrics.Scenario==NO)]
    fig,axs=grid(1,2,3.25)
    all_row=score[score.Scope.eq("All legal")].iloc[0]
    assert len(g)==17 and np.isclose(all_row.R2,-.1086,atol=.0001)
    ext_panel(axs[0],g,all_row,"THR")
    for role,p in g.groupby("Role"):
        neat=role=="Neat"
        axs[1].scatter(p.Observed,p.Prediction-p.Observed,
                       marker="s" if neat else "o",s=19,c=ORANGE if neat else BLUE,alpha=.72)
    axs[1].axhline(0,c=GRAY,ls="--",lw=.8)
    axs[1].set(xlabel=f"Observed ({UNIT['THR']})",ylabel="THR residual (MJ/m²)")
    label(axs[1],"Residuals")
    h,l=axs[0].get_legend_handles_labels()
    fig.legend(h,l,loc="outside lower center",ncols=2,frameon=False)
    save(24,g,"_Predictions",EXT)
    save(24,score,"_Metrics",EXT)
    figure(24,fig)
    cases={25:("Tg","TS_MPa","FS_MPa","Char_yield"),26:("Delta_LOI","Delta_PHRR","Delta_THR","Delta_CY")}
    for number,tasks in cases.items():
        fig,axs=grid(2,2,5.35)
        q=overall[overall.Task.isin(tasks)]
        s=metrics[(metrics.Scenario==NO)&metrics.Task.isin(tasks)]
        for ax,task in zip(axs,tasks):
            cohort=q[q.Task.eq(task)]
            row=s[(s.Task==task)&s.Scope.eq("All legal")].iloc[0]
            ext_panel(ax,cohort,row,task)
        if number==25:
            h,l=axs[0].get_legend_handles_labels()
            fig.legend(h,l,loc="outside lower center",ncols=2,frameon=False)
        save(number,q,"_Predictions",EXT)
        save(number,s,"_Metrics",EXT)
        figure(number,fig)
    matched=points[points.Scenario.eq(MATCH)]
    m=metrics[(metrics.Scenario==MATCH)&metrics.Scope.eq("All legal")]
    fig,axs=grid(2,1,6.55)
    labels=list(TASK)
    r=m.set_index("Task").reindex(labels)
    values=r.R2.where(r.index!="UL94_V0",r.Macro_F1)
    y=np.arange(len(r))
    axs[0].scatter(values,y,c=BLUE,s=17)
    axs[0].axvline(0,ls="--",color=GRAY,lw=.8)
    axs[0].set(yticks=y,yticklabels=[TASK[t] for t in labels],xlabel="Pooled R² or UL-94 Macro-F1")
    axs[0].invert_yaxis()
    label(axs[0],"a   Available retrospective matched evaluation")
    axs[1].barh(y,r.N.fillna(0),color=TEAL)
    axs[1].set(yticks=y,yticklabels=[TASK[t] for t in labels],xlabel="Legally scored records")
    axs[1].invert_yaxis()
    label(axs[1],"b   Cohort sizes by task")
    save(27,matched,"_Retrospective_Pair_Predictions",EXT)
    save(27,metrics[metrics.Scenario.eq(MATCH)],"_Retrospective_Metrics",EXT)
    pull(27,M10/"Editable_Tables/TableS7_Descriptive_Mixed_Performance.csv","_Mixed_Descriptive_Separate")
    figure(27,fig,"Retrospective matches have development contact and unavailable prospective baselines. Zero means no matched score; available literature alone remains insufficient for a blind independent claim.")


def main():
    for d in (FIG,DATA,QC,MAP.parent):
        d.mkdir(parents=True,exist_ok=True)
    points=read(EXT)
    assert len(points)==328
    metrics=external_metrics(points)
    extraction()
    data_distributions()
    diversity()
    features()
    perturbations()
    learning()
    bde()
    original_explanations()
    internal_reliability()
    candidate_funnel()
    modified_and_residuals(points,metrics)
    ranking()
    dataset_and_variability()
    frozen_ad()
    supplemental_m11()
    external_remaining(points,metrics)
    inventory.sort(key=lambda r:int(r["ID"].split("S")[-1]))
    assert len(inventory)==26 and len({x["ID"] for x in inventory})==26
    pd.DataFrame(inventory).to_csv(MAP,index=False,encoding="utf-8-sig")
    pd.DataFrame(quality).to_csv(QC/"SI_Artwork_Checks.csv",index=False,encoding="utf-8-sig")
    for path in [M10/"m10e_figures.py",M10/"m10e_tables.py",M11/"m11f_figures.py",M11/"m11_common.py"]:
        read_paths.add(path)
    receipts=[]
    for src in sorted(read_paths):
        with src.open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        receipts.append(dict(Path=rel(src),Bytes=src.stat().st_size,SHA256=digest))
    pd.DataFrame(receipts).to_csv(QC/"SI_Consumed_Inputs_SHA256.csv",index=False,encoding="utf-8-sig")
    print(f"Generated {len(inventory)} vector pairs and {len(receipts)} protected input receipts.")


if __name__=="__main__":
    main()

