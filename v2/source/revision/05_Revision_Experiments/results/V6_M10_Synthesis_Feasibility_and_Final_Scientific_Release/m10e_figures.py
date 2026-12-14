"""Render publication plots and their editable data from accepted artifacts."""

from io import BytesIO
from pathlib import Path
from shutil import copyfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.font_manager import findfont
import numpy as np
import pandas as pd
from PIL import Image
import pypdfium2 as pdfium
from rdkit import Chem
from rdkit.Chem import Descriptors, rdDepictor
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import precision_recall_curve, roc_curve

import m10e_tables as t

BLUE = "#214e78"
AMBER = "#b46526"
GRAY = "#6b7680"
TEAL = "#287c73"
RED = "#a6403a"
COLORS = (BLUE, AMBER, TEAL, GRAY, RED)
SCENES = {t.UNKNOWN:"No measured baseline", t.MATCHED:"Retrospective matched baseline"}
SOURCE_CLASS = {"Historical_Designed":"Historical design", "PubChem":"PubChem",
                "Published_Experimental_Literature":"Literature structure", "V6_New_Designed":"New V6 design"}
SOURCE_COLOR = dict(zip(SOURCE_CLASS, (BLUE, GRAY, AMBER, TEAL)))
AD_COLOR = {"Within_Observed_Support":TEAL, "Domain_Warning":BLUE,
            "Incomplete_Core_Support":GRAY, "Missing_Route_Reference":AMBER}
findfont("Arial",fallback_to_default=False)
plt.rcParams.update({
    "font.family":"Arial", "font.size":9, "axes.titlesize":10, "axes.labelsize":9,
    "axes.spines.top":False, "axes.spines.right":False, "axes.linewidth":0.7,
    "ytick.labelsize":8, "xtick.labelsize":8, "legend.fontsize":8, "pdf.fonttype":42,
    "savefig.facecolor":"white",
})
DOCS = {"manuscript": t.SUBMISSION/"Manuscript.document", "si": t.SUBMISSION/"Supplementary Information.document"}
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def data(key, frame, suffix=""):
    t.save(frame,t.FIGDATA/f"{key}{suffix}.csv")


def output(key, fig):
    scale = max(1, fig.get_figwidth() / (147 / 25.4))
    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(8*scale)
        ax.yaxis.label.set_fontsize(8*scale)
        for label in (ax.title, ax._left_title, ax._right_title):
            label.set_fontsize(8*scale)
        ax.tick_params(axis="both",labelsize=7*scale)
        if ax.get_legend():
            for entry in ax.get_legend().get_texts():
                entry.set_fontsize(7*scale)
    fig.savefig(t.FIGS/f"{key}.png",dpi=600)
    fig.savefig(t.FIGS/f"{key}.pdf",metadata={"Title": key, "CreationDate":None, "ModDate":None})
    plt.close(fig)


def grid(rows, cols, size):
    fig, axs = plt.subplots(rows, cols, figsize=size, squeeze=False, layout="constrained")
    return fig, axs.ravel()


def panel(ax, name):
    ax.set_title(name,loc="left",fontweight="semibold")
    ax.grid(axis="y",alpha=.20)
    ax.set_axisbelow(True)


def source_data(key, path, suffix=""):
    frame = t.read(path).assign(Source_File=t.rel(path))
    data(key,frame,suffix)
    return frame


def marks(ax, a, b):
    lims = [min(a.min(), b.min()),max(a.max(),b.max())]
    delta = (lims[1]-lims[0])*0.035 or 1
    lims = [lims[0]-delta,lims[1]+delta]
    ax.plot(lims,lims,color=GRAY,lw=.85,ls="--")
    ax.set(xlim=lims,ylim=lims,aspect="equal")


def retained_figures():
    original = t.register(t.SUBMISSION/"Figures/Fig1.pdf")
    copyfile(original,t.FIGS/"Fig1.pdf")
    with pdfium.PdfDocument(original) as pdf:
        pdf[0].render(scale=600/72).to_pil().save(t.FIGS/"Fig1.png",dpi=(600,600))
    data("Fig1",pd.DataFrame({"Workflow_Stage":["Literature collection and data curation",
         "Structure–formulation representation","Machine learning modeling and validation",
         "Interpretation and generalization assessment","Virtual screening and candidate prioritization"],
         "Source":t.rel(original),"Scope":"Schematic study workflow"}))
    with ZipFile(t.register(DOCS["si"])) as z:
        embedded=z.read("word/media/image1.png")
    (t.FIGS/"FigS1.png").write_bytes(embedded)
    graphic = Image.open(BytesIO(embedded)).convert("RGB")
    graphic.save(t.FIGS/"FigS1.pdf",resolution=300)
    data("FigS1",pd.DataFrame({"Submitted_Workflow_Count":["Included references","Standardized experimental records",
                "Main flame retardants","Main molecular scaffolds"],"Value":[130,599,138,117],
                "Source":t.rel(DOCS["si"])+"#word/media/image1.png",
                "Scope":"Original literature-extraction accounting"}))


def dataset_figures(db, stats, oof):
    stats = stats.assign(Source_File=t.rel(t.DB/"V6_Final_Frozen_Task_Statistics.csv"))
    analysis = db[["Record_ID","SMILES_main","SMILES_co","SMILES_Curing_Agent","FR_main","Reference"]].copy()
    analysis["Source_File"] = t.rel(t.DB/"data_v6_final_frozen.csv")
    chemistry = []
    for row in analysis.itertuples(index=False):
        smiles = row.SMILES_main
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles,str) else None
        if mol is None:
            chemistry.append(("", "", np.nan, np.nan))
            continue
        chemistry.append((Chem.MolToSmiles(mol),MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
                          Descriptors.MolWt(mol),Descriptors.TPSA(mol)))
    for col, vals in zip(("Canonical_SMILES","Murcko_Scaffold","MolWt","TPSA"),zip(*chemistry)):
        analysis[col] = vals
    chemistry = analysis.loc[analysis.Canonical_SMILES.ne("")].drop_duplicates("Canonical_SMILES")
    data("Fig2",stats,"_Task_Cohorts")
    data("Fig2",chemistry,"_Main_Structure_Space")
    fig, ax = grid(1,3,(10.4,4.1))
    y = np.arange(len(stats))
    order = stats.Task.map(t.TASK_NAMES)
    ax[0].barh(y,stats.Records,color=BLUE)
    ax[1].barh(y,stats.Groups,color=TEAL)
    for i,label in enumerate(("a  Task records","b  Group-B support")):
        ax[i].set(yticks=y,yticklabels=order if i==0 else [],ylim=(len(y)-.5,-.5))
        panel(ax[i],label)
    ax[2].scatter(chemistry.MolWt,chemistry.TPSA,s=12,color=BLUE,alpha=.65)
    ax[2].set(xlabel="Molecular weight (g/mol)",ylabel="Polar surface area (Å²)")
    panel(ax[2],"c  Main structures")
    output("Fig2",fig)
    data("FigS2",oof[["Task","Record_ID","Group_B_ID","Target","Source","Model_ID"]],"_Targets")
    fullness = db.drop(columns=["Record_ID"]).notna().sum().rename_axis("Raw_Field").reset_index(name="Nonmissing")
    fullness["Total_Records"] = len(db)
    data("FigS2",fullness,"_Completeness")
    fig, ax = grid(4,4,(10.6,9.7))
    for i, task in enumerate(t.TASK_NAMES):
        vals = oof.loc[oof.Task.eq(task),"Target"]
        if task=="UL94_V0":
            ax[i].bar(["non-V-0","V-0"],[vals.eq(0).sum(),vals.eq(1).sum()],color=BLUE)
        else:
            ax[i].hist(vals,bins=15,color=BLUE)
            ax[i].set_xlabel(t.UNITS[task])
        panel(ax[i],f"{t.TASK_NAMES[task]}\nn={len(vals)}")
    fig.supylabel("Final task records")
    top_missing=fullness.assign(Missing_Percent=100*(1-fullness.Nonmissing/fullness.Total_Records)).set_index("Raw_Field")
    missing_fields=[["SMILES_co","SMILES_Curing_Agent","Cure_Temp_Max"],
                    ["Cone_Thickness_mm","LOI_Thickness_mm","UL94_Thickness_mm"]]
    for i,fields in enumerate(missing_fields,start=12):
        labels=[["Co-FR structure","Curing agent structure","Cure temperature"],
                ["Cone thickness","LOI thickness","UL-94 thickness"]][i-12]
        part=top_missing.loc[fields]
        ax[i].barh(labels,part.Missing_Percent,color=TEAL)
        ax[i].set(xlim=(0,100),xlabel="Raw field missing (%)")
        panel(ax[i],["Formulation","Test conditions"][i-12])
    for a in ax[14:]:
        a.axis("off")
    output("FigS2",fig)
    data("FigS3",analysis)
    top = chemistry.loc[chemistry.Murcko_Scaffold.ne("")].Murcko_Scaffold.value_counts().head(10)
    scaffold_counts = pd.DataFrame({"Scaffold":top.index,"Unique_Main_Structures":top.values,
                                    "Plot_Scaffold_ID":[f"S{i}" for i in range(1,len(top)+1)]})
    data("FigS3",scaffold_counts,"_Most_Frequent_Scaffolds")
    fig, ax = grid(1,2,(7.6,3.0))
    ax[0].scatter(chemistry.MolWt,chemistry.TPSA,s=12,color=BLUE,alpha=.66)
    ax[0].set(xlabel="Molecular weight (g/mol)",ylabel="Polar surface area (Å²)")
    panel(ax[0],"a  Unique main structures")
    ax[1].bar(scaffold_counts.Plot_Scaffold_ID,scaffold_counts.Unique_Main_Structures,color=TEAL)
    ax[1].set_ylabel("Unique main structures")
    panel(ax[1],"b  Ten most frequent nonempty scaffolds")
    output("FigS3",fig)


def oof_figures(bound, folds, oof):
    oof = oof.rename(columns={"Model_ID":"Historical_OOF_Model_ID"}).merge(
         bound[["Task","Model_ID","Model_SHA256","Historical_OOF_Protocol_ID"]],on="Task",validate="many_to_one")
    reg = [x for x in t.CORE if x != "UL94_V0"]
    data("Fig3",oof[oof.Task.isin(reg)])
    fig, ax = grid(2,3,(10.1,6.5))
    for i,task in enumerate(reg):
        part = oof.loc[oof.Task.eq(task)]
        score = bound.loc[bound.Task.eq(task),"R2"].iloc[0]
        a,b = part.Target,part.Prediction
        marks(ax[i],a,b)
        ax[i].scatter(a,b,s=8,color=BLUE,alpha=.50,edgecolors="none")
        ax[i].set(xlabel=f"Observed ({t.UNITS[task]})",ylabel=f"OOF prediction ({t.UNITS[task]})")
        panel(ax[i],f"{t.TASK_NAMES[task]}   R²={score:.3f}   n={len(part)}")
    ax[-1].axis("off")
    output("Fig3",fig)
    data("Fig4",folds)
    fig, ax = grid(1,2,(8,4.8))
    order = [x for x in t.TASK_NAMES if x != "UL94_V0"]
    for i,task in enumerate(order):
        vals = folds.loc[folds.Task.eq(task),"R2"]
        ax[0].scatter(vals,np.full(len(vals),i),color=BLUE,s=18)
        ax[0].scatter(vals.mean(),i,color=AMBER,marker="D",s=24)
    ax[0].set(yticks=range(len(order)),yticklabels=[t.TASK_NAMES[i] for i in order],xlabel="Outer-fold R²")
    ax[0].invert_yaxis()
    ax[0].axvline(0,color=GRAY,lw=.7)
    panel(ax[0],"a  Group-B regression folds")
    cls = folds.loc[folds.Task.eq("UL94_V0")]
    ax[1].plot(cls.Outer_Fold,cls.Macro_F1,color=BLUE,marker="o",label="Macro-F1")
    ax[1].plot(cls.Outer_Fold,cls.Balanced_Accuracy,color=TEAL,marker="s",label="Balanced accuracy")
    ax[1].set(xlabel="Outer fold",ylabel="Classification score",xticks=range(1,6),ylim=(0,1.03))
    ax[1].legend(loc="lower right",frameon=False)
    panel(ax[1],"b  UL-94 V-0 Group-B folds")
    output("Fig4",fig)
    part = oof.loc[oof.Task.eq("UL94_V0")].copy()
    data("Fig5",part)
    result = bound.loc[bound.Task.eq("UL94_V0")].iloc[0]
    fig, ax = grid(2,2,(7.6,6.1))
    cmat = np.array([[result.TN,result.FP],[result.FN,result.TP]],dtype=int)
    ax[0].imshow(cmat,cmap="Blues")
    for y,x in np.ndindex(cmat.shape):
        ax[0].text(x,y,cmat[y,x],ha="center",va="center",color="white" if cmat[y,x]>cmat.max()*.65 else "black")
    ax[0].set(xticks=[0,1],yticks=[0,1],xticklabels=["non-V-0","V-0"],yticklabels=["non-V-0","V-0"],xlabel="Predicted",ylabel="Observed")
    ax[0].set_title("a  Confusion matrix",loc="left",fontweight="semibold")
    xs,ys,_=roc_curve(part.Target,part.Score)
    ax[1].plot(xs,ys,color=BLUE)
    ax[1].plot([0,1],[0,1],ls="--",lw=.8,color=GRAY)
    ax[1].set(xlabel="False positive rate",ylabel="True positive rate",xlim=(0,1),ylim=(0,1.02))
    panel(ax[1],f"b  ROC (AUC={result.ROC_AUC:.3f})")
    pre,rec,_=precision_recall_curve(part.Target,part.Score)
    ax[2].plot(rec,pre,color=BLUE)
    ax[2].axhline(part.Target.mean(),ls="--",lw=.8,color=GRAY)
    ax[2].set(xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1.02))
    panel(ax[2],f"c  Precision–recall (AP={result.AP:.3f})")
    part["Fixed_Probability_Bin"] = np.minimum(np.floor(part.Score*5),4).astype(int)+1
    bins = part.groupby("Fixed_Probability_Bin").agg(N=("Target","size"),
             Observed_V0_Fraction=("Target","mean"),Mean_Frozen_Probability=("Score","mean")).reset_index()
    data("Fig5",bins,"_Fixed_Prob_Bins")
    ax[3].plot([0,1],[0,1],ls="--",lw=.8,color=GRAY)
    ax[3].scatter(bins.Mean_Frozen_Probability,bins.Observed_V0_Fraction,s=16+bins.N*.15,color=BLUE)
    ax[3].set(xlabel="Mean OOF probability",ylabel="Observed V-0 fraction",xlim=(0,1),ylim=(0,1.02))
    panel(ax[3],f"d  Calibration (Brier={result.Brier:.3f})")
    output("Fig5",fig)


def ablation():
    frame = source_data("Fig6",t.A/"M04_Performance.csv")
    fig, ax = grid(1,2,(8.6,3.8))
    for i,tasks in enumerate([[x for x in t.CORE if x!="UL94_V0"],["UL94_V0"]]):
        part = frame.loc[frame.Task.isin(tasks)].pivot(index="Task",columns="Arm",values="Primary").reindex(tasks)
        part.index = [t.TASK_NAMES[x] for x in part.index]
        part.plot.bar(ax=ax[i],color=COLORS,rot=0,width=.76)
        ax[i].set(xlabel="",ylabel="Pooled R²" if i==0 else "Pooled Macro-F1")
        ax[i].axhline(0,color=GRAY,lw=.6)
        panel(ax[i],["a  Shared-cohort regression","b  UL-94 V-0"][i])
        if i==0:
            ax[i].legend(frameon=False)
        else:
            ax[i].legend_.remove()
    output("Fig6",fig)


def explain():
    frame = source_data("Fig7",t.F/"F04_Final_Model_SHAP_And_Contribution_Evidence.csv")
    grouped = frame.loc[frame.Method.eq("Exact reused whole-function grouped raw Shapley")].copy()
    groups = {
        "FR_structure_and_formulation":"FR structure and formulation", "Curing_agent_identity":"Curing-agent identity",
        "Curing_process_and_preparation":"Curing process and preparation", "Planned_test_conditions":"Planned test conditions"}
    grouped["Plot_Feature_Block"] = grouped.Feature_Block.map(groups)
    data("FigS8",grouped)
    fig, ax = grid(1,2,(8.7,3.35))
    blocks = list(groups.values())
    for i,b in enumerate(blocks):
        vals=grouped.loc[grouped.Plot_Feature_Block.eq(b),"Value"].dropna()
        ax[0].scatter(vals,np.full(len(vals),i),s=16,color=BLUE,alpha=.56)
    ax[0].axvline(0,c=GRAY,lw=.7)
    ax[0].set(yticks=range(len(blocks)),yticklabels=blocks,xlabel="Signed grouped Shapley contribution")
    panel(ax[0],"a  UL-94 V-0 finite probe panel")
    counts = frame.groupby("Method").Task.nunique()
    names = ["Exact grouped Shapley","Paired raw block sensitivity","Component arithmetic"]
    idx = ["Exact reused whole-function grouped raw Shapley","Legal paired raw block sensitivity","Prediction-component arithmetic"]
    ax[1].barh(names,counts.reindex(idx),color=TEAL)
    ax[1].set(xlabel="Distinct model tasks",xticks=range(0,13,3))
    panel(ax[1],"b  Method coverage")
    output("Fig7",fig)
    fig, ax = grid(1,1,(7.0,3.2))
    for i,b in enumerate(blocks):
        vals=grouped.loc[grouped.Plot_Feature_Block.eq(b),"Value"].dropna()
        ax[0].scatter(vals,i+np.linspace(-.11,.11,len(vals)),s=19,color=BLUE,alpha=.64)
    ax[0].axvline(0,c=GRAY,lw=.7)
    ax[0].set(yticks=range(len(blocks)),yticklabels=blocks,xlabel="Signed grouped Shapley contribution (V-0 probability)")
    panel(ax[0],"UL-94 V-0 grouped Shapley")
    output("FigS8",fig)
    edits=source_data("FigS9",t.F/"F05_Final_Structure_Edit_Response.csv")
    fig, ax = grid(2,3,(9.5,5.0))
    for i,task in enumerate(t.CORE):
        part=edits.loc[edits.Task.eq(task)].sort_values("Pair_ID")
        y=np.arange(len(part))
        valid=part.Delta_B_Minus_A.notna().to_numpy()
        ax[i].scatter(part.Delta_B_Minus_A,y,s=18,c=TEAL,zorder=3)
        ax[i].axvline(0,c=GRAY,lw=.7)
        if (~valid).any():
            for ii in y[~valid]:
                ax[i].text(.98,ii,"No recipe",ha="right",va="center",transform=ax[i].get_yaxis_transform(),fontsize=7,color=GRAY)
        ax[i].set(yticks=y,yticklabels=part.Pair_ID,xlabel="Δ V-0 probability" if task=="UL94_V0" else f"Δ {t.UNITS[task]}")
        panel(ax[i],t.TASK_NAMES[task])
    output("FigS9",fig)


def domains(points, pred):
    external_counts=points.groupby(["Task","Scenario","AD_Status"]).size().rename("Cases").reset_index()
    candidates=pred.groupby(["Task","AD_Status"]).size().rename("Cases").reset_index()
    data("Fig8",external_counts.assign(Source_File=t.rel(t.R/"R03_Final_Research_External_Predictions.csv")),"_External")
    data("Fig8",candidates.assign(Source_File=t.rel(t.R/"M09B_Research_Model_Predictions.csv")),"_Candidates")
    source_data("Fig8",t.F/"F03_Final_Model_AD_Contract.csv","_Component_Contract")
    fig, ax = grid(1,2,(9.7,4.9))
    for i,(counts,title) in enumerate([(external_counts,"a  External no measured baseline"),
                                       (candidates,"b  Frozen candidate predictions")]):
        if i==0:
            counts = counts[counts.Scenario.eq(t.UNKNOWN)]
        counts=counts[counts.Task.isin(t.CORE)].pivot(index="Task",columns="AD_Status",values="Cases").reindex(t.CORE).fillna(0)
        counts.index=[t.TASK_NAMES[q] for q in counts.index]
        colors=[AD_COLOR.get(x,RED) for x in counts.columns]
        counts.columns=[x.replace("_"," ") for x in counts.columns]
        counts.plot.barh(ax=ax[i],stacked=True,color=colors,width=.64)
        ax[i].set(ylabel="",xlabel="Task prediction rows")
        ax[i].invert_yaxis()
        ax[i].legend(frameon=False,fontsize=7,loc="lower center",bbox_to_anchor=(.5,-.34),ncols=2)
        panel(ax[i],title)
    output("Fig8",fig)
    intervals=source_data("FigS10",t.R/"R03_Final_External_Reliability_Statistics.csv","_Intervals_PHYSICAL")
    bins=source_data("FigS10",t.R/"R03_UL94_Fixed_Probability_Reliability_Bins.csv","_UL94_Calibration")
    source_data("FigS10",t.F/"F02_Research_Model_Interval_Evaluation.csv","_Interval_Methods")
    fig, ax = grid(1,3,(10.2,3.4))
    ax[0].plot([0,1],[0,1],ls="--",lw=.7,c=GRAY)
    for i,(scene, group) in enumerate(bins.groupby("Scenario")):
        ax[0].scatter(group.Mean_Frozen_Probability,group.Observed_V0_Fraction,s=15+2*group.N,color=COLORS[i],
                      label=SCENES.get(scene,"Mixed descriptive"))
    ax[0].set(xlabel="Mean external probability",ylabel="Observed V-0 fraction",xlim=(0,1),ylim=(0,1.04))
    ax[0].legend(loc="lower right",frameon=False,fontsize=7)
    panel(ax[0],"a  UL-94 calibration")
    p=intervals.loc[intervals.Scenario.eq(t.UNKNOWN)&intervals.Scope.eq("Modified")&
                    intervals.Task.isin([x for x in t.CORE if x!="UL94_V0"])]
    labels=p.Task.map(t.TASK_NAMES)
    ax[1].bar(labels,p.Scored_N,color="#cbd6dc",label="Scored")
    ax[1].bar(labels,p.Covered_Eligible_N,color=BLUE,label="Interval available")
    ax[1].tick_params(axis="x",rotation=30)
    ax[1].legend(frameon=False,fontsize=7)
    panel(ax[1],"b  Empirical interval availability")
    ax[1].set_ylabel("Modified prediction rows")
    vals=p.PICP
    valid=vals.notna().to_numpy()
    x=np.arange(len(vals))
    ax[2].scatter(x[valid],vals[valid],c=TEAL,s=28)
    for k in x[~valid]:
        ax[2].text(k,.14,"NA",ha="center",va="center",fontsize=8,color=GRAY)
    ax[2].set(xticks=x,xticklabels=labels,ylim=(0,1.04),ylabel="PICP among available intervals")
    ax[2].tick_params(axis="x",rotation=30)
    panel(ax[2],"c  Observed interval coverage")
    output("FigS10",fig)


def diagnostics(bound):
    eligible = bound[["Task","Historical_OOF_N","Historical_Group_B_N","Historical_OOF_Model_ID","Historical_OOF_Protocol_ID",
                      "Model_ID","Model_SHA256","Raw_And_Selected_Ordered_Feature_Contract_JSON"]]
    data("FigS4",eligible)
    fig,ax=grid(1,1,(7.1,3.2))
    x=np.arange(len(eligible))
    ax[0].bar(x,eligible.Historical_Group_B_N,color=TEAL)
    ax[0].set(xticks=x,xticklabels=eligible.Task.map(t.TASK_NAMES),ylabel="Independent Group-B groups")
    ax[0].tick_params(axis="x",rotation=36)
    panel(ax[0],"Frozen model task support across historical OOF rosters")
    output("FigS4",fig)
    dummy=source_data("FigS5",t.M/"M05_Dummy_Model_Comparison.csv","_Dummy")
    formal=source_data("FigS5",t.R/"R03_Formal_Y_Scrambling_Status.csv","_YScrambling")
    fig,ax=grid(1,2,(8.9,3.4))
    part=dummy.loc[dummy.Scope.eq("Pooled_OOF") & dummy.Reference_Type.eq("Research_Archived_Outers") &
                   dummy.Task.isin(t.CORE)].drop_duplicates("Task")
    labels=part.Task.map(t.TASK_NAMES)
    ax[0].barh(labels,part.Gain_Over_Dummy_Primary,color=BLUE)
    ax[0].axvline(0,lw=.8,c=GRAY)
    ax[0].set_xlabel("Archived OOF primary score minus Dummy")
    panel(ax[0],"a  Matched Dummy diagnostic")
    ax[1].axis("off")
    ax[1].text(.02,.80,"b  Formal Y-scrambling",weight="semibold",transform=ax[1].transAxes)
    ax[1].text(.02,.60,f"{int(formal.Formal_Repeats.sum())} formal repetitions across {len(formal)} final tasks.\n"
                         "No formal permutation p-values.",transform=ax[1].transAxes,linespacing=1.5)
    output("FigS5",fig)
    learning=source_data("FigS6",t.M/"M05_Learning_Curve_Summary.csv")
    tasks=list(learning.Task.unique())
    fig,ax=grid(2,4,(10.5,5.2))
    for i,task in enumerate(tasks):
        g=learning.loc[learning.Task.eq(task)].sort_values("Actual_Train_Groups_Mean")
        ax[i].errorbar(g.Actual_Train_Groups_Mean,g.Score_Mean,yerr=g.Score_SD,fmt="o-",c=BLUE,lw=.8,ms=3,capsize=2)
        ax[i].set(xlabel="Training Group-B count",ylabel="Macro-F1" if task=="UL94_V0" else "R²")
        panel(ax[i],t.TASK_NAMES[task])
    for a in ax[len(tasks):]:
        a.axis("off")
    output("FigS6",fig)
    bde=source_data("FigS7",t.A/"M04_BDE_Inherited_Pairing.csv","_Paired_Increment")
    source_data("FigS7",t.PX/"PX02_Record_BDE_Mapping.csv","_Source_Provenance")
    fig,ax=grid(1,2,(8.6,4))
    for i,(score, metric_name) in enumerate([("R2","Δ pooled R²"),("Macro_F1","Δ pooled Macro-F1")]):
        part=bde.loc[bde.Primary_Metric.str.replace("-","_",regex=False).eq(score) & bde.Scope.eq("Common_Cohort")]
        labels=part.Task.map(t.TASK_NAMES)+" / "+part.Cohort
        y=np.arange(len(part))
        ax[i].scatter(part.Delta_Primary,y,c=BLUE,s=18)
        for x,row in enumerate(part.itertuples(index=False)):
            if np.isfinite(row.Primary_Delta_CI95_Low) and np.isfinite(row.Primary_Delta_CI95_High):
                ax[i].hlines(x,row.Primary_Delta_CI95_Low,row.Primary_Delta_CI95_High,color=TEAL,lw=1)
        ax[i].set(yticks=y,yticklabels=labels,xlabel=metric_name)
        ax[i].axvline(0,c=GRAY,lw=.75)
        panel(ax[i],["a  Regression BDE increment","b  Classification BDE increment"][i])
    output("FigS7",fig)


def draw_molecule(ax, smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid frozen canonical SMILES")
    Chem.Kekulize(mol, clearAromaticFlags=True)
    rdDepictor.Compute2DCoords(mol)
    conf=mol.GetConformer()
    Chem.WedgeMolBonds(mol,conf)
    pos=conf.GetPositions()[:,:2]
    for bond in mol.GetBonds():
        a,b=pos[[bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()]]
        d=b-a
        normal=np.array([-d[1],d[0]])/np.linalg.norm(d)
        direct=bond.GetBondDir()
        if direct==Chem.BondDir.BEGINWEDGE:
            ax.add_patch(Polygon([a,b+normal*.13,b-normal*.13],closed=True,color="#202326"))
            continue
        if direct==Chem.BondDir.BEGINDASH:
            for f in np.linspace(.12,.98,7):
                center=a+f*d
                ends=np.array([center-normal*.13*f,center+normal*.13*f])
                ax.plot(ends[:,0],ends[:,1],c="#202326",lw=.55)
            continue
        order=int(bond.GetBondTypeAsDouble())
        for off in ([0] if order==1 else [-.085,.085] if order==2 else [-.12,0,.12]):
            ends=np.array([a,b])+off*normal
            ax.plot(ends[:,0],ends[:,1],c="#202326",lw=.8,solid_capstyle="round")
    for atom in mol.GetAtoms():
        element=atom.GetSymbol()
        if element=="C" and atom.GetFormalCharge()==0 and atom.GetIsotope()==0:
            continue
        charge=atom.GetFormalCharge()
        h=atom.GetTotalNumHs()
        element=f"{atom.GetIsotope() or ''}{element}"+("H"+(str(h) if h>1 else "") if h else "")
        if charge:
            element+=f"{abs(charge) if abs(charge)>1 else ''}{'+' if charge>0 else '−'}"
        ax.text(*pos[atom.GetIdx()],element,ha="center",va="center",fontsize=7.6,color="#17191b",
                bbox=dict(pad=.25,facecolor="white",edgecolor="none"))
    ax.set_xlim(pos[:,0].min()-.34,pos[:,0].max()+.34)
    ax.set_ylim(pos[:,1].min()-.37,pos[:,1].max()+.37)
    ax.set_aspect("equal")
    ax.axis("off")


def candidates(library, summary, ranks):
    subset=ranks.loc[ranks.Objectives.eq(3)].merge(library[["Structure_ID","Source_Class","Candidate_ID","Candidate_Name",
                 "Canonical_SMILES","Stereo_Unspecified_Count"]],on="Structure_ID",validate="many_to_one")
    all_rank=ranks.merge(library[["Structure_ID","Candidate_ID","Source_Class"]],on="Structure_ID",validate="many_to_one")
    data("Fig9",all_rank)
    fig,ax=grid(2,2,(8.6,6.3))
    for i,(flow,p) in enumerate(subset.groupby("Flux_kW_m2")):
        for source,g in p.groupby("Source_Class"):
            ax[i].scatter(g.PHRR,g.THR,c=SOURCE_COLOR[source],label=SOURCE_CLASS[source],s=14,alpha=.64)
        front=p.loc[p.Pareto_Layer.eq(1)]
        ax[i].scatter(front.PHRR,front.THR,edgecolors="#1b2126",facecolors="none",s=42,lw=.8,label="First Pareto layer")
        ax[i].set(xlabel="Predicted PHRR (kW/m²)",ylabel="Predicted THR (MJ/m²)")
        panel(ax[i],f"{chr(97+i)}  Three objectives, {flow:g} kW/m²")
    ax[0].legend(frameon=False,fontsize=7,ncols=2)
    for i,flux in enumerate(sorted(all_rank.Flux_kW_m2.unique()),start=2):
        p=all_rank.loc[all_rank.Flux_kW_m2.eq(flux)&all_rank.Pareto_Layer.eq(1)]
        tab=p.groupby(["Objectives","Source_Class"]).size().unstack(fill_value=0)
        colors=[SOURCE_COLOR[x] for x in tab.columns]
        tab.columns=[SOURCE_CLASS[x] for x in tab.columns]
        tab.plot.bar(stacked=True,ax=ax[i],color=colors,rot=0)
        ax[i].set(xlabel="Number of objectives",ylabel="Structures in first Pareto layer")
        panel(ax[i],f"{chr(97+i)}  Front composition, {flux:g} kW/m²")
        if ax[i].legend_:
            if i==2:
                ax[i].legend(frameon=False,fontsize=7)
            else:
                ax[i].legend_.remove()
    output("Fig9",fig)
    top=subset.loc[subset.Top10_With_Ties]
    common=top.groupby("Structure_ID").Flux_kW_m2.nunique()
    common=set(common[common.eq(2)].index)
    assert len(common)==6
    view=top.loc[top.Structure_ID.isin(common)].sort_values(["Flux_kW_m2","Competition_Rank","Candidate_ID"])
    data("Fig10",view)
    t.save(view,t.TABLES/"Table3_Three_Objective_Common_Top10.csv")
    fig,ax=grid(2,3,(8.9,5.1))
    for i,(_,a,b) in enumerate((sid,g.sort_values("Flux_kW_m2").iloc[0],g.sort_values("Flux_kW_m2").iloc[1])
                  for sid,g in view.groupby("Structure_ID",sort=False)):
        draw_molecule(ax[i],a.Canonical_SMILES)
        ax[i].set_title(f"{a.Candidate_ID}\nRank {int(a.Competition_Rank)} at 35 / {int(b.Competition_Rank)} at 50 kW/m²")
    output("Fig10",fig)
    cohort=source_data("FigS11",t.R/"M09B_Ranking_Cohort_And_Exclusion_Counts.csv","_Six_Screening_Contract_Counts")
    p=summary.groupby(["Source_Class","Included_In_Formal_Pareto_Screen"]).size().unstack(fill_value=0)
    p=p.rename(columns={False:"Excluded",True:"Screened"}).reset_index()
    data("FigS11",p,"_Source_Class")
    fig,ax=grid(1,2,(8.5,3.9))
    p["Source_Class"]=p.Source_Class.map(SOURCE_CLASS)
    p.plot.barh(x="Source_Class",y=["Screened","Excluded"],stacked=True,color=[TEAL,"#cbd6dc"],ax=ax[0])
    ax[0].set(xlabel="Unique structures",ylabel="")
    ax[0].legend(frameon=False)
    panel(ax[0],"a  Library and admitted structures")
    counts=cohort.groupby("Objectives",sort=False)["Full_Observed_AD_Support"].max()
    rows=pd.DataFrame({"Gate":["Joint library","Formal screen","Complete joint AD","Complete interval support"],
                       "Unique_Structures":[len(summary),int(summary.Included_In_Formal_Pareto_Screen.sum()),
                                            int(counts.max()),int(cohort.Full_Width_Support.max())]})
    data("FigS11",rows,"_Funnel")
    ax[1].barh(rows.Gate,rows.Unique_Structures,color=[BLUE,TEAL,"#cbd6dc","#cbd6dc"])
    ax[1].invert_yaxis()
    for i,n in enumerate(rows.Unique_Structures):
        ax[1].text(n+4,i,str(n),va="center",fontsize=8)
    ax[1].set(xlabel="Unique structures",xlim=(0,510))
    panel(ax[1],"b  Support after admission")
    output("FigS11",fig)
    stable=source_data("FigS14",t.R/"M09B_Ranking_Stability.csv")
    stable=stable.loc[stable.Comparison.str.endswith("_vs_50")].copy()
    stable["Objectives"]=[a.split("_")[0].rsplit("-",1)[-1] for a in stable.Comparison]
    fig,ax=grid(1,1,(6.9,3.1))
    stable.set_index("Objectives")[["Top10_Jaccard","Top20_Jaccard","Front_Jaccard"]].rename(columns={
        "Top10_Jaccard":"Top 10","Top20_Jaccard":"Top 20","Front_Jaccard":"First Pareto layer"}).plot.bar(
        ax=ax[0],rot=0,color=[BLUE,TEAL,AMBER])
    ax[0].set(xlabel="Number of objectives",ylabel="Jaccard overlap",ylim=(0,1.04))
    ax[0].legend(frameon=False)
    panel(ax[0],"Rank-set overlap between 35 and 50 kW/m²")
    output("FigS14",fig)


def external_figures(points, perf):
    data("FigS12",points)
    fig,ax=grid(2,3,(9.8,6.2))
    for i,task in enumerate(t.CORE):
        p=points.loc[points.Task.eq(task)&points.Role.eq("Modified")]
        if task=="UL94_V0":
            for k,(scenario,g) in enumerate(p.groupby("Scenario")):
                x=g.Observed+(k-.5)*.14
                ax[i].scatter(x,g.Probability_Positive,s=14,color=COLORS[k],alpha=.65)
            ax[i].axhline(.5,ls="--",lw=.7,c=GRAY)
            ax[i].set(xticks=[0,1],xticklabels=["non-V-0","V-0"],xlabel="Observed class",ylabel="Frozen V-0 probability",ylim=(-.03,1.03))
        else:
            marks(ax[i],p.Observed,p.Prediction)
            for k,(scenario,g) in enumerate(p.groupby("Scenario")):
                ax[i].scatter(g.Observed,g.Prediction,s=14,color=COLORS[k],label=SCENES[scenario],alpha=.68)
            ax[i].set(xlabel=f"Observed ({t.UNITS[task]})",ylabel=f"Predicted ({t.UNITS[task]})")
        name = p.loc[p.Scenario.eq(t.UNKNOWN)]
        score=perf.loc[perf.Task.eq(task),"Value"].iloc[0]
        unit="Macro-F1" if task=="UL94_V0" else "R²"
        panel(ax[i],f"{t.TASK_NAMES[task]}   {unit}={score:.3f}   n={len(name)}")
    handles,labels=ax[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=2,frameon=False,
               fontsize=7*fig.get_figwidth()/(147/25.4))
    output("FigS12",fig)
    pieces=source_data("FigS13",t.R/"R03_Residual_And_Bland_Altman_Per_Key.csv","_Cases")
    stats=source_data("FigS13",t.R/"R03_Final_External_Reliability_Statistics.csv","_Stratum_Statistics")
    regression=[x for x in t.CORE if x!="UL94_V0"]
    fig,ax=grid(len(regression),2,(8.3,11.2))
    for i,task in enumerate(regression):
        p=pieces.loc[pieces.Task.eq(task)&pieces.Scenario.eq(t.UNKNOWN)&pieces.Role.eq("Modified")]
        row=stats.loc[stats.Task.eq(task)&stats.Scenario.eq(t.UNKNOWN)&stats.Scope.eq("Modified")].iloc[0]
        residual=p.Residual_Prediction_Minus_Observed
        ax[2*i].scatter(p.Observed,residual,c=BLUE,s=15,alpha=.68)
        ax[2*i].axhline(0,c=GRAY,lw=.7,ls="--")
        ax[2*i].set(xlabel=f"Observed ({t.UNITS[task]})",ylabel="Prediction − observed")
        panel(ax[2*i],f"{t.TASK_NAMES[task]} residual")
        ax[2*i+1].scatter(p.BA_Pair_Mean,residual,c=BLUE,s=15,alpha=.68)
        for col,style in [("BA_Bias","-"),("BA_Lower_Agreement","--"),("BA_Upper_Agreement","--")]:
            val=row[col]
            if np.isfinite(val):
                ax[2*i+1].axhline(val,c=AMBER,lw=.75,ls=style)
        ax[2*i+1].set(xlabel=f"Mean of observed and predicted ({t.UNITS[task]})",ylabel="Prediction − observed")
        panel(ax[2*i+1],f"{t.TASK_NAMES[task]} Bland–Altman")
    output("FigS13",fig)
