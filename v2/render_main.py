"""Regenerate figures 1–6 from frozen M10/M11 results without model execution."""
from pathlib import Path
import hashlib
from math import isclose

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image
import pypdfium2 as pdfium
from sklearn.metrics import (
    accuracy_score, auc, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, mean_absolute_error,
    precision_recall_curve, precision_score, r2_score, recall_score,
    roc_auc_score, roc_curve,
)

import sys
BASE=Path(sys.argv[1]).resolve()
RELEASE=Path(sys.argv[2]).resolve()
ROOT=RELEASE
M10=BASE
FIG=RELEASE
FIG.mkdir(exist_ok=False,parents=True)
WIDTH_MM = 147
DPI = 600
BLUE, NAVY, MUTED, TEAL, ORANGE = "#416C8C", "#15334A", "#507181", "#39726B", "#9B541C"
GRAY, BLACK = "#777E83", "#182026"
LABEL = dict(LOI="LOI", PHRR="PHRR", THR="THR", Tg="DMA Tg", TS_MPa="TS", FS_MPa="FS",
             Char_yield="CY700", UL94_V0="UL94 V-0")
UNITS = dict(LOI="vol %", PHRR="kW/m²", THR="MJ/m²", Tg="°C", TS_MPa="MPa", FS_MPa="MPa")
REG = tuple(UNITS)
SCENARIO = "B_Research_No_Measured"

FONTS = {style: findfont(FontProperties(family="Arial", weight=style), fallback_to_default=False)
         for style in ("normal", "bold", "semibold")}
assert all("arial" in Path(path).stem.lower() for path in FONTS.values()), FONTS
mpl.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.labelsize": 10, "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
    "axes.labelcolor": BLACK, "text.color": BLACK, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "legend.fontsize": 9, "pdf.fonttype": 42,
    "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.unicode_minus": True,
})



def checked_csv(p):return pd.read_csv(p)
def relative(p,*args):return p.name
def source(df,name,*args):return name
CONSISTENCY=[]
FONT_QC=[]
RECORDS=[]
def verify_value(figure, cohort, metric, value, reference):
    equal = isclose(float(value), float(reference), abs_tol=2e-11, rel_tol=2e-11)
    CONSISTENCY.append(dict(Figure=figure, Cohort=cohort, Metric=metric, Calculated=value,
                            Frozen_Reference=reference, Status="Pass" if equal else "Fail"))
    assert equal, (figure, cohort, metric, value, reference)


def canvas(rows, cols, height, **kwargs):
    f, axs = plt.subplots(rows, cols, figsize=(WIDTH_MM / 25.4, height), squeeze=False,
                          layout="constrained", **kwargs)
    f.get_layout_engine().set(h_pad=.045, w_pad=.055, hspace=.075, wspace=.045)
    return f, axs.ravel()


def panel(ax, letter, title):
    ax.set_title(f"({letter}) {title}", loc="left", fontweight="bold", pad=6,fontsize=11)


def cartesian(ax, xlabel, ylabel, bounded=False):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(axis="both", length=3, width=.55)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E5E7", lw=.55)
    if bounded:
        ax.set(xlim=(-.012,1.012), ylim=(-.012,1.035), xticks=[0,.25,.5,.75,1],
               yticks=[0,.25,.5,.75,1])


def finish(num, fig, title, old, data, caption, ids, place, limits):
    name = f"Figure_{num}"
    pdf, png = FIG/f"{name}.pdf", FIG/f"{name}.png"
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels, annotations = [], []
    tick_labels = set()
    displayed_ticks = set()
    for ax in fig.axes:
        labels.extend(t.get_fontsize() for t in (ax.xaxis.label, ax.yaxis.label)
                      if t.get_visible() and t.get_text())
        for axis in (ax.xaxis, ax.yaxis):
            ticks = axis.get_major_ticks()+axis.get_minor_ticks()
            lower,upper=sorted(axis.get_view_interval())
            for tick in ticks:
                tick_labels.update((tick.label1,tick.label2))
                if lower-1e-10 <= tick.get_loc() <= upper+1e-10:
                    displayed_ticks.update((tick.label1,tick.label2))
    for t in fig.findobj(mpl.text.Text):
        if (not (t.get_visible() and t.get_text())
                or (t in tick_labels and t not in displayed_ticks)):
            continue
        font = findfont(t.get_fontproperties(), fallback_to_default=False)
        assert "arial" in Path(font).stem.lower(), (name, font)
        box = t.get_window_extent(renderer)
        assert box.x0 >= -1 and box.y0 >= -1 and box.x1 <= fig.bbox.width+1 and box.y1 <= fig.bbox.height+1, (
            name,t.get_text(),box.bounds,fig.bbox.bounds)
        annotations.append(t.get_fontsize())
    assert min(labels) >= 10 and min(annotations) >= 8
    fig.savefig(pdf, metadata={"Title": title, "Creator": "V6 frozen-data figure builder",
                                "CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=DPI)
    plt.close(fig)
    with pdfium.PdfDocument(pdf) as doc:
        assert len(doc) == 1
        p = doc[0]
        width_pt, height_pt = p.get_size()
        assert abs(width_pt*25.4/72 - WIDTH_MM) < .01
        pdf_text = p.get_textpage().get_text_range()
        assert len(pdf_text) > 20
        if num in (1,5):
            assert "Observed" in pdf_text
        assert not list(p.get_objects(filter=[3])), name
    with Image.open(png) as im:
        w,h = im.size
        dpi = im.info.get("dpi", ())
        assert w in (3472,3473) and all(abs(x-600)<.2 for x in dpi)
        assert im.getpixel((0,0))[:3] == (255,255,255)
    with Image.open(png) as im:
        im.verify()
    RECORDS.append(dict(ID=f"Figure {num}", Title=title, Old_ID=old, PDF=relative(pdf,RELEASE),
                        PNG=relative(png,RELEASE), Data=" | ".join(data),
                        Code="09_Plotting_Code/build_main.py", Caption=caption, Mapping_IDs=ids,
                        Placement=place, Limitations=limits))
    FONT_QC.append(dict(ID=f"Figure {num}", PDF=relative(pdf,RELEASE), Font="Arial",
                        Font_File=FONTS["normal"], Bold_Font_File=FONTS["bold"],
                        PDF_Width_mm=width_pt*25.4/72, PDF_Height_mm=height_pt*25.4/72,
                        Axis_Title_Min_pt=min(labels), Other_Text_Min_pt=min(annotations),
                        DPI_x=dpi[0], DPI_y=dpi[1], Pixels_Width=w, Pixels_Height=h,
                        PDF_Content="Native vector lines, markers and text", Background="White",
                        Font_Resolution_And_Bounds="Pass"))


def regression(y, pred):
    return dict(N=len(y), R2=r2_score(y,pred), MAE=mean_absolute_error(y,pred),
                RMSE=np.sqrt(np.mean((np.asarray(pred)-np.asarray(y))**2)),
                Bias=np.mean(np.asarray(pred)-np.asarray(y)))


def reliability(y, p, n_bins):
    positions = np.minimum(np.floor(p*n_bins).astype(int),n_bins-1)
    frame = pd.DataFrame(dict(Bin=positions+1, Observed=y, Probability=p))
    bins = frame.groupby("Bin").agg(N=("Observed","size"), Observed_Fraction=("Observed","mean"),
                                    Mean_Probability=("Probability","mean")).reset_index()
    bins["Bins_Total"] = n_bins
    bins["Bin_Start"] = (bins.Bin-1)/n_bins
    bins["Bin_End"] = bins.Bin/n_bins
    ece = (bins.N * (bins.Observed_Fraction-bins.Mean_Probability).abs()).sum()/len(y)
    return bins, ece


def classification(y, p, threshold=.5):
    y,p = np.asarray(y,int), np.asarray(p,float)
    pred = (p>=threshold).astype(int)
    assert set(np.unique(y)) == {0,1} and np.all((p>=0)&(p<=1))
    cm = confusion_matrix(y,pred,labels=[0,1])
    stats = dict(N=len(y), V0=int(y.sum()), Non_V0=int((1-y).sum()), Threshold=threshold,
                 TN=cm[0,0], FP=cm[0,1], FN=cm[1,0], TP=cm[1,1],
                 Macro_F1=f1_score(y,pred,average="macro"), Accuracy=accuracy_score(y,pred),
                 Balanced_Accuracy=balanced_accuracy_score(y,pred), ROC_AUC=roc_auc_score(y,p),
                 Brier=brier_score_loss(y,p))
    classes, curves, bins = [], [], []
    for cl, label in [(1,"V-0"),(0,"non-V-0")]:
        is_class = (y==cl).astype(int)
        probability = p if cl else 1-p
        prediction = (pred==cl).astype(int)
        class_stats = dict(Class=label, Positive_N=int(is_class.sum()),
                           Precision=precision_score(is_class,prediction),
                           Recall=recall_score(is_class,prediction),
                           F1=f1_score(is_class,prediction),
                           Brier=brier_score_loss(is_class,probability))
        pre,rec,thresholds=precision_recall_curve(is_class,probability)
        class_stats.update(AP=average_precision_score(is_class,probability),
                           PR_AUC_Trapezoid=auc(rec,pre))
        curves.append(pd.DataFrame(dict(Class=label, Recall=rec, Precision=pre,
                                        Probability_Threshold=np.r_[thresholds,np.nan])))
        classes.append(class_stats)
    for n_bins in (5,10):
        block, ece = reliability(y,p,n_bins)
        bins.append(block)
        stats[f"ECE_{n_bins}_equal_width"] = ece
    stats.update(AP=classes[0]["AP"], PR_AUC_Trapezoid=classes[0]["PR_AUC_Trapezoid"])
    assert isclose(classes[0]["Brier"],classes[1]["Brier"],abs_tol=1e-15)
    return stats, pd.DataFrame(classes), pd.concat(curves), pd.concat(bins)


def parity(ax, frame, y, p, unit, literature=False):
    lo,hi = min(frame[y].min(),frame[p].min()),max(frame[y].max(),frame[p].max())
    pad=(hi-lo)*.065
    lo,hi=lo-pad,hi+pad
    ax.plot([lo,hi],[lo,hi],ls="--",lw=.75,c=GRAY,zorder=1)
    if literature:
        for role, marker, color in (("Neat","s",ORANGE),("Modified","o",NAVY)):
            q = frame[frame.Role.eq(role)]
            ax.scatter(q[y],q[p],s=25,c=color,marker=marker,linewidths=.4,edgecolors="white",zorder=3)
    else:
        for role,col,m in [('Modified',BLUE,'o'),('Neat','#C37941','s'),('Unassigned',GRAY,'D')]:
            q=frame[frame.Frozen_Material_Role.fillna('Unassigned')==role]
            ax.scatter(q[y],q[p],marker=m,s=13 if m=='o' else 18,alpha=.72,edgecolors=col,facecolors=col if m!='D' else 'none',linewidth=.6 if m=='D' else .15,label=role,zorder=3)
    cartesian(ax, f"Observed ({unit})",f"Predicted ({unit})")
    ax.set(xlim=(lo,hi),ylim=(lo,hi),aspect="equal")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))


def boxes(ax, stats):
    values=np.array([[stats["TN"],stats["FP"]],[stats["FN"],stats["TP"]]])
    for i,j in np.ndindex(values.shape):
        intensity=values[i,j]/values.max()
        col=mpl.colormaps["Blues"](.14+.62*intensity)
        ax.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=col,edgecolor="white",lw=1))
        ax.text(j,i,f"{values[i,j]}\n{values[i,j]/values[i].sum():.1%}",ha="center",va="center",fontsize=11,
                color="white" if intensity>.73 else BLACK)
    labels=["non-V-0","V-0"]
    ax.set(xlim=(-.5,1.5),ylim=(1.5,-.5),xticks=(0,1),yticks=(0,1),aspect="equal",
           xticklabels=labels,yticklabels=labels,xlabel="Predicted class",ylabel="Observed class")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def pr_panel(ax, rows, classes):
    styles=(("V-0",NAVY,"-",.62),("non-V-0",ORANGE,"--",.48))
    for cls,color,style,alpha in styles:
        df=rows[rows.Class.eq(cls)]
        info=classes[classes.Class.eq(cls)].iloc[0]
        ax.plot(df.Recall, df.Precision,c=color,ls=style,lw=1.25,
                label=f"{cls} AP {info.AP:.4f}")
        ax.axhline(info.Prevalence,c=color,ls=":",lw=.6,alpha=alpha)
    cartesian(ax,"Recall","Precision",True)
    ax.legend(frameon=False,loc="lower left",labelspacing=.3,handlelength=1.3)


def figures_one_two():
    oof_src=M10/"Research_evaluation/Figure_Research_OOF_Points.csv"
    summary_src=M10/"Figures/Tables/Final_12_Model_Performance.csv"
    oof=checked_csv(oof_src)
    summary=checked_csv(summary_src).set_index("Task")
    assert oof.Model_ID.eq(oof.Task.map(summary.Historical_OOF_Model_ID)).all()
    oof["Final_Research_Model_ID"]=oof.Task.map(summary.Model_ID)
    oof["Final_Research_Model_SHA256"]=oof.Task.map(summary.Model_SHA256)
    fig,axes=canvas(3,2,8.05)
    parts, metrics = [], []
    for i,(task,ax) in enumerate(zip(REG,axes)):
        part=oof[oof.Task.eq(task)].copy()
        assert part.Record_ID.is_unique
        scores=regression(part.Target,part.Prediction)
        verify_value(1,task,"N",scores["N"],summary.loc[task,"Historical_OOF_N"])
        for field in ("R2","MAE","RMSE"):
            verify_value(1,task,field,scores[field],summary.loc[task,field])
        folds = [r2_score(df.Target,df.Prediction) for _,df in part.groupby("Outer_Fold")]
        verify_value(1,task,"Outer-fold R2 mean",np.mean(folds),summary.loc[task,"Historical_Fold_Mean"])
        sd=summary.loc[task,"Historical_Fold_SD"]
        assert any(np.isclose(np.std(folds,ddof=ddof),sd,atol=2e-11,rtol=2e-11) for ddof in (0,1))
        parts.append(part)
        metrics.append(dict(Task=task, Groups=part.Group_B_ID.nunique(),
                            Five_Fold_Mean=np.mean(folds),Frozen_Five_Fold_SD=sd,**scores))
        parity(ax,part,"Target","Prediction",UNITS[task])
        panel(ax,chr(97+i),f"{LABEL[task]}   R² {scores['R2']:.4f}  n = {len(part)}")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",frameon=False,ncols=3)
    finish(1,fig,"Group-separated regression performance","M10 Fig3",
           [source(pd.concat(parts),"Figure_1_Out_Of_Fold_Points",[oof_src,summary_src],"Six task rosters with Neat EP retained"),
            source(pd.DataFrame(metrics),"Figure_1_Regression_Metrics",[oof_src,summary_src],"Pooled and five-fold metrics")],
           "Group-held out-of-fold regression predictions for (a) LOI, (b) PHRR, (c) THR, (d) DMA Tg, (e) tensile strength and (f) flexural strength. "
           "The baseline-inclusive evaluation retains Neat EP. Dashed lines mark equality. Panel R² values pool the individual out-of-fold predictions. "
           "Five-fold means and standard deviations are reported separately in Table 1.",
           "E-03 | E-04 | E-05 | E-08a | R3-01","Results, internal regression performance",
           "Panel statistics are pooled across held folds. Conditions and routes differ across records.")

    part=oof[oof.Task.eq("UL94_V0")].copy()
    assert len(part)==580 and part.Record_ID.is_unique and part.Score_Kind.eq("calibrated_probability").all()
    s,byclass,pr,bins=classification(part.Target,part.Score)
    assert np.array_equal(part.Prediction,(part.Score>=.5).astype(int))
    byclass["Prevalence"]=byclass.Positive_N/s["N"]
    for field in ("TN","FP","FN","TP","Macro_F1","AP","PR_AUC_Trapezoid","ROC_AUC","Brier","ECE_5_equal_width"):
        verify_value(2,"UL94 OOF",field,s[field],summary.loc["UL94_V0",field])
    fpr,tpr,thresholds=roc_curve(part.Target,part.Score)
    roc=pd.DataFrame(dict(False_Positive_Rate=fpr,True_Positive_Rate=tpr,Probability_Threshold=thresholds))
    fig,axes=canvas(2,2,5.65)
    boxes(axes[0],s)
    panel(axes[0],"a",f"Confusion matrix\nn = {len(part)}   Threshold 0.50")
    axes[1].plot(fpr,tpr,c=NAVY,lw=1.35)
    axes[1].plot((0,1),(0,1),c=GRAY,lw=.7,ls="--")
    cartesian(axes[1],"False positive rate","True positive rate",True)
    panel(axes[1],"b",f"V-0 ROC\nAUC {s['ROC_AUC']:.4f}")
    pr_panel(axes[2],pr,byclass)
    panel(axes[2],"c","Precision–recall")
    axes[3].plot((0,1),(0,1),c=GRAY,lw=.7,ls="--")
    b5=bins[bins.Bins_Total.eq(5)]
    axes[3].scatter(b5.Mean_Probability,b5.Observed_Fraction,s=14+b5.N*.22,c=BLUE,
                    edgecolors=NAVY,linewidths=.45)
    cartesian(axes[3],"Mean V-0 probability","Observed V-0 fraction",True)
    panel(axes[3],"d",f"Probability calibration\nBrier {s['Brier']:.4f}   ECE (5) {s['ECE_5_equal_width']:.4f}")
    finish(2,fig,"UL94 V-0 internal classification","M10 Fig5",
           [source(part,"Figure_2_UL94_OOF",[oof_src,summary_src],"Frozen observed labels and calibrated out-of-fold probabilities"),
            source(pd.DataFrame([s]),"Figure_2_UL94_Internal_Metrics",[oof_src,summary_src],"Recomputed classification statistics"),
            source(byclass,"Figure_2_UL94_Class_Metrics",[oof_src],"Per-class Precision, Recall, F1, AP and PR trapezoid"),
            source(pr,"Figure_2_UL94_PR_Curves",[oof_src],"Precision–recall coordinates for each class"),
            source(roc,"Figure_2_UL94_ROC_Curve",[oof_src],"V-0 receiver operating characteristic"),
            source(bins,"Figure_2_UL94_Calibration_Bins",[oof_src],"Five and ten fixed equal-width probability bins")],
           "Internal UL94 V-0 evaluation on 580 baseline-inclusive Group-B outer-fold predictions. "
           "(a) Confusion matrix at the frozen 0.50 V-0 threshold. (b) ROC using the calibrated V-0 probability. "
           "(c) Precision–recall for V-0 and non-V-0. Dotted lines mark class prevalences. Average precision uses recall increments, "
           "and trapezoidal PR-AUC linearly interpolates adjacent curve coordinates. "
           "(d) Observed V-0 fraction versus mean calibrated V-0 probability in five equal-width bins. Marker area increases with bin size. "
           "Brier is the mean squared probability error and is identical after complementing both binary labels and probabilities. "
           "ECE weights each absolute mean probability versus observed V-0 frequency difference by the bin fraction. Five- and ten-bin results are tabulated separately.",
           "E-03 | E-04 | E-05 | E-08a | E-08b | R3-01 | R3-07","Results, internal UL94 performance",
           "Post-hoc uncertainty for this fixed evaluation and per-record probability intervals are not established.")


def figure_five():
    external_src=M10/"Final_literature_scores/R03_Final_Research_External_Predictions.csv"
    scenario_src=M10/"Final_literature_scores/R03_Final_Scenario_Performance.csv"
    m10_summary_src=M10/"Figures/Tables/Final_external_all_scopes.csv"
    raw=checked_csv(external_src)
    registered=checked_csv(scenario_src).loc[lambda x:x.Scenario.eq(SCENARIO)&x.Scope.eq("All_Legal")].set_index("Task")
    m10_summary=checked_csv(m10_summary_src).loc[lambda x:x.Scenario.eq(SCENARIO)&x.Scope.eq("All_Legal")].set_index("Task")
    scenario=raw[raw.Scenario.eq(SCENARIO)].copy()
    assert len(raw)==328 and len(scenario)==202
    assert not scenario.duplicated(["DOI","Specimen_ID","Task"]).any()
    assert set(scenario.Role)=={"Neat","Modified"}
    fig,axes=canvas(2,2,6.05)
    reg_stats=[]
    for i,task in enumerate(("LOI","PHRR","THR")):
        values=scenario[scenario.Task.eq(task)]
        metrics=regression(values.Observed,values.Prediction)
        for metric in ("R2","MAE","RMSE","Bias"):
            verify_value(5,task,metric,metrics[metric],registered.at[task,metric])
            verify_value(5,task,f"M10 {metric}",metrics[metric],m10_summary.at[task,metric])
        verify_value(5,task,"N",metrics["N"],registered.at[task,"Scored_Predictions"])
        reg_stats.append(dict(Task=task, Scenario=SCENARIO, Scope="All_Legal",
                              Neat_N=int(values.Role.eq("Neat").sum()),Modified_N=int(values.Role.eq("Modified").sum()),
                              Placement="Main Figure 5" if i<2 else "SI Figure S24",**metrics))
        if i<2:
            ax=axes[i]
            parity(ax,values,"Observed","Prediction",UNITS[task],literature=True)
            panel(ax,chr(97+i),f"{task}   R² {metrics['R2']:.4f}  n = {len(values)}\nMAE {metrics['MAE']:.1f}   RMSE {metrics['RMSE']:.1f}")
    axes[0].legend(handles=[
        Line2D([],[],c=ORANGE,marker="s",ls="",markersize=5,label="Neat EP"),
        Line2D([],[],c=NAVY,marker="o",ls="",markersize=5,label="Modified EP")],
        loc="lower right",frameon=False,handlelength=1,labelspacing=.18)
    ul94=scenario[scenario.Task.eq("UL94_V0")].copy()
    assert ul94.Threshold.eq(.5).all()
    assert ul94.Probability_Positive.notna().all()
    s,classes,pr,bins=classification(ul94.Observed,ul94.Probability_Positive)
    assert np.array_equal(ul94.Prediction,(ul94.Probability_Positive>=.5).astype(int))
    for field in ("V0","Non_V0","TN","FP","FN","TP","Macro_F1","Accuracy","AP","PR_AUC_Trapezoid","Brier","ECE_5_equal_width"):
        verify_value(5,"UL94",field,s[field],registered.at["UL94_V0",field])
        verify_value(5,"UL94",f"M10 {field}",s[field],m10_summary.at["UL94_V0",field])
    verify_value(5,"UL94","N",s["N"],registered.at["UL94_V0","Scored_Predictions"])
    assert tuple(s[c] for c in ("N","V0","Non_V0","TN","FP","FN","TP"))==(37,17,20,14,6,7,10)
    s.update(Scenario=SCENARIO,Scope="All_Legal",Neat_N=int(ul94.Role.eq("Neat").sum()),
             Modified_N=int(ul94.Role.eq("Modified").sum()))
    classes["Prevalence"]=classes.Positive_N/s["N"]
    vals=classes[classes.Class.eq("V-0")].iloc[0]
    assert isclose(vals.AP,.7739463586068307,abs_tol=1e-9)
    boxes(axes[2],s)
    panel(axes[2],"c",f"UL94 V-0  n = {s['N']}\n0.50 cut   Macro-F1 {s['Macro_F1']:.4f}")
    pr_panel(axes[3],pr,classes)
    panel(axes[3],"d",f"UL94 precision–recall\nV-0 PR area {s['PR_AUC_Trapezoid']:.4f}")
    finish(5,fig,"Overall literature-based external evaluation","M10 FigS12 | primary scenario recomputed",
           [source(scenario[scenario.Task.isin(["LOI","PHRR","UL94_V0"])].assign(Scope="All_Legal"),
                   "Figure_5_Frozen_Literature_Points",[external_src],"Primary no-measured-baseline cohort. Neat and modified retained."),
            source(pd.DataFrame(reg_stats),"Figure_5_Regression_Check",[external_src,scenario_src,m10_summary_src],
                   "Recomputed primary regression metrics. THR referenced in SI."),
            source(pd.DataFrame([s]),"Figure_5_UL94_Metrics",[external_src,scenario_src,m10_summary_src],
                   "Confusion, discrimination and calibration recomputed"),
            source(classes,"Figure_5_UL94_Class_Metrics",[external_src],"Classwise Precision, Recall, F1, AP and PR-AUC"),
            source(pr,"Figure_5_UL94_PR_Curves",[external_src],"Real labels and frozen calibrated class probabilities"),
            source(bins,"Figure_5_UL94_Calibration_Bins",[external_src],"Five and ten equal-width bin probabilities separately")],
           "Literature-based evaluation without measured baseline inputs for all legally scored specimens. "
           "(a,b) Observed and predicted LOI and PHRR for Neat EP and modified EP. Dashed diagonals mark equality. "
           "(c) UL94 confusion matrix at the frozen V-0 threshold of 0.50. The 37 specimens include 17 V-0 and 20 non-V-0 labels. "
           "(d) Precision–recall curves from the observed labels and calibrated probabilities. V-0 AP and trapezoidal PR-AUC use distinct definitions. "
           "THR and the remaining endpoints appear in the Supporting Information with material and baseline strata. "
           "The source clusters and recorded development contact qualify the external evidence.",
           "E-08b | R1-05 | R3-07 | R3-09 | R3-10","Results, primary external literature evaluation",
           "Includes Neat EP. Material-stratified and retrospective matched results are in SI. Prior development contact and source clustering apply.")



from matplotlib.colors import LinearSegmentedColormap,Normalize
WIDTH=147/25.4
O=RELEASE
def g(key):return pd.read_csv(next((BASE/'Figures/Main').glob('Figure_'+key+'*')))
edit=g('4_All')
reg=pd.read_csv(BASE/'Figures/08_Figure_Source_Data/Figure_7.csv')
rank=pd.read_csv(BASE/'Reliability/M11E_Fig9_Frozen_Pareto_Source.csv')
from rdkit import Chem
from rdkit.Chem import rdDepictor
from matplotlib.patches import Polygon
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


def render_molecule(ax,smiles,font=8):
    graph=Chem.MolFromSmiles(smiles)
    assert graph is not None and Chem.MolToSmiles(graph)==smiles
    draw_molecule(ax,smiles)
    for item in ax.texts:
        item.set_fontsize(font)
        item.set_fontfamily("Arial")



figures_one_two()
figure_five()
blue='#35678d';ink='#182f41';orange='#b36531';red='#ae5149'
plt.rcParams.update({'font.size':9,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9})
def save(fig,n):
 p=O/('Figure_'+str(n))
 if n=='TOC':p=O/'07_TOC_Graphic/TOC_Graphic'
 fig.savefig(p.with_suffix('.pdf'));fig.savefig(p.with_suffix('.png'),dpi=600)
 plt.close(fig)
def title(f,y,t,x=.016):f.text(x,y,t,weight='bold',fontsize=11,color=ink,va='center')
def three():
 f=plt.figure(figsize=(WIDTH,5.52))
 tasks=['LOI','PHRR','THR','Tg','TS_MPa','FS_MPa','UL94_V0']
 i=g('3_Inf');b=g('3_Bas')
 for j,(data,order,pos,t) in enumerate([(i,tasks,[.15,.535,.81,.33],'(a)  Combined minus single-source models'),(b[b.Scenario.str.startswith('Hist')],tasks[:6]+['Char_yield'],[.125,.122,.36,.29],'(b)  Historical match'),(b[b.Scenario.str.startswith('Strict')],tasks[:3],[.625,.122,.35,.29],'(c)  Preknown baseline')]):
  title(f,[.966,.452,.452][j],t,[.018,.018,.54][j])
  ax=f.add_axes(pos);ax.axvline(0,c='#52606a',ls='--',lw=.8)
  for r in data.itertuples():
   alt=not j and r.Arm_A.startswith('Mol')
   y=order.index(r.Task)+(0 if j else .155 if alt else -.155)
   v=r.Delta_R2_B_minus_A if j else r.Delta_Primary
   ax.errorbar(v,y,xerr=[[v-r.Delta_Primary_CI95_Lower],[r.Delta_Primary_CI95_Upper-v]],fmt='s' if alt else 'o',ms=4,c=orange if alt else blue,lw=1.1,capsize=2)
  ax.set_yticks(range(len(order)),[LABEL[k] if k!='UL94_V0' else 'UL94*' for k in order]);ax.set_ylim(len(order)-.5,-.5);ax.xaxis.set_major_locator(MaxNLocator(4));ax.tick_params(axis='y',length=0)
  ax.spines['left'].set_visible(False)
  if j:ax.set_xlabel('Gain in R²')
  else:
   ax.legend([Line2D([],[],marker=m,color=c) for m,c in [('o',blue),('s',orange)]],['vs. conditions only','vs. molecules only'],loc='lower left',bbox_to_anchor=(-.04,1),ncol=2,frameon=False,borderaxespad=.1)
   f.text(.98,.956,'R² or *Macro-F1',ha='right',fontsize=9)
 save(f,3)
def four():
 f=plt.figure(figsize=(WIDTH,8.2))
 title(f,.974,'(a)  Contributions to calibrated V-0 probability')
 h=g('4_UL');p=h.pivot(index='Reference_Record_ID',columns='Feature_Block',values='Value')[h.Feature_Block.unique()]
 v=h.groupby('Reference_Record_ID')[['Reference_Score','Raw_Endpoint_Output']].first()
 assert np.allclose(v.Reference_Score+p.sum(axis=1),v.Raw_Endpoint_Output)
 for j,s in enumerate(['Probe ID','FR + mix','Curing agent','Process','Test','Ref.','Output']):
  x=[.093,.265,.43,.58,.69,.805,.925][j]
  f.text(x,.937,s,ha='center',weight='bold')
  for k,id in enumerate(p.index):
   val=([0]+list(p.loc[id])+list(v.loc[id]))[j]
   f.text(x,.91-k*.026,id if not j else f'{val:+.4f}' if j<5 else f'{val:.4f}',ha='center',fontsize=8.5,color=red if val<0 else blue if val>0 and j<5 else ink)
 title(f,.787,'(b)  Addition across the alkene introduces a second DOPO unit')
 for j,pair in enumerate(['E05','E06']):
  r=edit.query('Pair_ID==@pair').iloc[0];y=.577-j*.218
  for k,side in enumerate('AB'):
   ax=f.add_axes([.018+k*.502,y,.46,.167])
   render_molecule(ax,r['Canonical_SMILES_'+side])
   f.text(.25+k*.50,y+.173,pair+'   '+side+'   '+r['Training_Structure_'+side],ha='center',color=blue,weight='bold')
  f.text(.491,y+.071,'→',ha='center',fontsize=14)
 title(f,.322,'(c)  Predicted response at fixed formulation (B − A)')
 mat=edit.pivot(index='Pair_ID',columns='Task',values='Delta_B_Minus_A')[['LOI','PHRR','THR','UL94_V0','Tg','TS_MPa']]
 scale=mat.mul([1,-1,-1,1,1,1],axis=1)/mat.abs().max()
 ax=f.add_axes([.099,.052,.888,.196])
 cm=LinearSegmentedColormap.from_list('dir',['#e9b2ab','white','#97bed8']);cm.set_bad('#dfdfdf')
 ax.pcolormesh(np.arange(7)-.5,np.arange(8)-.5,scale,cmap=cm,vmin=-1,vmax=1)
 ax.invert_yaxis()
 ax.set_xticks(range(6),['LOI\nvol %','PHRR\nkW/m²','THR\nMJ/m²','V-0\nprobability','DMA Tg\n°C','TS\nMPa']);ax.xaxis.tick_top();ax.set_yticks(range(7),mat.index);ax.tick_params(length=0)
 for s in ax.spines.values():s.set_visible(False)
 for (i,j),x in np.ndenumerate(mat.values):
  ax.text(j,i,'NA' if np.isnan(x) else f'{x:+.4f}' if j==3 else f'{x:+.2f}',ha='center',va='center')
 f.text(.5,.016,'Blue: toward objective     Red: away from objective     Gray: unavailable     Scale per column',ha='center',fontsize=8.5)
 save(f,4)
def six():
 f=plt.figure(figsize=(WIDTH,6.75))
 cm=LinearSegmentedColormap.from_list('v',['#dadde2','#729fc1','#16476f']);norm=Normalize(0,1)
 for j,flux in enumerate([35,50]):
  a=f.add_axes([.139,.605-.421*j,.58,.302]);v=rank.query('Flux_kW_m2==@flux')
  a.scatter(v.PHRR,v.LOI,c=v.UL94_V0,cmap=cm,norm=norm,s=13,linewidths=0)
  h=v[v.Pareto_Layer==1]
  a.scatter(h.PHRR,h.LOI,s=39,facecolors='none',edgecolors=ink,lw=.8)
  h=v.set_index('Structure_ID').loc[reg.Structure_ID]
  a.scatter(h.PHRR,h.LOI,c=h.UL94_V0,s=42,marker='D',cmap=cm,norm=norm,edgecolors='#141414',lw=.8)
  z=a.inset_axes([1.05,.20,.417,.61])
  z.set(xlim=(698+60*j,846+60*j),ylim=(31.34,32.29),xticks=[],yticks=[])
  z.set_title("Common six",fontsize=9)
  a.xaxis.set_major_locator(MaxNLocator(4))
  for sp in z.spines.values():sp.set_visible(True);sp.set_color('#8199a9')
  z.scatter(h.PHRR,h.LOI,c=h.UL94_V0,s=26,marker='D',cmap=cm,norm=norm,edgecolors=ink,lw=.6)
  for i,(r,(x,y)) in enumerate(zip(h.itertuples(),[(730,32.12),(772,32.13),(714,31.72),(746,31.45),(812,31.52),(819,32.12)])):
   z.annotate('('+chr(97+i)+')',(r.PHRR,r.LOI),xytext=(x+60*j,y),arrowprops=dict(arrowstyle='-',lw=.65,color=ink,shrinkB=4),ha='center',va='center',weight='bold',bbox=dict(fc='white',ec='none',pad=.3))
  a.set(xlim=(630,1510),ylim=(27.82,33.62),ylabel='Predicted LOI (vol %)',xlabel='Predicted PHRR (kW/m²)')
  title(f,.932-.421*j,f'({["I","II"][j]})   {flux} kW/m²',.132)
  f.text(.956,.925-.421*j,f'First layer: {sum(v.Pareto_Layer==1)} of 248',ha='right')
 f.legend([Line2D([],[],marker=m,mfc='none',mec=ink,ls='none') for m in ['o','D']],['First Pareto layer','Common top ten (a–f)'],loc='upper center',ncol=2,frameon=False)
 cb=f.colorbar(plt.cm.ScalarMappable(norm,cm),cax=f.add_axes([.145,.085,.81,.017]),orientation='horizontal',label='Predicted UL94 V-0 probability')
 cb.solids.set_rasterized(False)
 save(f,6)

three()
four()
six()

