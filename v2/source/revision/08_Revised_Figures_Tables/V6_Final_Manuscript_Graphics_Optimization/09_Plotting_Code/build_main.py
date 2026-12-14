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

RELEASE = Path(__file__).resolve().parents[1]
ROOT = RELEASE.parents[2]
RESULTS = ROOT / "revision/05_Revision_Experiments/results"
M10 = RESULTS / "V6_M10_Synthesis_Feasibility_and_Final_Scientific_Release"
M11 = RESULTS / "V6_M11_Targeted_Reliability_Enhancement"
M04 = RESULTS / "V6_M04_M08_Final_Scientific_Validation/M04_Information_Source_Ablation"
FIG = RELEASE / "01_Main_Text_Figures"
DATA = RELEASE / "08_Figure_Source_Data/Main"
MAP = RELEASE / "10_Captions_And_Mapping"
QC = RELEASE / "11_Quality_Control"
for path in (FIG, DATA, MAP, QC):
    path.mkdir(parents=True, exist_ok=True)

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


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(path, base=ROOT):
    return path.relative_to(base).as_posix()


def checked_csv(path):
    reference = HASHES.get(relative(path))
    assert reference and reference == digest(path), path
    return pd.read_csv(path, encoding="utf-8-sig")


HASHES = {}
for path in [M10 / "Artifacts_SHA256.csv", M10 / "Protected_Input_Registry.csv",
             M11 / "Artifacts_SHA256.csv", M04 / "M04_Artifacts_SHA256.csv"]:
    rows = pd.read_csv(path, encoding="utf-8-sig")
    for row in rows.itertuples():
        before = HASHES.setdefault(row.Path, row.SHA256)
        assert before == row.SHA256, row.Path

RECORDS, SOURCES, FONT_QC, CONSISTENCY = [], [], [], []


def source(frame, filename, sources, purpose):
    destination = DATA / f"{filename}.csv"
    frame.to_csv(destination, encoding="utf-8-sig", index=False)
    for src in sources:
        hash_value = digest(src)
        assert hash_value == HASHES[relative(src)], src
        SOURCES.append(dict(Artifact=relative(destination, RELEASE), Source=relative(src),
                            Source_SHA256=hash_value, Output_Rows=len(frame), Purpose=purpose))
    return relative(destination, RELEASE)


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
                        Code="09_Plotting_Code/build_main.py", Caption=caption, archive_IDs=ids,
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
    oof_src=M10/"Publication_Data/Research_evaluation/Figure_Research_OOF_Points.csv"
    summary_src=M10/"Final_12_Model_Performance.csv"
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


def forest(ax, data, axis_title, groups, col, low, high):
    for j,(frame,offset,mark,color,name) in enumerate(groups):
        xs=frame[col]
        y=frame["Plot_Row"]+offset
        ax.hlines(y,frame[low],frame[high],color=color,lw=1.15,alpha=.75)
        ax.scatter(xs,y,c=color,s=28,marker=mark,edgecolor="white",linewidth=.35,zorder=4,label=name)
    ax.set(yticks=range(len(data)),yticklabels=data,xlabel=axis_title,ylim=(len(data)-.55,-.55))
    ax.axvline(0,color=GRAY,lw=.6,ls="--")
    ax.grid(axis="y",color="#E1E5E7",lw=.45)
    ax.set_axisbelow(True)


def figure_three():
    effect_src=M10/"Publication_Data/Information_ablation/M04_Paired_Effects.csv"
    baseline_src=M10/"Publication_Data/Information_ablation/M04_Baseline_Increment.csv"
    arm_src=M10/"Publication_Data/Information_ablation/M04_Performance.csv"
    feature_src=M04/"M04_Feature_Arm_Registry.csv"
    effects=checked_csv(effect_src)
    baseline=checked_csv(baseline_src)
    arms=checked_csv(arm_src)
    features=checked_csv(feature_src)
    tasks=(*REG,"UL94_V0")
    subset=effects[effects.Task.isin(tasks)&effects.Arm_B.eq("Combined")].copy()
    subset["Plot_Row"]=subset.Task.map(dict(zip(tasks,range(len(tasks)))))
    assert len(subset)==2*len(tasks) and subset.Valid_Bootstrap_Draws.min()>0
    fig,axes=canvas(3,1,8.75,gridspec_kw={"height_ratios":[1.65,1.5,1.02]})
    core=[
        (subset[subset.Arm_A.eq("Conditions-only")],-.15,"o",NAVY,"Add molecular structure"),
        (subset[subset.Arm_A.eq("Molecular-only")],.15,"D",TEAL,"Add formulation, elements and conditions"),
    ]
    forest(axes[0],[LABEL[t]+("†" if t=="UL94_V0" else "") for t in tasks],
           "Change in pooled R² or Macro-F1†",core,"Delta_Primary","Delta_Primary_CI95_Lower","Delta_Primary_CI95_Upper")
    panel(axes[0],"a","Information-source increments")
    axes[0].set_ylim(len(tasks)+.35,-.55)
    axes[0].legend(loc="lower center",ncol=2,frameon=False,columnspacing=1,
                   handlelength=1.1,labelspacing=.15,borderpad=.22)
    baseline_plot=baseline[baseline.Delta_R2_B_minus_A.notna()].copy()
    assert len(baseline_plot)==10
    for i,(scenario,title,marker,color) in enumerate((("Historical_Conditional","Historical matched baseline","s",NAVY),
                                                      ("Strict_Preknown","Strict-preknown baseline","D",ORANGE)),start=1):
        block=baseline_plot[baseline_plot.Scenario.eq(scenario)].copy()
        block["Plot_Row"]=np.arange(len(block))
        baseline_plot.loc[block.index,"Plot_Row"]=block["Plot_Row"]
        forest(axes[i],[f"{LABEL[t]} (n = {int(n)})" for t,n in zip(block.Task,block.Records)],
               "Change in pooled R² with baseline",[(block,0,marker,color,title)],"Delta_R2_B_minus_A",
               "Delta_Primary_CI95_Lower","Delta_Primary_CI95_Upper")
        panel(axes[i],chr(97+i),title)
    finish(3,fig,"Paired information-source and baseline ablation","M10 Fig6",
           [source(subset,"Figure_3_Information_Source_Plot",[effect_src],"Displayed paired effects"),
            source(baseline_plot,"Figure_3_Baseline_Increment_Plot",[baseline_src],"Ten qualifying baseline comparisons"),
            source(effects,"Figure_3_All_Paired_Information_Source",[effect_src],"All tasks and held-roster feature contrasts"),
            source(baseline,"Figure_3_All_Baseline_Evidence",[baseline_src],"All baseline scenarios including missing results"),
            source(arms,"Figure_3_Diagnostic_Arm_Performance",[arm_src],"Complete fixed diagnostic arm performance"),
            source(features,"Figure_3_Diagnostic_Feature_Registry",[feature_src],"Ordered features including defined elemental descriptors")],
           "Paired information and baseline contrasts on shared held Group-B evaluation records. Points give pooled score differences and lines give "
           "archived 95% group-resampling intervals. (a) Combined minus conditions-only measures the added molecular feature block. "
           "Combined minus molecular-only measures the joint addition of formulation, theoretical elemental composition and recorded conditions. "
           "The dagger denotes Macro-F1, with R² used for the regression tasks. The fixed ExtraTrees diagnostics have their own identities. "
           "(b,c) Baseline increments come from separate archived same-roster diagnostics under historical matched and strict-preknown contracts. "
           "The strict-preknown PHRR interval is broad and shown in full. Sample counts refer to each paired roster.",
           "E-08b | E-08c | R2-04 | R3-02","Results, information-source and baseline ablations",
           "Elemental composition is part of the conditions block. An isolated elemental increment is unavailable. Archived baseline comparison is a separate protocol.")


def figure_four():
    f04=M10/"Publication_Data/Research_evaluation/F04_Final_Model_SHAP_And_Contribution_Evidence.csv"
    f05=M10/"Publication_Data/Research_evaluation/F05_Final_Structure_Edit_Response.csv"
    raw=checked_csv(f04)
    edits=checked_csv(f05)
    shap=raw[raw.Method.eq("Exact reused whole-function grouped raw Shapley")].copy()
    assert shap.Task.eq("UL94_V0").all() and len(shap)==16
    comp=raw.loc[raw.Task.eq("PHRR")&raw.Method.eq("Prediction-component arithmetic")&
                 raw.Context.eq("F04_signed_Matched")].copy()
    assert len(comp)==2 and comp.Weight.sum()==1 and comp.Offset.nunique()==1
    total=comp.Weighted_Contribution.sum()
    pieces=pd.DataFrame(dict(Term=["Baseline offset",*comp.Component,"Issued prediction"],
                             Value=[comp.Offset.iloc[0],*(comp.Weight*comp.Restored_Signal_Net_Offset),total]))
    assert np.isclose(pieces.Value.iloc[:3].sum(),total)
    paired=edits[edits.Task.eq("LOI")&edits.Delta_B_Minus_A.notna()].copy()
    assert len(paired)==7
    fig,axes=canvas(3,1,7.1)
    names={
        "FR_structure_and_formulation":"FR structure and formulation",
        "Curing_agent_identity":"Curing-agent identity",
        "Curing_process_and_preparation":"Curing process and preparation",
        "Planned_test_conditions":"Planned test conditions"}
    for j,(feature,display) in enumerate(names.items()):
        block=shap[shap.Feature_Block.eq(feature)].sort_values("Reference_Record_ID")
        axes[0].scatter(block.Value,j+np.linspace(-.17,.17,len(block)),s=28,c=BLUE,marker="o",
                        linewidths=.4,edgecolors=NAVY)
    axes[0].set(yticks=range(len(names)),yticklabels=names.values(),ylim=(3.55,-.55),
                xlabel="Grouped Shapley contribution to V-0 probability")
    axes[0].axvline(0,c=GRAY,lw=.7,ls="--")
    panel(axes[0],"a",f"UL94 V-0 finite probe panel (n = {shap.Reference_Record_ID.nunique()})")
    color=[GRAY,BLUE,TEAL,NAVY]
    axes[1].barh(pieces.Term,pieces.Value,color=color,height=.48)
    for i,value in enumerate(pieces.Value):
        axes[1].text(value+18 if value>0 else value-18,i,f"{value:.1f}",va="center",
                     ha="left" if value>0 else "right",fontsize=8)
    axes[1].set(xlabel="PHRR component arithmetic (kW/m²)",xlim=(-420,1060))
    axes[1].invert_yaxis()
    axes[1].axvline(0,c=GRAY,lw=.7,ls="--")
    panel(axes[1],"b","Matched PHRR example (DOPO_EP_0004)")
    paired=paired.sort_values("Pair_ID")
    axes[2].vlines(paired.Pair_ID,0,paired.Delta_B_Minus_A,color=BLUE,lw=1.2)
    axes[2].scatter(paired.Pair_ID,paired.Delta_B_Minus_A,c=NAVY,s=29,zorder=3)
    cartesian(axes[2],"Paired edit identifier","Change in LOI (vol %)")
    axes[2].axhline(0,c=GRAY,lw=.7,ls="--")
    panel(axes[2],"c","Frozen prediction response to structure edits")
    finish(4,fig,"Explanations and molecular edit responses","M10 Fig7 | M10 FigS9",
           [source(raw,"Figure_4_Interpretation_Complete",[f04],"All interpretation methods with signed scope"),
            source(shap,"Figure_4_UL94_Grouped_Shapley",[f04],"Exact grouped Shapley only on finite UL94 probe panel"),
            source(comp,"Figure_4_PHRR_Example_Components",[f04],"Matched PHRR component receipt"),
            source(pieces,"Figure_4_PHRR_Component_Arithmetic",[f04],"Baseline offset and signed weighted components"),
            source(edits,"Figure_4_All_Structure_Edit_Pairs",[f05],"Qualifying and unavailable paired responses for all endpoints"),
            source(paired,"Figure_4_LOI_Paired_Response",[f05],"Displayed approved edit pairs and LOI shifts")],
           "Three distinct interpretation outputs from frozen models. (a) Signed grouped Shapley values for four finite probes of the calibrated "
           "UL94 V-0 prediction function. Each point is a probe contribution. (b) Prediction-component arithmetic for one documented matched "
           "PHRR route. Baseline offset plus the two weighted restored responses yields the issued prediction. (c) Edited minus original LOI "
           "prediction under each pair’s preserved recipe. Molecular comparisons describe model response within those settings. "
           "The full endpoint and method scopes are recorded in the accompanying source tables.",
           "R1-05 | R3-02 | R3-12","Results, feature interpretation and design rationale",
           "Grouped Shapley is limited to the calibrated UL94 probe set. The plotted associations do not establish a causal mechanism.")


def figure_five():
    external_src=M10/"Publication_Data/Final_literature_scores/R03_Final_Research_External_Predictions.csv"
    scenario_src=M10/"Publication_Data/Final_literature_scores/R03_Final_Scenario_Performance.csv"
    m10_summary_src=M10/"Final_External_Scenario_Performance.csv"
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


def figure_six():
    src=M11/"M11E_Fig9_Frozen_Pareto_Source.csv"
    frame=checked_csv(src)
    assert len(frame)==496 and frame.Structure_ID.nunique()==248 and frame.Scenario_ID.nunique()==1
    assert not frame.duplicated(["Structure_ID","Flux_kW_m2"]).any()
    assert frame.In_First_Pareto.eq(frame.Pareto_Layer.eq(1)).all()
    assert frame.groupby("Flux_kW_m2").In_First_Pareto.sum().to_dict()=={35.:21,50.:19}
    assert frame.UL94_V0.between(0,1).all()
    fig,axes=canvas(1,2,3.1,sharex=True,sharey=True)
    lo,hi=frame.PHRR.min(),frame.PHRR.max()
    pad=(hi-lo)*.04
    low_y,high_y=frame.LOI.min(),frame.LOI.max()
    ypad=(high_y-low_y)*.05
    for i,(flux,ax) in enumerate(zip((35,50),axes)):
        values=frame[frame.Flux_kW_m2.eq(flux)]
        front=values[values.In_First_Pareto]
        sc=ax.scatter(values.PHRR,values.LOI,c=values.UL94_V0,s=12,cmap="cividis",
                      norm=mpl.colors.Normalize(0,1),alpha=.86,linewidths=0)
        ax.scatter(front.PHRR,front.LOI,s=29,facecolors="none",edgecolors=ORANGE,lw=.85,zorder=5)
        cartesian(ax,"PHRR (kW/m²)","LOI (vol %)" if i==0 else "")
        ax.set(xlim=(lo-pad,hi+pad),ylim=(low_y-ypad,high_y+ypad))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        panel(ax,chr(97+i),f"{flux} kW/m²   {len(front)} in layer 1")
    axes[1].legend(handles=[Line2D([],[],ls="",marker="o",markerfacecolor="none",
                                  markeredgecolor=ORANGE,label="First Pareto layer")],
                   loc="lower right",frameon=True,facecolor="white",edgecolor="none",handlelength=1)
    bar=fig.colorbar(sc,ax=list(axes),shrink=.82,pad=.03,ticks=[0,.25,.5,.75,1])
    bar.set_label("Predicted V-0 probability",size=10)
    bar.solids.set_rasterized(False)
    finish(6,fig,"Frozen three-objective dual-flux screening","M11F7 | original Fig9",
           [source(frame,"Figure_6_Frozen_Three_Objective_Ranking",[src],"Frozen predictions, common roster and original ranking")],
           "Exploratory three-objective screen for 248 registered structures in the fixed TPD-based 3 wt% formulation "
           "at (a) 35 and (b) 50 kW/m². Color shows the frozen calibrated V-0 probability. Outlines identify the original first Pareto "
           "layer for low PHRR, high LOI and high V-0 probability. The axes and color scale are shared. "
           "No screened structure has complete joint applicability-domain support.",
           "E-08b | R1-05 | R2-03 | R3-08","Results, three-objective exploratory screening",
           "Frozen computational ranking. Scope, incomplete applicability-domain support and stress-test sensitivity require separate interpretation.")


def main():
    figures_one_two()
    figure_three()
    figure_four()
    figure_five()
    figure_six()
    for rows,path in [(RECORDS,MAP/"Main_Figure_Records.csv"),
                      (SOURCES,DATA/"Main_Data_Provenance.csv"),
                      (FONT_QC,QC/"Main_Font_And_Resolution.csv"),
                      (CONSISTENCY,QC/"Main_Value_Readback.csv")]:
        pd.DataFrame(rows).to_csv(path,encoding="utf-8-sig",index=False)
    print(f"Validated {len(RECORDS)} PNG/PDF pairs, {len(CONSISTENCY)} scientific checks and {len(SOURCES)} source links.")


if __name__ == "__main__":
    main()
