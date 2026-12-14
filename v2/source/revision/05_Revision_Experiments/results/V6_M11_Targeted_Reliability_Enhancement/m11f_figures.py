"""Publication artwork and reusable data, with provenance on each source table."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from m11_common import HERE, M09, M10, TASKS, UNITS, table, save, use, rel, receipt, checkpoint

BLUE, AMBER, TEAL, GRAY, RED = "#214e78", "#b46526", "#287c73", "#6b7680", "#a6403a"
LABEL = {"LOI":"LOI","PHRR":"PHRR","THR":"THR","UL94_V0":"UL94 V-0","Tg":"DMA Tg",
         "TS_MPa":"Tensile strength","Char_yield":"CY700","FS_MPa":"Flexural strength",
         "Delta_LOI":"ΔLOI","Delta_PHRR":"ΔPHRR","Delta_THR":"ΔTHR","Delta_CY":"ΔCY"}
MAP = []
CAPTIONS = []
DATA_FILES = []
plt.rcParams.update({"font.family":"Arial","font.size":9,"axes.titlesize":10,"axes.labelsize":9,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,
                     "legend.fontsize":8,"pdf.fonttype":42,"savefig.facecolor":"white",
                     "xtick.labelsize":8,"ytick.labelsize":8})


def inputs(name):
    path=HERE/name
    return table(path).assign(Figure_Source=rel(path))


def figure(key, placement, caption, fig, frames):
    outputs=[]
    for suffix,frame in frames.items():
        data=save(f"Figure_Data/{key}{suffix}.csv",frame)
        outputs.append(data.relative_to(HERE).as_posix())
    DATA_FILES.extend(outputs)
    (HERE/"Figures").mkdir(exist_ok=True)
    png,pdf=(f"Figures/{key}.{ext}" for ext in ("png","pdf"))
    fig.savefig(HERE/png,dpi=600)
    fig.savefig(HERE/pdf,metadata={"Title":key,"CreationDate":None,"ModDate":None})
    plt.close(fig)
    MAP.append(dict(Figure_ID=key,Proposed_Placement=placement,PNG=png,PDF=pdf,
                    Figure_Source_Data=" | ".join(outputs),Reproduction_Code="m11f_figures.py",
                    Caption="M11F_English_Figure_Captions.md",Original_M10_Artifacts_Changed=False))
    CAPTIONS.append((key,caption))


def grid(rows,cols,size):
    fig,ax=plt.subplots(rows,cols,figsize=size,layout="constrained",squeeze=False)
    return fig,ax.ravel()


def titled(ax,title):
    ax.set_title(title,loc="left",weight="semibold")
    ax.grid(axis="y",alpha=.16)
    ax.set_axisbelow(True)


def y_scrambling():
    rows=inputs("M11A_YScrambling_Null_Distribution.csv")
    p=inputs("M11A_YScrambling_P_Values.csv")
    fig,axs=grid(2,2,(7.2,5.1))
    for ax,task in zip(axs,("LOI","PHRR","THR","UL94_V0")):
        values=rows[rows.Task.eq(task)]
        diagnostic=p[p.Task.eq(task)].iloc[0]
        obs=diagnostic.Observed_Primary
        if int(diagnostic.Formal_Effective_Repeats)>0:
            values=values[values.Statistical_Status.eq("Formal_Exchangeable_Null")]
            title="Formal permutation null"
        else:
            values=values[~values.Kind.eq("Observed_Fixed_Model")]
            title="Exploratory only"
        assert len(values)
        ax.hist(values.Pooled_Primary,bins=25,color=BLUE,alpha=.77)
        ax.axvline(obs,c=AMBER,lw=1.55,label=f"Observed {obs:.3f}")
        ax.set(xlabel="Pooled OOF Macro-F1" if task=="UL94_V0" else "Pooled OOF R²",ylabel="Replicates")
        titled(ax,f"{LABEL[task]} · {len(values)} perturbations")
        ax.legend(frameon=False,loc="upper left",title=title,title_fontsize=7)
    figure("M11F1_Label_Perturbation","SI Fig. S5 companion panel",
           "Frozen five-fold diagnostic and archived perturbation scores. Bars show the actual exploratory "
           "distribution where no scientifically defensible exchangeability design was established. The line "
           "shows the fixed diagnostic on the unperturbed outcomes. These distributions do not estimate inferential p-values.",
           fig,{"":rows,"_Summary":p})


def learning():
    rows=inputs("M11A_Learning_Curve_Evaluation.csv")
    fig,axs=grid(2,4,(10,5.0))
    for ax,(task,df) in zip(axs,rows.groupby("Task",sort=False)):
        df=df.sort_values("Actual_Train_Groups_Mean")
        ax.errorbar(df.Actual_Train_Groups_Mean,df.Score_Mean,yerr=df.Score_SD,c=BLUE,marker="o",ms=3,lw=.9,capsize=2)
        ax.hlines(df.Score_Mean,df.Actual_Train_Groups_Min,df.Actual_Train_Groups_Max,color=GRAY,alpha=.58,lw=.9)
        final=df.iloc[-1]
        tail=final.Last_Step_Signed_Gain
        if pd.notna(tail):
            ax.text(.03,.06,f"Last step {tail:+.3f}",transform=ax.transAxes,fontsize=8,color=GRAY)
        ax.set(xlabel="Training groups",ylabel="Macro-F1" if task=="UL94_V0" else "R²")
        titled(ax,LABEL.get(task,task))
    for ax in axs[rows.Task.nunique():]:
        ax.axis("off")
    figure("M11F2_Group_Learning_Curves","SI Fig. S6 replacement candidate",
           "Training Group-B count versus score on reused held outer folds. Horizontal segments show "
           "the actual training-group count range and vertical bars show the descriptive score SD across fold/subsample runs. "
           "The last signed score increment is descriptive and does not test a plateau.",
           fig,{"":rows})


def parity():
    rows=inputs("M11B_No_Baseline_OOF_Predictions.csv")
    metrics=inputs("M11B_Route_Replay_Performance.csv")
    fig,axs=grid(2,3,(9.9,6.4))
    for ax,task in zip(axs,TASKS):
        df=rows[rows.Task.eq(task)]
        if df.empty:
            ax.text(.5,.5,"No verified route replay",ha="center",transform=ax.transAxes)
        else:
            native=df.Prediction_Provenance.str.contains("native|reused",case=False,regex=True)
            low=min(df.Y_Pred.min(),df.Y_True.min())
            high=max(df.Y_Pred.max(),df.Y_True.max())
            ax.plot([low,high],[low,high],c=GRAY,lw=.8)
            for role,c in ((~native,BLUE),(native,AMBER)):
                ax.scatter(df.loc[role,"Y_True"],df.loc[role,"Y_Pred"],s=13,c=c,alpha=.55,linewidths=0)
            ax.text(.04,.94,f"n={len(df)} · groups={df.Group_B.nunique()}",va="top",transform=ax.transAxes,fontsize=8)
        ax.set(xlabel=f"Observed ({UNITS[task]})",ylabel=f"Route OOF ({UNITS[task]})")
        titled(ax,LABEL[task])
    axs[5].axis("off")
    axs[5].legend(handles=[Line2D([],[],marker="o",c=BLUE,lw=0,label="Measured baseline withheld"),
                           Line2D([],[],marker="o",c=AMBER,lw=0,label="Native no-baseline OOF"),
                           Line2D([],[],c=GRAY,lw=1,label="Parity")],
                  loc="center",frameon=False)
    figure("M11F3_No_Baseline_OOF","New SI figure adjacent to external parity",
           "No-measured-baseline outputs from the corresponding frozen outer-training models on held-out modified records. "
           "Blue points withhold independently stored matched baselines at prediction. Orange denotes original no-baseline evidence. "
           "These internal route diagnostics do not replace the frozen original OOF or establish prospective performance.",
           fig,{"":rows,"_Statistics":metrics})


def intervals():
    rows=inputs("M11C_PICP_MPIW_Evaluation.csv")
    primary=rows[(rows.Conditions=="All_Conditions") & (rows.Material=="Modified")
                 & (rows.Evidence_Cohort=="Combined_Qualified_Route")
                 & rows.Scope.isin(["Pooled_Fold_Holdouts","DOI_Source_Clusters"])]
    fig,axs=grid(2,3,(9.5,5.7))
    for ax,task in zip(axs,TASKS):
        df=primary[primary.Task.eq(task)].set_index("Scope")
        flags=["Pooled_Fold_Holdouts","DOI_Source_Clusters"]
        positions=np.arange(2)
        for x,flag,c in zip(positions,flags,[BLUE,TEAL]):
            if flag in df.index and pd.notna(df.at[flag,"PICP_Row"]):
                val=df.at[flag,"PICP_Row"]
                width=df.at[flag,"MPIW_Row"]
                n=int(df.at[flag,"With_Interval_N"])
                ax.bar(x,val,color=c,width=.48)
                ax.text(x,.06,f"n={n}",ha="center",color="white" if val>.2 else c,fontsize=8)
                ax.text(x,1.035,f"MPIW {width:.2f}",ha="center",color=c,fontsize=8)
            else:
                ax.text(x,.06,"NA",ha="center",color=GRAY)
        ax.set(xlim=(-.6,1.6),ylim=(0,1.14),xticks=positions,xticklabels=["Held groups","Literature"],ylabel="PICP (rows)")
        ax.axhline(.9,ls=":",lw=.8,c=GRAY)
        titled(ax,f"{LABEL[task]} ({UNITS[task]})")
    axs[5].axis("off")
    axs[5].text(.03,.55,"Dotted line: 0.90 reference\n\nMPIW is in each endpoint’s units.\nNA indicates insufficient evidence.",
                transform=axs[5].transAxes,linespacing=1.4,fontsize=9)
    figure("M11F4_Empirical_Interval_Evaluation","New SI figure alongside prediction intervals",
           "Row coverage and mean interval width for the modified no-measured-baseline route. Internal evaluation "
           "uses disjoint Group-B subsets from the same original held outer fold. Literature coverage is a descriptive "
           "transfer of widths from the pooled route. Condition-specific estimates, calibration sizes and Group-B or publication "
           "cluster coverage are supplied in the data. The dotted line denotes the 0.90 reference, with no guaranteed coverage.",
           fig,{"":primary,"_All_Conditions_And_Cohorts":rows})


def ad():
    rows=inputs("M11D_Dimensional_Counts_Figure_Data.csv")
    dimensions=["Descriptor_Space","Physical_Input_Distance","Same_Role_Morgan","Murcko_Scaffold",
                "Formulation_And_Role","Curing_And_Test","Route_And_Independent_Groups"]
    short=["Desc.","Physical","Morgan","Murcko","Role","Cure/test","Route"]
    states=["In_Domain","Domain_Warning","Out_of_Domain","Missing_Evidence"]
    cohorts=list(rows.Evidence_Cohort.unique())
    fig,axs=grid(len(cohorts),1,(9.3,max(4.0,3.34*len(cohorts))))
    for ax,cohort in zip(axs,cohorts):
        values=rows[rows.Evidence_Cohort.eq(cohort)].copy()
        values["Panel"]=values.Task.map(LABEL).fillna(values.Task)+" · "+values.Heat_Flux_kW_m2.astype(str).str.replace(
            "Same prediction at 35 and 50","both",regex=False).str.replace(r"\.0$","",regex=True)
        values["Percent_In"]=values.In_Domain/values[states].sum(axis=1)*100
        matrix=values.pivot(index="Panel",columns="Dimension",values="Percent_In").reindex(columns=dimensions)
        im=ax.imshow(matrix.fillna(0),vmin=0,vmax=100,cmap="Blues",aspect="auto")
        data=values.set_index(["Panel","Dimension"])
        for i,panel in enumerate(matrix.index):
            for j,dimension in enumerate(dimensions):
                if (panel,dimension) not in data.index:
                    ax.text(j,i,"NA",ha="center",va="center",fontsize=7,c=GRAY)
                    continue
                props=data.loc[(panel,dimension)]
                totals="/".join(str(int(props[s])) for s in states)
                ax.text(j,i,totals,ha="center",va="center",fontsize=7,
                        c="white" if props.Percent_In>58 else "#202326")
        ax.set(yticks=np.arange(len(matrix)),yticklabels=matrix.index,xticks=np.arange(len(short)),xticklabels=short)
        ax.set_title(cohort.replace("_"," "),loc="left",weight="semibold")
    fig.colorbar(im,ax=list(axs),shrink=.8,label="In-domain evidence (%)")
    figure("M11F5_Multidimensional_AD","New SI figure alongside component AD",
           "Cell counts are In Domain / Domain Warning / Out of Domain / Missing Evidence among the 248 screened "
           "structures per endpoint and heat-flux scenario. Colour denotes the In Domain percentage for each dimension. "
           "The additional reference cohort is shown separately where signed compatibility permits. The frozen final F03 "
           "decision, the 149 role alerts and the 215 excluded structures keep their original status. Dimension-level "
           "support does not confirm experimental material role or joint candidate reliability.",
           fig,{"":rows})


def ranking():
    rows=inputs("M11E_Top_K_Stability.csv")
    rows["Comparison_Label"]=rows.Objective_Set.str.replace("Sensitivity-","",regex=False).str.replace(
        "Primary-","",regex=False).str.replace("Tradeoff-","",regex=False)+" obj. · "+rows.Flux_kW_m2.astype(str)+r" kW m$^{-2}$"
    scenarios=["UL94_M09_A","UL94_M09_B","LOI_Family_A","PHRR_Family_A","Tg_Family_A","TS_Family_A",
               "Joint_Family_A","Joint_Family_B","Joint_Cone_Tradeoff_A","Priority_Conservative","Priority_Optimistic"]
    show=rows[rows.Scenario.isin(scenarios)]
    fig,axs=grid(1,3,(10.8,6.3))
    for i,(ax,field,label) in enumerate(zip(axs,("Top10_Jaccard","Top20_Jaccard","Front_Jaccard"),
                                            ("Top 10 overlap","Top 20 overlap","First Pareto layer overlap"))):
        matrix=show.pivot(index="Scenario",columns="Comparison_Label",values=field).reindex(scenarios)
        colormap=plt.get_cmap("Blues").copy()
        colormap.set_bad("#e5e8ea")
        im=ax.imshow(matrix,vmin=0,vmax=1,cmap=colormap,aspect="auto")
        for r in range(len(matrix)):
            for c in range(len(matrix.columns)):
                v=matrix.iloc[r,c]
                ax.text(c,r,"NA" if pd.isna(v) else f"{v:.2f}",ha="center",va="center",fontsize=7,
                        color="white" if np.isfinite(v) and v>.65 else "#23272a")
        ax.set(xticks=np.arange(len(matrix.columns)),xticklabels=matrix.columns,
               yticks=np.arange(len(matrix)),yticklabels=[s.replace("_"," ") for s in matrix.index] if i==0 else [])
        ax.tick_params(axis="x",labelrotation=55)
        if i!=0:
            ax.tick_params(axis="y",length=0)
        ax.set_title(label,loc="left",weight="semibold")
    fig.colorbar(im,ax=list(axs),shrink=.78,label="Jaccard overlap")
    figure("M11F6_Pareto_And_TopK_Stress","New SI figure adjacent to M10 ranking sensitivity",
           "Jaccard agreement with the unchanged frozen rankings under selected predeclared deterministic stresses. Full "
           "scenario results include Spearman rank agreement, Top 10 and Top 20 with ties, actual Pareto membership and "
           "missing endpoint support. Chemical-family signs are dependence proxies and do not represent a joint "
           "predictive distribution or probabilities of ranking or experimental success.",
           fig,{"":show,"_All_Scenarios":rows})


def fig9():
    rows=inputs("M11E_Fig9_Frozen_Pareto_Source.csv")
    fig,axs=grid(1,2,(8.0,3.55))
    for ax,(flux,df) in zip(axs,rows.groupby("Flux_kW_m2")):
        pts=ax.scatter(df.PHRR,df.LOI,c=df.UL94_V0,s=15,cmap="viridis",norm=Normalize(0,1),alpha=.74,linewidths=0)
        front=df[df.Pareto_Layer.eq(1)]
        assert len(front)==df.In_First_Pareto.sum()
        ax.scatter(front.PHRR,front.LOI,facecolors="none",edgecolors=RED,s=48,lw=.85,
                   label="First Pareto layer")
        ax.set(xlabel=r"Predicted PHRR (kW m$^{-2}$)",ylabel="Predicted LOI (vol %)")
        titled(ax,rf"{int(flux)} kW m$^{{-2}}$ · {len(front)} in layer 1")
    axs[1].legend(frameon=False,loc="lower right")
    fig.colorbar(pts,ax=list(axs),shrink=.86,label="Frozen UL94 V-0 probability")
    figure("M11F7_Fig9_Three_Objective_Screen","Main Fig. 9 replacement candidate",
           "Frozen three-objective screening under the TPD-based 3 wt% formulation at 35 and 50 kW m⁻². "
           "Each panel plots the original 248 calculated candidate outputs. Red outlines identify actual Pareto layer 1 "
           "for low PHRR, high LOI and high calibrated UL94 V-0 probability. All points are computational. The frozen "
           "ranks and physical support decisions remain unchanged.",
           fig,{"":rows})


def probability():
    bins=inputs("M11C_UL94_Frozen_Probability_Bins.csv")
    stats=inputs("M11C_UL94_Frozen_Probability_Reliability.csv")
    fig,axs=grid(1,2,(7.5,3.5))
    for ax,(scope,ds) in zip(axs,bins[bins.Material.eq("All")].groupby("Evaluation")):
        ax.plot([0,1],[0,1],c=GRAY,lw=.8)
        used=ds[ds.N>0]
        ax.scatter(used.Mean_Probability,used.Observed_V0_Fraction,s=15+2*np.sqrt(used.N)*3,c=BLUE)
        m=stats[(stats.Evaluation==scope)&(stats.Material=="All")].iloc[0]
        ax.text(.04,.93,f"n={m.N}  Brier {m.Brier:.3f}  ECE {m.ECE_10:.3f}",va="top",transform=ax.transAxes,fontsize=8)
        ax.set(xlabel="Mean calibrated V-0 probability",ylabel="Observed V-0 frequency",
               xlim=(-.025,1.025),ylim=(-.03,1.04),xticks=np.linspace(0,1,6),yticks=np.linspace(0,1,6))
        titled(ax,"Literature" if "Literature" in scope else "Historical research OOF")
    figure("M11F8_UL94_Frozen_Calibration","New SI probability reliability panel",
           "Decile reliability of the existing UL94 calibration for historical OOF and no-measured-baseline literature. "
           "Marker area increases with bin sample size. ECE uses ten fixed equal-width bins in both sets. "
           "Point probabilities have no reported per-candidate confidence interval.",
           fig,{"":bins,"_Metrics":stats})


def molecules():
    src=M10/"M10D_Final_Candidate_Evidence_Grades.csv"
    rows=table(src)
    rows=rows[rows.Common_Primary_Top10.eq(True)].sort_values("Candidate_ID")
    assert len(rows)==6 and rows.Structure_ID.is_unique
    use(M10/"m10e_figures.py")
    use(M10/"m10e_tables.py")
    sys.path.insert(0,str(M10))
    from m10e_figures import draw_molecule
    fig,axs=grid(2,3,(9.8,5.2))
    for ax,row in zip(axs,rows.itertuples(index=False)):
        draw_molecule(ax,row.Canonical_SMILES)
        ax.set_title(f"{row.Candidate_ID} · stereochemistry pending" if row.Unassigned_Stereo
                     else row.Candidate_ID,fontsize=9)
    wanted=["Structure_ID","Candidate_ID","Candidate_Name","Canonical_SMILES","Unassigned_Stereo",
            "Frozen_Material_Role","Role_Evidence_Grade","Rank_3_35","Rank_3_50","Experiment_Use"]
    figure("M11F9_Priority_Structure_Panel","SI structure artwork",
           "Vector chemical graphs rendered from canonical SMILES with RDKit coordinates for the six shared original "
           "Top-10 three-objective structures. No stereochemical assignments or experimental material roles are inferred.",
           fig,{"":rows[wanted].assign(Figure_Source=rel(src))})


def main():
    for work in (y_scrambling,learning,parity,intervals,ad,ranking,fig9,probability,molecules):
        work()
    for table_name, placement in (
        ("M11A_YScrambling_P_Values.csv","SI permutation audit table"),
        ("M11A_Learning_Curve_Evaluation.csv","SI learning-curve statistics"),
        ("M11B_Route_Replay_Performance.csv","SI same-route OOF comparison"),
        ("M11C_PICP_MPIW_Evaluation.csv","SI coverage and width by condition"),
        ("M11D_AD_Before_After_Comparison.csv","SI per-candidate applicability-domain data"),
        ("M11E_Top_K_Stability.csv","SI rank stress comparison"),
    ):
        use(HERE/table_name)
        MAP.append(dict(Figure_ID=table_name,Proposed_Placement=placement,PNG="",PDF="",
                        Figure_Source_Data=table_name,Reproduction_Code="See phase checkpoint and inputs",
                        Caption="",Original_M10_Artifacts_Changed=False))
    mapping=save("M11F_Figure_Table_Update_Mapping.csv",MAP)
    caption=HERE/"M11F_English_Figure_Captions.md"
    caption.write_text("# M11 suggested English figure captions\n\n"+
                       "\n\n".join(f"## {key}\n\n{body}" for key,body in CAPTIONS)+"\n",encoding="utf-8")
    names=[mapping.name,caption.name,receipt("F").name,*DATA_FILES]
    pairs=[row for row in MAP if row["PNG"]]
    for row in pairs:
        names.extend([row["PNG"],row["PDF"]])
    checkpoint("F",names,Artwork_Pairs=len(pairs),Formal_M09_Changes=0,Formal_Fits=0,Model_Uses=0)
    print(f"Rendered and checkpointed {len(pairs)} resolution-matched figure pairs.")


if __name__=="__main__":
    main()
