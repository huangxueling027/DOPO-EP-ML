"""Rebuild the chemistry artwork, research workflow and ACS TOC from frozen evidence."""
import hashlib
from pathlib import Path
from shutil import copyfile
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle
import pandas as pd
from PIL import Image
from rdkit import Chem

CODE=Path(__file__).resolve().parent
OUT=CODE.parent
ROOT=OUT.parents[2]
RESULTS=ROOT/"revision/05_Revision_Experiments/results"
M10=RESULTS/"V6_M10_Synthesis_Feasibility_and_Final_Scientific_Release"
M09=RESULTS/"V6_Final_Research_Model_Consolidation_and_M09_Design_Screening"
sys.path.insert(0,str(M10))
from m10e_figures import draw_molecule

WIDTH=147/25.4
FONT=Path(findfont("Arial",fallback_to_default=False))
assert "arial" in FONT.stem.lower()
BLUE="#214e78"
INK="#273847"
GRAY="#586470"
TEAL="#287c73"
AMBER="#975830"
plt.rcParams.update({"font.family":"Arial","font.size":8,"axes.titlesize":9,"axes.labelsize":10,
                     "pdf.fonttype":42,"savefig.facecolor":"white","mathtext.fontset":"custom","mathtext.rm":"Arial"})
REGISTER=[]
RECEIPTS=[]
PICK=["CAND_R2_067","CAND_R2_261","CAND_R2_086","CAND_R2_059","CAND_R2_045","CAND_R2_263"]
NEW=["V6M09A-0010","V6M09A-0024","V6M09A-0026"]


def read(path):
    with path.open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    RECEIPTS.append(dict(Path=path.relative_to(ROOT).as_posix(),SHA256=digest,Bytes=path.stat().st_size))
    return pd.read_csv(path,encoding="utf-8-sig")


def render_molecule(ax,smiles,font=8):
    graph=Chem.MolFromSmiles(smiles)
    assert graph is not None and Chem.MolToSmiles(graph)==smiles
    draw_molecule(ax,smiles)
    for item in ax.texts:
        item.set_fontsize(font)
        item.set_fontfamily("Arial")


def save(id,title,old,folder,stem,fig,frame,caption,review,place,limit):
    prefix=OUT/folder/stem
    pdf=prefix.with_suffix(".pdf")
    png=prefix.with_suffix(".png")
    fig.savefig(pdf,metadata={"Title":title,"CreationDate":None,"ModDate":None})
    fig.savefig(png,dpi=600,facecolor="white")
    plt.close(fig)
    dest=OUT/"08_Figure_Source_Data"/f"{stem}.csv"
    frame.to_csv(dest,index=False,encoding="utf-8-sig")
    REGISTER.append(dict(ID=id,Title=title,Old_ID=old,PDF=pdf.relative_to(OUT).as_posix(),PNG=png.relative_to(OUT).as_posix(),
                         Data=dest.relative_to(OUT).as_posix(),Code="09_Plotting_Code/build_chemistry.py",
                         Caption=caption,archive_IDs=review,Placement=place,Limitations=limit))
    return png


def priority(graded):
    subset=graded.loc[PICK].reset_index()
    assert subset.Common_Primary_Top10.eq(True).all() and subset.Candidate_Name.nunique()==6
    fig,axes=plt.subplots(3,2,figsize=(WIDTH,7.7),layout="constrained")
    for i,(ax,row) in enumerate(zip(axes.flat,subset.itertuples(index=False))):
        render_molecule(ax,row.Canonical_SMILES)
        ax.set_title(f"({chr(97+i)}) {row.Candidate_Name}",loc="left",pad=3,weight="semibold")
    cols=["Candidate_ID","Candidate_Name","Structure_ID","Canonical_SMILES","Unassigned_Stereo",
          "Frozen_Material_Role","Role_Evidence_Grade","Rank_3_35","Rank_3_50","Experiment_Use"]
    save("Figure 7","Six shared Top 10 structures","M10 Fig. 10 / M11F9","01_Main_Text_Figures","Figure_7",
         fig,subset[cols].assign(Source="M10D_Final_Candidate_Evidence_Grades.csv"),
         "Six structures in the frozen three-objective Top 10 at both 35 and 50 kW/m². Canonical graphs preserve unspecified stereochemistry. "
         "Each is an exploratory design lead with no direct experimental validation of the exact structure. Table 3 reports ranks and evidence.",
         "R1-05|R2-02|R2-03|R3-12","Candidate prioritization after the dual-flux Pareto results",
         "Four or five stereochemical elements remain unspecified per candidate.")


def edits(graded,edit):
    rows=edit[edit.Result_Candidate_ID.isin(NEW)].set_index("Result_Candidate_ID").loc[NEW].reset_index()
    assert len(rows)==3 and rows.Parent_Canonical_SMILES.nunique()==1
    rows=rows.merge(graded.reset_index()[["Candidate_ID","Canonical_SMILES","Independent_Synthesis_Feasibility",
                            "Unassigned_Stereo","Experiment_Use","Role_Evidence_Grade"]],
                     left_on="Result_Candidate_ID",right_on="Candidate_ID",validate="one_to_one")
    fig,axes=plt.subplots(2,2,figsize=(WIDTH,5.25),layout="constrained")
    render_molecule(axes.flat[0],rows.Parent_Canonical_SMILES.iloc[0])
    axes.flat[0].set_title("(a) D-AZ parent",loc="left",weight="semibold")
    tags=["P–N to P–S","Methyl at aromatic carbon","Fluoro design"]
    for i,(ax,row,description) in enumerate(zip(list(axes.flat)[1:],rows.itertuples(index=False),tags),1):
        render_molecule(ax,row.Canonical_SMILES)
        ax.set_title(f"({chr(97+i)}) {row.Result_Candidate_ID}\n{description}",loc="left",weight="semibold")
    save("Figure S29","Representative new structures and design lineage","M09A design / M10 synthesis","03_SI_Figures",
         "Figure_S29",fig,rows,
         "Registered D-AZ parent and three canonical V6 design derivatives. Panels show structural lineage and the proposed edit class. "
         "The graphs do not specify a direct synthetic conversion or a measured property.",
         "R1-05|R2-05|R3-12","SI candidate library design and exact edit lineage",
         "Role and precursor availability require verification. Unspecified stereochemistry is retained.")


def routes(all_routes, references):
    ids=["CAND_R2_067","CAND_R2_261","V6M09A-0010"]
    rows=all_routes.set_index("Candidate_ID").loc[ids].reset_index()
    descriptions=[
        ("DOPO and aromatic building blocks","Differentiate the two arms\nP–C bond formation\nSelective N-methyl design"),
        ("DOPO-derived diol core","Differentiate both OH sites\nSequential O-phosphorylation\nOne para-hydroxyphenoxy group"),
        ("Activated DOPO P(V)\nand thiazole thiol/thione","S-nucleophile substitution\nExocyclic P–S bond"),
    ]
    fig=plt.figure(figsize=(WIDTH,8.2),layout="constrained")
    grid=fig.add_gridspec(3,2,width_ratios=[.79,1.21])
    fig.suptitle("Proposed synthetic routes",fontweight="semibold",fontsize=11)
    for i,(row,(source,design)) in enumerate(zip(rows.itertuples(index=False),descriptions)):
        left=fig.add_subplot(grid[i,0])
        target=fig.add_subplot(grid[i,1])
        left.axis("off")
        left.set_title(f"({chr(97+i)}) {row.Candidate_ID}",loc="left",weight="semibold")
        left.text(.03,.77,source,transform=left.transAxes,ha="left",va="top",weight="medium",fontsize=8,color=BLUE)
        left.text(.03,.57,design,transform=left.transAxes,ha="left",va="top",fontsize=8,color=INK,linespacing=1.35)
        left.add_patch(FancyArrowPatch((.10,.27),(.89,.27),transform=left.transAxes,color=TEAL,arrowstyle="-|>",mutation_scale=10))
        left.text(.03,.04,"Precursor availability unverified",transform=left.transAxes,fontsize=8,color=GRAY)
        render_molecule(target,row.Canonical_SMILES)
    ref=rows.assign(Reference_ID=rows.Reference_IDs.str.split("|",regex=False)).explode("Reference_ID")
    ref=ref.merge(references[["Reference_ID","Publication_Title","DOI","Source_URL","Locator","Evidence_Boundary"]],
                  on="Reference_ID",validate="many_to_one")
    save("Figure S28","Proposed routes and evidence boundaries","M10-C synthesis","03_SI_Figures","Figure_S28",
         fig,ref,
         "Proposed synthetic routes to three graph-specific targets. Arrows summarize hypothesized bond construction based on M10 literature "
         "precedent. Source data identify the candidate-specific disconnections, stereo and purity questions and availability gaps. Reaction "
         "conditions, yields, commercial availability and direct synthesis have not been established.",
         "R1-05|R2-02|R3-12","SI proposed synthesis and material-role evidence",
         "Three illustrative routes. The full 26-design feasibility register remains in the frozen M10 evidence and release CSV.")
    all_routes.to_csv(OUT/"06_Proposed_Synthetic_Routes/Complete_Synthesis_Evidence.csv",index=False,encoding="utf-8-sig")
    references.to_csv(OUT/"06_Proposed_Synthetic_Routes/Synthesis_Reference_Locators.csv",index=False,encoding="utf-8-sig")


def flow(toc, stats):
    size=(3.25,1.75) if toc else (WIDTH,2.75)
    fig=plt.figure(figsize=size)
    ax=fig.add_axes([0,0,1,1],xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    x=(.17,.50,.83)
    y_top=.88 if toc else .83
    fontsize=7.5 if toc else 9
    titles=("Literature","Evaluation","Screening") if toc else ("Literature-derived database","Model evaluation","Virtual screening")
    items=("599 records\n130 studies","12 property tasks\nGroup-separated","463 registered\n248 screened")
    if not toc:
        items=("599 experimental records\n130 training studies",
               "12 property-prediction tasks\n121 independent Group-B groups",
               "463 registered structures\n248 computational candidates")
    for i,(mid,head,item) in enumerate(zip(x,titles,items)):
        ax.text(mid,y_top,head,ha="center",color=BLUE,fontsize=fontsize+.5,weight="bold")
        if not toc:
            ax.plot([mid-.119,mid+.119],[.714,.714],color=TEAL,lw=.9)
        ax.text(mid,.57 if toc else .61,item,ha="center",va="top",color=INK,fontsize=fontsize,linespacing=1.4)
        if i<2:
            ax.add_patch(FancyArrowPatch((mid+.127,.714),(mid+.200,.714),arrowstyle="-|>",
                                         linewidth=.85,color=BLUE,mutation_scale=8.5))
    if toc:
        for ox,oy in ((.026,.025),(.013,.013),(0,0)):
            ax.add_patch(Rectangle((.129+ox,.644+oy),.059,.155,facecolor="white",edgecolor=BLUE,lw=.85))
        for y in (.682,.713,.744):
            ax.plot([.143,.173],[y,y],c=TEAL,lw=.65)
        for xx, yy in ((.469,.754),(.495,.754),(.469,.701),(.495,.701)):
            ax.add_patch(Rectangle((xx-.008,yy-.014),.016,.028,facecolor=BLUE,edgecolor="none"))
        ax.plot([.514,.514],[.673,.784],c=GRAY,lw=.7,ls="--")
        for yy in (.754,.701):
            ax.add_patch(Rectangle((.527,yy-.014),.017,.028,facecolor="white",edgecolor=TEAL,lw=.85))
        for xx,yy,accent in ((.803,.674,False),(.847,.692,False),(.808,.736,True),(.839,.756,True),(.868,.771,True)):
            ax.add_patch(Ellipse((xx,yy),.015,.028,fill=accent,facecolor=TEAL,edgecolor=TEAL if accent else BLUE,lw=.8))
        ax.text(.50,.283,"Molecular contribution and reliability",ha="center",color=BLUE,fontsize=7.5)
        ax.text(.50,.182,"Supplementary literature evaluation",ha="center",color=INK,fontsize=7.5)
        ax.text(.50,.063,"Exploratory candidate prioritization",ha="center",color=TEAL,weight="bold",fontsize=7.5)
    else:
        ax.text(.50,.27,"Molecular contribution, predictive reliability and literature-based external evaluation",
                ha="center",color=BLUE,fontsize=9)
        ax.text(.50,.130,"Exploratory candidate prioritization",ha="center",color=TEAL,weight="bold",fontsize=9)
    if toc:
        png=save("TOC","Table of contents graphic","Submitted Graphical Abstract","07_TOC_Graphic","TOC_Graphic",fig,stats,
                 "Literature-derived DOPO epoxy data inform group-separated evaluation and exploratory candidate prioritization.",
                 "F03|E03|E04","End of manuscript or separate Graphic for manuscript",
                 "TOC artwork size 3.25 × 1.75 in. 600 dpi RGB TIFF and vector PDF.")
        with Image.open(png) as image:
            assert image.size==(1950,1050)
            image.convert("RGB").save(png.with_suffix(".tif"),dpi=(600,600),compression="raw")
    else:
        save("Figure S15","Overall research design","M10 Fig. 1","03_SI_Figures","Figure_S15",fig,stats,
             "Literature curation, group-separated property prediction, model reliability assessment and exploratory virtual screening. "
             "The registered and screened sets have different admission scopes.",
             "E06|R1-01|R1-03|R2-05","SI workflow overview","External studies retain historical development contact and formulation clustering.")


def main():
    graded=read(M10/"M10D_Final_Candidate_Evidence_Grades.csv").set_index("Candidate_ID",verify_integrity=True)
    priority(graded)
    edits(graded,read(M09/"M09A_Parent_And_Edit_Registry.csv"))
    routes(read(M10/"M10C_Synthesis_Feasibility_Registry.csv"),read(M10/"M10C_Synthesis_Evidence_References.csv"))
    db=read(M10/"Publication_Data/Dataset_and_split/data_v6_final_frozen.csv")
    oof=read(M10/"Publication_Data/Research_evaluation/Figure_Research_OOF_Points.csv")
    ext=read(M10/"Publication_Data/Final_literature_scores/R03_Final_Research_External_Predictions.csv")
    library=read(M09/"M09A_Combined_Candidate_Library.csv")
    screening=read(M10/"M10D_Final_Priority_Candidates.csv")
    pred=read(M09/"M09B_Research_Model_Predictions.csv")
    assert db.shape==(599,66)
    assert db.Reference.nunique()==130
    assert oof.Task.nunique()==12 and len(oof)==4186 and oof.Group_B_ID.nunique()==121
    assert len(ext)==328 and ext.Source_ID.nunique()==11
    assert library.Structure_ID.nunique()==463
    assert pred.loc[pred.Runtime_Status.eq("Predicted"),"Structure_ID"].nunique()==248
    assert len(screening)>=6
    stats=pd.DataFrame([("Experimental records",len(db),"M10 frozen database"),("Training literature sources",db.Reference.nunique(),"M10 frozen database"),
                        ("Property-prediction tasks",oof.Task.nunique(),"M10 frozen research OOF"),("Final Group-B",oof.Group_B_ID.nunique(),"M10 frozen research OOF"),
                        ("External literature sources",ext.Source_ID.nunique(),"M10 frozen literature predictions"),
                        ("Registered structures",library.Structure_ID.nunique(),"M09 combined library"),
                        ("Screened structures",pred.loc[pred.Runtime_Status.eq("Predicted"),"Structure_ID"].nunique(),"M09 scored prediction keys")],
                       columns=["Quantity","Count","Source"])
    flow(False,stats)
    flow(True,stats)
    for source,target in [
        ("01_Main_Text_Figures/Figure_7","05_Chemical_Structures/Priority_Structures"),
        ("03_SI_Figures/Figure_S29","05_Chemical_Structures/Representative_Design_Edits"),
        ("03_SI_Figures/Figure_S28","06_Proposed_Synthetic_Routes/Proposed_Routes"),
    ]:
        for extension in (".png",".pdf"):
            copyfile(OUT/(source+extension),OUT/(target+extension))
    installed=pd.DataFrame([dict(Font="Arial",Font_File=str(FONT),Actual_Main_Width_mm=147,
                                  Actual_TOC_Width_in=3.25,Actual_TOC_Height_in=1.75,Toc_DPI=600)])
    installed.to_csv(OUT/"11_Quality_Control/Chemistry_Font_Receipt.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(REGISTER).to_csv(OUT/"10_Captions_And_Mapping/Chemistry_Figure_Records.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(RECEIPTS).drop_duplicates().to_csv(OUT/"11_Quality_Control/Chemistry_Inputs_SHA256.csv",index=False,encoding="utf-8-sig")
    print("Five artwork records, six priority identities and all TOC counts verified.")


if __name__=="__main__":
    main()
