"""Build M10-E after the M10-D checkpoint, without model fitting or inference."""

from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import pandas as pd

import m10e_figures as f
import m10e_tables as t


FIGURES = {
    "Fig1": ("Retain schematic", 15, "make_main_figures.py (manual figure recorded in README.md)",
             "Schematic workflow without performance measurements. The interpretation step encompasses the method-specific evidence in Figures 7, S8 and S9.",
             "No estimator output. Submitted Figures/Fig1.pdf."),
    "Fig2": ("Replace", 82, "make_main_figures.py / fig2_dataset_composition",
             "Frozen V6 task coverage and recorded main-structure space. (a) Final primary task records. (b) Independent Group-B groups for each task. (c) Molecular weight and topological polar surface area of unique parseable main structures. The full parent database contains 599 records in 121 Group-B groups.",
             "Final frozen V6 database and primary task statistics. RDKit properties calculated for display."),
    "Fig3": ("Replace", 123, "make_main_figures.py / fig3_outer_predictions",
             "Observed versus frozen group-held out-of-fold (OOF) predictions for LOI, PHRR, THR, DMA Tg and tensile strength. Dashed lines indicate equality. R² and n refer to pooled OOF records for each task.",
             "Historical OOF identities bound to final R01 roster through P549. Fit-time baseline availability may differ from external use."),
    "Fig4": ("Replace", 128, "make_main_figures.py / fig4_stability_and_split",
             "Performance across the five historical Group-B outer folds. (a) Regression R² by task, with diamonds indicating fold means. (b) UL-94 V-0 Macro-F1 and balanced accuracy by outer fold.",
             "P549 and F-series fold predictions. Submitted cross-split panel superseded by Group-B fold evidence."),
    "Fig5": ("Replace", 135, "make_main_figures.py / fig5_ul94",
             "UL-94 V-0 classification from frozen group-held OOF records. (a) Confusion matrix. (b) ROC curve. (c) Precision–recall curve. (d) Observed V-0 fraction versus mean probability in five equal-width bins. Symbol area reflects bin count.",
             "Exact reused frozen UL94 lineage. Historical OOF only; external calibration is separate in Figure S10."),
    "Fig6": ("Replace", 141, "make_main_figures.py / fig6_information_source",
             "Information-source ablation under the fixed M04 diagnostic protocol. Regression uses pooled R² and UL-94 V-0 uses pooled Macro-F1. Arms are compared on shared task cohorts.",
             "M04 frozen compact ExtraTrees with explicit feature arms. This protocol is distinct from the final deployment roster."),
    "Fig7": ("Replace", 188, "make_main_figures.py / fig8_shap",
             "Frozen model interpretation evidence. (a) Signed exact grouped Shapley contributions for the calibrated UL-94 V-0 probability on a finite probe panel. (b) Distinct model tasks with each available interpretation method.",
             "F04 method-specific identity and output scales. Paired sensitivity and component arithmetic differ from Shapley attribution."),
    "Fig8": ("Replace", 196, "make_main_figures.py / fig9_applicability_domain",
             "Applicability-domain status of the final model routes for the six core endpoints. (a) Literature cases scored without measured baselines. (b) Frozen candidate prediction rows. Counts are per prediction, including both heat fluxes for cone endpoints. Missing route evidence and warnings are retained.",
             "R03 outside scenarios and M09B predictions/interval registry with F03 multicomponent contracts."),
    "Fig9": ("Replace", 208, "make_main_figures.py / fig10_virtual_screening",
             "Frozen M09 screening results in the common 3 wt% additive recipe at 35 and 50 kW m⁻². (a,b) PHRR and THR model outputs for the three-objective screen, with outlined first-layer candidates. LOI also contributes to Pareto membership. (c,d) Source composition of first Pareto layers across three, four and six objectives.",
             "Six unchanged frozen ranking tables and signed endpoint identities. Predictions are exploratory; full domain and interval support are absent."),
    "Fig10": ("Replace", 323, "make_main_figures.py / fig11_priority_candidate_structures",
              "Six historical designs in the three-objective Top 10 at both heat fluxes. Labels give the frozen competition ranks at 35 and 50 kW m⁻². Structures are RDKit depictions of the exact frozen canonical graphs. Unresolved stereochemical centers retain unspecified identities.",
              "M09B ranking and M09A canonical SMILES. Prospective synthesis and measured performance remain unverified."),
    "FigS1": ("Retain submitted workflow", 15, "make_supplementary_figures.py (manual figure recorded in README.md)",
              "Submitted literature inclusion and data-extraction workflow. Counts in this diagram refer to the original extraction inventory. For current grouping and task admissions, see Table S1.",
              "SI embedded image1.png. Original schematic and counts; embedded raster PDF export."),
    "FigS2": ("Replace", 1625, "make_supplementary_figures.py / fig_s2_compact_dataset",
              "Observed target distributions for the 12 frozen modeling tasks and missingness for selected formulation and test-condition fields. Target counts follow the final group-held OOF rosters. Raw-field completeness for all fields is supplied as machine-readable data.",
              "FROZEN database and F-series group-held task rows. Counts are endpoint-specific."),
    "FigS3": ("Replace", 1628, "make_supplementary_figures.py / fig_s3_compact_chemical_space",
              "Structural diversity of the V6 parent database. (a) Molecular weight and topological polar surface area for unique parseable recorded main structures. (b) Ten most frequent nonempty Murcko scaffolds by count of unique main structures. Scaffold labels resolve to canonical scaffold SMILES in the figure data.",
              "Recorded main-structure field in frozen database. Molecular and scaffold deduplication use RDKit."),
    "FigS4": ("Replace", 1630, "make_supplementary_figures.py / fig_s4_frozen_configs",
              "Distinct Group-B counts for the 12 frozen historical OOF lineages. The editable source gives the matching final deployment identities, protocol IDs, task record counts and ordered feature contracts.",
              "R01 final deployment and P549 historical OOF identities. Model and feature contract details in Table S2."),
    "FigS5": ("Replace", 1633, "make_supplementary_figures.py / fig_s5_null_tests",
              "Historical matched Dummy comparison for the core tasks. The diagnostic uses R² for regression and Macro-F1 for UL-94. The accepted final roster has zero formal Y-scrambling repetitions and no formal permutation p-values.",
              "M05 archived research outer protocol for Dummy and R03 formal Y-scrambling registry for final model roster."),
    "FigS6": ("Replace", 1635, "make_supplementary_figures.py / fig_s6_learning_curves",
              "Group-based learning curves from fixed low-capacity diagnostic learners. Error bars show standard deviation across fold and training-subset replicates.",
              "M05 learning-curve models and fixed training-subset protocol. Not a new fit of the final research models."),
    "FigS7": ("Replace", 1637, "make_supplementary_figures.py / fig_s7_compact_bde",
              "Paired performance changes on the accepted PX05 bond-dissociation-energy (BDE) cohorts. Each point shows the frozen difference between the BDE and no-BDE arms. Grouped bootstrap limits are shown where available. Cohort construction and BDE provenance are supplied as editable data.",
              "M04 inherited PX05 restricted-cohort contrasts with per-record DFT/ML provenance in PX02."),
    "FigS8": ("Replace", 1640, "make_supplementary_figures.py / fig_s8_shap",
              "Signed grouped Shapley contributions for the exact reused calibrated UL-94 V-0 function on the finite F04 probe panel. Vertical jitter makes overlapping cases visible.",
              "F04 exact reused UL94 explanation. No cross-task feature ranking claim."),
    "FigS9": ("Replace", 1643, "make_supplementary_figures.py / fig_s9_compact_shap_stability",
              "Responses to frozen paired structure edits using the qualifying comparison recipe for each endpoint. Values indicate the prediction for the edited structure minus the prediction for the original structure. Missing qualifying recipes are flagged.",
              "F05 frozen structure edits with route/AD qualifiers, candidate identity and SMILES. No causal or experimental interpretation."),
    "FigS10": ("Replace", 1645, "make_supplementary_figures.py / fig_s10_compact_ad",
               "External calibration and availability of empirical prediction intervals. (a) Fixed UL-94 external reliability bins. (b,c) Interval availability and prediction interval coverage probability (PICP) for external modified regression samples without a measured baseline. NA indicates zero available intervals. Width, actual route and AD fields are in Table S7.",
               "R03 per-scenario coverage shows denominators, PICP and MPIW. F02 empirical matched-route widths with no prospective guarantee."),
    "FigS11": ("Replace", 1647, "make_supplementary_figures.py / fig_s11_compact_candidates",
               "Frozen candidate-screening funnel. (a) Counts admitted to the formal screen by source class. (b) Joint library and formal screen sizes and the counts with complete joint domain or empirical interval support.",
               "M09A library membership, M09B six scope counts and M10D evidence grades. Exclusions are retained in Table S6."),
    "FigS12": ("Append", None, "",
               "External observations and final research-model predictions for modified specimens, separated by baseline availability. In the regression panels, dashed diagonals indicate equality. In UL-94, calibrated probabilities are shown by observed class and the dashed line denotes the frozen 0.5 threshold. Panel scores and sample counts refer to the modified no-measured-baseline cohort.",
               "R03 frozen point rows and M10 independent metric recalculation. Report scenario-specific and mixed descriptive statistics separately."),
    "FigS13": ("Append", None, "",
               "Residual and Bland–Altman views for external modified regression specimens without measured baselines. Residuals are predictions minus observations. Orange solid lines indicate mean bias, and orange dashed lines indicate descriptive limits of agreement where available.",
               "R03 frozen external pairs and scenario reliability statistics. Source-cluster bootstrap limits in editable data where eligible."),
    "FigS14": ("Append", None, "",
               "Jaccard overlap between the 35 and 50 kW m⁻² screens for the Top 10, Top 20 and first Pareto layer. All ranks and ties are the original frozen M09 values. Full width and probability-stress diagnostics remain in the editable data.",
               "Frozen M09B ranking stability. Probability stress is deterministic and not an empirical UL94 prediction interval."),
}


TABLE_MAP = {
    "Table1": (85,"build_main_text_tables.py / table1_performance","Final_12_Model_Performance.csv","Final R01 signed model and P549 historical lineage, five-fold and pooled metrics."),
    "Table2": (146,"build_main_text_tables.py / table2_robustness","Editable_Tables/Table2_Frozen_Reliability_Diagnostics.csv | Editable_Tables/Table2_Paired_Diagnostic_Results.csv","Replace submitted split/SHAP comparison with V6 sensitivity, provenance and evidence boundaries."),
    "Table3": (209,"build_main_text_tables.py / table3_virtual_screening","Editable_Tables/Table3_Three_Objective_Common_Top10.csv","Six common Top-10 structures, two scenario rows per structure and preserved ties."),
    "TableS1(A)": (32,"build_paper_tables.py","Final_Dataset_And_Task_Statistics.csv","Final primary and sensitivity cohorts, and separate historical grouping count."),
    "TableS1(B)": (89,"build_paper_tables.py","Editable_Tables/TableS1B_Frozen_Field_Availability.csv","Define raw field availability. Explicit DMA meaning and task admission tables retained separately."),
    "TableS2": (489,"build_paper_tables.py","Editable_Tables/TableS2_Final_Model_Contract.csv | Editable_Tables/TableS2_Outer_Test_Split_Summary.csv","Signed final feature and model contracts and exact split strata."),
    "TableS3": (678,"build_paper_tables.py","Final_12_Model_Performance.csv | Editable_Tables/TableS3_Fold_Metrics.csv","Final research binding with historical group-held OOF averages, SD and pooled results."),
    "TableS4": (851,"build_paper_tables.py","Editable_Tables/TableS4_BDE_Provenance.csv | Figure_Data/FigS7_Paired_Increment.csv","PX02 direct DFT and historical predicted-feature origins and bounded paired diagnostic."),
    "TableS5": (878,"build_paper_tables.py","Editable_Tables/TableS5_Interpretation_Methods.csv | Figure_Data/FigS9.csv","Exact UL94 grouped Shapley and separate frozen prediction edits and arithmetic."),
    "TableS6": (1225,"build_paper_tables.py","Final_Candidate_Design_And_Screening_Summary.csv | Editable_Tables/TableS6_All_Three_Four_Six_Objective_Pareto_Rows.csv | Editable_Tables/TableS6_Flux_Specific_Top20_With_Ties.csv | M10D_Final_Candidate_Evidence_Grades.csv","Library, admission, all rankings, independent role and synthesis evidence."),
    "TableS7": (1483,"build_paper_tables.py","Final_External_Scenario_Performance.csv | Editable_Tables/TableS7_Descriptive_Mixed_Performance.csv | Figure_Data/FigS13_Stratum_Statistics.csv","All B/C/D and descriptive mixed scenarios, unresolved gaps and source/flux/thickness strata."),
}

SUBMISSION_MOVES = {"Fig1":"FigS15", "Fig2":"FigS16", "Fig8":"FigS17"}


def editable_tables(db, bound):
    contract = t.read(t.R/"R01_Final_12_Research_Model_Registry.csv")
    t.save(contract,t.TABLES/"TableS2_Final_Model_Contract.csv")
    old_dictionary=t.ROOT/"results/09_PaperTables/TableS1B_database_variables_and_raw_field_availability.csv"
    dictionary=t.read(old_dictionary)
    t.save(dictionary,t.TABLES/"TableS1B_Submitted_Field_Dictionary_Continuity.csv")
    fields=pd.DataFrame(dict(Field=db.columns,Nonmissing=db.notna().sum().to_numpy(),Total_Records=len(db)))
    fields["Meaning_or_Scope"]=""
    fields.loc[fields.Field.isin(["Tg_℃","EP_matrix_Tg","Delta_Tg"]),"Meaning_or_Scope"] = (
         "DMA for the modeled Tg endpoint. Raw-value presence differs from final method/condition admission.")
    fields["Definitions_Reference"]="Editable_Tables/TableS1B_Submitted_Field_Dictionary_Continuity.csv"
    fields["Raw_Source"]=t.rel(t.DB/"data_v6_final_frozen.csv")
    t.save(fields,t.TABLES/"TableS1B_Frozen_Field_Availability.csv")
    t.save(t.read(t.OUT/"Final_Model_Reliability_Summary.csv"),t.TABLES/"Table2_Frozen_Reliability_Diagnostics.csv")
    effects=[]
    for file,kind in [("M04_Paired_Effects.csv","Information source"),("M04_BDE_Inherited_Pairing.csv","BDE")]:
        path=t.A/file
        frame=t.read(path)
        effects.append(frame.loc[frame.Task.isin(t.CORE)].assign(Diagnostic=kind,Source_File=t.rel(path)))
    t.save(pd.concat(effects,ignore_index=True),t.TABLES/"Table2_Paired_Diagnostic_Results.csv")
    t.save(t.read(t.PX/"PX02_Record_BDE_Mapping.csv"),t.TABLES/"TableS4_BDE_Provenance.csv")
    t.save(t.read(t.F/"F04_Final_Interpretation_Method_Registry.csv"),t.TABLES/"TableS5_Interpretation_Methods.csv")


def read_ooxml(path):
    with ZipFile(t.register(path)) as z:
        body=ET.fromstring(z.read("word/document.xml"))
    return {i:"".join(n.text or "" for n in paragraph.iter(f.W+"t"))
            for i,paragraph in enumerate(body.iter(f.W+"p"),1)}


def maps_and_handover(recomputed):
    tables = {"manuscript":[],"si":[]}
    paragraphs = {key:read_ooxml(path) for key,path in f.DOCS.items()}
    caption_lines = ["# Suggested English figure captions",""]
    for key,(action,p,old_code,caption,meaning) in FIGURES.items():
        doc="si" if key.startswith("FigS") else "manuscript"
        origin="" if p is None else paragraphs[doc][p]
        number=key.removeprefix("Fig")
        if p is not None:
            assert re.match(r"\s*Fig\.\s*"+number+r"\.",origin), (key,p,origin)
        paths=list(sorted(t.FIGDATA.glob(f"{key}_*.csv")))
        if (t.FIGDATA/f"{key}.csv").exists():
            paths.insert(0,t.FIGDATA/f"{key}.csv")
        assert paths and all(path.stat().st_size>0 for path in paths)
        if key=="FigS1":
            format_desc="Original embedded raster, supplied unchanged in pixel content. PDF is a raster wrapper."
        elif key=="Fig1":
            format_desc="Submitted PDF preserved byte for byte. PNG rendered at 600 dpi."
        else:
            format_desc="600 dpi PNG and vector PDF"
        tables[doc].append(dict(Kind="Figure",Submitted_ID=key if p else "",V6_ID=key,Decision=action,
            Submitted_Word_Source=t.rel(f.DOCS[doc]),Submitted_Word_Paragraph=p,
            Submitted_Caption_Key=origin.split(". ")[1] if len(origin.split(". "))>1 else origin,
            Original_Plot_Code=f"09_PaperFigures/{old_code}" if old_code else "",
            V6_Artifacts=f"Figures/{key}.png | Figures/{key}.pdf",
            Data_Files=" | ".join(x.relative_to(t.OUT).as_posix() for x in paths),
            V6_Reproduction="m10e_publication.py / m10e_figures.py",
            Model_Data_And_Statistical_Scope=meaning,Export_Format=format_desc,
            Suggested_Editor_Limited_Placement=SUBMISSION_MOVES.get(key,key)))
        caption_lines.extend([f"## Figure {number}","",caption,""])
    for key,(p,old_code,artifacts,meaning) in TABLE_MAP.items():
        doc="si" if key.startswith("TableS") else "manuscript"
        origin=paragraphs[doc][p]
        match = key.removeprefix("Table")
        assert origin.startswith("Table "+match), (key,p,origin)
        for path in artifacts.split(" | "):
            assert (t.OUT/path).is_file(), path
        tables[doc].append(dict(Kind="Table",Submitted_ID=key,V6_ID=key,Decision="Replace",Submitted_Word_Source=t.rel(f.DOCS[doc]),
             Submitted_Word_Paragraph=p,Submitted_Caption_Key=origin.split(". ")[1] if len(origin.split(". "))>1 else origin,
             Original_Plot_Code=f"09_PaperFigures/{old_code}",V6_Artifacts=artifacts,Data_Files=artifacts,
             V6_Reproduction="m10e_publication.py / m10e_tables.py",
             Model_Data_And_Statistical_Scope=meaning,Export_Format="Editable UTF-8 CSV",Suggested_Editor_Limited_Placement=key))
    t.save(pd.DataFrame(tables["manuscript"]),t.OUT/"Final_Manuscript_Figure_Table_Mapping.csv")
    t.save(pd.DataFrame(tables["si"]),t.OUT/"Final_SI_Figure_Table_Mapping.csv")
    caption_lines.extend(["## Captions for proposed editor-limited transfers",""])
    for original,new in SUBMISSION_MOVES.items():
        caption_lines.extend([f"### Figure {new.removeprefix('Fig')}", "", FIGURES[original][3], ""])
    (t.OUT/"Final_Figure_Captions.md").write_text("\n".join(caption_lines),encoding="utf-8")
    description = ", ".join(f"{t.TASK_NAMES[x.Task]} {'Macro-F1' if x.Metric=='Macro_F1' else 'R²'} {x.Value:.4f} (n={x.N})"
                            for x in recomputed.itertuples(index=False))
    (t.OUT/"Final_Manuscript_Results_Handover.md").write_text(f"""# Final V6 manuscript results handover

Use the figure and table numbering in [the mapping](Final_Manuscript_Figure_Table_Mapping.csv). Original anchors refer to 1-based paragraph order in the submitted Word document XML, including table-cell paragraphs. Captions are in [Final_Figure_Captions.md](Final_Figure_Captions.md).

For a submission layout capped at ten graphical items, move the original manuscript Figure 1 workflow, Figure 2 coverage and chemical space, and Figure 8 applicability-domain counts to SI Figures S15–S17 respectively. This leaves seven main figures and three tables. Continue to report the data coverage and domain limitations in the main prose and use the SI callouts as supporting displays. The dispatch mapping retains submitted exhibit references, including the three transfer suggestions. Renumber the remaining figures in the final Word layout and update all callouts. Generated plots use Arial, with an 8 pt axis-title scale at a nominal width of 147 mm. Check visual density and legibility after Word placement, especially the wider multipanel figures and submitted raster workflows.

## Data and internal validation

In the dataset and workflow sections, state that the frozen database contains 599 records from 130 sources. The final global Group-B count is 121 across the 599 records. An early V6 preparation assigned 597 records to 125 groups. The final grouping additionally incorporates curated material, controls and source isolation. The per-task counts are [here](Final_Dataset_And_Task_Statistics.csv).

For Table 1 and Figures 3–5, state that the five-fold statistics and pooled OOF metrics refer to archived group-held research lineages. The table pairs each historical OOF identity with its signed final research deployment identity and ordered features. Scenario-specific external scores refer to signed frozen deployments. [Final model performance](Final_12_Model_Performance.csv)

## Reliability and external evaluation

For Figure 6 and Table 2, describe the shared-cohort information-source and BDE contrasts using their fixed diagnostic protocols. BDE chemistry/data provenance and paired estimates do not support a blanket improvement claim. Report zero formal Y-scrambling runs for the final roster and no formal permutation p-value. In Figure 7, limit exact whole-function grouped Shapley to the calibrated UL-94 function and finite probes. In Figure 8, report material-, route- and component-specific applicability-domain evidence and missing support. [Reliability summary](Final_Model_Reliability_Summary.csv)

The final literature cohort contains 328 legitimate predictions of 202 unique task–specimen keys across 38 specimens and 11 sources. There are 202 predictions without measured baselines, 126 retrospectively matched predictions, and zero predictions with a genuinely independently known measured baseline. The mixed result selects the legal retrospective prediction where available and the unknown-baseline prediction for the remaining keys. It is descriptive and should appear separately from each scenario and from the modified-only results. No 50 kW m⁻² modified cone-calorimetry external evaluation is supported by the frozen contracts. Prior development contact and clustered literature sources limit inferential claims. Report all-sample and Neat EP values in SI with the modified-only results. [External scenario table](Final_External_Scenario_Performance.csv)

For modified specimens scored without a measured baseline, the independently recalculated results were {description}. Preserve the negative R² values and distinguish DMA Tg from other Tg methods. [Row-level metric recheck](Editable_Tables/TableS7_Modified_No_Measured_Baseline_Recheck.csv)

## Design and evidence

Use the unchanged M09 predictions and competition ranks in Figures 9–10 and Table 3. The common formulation is anchored to TPD at 3 wt%. The 463-structure library includes 43 newly generated V6 structures, 31 of which entered the 248-structure formal screen. All 23 members of the combined three-objective Top 20 lists were historical designs. Six historical designs were common to the two Top 10 lists. The six literature comparators admitted under the common additive contract did not reach the three-objective Top 20. No newly generated structure appeared in the three- or four-objective first Pareto layers. V6M09A-0026 and V6M09A-0010 appeared in the first Pareto layer at both heat fluxes for six objectives.

Frame the candidates as exploratory computational priorities. All 248 lack full joint applicability-domain and empirical interval support. UL-94 provides calibrated probabilities and deterministic probability stress only. Candidate material roles and synthesis evidence are separate from M09 performance ranks. The priority designs lack new direct experimental verification. [Candidate summary](Final_Candidate_Design_And_Screening_Summary.csv) · [Chemical evidence](M10D_Final_Candidate_Evidence_Grades.csv)
""",encoding="utf-8")
    (t.OUT/"Final_SI_Handover.md").write_text("""# Final V6 Supporting Information handover

Preserve submitted Figures S1–S11 and Tables S1–S7 numbering. Append Figures S12–S14 after the screening funnel. The editor-limited layout also appends the submitted main Figure 1, Figure 2 and Figure 8 replacements as supplemental Figures S15–S17, using the unchanged exhibit files and matched captions. Use [the SI mapping](Final_SI_Figure_Table_Mapping.csv) and [the English figure captions](Final_Figure_Captions.md). Figure S1 preserves the submitted embedded raster workflow as historical extraction context. Its PDF is a raster wrapper. Newly rendered figures have 600 dpi PNG and vector PDF exports.

## Tables S1–S4 and Figures S1–S7

Table S1(A) gives task cohorts and grouping counts; S1(B) gives raw field availability and the DMA definition separately from method/condition admission. Keep the parent database, grouped split assignments and task eligibility as machine-readable release data. Tables S2 and S3 give the exact final model feature contracts and historical grouped OOF protocol and metrics. Table S4 and Figure S7 retain per-record BDE source provenance and paired restricted-cohort changes, including adverse effects. Figures S5 and S6 use the accepted archived Dummy and fixed low-capacity learning-curve evidence. Update Supplementary Method S2 to distinguish the historical zero reference or design from a formal permutation null distribution. Final-roster formal Y-scrambling repeats are zero.

## Table S5 and Figures S8–S10

Update Supplementary Method S1 to describe the exact reused grouped Shapley calculation for UL-94 V-0 and its finite probe panel. For other interpretations, describe paired raw input sensitivity and active-component arithmetic with their corresponding scopes. Keep Figure S9 structural edits on the frozen recipes and retain cases without qualifying recipes. Use F03 signed applicability-domain rules and F02 route- and scenario-specific empirical intervals. PICP denominators use only points with frozen interval bounds and MPIW uses the corresponding endpoint units. Report both missing interval counts and observed PICP. UL-94 probabilities use the fixed 0.5 threshold and five external bins. Probability stress is deterministic.

## Tables S6–S7 and Figures S11–S14

Update Supplementary Methods S3 and S4 to describe the common TPD-anchored 3 wt% formulation, two heat fluxes, the three/four/six objective sets, competition ranks including ties, and frozen ranking sensitivity. The all-library table retains 215 exclusions. The new-structure table and parent-edit lineage provide the 43 exact V6 structure and parent identities. Use M10-D for chemical evidence and M10-C for experimental route provenance or proposed routes. Proposed routes and calculated candidate predictions remain separate from measured literature results.

Table S7 retains overall, modified-only, Neat EP, source, heat-flux and actual thickness strata by scenario. Keep the mixed descriptive summary as a separate part of Table S7. Figure S12 uses modified rows only and shows the two baseline scenarios where available. Figure S13 reports residuals as prediction minus observation and agreement limits as descriptive. Figure S14 shows fixed cross-flux Jaccard overlap. Details of probability and partial-width stress remain in the full source data.

Regenerate the presentation artifacts from the repository root after the D checkpoint using `python <release_dir>/m10e_publication.py`. This uses archived CSVs and plotting libraries only. The input hash ledger fixes all consumed source files and the release manifest indexes the frozen exhibits.
""",encoding="utf-8")


def release():
    checkpoint=t.OUT/"M10D_Checkpoint.json"
    if not checkpoint.is_file():
        raise SystemExit("M10E requires M10D_Checkpoint.json before publication.")
    d = json.loads(t.register(checkpoint).read_text(encoding="utf-8"))
    assert d["Stage"]=="M10-D" and d["New_Model_Fits"]==d["New_Model_Inference"]==0
    for name,expected in d["Files_SHA256"].items():
        assert sha256(t.register(t.OUT/name).read_bytes()).hexdigest()==expected, name
    for name in ["README.md","make_main_figures.py","make_supplementary_figures.py",
                 "build_main_text_tables.py","build_paper_tables.py"]:
        t.register(t.ROOT/"09_PaperFigures"/name).read_text(encoding="utf-8")
    for path in (t.TABLES,t.FIGDATA,t.FIGS):
        path.mkdir(exist_ok=True)
    db, stats = t.dataset_tables()
    bound, folds, oof = t.model_tables()
    points, _, recomputed = t.external_tables()
    t.reliability_tables()
    library, summary, ranks, pred=t.candidate_tables()
    editable_tables(db,bound)
    f.retained_figures()
    f.dataset_figures(db,stats,oof)
    f.oof_figures(bound,folds,oof)
    f.ablation()
    f.explain()
    f.domains(points,pred)
    f.diagnostics(bound)
    f.candidates(library,summary,ranks)
    f.external_figures(points,recomputed)
    maps_and_handover(recomputed)
    for key in FIGURES:
        png, pdf = (t.FIGS/f"{key}.{s}" for s in ("png","pdf"))
        with f.Image.open(png) as im:
            im.verify()
        with f.pdfium.PdfDocument(pdf) as doc:
            assert len(doc)==1 and min(doc[0].get_size())>0
    t.finish_inputs()
    status_text=("M10E presentation uses frozen data only. Model fits 0, inference calls 0, new calibrators 0, "
                 "new AD estimators 0, formal candidate rerank 0.\n"
                 f"Verified {len(FIGURES)} PNG/PDF pairs, {len(TABLE_MAP)} numbered editable-table mappings, "
                 f"{len(t.READS)} source file hashes and six independently recalculated external metrics.\n"
                 f"External modified verification {recomputed[['Task','N','Metric','Value']].to_dict('records')}\n"
                 "Versions "+", ".join(f"{p} {importlib.metadata.version(p)}" for p in
                   ("pandas","matplotlib","rdkit","scikit-learn","pypdfium2"))+"\n")
    (t.OUT/"M10E_Publication_Run.log").write_text(status_text,encoding="utf-8")
    print(status_text)


if __name__=="__main__":
    release()
