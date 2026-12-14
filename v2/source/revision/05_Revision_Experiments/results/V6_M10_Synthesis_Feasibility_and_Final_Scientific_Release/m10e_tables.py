"""Create the editable M10-E exhibits from frozen rows. No estimator APIs are used."""

from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    precision_recall_curve, auc,
)

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
ROOT = RESULTS.parents[2]
R = RESULTS / "V6_Final_Research_Model_Consolidation_and_M09_Design_Screening"
F = RESULTS / "V6_Final_Research_Model_Reliability_and_Interpretation"
DB = RESULTS / "V6_Final_Frozen_Modeling_Data"
OLD_DB = RESULTS / "V6_Final_Modeling_Preparation"
P5 = RESULTS / "V6_M07_P5_B3_S202_Research_Model_Recovery_and_External_Evaluation"
PX = RESULTS / "V6_Final_PX_BDE_Incremental_Modeling"
TECH = RESULTS / "V6_Final_Technical_Closure_and_BDE_Recovery"
DIAG = RESULTS / "V6_M04_M08_Final_Scientific_Validation"
A = DIAG / "M04_Information_Source_Ablation"
M = DIAG / "M05_Model_Reliability"
SUBMISSION = ROOT / "revision/01_Submitted_Manuscript/ACS提交"
TABLES = OUT / "Editable_Tables"
FIGDATA = OUT / "Figure_Data"
FIGS = OUT / "Figures"
READS = set()
UNKNOWN = "B_Research_No_Measured"
MATCHED = "C_Research_Historical_Matched"
CORE = ("LOI", "PHRR", "THR", "UL94_V0", "Tg", "TS_MPa")
EXPECTED_MODIFIED = dict(zip(CORE, [0.3407, 0.3759, -0.6537, 0.4935, 0.0162, -1.1096]))
TASK_NAMES = {"LOI": "LOI", "PHRR": "PHRR", "THR": "THR", "UL94_V0": "UL-94 V-0",
              "Tg": "DMA Tg", "TS_MPa": "TS", "FS_MPa": "FS", "Char_yield": "Char yield",
              "Delta_LOI": "ΔLOI", "Delta_PHRR": "ΔPHRR", "Delta_THR": "ΔTHR", "Delta_CY": "ΔChar yield"}
UNITS = {"LOI": "vol%", "PHRR": "kW/m²", "THR": "MJ/m²", "Tg": "°C", "TS_MPa": "MPa",
         "FS_MPa": "MPa", "Char_yield": "%", "Delta_LOI": "vol%", "Delta_PHRR": "kW/m²",
         "Delta_THR": "MJ/m²", "Delta_CY": "%"}


def register(path):
    path = Path(path)
    for piece in (path, *path.parents):
        if piece.is_symlink() or getattr(piece, "is_junction", lambda: False)():
            raise ValueError(f"Linked input: {piece}")
        if piece == ROOT:
            break
    path.relative_to(ROOT)
    READS.add(path)
    return path


def read(path):
    return pd.read_csv(register(path), low_memory=False)


def save(frame, path):
    path.parent.mkdir(exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def primary(task):
    return "Macro_F1" if task == "UL94_V0" else "R2"


def metrics(task, true, pred, probability=None, bins=5):
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if not len(true):
        return {}
    if task != "UL94_V0":
        residual = pred - true
        denom = np.sum((true - true.mean()) ** 2)
        return dict(R2=1 - np.sum(residual ** 2) / denom if denom > 0 else np.nan,
                    MAE=np.mean(abs(residual)), RMSE=np.sqrt(np.mean(residual ** 2)),
                    Bias=np.mean(residual), Median_Absolute_Error=np.median(abs(residual)),
                    Spearman=pd.Series(true).corr(pd.Series(pred), method="spearman")
                    if len(np.unique(true)) > 1 and len(np.unique(pred)) > 1 else np.nan)
    probability = np.asarray(probability, dtype=float)
    tn, fp, fn, tp = confusion_matrix(true, pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(true)) == 2
    partitions = np.minimum(np.floor(probability * bins), bins - 1)
    ece = sum(float((partitions == i).sum()) / len(true) *
              abs(float(true[partitions == i].mean() - probability[partitions == i].mean()))
              for i in np.unique(partitions))
    pr, rc, _ = precision_recall_curve(true, probability) if has_both else ([], [], [])
    return dict(V0=int(true.sum()), Non_V0=int(len(true) - true.sum()), TN=tn, FP=fp, FN=fn, TP=tp,
                Macro_F1=f1_score(true, pred, average="macro") if has_both else np.nan,
                Accuracy=accuracy_score(true, pred),
                Balanced_Accuracy=balanced_accuracy_score(true, pred) if has_both else np.nan,
                Recall_V0=recall_score(true, pred, zero_division=0) if has_both else np.nan,
                Recall_non_V0=recall_score(true, pred, pos_label=0, zero_division=0) if has_both else np.nan,
                Precision_V0=precision_score(true, pred, zero_division=0) if has_both else np.nan,
                Precision_non_V0=precision_score(true, pred, pos_label=0, zero_division=0) if has_both else np.nan,
                Brier=np.mean((probability-true) ** 2), ECE_5_equal_width=ece,
                AP=average_precision_score(true, probability) if has_both else np.nan,
                PR_AUC_Trapezoid=auc(rc, pr) if has_both else np.nan,
                ROC_AUC=roc_auc_score(true, probability) if has_both else np.nan)


def dataset_tables():
    db_source = DB / "data_v6_final_frozen.csv"
    group_source = DB / "Group_B_Final_Membership.csv"
    old_source = OLD_DB / "Group_B_Final_Membership.csv"
    task_source = DB / "V6_Final_Frozen_Task_Statistics.csv"
    db, groups, old, tasks = map(read, (db_source, group_source, old_source, task_source))
    assert db.Record_ID.is_unique and len(db) == 599 and db.Reference.nunique() == 130
    assert set(db.Record_ID) == set(groups.Record_ID) and groups.Group_B_ID.nunique() == 121
    old_n = old.Group_B_ID.nunique()
    assert old_n == 125
    global_rows = [
        dict(Task="ALL_DATABASE", Analysis_Set="Final frozen V6 master", Records=len(db), Groups=121,
             Source_Count=db.Reference.nunique(), Source_File=rel(db_source), Group_Source=rel(group_source),
             Limit="Group-B global source/chemical graph membership. Do not sum task groups."),
        dict(Task="ALL_DATABASE", Analysis_Set="Earlier V6 modeling-preparation grouping",
             Records=old.Group_B_ID.notna().sum(), Groups=old_n, Source_File=rel(old_source),
             Limit="Historical grouping only. The final graph used approved material/control links and source isolation."),
    ]
    tasks = tasks.assign(Source_File=rel(task_source), Group_Source=rel(group_source))
    save(pd.concat([pd.DataFrame(global_rows), tasks], ignore_index=True),
         OUT / "Final_Dataset_And_Task_Statistics.csv")
    folds_source = DB / "V6_Final_Fold_Membership.csv"
    folds = read(folds_source)
    outer = folds.loc[folds.Split_Role.eq("outer_test")].copy()
    save(outer.groupby(["Task","Analysis_Set","Outer_Fold"], dropna=False)
         .agg(Test_Records=("Record_ID","nunique"), Test_Group_B=("Group_B_ID","nunique")).reset_index()
         .assign(Source=rel(folds_source)), TABLES / "TableS2_Outer_Test_Split_Summary.csv")
    return db, tasks.loc[tasks.Analysis_Set.eq("Primary_Group_B_Final")]


def model_tables():
    final_path = R / "R01_Final_12_Research_Model_Registry.csv"
    hist_path = P5 / "P549_Final_12_Task_Research_Performance.csv"
    point_path = F / "Figure_Research_OOF_Points.csv"
    identity, historical, oof = map(read, (final_path, hist_path, point_path))
    historical = historical[["Task", "Research_Deployment_ID"] +
                            [c for c in historical if c.startswith("Historical_")]]
    bound = identity.merge(historical, on="Task", validate="one_to_one")
    assert bound.Model_ID.eq(bound.Research_Deployment_ID).all()
    records, folds = [], []
    for row in bound.itertuples(index=False):
        data = oof[oof.Task.eq(row.Task)]
        assert data.Model_ID.eq(row.Historical_OOF_Model_ID).all()
        assert len(data) == row.Historical_OOF_N and data.Group_B_ID.nunique() == row.Historical_Group_B_N
        report = metrics(row.Task,data.Target,data.Prediction,data.Score)
        assert np.isclose(report[primary(row.Task)], row.Historical_Pooled_OOF)
        records.append(dict(Task=row.Task, **report))
        for fold, part in data.groupby("Outer_Fold"):
            folds.append(dict(Task=row.Task, Outer_Fold=fold, Records=len(part),
                              Groups=part.Group_B_ID.nunique(), Historical_OOF_Model_ID=row.Historical_OOF_Model_ID,
                              Historical_OOF_Protocol_ID=row.Historical_OOF_Protocol_ID, Model_ID=row.Model_ID,
                              Model_SHA256=row.Model_SHA256, **metrics(row.Task,part.Target,part.Prediction,part.Score)))
    folds = pd.DataFrame(folds)
    for row in bound.itertuples(index=False):
        values = folds.loc[folds.Task.eq(row.Task),primary(row.Task)]
        assert len(values) == 5 and np.isclose(values.mean(),row.Historical_Fold_Mean)
        assert any(np.isclose(values.std(ddof=k),row.Historical_Fold_SD) for k in (0,1))
    bound = bound.merge(pd.DataFrame(records), on="Task", validate="one_to_one")
    bound["OOF_Calculation_Source"] = rel(point_path)
    bound["Deployment_Identity_Source"] = rel(final_path)
    bound["Historical_Performance_Reference"] = rel(hist_path)
    save(bound, OUT / "Final_12_Model_Performance.csv")
    save(folds, TABLES / "TableS3_Fold_Metrics.csv")
    return bound, folds, oof


def external_tables():
    point_path = R / "R03_Final_Research_External_Predictions.csv"
    perf_path = R / "R03_Final_Scenario_Performance.csv"
    points, performance = map(read,(point_path,perf_path))
    assert points.groupby("Scenario").size().to_dict() == {UNKNOWN:202, MATCHED:126}
    assert len(points[["DOI","Specimen_ID","Task"]].drop_duplicates()) == 202
    assert points.DOI.nunique() == 11 and len(points[["DOI","Specimen_ID"]].drop_duplicates()) == 38
    assert len(points.loc[points.Descriptive_Mixed_Selected.astype(bool)]) == 202
    assert not points.loc[points.Role.eq("Modified") & points.Task.isin(["PHRR","THR"])].Flow.eq(50).any()
    merged = performance.assign(Frozen_Scenario_Source=rel(perf_path), Raw_Prediction_Source=rel(point_path))
    recomputed = []
    for task, target in EXPECTED_MODIFIED.items():
        part = points.loc[points.Task.eq(task) & points.Scenario.eq(UNKNOWN) &
                          points.Role.eq("Modified") & ~points.Neat]
        statistic = primary(task)
        value = metrics(task,part.Observed,part.Prediction,part.Probability_Positive)[statistic]
        selection = merged.Task.eq(task) & merged.Scenario.eq(UNKNOWN) & merged.Scope.eq("Modified")
        assert selection.sum() == 1 and np.isclose(merged.loc[selection,statistic].iloc[0],value)
        assert abs(value - target) < 0.0001
        merged.loc[selection,"M10_Row_Recomputed_Primary_Metric"] = value
        merged.loc[selection,"M10_Row_Recomputed_N"] = len(part)
        recomputed.append(dict(Task=task, Scope="Modified", Scenario=UNKNOWN, N=len(part),
                               Sources=part.DOI.nunique(), Metric=statistic, Value=value,
                               Rounded_Expected=target, Model_ID=part.Model_ID.iloc[0],
                               Model_SHA256=part.Model_SHA256.iloc[0], Source=rel(point_path)))
    save(merged, OUT / "Final_External_Scenario_Performance.csv")
    save(pd.DataFrame(recomputed), TABLES / "TableS7_Modified_No_Measured_Baseline_Recheck.csv")
    save(read(R / "R03_Final_12_Task_Performance.csv"), TABLES / "TableS7_Descriptive_Mixed_Performance.csv")
    return points, merged, pd.DataFrame(recomputed)


RELIABILITY_FILES = [
    ("Information-source ablation", A/"M04_Performance.csv", "Fixed compact ExtraTrees shared-cohort diagnostic"),
    ("Information-source paired comparisons", A/"M04_Paired_Effects.csv", "Matched frozen OOF with grouped resampling"),
    ("BDE incremental effect", A/"M04_BDE_Inherited_Pairing.csv", "PX05 within-cohort fixed ExtraTrees, strict-P–X and other cohorts separately"),
    ("BDE reference provenance", PX/"PX02_Record_BDE_Mapping.csv", "Per-record structural and chemistry gates, separates historical DFT-origin values and archived ML values"),
    ("BDE original calculations", TECH/"BDE02_Calculation_Provenance_Registry.csv", "Source calculation or evidence gap"),
    ("BDE increment full scores", PX/"PX05_Performance.csv", "Negative and positive changes retained, no general improvement claim"),
    ("Dummy", M/"M05_Dummy_Model_Comparison.csv", "Dummy model matched to protocol/scope; historical study"),
    ("Learning curves", M/"M05_Learning_Curve_Summary.csv", "Fixed low-capacity learners, independent Group-B counts and fold/sampling variation"),
    ("Y-scrambling", R/"R03_Formal_Y_Scrambling_Status.csv", "Zero formal repeats across final model roster, p-values unavailable"),
    ("Interpretability methods", F/"F04_Final_Interpretation_Method_Registry.csv", "UL94 exact grouped Shapley on finite panel; other sensitivity and component arithmetic kept distinct"),
    ("Interpretability estimates", F/"F04_Final_Model_SHAP_And_Contribution_Evidence.csv", "Method, route and model SHA coded at per-result level"),
    ("Paired structure edits", F/"F05_Final_Structure_Edit_Response.csv", "Frozen model responses and domain qualifiers, changes are predictions"),
    ("Probability calibration", R/"R03_UL94_Calibrated_Probability_By_Case.csv", "Fixed probabilities and threshold; literature cases retain scenario"),
    ("External probability reliability bins", R/"R03_UL94_Fixed_Probability_Reliability_Bins.csv", "Five fixed equal-width bins where populated"),
    ("PICP and MPIW", F/"F02_Research_Model_Interval_Evaluation.csv", "Empirical intervals by matched route and cohort, explicit availability"),
    ("Interval contract", F/"F02_Research_Model_Interval_Registry.csv", "Empirical widths, residual sources and calibration-group support"),
    ("External residual and Bland–Altman", R/"R03_Residual_And_Bland_Altman_Per_Key.csv", "Prediction minus observed, per-case paired mean; external scenario retained"),
    ("External reliability", R/"R03_Final_External_Reliability_Statistics.csv", "Descriptive agreement and group-resampled uncertainty retained where eligible"),
    ("Multicomponent AD", F/"F03_Training_And_External_AD_Evaluation.csv", "Main, co-additive, curing agent, physical and protocol strata"),
    ("AD rule scope", F/"F03_Final_Model_AD_Contract.csv", "Signed component and route-specific support contract"),
    ("Candidate joint AD and intervals", R/"M09B_AD_And_Interval_Registry.csv", "Warnings and missing same-route support retained, including calibrated UL94 probability evidence"),
]


def reliability_tables():
    entries = []
    for topic, path, scope in RELIABILITY_FILES:
        frame = read(path)
        rows = len(frame)
        status = "Missing_Evidence" if topic == "Y-scrambling" else "Confirmed_Compliant"
        fields = [c for c in frame.columns if any(x in c.lower() for x in
                  ("model_id","model_sha","protocol","model_task","p_value","repeats","picp","mpiw","interval",
                   "domain","role_support","bde_kj","cohort"))]
        entries.append(dict(Topic=topic, Source=rel(path), Rows=rows, Scope_And_Limits=scope,
                            Identity_Or_Statistic_Fields="|".join(fields), Audit_Status=status))
    save(pd.DataFrame(entries), OUT/"Final_Model_Reliability_Summary.csv")


def candidate_tables():
    library_p = R/"M09A_Combined_Candidate_Library.csv"
    role_p = R/"M09A_Candidate_Role_And_Admission.csv"
    pred_p = R/"M09B_Research_Model_Predictions.csv"
    library, roles, pred = map(read,(library_p,role_p,pred_p))
    rank_tables = []
    for objectives, word in [(3,"Three"),(4,"Four"),(6,"Six")]:
        p = R/f"M09B_Pareto_{word}_Objectives.csv"
        frame = read(p)
        assert len(frame) == 496 and frame.Structure_ID.nunique() == 248
        rank_tables.append(frame.assign(Objectives=objectives, Ranking_Source=rel(p)))
    ranks = pd.concat(rank_tables,ignore_index=True)
    ranked = set(ranks.Structure_ID)
    assert len(library) == 463 and library.Structure_ID.is_unique and len(set(library.Structure_ID) - ranked) == 215
    assert pred.Structure_ID.nunique() == 248
    assert not ranks.Full_Observed_AD_Support.any() and not ranks.Supported_Empirical_Widths_For_All_Regressions.any()
    idx = read(R/"R01_Final_12_Research_Model_Registry.csv").set_index("Task")
    assert pred.Model_ID.eq(pred.Task.map(idx.Model_ID)).all() and pred.Model_SHA256.eq(pred.Task.map(idx.Model_SHA256)).all()
    model_identity_by_endpoint = json.dumps({task:dict(Model_ID=idx.at[task,"Model_ID"],Model_SHA256=idx.at[task,"Model_SHA256"])
                                            for task in sorted(pred.Task.unique())},sort_keys=True)
    ranks["Endpoint_Model_Identity_JSON"] = model_identity_by_endpoint
    summary = library.merge(roles[["Structure_ID","Ordinary_Additive_Pathway","Formal_Screening_Admission",
                                   "Role_Dependent_Input_Condition","Status"]],on="Structure_ID",validate="one_to_one")
    summary["Included_In_Formal_Pareto_Screen"] = summary.Structure_ID.isin(ranked)
    summary["Library_Source"], summary["Admission_Source"] = rel(library_p), rel(role_p)
    grade_p = OUT/"M10D_Final_Candidate_Evidence_Grades.csv"
    grades = read(grade_p)
    assert grades.Structure_ID.is_unique and set(grades.Structure_ID).issubset(set(summary.Structure_ID))
    grade_fields = [c for c in grades.columns if c not in summary.columns]
    if grade_fields:
        summary = summary.merge(grades[["Structure_ID",*grade_fields]],on="Structure_ID",how="left",validate="one_to_one")
    save(summary,OUT/"Final_Candidate_Design_And_Screening_Summary.csv")
    save(ranks,TABLES/"TableS6_All_Three_Four_Six_Objective_Pareto_Rows.csv")
    save(ranks[ranks.Top20_With_Ties], TABLES/"TableS6_Flux_Specific_Top20_With_Ties.csv")
    return library, summary, ranks, pred


def finish_inputs():
    files = sorted(READS)
    save(pd.DataFrame(dict(Path=rel(p),Bytes=p.stat().st_size,SHA256=sha256(p.read_bytes()).hexdigest())
                      for p in files), OUT/"M10E_Consumed_Inputs_SHA256.csv")
