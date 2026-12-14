"""Fixed empirical reliability statistics for the accepted research protocols."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RESULTS = HERE.parent
P1 = RESULTS / "V6_Final_Model_Release_HC05_P1"
P4 = RESULTS / "V6_M07_P4_M08_P1_Final_External_and_Design_Interpretation"
P5A = RESULTS / "V6_M07_P5_A_Research_Model_Deployment_Recovery_Audit"
P5B1 = RESULTS / "V6_M07_P5_B1_Research_Model_Recovery_and_External_Evaluation"
P5B3 = RESULTS / "V6_M07_P5_B3_S202_Research_Model_Recovery_and_External_Evaluation"
M06 = RESULTS / "V6_M04_M08_Final_Scientific_Validation" / "M06_Calibration_Uncertainty"
FROZEN = RESULTS / "V6_Final_Frozen_Modeling_Data"
OOF = P1 / "P108_Final_Research_OOF.csv"
EXTERNAL = P5B3 / "P549_Final_Research_External_Predictions.csv"
REGISTRY = P5B3 / "P549_Final_12_Task_Model_Registry.csv"
PERFORMANCE = P5B3 / "P549_Final_Research_External_Performance.csv"
DOWNSTREAM = P5B3 / "P551_Final_Model_Downstream_Consistency.csv"
INPUT_CONTRACT = P5A / "P503_Research_Model_Input_Contract.csv"
UL94_RECEIPT = P5B1 / "P519_Model_Interval_AD_Interpretation_Consistency.csv"
NATIVE_RESIDUALS = M06 / "M06_Research_Calibration_Residuals.csv"
NATIVE_SUPPORT = M06 / "M06_Research_Interval_Path_Support.csv"
M06_PROTOCOL = M06 / "M06_Uncertainty_Protocol.json"
M06_RULES = M06 / "M06_Deployment_Interval_Rules.csv"
M06_SEAL = M06 / "M06_Artifacts_SHA256.csv"
UL94_CONTRACT = M06 / "M06_UL94_Calibration_Contract.csv"
UL94_OOF = M06 / "M06_UL94_Probability_OOF.csv"
UL94_EVAL = M06 / "M06_UL94_Probability_Evaluation.csv"
UL94_BINS = M06 / "M06_UL94_Reliability_Bins.csv"
APPLICATION = P1 / "P104_Deployment_Release_Manifest.json"
FOLDS = FROZEN / "V6_Final_Fold_Membership.csv"
ELIGIBILITY = FROZEN / "V6_Final_Task_Eligibility.csv"

MATCHED = "Matched_Modified"
NEAT = "Neat_EP"
FALLBACK = "Modified_No_Measured_Fallback"
UNKNOWN = "Role_Unspecified_No_Measured_Fallback"
PROSPECTIVE = "Strict_Independent_Preknown"
TIMING_PROXY = "Historical_Strict_Preknown_Timing_Subset"
POOLED = "All_Scored"
NATIVE = "Historical_Native_Inner_Residuals_Held_Outer_Evaluation"
CROSS = "Historical_Disjoint_Fold_OOF_Residual_Cross_Evaluation"
OUTSIDE = "Supplementary_P549_External_With_Fixed_OOF_Width"
MIN_GROUPS = 8
NOMINAL = 0.9
CLASSIFIER = "UL94_V0"

LIMITS = {
    NATIVE: "Group-held native inner residuals within the corresponding outer training partition. Historical protocol selection and inner candidate/weight adaptation remain.",
    CROSS: "Width excludes the entire test outer fold and its Group-Bs. Other folds' historical predictors could have trained on these groups. Residual-level cross-evaluation only, with historical selection adaptation.",
    OUTSIDE: "Width is fixed using same-scenario historical outer OOF only. Prior development exposure, fold-protocol to all-roster transfer, and small external source counts limit interpretation.",
}
WIDTH_METHOD = "Symmetric untruncated original-scale interval using the 0.90 quantile of absolute residuals. Each Group-B has total weight 1. Minimum 8 Group-Bs per width."

# Explicit P549 native runtime routes allowed for each matching OOF scenario.
EXTERNAL_ROUTES = {
    "LOI": ("Direct", "Direct"),
    "PHRR": ("Matched_CCI_Fusion", "Full_Fallback"),
    "THR": ("Matched_R3", "Neat_CCI_Fusion"),
    "Tg": ("Known", "Direct"),
    "TS_MPa": ("Matched_Bank_Winner", "Full_Fallback"),
    "FS_MPa": ("Primary", "Fallback"),
    "Char_yield": ("Direct", "Direct"),
    "Delta_LOI": ("Primary", ""),
    "Delta_PHRR": ("Known", ""),
    "Delta_THR": ("Direct", ""),
    "Delta_CY": ("Primary", ""),
}


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def rel(path):
    return path.relative_to(ROOT).as_posix()


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def positions(values):
    return sha256("\n".join(sorted(values)).encode()).hexdigest()


def empirical_width(residuals):
    ordered = residuals.sort_values("Absolute_Error", kind="stable")
    assert np.isfinite(ordered.Absolute_Error).all() and ordered.Absolute_Error.ge(0).all()
    weights = 1 / ordered.groupby("Group_B_ID").Absolute_Error.transform("size")
    boundary = NOMINAL * weights.sum()
    index = np.searchsorted(weights.cumsum().to_numpy(), boundary)
    return float(ordered.Absolute_Error.iloc[index])


def describe_residuals(block):
    if block.empty:
        return {}
    residual = block.Residual_Observed_Minus_Prediction
    absolute = block.Absolute_Error
    return {
        "Residual_Mean_Observed_Minus_Prediction": residual.mean(),
        "Residual_Min": residual.min(), "Residual_Q10": residual.quantile(0.1),
        "Residual_Median": residual.median(), "Residual_Q90": residual.quantile(0.9),
        "Residual_Max": residual.max(), "Absolute_Residual_Median": absolute.median(),
        "Absolute_Residual_Q90_Unweighted": absolute.quantile(0.9),
    }


def interval_parameters(pool):
    groups = pool.Group_B_ID.nunique()
    return {
        "Calibration_Rows": len(pool),
        "Calibration_Group_B": groups,
        "Calibration_Record_IDs_SHA256": positions(pool.Record_ID),
        "Calibration_Group_B_IDs_SHA256": positions(pool.Group_B_ID.unique()),
        "Calibration_Outer_Folds": "|".join(sorted(pool.Outer_Fold.unique())),
        "Half_Width": empirical_width(pool) if groups >= MIN_GROUPS else np.nan,
    }


def add_residuals(block):
    block = block.copy()
    for field in ("Target", "Prediction"):
        block[field] = pd.to_numeric(block[field], errors="raise")
    assert np.isfinite(block[["Target", "Prediction"]]).all().all()
    residual = block.Target - block.Prediction
    return block.assign(Residual_Observed_Minus_Prediction=residual, Absolute_Error=residual.abs())


def other_outer_folds(pool, outer_fold):
    return pool.loc[pool.Outer_Fold.ne(outer_fold)]


def native_allowed(task, cohort, archive_scope):
    if task in {"Delta_CY", "FS_MPa"}:
        return cohort == MATCHED
    if archive_scope == "Measured":
        return cohort == MATCHED
    if archive_scope == "Neat":
        return cohort == NEAT
    return archive_scope == "All"


def all_oof(folds, models):
    oof = add_residuals(read(OOF))
    assert len(oof) == 4186 and not oof.duplicated(["Task", "Record_ID"]).any()
    assert oof.groupby(["Task", "Group_B_ID"]).Outer_Fold.nunique().eq(1).all()
    outer_keys = ["Task", "Outer_Fold", "Record_ID", "Group_B_ID"]
    oof_folds = folds.loc[folds.Split_Role.eq("outer_test"), outer_keys]
    assert set(map(tuple, oof[outer_keys].to_numpy())) == set(map(tuple, oof_folds.to_numpy()))
    assert oof.Model_ID.eq(oof.Task.map(models.Historical_OOF_Model_ID)).all()
    eligible = read(ELIGIBILITY).query('Formal_Admission == "Yes"')
    targets = oof.merge(eligible[["Task", "Record_ID", "Role", "Group_B_ID", "Target_Usable"]],
                        on=["Task", "Record_ID", "Group_B_ID"], validate="one_to_one")
    assert len(targets) == len(oof) and targets.Role.eq(targets.Frozen_Material_Role).all()
    np.testing.assert_allclose(targets.Target, targets.Target_Usable.astype(float), rtol=0, atol=1e-10)
    measured = oof.Uses_Measured_Baseline.eq("True")
    # P503 confirms numeric comparator columns on all five Delta_LOI historical selections.
    actual_matched = oof.Baseline_Stratum.isin(["Historical_Conditional", "Strict_Preknown"])
    measured |= oof.Task.eq("Delta_LOI") & actual_matched
    assert measured.eq(actual_matched).all()
    assert oof.loc[measured, "Frozen_Material_Role"].eq("Modified").all()
    role = oof.Frozen_Material_Role.map({"Neat": NEAT, "Modified": FALLBACK, "": UNKNOWN})
    oof["Cohort"] = role.mask(measured, MATCHED)
    return oof.assign(Uses_Actual_Measured_Baseline=measured)


def native_residuals(folds, oof):
    archive = add_residuals(read(NATIVE_RESIDUALS))
    keys = ["Task", "Outer_Fold", "Inner_Fold", "Record_ID", "Group_B_ID"]
    validation = folds.loc[folds.Split_Role.eq("inner_validation"), keys]
    assert not archive.duplicated(["Task", "Outer_Fold", "Record_ID"]).any()
    confirm = archive.merge(validation, on=keys, validate="one_to_one")
    assert len(confirm) == len(archive)
    shared = ["Task", "Record_ID", "Group_B_ID", "Model_ID"]
    metadata = oof[shared + ["Cohort", "Target", "Outer_Fold"]].rename(
        columns={"Target": "OOF_Target", "Outer_Fold": "Historical_Row_Outer_Fold"})
    confirmed = archive.merge(metadata, on=shared, validate="many_to_one")
    assert len(confirmed) == len(archive)
    assert confirmed.Outer_Fold.ne(confirmed.Historical_Row_Outer_Fold).all()
    np.testing.assert_allclose(confirmed.Target, confirmed.OOF_Target, rtol=0, atol=1e-10)
    support = read(NATIVE_SUPPORT).set_index(["Task", "Outer_Fold"], verify_integrity=True)
    assert set(support.Status) == {"Native_Full_Archive", "Native_Partial_Route"}
    return confirmed


def apply_interval(block, parameters, method, fallback_reason="Fewer than 8 calibration Group-Bs"):
    width = parameters["Half_Width"]
    data = block.assign(Method=method, **parameters)
    data["Lower"] = block.Prediction - width
    data["Upper"] = block.Prediction + width
    data["Width"] = 2 * width
    valid = np.isfinite(width)
    data["Covered"] = block.Target.between(data.Lower, data.Upper) if valid else pd.NA
    data["Audit_Status"] = "Potential_Risk" if valid else "Missing_Evidence"
    data["Interval_Status"] = "Empirical_Only" if valid else "Cannot_Reliably_Calibrate"
    data["Reason"] = LIMITS[method] if valid else fallback_reason
    return data


def group_held_evaluation(oof, archive, archive_path):
    parts = []
    for (task, outer, cohort), held in oof.groupby(["Task", "Outer_Fold", "Cohort"], sort=True):
        if archive_path:
            candidate = archive.loc[archive.Task.eq(task) & archive.Outer_Fold.eq(outer)]
            scope = candidate.Archive_Scope.unique()
            assert len(scope) == 1
            usable = native_allowed(task, cohort, scope[0])
            calibration = candidate.loc[candidate.Cohort.eq(cohort) & usable]
            method = NATIVE
            reason = "Same-route native inner archive unavailable" if not usable else "Fewer than 8 calibration Group-Bs"
        else:
            calibration = other_outer_folds(oof.loc[oof.Task.eq(task) & oof.Cohort.eq(cohort)], outer)
            method = CROSS
            reason = "Fewer than 8 calibration Group-Bs outside the full held outer fold"
        assert set(calibration.Group_B_ID).isdisjoint(held.Group_B_ID)
        assert set(calibration.Record_ID).isdisjoint(held.Record_ID)
        parts.append(apply_interval(held, interval_parameters(calibration), method, reason))
    return pd.concat(parts, ignore_index=True)


def deployment_rules(oof):
    rules = []
    for (task, cohort), calibration in oof.groupby(["Task", "Cohort"], sort=True):
        parameters = interval_parameters(calibration)
        usable = np.isfinite(parameters["Half_Width"])
        rules.append({"Task": task, "Cohort": cohort, **parameters, **describe_residuals(calibration),
                      "Audit_Status": "Potential_Risk" if usable else "Missing_Evidence",
                      "Interval_Status": "Empirical_Only" if usable else "Cannot_Reliably_Calibrate",
                      "Reason": LIMITS[OUTSIDE] if usable else "Fewer than 8 same-route calibration Group-Bs"})
    return rules


def external_evaluation(raw, rules):
    external = add_residuals(raw.rename(columns={"Observed": "Target", "Model_ID": "External_Model_ID"}))
    assert external.Strict_Independent_Preknown.eq("False").all()
    matched = external.Research_Scenario.eq("Historical_Conditional")
    neat = external.Is_Neat_EP.eq("True")
    assert (matched | neat).all() and (matched & neat).sum() == 0
    assert external.loc[matched, "Baseline_Tier"].eq("Historical_Conditional").all()
    assert external.loc[neat, "Baseline_Tier"].eq("Unavailable").all()
    assert external.Prediction_Scale.eq(np.where(external.Task.str.startswith("Delta_"),
                                               "Measured_Baseline_Conditional_Delta", "Absolute_Endpoint")).all()
    external["Cohort"] = np.where(matched, MATCHED, NEAT)
    external["Coverage_Source_Cluster"] = external.DOI
    assert external.Coverage_Source_Cluster.ne("").all()
    parameters = {(row["Task"], row["Cohort"]): row for row in rules}
    parts = []
    for (task, cohort), test in external.groupby(["Task", "Cohort"], sort=True):
        assert test.Route.eq(EXTERNAL_ROUTES[task][0 if cohort == MATCHED else 1]).all()
        entry = parameters[task, cohort]
        keys = ("Calibration_Rows", "Calibration_Group_B", "Calibration_Record_IDs_SHA256",
                "Calibration_Group_B_IDs_SHA256", "Calibration_Outer_Folds", "Half_Width")
        parts.append(apply_interval(test, {key: entry[key] for key in keys}, OUTSIDE, entry["Reason"]))
    return pd.concat(parts, ignore_index=True)


def evaluation_summary(data, external):
    descriptions = []
    cluster = "Coverage_Source_Cluster" if external else "Group_B_ID"
    for (task, method), block in data.groupby(["Task", "Method"], sort=True):
        scopes = [(POOLED, "", block)]
        scopes.extend((cohort, "", part) for cohort, part in block.groupby("Cohort", sort=True))
        if external:
            scopes.extend((cohort, f"Heat_Flux={heat}", part) for (cohort, heat), part in
                          block.loc[block.Cone_flux_kW_m2.ne("")].groupby(["Cohort", "Cone_flux_kW_m2"], sort=True))
        else:
            scopes.extend((cohort, f"Outer_Fold={fold}", part) for (cohort, fold), part in
                          block.groupby(["Cohort", "Outer_Fold"], sort=True))
            timing = block.loc[block.Baseline_Stratum.eq("Strict_Preknown")]
            scopes.append((MATCHED, TIMING_PROXY, timing))
        for cohort, stratum, part in scopes:
            if part.empty:
                continue
            scored = part.loc[part.Width.notna()].copy()
            scored["Covered"] = scored.Covered.astype(bool)
            group_cov = scored.groupby(cluster).Covered.agg(["mean", "all"])
            descriptions.append({
                "Task": task, "Method": method, "Cohort": cohort, "Stratum": stratum,
                "Eligible_Rows": len(part), "Interval_Rows": len(scored), "Missing_Interval_Rows": len(part)-len(scored),
                "Eligible_Group_B": "" if external else part[cluster].nunique(),
                "Interval_Group_B": "" if external else scored[cluster].nunique(),
                "Eligible_External_DOI_Clusters": part[cluster].nunique() if external else "",
                "Interval_External_DOI_Clusters": scored[cluster].nunique() if external else "",
                "Covered_Rows": int(scored.Covered.sum()), "PICP": scored.Covered.mean(),
                "PICP_Equal_Cluster": group_cov["mean"].mean(),
                "Fraction_All_Rows_Within_Cluster_Covered": group_cov["all"].mean(),
                "Mean_Interval_Width": scored.Width.mean(), "Median_Interval_Width": scored.Width.median(),
                "Min_Interval_Width": scored.Width.min(), "Max_Interval_Width": scored.Width.max(),
                "Minimum_Calibration_Group_B": part.Calibration_Group_B.min(),
                "Audit_Status": "Potential_Risk" if len(scored) else "Missing_Evidence",
                "Interval_Status": ("Empirical_Only" if len(scored) == len(part) else
                                    "Partial_Empirical_Support" if len(scored) else "Cannot_Reliably_Calibrate"),
                "Reason": LIMITS[method] if len(scored) else "No evaluable intervals with sufficient same-route residual groups",
                **describe_residuals(part),
            })
    return descriptions


def ul94_evidence(models, oof, external, performance, inputs):
    identity = models.loc[CLASSIFIER]
    prior = read(UL94_RECEIPT).set_index("Task").loc[CLASSIFIER]
    application = read(P4 / "P401_Final_Model_Binding_Registry.csv")
    binding = application.loc[application.Task.eq(CLASSIFIER)].iloc[0]
    assert binding.Scenario == "Pred-A"
    assert prior.Model_ID == binding.Model_ID == identity.Research_Deployment_ID == identity.Existing_Application_Model_IDs
    assert prior.Recovery_Status == identity.Release_Status == "Exact_Reuse"
    manifest = json.loads(APPLICATION.read_text(encoding="utf-8-sig"))
    release, = [item for item in manifest["Bindings"] if item.get("Model_ID") == binding.Model_ID]
    assert prior.Research_Protocol_ID == identity.Historical_Research_Protocol_ID == release["Archived_ID"]
    assert binding.Protocol_ID == release["Resolver_Contract"]
    path = ROOT / binding.Model_Path
    assert digest(path) == binding.Model_SHA256 == identity.Research_Deployment_SHA256 == release["Model_SHA256"]
    assert digest(M06_RULES) == prior.Same_Protocol_Existing_M06_SHA == binding.M06_Empirical_Rules_SHA256
    inputs.add(path)
    deployed = json.loads(path.read_text(encoding="utf-8-sig"))
    assert deployed["Threshold"] == 0.5 and deployed["Model_ID"] == binding.Model_ID
    components = read(UL94_CONTRACT)
    contract = components.loc[components.Outer_Fold.eq("Full_Roster_Refit")]
    assert len(contract) == 2 and contract.Model_ID.eq(identity.Research_Deployment_ID).all()
    assert components.Threshold.eq("0.5").all()
    assert contract.Weight_First.astype(float).eq(deployed["Weight"]).all()
    for component in deployed["Components"]:
        model_path = ROOT / component["Model_Path"]
        assert digest(model_path) == component["Model_SHA256"]
        inputs.add(model_path)
        row, = contract.loc[contract.Component.eq(component["Protocol"])].itertuples()
        assert row.Calibrator == component["Calibrator"]["Model_Path"]
        assert row.Calibrator_SHA256 == component["Calibrator"]["Model_SHA256"]
    for row in components.itertuples():
        path = ROOT / row.Calibrator
        assert digest(path) == row.Calibrator_SHA256
        inputs.add(path)
    prior_oof = read(UL94_OOF).sort_values("Record_ID")
    baseline = oof.sort_values("Record_ID")
    assert len(prior_oof) == len(baseline) == 580 and prior_oof.Threshold.eq("0.5").all()
    keys = ["Record_ID", "Model_ID", "Outer_Fold", "Group_B_ID", "Score", "Score_Kind"]
    pd.testing.assert_frame_equal(prior_oof[keys].reset_index(drop=True), baseline[keys].reset_index(drop=True))
    assert len(external) == 30 and external.Threshold.eq("0.5").all()
    assert external.Score_Kind.eq("HC04_Group_Held_Sigmoid_Then_Fusion").all()
    p = external.Probability_Positive.astype(float)
    assert p.between(0, 1).all() and p.ge(0.5).astype(float).eq(external.Prediction.astype(float)).all()
    outside = performance.loc[performance.Task.eq(CLASSIFIER) & performance.Evaluation_Identity.eq("Research") &
                              performance.N.ne("")]
    brier = ((p-external.Observed.astype(float))**2).mean()
    assert np.isclose(brier, float(outside.loc[outside.Scope.eq("Full_Legal"), "Brier"].iloc[0]), rtol=0, atol=1e-12)
    metrics = ("Threshold", "Brier", "ROC_AUC", "Macro_F1", "Balanced_Accuracy", "TN", "FP", "FN", "TP")
    summaries = []
    for row in read(UL94_EVAL).to_dict("records"):
        summaries.append({"Task": CLASSIFIER, "Method": "Exact_Reuse_M06_Probability_OOF",
                          "Cohort": "Pred-A", "Stratum": row["Outer_Fold"], "Eligible_Rows": row["Rows"],
                          "Eligible_Group_B": row["Groups"], "ECE_M06_10bin": row["ECE"],
                          "Average_Precision": row["Average_Precision"], "Evidence": rel(UL94_EVAL),
                          **{metric: row[metric] for metric in metrics}})
    for row in outside.to_dict("records"):
        summaries.append({"Task": CLASSIFIER, "Method": "Exact_Reuse_P549_Probability_External",
                          "Cohort": row["Scope"], "Stratum": row["Source_ID"], "Eligible_Rows": row["N"],
                          "Eligible_External_DOI_Clusters": row["Sources"], "Source_Evaluation_Status": row["Status"],
                          "ECE_P549_5bin": row["ECE_5bin"], "Average_Precision": row["AP"], "Evidence": row["Metric_Receipt"],
                          **{metric: row[metric] for metric in metrics}})
    for row in summaries:
        row.update(Audit_Status="Confirmed_Compliant", Interval_Status="Not_Applicable_Classification",
                   Reason="Exact existing Pred-A probability calibration and threshold 0.5. No regression interval. Historical protocol OOF and retrospective external scores retain their original boundaries.")
    rule = {"Task": CLASSIFIER, "Cohort": "Pred-A", "Audit_Status": "Confirmed_Compliant",
            "Interval_Status": "Exact_Reuse_Calibrated_Probability_Only", "Threshold": 0.5,
            "Calibration_Rows": 580, "Calibration_Group_B": 120,
            "Historical_Evaluation_Rows": 580, "Historical_Evaluation_Group_B": 120,
            "Historical_Brier": summaries[0]["Brier"], "Historical_ECE_M06_10bin": summaries[0]["ECE_M06_10bin"],
            "Calibration_Contract": rel(UL94_CONTRACT), "Existing_M06_Rules_SHA256": digest(M06_RULES),
            "Calibration_Components": "|".join(contract.Calibrator),
            "Calibration_Component_SHA256s": "|".join(contract.Calibrator_SHA256),
            "Weight_First_Component": contract.Weight_First.iloc[0],
            "Probability_Reliability_Bins": rel(UL94_BINS), "Reason": prior.Calibration,
            "External_Scored_Rows": 30, "External_DOI_Clusters": external.DOI.nunique(),
            "New_Estimator_Fits": 0, "New_Calibrator_Fits": 0, "New_Model_Inference_Calls": 0,
            "Source_Evidence": "|".join(map(rel, [UL94_RECEIPT, UL94_EVAL, UL94_OOF, PERFORMANCE]))}
    return rule, summaries


def build(output=HERE):
    inputs = {OOF, EXTERNAL, REGISTRY, PERFORMANCE, DOWNSTREAM, INPUT_CONTRACT, UL94_RECEIPT,
              NATIVE_RESIDUALS, NATIVE_SUPPORT, M06_PROTOCOL, M06_RULES, M06_SEAL, UL94_CONTRACT,
              UL94_OOF, UL94_EVAL, UL94_BINS, FOLDS, ELIGIBILITY, APPLICATION,
              P4 / "P401_Final_Model_Binding_Registry.csv"}
    expected = read(M06_SEAL).set_index("Path")
    for path in (NATIVE_RESIDUALS, NATIVE_SUPPORT, UL94_CONTRACT, UL94_OOF, UL94_EVAL, UL94_BINS, M06_RULES):
        assert digest(path) == expected.at[rel(path), "SHA256"]
    models = read(REGISTRY).set_index("Task", verify_integrity=True)
    downstream = read(DOWNSTREAM).set_index("Task", verify_integrity=True)
    identity_fields = ["Historical_Research_Protocol_ID", "Historical_OOF_Model_ID",
                       "Research_Deployment_ID", "Research_Deployment_SHA256"]
    pd.testing.assert_frame_equal(models[identity_fields], downstream[identity_fields])
    contracts = read(INPUT_CONTRACT).set_index("Task", verify_integrity=True)
    assert contracts.Research_Model_ID.reindex(models.index).eq(models.Historical_Research_Protocol_ID).all()
    assert contracts.loc["Delta_LOI", "Protocol_Detail"].startswith("S202 S2_Fixed_Refit: measured comparator")
    folds = read(FOLDS).query('Analysis_Set == "Primary_Group_B_Final"')
    oof = all_oof(folds, models)
    regressions = oof.loc[oof.Task.ne(CLASSIFIER)]
    archive = native_residuals(folds, regressions)
    native = group_held_evaluation(regressions, archive, archive_path=True)
    cross = group_held_evaluation(regressions, archive, archive_path=False)
    rules = deployment_rules(regressions)

    # The supplementary labels enter only after all calibration widths and eligibility gates are fixed.
    external = read(EXTERNAL)
    assert len(external) == 147 and not external.duplicated(["Task", "Record_ID"]).any()
    assert external.Model_ID.eq(external.Task.map(models.Research_Deployment_ID)).all()
    assert external.Model_SHA256.eq(external.Task.map(models.Research_Deployment_SHA256)).all()
    assert external.Protocol_ID.eq(external.Task.map(models.Historical_Research_Protocol_ID)).all()
    assert external.Strict_Independent_Preknown.eq("False").all()
    external_reg = external_evaluation(external.loc[external.Task.ne(CLASSIFIER)], rules)
    classifier, classification_metrics = ul94_evidence(
        models, oof.loc[oof.Task.eq(CLASSIFIER)], external.loc[external.Task.eq(CLASSIFIER)], read(PERFORMANCE), inputs)
    all_methods = pd.concat([native, cross], ignore_index=True)
    summaries = evaluation_summary(all_methods, external=False) + evaluation_summary(external_reg, external=True)
    ext_groups = set(external_reg[["Task", "Cohort"]].itertuples(index=False, name=None))
    for entry in rules:
        task, cohort = entry["Task"], entry["Cohort"]
        rows = regressions.loc[regressions.Task.eq(task) & regressions.Cohort.eq(cohort)]
        ext = external_reg.loc[external_reg.Task.eq(task) & external_reg.Cohort.eq(cohort)]
        entry.update(
            Historical_Evaluation_Rows=len(rows), Historical_Evaluation_Group_B=rows.Group_B_ID.nunique(),
            Historical_Routing="|".join(sorted(rows.Routing.unique())).strip("|") or "Unset_In_P108",
            Actual_External_Route="|".join(sorted(ext.Route.unique())),
            Endpoint_Unit="|".join(sorted(external_reg.loc[external_reg.Task.eq(task), "Endpoint_Unit"].unique())),
            Historical_Native_Evaluated_Rows=int((native.Task.eq(task) & native.Cohort.eq(cohort) & native.Width.notna()).sum()),
            Historical_Cross_Evaluated_Rows=int((cross.Task.eq(task) & cross.Cohort.eq(cohort) & cross.Width.notna()).sum()),
            External_Scored_Rows=len(ext), External_DOI_Clusters=ext.DOI.nunique(),
            External_Evaluated_Rows=int(ext.Width.notna().sum()),
            Strict_Prospective_Calibration_Status="Missing_Evidence",
            Source_Evidence="|".join(map(rel, [OOF, INPUT_CONTRACT, NATIVE_RESIDUALS, NATIVE_SUPPORT, M06_PROTOCOL])),
            Width_Method=WIDTH_METHOD, Nominal_Quantile=NOMINAL, Minimum_Calibration_Group_B=MIN_GROUPS,
            Coverage_Guarantee=False, New_Estimator_Fits=0, New_Calibrator_Fits=0, New_Model_Inference_Calls=0)
        if (task, cohort) not in ext_groups:
            summaries.append({"Task": task, "Cohort": cohort, "Method": OUTSIDE, "Eligible_Rows": 0,
                              "Interval_Rows": 0, "Eligible_External_DOI_Clusters": 0,
                              "Audit_Status": "Missing_Evidence", "Interval_Status": "No_Qualified_External_Rows",
                              "Reason": "No P549 score key in this exact model route and material cohort"})
    for task in EXTERNAL_ROUTES:
        for method in (NATIVE, OUTSIDE):
            summaries.append({"Task": task, "Cohort": PROSPECTIVE, "Method": method, "Eligible_Rows": 0,
                              "Interval_Rows": 0, "Audit_Status": "Missing_Evidence",
                              "Interval_Status": "Cannot_Reliably_Calibrate",
                              "Reason": "No independent prospective reference-matrix calibration/evaluation cohort. Historical timing proxy shown separately."})
    identity = models[identity_fields].reset_index()
    table = pd.DataFrame(rules+[classifier]).merge(identity, on="Task", validate="many_to_one")
    table["Model_Input_Contract"] = table.Task.map(contracts.Protocol_Detail)
    table.to_csv(output / "F02_Research_Model_Interval_Registry.csv", index=False, encoding="utf-8-sig")
    evaluation = pd.DataFrame(summaries+classification_metrics).merge(identity, on="Task", validate="many_to_one")
    evaluation.to_csv(output / "F02_Research_Model_Interval_Evaluation.csv", index=False, encoding="utf-8-sig")
    per_key = pd.concat([all_methods, external_reg], ignore_index=True).merge(identity, on="Task", validate="many_to_one")
    per_key.to_csv(output / "F02_Interval_Per_Key.csv", index=False, encoding="utf-8-sig")
    archive.to_csv(output / "F02_Native_Interval_Residuals.csv", index=False, encoding="utf-8-sig")
    used = pd.DataFrame([{"Path": rel(path), "Bytes": path.stat().st_size, "SHA256": digest(path)} for path in sorted(inputs)])
    used.to_csv(output / "F02_Consumed_Inputs_SHA256.csv", index=False, encoding="utf-8-sig")
    return {"tasks": len(models), "P108_keys": len(oof), "native_inner_residual_rows": len(archive),
            "regression_OOF_keys_with_native_width": int(native.Width.notna().sum()),
            "regression_OOF_keys_with_cross_width": int(cross.Width.notna().sum()),
            "supplementary_regression_external_keys": len(external_reg),
            "supplementary_regression_external_keys_with_width": int(external_reg.Width.notna().sum()),
            "UL94_OOF_keys": int(oof.Task.eq(CLASSIFIER).sum()),
            "UL94_external_keys": int(external.Task.eq(CLASSIFIER).sum()),
            "consumed_artifacts": len(inputs), "new_estimator_fits": 0, "new_calibrator_fits": 0, "new_inference_calls": 0}


if __name__ == "__main__":
    print(build())
