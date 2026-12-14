"""Reapply saved group-held calibration and fusion to validated UL94 component scores."""
import joblib
import numpy as np
import pandas as pd

from run_technical_closure import HC, HERE, ROOT, hash_file, prep_input_path, read, read_json, rel, write
from hc04_engine import calibration_input


def compare():
    manifest = read(HC / "HC04_Artifacts_SHA256.csv").set_index("Path")
    deployment = read(HERE / "TECH03_Deployment_Replay_Check.csv")
    good = deployment[(deployment.Task.eq("UL94_V0")) & deployment.Archive_Exact_Comparison.eq("Passed")]
    additions = []
    for fold in range(1, 6):
        path = HC / "Runs" / "UL94_V0" / f"outer_{fold}" / "checkpoint.json"
        if hash_file(path) != manifest.at[path.relative_to(HC).as_posix(), "SHA256"]:
            raise ValueError(f"HC04 checkpoint digest differs for UL94 fold {fold}")
        checkpoint = read_json(path)
        outer = [r for r in checkpoint["Selections"] if r["Phase"] == "Outer"]
        fusion = next(r for r in outer if r["Protocol"] == "Selected_Fusion")
        expected = {r["Record_ID"]: r for r in checkpoint["Outer_OOF"] if r["Protocol"] == "Selected_Fusion"}
        weight = fusion["Weight_First"]
        parts = []
        for name in fusion["Pair"]:
            branch = next(r for r in outer if r["Protocol"] == name)
            calibration = branch["Calibration"]
            ids = branch["Held_IDs"]
            source = ROOT / branch["Model_Path"]
            ref = good[(pd.to_numeric(good.Outer_Fold) == fold) & good.Model_Path.eq(rel(source))]
            if ref.empty or len(ids) != int(float(ref.iloc[0].Compared_Archive_Rows)):
                raise ValueError(f"Raw component replay has no exact held comparison: UL94 {fold} {name}")
            tr, te = set(branch["Train_IDs"]), set(ids)
            if set(calibration["Train_IDs"]) != tr or not te.isdisjoint(tr) or set(calibration["Tune_OOF_IDs"]) != tr:
                raise ValueError(f"Calibration touched held members: UL94 {fold} {name}")
            state_path = ROOT / calibration["Model_Path"]
            prep_input_path(state_path)
            if hash_file(state_path) != calibration["Model_SHA256"]:
                raise ValueError(f"Calibration digest differs: UL94 {fold} {name}")
            scores = read_json(source.with_suffix(".json"))["Result"]
            if scores["Score_Kind"] != "raw_probability" or scores["Prediction_IDs"] != ids:
                raise ValueError(f"Non-comparable classification scale: UL94 {fold} {name}")
            calibrator = joblib.load(state_path)
            if list(calibrator.classes_) != [0, 1]:
                raise ValueError(f"Classification semantics differ: UL94 {fold} {name}")
            p = pd.Series(calibrator.predict_proba(calibration_input(np.asarray(scores["Prediction"])))[:, 1], index=ids)
            parts.append(p)
            additions.append(dict(Check="Exact_Calibrator_Application", Task="UL94_V0", Arm=name,
                                  Outer_Fold=fold, Model_Path=rel(state_path), Model_SHA256=calibration["Model_SHA256"],
                                  Actual_Train_Rows=len(tr), Held_Rows=len(ids), Frozen_Group_Overlaps=0,
                                  Native_Entry_Point="hc04_engine.calibration_input → saved sigmoid",
                                  Scope="Same-fold raw probabilities came from separately checked genuine component replay",
                                  Score_Kind="calibrated_probability", Status="Confirmed_Compliant"))
        predicted = (weight * parts[0] + (1. - weight) * parts[1]).reindex(expected)
        if predicted.isna().any() or len(expected) != len(parts[0]) or len(expected) != len(parts[1]):
            raise ValueError(f"Incomplete fusion in UL94 {fold}")
        scores = np.array([r["Score"] for r in expected.values()])
        labels = np.array([r["Prediction"] for r in expected.values()])
        maxdiff = float(np.max(np.abs(predicted.to_numpy() - scores)))
        if maxdiff > 1e-8 or not np.array_equal(predicted.ge(.5).astype(int).to_numpy(), labels):
            raise ValueError(f"Selected fusion probabilities/threshold differ in UL94 {fold}")
        additions.append(dict(Check="Selected_Fusion_And_Threshold_Replay", Task="UL94_V0", Arm="Selected_Fusion",
                              Outer_Fold=fold, Held_Rows=len(expected), Finite_Count=len(expected),
                              Score_Kind="calibrated_probability", Compared_Archive_Rows=len(expected),
                              Archive_Exact_Comparison="Passed", Max_Absolute_Difference=maxdiff,
                              Comparison_Path=rel(path), Status="Confirmed_Compliant",
                              Scope=f"saved nonnegative weight {weight}; threshold 0.5; no recalibration or fitting",
                              Deployment_Boundary="Archive replay on frozen predictors; raw candidate release not frozen"))
    if sum(r["Held_Rows"] for r in additions if r["Check"] == "Selected_Fusion_And_Threshold_Replay") != 580:
        raise ValueError("UL94 primary replay does not cover 580 records")
    kept = deployment[~deployment.Check.isin({"Exact_Calibrator_Application", "Selected_Fusion_And_Threshold_Replay"})]
    write("TECH03_Deployment_Replay_Check.csv", kept.to_dict("records") + additions)
    print("UL94 replay passed: 10 saved calibrators, 5 frozen weighted outer predictions, 580 score/class rows.")


if __name__ == "__main__":
    compare()
