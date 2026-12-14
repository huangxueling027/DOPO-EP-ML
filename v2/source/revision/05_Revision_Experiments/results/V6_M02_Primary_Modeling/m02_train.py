"""Run the frozen V6 M02 primary nested evaluation and checkpoint each outer fold."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import warnings

for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
                              GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
                              VotingClassifier, VotingRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, mean_absolute_error, precision_recall_fscore_support,
                             r2_score, root_mean_squared_error, roc_auc_score)
from sklearn.svm import SVC, SVR
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PREP = HERE.with_name("V6_Final_Modeling_Preparation")
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(PREP)]
from final_features import FinalFoldFeatureSelection, arm_frame, semantic_flag
from final_folds import confirm_memberships, external_freeze

TASKS = ("LOI", "PHRR", "THR", "UL94_V0", "TS_MPa", "Tg", "FS_MPa", "Char_yield",
         "Delta_LOI", "Delta_PHRR", "Delta_THR", "Delta_CY")
PRIMARY = "Primary_Group_B_Final"
WINDOWS_TZ = timezone(timedelta(hours=8))
FILES = {
    "ledger": "V6_Task_Admission_And_Exclusion.csv",
    "folds": "V6_Fold_Membership.csv",
    "matrix": "V6_Model_Matrices.npz",
    "schema": "V6_Model_Matrix_Schema.json",
    "config": "V6_Train_Search_Freeze.json",
}


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, payload):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    tmp = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows).to_csv(tmp, encoding="utf-8-sig", index=False)
    tmp.replace(path)


def table(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")


@contextmanager
def exclusive_run():
    import msvcrt

    work = HERE / "M02_Formal_Run"
    work.mkdir(exist_ok=True)
    with (work / "M02_Run.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another M02 trainer already holds the run lock") from exc
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def group_weights(groups, labels=None):
    if labels is None:
        count = Counter(groups)
        return np.array([1 / count[group] for group in groups])
    keys = list(zip(labels, groups, strict=True))
    frequency = Counter(keys)
    group_totals = Counter(label for label, _ in frequency)
    if len(group_totals) != 2:
        raise ValueError("Group/class weighting requires both classes")
    return np.array([0.5 / group_totals[label] / frequency[label, group] for label, group in keys])


def columns_for_k(columns, ranks, k):
    ranked = sorted(ranks, key=lambda c: -ranks[c])
    included = set(ranked if k is None else ranked[:k])
    return tuple(c for c in columns if c in included or semantic_flag(c))


def make_selection(frame, train_ids, eval_ids, y_train, classification):
    train = frame.loc[list(train_ids)]
    eval_frame = frame.loc[list(eval_ids)]
    if (not y_train.index.equals(train.index) or train.index.intersection(eval_frame.index).size or
            not train.index.is_unique or not eval_frame.index.is_unique):
        raise ValueError("Training targets or inner/outer fit IDs do not match their declared partition")
    selector = FinalFoldFeatureSelection(train.columns, k=len(train.columns), classification=classification)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        selector.fit(train, y_train)
    return selector.transform(train), selector.transform(eval_frame), selector.columns_out_, selector


def estimator(family, option, definitions, classification, seed):
    params = dict(definitions[family][option])
    if family == "SoftVote":
        members = [(name.lower(), estimator(name, params["Member_Option"], definitions, classification, seed))
                   for name in params["Members"]]
        if classification:
            return VotingClassifier(members, voting="soft", weights=params["Weights"], n_jobs=1)
        return VotingRegressor(members, weights=params["Weights"], n_jobs=1)
    if family == "XGB":
        from xgboost import XGBClassifier, XGBRegressor
        cls = XGBClassifier if classification else XGBRegressor
        return cls(**params, random_state=seed, n_jobs=1, verbosity=0, device="cpu",
                   eval_metric="logloss" if classification else "rmse")
    if family == "LGBM":
        from lightgbm import LGBMClassifier, LGBMRegressor
        cls = LGBMClassifier if classification else LGBMRegressor
        return cls(**params, random_state=seed, n_jobs=1, verbosity=-1, force_col_wise=True)
    if family == "RF":
        cls = RandomForestClassifier if classification else RandomForestRegressor
        return cls(**params, random_state=seed, n_jobs=1)
    if family == "ExtraTrees":
        cls = ExtraTreesClassifier if classification else ExtraTreesRegressor
        return cls(**params, random_state=seed, n_jobs=1)
    if family == "GBDT":
        cls = GradientBoostingClassifier if classification else GradientBoostingRegressor
        return cls(**params, random_state=seed)
    if family == "Ridge" and not classification:
        return Ridge(**params)
    if family == "Logistic" and classification:
        return LogisticRegression(**params, random_state=seed, max_iter=3000)
    if family == "SVR" and not classification:
        return TransformedTargetRegressor(regressor=SVR(**params), transformer=StandardScaler())
    if family == "SVC" and classification:
        return SVC(**params, probability=False, random_state=seed)
    raise ValueError(f"Unsupported {family} for classification={classification}")


def predict(model, X, classification):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        if not classification:
            values = np.asarray(model.predict(X), dtype=float)
            return values, values, "original_units"
        if hasattr(model, "predict_proba"):
            col = list(model.classes_).index(1)
            score = np.asarray(model.predict_proba(X)[:, col], dtype=float)
            return (score >= .5).astype(int), score, "raw_probability"
        score = np.asarray(model.decision_function(X), dtype=float)
        return (score >= 0).astype(int), score, "decision_margin"


def metrics(y, prediction, classification, score=None, score_kind=None):
    if classification:
        score_kind = [score_kind] if isinstance(score_kind, str) else score_kind
        kinds = set(score_kind)
        precision, recall, f1, _ = precision_recall_fscore_support(y, prediction, labels=[0, 1], zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
        comparable = len(kinds) == 1 and len(set(y)) == 2
        return {
            "Macro_F1": float(f1_score(y, prediction, average="macro", zero_division=0)),
            "Balanced_Accuracy": float(balanced_accuracy_score(y, prediction)),
            "AP": float(average_precision_score(y, score)) if comparable else None,
            "ROC_AUC": float(roc_auc_score(y, score)) if comparable else None,
            "Brier_Uncalibrated": float(brier_score_loss(y, score)) if kinds == {"raw_probability"} else None,
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "Negative_Precision": float(precision[0]), "Negative_Recall": float(recall[0]), "Negative_F1": float(f1[0]),
            "Positive_Precision": float(precision[1]), "Positive_Recall": float(recall[1]), "Positive_F1": float(f1[1]),
            "Score_Kind": "|".join(sorted(kinds)),
        }
    outcome_varies = len(set(y)) > 1
    predictions_vary = len(set(prediction)) > 1
    return {"R2": float(r2_score(y, prediction)) if outcome_varies else None,
            "MAE": float(mean_absolute_error(y, prediction)),
            "RMSE": float(root_mean_squared_error(y, prediction)),
            "Spearman": float(spearmanr(y, prediction).statistic) if outcome_varies and predictions_vary else None}


def case_key(case):
    return (case["Task"], case["Condition_Stratum"])


def scenario(task):
    return "Pred-C" if task.startswith("Delta_") else "Pred-A"


def settings(candidate):
    requested_k = candidate["K_Max_Ranked_Numeric"]
    return (candidate["View"], None if requested_k == "ALL" or requested_k is None else int(requested_k),
            candidate["Family"], int(candidate["Parameter_Option"]))


def candidate_loss(y, predicted, scores, groups, classification):
    if classification:
        return -float(average_precision_score(y, scores, sample_weight=group_weights(groups, y)))
    errors = np.abs(np.asarray(y) - predicted)
    return float(np.average(errors, weights=group_weights(groups)))


def constituent_count(family, definition):
    return len(definition["Members"]) if family == "SoftVote" else 1


def fit_outer(case, outer, indices, views, labels, group_map, definitions, seed, checkpoint, freeze_digest):
    started = perf_counter()
    task, stratum = case_key(case)
    classification = task == "UL94_V0"
    base_dir = checkpoint.parent
    model_path = base_dir / "model.joblib"
    runner_digest = sha(Path(__file__))
    train_ids, test_ids = (indices[outer, "", name] for name in ("outer_train", "outer_test"))
    if checkpoint.is_file():
        existing = read_json(checkpoint)
        if (existing["Freeze_SHA256"] != freeze_digest or existing["Runner_SHA256"] != runner_digest or
                existing["Model_SHA256"] != sha(model_path) or
                existing["Outer"] != outer or existing["Task"] != task or existing["Stratum"] != stratum or
                tuple(x["Record_ID"] for x in existing["OOF"]) != test_ids):
            raise ValueError(f"Checkpoint input mismatch {checkpoint}")
        return existing
    base_dir.mkdir(parents=True, exist_ok=True)

    candidate_settings = [settings(x) for x in case["Candidates"]]
    candidates = [{"Position": i + 1, **x, "Inner": []} for i, x in enumerate(case["Candidates"])]
    for inner in sorted(k[1] for k in indices if k[0] == outer and k[2] == "inner_validation"):
        fit_ids, val_ids = (indices[outer, inner, name] for name in ("inner_train", "inner_validation"))
        y_fit, y_val = labels.loc[list(fit_ids)], labels.loc[list(val_ids)]
        held_groups = [group_map[r] for r in val_ids]
        for view, frame in views.items():
            Xfit, Xval, _, selector = make_selection(frame, fit_ids, val_ids, y_fit, classification)
            sliced = {}
            for i, (v, k, family, option) in enumerate(candidate_settings):
                if v != view:
                    continue
                step = perf_counter()
                columns = columns_for_k(Xfit.columns, selector.ranks_, k)
                entry = {"Inner_Fold": inner, "Effective_K": sum(x in selector.ranks_ for x in columns),
                         "Features": list(columns), "Status": "Success",
                         "Fitted_Constituents": 0}
                try:
                    if k not in sliced:
                        sliced[k] = tuple(frame.loc[:, list(columns)].to_numpy() for frame in (Xfit, Xval))
                    train, valid = sliced[k]
                    model = estimator(family, option, definitions, classification, seed)
                    model.fit(train, y_fit.to_numpy())
                    entry["Fitted_Constituents"] = constituent_count(family, definitions[family][option])
                    pred, score, _ = predict(model, valid, classification)
                    if not np.isfinite(pred).all() or not np.isfinite(score).all():
                        raise ValueError("non-finite model output")
                    entry["Selection_Loss"] = candidate_loss(y_val, pred, score, held_groups, classification)
                    if not classification:
                        by_group = defaultdict(list)
                        for g, yv, yp in zip(held_groups, y_val, pred, strict=True):
                            by_group[g].append(abs(float(yv) - float(yp)))
                        entry["Group_MAE_Sum"] = float(sum(np.mean(e) for e in by_group.values()))
                        entry["Group_Count"] = len(by_group)
                except Exception as exc:
                    entry.update(Status="Failed", Error=f"{type(exc).__name__}: {exc}"[:350])
                entry["Seconds"] = round(perf_counter() - step, 6)
                candidates[i]["Inner"].append(entry)
    scored = []
    for i, candidate in enumerate(candidates):
        entries = candidate["Inner"]
        usable = len(entries) == 5 and all(x["Status"] == "Success" for x in entries)
        if usable:
            loss = (float(np.mean([x["Selection_Loss"] for x in entries])) if classification else
                    sum(x["Group_MAE_Sum"] for x in entries) / sum(x["Group_Count"] for x in entries))
            candidate["Aggregate_Loss"] = loss
            scored.append((i, loss))
    if not scored:
        save_json(base_dir / "candidate_failures.json", candidates)
        raise RuntimeError(f"No fully evaluated candidate for {task} outer {outer}")
    best = min(x[1] for x in scored)
    index = min((i for i, loss in scored if loss <= best + 1e-12),
                key=lambda i: (math.inf if candidate_settings[i][1] is None else candidate_settings[i][1], i))
    view, k, family, option = candidate_settings[index]
    y_train = labels.loc[list(train_ids)]
    Xfit, Xtest, _, selector = make_selection(views[view], train_ids, test_ids, y_train, classification)
    columns = columns_for_k(Xfit.columns, selector.ranks_, k)
    model = estimator(family, option, definitions, classification, seed)
    model.fit(Xfit.loc[:, list(columns)].to_numpy(), y_train.to_numpy())
    predictions, scores, kind = predict(model, Xtest.loc[:, list(columns)].to_numpy(), classification)
    if not np.isfinite(predictions).all() or not np.isfinite(scores).all():
        raise ValueError(f"Non-finite outer output {task}/{outer}")
    model_tmp = model_path.with_suffix(".tmp")
    joblib.dump({"selector": selector, "columns": columns, "model": model, "score_kind": kind,
                 "task": task, "scene": scenario(task), "view": view, "freeze_sha256": freeze_digest},
                model_tmp, compress=3)
    model_tmp.replace(model_path)
    y_test = labels.loc[list(test_ids)].to_numpy()
    oof = [dict(Task=task, Condition_Stratum=stratum, Outer_Fold=outer, Record_ID=r, Group_B_ID=group_map[r],
                Target=float(y), Prediction=float(p), Score=float(s), Score_Kind=kind,
                Raw_Probability=float(s) if kind == "raw_probability" else None)
           for r, y, p, s in zip(test_ids, y_test, predictions, scores, strict=True)]
    result = {
        "Task": task, "Stratum": stratum, "Outer": outer, "Train_Count": len(train_ids), "Test_Count": len(test_ids),
        "Freeze_SHA256": freeze_digest, "Runner_SHA256": runner_digest, "Model_SHA256": sha(model_path),
        "Winner": {"Position": index + 1, **case["Candidates"][index], "Parameters": definitions[family][option],
                   "Effective_K": sum(x in selector.ranks_ for x in columns), "Features": list(columns),
                   "Inner_Selection_Loss": candidates[index]["Aggregate_Loss"]},
        "Refit_Constituents": constituent_count(family, definitions[family][option]),
        "Outer_Metrics": metrics(y_test, predictions, classification, scores, kind), "OOF": oof,
        "Candidates": candidates, "Elapsed_Seconds": round(perf_counter() - started, 3),
    }
    save_json(checkpoint, result)
    return result


def frozen_inputs():
    freeze_path = HERE / FILES["config"]
    config = read_json(freeze_path)
    bound = config["Bound_Input_Artifact_SHA256"]
    for name in ("ledger", "folds", "schema", "matrix"):
        if bound.get(FILES[name]) != sha(HERE / FILES[name]):
            raise ValueError(f"Frozen {name} missing or hash mismatch")
    for filename, digest in bound.items():
        if sha(HERE / filename) != digest:
            raise ValueError(f"Frozen artifact changed: {filename}")
    historical_inputs = {**config["External_Admission_M07"]["Source_Hashes"],
                         **config["Reused_Implementation_SHA256"]}
    for filename, digest in historical_inputs.items():
        if sha(ROOT / filename) != digest:
            raise ValueError(f"Frozen upstream dependency changed: {filename}")
    freeze_digest = sha(freeze_path)
    gate = read_json(HERE / "M02_Training_Preflight.json")
    if (gate["Freeze_SHA256"] != freeze_digest or gate["Runner_SHA256"] != sha(Path(__file__)) or
            gate["Status"] != "Passed"):
        raise ValueError("M02 local fit prerequisites have not passed for these exact artifacts")
    return config, freeze_digest


def report_case(out, case, results):
    task, stratum = case_key(case)
    results = sorted(results, key=lambda r: r["Outer"])
    oof = [row for fold in results for row in fold["OOF"]]
    if len(results) != 5 or len(oof) != len({row["Record_ID"] for row in oof}):
        raise ValueError(f"OOF dataset incomplete or repeated for {task}")
    write_csv(out / "OOF.csv", oof)
    write_csv(out / "Outer_Fold_Metrics.csv",
              [dict(Outer_Fold=f["Outer"], Train_Rows=f["Train_Count"], Test_Rows=f["Test_Count"], **f["Outer_Metrics"])
               for f in results])
    write_csv(out / "Outer_Fold_Selections.csv", [
        {"Outer_Fold": f["Outer"], **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                                     for k, v in f["Winner"].items()},
         "Model_SHA256": f["Model_SHA256"], "Elapsed_Seconds": f["Elapsed_Seconds"]} for f in results])
    values, predicted, rank, kind = ([row[key] for row in oof] for key in ("Target", "Prediction", "Score", "Score_Kind"))
    pooled = metrics(np.array(values), np.array(predicted), task == "UL94_V0", np.array(rank), kind)
    fold_metrics = [r["Outer_Metrics"] for r in results]
    notes = ""
    if task == "UL94_V0":
        notes = ("UL94 uses raw positive-class probabilities at threshold 0.5 or uncalibrated SVC margins at 0. "
                 "Pooled AP and ROC AUC are omitted for mixed score types. All-margin pooled values are descriptive. "
                 "No post-hoc calibration was used.")
    rollup = {}
    for metric in pooled:
        measured = [f[metric] for f in fold_metrics if isinstance(f[metric], (float, int))]
        if measured:
            rollup[metric] = {"Mean": float(np.mean(measured)),
                              "SD": float(np.std(measured, ddof=1)) if len(measured) > 1 else None,
                              "Folds_With_Value": len(measured)}
    candidate_results = [entry for fold in results for cand in fold["Candidates"] for entry in cand["Inner"]]
    summaries = dict(Task=task, Condition_Stratum=stratum, Rows=len(oof),
                     Groups=len({row["Group_B_ID"] for row in oof}), Pooled_OOF=pooled, Outer_Fold_Aggregates=rollup,
                     Candidate_Assessments=len(candidate_results),
                     Failed_Assessments=sum(e["Status"] == "Failed" for e in candidate_results),
                     Completed_Inner_Constituent_Fits=sum(e["Fitted_Constituents"] for e in candidate_results),
                     Outer_Refit_Constituent_Fits=sum(r["Refit_Constituents"] for r in results),
                     CPU_Outer_Wall_Seconds_Summed=round(sum(r["Elapsed_Seconds"] for r in results), 3), Notes=notes)
    save_json(out / "Performance.json", summaries)
    return summaries


def run(workers):
    config, digest = frozen_inputs()
    ledger = {(r["Record_ID"], r["Task"]): r for r in table(HERE / FILES["ledger"]) if r["Formal_Admission"] == "Yes"}
    selected = [r for r in table(HERE / FILES["folds"]) if r["Analysis_Set"] == PRIMARY]
    groups = {r["Record_ID"]: r["Group_B_ID"] for r in ledger.values()}
    ext_ids, _ = external_freeze(groups)
    confirm_memberships(selected, ledger, {}, ext_ids)
    schemas = read_json(HERE / FILES["schema"])
    members = defaultdict(lambda: defaultdict(list))
    for row in selected:
        key = row["Record_ID"], row["Task"]
        target = ledger[key]
        if (target["Group_B_ID"] != row["Group_B_ID"] or target["Group_B_ID"] != row["Split_Group_ID"] or
                target["Condition_Stratum"] != row["Condition_Stratum"] and row["Task"] in {"Tg", "Char_yield"} or
                row["Task"] == "UL94_V0" and target["Target_Usable"] != row["UL94_V0_Class"]):
            raise ValueError(f"Mismatch between group, target, or fold metadata: {key}")
        members[row["Task"], row["Condition_Stratum"]][row["Outer_Fold"], row["Inner_Fold"],
                                                         row["Split_Role"]].append(row["Record_ID"])
    cases = sorted((c for c in config["Cases"] if c["Analysis_Set"] == PRIMARY),
                   key=lambda c: (TASKS.index(c["Task"]), c["Condition_Stratum"]))
    if not cases or {case_key(c) for c in cases} != set(members):
        raise ValueError("Actual primary cases disagree with the frozen candidate space")
    scope = HERE / "M02_Formal_Run"
    scope.mkdir(exist_ok=True)
    summary, failed = [], []
    started = perf_counter()
    with np.load(HERE / FILES["matrix"], allow_pickle=False) as archive, threadpool_limits(limits=1):
        for number, case in enumerate(cases, 1):
            task, stratum = case_key(case)
            indices = {key: tuple(ids) for key, ids in members[task, stratum].items()}
            row_ids = {record for partition in indices.values() for record in partition}
            classification = task == "UL94_V0"
            labels = pd.Series({r: float(ledger[r, task]["Target_Usable"]) for r in sorted(row_ids)}, dtype=float)
            if not np.isfinite(labels).all() or classification and set(labels) != {0., 1.}:
                raise ValueError(f"Invalid formal labels {task}")
            if classification:
                labels = labels.astype(int)
            views = {view: arm_frame(task, f"{scenario(task)}/{view}/combined", archive, schemas).loc[sorted(row_ids)]
                     for view in dict.fromkeys(c["View"] for c in case["Candidates"])}
            definitions = config["Family_Definitions"]["Classification" if classification else "Regression"]
            out = scope / f"{number:02}_{task}"
            out.mkdir(exist_ok=True)
            print(f"TRAIN {task} case {number}/{len(cases)} rows={len(labels)} candidates={len(case['Candidates'])}",
                  flush=True)
            runs = [joblib.delayed(fit_outer)(case, outer, indices, views, labels, groups, definitions, config["Seed"],
                                             out / f"outer_{outer}" / "checkpoint.json", digest)
                    for outer in sorted(k[0] for k in indices if k[2] == "outer_test")]
            completed = []
            try:
                with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
                    for result in joblib.Parallel(n_jobs=workers, return_as="generator_unordered", max_nbytes=None)(runs):
                        completed.append(result)
                        print(f"COMPLETED {task} outer={result['Outer']} {result['Elapsed_Seconds']}s", flush=True)
                summary.append(report_case(out, case, completed))
            except Exception as exc:
                failure = {"Task": task, "Condition_Stratum": stratum, "Completed_Outer": sorted(x["Outer"] for x in completed),
                           "Error": f"{type(exc).__name__}: {exc}"}
                failed.append(failure)
                save_json(out / "Run_Failure.json", failure)
                print(f"HELD {task} {failure['Error']}", flush=True)
            save_json(scope / "M02_Run_Status.json", {"Completed": summary, "Failed": failed,
                     "Freeze_SHA256": digest, "Run_Updated": datetime.now(WINDOWS_TZ).isoformat(timespec="seconds")})
    held = [task for task in TASKS if task not in {x["Task"] for x in cases}]
    save_json(scope / "M02_Run_Status.json", {"Completed": summary, "Failed": failed, "Held_Without_Feasible_Folds": held,
              "Freeze_SHA256": digest, "Run_Wall_Seconds": round(perf_counter() - started, 3),
              "Run_Updated": datetime.now(WINDOWS_TZ).isoformat(timespec="seconds")})
    if summary:
        write_csv(scope / "M02_Primary_Performance.csv", [
            {"Task": r["Task"], "Condition_Stratum": r["Condition_Stratum"], "Rows": r["Rows"], "Groups": r["Groups"],
             **{f"OOF_{k}": v for k, v in r["Pooled_OOF"].items()},
             "Candidate_Assessments": r["Candidate_Assessments"], "Failed_Assessments": r["Failed_Assessments"],
             "Completed_Inner_Constituent_Fits": r["Completed_Inner_Constituent_Fits"],
             "Outer_Refit_Constituent_Fits": r["Outer_Refit_Constituent_Fits"]} for r in summary])
    if failed:
        raise RuntimeError(f"{len(failed)} tasks still incomplete after primary modeling")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 6))
    args = parser.parse_args()
    with exclusive_run():
        run(args.workers)
