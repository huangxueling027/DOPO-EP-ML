"""Prepare the historical candidate grid and its read-only evidence."""
import csv
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SUBMISSION = ROOT.parent / "ML_DOPO_Project_Submitted_Repository"
SUBMITTED_CONFIG = SUBMISSION / "config" / "task_config.json"
AUDIT = ROOT / "revision" / "02_M01_Audit" / "M01_C_V4_View_K_Search_Audit.csv"
MODEL_SOURCE = SUBMISSION / "common" / "scientific_evaluation.py"
RUNS = {
    "core": "FINAL_core_fixed_baseline_inclusive_5x5",
    "auxiliary": "FINAL_aux_fixed_baseline_inclusive_5x5",
    "exploratory": "FINAL_exploratory_fixed_baseline_inclusive_5x5",
    "delta": "FINAL_Delta_fixed_5x5",
}
# The submitted value is independently read from the exact run; the grid below
# contains local archived peaks/neighbours, the preregistered range, and
# lower-dimensional controls. None of these choices reads any V6 score.
GRID = {
    "LOI": (96, 220, 230, 240, 250, 258, 259, 260, 262, 270, 280, 290, 300),
    "PHRR": (96, 220, 240, 250, 260, 280, 300, 310, 320, 330, 332, 340, 350),
    "THR": (15, 20, 25, 28, 29, 30, 31, 32, 35, 40, 45, 50, None),
    "UL94_V0": (200, 384, 512, 560, 640, 768, None),
    "Tg": (96, 210, 230, 240, 250, 260, 269, 270, 271, 280, 290, 300, 330),
    "TS_MPa": (64, 100, 110, 120, 130, 139, 140, 142, 143, 150, 160, 170, 180),
    "Char_yield": (40, 70, 80, 90, 98, 99, 100, 101, 102, 110, 120, 140),
    "FS_MPa": (96, 160, 200, 220, 230, 238, 239, 240, 241, 242, 260, 280),
    "Delta_LOI": (15, 20, 25, 28, 30, 31, 32, 35, 40, 60, 80, 100, None),
    "Delta_PHRR": (64, 160, 200, 220, 230, 238, 239, 240, 241, 242, 260, 320, 480),
    "Delta_THR": (30, 70, 90, 100, 110, 118, 119, 120, 121, 122, 130, 140, None),
    "Delta_CY": (40, 90, 120, 150, 170, 177, 178, 179, 180, 181, 182, 183, 184, 185, None),
}
# The fixed candidate families/options appear in every search arm as well.
# Other K expand the model x K pairing by a predeclared, bounded slice.
ANCHOR = {
    "LOI": (240, 280), "PHRR": (250, 332), "THR": (20, 31), "UL94_V0": (384, 640),
    "Tg": (210, 271), "TS_MPa": (100, 143), "Char_yield": (80, 99), "FS_MPa": (160, 239),
    "Delta_LOI": (60, 100), "Delta_PHRR": (220, 480), "Delta_THR": (30, 121), "Delta_CY": (120, 183),
}
# Representative family from historical same-view competition, plus fast
# linear and kernel controls at every K. Historical family parameters remain
# the same across views and evidence arms.
REPRESENTATIVE = {
    "LOI": "XGB", "PHRR": "XGB", "THR": "GBDT", "UL94_V0": "ExtraTrees",
    "Tg": "ExtraTrees", "TS_MPa": "ExtraTrees", "Char_yield": "ExtraTrees",
    "FS_MPa": "ExtraTrees", "Delta_LOI": "RF", "Delta_PHRR": "ExtraTrees",
    "Delta_THR": "ExtraTrees", "Delta_CY": "LGBM",
}
ALT = {
    "LOI": ("descriptors", None), "PHRR": ("descriptors", None),
    "THR": ("compact", 48), "UL94_V0": ("full_interaction", 640),
    "Tg": ("descriptors", None), "TS_MPa": ("descriptors", None),
    "Char_yield": ("descriptors", None), "FS_MPa": ("descriptors", None),
    "Delta_LOI": ("compact", 48), "Delta_PHRR": ("descriptors", None),
    "Delta_THR": ("compact", 48), "Delta_CY": ("compact", 48),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def display_k(k):
    return "ALL" if k is None else str(k)


def archive_k(k):
    return None if k.lower().startswith("all") else int(k)


def family_definitions():
    """Option 0 matches submitted scientific_evaluation, with documented guards."""
    result = {}
    for classification, tag in ((False, "Regression"), (True, "Classification")):
        class_weight = {"class_weight": "balanced"} if classification else {}
        definitions = {
            "Logistic" if classification else "Ridge": (
                {"class_weight": "balanced", "solver": "lbfgs", "C": 1.0, "max_iter": 5000}
                if classification else {"alpha": 1.0}),
            "RF": {"n_estimators": 350, "min_samples_leaf": 2, **class_weight},
            "ExtraTrees": {"n_estimators": 450, "min_samples_leaf": 2, **class_weight},
            "GBDT": {"n_estimators": 220, "learning_rate": 0.03, "max_depth": 2, "subsample": 0.85},
            "XGB": {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.8,
                    "colsample_bytree": 0.75, "reg_alpha": 0.3, "reg_lambda": 2.0,
                    **({} if classification else {"objective": "reg:squarederror"})},
            "LGBM": {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 11, "min_child_samples": 12,
                     "subsample": 0.8, "colsample_bytree": 0.75, "reg_alpha": 0.3, "reg_lambda": 2.0},
            "SVC" if classification else "SVR": (
                {"C": 5.0, "kernel": "rbf", "probability": False, **class_weight} if classification else
                {"C": 5.0, "epsilon": 0.1, "kernel": "rbf"}),
            "SoftVote": {"Members": ["XGB", "LGBM", "RF"], "Member_Option": 0, "Weights": None},
        }
        bank = {family: [params] for family, params in definitions.items()}
        linear, kernel = ("Logistic", "SVC") if classification else ("Ridge", "SVR")
        bank[linear].append({**definitions[linear], **({"C": 0.25} if classification else {"alpha": 10.0})})
        bank[kernel].append({**definitions[kernel], "C": 2.0})
        result[tag] = bank
    return result


def estimator(family, option, definitions, classification, seed):
    """Use the proven factory, preserving submitted SVR y units and Logistic iterations."""
    if family == "SVR":
        from sklearn.svm import SVR

        return SVR(**definitions[family][option])
    if family == "Logistic":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(**definitions[family][option], random_state=seed)
    if family == "SVC":
        from sklearn.svm import SVC

        return SVC(**definitions[family][option], random_state=seed)
    import m02_train

    return m02_train.estimator(family, option, definitions, classification, seed)


def submission_sources():
    return [SUBMITTED_CONFIG, MODEL_SOURCE, AUDIT, *(
        SUBMISSION / "results" / "scientific_validation" / directory / "run_config.json"
        for directory in RUNS.values()), *(
        path for task, tier, _ in submitted_tasks()
        for path in (fold_file(task, tier), fold_file(task, tier, "inner_candidate_results")))]


def submitted_tasks():
    config = read_json(SUBMITTED_CONFIG)
    for tier, ordered in config["formal_task_tiers"].items():
        for task in ordered:
            yield task, tier, config["tasks"][task]


def fold_file(task, tier, kind="outer_fold_metrics"):
    return SUBMISSION / "results" / "scientific_validation" / RUNS[tier] / task / "molecule" / "formulation" / "without_BDE" / f"{task}_{kind}.csv"


def make_cases(frozen_config):
    entries = {x["Task"]: x for x in frozen_config["Cases"] if x["Analysis_Set"] == "Primary_Group_B_Final"}
    if set(entries) != set(GRID):
        raise ValueError("Expected exactly the 12 frozen primary tasks")
    pools = family_definitions()
    cases = []
    for task, tier, posted in submitted_tasks():
        view = posted["view"]
        fixed = archive_k(str(posted["k"]))
        if fixed not in GRID[task] or not set(ANCHOR[task]) <= set(GRID[task]):
            raise ValueError(f"Missing submitted K or anchor for {task}")
        kind = "Classification" if posted["type"] == "classification" else "Regression"
        definitions = pools[kind]
        linear, kernel = ("Logistic", "SVC") if kind == "Classification" else ("Ridge", "SVR")
        representatives = (REPRESENTATIVE[task], linear, kernel)
        identifiers = {}

        def add(v, k, families):
            ids = []
            for family in families:
                # Two inexpensive within-family alternatives only at the submitted
                # K. This same set is carried into the search under both evidence scenarios.
                options = len(definitions[family]) if (v, k) == (view, fixed) else 1
                for option in range(options):
                    key = (v, k, family, option)
                    identifiers.setdefault(key, f"C{len(identifiers) + 1:03d}")
                    ids.append(identifiers[key])
            return ids

        fixed_ids = add(view, fixed, definitions)
        search_ids = list(fixed_ids)
        for k in GRID[task]:
            if k != fixed:
                search_ids.extend(add(view, k, definitions if k in ANCHOR[task] else representatives))
        alt_view, alt_k = ALT[task]
        search_ids.extend(add(alt_view, alt_k, representatives))
        registry = {uid: {"ID": uid, "View": v, "K": k, "Family": family, "Option": option}
                    for (v, k, family, option), uid in identifiers.items()}
        cases.append({"Task": task, "Tier": tier, "View": view, "Fixed_K": fixed,
                      "Descriptors": posted["descriptor_mode"], "Use_V7": posted["use_v7"],
                      "Classification": kind == "Classification", "Family_Kind": kind,
                      "Historical_Grid": list(GRID[task]), "Full_Pool_Anchors": [fixed, *ANCHOR[task]],
                      "Neighbour_Representatives": list(representatives), "Alternative_View_K": [alt_view, alt_k],
                      "Registry": registry, "Fixed": fixed_ids, "Search": search_ids})
    return cases


def highest(points, key):
    return max(points, key=lambda r: float(r[key]))


def near_max(points):
    primary = "Mean_Holdout_Primary"
    peak = float(highest(points, primary)[primary])
    # This descriptive interval is not an inferential stability claim.
    return [r for r in points if float(r[primary]) >= peak - 0.005]


def relative_path(path):
    if path.is_relative_to(ROOT):
        return path.relative_to(ROOT).as_posix()
    return "../" + path.relative_to(ROOT.parent).as_posix()


def write_csv(name, fields, data):
    path = HERE / name
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)
    temp.replace(path)


def write_evidence(cases):
    curve = []
    comparison = []
    evidence = [r for r in rows(AUDIT) if r["Source_Project"] == "results_legacy_baseline_K" and r["Archive_View"]]
    for case in cases:
        task = case["Task"]
        view = case["View"]
        fixed = case["Fixed_K"]
        all_points = [r for r in evidence if r["Task"] == task]
        scored = [r for r in all_points if r["Archive_Candidate_Status"] == "Scored_5_Seeds"]
        same_view = [r for r in scored if r["Archive_View"] == view]
        best_archive = highest(scored, "Mean_Holdout_Primary")
        best_same = highest(same_view, "Mean_Holdout_Primary")
        best_same_cv = highest(same_view, "Mean_CV_Primary")
        stable = near_max(same_view)
        stable_ids = {r["Source_Path"] for r in stable}
        posted_metrics = fold_file(task, case["Tier"])
        official = rows(posted_metrics)
        inner = rows(fold_file(task, case["Tier"], "inner_candidate_results"))
        if len(official) != 5 or {r["task"] for r in official} != {task} or inner[0]["task"] != task:
            raise ValueError(f"Expected exact submission five-fold artifacts for {task}")
        if any(r["selected_view"] != view or r["descriptor_mode"] != case["Descriptors"]
               or int(r["use_V7_formula_features"]) != int(case["Use_V7"]) for r in official):
            raise ValueError(f"Submitted artifact config mismatch for {task}")
        # On the submitted runs an overlarge requested K can already be clipped in selection.
        metrics_col = "outer_Macro_F1" if case["Classification"] else "outer_R2"
        posted_values = [float(r[metrics_col]) for r in official]

        for row in all_points:
            raw_k = row["Archive_K"]
            is_menu = any(c["View"] == row["Archive_View"] and c["K"] == archive_k(raw_k)
                          for c in case["Registry"].values())
            curve.append({
                "Task": task, "Source": "M01_C_Audited_Five_Seed_Legacy", "View": row["Archive_View"],
                "Nominal_K": raw_k, "Observed_Effective_K": row["Archive_Effective_K"],
                "Metric": row["Primary_Metric"], "Holdout_Mean": row["Mean_Holdout_Primary"],
                "CV_Mean": row["Mean_CV_Primary"], "Holdout_SD": row["Holdout_Primary_SD"],
                "Fold_Or_Seeds": row["Completed_Seeds"], "Model_Or_Models": row["Archive_Model_By_Seed"],
                "Evidence_Status": row["Archive_Candidate_Status"], "Selected_For_V6_Menu": is_menu,
                "Within_0_005_Of_Same_View_Peak": row["Source_Path"] in stable_ids,
                "Within_0_005_Of_Same_View_Peak_Limits": "descriptive mean score only",
                "Source_Path": f"../results_legacy_baseline_K/{row['Source_Path']}",
                "Audit_Path": relative_path(AUDIT),
            })
        for row in official:
            curve.append({
                "Task": task, "Source": "Submitted_Formal_Outer", "View": view,
                "Nominal_K": display_k(fixed), "Observed_Effective_K": row["selected_effective_k"],
                "Metric": "Macro_F1" if case["Classification"] else "R2",
                "Holdout_Mean": row[metrics_col], "CV_Mean": row["inner_primary"], "Holdout_SD": "",
                "Fold_Or_Seeds": row["outer_fold"], "Model_Or_Models": row["selected_model"],
                "Evidence_Status": "Recorded_Outer_Fold",
                "Selected_For_V6_Menu": True, "Within_0_005_Of_Same_View_Peak": "",
                "Within_0_005_Of_Same_View_Peak_Limits": "different validation protocol",
                "Source_Path": relative_path(posted_metrics), "Audit_Path": "",
            })

        comparison.append({
            "Task": task, "Submitted_Task_Tier": case["Tier"], "Submitted_View": view,
            "Submitted_Nominal_K": display_k(fixed),
            "Submitted_Reported_Requested_K_By_Outer_Fold": "|".join(r["selected_requested_k"] or "ALL" for r in official),
            "Submitted_Actual_K_By_Outer_Fold": "|".join(r["selected_effective_k"] for r in official),
            "Submitted_Fold_Winners": "|".join(r["selected_model"] for r in official),
            "Submitted_Model_Families_Actual": "|".join(dict.fromkeys(r["model"] for r in inner)),
            "Submitted_Descriptor_Mode": case["Descriptors"], "Submitted_Use_V7_Flag": case["Use_V7"],
            "Submitted_Fold_Metric": "Macro_F1" if case["Classification"] else "R2",
            "Submitted_Fold_Metric_Mean": statistics.mean(posted_values),
            "Submitted_Fold_Metric_SD": statistics.stdev(posted_values),
            "Legacy_All_View_Peak_View": best_archive["Archive_View"], "Legacy_All_View_Peak_K": best_archive["Archive_K"],
            "Legacy_All_View_Peak_Holdout": best_archive["Mean_Holdout_Primary"],
            "Legacy_Submitted_View_Peak_K": best_same["Archive_K"],
            "Legacy_Submitted_View_Peak_Holdout": best_same["Mean_Holdout_Primary"],
            "Legacy_Submitted_View_Peak_CV_K": best_same_cv["Archive_K"],
            "Legacy_Submitted_View_Peak_CV": best_same_cv["Mean_CV_Primary"],
            "Legacy_Submitted_View_Within_0_005_Of_Peak_Observed_K_Levels": "|".join(
                dict.fromkeys(r["Archive_K"] for r in stable)),
            "Final_Grid_K": "|".join(map(display_k, case["Historical_Grid"])),
            "All_Family_K": "|".join(map(display_k, case["Full_Pool_Anchors"])),
            "Neighbour_Model_Families": "|".join(case["Neighbour_Representatives"]),
            "Alternative_View_K": f"{case['Alternative_View_K'][0]}/{display_k(case['Alternative_View_K'][1])}",
            "Grid_Basis": "requested neighbourhood, measured archive peaks and flanks, and a predeclared lower-dimensional control; no current V6 score",
            "Evidence_Limit": "legacy five-seed holdout differs from formal Group-B nested validation and supports only candidate design",
            "Actual_Submission_Folds_Path": relative_path(posted_metrics), "Submission_Task_Config": relative_path(SUBMITTED_CONFIG),
            "Submission_Estimator_Source": relative_path(MODEL_SOURCE) + "#L458-L579",
        })
    write_csv("Historical_K_Curves.csv", list(curve[0]), curve)
    write_csv("Submission_Configuration_Comparison.csv", list(comparison[0]), comparison)
    return len(curve), len(comparison)


if __name__ == "__main__":
    source = HERE.parent / "V6_Final_Frozen_Modeling_Data" / "V6_Train_Search_Freeze.json"
    cases = make_cases(read_json(source))
    print(write_evidence(cases))

