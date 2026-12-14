"""Complete only the paired-B model serialization failures from the frozen run."""
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import targeted_runner as r


def recover(case, outer, index, frames, labels, groups, config, freeze):
    task, cohort = case["Task"], case["Cohort"]
    path = r.HERE / "Runs" / cohort / task / f"outer_{outer}" / "checkpoint.json"
    previous = r.m.read_json(path)
    failures = previous["Failed_Arms"]
    if not failures:
        return previous.get("Serialization_Recovery")
    if (previous["Freeze_SHA256"], previous["Task"], previous["Cohort"], previous["Outer_Fold"]) != (
            freeze, task, cohort, outer):
        raise ValueError(f"Checkpoint identity cannot be recovered: {path}")
    if set(failures) != {"B"} or "PicklingError" not in failures["B"] or "AugmentedSelector" not in failures["B"]:
        raise ValueError(f"Unexpected failure in {path}: {failures}")
    clean = previous["Arms"]["A"]
    if r.m.sha(r.ROOT / clean["Model_Path"]) != clean["Model_SHA256"]:
        raise ValueError(f"Completed A artifact changed: {path}")
    objective = case["Arms"]["B"]["Objective"]
    scores = previous["Candidate_Results"]["B"]
    allowed = case["Arms"]["B"]["Candidate_IDs"]
    candidates = [c for c in case["Candidates"] if c["ID"] in allowed]
    c = r.pick_winner(candidates, scores, objective)
    definitions = config["Family_Definitions"]["Regression"]
    result = r.refit_and_predict(c, task, outer, frames["B"][c["View"]], index, labels, groups,
                                 definitions, config["Seed"], path.parent / "B")
    r.compare_case_rows(clean["OOF"], result["OOF"])
    fit = result.pop("Fit")
    result["Selection"] = r.selection(c, fit, scores[c["ID"]][objective], objective, definitions)
    repeated = r.m.constituent_count(c["Family"], definitions[c["Family"]][c["Option"]])
    recovery = dict(Task=task, Cohort=cohort, Outer_Fold=outer, Error=failures["B"],
                    Original_Checkpoint_SHA256=r.m.sha(path),
                    Initial_Fit_Before_Serialization_Error=repeated, Refit_For_Recovery=repeated,
                    Inner_Refits=0, Completed_Arm_A_Refits=0, Recovered_Model_SHA256=result["Model_SHA256"])
    previous["Arms"]["B"] = result
    previous["Failed_Arms"] = {}
    previous["Outer_Refit_Fits"] += 2 * repeated
    previous["Serialization_Recovery"] = recovery
    r.m.save_json(path, previous)
    return recovery


def main():
    started = perf_counter()
    config, freeze = r.verify_config()
    status = r.m.read_json(r.HERE / "Targeted_Run_Status.json")
    expected = {(c["Cohort"], c["Task"]) for c in config["Cases"]}
    saved = {(c["Cohort"], c["Task"]) for c in status["Completed_Cases"] if c["Status"] == "Saved"
             and sorted(c["Saved_Outer"]) == list(r.OUTERS)}
    if status["Freeze_SHA256"] != freeze or expected != saved:
        raise ValueError("Wait for all original inner and A checkpoints before recovering paired arms")
    _, _, formal, grouped, groups = r.source_data()
    schema = r.m.read_json(r.FROZEN / r.FILES["schema"])
    baselines = pd.read_csv(r.BASE_VALUES, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index(
        ["Task", "Record_ID"], verify_integrity=True)
    recoveries = []
    with np.load(r.FROZEN / r.FILES["matrix"], allow_pickle=False) as archive, threadpool_limits(limits=1):
        for case in config["Cases"]:
            task, cohort = case["Task"], case["Cohort"]
            if cohort == "Core":
                continue
            index = grouped[cohort, task]
            ids = sorted({rid for members in index.values() for rid in members})
            labels = pd.Series({rid: float(formal[task, rid]["Target_Usable"]) for rid in ids})
            frames = r.frame_for({task: archive[task]}, schema, case, ids, pd.DataFrame(), baselines)
            for outer in r.OUTERS:
                item = recover(case, outer, index, frames, labels, groups, config, freeze)
                if item:
                    recoveries.append(item)
            print(f"VERIFIED REPAIRED {cohort}/{task} 5 outer folds", flush=True)
    r.m.save_json(r.HERE / "Targeted_Serialization_Recovery.json",
                 dict(Freeze_SHA256=freeze, Recovered=len(recoveries), Inner_Refits=0,
                      Failed_Fit_Attempts=sum(x["Initial_Fit_Before_Serialization_Error"] for x in recoveries),
                      Completed_Recovery_Fits=sum(x["Refit_For_Recovery"] for x in recoveries),
                      Elapsed_Seconds=round(perf_counter() - started, 3), Folds=recoveries))


if __name__ == "__main__":
    with r.lock_run():
        main()

