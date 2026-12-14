"""Bounded, fit-only support reconstruction of the PHRR R2 donor."""

from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
import csv
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = RESULTS.parents[2]
INTEGRATED = RESULTS / "V6_Integrated_Model_Optimization"
STABILITY = RESULTS / "V6_Numerical_Stability_Correction"
FOCUSED = RESULTS / "V6_PHRR_THR_TS_Focused_Optimization"
SPEC = {
    "ID": "PHRR_I061_S1_S2",
    "Ancestor_ID": "I061",
    "Task": "PHRR",
    "Mode": "mask_support",
    "Component_Path": "R2",
    "Deployment": "Modified_With_Eligible_Measured_Baseline",
    "Selection_Level": "Fixed_Parameter_Candidate_Registered_At_Study_Level",
    "Source": "Integrated R2 XGB native candidate; S1 reused original PHRR arrays",
    "Compatibility": "B",
    "Maximum_New_Preprocessing_And_Estimator_Stages": 60,
}


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _root_relative(path):
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@lru_cache(maxsize=2)
def _source_manifest(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as stream:
        return {r["Path"]: r["SHA256"] for r in csv.DictReader(stream)}


def _source_hash(path, source_root, manifest):
    expected = _source_manifest(source_root, manifest)[path.relative_to(source_root).as_posix()]
    if _sha(path) != expected:
        raise ValueError(f"Accepted PHRR artifact checksum changed: {path}")
    return expected


def _inner_source(fold, inner):
    return INTEGRATED / "Runs" / "PHRR" / f"outer_{fold}" / f"inner_{inner}.json"


def _plan_path(fold):
    return STABILITY / "Plan" / "PHRR" / f"outer_{fold}.json"


def specs():
    """Expose one fixed ancestor configuration for every split."""
    freeze = _json(INTEGRATED / "Integrated_Search_Freeze.json")
    task = next(c for c in freeze["Cases"] if c["Task"] == "PHRR")
    source = next(c for c in task["Menu"] if c["ID"] == SPEC["Ancestor_ID"])
    model = freeze["Family_Definitions"]["Regression"][source["Family"]][source["Option"]]
    return [{**SPEC, "Registered_Recipe": source, "Estimator_Parameters": model}]


def bound_files():
    """Root-relative protected inputs referenced by donor checks."""
    result = {}
    for d, manifest, static_names, files in (
        (
            INTEGRATED,
            "Integrated_Artifacts_SHA256.csv",
            ("Integrated_Search_Freeze.json", "integrated_runner.py", "integrated_mechanisms.py"),
            [_inner_source(o, i) for o in range(1, 6) for i in range(1, 6)],
        ),
        (
            STABILITY,
            "Stability_Artifacts_SHA256.csv",
            ("Stability_Search_Freeze.json", "stability_runner.py", "stability_preprocessor.py", "stability_descriptor.py"),
            [_plan_path(o) for o in range(1, 6)],
        ),
    ):
        for path in [*(d / name for name in static_names), *files]:
            result[_root_relative(path)] = _source_hash(path, d, manifest)
    return result


def _recipe(data, candidate):
    if candidate["ID"] != SPEC["ID"] or candidate["Mode"] != SPEC["Mode"] or data.task != "PHRR":
        raise ValueError("Unknown PHRR donor or transformation contract")
    source = data.case.case["Registry"][SPEC["Ancestor_ID"]]
    if source != candidate["Registered_Recipe"] or source["Path"] != "R2":
        raise ValueError("Live source recipe differs from the registered donor")
    if data.case.definitions[source["Family"]][source["Option"]] != candidate["Estimator_Parameters"]:
        raise ValueError("Live estimator parameters differ from the registered donor")
    return source


def _scoped(data, train, test):
    if len(train) != len(set(train)) or len(test) != len(set(test)):
        raise ValueError("Duplicated fold membership")
    if set(data.g.loc[train]).intersection(data.g.loc[test]):
        raise ValueError("PHRR donor crosses a Group-B boundary")
    known = data.meta.Role.eq("Modified") & data.meta.Baseline_Stratum.isin(
        ("Strict_Preknown", "Historical_Conditional")
    )
    if not known.equals(data.case.baseline.notna().reindex(known.index)):
        raise ValueError("Actual measured-baseline role or availability differs from the historical contract")
    return [r for r in train if known[r]], [r for r in test if known[r]]


def audit(data, candidate, fold, number, train, test):
    """Read the exact old candidate tape and check why S2 requires reconstruction."""
    spec = _recipe(data, candidate)
    train, test = list(train), list(test)
    expected = data.stable.split(data.case, str(fold), str(number))
    if (train, test) != expected:
        raise ValueError("PHRR donor expected ordered formal inner membership")
    fit, held = _scoped(data, train, test)
    path = _inner_source(fold, number)
    h = _source_hash(path, INTEGRATED, "Integrated_Artifacts_SHA256.csv")
    old = _json(path)
    data.stable.verify_inner(old, train, test)
    entry = old["Results"][spec["ID"]]
    if entry["Status"] != "Success" or entry["Training_Used_IDs"] != fit or entry["Prediction_IDs"] != held:
        raise ValueError("Frozen PHRR R2 candidate does not share exact admitted split or pairing")
    if len(entry["Prediction"]) != len(held) or not np.isfinite(entry["Prediction"]).all():
        raise ValueError("Incomplete archived PHRR R2 candidate predictions")
    if entry["Target_State"]["Path"] != "R2" or entry["Target_State"]["Transform"] != spec["Transform"]:
        raise ValueError("Unexpected raw ancestor target state")
    if not entry.get("Central_Array_SHA256"):
        raise ValueError("Missing raw ancestor prepared array fingerprint")
    plan_path = _plan_path(fold)
    plan_sha = _source_hash(plan_path, STABILITY, "Stability_Artifacts_SHA256.csv")
    if _json(plan_path)["Protocols"] or not data.case.affected[spec["View"]].isdisjoint(fit + held):
        raise ValueError("Archive assumption of inapplicable S1 change does not hold for this candidate")
    receipt = {
        "Source_Path": _root_relative(path),
        "Source_SHA256": h,
        "Stability_Plan_SHA256": plan_sha,
        "Raw_Ancestor_Array_SHA256": entry["Central_Array_SHA256"],
        "Actual_Training_Rows": len(fit),
        "Actual_Held_Rows": len(held),
        "Archive_Inner_Reuse": "Incompatible_Raw_Arrays_No_S2_Protection",
        "Compatibility_Class": "B",
        "Archive_Selection_Level": "Fixed_Candidate_Tape_No_Inner_Winner_Slicing",
    }
    return fit, held, receipt


def _check_authorized(candidate):
    path = HERE / "CCI_Search_Freeze.json"
    if not path.is_file():
        raise RuntimeError("PHRR donor fitting requires a saved CCI search freeze")
    # Root validates the exact full payload before invoking the adapter. Also require the
    # actual donor ID in the saved freeze to make standalone calls fail closed.
    if candidate["ID"] not in path.read_text(encoding="utf-8-sig"):
        raise ValueError("PHRR donor is outside the frozen CCI candidate registry")
    return _sha(path)


def _save(path, body):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _checkpoint(path, receipt, fit, held):
    if not path.is_file():
        return None
    prior = _json(path)
    if any(prior.get(k) != v for k, v in receipt.items()):
        raise ValueError(f"Existing PHRR prediction checkpoint has a different identity: {path}")
    if prior["Training_IDs"] != fit or prior["Prediction_IDs"] != held:
        raise ValueError("Existing PHRR checkpoint has different eligible members")
    if "Model_Path" in prior and _sha(ROOT / prior["Model_Path"]) != prior["Model_SHA256"]:
        raise ValueError("Existing PHRR model differs from the completed checkpoint")
    prediction = np.asarray(prior.pop("Prediction"), dtype=float)
    if prediction.shape != (len(held),) or not np.isfinite(prediction).all():
        raise ValueError("Malformed already saved PHRR prediction")
    return pd.Series(prediction, index=held, dtype=float), prior


def _bounds(data, prepared, fit, held):
    if (prepared.fit_ids, prepared.held_ids) != (fit, held):
        raise ValueError("Refit would change measured-baseline task membership")
    if prepared.mode not in data.stable.SUPPORT_MODES or prepared.rules is None:
        raise ValueError("PHRR donor has not applied training-only support")
    if not prepared.rules.rules:
        raise ValueError("PHRR donor has no numeric support receipt")
    return dict(
        Stability_Mode=prepared.mode,
        Prepared_Input_SHA256=prepared.arrays[-1],
        Features=prepared.arrays[2],
        Support_Statistics=prepared.rules.serialized(),
        Train_Support_Events=sum(e["Partition"] == "Train" for e in prepared.events),
        Held_Support_Events=sum(e["Partition"] == "Held" for e in prepared.events),
        Target_State=prepared.state,
    )


def inner(data, candidate, fold, inner, train, test, folder, charge):
    """Rebuild a fixed R2 candidate with the protected numeric pipeline."""
    spec = _recipe(data, candidate)
    fit, held, receipt = audit(data, candidate, fold, inner, train, test)
    receipt.update(Candidate_ID=candidate["ID"], CCI_Search_SHA256=_check_authorized(candidate))
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / f"{candidate['ID']}_inner_{fold}_{inner}.json"
    cached = _checkpoint(checkpoint, receipt, fit, held)
    if cached is not None:
        return cached
    if not held:
        return pd.Series(dtype=float), dict(receipt, Execution="No_Eligible_Validation")
    if data.stable.fit_cost(data.case, spec) != 1:
        raise ValueError("PHRR budget expects one estimator and no affine component")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        charge("Preprocess")
        prepared = data.stable.SplitArrays(data.case, list(train), list(test)).get(
            spec, candidate["Mode"], audit=True
        )
        limits = _bounds(data, prepared, fit, held)
        charge("Estimator")
        result = data.stable.ancestor.fit_candidate(
            spec, prepared.arrays, fit, held, prepared.target, prepared.state, data.case.baseline,
            data.case.definitions, data.case.seed, data.case.classified
        )
    details = dict(receipt, **limits, Training_IDs=fit, Prediction_IDs=held, Execution="Refit_With_Frozen_S1_S2",
                   Inner_Effective_K=result["Effective_K"], Prediction=result["Prediction"])
    _save(checkpoint, details)
    return _checkpoint(checkpoint, receipt, fit, held)


def outer(data, candidate, fold, train, test, folder, charge):
    """Refit a selected fixed donor on the complete eligible outer-training subset."""
    spec = _recipe(data, candidate)
    train, test = list(train), list(test)
    if (train, test) != data.stable.split(data.case, str(fold)):
        raise ValueError("Wrong PHRR ordered formal outer partition")
    fit, held = _scoped(data, train, test)
    receipt = {"Candidate_ID": candidate["ID"], "CCI_Search_SHA256": _check_authorized(candidate)}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / f"{candidate['ID']}_outer_{fold}.json"
    cached = _checkpoint(checkpoint, receipt, fit, held)
    if cached is not None:
        return cached
    if not held or data.stable.fit_cost(data.case, spec, outer=True) != 1:
        raise ValueError("Unexpected PHRR held roster or estimator count")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        charge("Preprocess")
        prepared = data.stable.SplitArrays(data.case, train, test).get(spec, candidate["Mode"], audit=True)
        limits = _bounds(data, prepared, fit, held)
        charge("Estimator")
        result = data.stable.make_outer_component(data.case, spec, prepared, folder)
    forecast = result["Prediction"].loc[held]
    output = dict(receipt, **limits, Training_IDs=fit, Prediction_IDs=held,
                  Execution="Refit_Complete_Outer_With_Frozen_S1_S2", Outer_Effective_K=result["Selection"]["Effective_K"],
                  Model_Path=result["Model_Path"], Model_SHA256=result["Model_SHA256"], Prediction=forecast.to_list())
    _save(checkpoint, output)
    return _checkpoint(checkpoint, receipt, fit, held)
