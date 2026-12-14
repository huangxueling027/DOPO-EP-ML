"""Bounded TS donor adapter for the two fixed HC04 native additive R1 recipes."""
import json
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
HC = OUT.parent / "V6_Historical_Champion_Integration/HC03_HC04"
MANIFEST = HC / "HC04_Artifacts_SHA256.csv"
FREEZE = HC / "HC04_Search_Freeze.json"
PROTOCOL = "Stable_Residual_R1"
SOURCE_IDS = {"TS_HC04_R1_RF": "I046", "TS_HC04_R1_GBDT": "Prev_R1_C005"}


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@lru_cache(maxsize=1)
def _manifest():
    frame = pd.read_csv(MANIFEST, encoding="utf-8-sig").set_index("Path", verify_integrity=True)
    return frame.SHA256.to_dict()


def _verified(path):
    name = path.relative_to(HC).as_posix()
    checksum = _digest(path)
    if _manifest().get(name) != checksum:
        raise ValueError(f"HC04 artifact SHA-256 differs from accepted manifest: {name}")
    return checksum


@lru_cache(maxsize=1)
def _freeze():
    return _load(FREEZE), _verified(FREEZE)


def _get_recipe(source_id, branch):
    d, _ = _freeze()
    matches = [row for row in d["Tasks"]["TS_MPa"]["Protocols"][PROTOCOL][branch]
               if row["ID"] == source_id]
    if len(matches) != 1:
        raise ValueError(f"No unique HC04 component {branch}/{source_id}")
    item = matches[0]
    return item, d["Family_Definitions"]["Regression"][item["Family"]][item["Option"]]


def specs():
    menu = []
    for alias, source_id in SOURCE_IDS.items():
        item, params = _get_recipe(source_id, "Known")
        menu.append(dict(item, ID=alias, Source_ID=source_id, Spec=item,
                         Parameters=params, Inner_Fits_Max=0, Outer_Fit_Units_Max=2,
                         Input_Contract="Measured historical-conditional or strict baseline; modified only",
                         Selection_Level="Original fixed candidate on frozen five inner splits",
                         Stage="HC04 Stable_Residual_R1"))
    return menu


def _run(fold):
    return HC / "Runs/TS_MPa" / f"outer_{fold}"


def _validate_memberships(archive, train, held, baseline, groups, known=True):
    train, held = list(train), list(held)
    if archive.get("Train") != train or archive.get("Held") != held:
        raise ValueError("Historical TS members do not match the exact frozen split")
    if len(set(train)) != len(train) or len(set(held)) != len(held):
        raise ValueError("Duplicate membership in the frozen TS split")
    if groups.loc[train + held].isna().any() or set(groups.loc[train]) & set(groups.loc[held]):
        raise ValueError("Illegal Group-B overlap in historical TS split")
    fit = [r for r in train if pd.notna(baseline.at[r])] if known else train
    target = [r for r in held if pd.notna(baseline.at[r])] if known else held
    value = archive["Result"]
    if fit != value["Training_Used_IDs"] or target != value["Prediction_IDs"]:
        raise ValueError("Historical TS prediction scope or fit membership differs")
    prediction = pd.Series(value["Prediction"], index=target, dtype=float)
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite historical TS candidate prediction")
    return prediction


def _check_header(path, data, train, test, known=True):
    checksum = _verified(path)
    loaded = _load(path)
    _, freeze_sha = _freeze()
    if loaded["Freeze_SHA256"] != freeze_sha:
        raise ValueError("TS donor belongs to a different historical freeze")
    pred = _validate_memberships(loaded, train, test, data.case.baseline, data.g, known)
    if known and not data.meta.loc[pred.index, "Role"].eq("Modified").all():
        raise ValueError("Known-baseline TS tape contains a non-modified output")
    if loaded["Result"]["Status"] != "Success" or loaded["Result"]["Score_Kind"] != "original_units":
        raise ValueError("TS historical prediction is unavailable or of a different scale")
    return loaded["Result"], pred, checksum


def _candidate(data, candidate):
    alias = candidate if isinstance(candidate, str) else candidate["ID"]
    spec, parameters = _get_recipe(SOURCE_IDS[alias], "Known")
    if data.case.definitions[spec["Family"]][spec["Option"]] != parameters:
        raise ValueError("Estimator parameters differ from the historical HC04 definition")
    if spec["Mode"] != "mask_support" or spec["Transform"] != "native" or spec["Path"] != "R1":
        raise ValueError("The selected TS donor changed its approved stability or target contract")
    if data.case.seed != _freeze()[0]["Seed"]:
        raise ValueError("TS donor seed differs from the accepted source run")
    return alias, spec, parameters


def _receipt(path, checksum, alias, spec, params, result, status, new_fits=0):
    selection = result.get("Selection", result)
    return dict(Candidate=alias, Source_ID=spec["ID"], Artifact_Status=status,
                Source_Path=path.relative_to(ROOT).as_posix(), Source_SHA256=checksum,
                Model_Path=result.get("Model_Path", ""), Model_SHA256=result.get("Model_SHA256", ""),
                Selection_Level="Independent fixed candidate" if not result.get("Model_Path") else "Full outer recipe",
                Family=spec["Family"], Parameters=params, View=spec["View"], Configured_K=spec["K"],
                Effective_K=selection.get("Effective_K"), Features=selection.get("Features", []),
                Stability_Mode=selection.get("Stability_Mode", spec["Mode"]), Target_Transform=spec["Transform"],
                Target_State=selection.get("Target_State", {}), Route=spec["Path"],
                Numerical_Events=len(result.get("Events", [])), New_Fit_Units=new_fits,
                Prediction_IDs=result["Prediction_IDs"], Training_Used_IDs=result["Training_Used_IDs"],
                Prepared_Input_SHA256=selection.get("Prepared_Input_SHA256", result.get("Central_Array_SHA256", "")))


def inner(data, candidate, fold, inner, train, test, folder=None, charge=None):
    """Return exact known-scope validation predictions of a predetermined HC04 recipe."""
    alias, spec, params = _candidate(data, candidate)
    p = _run(fold) / "Outer/Tune" / str(inner) / f"{spec['ID']}.json"
    result, pred, digest = _check_header(p, data, train, test)
    contract=(result["Path"], result["Mode"], result["View"], result["Configured_K"])
    if contract != (spec["Path"], spec["Mode"], spec["View"], spec["K"]):
        raise ValueError("Saved fixed TS inner tape differs from frozen recipe")
    if result.get("Inherited") or result.get("Equivalent_To") or not result.get("Central_Array_SHA256"):
        raise ValueError("Expected an exact evaluated fixed recipe, not an unverified reuse")
    if result["Target_State"] != {"Path": "R1", "Transform": "native", "Shrink": 1.0}:
        raise ValueError("Saved TS tapes do not use the declared native additive response")
    return pred, _receipt(p, digest, alias, spec, params, result, "Reused_Exact_Fixed_Inner")


def _verify_model(result, spec, params, historical=True):
    sel = result["Selection"]
    if (sel["Candidate_ID"], sel["Path"], sel["Family"], sel["Parameters"], sel["Transform"],
        sel["View"], sel["Configured_K"]) != (
            spec["ID"], spec["Path"], spec["Family"], params, spec["Transform"], spec["View"], spec["K"]):
        raise ValueError("Outer TS component selection does not match its fixed recipe")
    if sel["Stability_Mode"] not in ("support", "mask_support") or not sel["Support_Statistics"]:
        raise ValueError("TS outer donor has no verified fitted support statistics")
    model = ROOT / result["Model_Path"]
    digest = _verified(model) if historical else _digest(model)
    if digest != result["Model_SHA256"]:
        raise ValueError("TS outer model checksum differs from its receipt")


def outer(data, candidate, fold, train, test, folder, charge):
    """Reuse the exact full outer candidate, or make one prepaid, bounded refit."""
    alias, spec, params = _candidate(data, candidate)
    path = _run(fold) / "Outer/Models" / f"{spec['ID']}.json"
    if path.exists():
        result, prediction, digest = _check_header(path, data, train, test)
        _verify_model(result, spec, params)
        return prediction, _receipt(path, digest, alias, spec, params, result, "Reused_Exact_Outer")
    if not (OUT / "CCI_Search_Freeze.json").is_file():
        raise ValueError("CCI candidates must be frozen before a full outer estimator refit")
    dest = Path(folder).resolve() / "TS_HC04_Donor"
    if not dest.is_relative_to(OUT):
        raise ValueError("New TS refit must remain in the authorized CCI run directory")
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{alias}.json"
    cci_freeze = _digest(OUT / "CCI_Search_Freeze.json")
    if path.is_file():
        local = _load(path)
        if local["CCI_Freeze_SHA256"] != cci_freeze:
            raise ValueError("A previous TS donor refit belongs to a different CCI freeze")
        result = local["Result"]
        prediction = _validate_memberships(local, train, test, data.case.baseline, data.g)
        _verify_model(result, spec, params, historical=False)
        return prediction, _receipt(path, _digest(path), alias, spec, params, result, "Reused_CCI_Outer_Receipt")
    charge("Preprocess")
    prep = data.stable.SplitArrays(data.case, train, test).get(spec, spec["Mode"], audit=True)
    charge("Estimator")
    result = data.stable.make_outer_component(data.case, spec, prep, dest)
    result.update(Prediction=result["Prediction"].tolist(),
                  Prediction_IDs=prep.held_ids, Training_Used_IDs=prep.fit_ids, Events=prep.events)
    local = dict(Train=list(train), Held=list(test), Result=result, CCI_Freeze_SHA256=cci_freeze)
    prediction = _validate_memberships(local, train, test, data.case.baseline, data.g)
    _verify_model(result, spec, params, historical=False)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(local,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)
    return prediction, _receipt(path, _digest(path), alias, spec, params, result, "Bounded_Outer_Refit", 2)


def fallback_proof(data, fold, train, test):
    """Use the adaptive archived HC04 fallback only for exact outer Neat predictions."""
    ck = _run(fold) / "checkpoint.json"
    _verified(ck)
    body = _load(ck)
    if body["Task"] != "TS_MPa" or body["Outer_Fold"] != str(fold) or body["Freeze_SHA256"] != _freeze()[1]:
        raise ValueError("Wrong HC04 fallback checkpoint")
    falls = [r for r in body["Selections"] if r["Protocol"] == PROTOCOL and r["Branch"] == "Direct"
             and r["Phase"] == "Outer"]
    if len(falls) != 1:
        raise ValueError("Missing audited historical TS fallback")
    s = falls[0]
    spec, params = _get_recipe(s["Candidate_ID"], "Direct")
    p = _run(fold) / "Outer/Models" / f"{spec['ID']}.json"
    item, pred, digest = _check_header(p, data, train, test, known=False)
    _verify_model(item, spec, params)
    if s["Model_SHA256"] != item["Model_SHA256"] or s["Model_Path"] != item["Model_Path"]:
        raise ValueError("Archived TS fallback branch identifies an inconsistent model")
    held = [r for r in test if data.meta.at[r,"Role"] == "Neat"]
    if data.case.baseline.loc[held].notna().any():
        raise ValueError("Neat TS would see self-baseline")
    archived = {r["Record_ID"]:r["Prediction"] for r in body["Outer_OOF"] if r["Protocol"] == PROTOCOL}
    if not np.array_equal(pred.loc[held].to_numpy(), np.array([archived[r] for r in held])):
        raise ValueError("Canonical TS fallback and official archived OOF disagree for Neat")
    result = _receipt(p, digest, "TS_HC04_Fallback_Outer", spec, params, item, "Reused_Exact_Outer_Neat")
    result["Prediction_IDs"] = held
    result["Selection_Level"] = "Adaptive historical outer fit only; forbidden as an inner tape"
    return pred.loc[held], result


def bound_files():
    """Bind all eligible TS donor tape/model sources before the search begins."""
    sources = {MANIFEST.relative_to(ROOT).as_posix():_digest(MANIFEST)}
    required = [FREEZE]
    for fold in range(1,6):
        stage = _run(fold)
        required.append(stage / "checkpoint.json")
        for cid in SOURCE_IDS.values():
            required.extend(stage / "Outer/Tune" / str(i) / f"{cid}.json" for i in range(1,6))
        for cid in (*SOURCE_IDS.values(),"Prev_Fallback_C005","Prev_Fallback_C001"):
            path = stage / "Outer/Models" / f"{cid}.json"
            if path.is_file():
                required.extend((path,path.with_suffix(".joblib")))
    sources.update({p.relative_to(ROOT).as_posix():_verified(p) for p in required})
    return sources
