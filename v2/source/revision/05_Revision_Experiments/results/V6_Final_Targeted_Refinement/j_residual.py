"""Within-fold residual learning for absolute performance at a measured baseline."""

from collections.abc import Mapping
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HISTORICAL = Path(__file__).resolve().parent.with_name("V6_Historical_Config_Nested_Optimization")
sys.path.insert(0, str(HISTORICAL))
import hist_runner as historical


def measured_values(baseline_series, ids):
    """Select from the authoritative eligibility-masked measurement column."""
    if not baseline_series.index.is_unique or len(ids) != len(set(ids)):
        raise ValueError("Residual baseline and row identities must be unique")
    cells = pd.to_numeric(baseline_series.loc[list(ids)], errors="raise").astype(float)
    if np.isinf(cells.to_numpy()).any():
        raise ValueError("Residual baseline contains an infinite measurement")
    return cells


def baseline_reference(test_ids, baseline_series):
    """Return the direct-baseline reference for known test records in fold order."""
    return measured_values(baseline_series, test_ids).dropna().to_dict()


def residual_partitions(train_ids, test_ids, baseline_series, groups, min_train_rows=8, min_train_groups=3):
    """Restrict the original, group-disjoint partitions by observed legal baseline."""
    historical.check_split(train_ids, test_ids, groups, set(train_ids) | set(test_ids))
    known_train = list(baseline_reference(train_ids, baseline_series))
    known_test = list(baseline_reference(test_ids, baseline_series))
    if len(known_train) < min_train_rows or len({groups[r] for r in known_train}) < min_train_groups:
        raise ValueError("Insufficient known-baseline training support for residual fit")
    return known_train, known_test


def mix_predictions(test_ids, direct_predictions, residual_predictions):
    """Route the measured subset to the residual estimator and keep exact fold order."""
    expected = set(test_ids)
    direct = dict(direct_predictions) if isinstance(direct_predictions, Mapping) else dict(
        zip(test_ids, direct_predictions, strict=True)
    )
    if len(expected) != len(test_ids) or set(direct) != expected or not set(residual_predictions) <= expected:
        raise ValueError("Direct or residual predictions do not match the held-out fold")
    mixed = {rid: float(residual_predictions.get(rid, direct[rid])) for rid in test_ids}
    if not np.isfinite(list(mixed.values())).all():
        raise ValueError("Mixed prediction contains a nonfinite value")
    return mixed


def fit_residual(candidate, frame, baseline_series, train_ids, test_ids, labels, groups, definitions, seed,
                 physical=None, *, retain_model=True):
    """Fit y minus baseline in the legal training subset and restore absolute predictions."""
    train, held = residual_partitions(train_ids, test_ids, baseline_series, groups)
    if not held:
        return dict(Status="Success", Prediction={}, Effective_K=0, Features=[], Semantic_Columns=[],
                    Outside_K_Columns=[], Actual_Fits=0, Train_Known_IDs=train, Test_Known_IDs=held, Model=None)
    measured_train = measured_values(baseline_series, train)
    y = labels.loc[train].astype(float) - measured_train
    if not np.isfinite(y.to_numpy()).all():
        raise ValueError("Nonfinite residual training target")

    if physical is None:
        left, right, selector = historical.fit_features(frame, train, held, y, False)
        x, x_held, columns, semantic = historical.sliced(left, right, selector, candidate["K"])
        outside_k = []
    else:
        from j_runner import ExtraPredictor, make_arrays

        x, x_held, columns, semantic, prep = make_arrays(frame, physical, train, held, y, False, candidate["K"])
        outside_k = list(prep["Extra_Stats"])

    model = historical.model_for(candidate, definitions, False, seed)
    model.fit(x, y.to_numpy())
    estimated_residual = np.asarray(model.predict(x_held), dtype=float)
    absolute = measured_values(baseline_series, held).to_numpy() + estimated_residual
    if absolute.shape != (len(held),) or not np.isfinite(absolute).all():
        raise ValueError("Invalid known-baseline held-out prediction")

    bundle = None
    if retain_model:
        if physical is None:
            bundle = historical.HistoricalPredictor(selector, columns, [], (0., 1.), model, False, None)
        else:
            bundle = ExtraPredictor(prep, model, False, None)

    family = candidate["Family"]
    count = historical.m.constituent_count(family, definitions[family][candidate["Option"]])
    return dict(Status="Success", Prediction=dict(zip(held, absolute.tolist(), strict=True)),
                Effective_K=len(set(columns) - set(semantic) - set(outside_k)), Features=list(columns),
                Semantic_Columns=list(semantic), Outside_K_Columns=outside_k, Actual_Fits=count,
                Train_Known_IDs=train, Test_Known_IDs=held, Model=bundle)

