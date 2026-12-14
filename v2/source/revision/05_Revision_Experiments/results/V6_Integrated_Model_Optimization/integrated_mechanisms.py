"""Train-fold response transforms for the integrated prediction protocols.

Callers pass only the training partition and use the separately approved baseline
column for known-baseline paths. No helper can fit using held-out responses.
"""

import numpy as np
import pandas as pd


RESIDUAL_PATHS = frozenset({"R1", "R2", "R3"})
KNOWN_BASELINE_PATHS = RESIDUAL_PATHS | {"RelativeDelta"}
MIN_SCALE = 1e-6
BOUNDED_MAX = 100.0
BOUNDED_SMOOTHING = 0.001


def _values(data, label):
    values = np.asarray(data, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError(f"{label} must be a finite one-dimensional vector")
    return values


def _baseline(baseline, aligned, expected_rows):
    if not isinstance(baseline, pd.Series) or not baseline.index.is_unique:
        raise ValueError("The eligible matched baseline must have unique row IDs")
    if isinstance(aligned, pd.Series) and not baseline.index.equals(aligned.index):
        raise ValueError("Matched baseline IDs must align exactly")
    b = _values(baseline, "Matched baseline")
    if len(b) != expected_rows:
        raise ValueError("Matched baseline and responses must align in length")
    return b


def _median_nonzero_scale(values):
    magnitude = np.abs(values)
    nonzero = magnitude[magnitude > 0.0]
    return float(np.median(nonzero)) if nonzero.size else 0.0


def _affine_state(response, baseline, alpha):
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("R3 requires a positive finite ridge penalty")
    center = float(np.mean(baseline))
    spread = float(np.std(baseline))
    scale = spread if spread > 1e-12 else 1.0
    standardized = (baseline - center) / scale
    intercept = float(np.mean(response))
    beta = float(np.dot(standardized, response - intercept)
                 / (np.dot(standardized, standardized) + alpha))
    return dict(Baseline_Center=center, Baseline_Scale=scale, Intercept=intercept,
                Slope_Standardized=beta, Alpha=alpha)


def _offset(baseline, path, state):
    if path == "R3":
        standardized = (baseline - state["Baseline_Center"]) / state["Baseline_Scale"]
        return state["Intercept"] + state["Slope_Standardized"] * standardized
    return baseline if path in RESIDUAL_PATHS else 0.0


def training_target(candidate, y_train, baseline_train=None):
    """Construct a local target and its serializable restoration contract."""
    if not isinstance(y_train, pd.Series) or y_train.empty or not y_train.index.is_unique:
        raise ValueError("Training response must be a nonempty Series with unique row IDs")
    y = _values(y_train, "Training response")
    path = candidate.get("Path", "Fallback")
    transform = candidate.get("Transform", "native")
    shrink = float(candidate.get("Shrink", 1.0))
    if not 0.0 <= shrink <= 1.0 or (path not in RESIDUAL_PATHS and shrink != 1.0):
        raise ValueError("Shrink must be in [0, 1] and is only available to residual paths")
    state = dict(Path=path, Transform=transform, Shrink=shrink)
    b = _baseline(baseline_train, y_train, len(y)) if path in KNOWN_BASELINE_PATHS else None
    if path == "R3":
        state.update(_affine_state(y, b, float(candidate.get("Alpha", 8.0))))
    local = y - _offset(b, path, state)
    if transform == "log1p":
        if path in KNOWN_BASELINE_PATHS or (y < 0.0).any():
            raise ValueError("log1p requires a nonnegative absolute training target")
        local = np.log1p(y)
    elif transform == "logit100":
        if path in KNOWN_BASELINE_PATHS or ((y < 0.0) | (y > BOUNDED_MAX)).any():
            raise ValueError("logit100 requires a target bounded between 0 and 100")
        state.update(Bounded_Max=BOUNDED_MAX, Bounded_Smoothing=BOUNDED_SMOOTHING)
        local = np.log((y + BOUNDED_SMOOTHING) / (BOUNDED_MAX - y + BOUNDED_SMOOTHING))
    elif transform == "asinh":
        state["Asinh_Scale"] = max(MIN_SCALE, _median_nonzero_scale(local))
        local = np.arcsinh(local / state["Asinh_Scale"])
    elif transform == "relative":
        if b is None or (path != "RelativeDelta" and (y < 0.0).any()):
            raise ValueError("Relative response needs a matched baseline and nonnegative absolute targets")
        state["Relative_Floor"] = max(MIN_SCALE, 0.05 * _median_nonzero_scale(b))
        local = local / np.maximum(np.abs(b), state["Relative_Floor"])
    elif transform != "native":
        raise ValueError(f"Unregistered target transform {transform}")
    if path == "RelativeDelta" and transform != "relative":
        raise ValueError("RelativeDelta requires the relative transform")
    return pd.Series(_values(local, "Transformed training response"), index=y_train.index,
                     name=y_train.name, dtype=float), state


def restore(candidate, raw_pred, baseline_test, state):
    """Restore those predictions to the formal target's original units."""
    path = candidate.get("Path", "Fallback")
    transform = candidate.get("Transform", "native")
    if (path, transform, float(candidate.get("Shrink", 1.0))) != (
            state["Path"], state["Transform"], state["Shrink"]):
        raise ValueError("Prediction does not match its fitted response transform")
    raw = _values(raw_pred, "Raw prediction")
    b = _baseline(baseline_test, raw_pred, len(raw)) if path in KNOWN_BASELINE_PATHS else None
    if transform == "log1p":
        with np.errstate(over="ignore"):
            restored = np.expm1(np.maximum(raw, 0.0))
    elif transform == "logit100":
        maximum, smoothing = state["Bounded_Max"], state["Bounded_Smoothing"]
        probability = np.exp(-np.logaddexp(0.0, -raw))
        lower, upper = np.log(smoothing / (maximum + smoothing)), np.log((maximum + smoothing) / smoothing)
        bounded = np.clip((maximum + 2.0 * smoothing) * probability - smoothing, 0.0, maximum)
        restored = np.where(raw <= lower, 0.0, np.where(raw >= upper, maximum, bounded))
    else:
        local = raw
        with np.errstate(over="ignore"):
            if transform == "asinh":
                local = state["Asinh_Scale"] * np.sinh(raw)
            elif transform == "relative":
                local = raw * np.maximum(np.abs(b), state["Relative_Floor"])
        restored = _offset(b, path, state) + state["Shrink"] * local
        if transform == "relative" and path in RESIDUAL_PATHS:
            restored = np.maximum(restored, 0.0)
    return _values(restored, "Restored original-unit prediction")


def reference(kind, baseline_train, y_train, baseline_test):
    """Compute a matched-only measured baseline or mean training residual reference."""
    held = _baseline(baseline_test, None, len(baseline_test))
    if kind in {"Baseline", "baseline"}:
        return held
    if kind not in {"MeanResidual", "mean_residual"}:
        raise ValueError(f"Unregistered reference {kind}")
    observed = _values(y_train, "Reference training response")
    if not len(observed):
        raise ValueError("Mean residual needs a nonempty training subset")
    b = _baseline(baseline_train, y_train, len(observed))
    return _values(held + float(np.mean(observed - b)), "Restored mean residual reference")

