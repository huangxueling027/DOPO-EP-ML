"""Training-support stabilization after the inherited fold-local feature selection."""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


LIMIT = 8.0
SCALE_FLOOR = 0.25
IQR_TO_SIGMA = 1.349
CONTINUOUS_NAMES = {
    "Loading_wtPct", "Thickness_mm", "Heat_Flux_kW_m2", "Cure_Temp_C",
    "DMA_Frequency_Hz", "DMA_Heating_C_min", "TS_Loading_Rate_mm_min",
    "TGA_Heating_C_min", "FS_Loading_Rate_mm_min", "Main_FR_Mass_Share",
    "Co_FR_Mass_Share", "FR_Share_Entropy", "FR_Share_Simpson", "Main_Co_Morgan2_Tanimoto",
    "Main_Co_Morgan2_Tanimoto_Squared", "Reactive_Resin_Mass_Fraction_wtPct",
}


def continuous_column(name):
    """Explicit quantitative families. Binary state, one-hot and fingerprint bits stay as inherited."""
    if name.endswith(("_Unknown", "_Available", "_Not_Applicable", "_Present", "_Absent")):
        return False
    return (name in CONTINUOUS_NAMES or
            name.startswith(("Main_RDKit_", "Co_RDKit_", "Curing_RDKit_", "FR_Theoretical_",
                             "FR_P_x_", "X_", "J2_", "Main_Calc_", "Co_Calc_", "Curing_Calc_")))


@dataclass(frozen=True)
class SupportRule:
    lower: float
    upper: float
    center: float
    scale: float
    n_observed: int


@dataclass(frozen=True)
class RobustSupport:
    rules: dict

    @classmethod
    def fit(cls, prepared, observed):
        if not prepared.index.equals(observed.index) or not prepared.columns.equals(observed.columns):
            raise ValueError("Support statistics require matching training frames")
        rules = {}
        for name in filter(continuous_column, prepared.columns):
            values = prepared.loc[observed[name].notna(), name].to_numpy(dtype=float)
            if values.size:
                q1, center, q3 = np.quantile(values, (.25, .5, .75))
                rules[name] = SupportRule(float(values.min()), float(values.max()), float(center),
                                          max(float(q3-q1)/IQR_TO_SIGMA, SCALE_FLOOR), len(values))
        return cls(rules)

    def apply(self, prepared, observed, audit=True):
        if not prepared.index.equals(observed.index) or not prepared.columns.equals(observed.columns):
            raise ValueError("Support transformation requires matching input frames")
        result = prepared.copy()
        events = []
        for j, name in enumerate(prepared.columns):
            if name not in self.rules:
                continue
            rule = self.rules[name]
            original = prepared[name].to_numpy(dtype=float)
            raw = observed[name].to_numpy(dtype=float)
            is_observed = np.isfinite(raw)
            limited = np.clip(original, rule.lower, rule.upper)
            robust = (limited - rule.center) / rule.scale
            values = np.where(is_observed, np.clip(robust, -LIMIT, LIMIT), original)
            result.iloc[:, j] = values
            if not audit:
                continue
            triggered = is_observed & ((limited != original) | (np.abs(robust) > LIMIT))
            for i in np.flatnonzero(triggered):
                reasons = []
                if original[i] < rule.lower:
                    reasons.append("Below_Training_Min")
                if original[i] > rule.upper:
                    reasons.append("Above_Training_Max")
                if abs(robust[i]) > LIMIT:
                    reasons.append("Robust_Z_Limit")
                events.append(dict(Record_ID=prepared.index[i], Feature=name, Raw_Value=raw[i],
                                   Original_Standardized=original[i], Transformed_Value=values[i],
                                   Reason="|".join(reasons), Training_Min=rule.lower, Training_Max=rule.upper,
                                   Training_Median=rule.center, Training_Scale=rule.scale,
                                   Block="Extra" if name.startswith("J2_") else "Core"))
        return result, events

    def serialized(self):
        return {name: asdict(rule) for name, rule in self.rules.items()}
