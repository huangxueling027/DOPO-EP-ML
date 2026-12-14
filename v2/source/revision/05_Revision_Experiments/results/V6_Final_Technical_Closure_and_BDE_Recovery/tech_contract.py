"""Strict named-frame boundary for V6 model replay and proposed deployment adapters."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_complex_dtype, is_bool_dtype


class ContractViolation(ValueError):
    """A prospective input violates the saved model's schema or role semantics."""


@dataclass(frozen=True)
class FeatureInputContract:
    columns: tuple[str, ...]
    require_roles: bool = True

    def __post_init__(self):
        if not self.columns or len(set(self.columns)) != len(self.columns):
            raise ContractViolation("invalid registered feature schema")

    def check(self, frame: pd.DataFrame):
        if not isinstance(frame, pd.DataFrame) or not frame.index.is_unique:
            raise ContractViolation("expected a named feature frame with unique record identities")
        actual = tuple(frame.columns)
        if len(set(actual)) != len(actual):
            raise ContractViolation("duplicate feature names")
        missing = set(self.columns) - set(actual)
        unknown = set(actual) - set(self.columns)
        if missing and unknown:
            raise ContractViolation(f"schema substitution: missing={sorted(missing)} unknown={sorted(unknown)}")
        if missing:
            raise ContractViolation(f"missing necessary columns: {sorted(missing)}")
        if unknown:
            raise ContractViolation(f"unknown features: {sorted(unknown)}")
        if actual != self.columns:
            raise ContractViolation("feature order does not match the registered schema")
        bad = [name for name, dtype in frame.dtypes.items()
               if not is_numeric_dtype(dtype) or is_complex_dtype(dtype) or is_bool_dtype(dtype)]
        if bad:
            raise ContractViolation(f"non-numeric feature dtypes: {bad}")
        if np.isinf(frame.to_numpy(dtype=float, na_value=np.nan)).any():
            raise ContractViolation("infinite feature values")
        if self.require_roles:
            self._check_roles(frame)

    @staticmethod
    def _check_roles(frame):
        for role in ("Main", "Co", "Curing"):
            states = [f"{role}_{name}" for name in ("Present", "Absent", "Presence_Unknown")]
            structure = f"{role}_Structure_Unknown"
            molecular = [c for c in frame if c.startswith(
                (f"{role}_RDKit_", f"{role}_morgan", f"{role}_maccs", f"{role}_Calc_"))]
            if molecular and not set(states + [structure]).issubset(frame.columns):
                raise ContractViolation(f"missing {role} role semantics for molecular features")
            if not set(states).issubset(frame.columns):
                continue
            values = frame.loc[:, states]
            if not values.isin([0, 1]).to_numpy().all() or not values.sum(axis=1).eq(1).all():
                raise ContractViolation(f"inconsistent {role} presence state")
            present = values[states[0]].eq(1)
            unknown = frame[structure] if structure in frame else pd.Series(0, index=frame.index)
            if not unknown.isin([0, 1]).all() or (unknown.eq(1) & ~present).any():
                raise ContractViolation(f"inconsistent {role} structure state")
            unavailable = (~present) | unknown.eq(1)
            if molecular and frame.loc[unavailable, molecular].notna().to_numpy().any():
                raise ContractViolation(f"molecular values supplied for unavailable {role} identity")
        dual_inputs = {"Main_Present", "Co_Present"}
        if dual_inputs.issubset(frame):
            dual = frame.Main_Present.eq(1) & frame.Co_Present.eq(1)
            if "Dual_FR_Present" in frame and not frame.Dual_FR_Present.eq(dual.astype(int)).all():
                raise ContractViolation("dual flame-retardant state disagrees with actual roles")
            similarity = [c for c in frame if c.startswith("Main_Co_Morgan")]
            if similarity and frame.loc[~dual, similarity].notna().to_numpy().any():
                raise ContractViolation("similarity requires two actual flame-retardant roles")
