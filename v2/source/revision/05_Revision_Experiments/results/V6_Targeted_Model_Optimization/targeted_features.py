"""Deterministic feature recovery for the approved final six endpoint cohorts."""
import csv
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
FROZEN = RESULTS / "V6_Final_Frozen_Modeling_Data"
sys.path.insert(0, str(FROZEN))
import frozen_features as frozen

features = frozen.features
prior = features.prior
TASKS = ("LOI", "PHRR", "THR", "UL94_V0", "Tg", "TS_MPa")
ROLES = prior.ROLE_NAMES
ELEMENTS = prior.ELEMENTS
CURING_ELEMENTS = ("N", "S", "P", "B", "F", "Cl")
ADVANCED = {
    "ExactMolWt": Descriptors.ExactMolWt,
    "MolMR": Descriptors.MolMR,
    "LabuteASA": rdMolDescriptors.CalcLabuteASA,
    "NumValenceElectrons": Descriptors.NumValenceElectrons,
    "NumHeteroAtoms": rdMolDescriptors.CalcNumHeteroatoms,
    "BertzCT": Descriptors.BertzCT,
    "BalabanJ": Descriptors.BalabanJ,
    "AliphaticRings": rdMolDescriptors.CalcNumAliphaticRings,
    "SaturatedRings": rdMolDescriptors.CalcNumSaturatedRings,
    "AromaticCarbocycles": rdMolDescriptors.CalcNumAromaticCarbocycles,
    "AromaticHeterocycles": rdMolDescriptors.CalcNumAromaticHeterocycles,
    "SaturatedCarbocycles": rdMolDescriptors.CalcNumSaturatedCarbocycles,
    "SaturatedHeterocycles": rdMolDescriptors.CalcNumSaturatedHeterocycles,
    "Kappa1": Descriptors.Kappa1,
    "Kappa2": Descriptors.Kappa2,
    "Kappa3": Descriptors.Kappa3,
    "NHOHCount": Descriptors.NHOHCount,
    "NOCount": Descriptors.NOCount,
    "NumAmideBonds": rdMolDescriptors.CalcNumAmideBonds,
}
ROLE_ADDITIONS = {f"{role}_RDKit_{d}": (role, d) for role in ROLES for d in ADVANCED}
LOAD_ADDITIONS = {f"X_Additive_Loading_x_FR_{element}_Theoretical": element for element in ELEMENTS}
CURING_ADDITIONS = {f"X_P_Theory_x_Curing_RDKit_{d}": d for d in prior.DESCRIPTOR_KEYS}
CURING_HAS_ADDITIONS = {f"X_P_Theory_x_Curing_Has_{e}": e for e in CURING_ELEMENTS}
ADDED = tuple((*ROLE_ADDITIONS, *LOAD_ADDITIONS, *CURING_ADDITIONS, *CURING_HAS_ADDITIONS))
THEORETICAL_INTERACTIONS = tuple(features.INTERACTION_COLUMNS)
SPECIAL = frozenset((*ADDED, *THEORETICAL_INTERACTIONS))
MAIN_TASK_ROWS = {"LOI": 599, "PHRR": 406, "THR": 397, "UL94_V0": 580, "Tg": 336, "TS_MPa": 256}


def role_active(row, role):
    return prior.flag(row[f"{role}_Present"]) and not prior.flag(row[f"{role}_Structure_Unknown"])


@lru_cache(maxsize=1500)
def molecule(smiles):
    result = Chem.MolFromSmiles(smiles)
    if result is None:
        raise ValueError("Frozen chemistry key resolves to an unparsable structure")
    return result


@lru_cache(maxsize=1500)
def advanced_descriptors(smiles):
    """The advanced RDKit formulas of common/pipeline_core.py, omitting the ten existing columns."""
    mol = molecule(smiles)
    result = {}
    for name, formula in ADVANCED.items():
        try:
            result[name] = prior.numeric(formula(mol))
        except (ValueError, RuntimeError, ArithmeticError):
            result[name] = None
    return result


@lru_cache(maxsize=1500)
def curing_structure(smiles):
    mol = molecule(smiles)
    info = prior.computed_chemistry(smiles)
    return {atom.GetSymbol() for atom in mol.GetAtoms()}, json.loads(info["RDKit_JSON"])


def make_feature_row(row, canonical):
    structures = {role: canonical[row[f"{role}_Key"]] if role_active(row, role) else "" for role in ROLES}
    advanced = {role: advanced_descriptors(smiles) for role, smiles in structures.items() if smiles}
    result = {column: advanced.get(role, {}).get(name) for column, (role, name) in ROLE_ADDITIONS.items()}
    has_fr = prior.flag(row["Main_Present"]) or prior.flag(row["Co_Present"])
    known_composition = has_fr and not prior.flag(row["FR_Element_Profile_Unknown"])
    theory = {e: prior.numeric(row.get(f"FR_Theoretical_{e}_wtPct")) if known_composition else None for e in ELEMENTS}
    dose = prior.numeric(row["Loading_wtPct"])
    dose_usable = (dose is not None and 0 < dose <= 100 and not prior.flag(row["Loading_Unknown"])
                   and not prior.flag(row["Additive_Loading_Not_Applicable"]))
    result.update({col: dose * theory[e] / 100.0 if dose_usable and theory[e] is not None else None
                   for col, e in LOAD_ADDITIONS.items()})
    atoms, basic = curing_structure(structures["Curing"]) if structures["Curing"] else (set(), {})
    p = theory["P"]
    result.update({col: p * basic[d] if p is not None and basic.get(d) is not None else None
                   for col, d in CURING_ADDITIONS.items()})
    result.update({col: p * int(e in atoms) if p is not None and structures["Curing"] else None
                   for col, e in CURING_HAS_ADDITIONS.items()})
    return result


def feature_gate(frame, name, base_gate=features.apply_final_gate):
    """Keep uncovered/inactive added values out of statistics and neutral after transform."""
    if name in THEORETICAL_INTERACTIONS:
        active_fr = frame["Main_Present"].eq(1) | frame["Co_Present"].eq(1)
        return active_fr & frame[name].notna() & base_gate(frame, name)
    if name in ADDED:
        if name in ROLE_ADDITIONS:
            return frame[name].notna() & base_gate(frame, name)
        return frame[name].notna()
    return base_gate(frame, name)


class TargetedFoldFeatureSelection(features.FinalFoldFeatureSelection):
    """Frozen V6 selection with gated deterministic feature additions."""
    def _apply(self, data, columns):
        values = {}
        for name in columns:
            if features.semantic_flag(name):
                values[name] = data[name].fillna(0)
            else:
                median, center, scale = self.statistics_[name]
                z = (data[name].fillna(median) - center) / scale
                values[name] = z.where(feature_gate(data, name), 0.0)
        return pd.DataFrame(values, index=data.index)

    def fit(self, training, y=None):
        if not SPECIAL.intersection(self.columns):
            return super().fit(training, y)
        data = self._numeric(training)
        if data.empty:
            raise ValueError("training partition cannot be empty")
        self.statistics_, self.ranks_, retained = {}, {}, []
        for name in self.columns:
            if features.semantic_flag(name):
                continue
            active = data.loc[feature_gate(data, name), name]
            if not active.notna().any():
                continue
            median = float(active.median())
            filled = active.fillna(median)
            variance = float(filled.var(ddof=0))
            if variance > self.variance_threshold:
                self.statistics_[name] = (median, float(filled.mean()), float(np.sqrt(variance)))
                retained.append(name)
        if self.k is not None:
            if not isinstance(y, pd.Series) or not y.index.equals(data.index):
                raise ValueError("ranking requires targets keyed to training records")
            target = y.to_numpy(dtype=float)
            if not np.isfinite(target).all() or self.classification and set(target) != {0.0, 1.0}:
                raise ValueError("invalid data-dependent selection targets")
            if retained:
                score_func = prior.f_classif if self.classification else prior.f_regression
                scores = score_func(self._apply(data, retained), target)[0]
                self.ranks_ = {name: float(score) if not np.isnan(score) else -np.inf
                               for name, score in zip(retained, scores, strict=True)}
                retained.sort(key=lambda name: -self.ranks_[name])
                retained = retained[:self.k]
        selected = set(retained)
        self.columns_out_ = tuple(c for c in self.columns if c in selected or features.semantic_flag(c))
        self.effective_k_ = len(retained)
        self.fit_ids_ = tuple(data.index)
        return self


def structure_options():
    candidates = set()
    for source, columns in (
        (frozen.FROZEN, ("SMILES_main", "SMILES_co", "SMILES_Curing_Agent")),
        (features.IDENTITY, ("Actual_Main_SMILES", "Actual_Co_SMILES", "Curing_SMILES_Effective")),
        (frozen.APPROVED / "Domain_Material_Feature_Contract.csv", ("Active_Material_SMILES", "Curing_Agent_SMILES")),
        (RESULTS / "V6_Minimal_Revision" / "V6_Molecular_Features.csv", ("Canonical_SMILES",)),
    ):
        for row in prior.read(source):
            candidates.update(row[c] for c in columns if row.get(c))
    with rdBase.BlockLogs():
        encoded = (prior.canonical_encoded(s) for s in sorted(candidates))
        return {prior.chemistry_key(smiles): smiles for smiles in encoded if smiles}


def write_csv(name, rows, columns):
    path = HERE / name
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def provenance_row(column, counts):
    if column in ROLE_ADDITIONS:
        role, descr = ROLE_ADDITIONS[column]
        block, definition = "Advanced_RDKit", f"{role}: {descr} on actual canonical structure"
        conditions = "Present, parseable structure whose SHA-256 equals the frozen role key"
        source = "common/pipeline_core.py:535-616; frozen Main/Co/Curing_Key"
    elif column in LOAD_ADDITIONS:
        element = LOAD_ADDITIONS[column]
        block, definition = "Known_Loading_Theory_Interaction", f"Loading_wtPct * FR_Theoretical_{element}_wtPct / 100"
        conditions = "Actual positive additive loading with affirmed mass basis; theoretical profile known; no reactive resin substitutions"
        source = "V6_Final_Task_Feature_Values.csv Load/FR_Theoretical_*; historical interaction common/pipeline_core.py:1011-1037"
    elif column in THEORETICAL_INTERACTIONS:
        block, definition = "Existing_Frozen_Theory_Interaction", column + " = FR_Theoretical_P_wtPct * other FR_Theoretical_element_wtPct"
        conditions = "Known stoichiometric FR profile and an actual FR role; preserved frozen raw values"
        source = "V6_Final_Feature_Matrix_Schema.json full_interaction / compact_interaction; final_features.py:194-198"
    else:
        key = CURING_ADDITIONS.get(column, CURING_HAS_ADDITIONS.get(column))
        block, definition = "Theory_Curing_Interaction", f"FR_Theoretical_P_wtPct * actual curing {key}"
        conditions = "Theoretical FR profile; actual present curing agent with resolved frozen structure key"
        source = "V6_Final_Task_Feature_Values.csv; common/pipeline_core.py:1108-1141"
    return {"Feature": column, "Block": block, "Status": "Added" if column in ADDED else "Frozen_Retained",
            "Definition": definition, "Applicability": conditions, "Source": source,
            "Nonmissing_Rows": counts.get(column, ""),
            "Missing_Handling": "Unavailable and inactive values remain blank prior to fold transformation and neutral afterwards",
            "RDKit_Version": rdBase.rdkitVersion}


def build():
    from collections import Counter
    canonical = structure_options()
    rows = [r for r in prior.read(frozen.ROW_VALUES) if r["Formal_Admission"] == "Yes" and r["Task"] in TASKS]
    assert Counter(r["Task"] for r in rows) == MAIN_TASK_ROWS
    assert len(rows) == len({(r["Task"], r["Record_ID"]) for r in rows})
    requested = {r[f"{role}_Key"] for r in rows for role in ROLES if role_active(r, role)}
    if missing := requested - canonical.keys():
        raise ValueError(f"Unresolved frozen structure keys: {sorted(missing)}")
    calculated = [{"Task": r["Task"], "Record_ID": r["Record_ID"], **make_feature_row(r, canonical)} for r in rows]
    counts = Counter(c for r in calculated for c in ADDED if r[c] is not None)
    counts.update(c for r in rows for c in THEORETICAL_INTERACTIONS if prior.numeric(r.get(c)) is not None)
    write_csv("Feature_Additions.csv", calculated, ("Task", "Record_ID", *ADDED))
    registry = [provenance_row(c, counts) for c in (*ADDED, *THEORETICAL_INTERACTIONS)]
    write_csv("Feature_Additions_Provenance.csv", registry, registry[0])
    actual = prior.read(HERE / "Feature_Additions.csv")
    assert len(actual) == len(calculated)
    assert tuple(actual[0]) == ("Task", "Record_ID", *ADDED)
    assert all(prior.numeric(r[c]) == row[c] for r, row in zip(actual, calculated, strict=True) for c in ADDED)
    assert len(prior.read(HERE / "Feature_Additions_Provenance.csv")) == len(registry)
    print(f"{len(calculated)} task records, {len(ADDED)} additions, {len(THEORETICAL_INTERACTIONS)} existing theory interactions, {len(requested)} real structure keys")


if __name__ == "__main__":
    build()

