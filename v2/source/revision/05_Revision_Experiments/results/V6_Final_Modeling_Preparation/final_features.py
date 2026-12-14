"""Build deterministic V6 features from the admitted task ledger and AP13 data."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xlrd

RUN = Path(__file__).resolve().parent
RESULTS = RUN.parent
sys.path[0:0] = [str(RESULTS / "V6_Minimal_Revision"), str(RESULTS / "V6_Historical_Admission")]
import historical_admission as history
import v6_features as prior

DERIVED = prior.AP13 / "data_v6_ap13_derived.csv"
FROZEN = prior.ROOT / "data" / "DOPO_EP_new.csv"
HISTORICAL_BDE = prior.ROOT / "data" / "DOPO_EP_new_with_BDE.csv"
IDENTITY = prior.P0 / "canonical_identity.csv"
UNRESOLVED = history.UNRESOLVED
GOVERNANCE = UNRESOLVED.with_name("formulation_roles_and_elements.csv")
CONTRACT = prior.AP13 / "P1_Effective_Value_Contract.csv"
RECIPES = prior.AP13 / "Formulation_Evidence_Registry.csv"
DOSE = "Loading_total_FR wt%"
PREP = "Preparation_Method"
CURE = "Cure_Temp_Max"
SHARES = {"Main": "Main_FR_fraction", "Co": "Co_FR_fraction"}
ACTUAL_SHARE_FIELDS = {f"Actual_{role}_Share_pct": field for role, field in SHARES.items()}
ROLE_ELEMS = {"Main": ("P", "N", "S", "B", "Si"), "Co": ("P", "N", "S", "B", "Si"),
              "Curing": ("P", "N", "S", "B", "F", "Cl")}
TASK_CONDITION_MAP = {
    "Tg": {"DMA_Frequency_Hz": "frequency_Hz", "DMA_Heating_C_min": "ramp_C_min"},
    "TS_MPa": {"TS_Loading_Rate_mm_min": "rate_mm_min"},
    "Char_yield": {"TGA_Heating_C_min": "ramp_C_min"},
    "FS_MPa": {"FS_Loading_Rate_mm_min": "rate_mm_min"},
}
DMA_MODES = ("single_cantilever", "double_cantilever", "three_point_bending", "tension", "tensile_resonant")
FORMULATION_COLUMNS = ("Main_FR_Mass_Share", "Co_FR_Mass_Share", "FR_Share_Unknown",
                       "FR_Share_Entropy", "FR_Share_Simpson", "Dual_FR_Present",
                       "Dual_FR_Presence_Unknown")
ROLE_ELEMENT_COLUMNS = tuple(f"{role}_Structure_Has_{element}" for role, elements in ROLE_ELEMS.items()
                             for element in elements)
INTERACTION_COLUMNS = tuple(f"FR_P_x_{element}_Theoretical" for element in prior.ELEMENTS if element != "P")
SIMILARITY_COLUMNS = ("Main_Co_Morgan2_Tanimoto", "Main_Co_Morgan2_Tanimoto_Squared",
                      "Main_Co_Similarity_Unknown")
VIEW_MODES = {**prior.VIEW_MODES, "morgan_r3": ("rdkit", "morgan_r3"),
              "morgan_r3_1024": ("rdkit", "morgan_r3_1024"),
              "full_interaction": prior.VIEW_MODES["full"],
              "compact_interaction": prior.VIEW_MODES["compact"]}
R3_BITS = {"morgan_r3": 512, "morgan_r3_1024": 1024}
DDM_HOLD = {f"DOPO_EP_{n:04d}" for n in range(5, 12)}
ROLE_STATES = {"Present", "Absent", "Unknown"}
BLOCKED_STATUS = {"Historical_Retained_Effective_Unknown", "Missing_MeTHPA_Structure_DDM_Cleared",
                  "Explicitly_Unreported_Condition", "Source_Series_Unresolved_Mass_Basis",
                  "Reported_Value_With_Source_Conflict", "Unresolved_Complete_Formula_Structure",
                  "Pending_V6_Structure_And_Element_Semantics"}
ABSENT_NAMES = {"none", "null", "n/a", "na", "nan", "-", "—"}


def indexed(path):
    return prior.unique_index(prior.read(path), "Record_ID")


def corroborated(current, frozen, workbook, field):
    return (str(current.get(field, "")).strip().casefold() not in ABSENT_NAMES | {""}
            and history.same(current[field], frozen[field], field)
            and history.same(current[field], workbook.get(field, ""), field))


def share_values(presence, raw, frozen, workbook, audited, verified_neat):
    if verified_neat:
        return (0.0, 0.0), "Not_Applicable_Confirmed_Zero_FR"
    if "Unknown" in (presence["Main"], presence["Co"]) or "Present" not in (presence["Main"], presence["Co"]):
        return (None, None), "Actual_Roles_Unknown"
    if audited:
        values = tuple(prior.numeric(audited.get(field)) for field in SHARES.values())
        if (all(x is not None and 0 <= x <= 100 for x in values)
                and np.isclose(sum(values), 100, atol=0.02)
                and all((x > 0) == (presence[role] == "Present") for role, x in zip(SHARES, values))):
            return tuple(x/100 for x in values), "Approved_Actual_FR_Shares"
        raise ValueError("approved shares are incomplete or conflict with actual role assignment")
    if not all(corroborated(raw, frozen, workbook, field) for field in SHARES.values()):
        return (None, None), "Current_Historical_Share_Agreement_Insufficient"
    values = tuple(prior.percentage(raw[field]) for field in SHARES.values())
    if (all(x is not None for x in values) and np.isclose(sum(values), 100, atol=0.02)
            and all((x > 0) == (presence[role] == "Present") for role, x in zip(SHARES, values))):
        return tuple(x/100 for x in values), "Historical_Extract_Actual_Role_Corroborated"
    return (None, None), "Incoherent_Total_Or_Role_Share"


def certified_dose(raw, frozen, workbook, contract, blockers, neat, modified, source_positive_role):
    value = prior.numeric(raw[DOSE])
    established = prior.numeric(prior.mapped_contract(contract, DOSE))
    if neat and value == 0 and (established == 0 or corroborated(raw, frozen, workbook, DOSE)):
        return 0.0, "Actual_Neat_Zero"
    if ((modified or source_positive_role) and established is not None and 0 < established <= 100 and
            value is not None and np.isclose(established, value, rtol=0, atol=0.005)):
        return established, "Approved_Or_Source_Verified_Mass_Fraction"
    if not modified:
        return None, "Actual_Modified_Role_Unconfirmed"
    if blockers & {DOSE, "Loading_mass_basis"}:
        return None, "Explicit_Mass_Basis_Or_Loading_Hold"
    if value is not None and 0 < value <= 100 and corroborated(raw, frozen, workbook, DOSE):
        return value, "Historical_Extract_Preparation_Loading_WtPct"
    return None, "Numeric_WtPct_Or_Historical_Trace_Missing"


def resolve_roles(row, raw, frozen, workbook, identity, contract, components, blockers, neat, modified):
    states, smiles, curing_class, identified, marks = prior.role_input(
        row, identity, contract, components, 0.0 if neat else None)
    for role, name, structure in (("Main", "FR_main", "SMILES_main"), ("Co", "FR_co", "SMILES_co")):
        actual = identity[f"Actual_{role}_State"]
        stable = corroborated(raw, frozen, workbook, name)
        if neat or actual == "Absent" and (modified or identity["Record_Identity_State"] ==
                                            "No_Actual_Main_Intrinsic_Or_Non_DOPO"):
            states[role], smiles[role], marks[role] = "Absent", "", "Actual_Role_Absent"
        elif actual in prior.PRESENCE_PRESENT and (modified or actual.startswith("Source_Role")):
            candidate = prior.canonical_encoded(identity[f"Actual_{role}_SMILES"])
            states[role], marks[role] = "Present", "Audited_Actual_Role"
            if structure not in blockers and (actual.startswith("Source_Role") or
                    stable and corroborated(raw, frozen, workbook, structure) or
                    prior.mapped_contract(contract, prior.STRUCTURE_FIELDS[role])):
                smiles[role] = prior.canonical_encoded(prior.mapped_contract(
                    contract, prior.STRUCTURE_FIELDS[role])) or candidate
            else:
                smiles[role] = ""
                marks[role] = "Present_Structure_Unconfirmed"
    curing_name = identity["Curing_Name"]
    if row["Record_ID"] in DDM_HOLD:
        states["Curing"], smiles["Curing"], marks["Curing"] = "Present", "", "Approved_MeTHPA_Isomer_Unresolved"
        curing_class, identified = "anhydride", True
    elif states["Curing"] == "Unknown" and curing_name and corroborated(raw, frozen, workbook, "Curing_Agent"):
        if prior.identity_name(raw["Curing_Agent"]) == prior.identity_name(curing_name):
            states["Curing"], identified = "Present", True
            curing_class = prior.CURING_CLASSES.get(prior.identity_name(curing_name))
            marks["Curing"] = "Historical_Extract_Curing_Name"
            if (identity["Curing_Structure_State"] == "Encoded_Structure" and
                    "SMILES_Curing_Agent" not in blockers and
                    corroborated(raw, frozen, workbook, "SMILES_Curing_Agent")):
                smiles["Curing"] = prior.canonical_encoded(identity["Curing_SMILES_Effective"])
                marks["Curing"] = "Historical_Extract_Curing_Name_And_Structure"
    return states, smiles, curing_class, identified, marks


@lru_cache(maxsize=1000)
def similarity(main, co):
    if not main or not co:
        return None
    a, b = [prior.unpack_bits(prior.computed_chemistry(s)["Morgan512_Hex"], 512).astype(bool)
            for s in (main, co)]
    union = int((a | b).sum())
    return int((a & b).sum()) / union if union else None


def append_role_columns(values, states, smiles):
    for role, state in states.items():
        if state not in ROLE_STATES or (state != "Present" and smiles[role]):
            raise ValueError("structure and actual presence conflict")
        for label, expected in (("Present", "Present"), ("Absent", "Absent"), ("Presence_Unknown", "Unknown")):
            values[f"{role}_{label}"] = int(state == expected)
        values[f"{role}_Structure_Unknown"] = int(state == "Present" and not smiles[role])
        values[f"{role}_Key"] = prior.chemistry_key(smiles[role])
        molecule = prior.legacy.safe_mol_from_smiles(smiles[role]) if smiles[role] else None
        atoms = {atom.GetSymbol() for atom in molecule.GetAtoms()} if molecule is not None else None
        for element in ROLE_ELEMS[role]:
            values[f"{role}_Structure_Has_{element}"] = int(element in atoms) if atoms is not None else None


def append_formulation(values, states, smiles, shares, dose):
    a, b = shares
    both = states["Main"] == states["Co"] == "Present"
    composition_unknown = a is None or b is None
    usable_pair = a is not None and b is not None and a + b > 0
    values.update(Main_FR_Mass_Share=a, Co_FR_Mass_Share=b, FR_Share_Unknown=int(composition_unknown),
                  FR_Share_Entropy=-sum(x*np.log(x) for x in shares if x > 0.0) if usable_pair else None,
                  FR_Share_Simpson=1.0-sum(x*x for x in shares) if usable_pair else None,
                  Dual_FR_Present=int(both),
                  Dual_FR_Presence_Unknown=int("Unknown" in (states["Main"], states["Co"])))
    sim = similarity(smiles["Main"], smiles["Co"]) if both else None
    values.update(Main_Co_Morgan2_Tanimoto=sim, Main_Co_Morgan2_Tanimoto_Squared=sim*sim if sim is not None else None,
                  Main_Co_Similarity_Unknown=int(both and sim is None))
    estimate = prior.fr_contributions(states, smiles, dose, {
        f"Nominal_{role}_Share": f"{fraction*100:.12g}%" if fraction is not None else ""
        for role, fraction in zip(SHARES, shares)})
    values["FR_Element_Profile_Unknown"] = int(estimate is None)
    for element in prior.ELEMENTS:
        values[f"FR_Theoretical_{element}_wtPct"] = estimate[element] if estimate is not None else None
        if element == "P":
            continue
        ratio = estimate[element]/estimate["P"] if estimate is not None and estimate["P"] > 0 else None
        values[f"FR_Theoretical_{element}_over_P_Mass"] = ratio
        values[f"FR_Theoretical_{element}_over_P_Atomic"] = (
            ratio*prior.ATOMIC_WEIGHTS["P"]/prior.ATOMIC_WEIGHTS[element] if ratio is not None else None)
        product = f"FR_P_x_{element}_Theoretical"
        values[product] = estimate["P"] * estimate[element] if estimate is not None else None


def append_conditions(values, row):
    endpoint = prior.BASE_ENDPOINT.get(row["Task"], row["Task"])
    conditions = json.loads(row.get("Conditions_JSON") or "{}")
    if not isinstance(conditions, dict):
        raise ValueError("condition provenance must be an object")
    for name, field in (item for fields in TASK_CONDITION_MAP.values() for item in fields.items()):
        v = prior.numeric(conditions.get(field)) if name in TASK_CONDITION_MAP.get(endpoint, {}) else None
        v = v if v is not None and v > 0 else None
        values[name] = v
        values[f"{name}_Unknown"] = int(v is None)
    mode = str(conditions.get("mode", "")).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {"dual_cantilever": "double_cantilever", "3_point_bending": "three_point_bending"}
    mode = aliases.get(mode, mode)
    for name in DMA_MODES:
        values[f"DMA_Mode_{name}"] = int(endpoint == "Tg" and mode == name)
    values["DMA_Mode_Unknown"] = int(endpoint != "Tg" or mode not in DMA_MODES)


def build_row(row, raw, frozen, xls, identity, contract, components, blockers,
              approved_shares, bde, groups, excel_row):
    workbook, unique = xls
    workbook = workbook if unique else {}
    neat = row["Role"] == "Neat" and prior.flag(row.get("Actual_Role_Confirmed"))
    modified = row["Role"] == "Modified" and prior.flag(row.get("Actual_Role_Confirmed"))
    source_positive_role = any(identity[f"Actual_{role}_State"].startswith("Source_Role") for role in SHARES)
    dose, dose_mark = certified_dose(raw, frozen, workbook, contract, blockers,
                                    neat, modified, source_positive_role)
    adapted = dict(row)
    adapted["Loading_Value"] = dose
    adapted["Loading_State"] = "True_Zero" if dose == 0 else "Source_Confirmed" if dose is not None else "Unknown"
    adapted["Preparation_Value"] = ""
    prep = row.get("Preparation_Value", "") if row.get("Preparation_State") in prior.AVAILABLE else ""
    prep = prep or prior.mapped_contract(contract, PREP)
    prep_mark = "Approved_Or_Source_Verified" if prep else "Unavailable"
    if not prep and modified and PREP not in blockers and corroborated(raw, frozen, workbook, PREP):
        prep, prep_mark = raw[PREP], "Historical_Preparation_Extract"
    if neat:
        prep, prep_mark = "", "Not_Applicable_To_Neat_Control"
    prep_name = prior.PREP_CATEGORIES.get(prior.legacy.normalize_preparation_method(prep)) if prep else None
    cure = prior.numeric(prior.mapped_contract(contract, CURE))
    cure_mark = "Approved_Or_Source_Verified" if cure is not None else "Unavailable"
    if cure is None and CURE not in blockers and corroborated(raw, frozen, workbook, CURE):
        cure = prior.numeric(raw[CURE])
        cure_mark = "Historical_Max_Cure_Temperature_Extract"
    if cure is not None and not 0 < cure <= 500:
        cure, cure_mark = None, "Outside_Physical_Input_Bounds"
    states, smiles, curing_class, curing_known, lineage = resolve_roles(
        row, raw, frozen, workbook, identity, contract, components, blockers, neat, modified)
    shares, share_mark = share_values(states, raw, frozen, workbook, approved_shares, neat)
    values, _ = prior.assemble_raw_row(adapted, identity, {}, (), {}, groups)
    prior_baseline = prior.baseline_for_task(row, groups)
    baseline = prior_baseline if prior.flag(row.get("Pred_B_Conditional")) and row.get("Baseline_Evidence_IDs") else None
    bde_value, bde_state = prior.assess_bde(bde, smiles["Main"], states["Main"], contract)
    values.update(Loading_wtPct=dose, Loading_Unknown=int(dose is None),
                  Cure_Temp_C=cure, Cure_Temp_Unknown=int(cure is None),
                  Verified_Preknown_Baseline=baseline,
                  BDE_Aux_kJ_mol=bde_value, BDE_Aux_Status=bde_state,
                  Preparation_Unknown=int(prep_name is None and not neat),
                  Preparation_Not_Applicable=int(neat),
                  Curing_Class_AromaticDiamine=int(curing_class == "aromatic_diamine"),
                  Curing_Class_Anhydride=int(curing_class == "anhydride"),
                  Curing_Identity_Unknown=int(not curing_known))
    for name in prior.PREP_CATEGORIES.values():
        values[f"Preparation_{name}"] = int(prep_name == name)
    for element in prior.ELEMENTS:
        field = f"Reported_Planned_{element}_wtPct"
        values.pop(field)
        values.pop(f"{field}_Unknown")
    provenance = {**lineage, "Dose": dose_mark, "Preparation": prep_mark,
                  "Cure_Temperature": cure_mark, "Actual_FR_Share": share_mark,
                  "Raw_Historical_Elements": "Workbook_P_And_Derived_Elements_Excluded_From_All_Prediction_Scenes",
                  "Workbook_Row": excel_row, "Workbook_Anchor_Unique": unique,
                  "Curing_Accelerator": identity["Curing_Accelerator"],
                  "Identity_Evidence": identity["Identity_Evidence_IDs"],
                  "Material_Evidence": row.get("Material_Evidence_IDs", ""),
                  "Baseline_Evidence": row.get("Baseline_Evidence_IDs", "") if baseline is not None else "",
                  "Known_Input_Holds": sorted(blockers & {DOSE, CURE, PREP, "Loading_mass_basis",
                                                         "SMILES_main", "SMILES_co", "SMILES_Curing_Agent"})}
    values["Evidence_Lineage_JSON"] = json.dumps(provenance, ensure_ascii=False, sort_keys=True)
    append_role_columns(values, states, smiles)
    append_formulation(values, states, smiles, shares, dose)
    append_conditions(values, row)
    return values, [prior.computed_chemistry(s) for s in smiles.values() if s]


def view_columns(task, view, scope, scene, *, bde=False):
    legacy_view = ("descriptors" if view in R3_BITS else view.removesuffix("_interaction"))
    columns = [c for c in prior.feature_columns(task, legacy_view, scope, scene, bde)
               if not c.startswith("Reported_Planned_")]
    if view in R3_BITS and scope != "conditions_only":
        columns.extend(f"{role}_{view}_{i:03}" for role in prior.ROLE_NAMES for i in range(R3_BITS[view]))
    if scope != "molecular_only":
        columns.append("Preparation_Not_Applicable")
    if view != "ap13_low_dim":
        if scope != "molecular_only":
            columns.extend(FORMULATION_COLUMNS)
            endpoint = prior.BASE_ENDPOINT.get(task, task)
            for name in TASK_CONDITION_MAP.get(endpoint, {}):
                columns.extend((name, f"{name}_Unknown"))
            if endpoint == "Tg":
                columns.extend(f"DMA_Mode_{mode}" for mode in (*DMA_MODES, "Unknown"))
        if scope != "conditions_only" and VIEW_MODES[view]:
            columns.extend((*ROLE_ELEMENT_COLUMNS, *SIMILARITY_COLUMNS))
        if scope == "combined" and view.endswith("_interaction"):
            columns.extend(INTERACTION_COLUMNS)
    return tuple(columns)


def apply_final_gate(frame, name):
    if name.startswith("Main_Co_Morgan2_"):
        return frame["Main_Present"].eq(1) & frame["Co_Present"].eq(1) & frame["Main_Co_Similarity_Unknown"].eq(0)
    if name.startswith("FR_P_x_"):
        return frame["FR_Element_Profile_Unknown"].eq(0)
    if name in {"FR_Share_Simpson", "FR_Share_Entropy"}:
        return frame["FR_Share_Unknown"].eq(0) & (
            frame["Main_Present"].eq(1) | frame["Co_Present"].eq(1))
    if name in {"Main_FR_Mass_Share", "Co_FR_Mass_Share"}:
        return frame["FR_Share_Unknown"].eq(0)
    for role in prior.ROLE_NAMES:
        families = ("Structure_Has", "RDKit", *prior.FINGERPRINT_SIZE, *R3_BITS)
        if name.startswith(tuple(f"{role}_{family}_" for family in families)):
            return frame[f"{role}_Present"].eq(1) & frame[f"{role}_Structure_Unknown"].eq(0)
    return prior.apply_gate(frame, name)


def semantic_flag(name):
    return (prior.semantic_flag(name) or name in {"Dual_FR_Present", "Preparation_Not_Applicable"}
            or name.startswith("DMA_Mode_"))


class FinalFoldFeatureSelection(prior.FoldFeatureSelection):
    """Fit preprocessing/Top-K within one declared training fold and preserve absence after transform."""
    def _apply(self, data, columns):
        values = {}
        for name in columns:
            if semantic_flag(name):
                values[name] = data[name].fillna(0)
            else:
                median, center, scale = self.statistics_[name]
                z = (data[name].fillna(median) - center) / scale
                values[name] = z.where(apply_final_gate(data, name), 0.0)
        return pd.DataFrame(values, index=data.index)

    def fit(self, training, y=None):
        data = self._numeric(training)
        if data.empty:
            raise ValueError("training partition cannot be empty")
        self.statistics_, self.ranks_, retained = {}, {}, []
        for name in self.columns:
            if semantic_flag(name):
                continue
            active = data.loc[apply_final_gate(data, name), name]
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
                raise ValueError("K selection requires a target keyed exactly to the training partition")
            target = y.to_numpy(dtype=float)
            if not np.isfinite(target).all() or self.classification and set(target) != {0.0, 1.0}:
                raise ValueError("training labels must be observed and both classes present for binary selection")
            if retained:
                scores = prior.f_classif if self.classification else prior.f_regression
                statistics = scores(self._apply(data, retained), target)[0]
                self.ranks_ = {name: float(score) if not np.isnan(score) else -np.inf
                               for name, score in zip(retained, statistics)}
                retained.sort(key=lambda name: -self.ranks_[name])
                retained = retained[:self.k]
        selected = set(retained)
        self.columns_out_ = tuple(c for c in self.columns if c in selected or semantic_flag(c))
        self.effective_k_ = len(retained)
        self.fit_ids_ = tuple(data.index)
        return self


def raw_matrix(task_rows, molecules, columns):
    arrays = []
    for row in task_rows:
        decoded = {}
        for role in prior.ROLE_NAMES:
            key = row[f"{role}_Key"]
            if key and key in molecules:
                decoded.update(expanded_role(role, molecules[key]["Canonical_SMILES"], molecules[key]["RDKit_JSON"], molecules[key]["Morgan128_Hex"],
                                             molecules[key]["Morgan512_Hex"], molecules[key]["MACCS166_Hex"]))
        arrays.append([decoded.get(c, prior.numeric(row.get(c))) for c in columns])
    return np.asarray(arrays, dtype=np.float64).reshape(len(task_rows), len(columns))


@lru_cache(maxsize=2500)
def expanded_role(role, smiles, des, fp128, fp512, mac):
    values = {f"{role}_RDKit_{c}": v for c, v in json.loads(des).items()}
    for mode, encoded in (("morgan128", fp128), ("morgan512", fp512), ("maccs166", mac)):
        values.update({f"{role}_{mode}_{i:03}": bit for i, bit in
                       enumerate(prior.unpack_bits(encoded, prior.FINGERPRINT_SIZE[mode]))})
    mol = prior.legacy.safe_mol_from_smiles(smiles)
    for mode, bits in R3_BITS.items():
        values.update({f"{role}_{mode}_{i:03}": bit for i, bit in
                       enumerate(prior.legacy.calc_morgan_fp(mol, radius=3, n_bits=bits))})
    return values


def write_matrices(rows, molecules, out):
    arrays, manifest = {}, {}
    for task in prior.TASKS:
        formals = [r for r in rows if r["Task"] == task and prior.flag(r["Formal_Admission"])]
        default_scene = "Pred-C" if task in prior.BASE_ENDPOINT else "Pred-A"
        pairs_b = [i for i, r in enumerate(formals) if r["Verified_Preknown_Baseline"] is not None]
        pairs_bde = [i for i, r in enumerate(formals) if r["BDE_Aux_kJ_mol"] is not None]
        arms, full = {}, {}
        for view, modes in VIEW_MODES.items():
            for scope in ("conditions_only", "molecular_only", "combined"):
                if scope == "molecular_only" and not modes:
                    continue
                columns = view_columns(task, view, scope, default_scene)
                arms[f"{default_scene}/{view}/{scope}"] = {"row_index": "all", "columns": columns}
                if task in prior.BASELINE_TASKS and scope != "molecular_only":
                    arms[f"Pred-B/{view}/{scope}"] = {
                        "row_index": "preknown_baseline", "columns": view_columns(task, view, scope, "Pred-B")}
                    arms[f"Paired_Pred_AB/{view}/{scope}"] = {"row_index": "preknown_baseline", "columns": columns}
                if scope == "combined":
                    arms[f"BDE_Without/{view}/{scope}"] = {"row_index": "vetted_BDE", "columns": columns}
                    arms[f"BDE_With/{view}/{scope}"] = {"row_index": "vetted_BDE",
                        "columns": view_columns(task, view, scope, default_scene, bde=True)}
        for arm in arms.values():
            full.update(dict.fromkeys(arm["columns"]))
        columns = tuple(full)
        arrays[task] = raw_matrix(formals, molecules, columns)
        manifest[task] = {"Record_ID": [r["Record_ID"] for r in formals], "Columns": columns, "Arms": arms,
                          "Row_Indexes": {"preknown_baseline": pairs_b, "vetted_BDE": pairs_bde},
                          "Shape": arrays[task].shape}
    with (out / "V6_Model_Matrices.npz").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    schema = {"Representation": "Compressed numeric per-task blocks. Each arm is an exact ordered row and column slice.",
              "Missing": "NaN is unapplied/unknown; role flags separate true absence from unknown presence/structure.",
              "Pred_B_Precondition": "Only a matched endpoint baseline actually known before prediction; conditional arm.",
              "Fit": "Unfitted features. FinalFoldFeatureSelection fits per training partition, including every inner fold.",
              "RDKit_Version": prior.rdBase.rdkitVersion, "Tasks": manifest}
    (out / "V6_Model_Matrix_Schema.json").write_text(json.dumps(schema, ensure_ascii=False),
                                                  encoding="utf-8")


def arm_frame(task, arm, archive, schema):
    """Open one numeric view without unpickling objects or resolving records by row order."""
    info = schema["Tasks"][task]
    spec = info["Arms"][arm]
    row_selection = (list(range(len(info["Record_ID"]))) if spec["row_index"] == "all"
                     else info["Row_Indexes"][spec["row_index"]])
    idx = {c: j for j, c in enumerate(info["Columns"])}
    matrix = archive[task][np.ix_(row_selection, [idx[c] for c in spec["columns"]])]
    return pd.DataFrame(matrix, columns=spec["columns"], index=[info["Record_ID"][i] for i in row_selection])


def coverage(rows, molecules):
    for task in prior.TASKS:
        formal = [r for r in rows if r["Task"] == task and prior.flag(r["Formal_Admission"])]
        counts = Counter()
        for r in formal:
            counts.update(name for name in ("Loading_wtPct", "Thickness_mm", "Heat_Flux_kW_m2",
                                            "Cure_Temp_C", "Verified_Preknown_Baseline", "BDE_Aux_kJ_mol")
                          if r[name] is not None)
            counts.update(name for name in ("Main_Key", "Co_Key", "Curing_Key") if r[name] in molecules)
            counts.update(name for name in ("Main_Absent", "Co_Absent", "Co_Presence_Unknown",
                                            "Curing_Structure_Unknown") if r[name])
            counts.update({"Preparation_Known": int(not r["Preparation_Unknown"] and not r["Preparation_Not_Applicable"]),
                           "Known_Shares": int(not r["FR_Share_Unknown"]),
                           "FR_Theory_Known": int(not r["FR_Element_Profile_Unknown"]),
                           "Historical_Loading": int("Historical_Extract_Preparation_Loading" in r["Evidence_Lineage_JSON"])})
        columns = ("Loading_wtPct", "Historical_Loading", "Thickness_mm", "Heat_Flux_kW_m2", "Cure_Temp_C",
                   "Preparation_Known", "Main_Key", "Co_Key", "Curing_Key", "Main_Absent", "Co_Absent",
                   "Co_Presence_Unknown", "Curing_Structure_Unknown", "Known_Shares", "FR_Theory_Known",
                   "Verified_Preknown_Baseline", "BDE_Aux_kJ_mol")
        yield {"Task": task, "Formal_Rows": len(formal), **{name: counts[name] for name in columns}}


def build(admission, membership, out):
    approved = prior.unique_index(prior.read(admission), "Record_ID", "Task")
    frozen_rows = prior.read(FROZEN)
    frozen = prior.unique_index(frozen_rows, "Record_ID")
    matches, lineage = history.reconcile(xlrd.open_workbook(str(history.WORKBOOK)), frozen_rows)
    excel_rows = prior.unique_index(lineage, "Record_ID")
    raw, historical_bde, identity = map(indexed, (DERIVED, HISTORICAL_BDE, IDENTITY))
    groups = {r: m["Group_B_ID"] for r, m in indexed(membership).items()}
    tasks = {(r, t) for r in frozen for t in prior.TASKS}
    if not (set(raw) == set(frozen) == set(identity) == set(groups) and len(raw) == 599 and set(approved) == tasks):
        raise ValueError("final AP13/source/membership or admission keys differ")
    if any(row["Group_B_ID"] != groups[r] for (r, _), row in approved.items()):
        raise ValueError("admission belongs to a different Group-B graph")
    if any(prior.flag(row["Formal_Admission"]) and not groups[r] for (r, _), row in approved.items()):
        raise ValueError("formal candidates must be linked to the final Group-B graph")
    contract, approved_shares, recipe_rows, blockers = (defaultdict(dict), defaultdict(dict),
                                                       defaultdict(list), defaultdict(set))
    for (r, field), x in prior.unique_index(prior.read(CONTRACT), "Record_ID", "Field_or_Concept").items():
        contract[r][field] = x
        if field == DOSE and x["Value_State"] == "Unknown_Complete_Mass_Basis":
            blockers[r].add(field)
    for x in prior.read(RECIPES):
        r = x["Record_ID"]
        recipe_rows[r].append(x)
        if x["State"] == "Basis_Unknown" or (x["State"] in {"Usable", "Candidate_Only"} and
                                            x["Denominator"] != "Full_Nonvolatile"):
            blockers[r].add("Loading_mass_basis")
    for x in prior.read(UNRESOLVED):
        if x["Field"] in {DOSE, CURE, PREP, "SMILES_main", "SMILES_co", "SMILES_Curing_Agent", "Loading_mass_basis"}:
            blockers[x["Record_ID"]].add(x["Field"])
    for x in prior.read(GOVERNANCE):
        r, field, state = x["Record_ID"], x["Field_or_Concept"], x["Data_Status"]
        if state in BLOCKED_STATUS:
            blockers[r].add(field)
        if state == "Actual_FR_Mass_Share" and field in ACTUAL_SHARE_FIELDS:
            value = x["Effective_Value_Or_Evidence"]
            field = ACTUAL_SHARE_FIELDS[field]
            if field in approved_shares[r] and approved_shares[r][field] != value:
                raise ValueError(f"{r}/{field}: contradictory approved shares")
            approved_shares[r][field] = value
    held = {x["Record_ID"] for x in prior.read(GOVERNANCE) if x["Data_Status"] == "Legacy_DDM_Derivation_Excluded"}
    if held != DDM_HOLD:
        raise ValueError("approved DDM exclusion is inconsistent")
    typed_recipes = {r: list(prior.accepted_components(r, x)) for r, x in recipe_rows.items()}
    rows, molecules = [], {}
    for (r, _), row in sorted(approved.items()):
        values, computed = build_row(row, raw[r], frozen[r], matches[r], identity[r], contract[r],
                                     typed_recipes.get(r, ()), blockers[r], approved_shares[r], historical_bde[r],
                                     groups, excel_rows[r]["Excel_Row"])
        rows.append(values)
        molecules.update({x["Molecule_Key"]: x for x in computed})
    prior.write(out / "V6_Task_Feature_Values.csv", rows)
    prior.write(out / "V6_Feature_Coverage.csv", list(coverage(rows, molecules)))
    write_matrices(rows, molecules, out)
    print(json.dumps({"feature_keys": len(rows), "structures": len(molecules),
                      "BDE_pairs": sum(x["BDE_Aux_kJ_mol"] is not None for x in rows),
                      "formal_keys": sum(prior.flag(x["Formal_Admission"]) for x in rows)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission", type=Path, default=RUN / "V6_Task_Admission_And_Exclusion.csv")
    parser.add_argument("--groups", type=Path, default=RUN / "Group_B_Final_Membership.csv")
    args = parser.parse_args()
    build(args.admission, args.groups, RUN)


if __name__ == "__main__":
    main()
