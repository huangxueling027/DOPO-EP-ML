"""V5 molecular representations with a validated V6 input and train-fold boundary."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import json
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors
from sklearn.feature_selection import f_classif, f_regression

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[3]
sys.path.append(str(ROOT))
from common import pipeline_core as legacy

RESULTS = RUN.parent
AP13 = RESULTS / "AP13_M03_EF"
P0 = RESULTS / "M03_CD_20261126T222630305606_UTC8" / "M03-CD"
TASKS = ("LOI", "PHRR", "THR", "UL94_V0", "Tg", "TS_MPa", "Char_yield", "FS_MPa",
         "Delta_LOI", "Delta_PHRR", "Delta_THR", "Delta_CY")
BASE_ENDPOINT = {"Delta_LOI": "LOI", "Delta_PHRR": "PHRR", "Delta_THR": "THR", "Delta_CY": "Char_yield"}
BASELINE_TASKS = {"LOI", "PHRR", "THR", "Tg", "TS_MPa", "Char_yield", "FS_MPa"}
ROLE_NAMES = ("Main", "Co", "Curing")
PREP_CATEGORIES = {
    "DOPO-based (additive)": "additive",
    "DOPO-based (reactive)": "reactive",
    "DOPO-based (Co-curing)": "co_curing",
    "DOPO-based (Additive + Secondary Crosslinking)": "secondary_crosslink",
}
CURING_CLASSES = {"ddm": "aromatic_diamine", "methpa": "anhydride", "dds": "aromatic_diamine"}
CO_COMPONENTS = {"Co_FR","FR_Co","Synergist"}
FORMULA_COMPONENTS = {"Resin","FR","Curing","Curing_Agent","Accelerator"} | CO_COMPONENTS
ELEMENTS = ("P", "N", "S", "B", "Si")
ATOMIC_WEIGHTS = {element: Chem.GetPeriodicTable().GetAtomicWeight(element) for element in ELEMENTS}
ELEMENT_RATIOS = tuple(f"FR_Theoretical_{element}_over_P_{basis}"
                       for element in ELEMENTS[1:] for basis in ("Mass","Atomic"))
DESCRIPTOR_KEYS = ("MolWt", "TPSA", "LogP", "HBD", "HBA", "RotBonds", "RingCount", "AromaticRings",
                   "HeavyAtomCount", "FractionCSP3")
VIEW_MODES = {
    "formulation_only": (),
    "descriptors": ("rdkit",),
    "compact": ("rdkit", "morgan128"),
    "full": ("rdkit", "morgan512"),
    "maccs": ("maccs166",),
    "maccs_descriptors": ("rdkit", "maccs166"),
    "ap13_low_dim": ("reduced_rdkit",),
}
FINGERPRINT_SIZE = {"morgan128": 128, "morgan512": 512, "maccs166": 166}
STRUCTURE_FIELDS = {"Main": "Actual_Main_SMILES", "Co": "Actual_Co_SMILES", "Curing": "SMILES_Curing_Agent"}
ROLE_FLAGS = tuple(f"{role}_{state}" for role in ROLE_NAMES
                   for state in ("Present", "Absent", "Presence_Unknown", "Structure_Unknown"))
PREP_FLAGS = (*[f"Preparation_{k}" for k in PREP_CATEGORIES.values()], "Preparation_Unknown")
CURING_FLAGS = ("Curing_Class_AromaticDiamine", "Curing_Class_Anhydride", "Curing_Identity_Unknown")
AVAILABLE = {"Evidence_Valid", "Usable", "Verified", "True_Zero", "Verified_FR_Total_Mass_Fraction",
             "Historical_Traceable", "Source_Confirmed", "Historical_Supported"}
PRESENCE_PRESENT = {"Positive_Role_From_Recorded_Formulation", "Source_Role_With_Encoded_Structure",
                    "Actual_Role_Structure_Unknown"}
CONES = {"PHRR", "THR"}
FIELD_CONDITIONS = {"LOI": ("Thickness_mm",), "UL94_V0": ("Thickness_mm",),
                    "PHRR": ("Thickness_mm", "Heat_Flux_kW_m2"), "THR": ("Thickness_mm", "Heat_Flux_kW_m2")}
OUTPUT_NAMES = {"V6_Task_Feature_Values.csv", "V6_Molecular_Features.csv", "V6_Feature_Dictionary.csv",
                "V6_Feature_Coverage.csv", "V6_Feature_Schema.json"}

def numeric(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if np.isfinite(number) else None

def percentage(value):
    """Parse recorded percentages without treating fraction strings as percent."""
    if not isinstance(value, str) or not value.strip().endswith("%"):
        return None
    number = numeric(value.strip()[:-1])
    return number if number is not None and 0 <= number <= 100 else None

def flag(value):
    return value is True or str(value).lower() in {"1", "yes", "true"}

def known_dose(row):
    value = numeric(row.get("Loading_Value"))
    if value is None or not 0 <= value <= 100:
        return None
    status = str(row.get("Loading_State","")).lower()
    # The ledger must provide a numeric value and an affirmative evidence state.
    no = ("unknown", "conflict", "nominal", "withheld", "missing", "unverified", "unsupported")
    if not status or any(marker in status for marker in no):
        return None
    # A zero value without positive role/absence proof cannot certify a neat formulation.
    if value == 0 and "zero" not in status and str(row.get("Role","")).lower() not in {"neat", "neat_ep", "neat ep"}:
        return None
    return value

def canonical_encoded(smiles):
    if not smiles or "*" in smiles:
        return ""
    molecule = legacy.safe_mol_from_smiles(smiles)
    return Chem.MolToSmiles(molecule, isomericSmiles=True) if molecule is not None else ""

def identity_name(value):
    clean = " ".join(value.casefold().replace("′", "'").split())
    return {"4,4'-diaminodiphenylmethane":"ddm", "4,4-diaminodiphenylmethane":"ddm",
            "methyltetrahydrophthalic anhydride":"methpa"}.get(clean,clean)

def chemistry_key(smiles):
    return sha256(smiles.encode("utf-8")).hexdigest() if smiles else ""

def pack_bits(array):
    return np.packbits(np.asarray(array, dtype=np.uint8), bitorder="big").tobytes().hex()

def unpack_bits(encoded, count):
    return np.unpackbits(np.frombuffer(bytes.fromhex(encoded), dtype=np.uint8), bitorder="big")[:count].astype(float)

@lru_cache(maxsize=1800)
def computed_chemistry(smiles):
    """Use V5 RDKit scalar/bit helpers, with no sample-distribution inputs."""
    molecule = legacy.safe_mol_from_smiles(smiles)
    if molecule is None:
        raise ValueError("a canonical input no longer parses")
    vals = legacy.calc_basic_descriptors(molecule)
    out = {k: numeric(vals[k]) for k in DESCRIPTOR_KEYS}
    return {"Molecule_Key": chemistry_key(smiles), "Canonical_SMILES": smiles,
            "RDKit_JSON": json.dumps(out, sort_keys=True, allow_nan=False),
            "Morgan128_Hex": pack_bits(legacy.calc_morgan_fp(molecule, radius=2, n_bits=128)),
            "Morgan512_Hex": pack_bits(legacy.calc_morgan_fp(molecule, radius=2, n_bits=512)),
            "MACCS166_Hex": pack_bits(legacy.calc_maccs_fp(molecule))}

def mapped_contract(contract, field):
    cell = contract.get(field, {})
    return cell.get("Effective_Value", "") if (
        cell.get("Pred_A_Feature_Policy") == "Allow_If_Known_Before_Prediction"
        and cell.get("Evidence_IDs_Or_Audit")
    ) else ""

def accepted_components(record, recipes):
    for row in recipes:
        if (row["Record_ID"] == record and row["State"] in {"Usable", "Existing_Verified"}
            and row["Grade"] == "E1"):
            yield row["Evidence_ID"], json.loads(row["Components_JSON"]), row["Full_Recipe"]=="Yes"

def role_input(row, identity, contract, components, dose):
    """Return independent presence, identity and composition provenance."""
    role = str(row.get("Role","")).strip().lower().replace("_", " ")
    neat = dose == 0 and role in {"neat", "neat ep", "neat control", "confirmed neat"}
    modified = role == "modified" and (flag(row.get("Actual_Role_Confirmed")) or dose is not None and dose>0)
    flags = {}
    chemicals = {}
    lineage = {}
    co_evidence=set()
    for _eid,parts,complete in components:
        if not complete or not parts:
            continue
        typed=[(p.get("Role"),numeric(p.get("Mass"))) for p in parts]
        if not all(kind in FORMULA_COMPONENTS and mass is not None and mass>=0 for kind,mass in typed):
            continue
        if any(kind in CO_COMPONENTS and mass>0 for kind,mass in typed):
            co_evidence.add("Present")
        elif sum(kind=="FR" and mass>0 for kind,mass in typed)==1:
            co_evidence.add("Absent")
    for role_name in ("Main", "Co"):
        state = identity.get(f"Actual_{role_name}_State", "")
        structure_col = STRUCTURE_FIELDS[role_name]
        effective = mapped_contract(contract, structure_col)
        candidate = effective or identity.get(structure_col, "")
        supplied = row.get(f"{role_name}_Presence","")
        if neat:
            presence = "Absent"
        elif state in PRESENCE_PRESENT and (modified or effective or state.startswith("Source_Role")):
            presence = "Present"
        elif role_name=="Co" and modified and len(co_evidence)==1:
            presence=next(iter(co_evidence))
        else:
            presence = "Unknown"
        if supplied in {"Present", "Absent", "Unknown"} and row.get(f"{role_name}_Presence_Evidence_ID"):
            if neat and supplied == "Present":
                raise ValueError("a verified neat record cannot have a positive FR slot")
            if supplied != "Unknown":
                if presence != "Unknown" and supplied != presence:
                    raise ValueError("source role status conflicts with certified presence")
                presence = supplied
        chemicals[role_name] = canonical_encoded(candidate) if presence == "Present" else ""
        flags[role_name] = presence
        lineage[role_name] = "AP13_effective" if effective else "P0_actual_identity_with_dose" if presence=="Present" else presence
    effective_curing = mapped_contract(contract, "SMILES_Curing_Agent")
    names = {identity_name(x["Name"]) for _, parts,_ in components for x in parts
             if x.get("Role") in {"Curing", "Curing_Agent"} and numeric(x.get("Mass")) is not None
             and numeric(x.get("Mass")) > 0}
    name = identity_name(identity.get("Curing_Name", ""))
    state = identity.get("Curing_Structure_State","")
    same_curing = bool(name and names == {name})
    approved_identity = bool(name and (not names or names == {name}) and (effective_curing or same_curing or
                                        state == "MeTHPA_Isomer_Unknown"))
    if approved_identity:
        flags["Curing"] = "Present"
        chemicals["Curing"] = canonical_encoded(effective_curing or (
            identity.get("Curing_SMILES_Effective", "") if same_curing and state=="Encoded_Structure" else ""))
    else:
        flags["Curing"] = "Unknown"
        chemicals["Curing"] = ""
    lineage["Curing"] = "AP13_effective" if effective_curing and approved_identity else (
        "E1_recipe_curing" if same_curing else "P0_MeTHPA_correction" if approved_identity else "Unresolved")
    if state == "MeTHPA_Isomer_Unknown" and not effective_curing:
        chemicals["Curing"] = ""
    if row.get("Curing_Presence") == "Absent" and row.get("Material_Evidence_IDs"):
        if approved_identity:
            raise ValueError("curing absence contradicts positive source evidence")
        flags["Curing"]="Absent"
        lineage["Curing"]="Source_Verified_Absent"
    return flags, chemicals, CURING_CLASSES.get(name) if approved_identity else None, approved_identity, lineage

@lru_cache(maxsize=1600)
def element_fractions(smiles):
    """Mass fractions for an intact covalent encoded component, with no purity assumptions."""
    if not smiles or "." in smiles:
        return None
    molecule = legacy.safe_mol_from_smiles(smiles)
    if molecule is None:
        return None
    mol = Chem.AddHs(molecule)
    weights = Counter()
    for atom in mol.GetAtoms():
        weights[atom.GetSymbol()] += atom.GetMass()
    total = sum(weights.values())
    if total <= 0:
        return None
    return {element: weights[element] / total for element in ELEMENTS}

def fr_contributions(flags, chemicals, dose, identity):
    """Use verified dose and shares for ideal FR contributions. Unknown inputs stay absent."""
    if dose == 0 and flags["Main"] == flags["Co"] == "Absent":
        return {element: 0.0 for element in ELEMENTS}
    if dose is None or dose <= 0 or "Unknown" in (flags["Main"],flags["Co"]):
        return None
    roles = [role for role in ("Main","Co") if flags[role]=="Present"]
    if not roles:
        return None
    masses = {role: percentage(identity.get(f"Nominal_{role}_Share", "")) for role in roles}
    # No implicit allocation when two positive components lack coherent shares.
    if any(v is None or v <= 0 for v in masses.values()) or abs(sum(masses.values()) - 100) > 0.02:
        return None
    proportions = {role: element_fractions(chemicals[role]) for role in roles}
    if any(row is None for row in proportions.values()):
        return None
    return {e: sum(dose*masses[role]/100*proportions[role][e] for role in roles) for e in ELEMENTS}

def reported_composition(row):
    values = {}
    for e in ELEMENTS:
        name = f"Reported_Planned_{e}_wtPct"
        v = numeric(row.get(name))
        state = row.get(f"{name}_State", "")
        values[name] = v if state in {"Explicit_PreExperiment_Composition", "Verified_Declared_Mass_Balance"} and v is not None and 0 <= v <= 100 else None
    return values

def baseline_for_task(row, groups=None):
    t = row["Task"]
    status = row.get("Baseline_Group_Compatibility", row.get("Pair_Group_Compatibility",""))
    v = numeric(row.get("Baseline_Value"))
    matched = row.get("Baseline_Record_ID",row.get("Matched_Baseline_Record_ID",""))
    approved = status in {"Same_Group","Same_Group_B","Protected_Same_Group"} or (
        flag(row.get("Pred_B_Conditional")) and bool(row.get("Baseline_Evidence_IDs")))
    if groups is not None:
        approved = (approved and bool(groups.get(row["Record_ID"])) and
                    groups.get(row["Record_ID"]) == groups.get(matched))
    if not matched or matched == row["Record_ID"] or not approved:
        return None
    return v if t in BASELINE_TASKS else None

def bond_type_applicable(smiles, bond_type):
    molecule = legacy.safe_mol_from_smiles(smiles)
    return bool(molecule and any(
       {"P", bond_type[-1]} == {bond.GetBeginAtom().GetSymbol(), bond.GetEndAtom().GetSymbol()}
       for bond in molecule.GetBonds()))

def assess_bde(v5, smiles, main_state, contract):
    if main_state != "Present" or not smiles:
        return None,"Inapplicable_Main_Absent_Or_Unknown"
    if not v5:
        return None,"No_Historical_BDE_Row"
    status = v5.get("FR_main_BDE_source", "")
    if status == "predicted_by_BDE.py":
        return None,"Historical_Prediction_Not_Frozen_For_V6"
    original = numeric(v5.get("FR_main_BDE_KJ/mol"))
    bond_type = v5.get("BDE_Type","")
    if original is None or original <= 0:
        return None,"Missing_Source_Value"
    if (canonical_encoded(v5.get("SMILES_main","")) != smiles or bond_type not in {"P_C","P_N"}
        or not bond_type_applicable(smiles,bond_type)):
        return None,"Structure_Or_Bond_Type_Mismatch"
    # The legacy measured_or_original flag alone supplies no method and bond locator.
    vetted = contract.get("FR_main_BDE_KJ/mol", {})
    has_bde_proof = (vetted.get("Value_State") == "Evidence_Valid"
                     and vetted.get("Evidence_IDs_Or_Audit")
                     and vetted.get("Verified_Task_Applicability") == "PreExperiment_Matched_P_C_Or_P_N"
                     and numeric(vetted.get("Effective_Value")) == original)
    if not has_bde_proof:
        return None,"Historical_Bond_Locator_Method_Or_Vetting_Missing"
    return original,"Approved_Structure_And_Bond"

def assemble_raw_row(row, identity, contract, recipes, v5, groups=None):
    r,t = row["Record_ID"],row["Task"]
    dose = known_dose(row)
    states, chemicals, curing_class, curing_known, lineage = role_input(row,identity,contract,recipes,dose)
    thickness = numeric(row.get("Thickness_mm"))
    flux = numeric(row.get("Heat_Flux_kW_m2"))
    endpoint = BASE_ENDPOINT.get(t,t)
    if flag(row.get("Formal_Admission")) and endpoint in CONES and not (thickness is not None and thickness>0 and flux is not None and flux>0):
        raise ValueError(f"{r}/{t}: formally admitted cone record lacks positive source conditions")
    prep = row.get("Preparation_Value","") or mapped_contract(contract,"Preparation_Method")
    prep_name = PREP_CATEGORIES.get(legacy.normalize_preparation_method(prep)) if (
        prep and (row.get("Preparation_State") in AVAILABLE or prep == mapped_contract(contract,"Preparation_Method"))
    ) else None
    cure_temp = numeric(mapped_contract(contract,"Cure_Temp_Max"))
    theoretical = fr_contributions(states,chemicals,dose,identity)
    ratios_defined = theoretical is not None and theoretical["P"]>0
    bde,bde_state = assess_bde(v5,chemicals["Main"],states["Main"],contract)
    values = {
        "Record_ID":r,"Task":t,"Formal_Admission":row["Formal_Admission"],
        "Loading_wtPct":dose,"Loading_Unknown":int(dose is None),
        "Thickness_mm":thickness if thickness is not None and thickness>0 and "Thickness_mm" in FIELD_CONDITIONS.get(endpoint,()) else None,
        "Heat_Flux_kW_m2":flux if flux is not None and flux>0 and endpoint in CONES else None,
        "Cure_Temp_C":cure_temp,"Cure_Temp_Unknown":int(cure_temp is None),
        "Verified_Preknown_Baseline":baseline_for_task(row,groups),
        "BDE_Aux_kJ_mol":bde,"BDE_Aux_Status":bde_state,
        "Evidence_Lineage_JSON":json.dumps(lineage,sort_keys=True),
        **{f"Preparation_{k}":int(prep_name==k) for k in PREP_CATEGORIES.values()},
        "Preparation_Unknown":int(prep_name is None),
        "Curing_Class_AromaticDiamine":int(curing_class=="aromatic_diamine"),
        "Curing_Class_Anhydride":int(curing_class=="anhydride"),
        "Curing_Identity_Unknown":int(not curing_known),
        "FR_Element_Profile_Unknown":int(theoretical is None),
        **{f"FR_Theoretical_{e}_wtPct":theoretical[e] if theoretical is not None else None for e in ELEMENTS},
        **{f"FR_Theoretical_{e}_over_P_{basis}":(
             theoretical[e]/theoretical["P"] if basis=="Mass" else
             (theoretical[e]/ATOMIC_WEIGHTS[e])/(theoretical["P"]/ATOMIC_WEIGHTS["P"])
           ) if ratios_defined else None for e in ELEMENTS[1:] for basis in ("Mass","Atomic")},
        **reported_composition(row),
    }
    values.update({f"{f}_Unknown":int(values[f] is None) for f in ("Thickness_mm","Heat_Flux_kW_m2")})
    values.update({f"{f}_Unknown":int(values[f] is None) for f in reported_composition(row)})
    for role,smiles in chemicals.items():
        state=states[role]
        for name in ("Present","Absent","Presence_Unknown"):
            values[f"{role}_{name}"]=int(state==("Unknown" if name=="Presence_Unknown" else name))
        values[f"{role}_Structure_Unknown"]=int(state=="Present" and not smiles)
        values[f"{role}_Key"]=chemistry_key(smiles)
    return values,[computed_chemistry(smiles) for smiles in chemicals.values() if smiles]

def role_columns(view):
    modes = VIEW_MODES[view]
    cols = []
    for role in ROLE_NAMES:
        for mode in modes:
            if mode == "rdkit":
                cols.extend(f"{role}_RDKit_{x}" for x in DESCRIPTOR_KEYS)
            elif mode == "reduced_rdkit":
                reduced = ("MolWt","TPSA") if role=="Curing" else ("MolWt","TPSA","AromaticRings")
                cols.extend(f"{role}_RDKit_{x}" for x in reduced)
            else:
                cols.extend(f"{role}_{mode}_{i:03d}" for i in range(FINGERPRINT_SIZE[mode]))
    return tuple(cols)

def condition_columns(task, view, scope):
    endpoint = BASE_ENDPOINT.get(task,task)
    columns = ["Loading_wtPct","Loading_Unknown", *PREP_FLAGS, *CURING_FLAGS]
    for name in FIELD_CONDITIONS.get(endpoint, ()):
        columns += [name,f"{name}_Unknown"]
    if view != "ap13_low_dim":
        columns += ["Cure_Temp_C","Cure_Temp_Unknown"]
        if scope != "conditions_only":
            columns += ["FR_Element_Profile_Unknown",*[f"FR_Theoretical_{element}_wtPct" for element in ELEMENTS],*ELEMENT_RATIOS]
        for element in ELEMENTS:
            c=f"Reported_Planned_{element}_wtPct"
            columns += [c,f"{c}_Unknown"]
    return tuple(columns)

def feature_columns(task, view, scope="combined", scene="Pred-A", with_bde=False):
    if task not in TASKS or view not in VIEW_MODES:
        raise ValueError("Unknown task or representation")
    if scene not in {"Pred-A","Pred-B","Pred-C"}:
        raise ValueError("Unknown prediction scene")
    if (scene=="Pred-C") != (task in BASE_ENDPOINT):
        raise ValueError("Pred-C is the matched Delta scene")
    if scene=="Pred-B" and (task not in BASELINE_TASKS or scope=="molecular_only"):
        raise ValueError("Baseline prediction requires a matched continuous absolute task and condition features")
    if with_bde and scope!="combined":
        raise ValueError("BDE sensitivity uses the paired combined design")
    if scope=="conditions_only":
        cols = (*condition_columns(task,view,scope),*(f for f in ROLE_FLAGS if not f.endswith("_Structure_Unknown")))
    elif scope=="molecular_only":
        if not VIEW_MODES[view]:
            raise ValueError("Molecular-only view requires a molecular representation")
        cols = (*ROLE_FLAGS,*role_columns(view))
    elif scope=="combined":
        cols = (*condition_columns(task,view,scope),*ROLE_FLAGS,*role_columns(view))
    else:
        raise ValueError("Unknown information-source scope")
    if scene=="Pred-B":
        cols += ("Verified_Preknown_Baseline",)
    if with_bde:
        cols += ("BDE_Aux_kJ_mol",)
    return cols

def feature_frame(task, task_rows, molecular_rows, view, scope="combined", scene="Pred-A", *, with_bde=False,
                  baseline_known_before_prediction=False):
    """Materialize only named columns, for a predetermined task and comparison cohort."""
    names = feature_columns(task,view,scope,scene,with_bde)
    chem = molecular_rows if isinstance(molecular_rows,dict) else unique_index(molecular_rows,"Molecule_Key")
    records = {}
    for row in task_rows:
        if row["Task"] != task:
            raise ValueError("a feature frame cannot mix endpoints")
        r = row["Record_ID"]
        if r in records:
            raise ValueError(f"duplicate feature record {r}")
        if scene=="Pred-B" and (not baseline_known_before_prediction or numeric(row["Verified_Preknown_Baseline"]) is None):
            raise ValueError(f"{r}: Pred-B requires a verified same-group baseline available before prediction")
        if with_bde and numeric(row["BDE_Aux_kJ_mol"]) is None:
            raise ValueError(f"{r}: BDE paired sensitivity requires vetted applicable BDE for both arms")
        structured = {}
        for role in ROLE_NAMES:
            if not any(x.startswith(f"{role}_") and "_RDKit_" in x for x in names) and not any(
                x.startswith(f"{role}_{mode}_") for mode in FINGERPRINT_SIZE for x in names):
                continue
            cell = chem.get(row[f"{role}_Key"],{})
            if cell:
                structured.update({f"{role}_RDKit_{k}":v for k,v in json.loads(cell["RDKit_JSON"]).items()})
                for mode,key in (("morgan128","Morgan128_Hex"),("morgan512","Morgan512_Hex"),("maccs166","MACCS166_Hex")):
                    if mode in VIEW_MODES[view]:
                        structured.update({f"{role}_{mode}_{i:03d}":value for i,value in
                                           enumerate(unpack_bits(cell[key],FINGERPRINT_SIZE[mode]))})
        records[r] = [numeric(structured.get(c, row.get(c))) for c in names]
    values = list(records.values())
    return pd.DataFrame(values, index=list(records), columns=names, dtype=float)

def semantic_flag(name):
    return name in (*ROLE_FLAGS,*PREP_FLAGS,*CURING_FLAGS) or name.endswith("_Unknown")

def apply_gate(frame, name):
    if name in ELEMENT_RATIOS:
        return frame["FR_Element_Profile_Unknown"].eq(0) & frame["FR_Theoretical_P_wtPct"].gt(0)
    if name.startswith("FR_Theoretical_"):
        # Ideal FR elements are defined for known composition (including proven zero FR).
        return frame["FR_Element_Profile_Unknown"].eq(0)
    for role in ROLE_NAMES:
        if name.startswith(tuple(f"{role}_{p}_" for p in ("RDKit",*FINGERPRINT_SIZE))):
            return frame[f"{role}_Present"].eq(1)
    return pd.Series(True,index=frame.index)

class FoldFeatureSelection:
    """Fit numeric preparation and optional supervised K on one authorized training index."""
    def __init__(self, columns, k=None, classification=False, variance_threshold=1e-12):
        self.columns = tuple(columns)
        self.k = k
        self.classification = classification
        self.variance_threshold = float(variance_threshold)
        if k is not None and (isinstance(k,bool) or int(k)!=k or k<1):
            raise ValueError("K is a positive rankable feature cap")
        if not np.isfinite(self.variance_threshold) or self.variance_threshold < 0:
            raise ValueError("invalid variance threshold")

    def _numeric(self, frame):
        if tuple(frame.columns) != self.columns or not frame.index.is_unique:
            raise ValueError("expected unique identities and exact predeclared feature schema")
        x = frame.astype(float)
        if np.isinf(x.to_numpy()).any():
            raise ValueError("infinite feature values are invalid")
        return x

    def _apply(self, data, columns):
        values = {}
        for name in columns:
            if semantic_flag(name):
                values[name] = data[name].fillna(0)
            else:
                median,center,scale = self.statistics_[name]
                z = (data[name].fillna(median)-center)/scale
                values[name] = z.where(apply_gate(data,name), 0.0)
        return pd.DataFrame(values,index=data.index)

    def fit(self, training, y=None):
        """Never fit on a held-out partition or transform before fit."""
        data = self._numeric(training)
        if data.empty:
            raise ValueError("training partition cannot be empty")
        self.statistics_ = {}
        retained = []
        for c in self.columns:
            if semantic_flag(c):
                continue
            active = data.loc[apply_gate(data,c),c]
            observed = active.dropna()
            if observed.empty:
                continue
            median = float(observed.median())
            filled = active.fillna(median)
            scale = float(np.sqrt(filled.var(ddof=0)))
            if scale*scale>self.variance_threshold:
                self.statistics_[c]=(median,float(filled.mean()),scale)
                retained.append(c)
        self.ranks_ = {}
        if self.k is not None:
            if y is None or not isinstance(y,pd.Series) or not y.index.equals(data.index):
                raise ValueError("K selection requires a target keyed exactly to the training partition")
            target = y.to_numpy(dtype=float)
            if not np.isfinite(target).all():
                raise ValueError("training labels must be observed and finite")
            if self.classification and set(target) != {0.,1.}:
                raise ValueError("binary classification selection requires both observed classes")
            if retained:
                fit = self._apply(data,retained)
                scores = (f_classif if self.classification else f_regression)(fit,target)[0]
                self.ranks_={c:float(score) if not np.isnan(score) else -np.inf for c,score in zip(retained,scores)}
                retained=sorted(retained,key=lambda n:(-self.ranks_[n],self.columns.index(n)))[:self.k]
        self.columns_out_ = tuple(c for c in self.columns if c in retained or semantic_flag(c))
        self.effective_k_ = len(retained)
        self.fit_ids_ = tuple(data.index)
        return self

    def transform(self, other):
        if not hasattr(self,"columns_out_"):
            raise ValueError("preprocessing has not been fit on a training partition")
        return self._apply(self._numeric(other),self.columns_out_)

def make_fold_inputs(raw, train_ids, validation_ids, groups=None):
    """Select the exact declared partitions, checking identity and group isolation."""
    train,validation = list(train_ids),list(validation_ids)
    if (not train or not validation or not raw.index.is_unique or len(set(train))!=len(train)
        or len(set(validation))!=len(validation) or set(train)&set(validation)):
        raise ValueError("dishonest or incomplete fold partition")
    if not set(train+validation)<=set(raw.index):
        raise ValueError("fold requests identities outside the admitted feature cohort")
    if groups is not None:
        a,b = {groups[x] for x in train},{groups[x] for x in validation}
        if not (a and b) or "" in a|b or a&b:
            raise ValueError("fold crosses an identity group or has an unassigned member")
    return raw.loc[train],raw.loc[validation]

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def write(path,rows):
    if not rows:
        raise ValueError(f"empty artifact {path}")
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def unique_index(rows,*names):
    out={}
    for r in rows:
        fields=tuple(r[n] for n in names)
        key=fields[0] if len(fields)==1 else fields
        if key in out:
            raise ValueError(f"duplicate key {key}")
        out[key]=r
    return out

def dictionary():
    by_field=defaultdict(set)
    for t in TASKS:
        scene="Pred-C" if t in BASE_ENDPOINT else "Pred-A"
        for view in VIEW_MODES:
            for scope in ("conditions_only","molecular_only","combined"):
                if not VIEW_MODES[view] and scope=="molecular_only":
                    continue
                for name in feature_columns(t,view,scope,scene):
                    by_field[name].add(scope)
    fields=[]
    for n,scopes in sorted(by_field.items()):
        if n.startswith(("FR_Theoretical_","Reported_Planned_")):
            origin="Verified element dose and actual shares with RDKit atomic masses, or explicit declared planned composition; kept distinct"
        elif any(n.startswith(f"{role}_") and not semantic_flag(n) for role in ROLE_NAMES):
            origin="V5 common/pipeline_core.py scalar and bit helpers on audited pre-test chemistry"
        else:
            origin="V6 task effective-value/condition admission and audited material roles; AP13 proof where available"
        fields.append({"Feature":n,"Scopes":"|".join(sorted(scopes)),"Provenance":origin,
                       "Fit_Rule":"Fixed categorical/missing indicator" if semantic_flag(n) else "Training-only median/variance/scale and K; retain role gate"})
    fields.extend([{"Feature":"Verified_Preknown_Baseline","Scopes":"Pred-B combined matched paired cohort only",
                    "Provenance":"Separate observed baseline of verified same-group pair, must be available before prediction",
                    "Fit_Rule":"Training-only fit; never part of Pred-A or Delta main arm"},
                   {"Feature":"BDE_Aux_kJ_mol","Scopes":"Combined BDE comparison only, main without BDE",
                    "Provenance":"Requires proven bond location/type, source method, structure match and exact legacy kJ/mol match",
                    "Fit_Rule":"No BDE-predicted V5 completion recycled; same rows/outer-and-inner folds in both arms"}])
    return fields

def build(run):
    approved=unique_index(read(run/"V6_Task_Admission_And_Exclusion.csv"),"Record_ID","Task")
    historical=unique_index(read(ROOT/"data"/"DOPO_EP_new_with_BDE.csv"),"Record_ID")
    identities=unique_index(read(P0/"canonical_identity.csv"),"Record_ID")
    contract=defaultdict(dict)
    for (r,f),value in unique_index(read(AP13/"P1_Effective_Value_Contract.csv"),"Record_ID","Field_or_Concept").items():
        contract[r][f]=value
    ingredients=defaultdict(list)
    for row in read(AP13/"Formulation_Evidence_Registry.csv"):
        ingredients[row["Record_ID"]].append(row)
    if set(approved)!={(r,t) for r in identities for t in TASKS} or not set(identities)==set(historical) or len(identities)!=599:
        raise ValueError("feature artifact keys differ from the historical scope")
    groups={}
    for (r,_),row in approved.items():
        g=row["Group_B_ID"]
        if r in groups and groups[r]!=g:
            raise ValueError("actual group graph is inconsistent across tasks")
        groups[r]=g
    cache={}
    task_rows=[]
    for (r,t),row in approved.items():
        scalar, molecules = assemble_raw_row(row,identities[r],contract[r],
            list(accepted_components(r,ingredients.get(r,[]))),historical[r],groups)
        for x in molecules:
            cache[x["Molecule_Key"]]=x
        task_rows.append(scalar)
    write(run/"V6_Task_Feature_Values.csv",task_rows)
    write(run/"V6_Molecular_Features.csv",[cache[k] for k in sorted(cache)])
    write(run/"V6_Feature_Dictionary.csv",dictionary())
    tally=[]
    for task in TASKS:
        all_rows=[r for r in task_rows if r["Task"]==task]
        yes=[r for r in all_rows if flag(r["Formal_Admission"])]
        for label, rows in (("All_Evidence_States",all_rows),("Proposed_Formal",yes)):
            tally.append({"Task":task,"Cohort":label,"Rows":len(rows),
                          "Dose_Known":sum(not r["Loading_Unknown"] for r in rows),
                          "Main_Structure":sum(bool(r["Main_Key"]) for r in rows),
                          "Co_Structure":sum(bool(r["Co_Key"]) for r in rows),
                          "Curing_Structure":sum(bool(r["Curing_Key"]) for r in rows),
                          "Curing_Verified_Class":sum(r["Curing_Class_AromaticDiamine"] or r["Curing_Class_Anhydride"] for r in rows),
                          "Known_Co_Absent":sum(r["Co_Absent"] for r in rows),
                          "Co_Presence_Unknown":sum(r["Co_Presence_Unknown"] for r in rows),
                          "Condition_Thickness":sum(r["Thickness_mm"] is not None for r in rows),
                          "Condition_Heat_Flux":sum(r["Heat_Flux_kW_m2"] is not None for r in rows),
                          "Preparation_Known":sum(not r["Preparation_Unknown"] for r in rows),
                          "Cure_Temperature":sum(not r["Cure_Temp_Unknown"] for r in rows),
                          "Ideal_FR_Element_Profile":sum(not r["FR_Element_Profile_Unknown"] for r in rows),
                          "Any_Declared_Planned_Element":sum(any(r[f"Reported_Planned_{e}_wtPct"] is not None for e in ELEMENTS) for r in rows),
                          "Eligible_For_Pred_B_If_Preknown":sum(r["Verified_Preknown_Baseline"] is not None for r in rows),
                          "Approved_BDE_Pair_Member":sum(r["BDE_Aux_kJ_mol"] is not None for r in rows)})
    write(run/"V6_Feature_Coverage.csv",tally)
    schema={"RDKit_Version":rdBase.rdkitVersion,"Physical_Representation":"Frozen canonical role structure with no post-result target fields",
            "Role_Flags":ROLE_FLAGS,"View_Modes":VIEW_MODES,"Primary_Proposed_Views":["compact","descriptors","maccs_descriptors"],
            "Primary_Without_BDE":True,
            "Auxiliary_Exact_AP13_Comparator":str((AP13/"M03_E_Feature_Views.csv").relative_to(ROOT)).replace(chr(92),"/"),
            "BDE_Archive_Status_Counts":dict(Counter(x["BDE_Aux_Status"] for x in task_rows if x["Task"]=="LOI")),
            "Model_Families":{"Regression":["Ridge","RF","ExtraTrees","GBDT","XGB","LGBM","SVR","SoftVote"],
                              "Classification":["Logistic","RF","ExtraTrees","GBDT","XGB","LGBM","SVC","SoftVote"]},
            "Field_Lists":{t:{v:{scope:feature_columns(t,v,scope,"Pred-C" if t in BASE_ENDPOINT else "Pred-A")
                               for scope in ("conditions_only","molecular_only","combined")
                               if VIEW_MODES[v] or scope!="molecular_only"} for v in VIEW_MODES} for t in TASKS}}
    with (run/"V6_Feature_Schema.json").open("w",encoding="utf-8",newline="\n") as f:
        json.dump(schema,f,ensure_ascii=False,indent=2)
    print(json.dumps({"task_keys":len(task_rows),"canonical_structures":len(cache),
                      "formal_rows":sum(x["Formal_Admission"]=="Yes" for x in task_rows),"coverage_rows":len(tally)}))

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,default=RUN)
    args=cli.parse_args()
    if args.run.resolve()!=RUN:
        raise ValueError("outputs are confined to the authorized run")
    build(args.run)

if __name__=="__main__":
    main()


