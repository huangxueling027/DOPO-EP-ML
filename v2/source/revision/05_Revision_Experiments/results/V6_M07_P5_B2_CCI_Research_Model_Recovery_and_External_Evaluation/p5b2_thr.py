"""Native CCI component contracts and raw feature reconstruction for THR."""
from copy import copy
from math import nan
import sys

import pandas as pd

from p5b2_common import MI
from p5b2_raw import CONE_OPERANDS, PREP_OPERANDS, jf, raw

sys.path.insert(0, str(MI))
import mi_stage


MI_FIELDS = ("MI_Cone_Flux_Per_Thickness", "MI_Theory_FR_P_N_S_B_Si_Total")
DONOR_IDS = ("B_Ridge", "B_Ridge_Material", "B_RF", "B_ExtraTrees", "B_GBDT")
RESIN_CLASSES = frozenset({"DGEBA", "TGDDM", "DOPO_Derived_Epoxy"})
MATERIAL_FIELDS = {
    "MI_Matrix_Resin_Class": "resin_class",
    "MI_Curing_Mass_Per_100_Resin": "curing_mass_per_100_resin",
    "MI_Cure_Isothermal_Dwell_h": "cure_isothermal_dwell_h",
}


def recipes(data, mi_freeze, focus_freeze):
    """Keep native estimator parameters and the original five-donor order."""
    if data is not None and data.task != "THR":
        raise ValueError("The THR menu requires the THR coordinate")
    mi = mi_freeze["Tasks"]["THR"]
    stable_specs = mi["Recipes"]
    focus = focus_freeze["Tasks"]["THR"]["Menu"]["Base"]
    if ([(s["ID"], s["Path"]) for s in stable_specs] != [("I006", "Fallback"), ("I072", "R3")]
            or stable_specs[1]["Alpha"] != 8.0
            or any(tuple(mi["Features"][s["Path"]]) != MI_FIELDS for s in stable_specs)
            or tuple(s["ID"] for s in focus) != DONOR_IDS):
        raise ValueError("THR recipe or MI03 arm B feature order differs from the frozen CCI contract")

    anchor, known = [
        dict(ID=s["ID"], Kind="Stable", Bank=bank, Spec=dict(s, Mode="mask_support"),
             MI_Arm="B", MI_Features=list(mi["Features"][s["Path"]]))
        for s, bank in zip(stable_specs, ("Anchor", "Known"), strict=True)
    ]
    donors = [
        dict(ID=s["ID"], Kind="Focused", Bank="Donor", Branch="Base", Spec=s)
        for s in focus
    ]
    return [anchor, *donors, known]


def stable_case(data, recipe, train):
    """Join MI03-P1 arm B columns through the original training-only encoder."""
    path = recipe["Spec"]["Path"]
    if recipe["MI_Arm"] != "B" or tuple(recipe["MI_Features"]) != MI_FIELDS:
        raise ValueError("THR stable component requires its frozen MI03 arm B schema")
    old = data.case
    fit = data.stable.ancestor.scope_ids(recipe["Spec"], old.baseline, train)
    derived, vocab = mi_stage.encode(data.material, fit, recipe["MI_Features"], "B")
    case = copy(old)
    case.extras = dict(old.extras)
    case.extras[path] = old.extras[path].join(derived)
    return case, vocab


def raw_extras(recipe, payload, core, extra, material=None):
    """Derive only native MI03 B quantities from validated physical operands."""
    if recipe["MI_Arm"] != "B" or tuple(recipe["MI_Features"]) != MI_FIELDS:
        raise ValueError("THR stable component requires its frozen MI03 arm B schema")
    operands = raw.raw_frame("THR", "Pred-A", payload, PREP_OPERANDS + CONE_OPERANDS).iloc[0].to_dict()
    operands["Task"] = "THR"
    flux = jf.condition_operand(operands, "Heat_Flux_kW_m2")
    thickness = jf.condition_operand(operands, "Thickness_mm")
    element_values = [jf.finite(operands[f"FR_Theoretical_{element}_wtPct"]) for element in jf.ELEMENTS]
    qualified = jf.known_zero(operands, "FR_Element_Profile_Unknown") and all(
        value is not None and value >= 0 for value in element_values
    )
    result = extra.copy()
    result["J2_" + MI_FIELDS[0]] = flux / thickness if flux is not None and thickness is not None else nan
    result["J2_" + MI_FIELDS[1]] = sum(element_values) if qualified else nan
    return result


def material_from_frozen(row):
    """Expose only declared material facts from a frozen MI02-P1 row."""
    result = {}
    for column, field in MATERIAL_FIELDS.items():
        value = row[column]
        if pd.notna(value):
            result[field] = str(value) if field == "resin_class" else float(value)
    return result


def focused_material_raw(spec, payload, material, categories, stats):
    """Encode signed material declarations in the selected model's actual vocabulary."""
    material = {} if material is None else material
    raw.fields(material, set(), set(MATERIAL_FIELDS.values()), "explicit THR material information")
    resin = material.get("resin_class")
    if resin is not None and (not isinstance(resin, str) or resin not in RESIN_CLASSES | {"Other"}):
        raise ValueError("Unsupported resin class declaration")
    values = {
        "J2_Focus_" + column: raw.number(material.get(field), field, 0.0, allow_none=True)
        for column, field in MATERIAL_FIELDS.items()
        if field != "resin_class"
    }
    if not spec["Material"]:
        if stats or categories:
            raise ValueError("The selected THR Focused recipe has no material features")
        return pd.DataFrame(index=[0])
    if payload["material_role"] != "Neat":
        raise ValueError("The THR Focused Base component requires a Neat formulation")
    if list(categories) != sorted(set(categories)) or not set(categories) <= RESIN_CLASSES:
        raise ValueError("Invalid fitted THR resin vocabulary")
    values.update({f"Foc_Resin_{c}": float(resin == c) if resin in categories else nan for c in categories})
    if set(stats) - values.keys():
        raise ValueError("Unmapped THR Focused material field")
    return pd.DataFrame({column: [values[column]] for column in stats}, index=[0], dtype=float)
