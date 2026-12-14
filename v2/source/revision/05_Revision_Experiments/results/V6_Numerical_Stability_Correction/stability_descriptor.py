"""Applicability of single-component Hall-Kier shape descriptors.

RDKit's ConnectivityDescriptors.cpp uses total heavy atoms and a global
Hall-Kier correction alongside within-component paths. Combining these on a
fragmented representation does not describe the shape of one connected
molecule. Phi uses Kappa1 and Kappa2, so it shares the same applicability.
This is a feature contract, applied only to the named shape family. Other
topology descriptors, fingerprints, and formulation features keep their
existing definitions and role masks.
"""

import numpy as np
import pandas as pd
from rdkit import Chem


ROLE_NAMES = ("Main", "Co", "Curing")
SHAPE_DESCRIPTORS = ("Kappa1", "Kappa2", "Kappa3", "Phi")
FEATURE_ROLES = {f"{role}_RDKit_{name}": role
                 for role in ROLE_NAMES for name in SHAPE_DESCRIPTORS}
FRAGMENTED_REASON = "Not_Applicable_Disconnected_Hall_Kier_Shape"


def rule_rows():
    notes = [
        dict(Feature=feature,Role=role,Reason=FRAGMENTED_REASON,
             Rule="Connected present role: retain. Disconnected present role: not applicable; fold preparation gates the NaN. Absent/unknown role: preserve original role state.",
             Evidence="https://github.com/rdkit/rdkit/blob/master/Code/GraphMol/Descriptors/ConnectivityDescriptors.cpp")
        for feature,role in FEATURE_ROLES.items()
    ]
    notes.append(dict(Feature="Other topology descriptors, fingerprints and role masks",
                      Role="All",Reason="Preserve_Prior_Contract",
                      Rule="Kier path-count shape family has a defined connected-graph use here; no blanket unavailability inference for BertzCT, BalabanJ or other indices.",
                      Evidence="https://onlinelibrary.wiley.com/doi/10.1002/9780470125793.ch9"))
    return notes


def load_applicability(frozen, chemistry):
    """Resolve effective feature keys to fragment counts for formal rows."""
    columns = ["Task", "Record_ID", "Formal_Admission"]
    columns.extend(f"{role}_{field}" for role in ROLE_NAMES
                   for field in ("Present", "Absent", "Structure_Unknown", "Key"))
    rows = pd.read_csv(frozen / "V6_Final_Task_Feature_Values.csv", usecols=columns,
                       encoding="utf-8-sig", keep_default_na=False)
    rows = rows.loc[rows["Formal_Admission"].eq("Yes")].copy()
    if rows.duplicated(["Task", "Record_ID"]).any():
        raise ValueError("Duplicate formal role identity in frozen feature values")
    catalog = chemistry.structure_options()
    counts_by_key = {}
    for role in ROLE_NAMES:
        present = rows[f"{role}_Present"].eq(1)
        absent = rows[f"{role}_Absent"].eq(1)
        unknown = rows[f"{role}_Structure_Unknown"].eq(1)
        keys = rows[f"{role}_Key"]
        encoded = present & ~unknown
        if (present & absent).any() or not keys.ne("").equals(encoded):
            raise ValueError(f"Inconsistent frozen actual-role feature key for {role}")
        for key in set(keys.loc[encoded]).difference(counts_by_key):
            if key not in catalog:
                raise ValueError(f"Frozen role structure key has no canonical source: {key}")
            molecule = Chem.MolFromSmiles(catalog[key])
            if molecule is None or not molecule.GetNumAtoms():
                raise ValueError(f"Frozen role structure does not resolve to an atom graph: {key}")
            counts_by_key[key] = len(Chem.GetMolFrags(molecule))
        rows[role] = keys.map(counts_by_key).astype(float).where(encoded)
        rows.loc[absent, role] = 0.
    return {task: {role: group.set_index("Record_ID")[role] for role in ROLE_NAMES}
            for task, group in rows.groupby("Task", sort=False)}


def applicable_triggers(frame, applicability):
    """Yield only stored observed cells at which the applicability changes."""
    for feature, role in FEATURE_ROLES.items():
        if feature not in frame or role not in applicability:
            continue
        counts = applicability[role]
        if not frame.index.isin(counts.index).all():
            raise ValueError(f"Unmapped record role(s) for {feature}")
        affected = counts.reindex(frame.index).gt(1) & frame[feature].notna()
        if affected.any():
            yield feature, role, frame.index[affected], counts


def mask_frame(frame, applicability):
    """Copy affected views only and leave inapplicable shape cells missing."""
    triggers = list(applicable_triggers(frame, applicability))
    if not triggers:
        return frame
    corrected = frame.copy()
    for feature, _, ids, _ in triggers:
        corrected.loc[ids, feature] = np.nan
    return corrected


def contract_rows(frames, applicability, task):
    """Emit one auditable decision per affected task, record and descriptor."""
    by_key = {}
    for view, frame in sorted(frames.items()):
        for feature, role, ids, counts in applicable_triggers(frame, applicability):
            for record_id in ids:
                raw_value = float(frame.at[record_id, feature])
                key = record_id, feature
                row = by_key.setdefault(key, dict(
                    Task=task, Record_ID=record_id, Role=role, Feature=feature,
                    Raw_Value=raw_value, Transformed_Value=None, Reason=FRAGMENTED_REASON,
                    Fragment_Count=int(counts.at[record_id]), Views=[]
                ))
                if row["Raw_Value"] != raw_value:
                    raise ValueError(f"Shape descriptor differs between frozen views at {task}/{key}")
                row["Views"].append(view)
    return [dict(row, Views=";".join(row["Views"])) for _, row in sorted(by_key.items())]
