"""Versioned historical BDE admission using the DOPO corresponding P–X site."""

from collections import Counter
from functools import lru_cache
import csv
import json
import math
from pathlib import Path

from rdkit import Chem


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
S2 = HERE.with_name('V6_Final_BDE_and_S2_Optimization')
TECH = HERE.with_name('V6_Final_Technical_Closure_and_BDE_Recovery')
VERSION = 'BDE_Historical_PX_Accepted_Contract_v2'
ENDPOINT = 'Corresponding_DOPO_P_X_Bond'
CORE = Chem.MolFromSmarts('[P;R]1(=[O;!R])[O;R][c]2[c][c][c][c][c]2-[c]2[c][c][c][c][c]21')
ACTUAL_TYPES = {'P-C', 'P-N', 'P-O', 'P-S', 'P-H'}
DTA_ID = '104'
DTA_VALUE = 259.2


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def write(name, rows):
    assert rows
    path = HERE / name
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def keyed(rows, field):
    result = {row[field]: row for row in rows}
    assert len(result) == len(rows)
    return result


def positive_number(value):
    if not value:
        return None
    result = float(value)
    return result if math.isfinite(result) and result > 0 else None


@lru_cache(maxsize=None)
def counterpart_bonds(smiles, kind):
    """Find single external edges on the core P and compare marked graphs."""
    if not smiles or kind not in ACTUAL_TYPES:
        return (), ()
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return (), ()
    if kind == 'P-H':
        molecule = Chem.AddHs(molecule)
    matches = molecule.GetSubstructMatches(CORE, uniquify=False)
    centers = sorted({match[0] for match in matches})
    edges = set()
    for match in matches:
        center = molecule.GetAtomWithIdx(match[0])
        for bond in center.GetBonds():
            other = bond.GetOtherAtom(center)
            if (other.GetIdx() not in match and not bond.IsInRing()
                and bond.GetBondType() == Chem.BondType.SINGLE and other.GetSymbol() == kind[-1]):
                edges.add((center.GetIdx(), other.GetIdx(), bond.GetIdx()))
    records = []
    for phosphorus, attached, bond in sorted(edges):
        marked = Chem.Mol(molecule)
        for atom in marked.GetAtoms():
            atom.SetAtomMapNum(0)
        marked.GetAtomWithIdx(phosphorus).SetAtomMapNum(1)
        marked.GetAtomWithIdx(attached).SetAtomMapNum(2)
        records.append((phosphorus, attached, bond, Chem.MolToSmiles(marked, isomericSmiles=True)))
    return tuple(centers), tuple(records)


def consistency(raw, legacy_identity):
    rows = []
    for source in raw:
        ident = source['ID']
        kind = source['Bond_Type_norm']
        legacy = legacy_identity[ident]
        smiles = source['Canonical_SMILES']
        assert smiles == legacy['Canonical_SMILES'] and kind == legacy['Normalized_Bond_Type']
        centers, candidates = counterpart_bonds(smiles, kind)
        archival_edges = set(json.loads(legacy['Graph_Candidate_Bonds']))
        site_edges = {row[2] for row in candidates}
        unique = len({row[3] for row in candidates})
        label = source['Target_Bond_Label_clean']
        reason = source['Classification_Reason']
        if not centers or not candidates or not label.startswith('DOPO_' + kind) or not site_edges <= archival_edges:
            state = 'Unresolved_Bond_Definition'
            basis = 'No complete counterpart and historical target-type concordance'
        elif unique != 1:
            state = 'Unresolved_Bond_Definition'
            basis = 'Multiple inequivalent external sites in the marked canonical molecular graph'
        elif kind in {'P-C', 'P-N'} and site_edges != archival_edges:
            state = 'Unresolved_Bond_Definition'
            basis = 'Historical selected bonds include another P–X edge without original atom-level specificity'
        else:
            state = 'Historical_Counterpart_Consistent'
            basis = ('One corresponding site under user definition' if len(candidates) == 1
                     else 'All external candidates equivalent in whole-graph isomeric mapped SMILES')
            if archival_edges != site_edges:
                basis += '; historical off-model bond inventory is generic, not a selected PC/PN target list'
        rows.append(dict(
            BDE_ID=ident, Original_SMILES=source['Smiles'], Canonical_SMILES=smiles, Bond_Type=kind,
            Original_Bond_Type=source['Bond_Type'], Target_Bond_Label=source['Target_Bond_Label'],
            Target_Bond_Label_clean=label, Target_Bond_Subtype=source['Target_Bond_Subtype'],
            Target_X_atom_class=source['Target_X_atom_class'], Target_Bond_Count=source['Target_Bond_Count'],
            Potential_PX_Bond_Count=source['Potential_PX_Bond_Count'], Classification_Reason=reason,
            Historical_Model_Use=source['Model_Use'], Historic_DFT_kJ_mol=source['BDE(kJ/mol)'],
            Endpoint=ENDPOINT, Core_P_Count=len(centers), Corresponding_Bonds_Count=len(candidates),
            Corresponding_Bond_Equivalence_Classes=unique, Historical_Graph_Bonds_JSON=json.dumps(sorted(archival_edges)),
            Corresponding_Graph_Bonds_JSON=json.dumps([[p, x, bond] for p, x, bond, _ in candidates]),
            Counterpart_Concordance=state, Counterpart_Basis=basis,
            Strict_DFT_Eligible='No', Strict_Source_Boundary=legacy['Locator_Status'],
            Coordinate_Basis='Zero-based canonical RDKit graph; explicit H added only for P-H; original DFT indices unavailable',
            Evidence='07_BDE/data/BDE.csv:ID | TECH BDE02_Molecule_Bond_Identity_Registry.csv:BDE_ID | latest user §3',
        ))
    return rows


def disposition(row, site, prediction, old_dta):
    """Use only source, structure and material identity for the numerical gate."""
    source = row['Historical_Source_Label']
    original_value = positive_number(row['Original_Value'])
    archive_value = positive_number(site['Historic_DFT_kJ_mol']) if site else None
    matches = row['Actual_Main_Structure_Match'] == 'Yes'
    dta_applies = bool(old_dta and site and site['BDE_ID'] == DTA_ID and site['Counterpart_Concordance'] == 'Historical_Counterpart_Consistent'
                       and matches and archive_value == DTA_VALUE and source == 'measured_or_original')
    if row['Actual_Main_Role'] == 'Absent' or row['Frozen_Status'] in {'ActualRole_BDE_Not_Applicable', 'Actual_Neat_Zero'}:
        status, reason = 'Not_Applicable', 'No actual main FR in frozen role contract or role excluded for BDE'
    elif source == 'missing':
        status, reason = 'Missing', 'No archived numerical BDE result'
    elif not matches:
        status = 'Structure_Mismatch' if row['Canonical_SMILES'] else 'Unresolved_Bond_Definition'
        reason = 'Archived main identity does not match the frozen actual positive-main structure'
    elif source == 'predicted_by_BDE.py':
        status, reason = 'ML_Predicted', 'Archived model and structure available; exact counterpart atom request and immutable row generation/feature contract are unavailable'
    elif not site:
        status, reason = 'Structure_Mismatch', 'No exact canonical structure and bond-type match to history DFT table; numerical reassignment held'
    elif site['Counterpart_Concordance'] != 'Historical_Counterpart_Consistent':
        status, reason = 'Unresolved_Bond_Definition', site['Counterpart_Basis']
    elif original_value != archive_value and not dta_applies:
        status, reason = 'Unresolved_Bond_Definition', 'Historical raw numerical conflict without authorized resolution'
    elif archive_value is None:
        status, reason = 'Missing', 'No positive finite native kJ/mol value'
    else:
        status = 'DFT_Historical_Accepted'
        reason = ('DTA-1 user value adjudication and exact external P–C counterpart' if dta_applies else
                  'User accepted exact archival kJ/mol value plus confirmed counterpart topology and frozen actual main')
    value = archive_value if status == 'DFT_Historical_Accepted' else None
    model_kind = prediction['Archived_Prediction_Bond_Type']
    structure_ok = bool(row['Canonical_SMILES'] and prediction['Archived_Prediction_Canonical_SMILES'] == row['Canonical_SMILES'])
    ml_centers, ml_candidates = counterpart_bonds(row['Canonical_SMILES'], model_kind) if source == 'predicted_by_BDE.py' else ((), ())
    return dict(
        Record_ID=row['Record_ID'], BDE_ID=site['BDE_ID'] if site else '', Canonical_SMILES=row['Canonical_SMILES'],
        Bond_Type=site['Bond_Type'] if site else row['Bond_Type'], Admission_Status=status,
        BDE_Historical_Accepted_kJ_mol=value, Strict_DFT_Eligible='No', ML_Eligible='No',
        BDE_Eligible_ML_kJ_mol=None, Endpoint=ENDPOINT, Feature_Version=VERSION,
        Admission_Basis=reason, Actual_Main_Role=row['Actual_Main_Role'], Actual_Main_Structure_Match=row['Actual_Main_Structure_Match'],
        Group_B_ID=row['Group_B_ID'], Historical_Archive_Source=source,
        Historical_Original_kJ_mol=original_value, DFT_Table_kJ_mol=archive_value,
        Historical_Final_kJ_mol=row['Historical_Final_kJ_mol'], Raw_Source_Unit='kJ/mol' if original_value else '',
        Historical_Original_kcal_mol=row['Original_kcal_mol'], kJ_minus_kcal_x4p184=row['kJ_minus_kcal_x4p184'],
        Historical_Unit_Roundtrip=row['Historical_Unit_Roundtrip'],
        Prior_DFT_Structural_Screen=row['Direct_Structural_Value_Match'], Prior_ML_Structural_Screen=row['Prediction_Structural_Screen'],
        Historical_P_H_Only_Status=row['BDE_Admission_Status'], Historical_Strict_Status=row['Frozen_Status'],
        Historical_Target_Bond_Label=site['Target_Bond_Label'] if site else '',
        Historical_Target_Bond_Subtype=site['Target_Bond_Subtype'] if site else '',
        Historical_Target_X_Atom_Class=site['Target_X_atom_class'] if site else '',
        Current_Endpoint_Graph_Bonds_JSON=site['Corresponding_Graph_Bonds_JSON'] if site else '',
        Current_Endpoint_Equivalence_Classes=site['Corresponding_Bond_Equivalence_Classes'] if site else '',
        Historical_ML_Final_kJ_mol=row['Historical_Predicted_Value'], Archived_Prediction_Canonical_SMILES=prediction['Archived_Prediction_Canonical_SMILES'],
        Archived_Prediction_Bond_Type=model_kind, Archived_Prediction_Structure_Match='Yes' if structure_ok else 'No',
        Archived_Prediction_Core_P_Count=len(ml_centers), Archived_Prediction_Counterpart_Count=len(ml_candidates),
        Archived_Prediction_Counterpart_Classes=len({entry[3] for entry in ml_candidates}),
        Archived_Prediction_Model=prediction['Archived_Model_Name'], Archived_Prediction_Model_Task=prediction['Archived_Model_Task'],
        Archived_Prediction_K=prediction['Archived_K'], Archived_Prediction_Target_Mode=prediction['Archived_Target_Mode'],
        Archived_Ensemble_SD_kJ_mol=prediction['Archived_Ensemble_SD_kJ_mol'],
        Archived_Prediction_Seen_Exact_Structure_Type=prediction['Archive_Prediction_Structure_Bond_Type_In_BDE_Train_Data'],
        DTA1_Applied='Yes' if dta_applies else 'No', Evidence=row['Evidence'],
    )


def main():
    raw = read(ROOT / '07_BDE/data/BDE.csv')
    assert Counter(r['Bond_Type_norm'] for r in raw) == {'P-C':229,'P-N':10,'P-O':2,'P-S':1,'P-H':1}
    old = read(S2 / 'BDE02_Record_BDE_Mapping.csv')
    assert len(old) == 599 and len(keyed(old,'Record_ID')) == 599
    assert sum(r['Direct_Structural_Value_Match']=='Yes' for r in old) == 326
    assert sum(r['Prediction_Structural_Screen']=='Yes' for r in old) == 83
    archived_identity = keyed(read(TECH / 'BDE02_Molecule_Bond_Identity_Registry.csv'), 'BDE_ID')
    model_predictions = keyed(read(TECH / 'BDE04_Direct_vs_Predicted_Registry.csv'), 'Record_ID')
    old_dta = keyed(read(S2 / 'BDE02_DTA1_Value_Resolution.csv'), 'Record_ID')
    bonds = consistency(raw, archived_identity)
    by_id = keyed(bonds,'BDE_ID')
    mapping = []
    for row in old:
        ident, record = row['Standalone_BDE_ID'], row['Record_ID']
        site = by_id.get(ident)
        if site:
            assert site['Canonical_SMILES'] == row['Historical_Canonical_SMILES'] and site['Bond_Type'] == row['Bond_Type']
        mapping.append(disposition(row,site,model_predictions[record],old_dta.get(record)))
    write('PX02_Record_BDE_Mapping.csv', mapping)
    write('PX01_Bond_Position_Consistency.csv', bonds)
    unresolved = [row for row in mapping if row['Admission_Status'] != 'DFT_Historical_Accepted']
    write('PX02_Unresolved_BDE_Registry.csv', unresolved)
    dta = []
    for row in mapping:
        if row['Record_ID'] not in old_dta:
            continue
        prior = old_dta[row['Record_ID']]
        dta.append({**prior, 'Current_Derived_Feature_Version':VERSION, 'New_PX_Endpoint':ENDPOINT,
                    'Current_PX_Accepted_kJ_mol':row['BDE_Historical_Accepted_kJ_mol'],
                    'Current_PX_Admission_Status':row['Admission_Status'],
                    'Current_PX_Admission_Basis':row['Admission_Basis']})
    assert len(dta) == 6 and all(row['Current_PX_Accepted_kJ_mol'] == DTA_VALUE for row in dta)
    write('PX02_DTA1_Resolution.csv', dta)
    print('Admitted BDE histories:', Counter(r['Bond_Type'] for r in mapping if r['BDE_Historical_Accepted_kJ_mol'] is not None))
    print('Record disposition:', Counter(r['Admission_Status'] for r in mapping))


if __name__ == '__main__':
    main()
