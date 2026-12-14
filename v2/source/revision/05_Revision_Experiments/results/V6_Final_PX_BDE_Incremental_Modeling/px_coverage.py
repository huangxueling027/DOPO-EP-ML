"""Build same-cohort P–X comparisons on the original nested Group-B splits."""
from collections import Counter
from pathlib import Path
import json

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = HERE.parents[3]
FROZEN = RESULTS / 'V6_Final_Frozen_Modeling_Data'
TASKS = ['PHRR', 'THR', 'TS_MPa', 'FS_MPa', 'Tg', 'Delta_PHRR', 'Delta_THR',
         'Char_yield', 'Delta_CY', 'LOI', 'UL94_V0', 'Delta_LOI']


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')


def write(name, frame):
    destination = HERE / name
    temporary = destination.with_suffix('.tmp')
    frame.to_csv(temporary, index=False, encoding='utf-8-sig', lineterminator='\n')
    temporary.replace(destination)


def is_yes(series):
    return series.str.casefold().isin({'yes', 'true', '1'})


def subset_statistics(subset, classification):
    values = subset['BDE_kJ_mol']
    labels = subset['Target']
    return {
        'Rows': len(subset), 'Groups': subset.Group_B_ID.nunique(), 'Structures': subset.Canonical_SMILES.nunique(),
        'BDE_Distinct': values.nunique(), 'BDE_Min': values.min() if len(subset) else None,
        'BDE_Max': values.max() if len(subset) else None, 'Target_Distinct': labels.nunique(),
        'Bond_Types_With_Within_Type_BDE_Variation': int(subset.groupby('Bond_Type').BDE_kJ_mol.nunique().gt(1).sum()),
        'Target_Min': labels.min() if len(subset) else None, 'Target_Max': labels.max() if len(subset) else None,
        'Positive': int(labels.eq(1).sum()) if classification else None,
        'Negative': int(labels.eq(0).sum()) if classification else None,
        'Pred_B_Eligible_Rows': int(is_yes(subset.Pred_B_Eligible).sum()),
        'Bond_Counts': json.dumps(dict(Counter(subset.Bond_Type)), sort_keys=True),
        'Origin_Counts': json.dumps(dict(Counter(subset.BDE_Source)), sort_keys=True),
    }


def support(train, held, classification):
    a, b = subset_statistics(train, classification), subset_statistics(held, classification)
    id_overlap = len(set(train.Record_ID) & set(held.Record_ID))
    group_overlap = len(set(train.Group_B_ID) & set(held.Group_B_ID))
    reasons = []
    if id_overlap or group_overlap:
        reasons.append('Member_Or_Group_Overlap')
    if a['Groups'] < 2 or a['Rows'] < 4:
        reasons.append('Training_Support_Insufficient')
    if not b['Groups'] or b['Rows'] < 2:
        reasons.append('Validation_Support_Insufficient')
    if a['BDE_Distinct'] < 2:
        reasons.append('No_Training_BDE_Variation')
    elif not a['Bond_Types_With_Within_Type_BDE_Variation']:
        reasons.append('No_Within_Bond_Type_Training_BDE_Variation')
    if a['Target_Distinct'] < 2:
        reasons.append('No_Training_Target_Variation')
    if classification and not all((a['Positive'], a['Negative'], b['Positive'], b['Negative'])):
        reasons.append('Class_Coverage_Insufficient')
    return {**{'Train_' + key: val for key, val in a.items()},
            **{'Validation_' + key: val for key, val in b.items()},
            'Record_Overlap': id_overlap, 'Group_Overlap': group_overlap,
            'Static_Support': not reasons, 'Decision': '|'.join(reasons) or 'Eligible'}


def build():
    provenance = read(HERE / 'PX02_Record_BDE_Mapping.csv')
    assert len(provenance) == provenance.Record_ID.nunique() == 599
    columns = ['Record_ID', 'BDE_ID', 'Canonical_SMILES', 'Bond_Type', 'Admission_Status',
               'BDE_Historical_Accepted_kJ_mol', 'Strict_DFT_Eligible', 'ML_Eligible', 'BDE_Eligible_ML_kJ_mol']
    admission = read(FROZEN / 'V6_Final_Task_Eligibility.csv').query('Formal_Admission == "Yes"')
    folds = read(FROZEN / 'V6_Final_Fold_Membership.csv').query('Analysis_Set == "Primary_Group_B_Final"')
    tests = folds.query('Split_Role == "outer_test"')[['Task', 'Record_ID', 'Group_B_ID', 'Outer_Fold']]
    keys = admission[['Task', 'Record_ID', 'Group_B_ID', 'Target_Usable', 'Pred_B_Eligible']].merge(
        tests, on=['Task', 'Record_ID', 'Group_B_ID'], validate='one_to_one',
    ).merge(provenance[columns], on='Record_ID', validate='many_to_one').rename(columns={'Target_Usable': 'Target'})
    assert len(keys) == len(admission) == len(tests) == 4186
    keys['Target'] = pd.to_numeric(keys.Target, errors='raise')
    direct = keys.BDE_Historical_Accepted_kJ_mol.ne('')
    ml = is_yes(keys.ML_Eligible)
    assert not (direct & ml).any()
    assert keys.BDE_Eligible_ML_kJ_mol.ne('').eq(ml).all()
    hypothetical_bde = keys.BDE_Historical_Accepted_kJ_mol.where(direct, keys.BDE_Eligible_ML_kJ_mol)
    keys['BDE_kJ_mol'] = pd.to_numeric(hypothetical_bde, errors='coerce')
    legal = keys.loc[direct | ml]
    assert np.isfinite(legal.BDE_kJ_mol).all() and legal.BDE_kJ_mol.gt(0).all()
    allowed_types = {'P-C', 'P-N', 'P-O', 'P-S', 'P-H'}
    assert set(legal.Bond_Type).issubset(allowed_types) and legal.Canonical_SMILES.ne('').all()
    keys['BDE_Source'] = np.select([direct, ml], ['DFT_Historical_Accepted', 'ML_Predicted'], default='Unavailable')
    keys['Prediction_Scenario'] = np.where(keys.Task.str.startswith('Delta_'), 'Pred-C', 'Pred-A')
    masks = {
        'AB_DFT_PX': direct,
        'Diagnostic_DFT_PC_PN': direct & keys.Bond_Type.isin({'P-C', 'P-N'}),
        'C_DFT_PLUS_ML_PX': (direct | ml) if ml.any() else pd.Series(False, index=keys.index),
    }
    coverages, receipts, memberships = [], [], []
    for task in TASKS:
        original = keys[keys.Task.eq(task)]
        originals = folds[folds.Task.eq(task)]
        classification = task == 'UL94_V0'
        if classification:
            assert set(original.Target) == {0, 1}
        row = {
            'Task': task, 'Formal_Rows': len(original), 'Formal_Group_B': original.Group_B_ID.nunique(),
            'DFT_Historical_Accepted_Rows': int(direct[original.index].sum()),
            'DFT_Strict_Verified_Rows': int(is_yes(original.Strict_DFT_Eligible).sum()),
            'ML_Eligible_Rows': int(ml[original.index].sum()),
            'Admission_Status_Counts': json.dumps(dict(Counter(original.Admission_Status)), sort_keys=True),
            'Prediction_Scenario': original.Prediction_Scenario.iloc[0],
            'Formal_Pred_B_Eligible_Stratum_Rows': int(is_yes(original.Pred_B_Eligible).sum()),
            'Common_Arm_Measured_Baseline': 'No',
        }
        for cohort, mask in masks.items():
            shared = original.loc[mask[original.index]]
            assert shared.Record_ID.is_unique
            if cohort != 'Diagnostic_DFT_PC_PN' and len(shared):
                memberships.append(shared.assign(Cohort=cohort))
            local = shared.set_index('Record_ID', drop=False)
            checks = []
            for (outer, inner), block in originals.groupby(['Outer_Fold', 'Inner_Fold'], sort=True):
                train_role, val_role = ('inner_train', 'inner_validation') if inner else ('outer_train', 'outer_test')
                assert set(block.Split_Role) == {train_role, val_role}
                assert not block.Record_ID.duplicated().any()
                assert block.Record_ID.map(original.set_index('Record_ID').Group_B_ID).eq(block.Group_B_ID).all()
                train = block.loc[block.Split_Role.eq(train_role), 'Record_ID']
                valid = block.loc[block.Split_Role.eq(val_role), 'Record_ID']
                checked = support(local.loc[train[train.isin(local.index)]], local.loc[valid[valid.isin(local.index)]], classification)
                checks.append(checked)
                receipts.append({'Task': task, 'Cohort': cohort, 'Outer_Fold': outer, 'Inner_Fold': inner, **checked})
            assert len(checks) == 30
            prefix = {'AB_DFT_PX': 'AB', 'Diagnostic_DFT_PC_PN': 'PC_PN', 'C_DFT_PLUS_ML_PX': 'C'}[cohort]
            row.update({prefix + '_' + name: val for name, val in subset_statistics(shared, classification).items()})
            row[prefix + '_All_Folds_Supported'] = all(check['Static_Support'] for check in checks)
            row[prefix + '_Unsupported_Folds'] = sum(not check['Static_Support'] for check in checks)
            row[prefix + '_Failure_Reasons'] = '|'.join(sorted({reason for check in checks if not check['Static_Support']
                                                              for reason in check['Decision'].split('|')}))
        row['DFT_Historical_Accepted_Groups'] = row['AB_Groups']
        row['DFT_Compatible_AB_Rows'] = row['AB_Rows']
        coverages.append(row)
    assert memberships
    write('PX04_Cohort_Membership.csv', pd.concat(memberships, ignore_index=True))
    write('PX04_Fold_Feasibility.csv', pd.DataFrame(receipts))
    write('PX04_Task_Paired_Coverage.csv', pd.DataFrame(coverages))


if __name__ == '__main__':
    build()
