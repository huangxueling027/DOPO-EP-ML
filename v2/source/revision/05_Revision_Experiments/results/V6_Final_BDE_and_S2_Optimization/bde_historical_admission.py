"""Build the separate historical BDE acceptance layer and frozen split receipts."""

import hashlib
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
PRIOR = OUT.parent / 'V6_Final_Technical_Closure_and_BDE_Recovery'
FROZEN = OUT.parent / 'V6_Final_Frozen_Modeling_Data'
IDENTITY = PRIOR / 'BDE02_Molecule_Bond_Identity_Registry.csv'
HISTORICAL = PRIOR / 'BDE03_Record_BDE_Mapping.csv'
ARCHIVE = PRIOR / 'BDE04_Direct_vs_Predicted_Registry.csv'
SOURCE = ROOT / '07_BDE/data/BDE.csv'
ELIGIBILITY = FROZEN / 'V6_Final_Task_Eligibility.csv'
FOLDS = FROZEN / 'V6_Final_Fold_Membership.csv'
KEYS = FROZEN / 'V6_Final_Task_Feature_Values.csv'
UNIT = 'kJ/mol'
ORDER = ['PHRR', 'THR', 'TS_MPa', 'FS_MPa', 'Tg', 'Delta_PHRR', 'Delta_THR',
         'Char_yield', 'Delta_CY', 'LOI', 'UL94_V0', 'Delta_LOI']


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')


def write_csv(data, name):
    pd.DataFrame(data).to_csv(OUT / name, encoding='utf-8-sig', index=False)


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def load():
    hashes = read(PRIOR / 'Technical_BDE_Artifacts_SHA256.csv').set_index('Path').SHA256
    for path in (IDENTITY, HISTORICAL, ARCHIVE, SOURCE, ELIGIBILITY, FOLDS, KEYS):
        assert hashes[path.relative_to(ROOT).as_posix()] == sha256(path), path
    raw = read(SOURCE)[['ID', 'Canonical_SMILES', 'Bond_Type_norm', 'BDE(kJ/mol)']].rename(columns={
        'ID': 'BDE_ID', 'Canonical_SMILES': 'Raw_Canonical_SMILES', 'Bond_Type_norm': 'Raw_Bond_Type',
        'BDE(kJ/mol)': 'Original_DFT_kJ_mol',
    })
    identity = read(IDENTITY).merge(raw, on='BDE_ID', validate='one_to_one')
    assert len(identity) == 243
    assert identity.Canonical_SMILES.eq(identity.Raw_Canonical_SMILES).all()
    assert identity.Normalized_Bond_Type.eq(identity.Raw_Bond_Type).all()
    mapping = read(HISTORICAL)
    keys = read(KEYS).query('Task == "LOI"').set_index('Record_ID')
    assert len(mapping) == mapping.Record_ID.nunique() == len(keys) == 599
    assert mapping.set_index('Record_ID').Frozen_Main_Key.eq(keys.Main_Key.reindex(mapping.Record_ID)).all()
    formal = read(ELIGIBILITY).query('Formal_Admission == "Yes"')
    folds = read(FOLDS).query('Analysis_Set == "Primary_Group_B_Final"')
    assert len(formal) == 4186 and not formal.duplicated(['Record_ID', 'Task']).any()
    return identity, mapping, formal, folds, read(ARCHIVE)


def bond_semantics(identity):
    expected = {'P-C': 229, 'P-N': 10, 'P-O': 2, 'P-S': 1, 'P-H': 1}
    assert identity.Normalized_Bond_Type.value_counts().to_dict() == expected
    records = []
    for row in identity.itertuples(index=False):
        mol = Chem.MolFromSmiles(row.Canonical_SMILES)
        assert mol is not None
        ph = sum(atom.GetTotalNumHs(includeNeighbors=True) for atom in mol.GetAtoms() if atom.GetAtomicNum() == 15)
        accepted_endpoint = row.Normalized_Bond_Type == 'P-H' and ph == 1 and row.Graph_Candidate_Bond_Count == '1'
        records.append({
            'BDE_ID': row.BDE_ID, 'Canonical_SMILES': row.Canonical_SMILES,
            'Reported_DFT_kJ_mol': row.Original_DFT_kJ_mol, 'Archived_Bond_Type': row.Normalized_Bond_Type,
            'Archived_Target_Label': row.Historical_Target_Label, 'Archived_Target_Subtype': row.Historical_Target_Subtype,
            'Archived_Candidate_Count': row.Historical_Target_Bond_Count,
            'Structural_Candidate_Count': row.Graph_Candidate_Bond_Count,
            'Structural_Candidate_Environments': row.Graph_Environment_Class_Count, 'Graph_P_H_Count': ph,
            'Graph_Candidate_Bonds': row.Graph_Candidate_Bonds,
            'Current_Endpoint_Status': 'P_H_Parent_Endpoint_Matches' if accepted_endpoint else 'Archived_Non_P_H_Endpoint',
            'DFT_Atom_Locator': row.Original_DFT_Atom_Indices,
            'Strict_Verification': 'No',
            'Interpretation': ('The only implicit P–H site agrees with DOPO_P-H and the user definition' if accepted_endpoint else
                               'Archived target remains typed by its own P–X chemistry; no evidence to reassign this value to parent P–H'),
            'Evidence': '07_BDE/data/BDE.csv; 07_BDE/BDE.py:684–714,2050–2072; prior BDE02 graph identity',
        })
    return pd.DataFrame(records)


def map_records(identity, historical):
    semantics = bond_semantics(identity).rename(columns={'Canonical_SMILES': 'Archived_DFT_Canonical_SMILES'})
    mapped = historical.merge(semantics[['BDE_ID', 'Archived_DFT_Canonical_SMILES', 'Archived_Bond_Type',
                                        'Graph_P_H_Count', 'Current_Endpoint_Status', 'Reported_DFT_kJ_mol']],
                              how='left', left_on='Standalone_BDE_ID', right_on='BDE_ID', validate='many_to_one').fillna('')
    rows = []
    for row in mapped.to_dict('records'):
        original = row['Historical_Source_Label'] == 'measured_or_original'
        ml = row['Historical_Source_Label'] == 'predicted_by_BDE.py'
        present = row['Actual_Main_Role'] == 'Present' and row['Frozen_Main_Key'] != ''
        exact = row['Canonical_SMILES'] != '' and row['Canonical_SMILES'] == row['Archived_DFT_Canonical_SMILES']
        ph = row['Current_Endpoint_Status'] == 'P_H_Parent_Endpoint_Matches'
        exact_value = row['Original_Value'] == row['Reported_DFT_kJ_mol'] and row['Original_Value'] != ''
        consistent_dft = original and present and exact and row['Bond_Type'] == row['Archived_Bond_Type']
        status = 'Missing'
        reason = 'No explicitly stored kJ/mol source value for the actual main material'
        if not present:
            status = 'Not_Applicable' if row['Actual_Main_Role'] == 'Absent' else 'Unresolved_Main_Role'
            reason = 'Actual main FR is absent or unconfirmed; no numerical BDE assigned'
        elif ml:
            status = 'ML_Predicted'
            reason = 'History contains a pc_pn model value outside P–H; exact calculation endpoints and replay contract unavailable'
        elif consistent_dft and ph and exact_value:
            status = 'DFT_Historical_Accepted'
            reason = 'User historical acceptance, exact actual DOPO structure, unique archived P–H target, explicit kJ/mol source'
        elif original and not exact:
            status = 'Structure_Mismatch'
            reason = 'Exact attachment to a matching DFT source structure and bond type is not established'
        elif original:
            status = 'Unresolved_Bond_Definition'
            reason = 'Historical derivative bond label retained; archived value does not establish the user-defined parent P–H endpoint'
        dta = consistent_dft and row['BDE_ID'] == '104' and row['Archived_Bond_Type'] == 'P-C'
        if dta:
            assert row['Reported_DFT_kJ_mol'] == '259.2' and row['Original_Value'] == '275.3'
            reason = '259.2 kJ/mol accepted on external P–C derivative archive layer, without P–H admission'
        row.update(BDE_Admission_Status=status, BDE_Admission_Reason=reason,
                   BDE_Historical_Accepted_kJ_mol=row['Reported_DFT_kJ_mol'] if status == 'DFT_Historical_Accepted' else '',
                   Strict_DFT_Eligible=row['Direct_Candidate_Eligible'], ML_Eligible='No',
                   DTA1_Derivative_Archive_kJ_mol='259.2' if dta else '',
                   Feature_Version='BDE_Historical_Accepted_Contract_v1_2026-12-07')
        rows.append(row)
    result = pd.DataFrame(rows)
    assert result.Strict_DFT_Eligible.eq('No').all()
    assert result.query('BDE_Admission_Status == "DFT_Historical_Accepted"').Group_B_ID.nunique() == 1
    return result


def target_support(rows, target):
    values = rows.Record_ID.map(target).astype(float)
    if len(values):
        return {'Min': values.min(), 'Max': values.max(), 'Distinct': values.nunique()}
    return {'Min': '', 'Max': '', 'Distinct': 0}


def check_folds(mapping, formal, folds):
    by_record = mapping.set_index('Record_ID')
    evidence = formal.join(by_record[['BDE_Admission_Status', 'Historical_Source_Label', 'Canonical_SMILES',
                                      'Strict_DFT_Eligible', 'ML_Eligible']], on='Record_ID', validate='many_to_one')
    coverage, checks = [], []
    for task in ORDER:
        sample = evidence.loc[evidence.Task.eq(task)]
        accepted = sample.loc[sample.BDE_Admission_Status.eq('DFT_Historical_Accepted')]
        target = pd.to_numeric(sample.set_index('Record_ID').Target_Usable, errors='raise')
        scenario = 'Pred-C_without_measured_baseline' if task.startswith('Delta_') else 'Pred-A_without_measured_baseline'
        task_folds = folds.loc[folds.Task.eq(task)]
        assert set(task_folds.query('Split_Role == "outer_test"').Record_ID) == set(sample.Record_ID)
        assert task_folds.Record_ID.map(sample.set_index('Record_ID').Group_B_ID).eq(task_folds.Group_B_ID).all()
        row = {
            'Task': task, 'Formal_Rows': len(sample), 'Formal_Group_B': sample.Group_B_ID.nunique(),
            'DFT_Historical_Accepted_Rows': len(accepted), 'DFT_Strict_Verified_Rows': int(sample.Strict_DFT_Eligible.eq('Yes').sum()),
            'ML_Historical_Value_Rows': int(sample.Historical_Source_Label.eq('predicted_by_BDE.py').sum()),
            'ML_Eligible_Rows': int(sample.ML_Eligible.eq('Yes').sum()),
            'Unresolved_Bond_Definition_Rows': int(sample.BDE_Admission_Status.eq('Unresolved_Bond_Definition').sum()),
            'Accepted_Group_B': accepted.Group_B_ID.nunique(), 'Accepted_Independent_Molecules': accepted.Canonical_SMILES.nunique(),
            'Missing_Rows': int(sample.BDE_Admission_Status.eq('Missing').sum()),
            'Not_Applicable_Rows': int(sample.BDE_Admission_Status.eq('Not_Applicable').sum()),
            'Unresolved_Main_Role_Rows': int(sample.BDE_Admission_Status.eq('Unresolved_Main_Role').sum()),
            'Structure_Mismatch_Rows': int(sample.BDE_Admission_Status.eq('Structure_Mismatch').sum()),
            'Accepted_Pred_B_Eligible_Rows': int(accepted.Pred_B_Eligible.eq('Yes').sum()),
            'Prediction_Scenario': scenario, 'Accepted_Endpoint': 'Parent_DOPO_P_H',
            'Accepted_BDE_Unique_Values': int(mapping.loc[mapping.Record_ID.isin(accepted.Record_ID), 'BDE_Historical_Accepted_kJ_mol'].nunique()),
            **{'Accepted_Target_' + k: v for k, v in target_support(accepted, target).items()},
        }
        for arm in ('AB_Historical_Direct', 'C_Direct_Plus_Eligible_ML'):
            # An expanded contrast requires actual eligible predicted exposure on the common cohort.
            cohort = accepted if arm == 'AB_Historical_Direct' else accepted.iloc[:0]
            assert sample.ML_Eligible.eq('No').all()
            arm_checks = []
            for (outer, inner), block in task_folds.groupby(['Outer_Fold', 'Inner_Fold'], sort=True):
                sub = block.loc[block.Record_ID.isin(cohort.Record_ID)]
                train = sub[sub.Split_Role.eq('inner_train' if inner else 'outer_train')]
                valid = sub[sub.Split_Role.eq('inner_validation' if inner else 'outer_test')]
                independent = len(set(train.Group_B_ID).intersection(valid.Group_B_ID))
                overlap = len(set(train.Record_ID).intersection(valid.Record_ID))
                assert independent == overlap == 0
                tr_y = target_support(train, target)
                va_y = target_support(valid, target)
                support = train.Group_B_ID.nunique() >= 2 and valid.Group_B_ID.nunique() >= 1
                support = bool(support and tr_y['Distinct'] >= 2 and va_y['Distinct'] >= 2)
                arm_checks.append({'Task': task, 'Cohort': arm, 'Outer_Fold': outer, 'Inner_Fold': inner,
                                   'Train_Rows': len(train), 'Train_Groups': train.Group_B_ID.nunique(),
                                   'Validation_Rows': len(valid), 'Validation_Groups': valid.Group_B_ID.nunique(),
                                   'Group_Overlap': independent, 'Record_Overlap': overlap, 'Static_Support': support,
                                   **{'Train_Target_' + k: v for k, v in tr_y.items()},
                                   **{'Validation_Target_' + k: v for k, v in va_y.items()},
                                   'Decision': 'Insufficient_Group_And_BDE_Variance' if arm.startswith('AB_') else 'No_Eligible_ML_Endpoint'})
            assert len(arm_checks) == 30
            checks.extend(arm_checks)
            if arm.startswith('AB_'):
                row['All_Folds_Supported'] = all(r['Static_Support'] for r in arm_checks)
        row['Decision'] = 'Not_Executed_Endpoint_Cohort_Lacks_Group_And_BDE_Variance'
        coverage.append(row)
    return pd.DataFrame(coverage), pd.DataFrame(checks)


def write_contract():
    rules = [
        ('DFT_Historical_Accepted', 'User accepts the archived DFT reference. Positive actual main role, exact structure and selected P–H endpoint, explicit kJ/mol value; keep strict status separate.'),
        ('DFT_Strict_Verified', 'Complete independently checkable source, methodology, original energies and site; existing qualification remains zero.'),
        ('ML_Predicted', 'Separate historical PC/PN model-origin values. Eligible only on proven same endpoint and audited per-row inference contract. No current P–H prediction.'),
        ('Unresolved_Bond_Definition', 'Retain known historical P–X labels; an archived derivative label is not a verified parent P–H endpoint. DTA-1 versioned P–C archival value is separate.'),
        ('Structure_Mismatch', 'An exact actual structure and bond attachment is missing; retain the archival value including DDSi-1. No modeled value.'),
        ('Missing', 'No reported explicit kJ/mol value. Leave numerical fields blank.'),
        ('Not_Applicable', 'Actual main FR absent or true Neat EP. Never fill zero or apply a nominal formulation label.'),
        ('Unresolved_Main_Role', 'Actual main material identity or presence unavailable. No numeric input.'),
        ('Selection_Independence', 'Admission uses structures, role, source field, endpoint and written user decisions. Downstream values are used only after mapping for balance and fold coverage.'),
        ('Fair_Paired_Comparison', 'Same target, rows, Group-B, frozen inner/outer folds, scenario, baseline, search and budget. Fit processing inside each split. Main cohort remains without BDE.'),
    ]
    write_csv(pd.DataFrame(rules, columns=['Status_Or_Rule', 'Contract']), 'BDE02_Historical_Accepted_Contract.csv')


def write_experiment_disposition(coverage):
    freeze = {
        'status': 'Not_Executed', 'endpoint': 'Parent_DOPO_P_H', 'budget_cap_units': 1200,
        'committed_units': 0, 'actual_counted_fit_units': 0,
        'cohort': 'BDE_Historical_Accepted_Contract_v1_2026-12-07', 'arms': {
            'A': 'Same accepted rows, no BDE', 'B': 'Same accepted rows, direct historical BDE',
            'C': 'Expanded identical pair rebuilt only if qualified same-endpoint ML estimates exist',
        },
        'prerequisites': ['Frozen original 5×5 supports every train and validation block',
                          'BDE varies within the common accepted training cohort', 'Group-B disjointness',
                          'C requires actual eligible P–H ML predictions'],
        'fixed_members_sha256': sha256(FOLDS), 'eligibility_sha256': sha256(ELIGIBILITY),
        'mapping_sha256': sha256(OUT / 'BDE02_Record_BDE_Mapping.csv'),
        'candidate_menu': [], 'reason': 'All 15 accepted P–H formulations share one canonical structure, one group and a single BDE value; zero eligible ML.',
        'proposed_metric_if_later_approved': {'Regression': 'R2 paired with MAE/RMSE/Equal_Group_MAE', 'Classification': 'Macro_F1'},
        'counting_rule': 'Each actual fit of each preprocessor, estimator, baseline, residual or correction component counts once.',
    }
    (OUT / 'BDE05_Search_Freeze.json').write_text(json.dumps(freeze, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    dispositions = []
    for task in coverage.itertuples(index=False):
        for arm in ('A', 'B', 'C'):
            reason = ('No eligible P-H ML values' if arm == 'C' else
                      'Common P-H cohort lacks group isolation and BDE variance under frozen 5×5')
            dispositions.append({'Task': task.Task, 'Experiment': arm, 'Accepted_Rows': task.DFT_Historical_Accepted_Rows if arm != 'C' else 0,
                                 'Status': 'Not_Executed', 'Reason': reason, 'Budget_Max_Units': 0, 'Actual_Counted_Fit_Units': 0})
    budget = pd.DataFrame(dispositions)
    write_csv(pd.concat([budget, pd.DataFrame([{'Task': 'Total', 'Experiment': 'BDE', 'Accepted_Rows': '',
                                               'Status': 'Not_Executed', 'Reason': freeze['reason'],
                                               'Budget_Max_Units': 1200, 'Actual_Counted_Fit_Units': 0}])], ignore_index=True),
              'BDE05_Run_Budget.csv')
    empty_result_fields = {
        'Performance': ['OOF_R2', 'Fold_Mean', 'Fold_SD', 'MAE', 'RMSE', 'Equal_Group_MAE', 'Macro_F1'],
        'Fold_Metrics': ['Outer_Fold', 'Inner_Fold', 'Evaluation_Rows', 'R2', 'MAE', 'RMSE', 'Macro_F1'],
        'OOF': ['Record_ID', 'Group_B_ID', 'Outer_Fold', 'Target', 'Prediction'],
        'Paired_Comparisons': ['Comparison', 'Effect', 'Group_B_Bootstrap_Low', 'Group_B_Bootstrap_High'],
        'Selected_Features': ['Outer_Fold', 'Inner_Fold', 'Feature', 'Model'],
    }
    for name, fields in empty_result_fields.items():
        result = budget[['Task', 'Experiment', 'Accepted_Rows', 'Status', 'Reason']].copy()
        for field in fields:
            result[field] = ''
        write_csv(result, f'BDE05_{name}.csv')


def main():
    identity, historical, formal, folds, archive = load()
    semantics = bond_semantics(identity)
    mapping = map_records(identity, historical)
    assert mapping.Historical_Source_Label.value_counts().to_dict() == {
        'measured_or_original': 360, 'predicted_by_BDE.py': 86, 'missing': 153,
    }
    assert mapping.Direct_Structural_Value_Match.eq('Yes').sum() == 326
    assert mapping.Prediction_Structural_Screen.eq('Yes').sum() == 83
    numerical = mapping.BDE_Historical_Accepted_kJ_mol.ne('')
    assert numerical.sum() == 15 and mapping.loc[numerical, 'Actual_Main_Role'].eq('Present').all()
    dta = mapping.loc[mapping.DTA1_Derivative_Archive_kJ_mol.ne(''), [
        'Record_ID', 'Standalone_BDE_ID', 'Canonical_SMILES', 'Original_Value', 'DTA1_Derivative_Archive_kJ_mol',
        'Archived_Bond_Type', 'Graph_P_H_Count', 'BDE_Historical_Accepted_kJ_mol', 'Feature_Version',
    ]].rename(columns={'Original_Value': 'Historical_Formulation_kJ_mol', 'Feature_Version': 'Current_Derived_Feature_Version'}).copy()
    affected_tasks = formal.groupby('Record_ID').Task.agg(list)
    dta['Formal_Task_Keys_Count'] = dta.Record_ID.map(affected_tasks).map(len)
    dta['Formal_Task_Keys'] = [json.dumps([f'{ident}|{task}' for task in affected_tasks[ident]]) for ident in dta.Record_ID]
    dta['User_Adjudicated_Difference_kJ_mol'] = -16.1
    dta['Previous_Feature_Version'] = 'Legacy_DOPO_EP_new_with_BDE_Original_kJ_mol'
    dta['Historical_Endpoint_Evidence'] = 'BDE_ID 104; two structural external P–C candidates in one graph environment; no P–H'
    dta['Model_Input_Decision'] = 'Accepted derivative archival correction only, outside current P–H endpoint'
    dta['Correction_Source'] = 'User decision §4.3 and 07_BDE/data/BDE.csv:BDE_ID=104'
    relevant = ['Record_ID', 'BDE_Admission_Status', 'BDE_Admission_Reason', 'BDE_Historical_Accepted_kJ_mol',
                'DTA1_Derivative_Archive_kJ_mol', 'Strict_DFT_Eligible', 'ML_Eligible', 'Feature_Version']
    separate = archive.merge(mapping[relevant], validate='one_to_one', on='Record_ID')
    unresolved = mapping.loc[~mapping.BDE_Admission_Status.isin(['DFT_Historical_Accepted', 'Not_Applicable'])].copy()
    unresolved['Minimum_Evidence'] = unresolved.BDE_Admission_Status.map({
        'Unresolved_Bond_Definition': 'Existing mapped calculation endpoint or separately approved P–X hypothesis; retain derivative label',
        'Structure_Mismatch': 'Existing source DFT entry identifying exact actual structure and endpoint, including DDSi-1',
        'ML_Predicted': 'Same-endpoint model, input, generation provenance and deployability proof',
        'Missing': 'Explicit already available kJ/mol source for the correct structure and endpoint',
        'Unresolved_Main_Role': 'Verified actual main role and canonical structure',
    })
    coverage, checks = check_folds(mapping, formal, folds)
    assert not coverage.All_Folds_Supported.any()
    assert len(checks) == 720 and checks.Group_Overlap.eq(0).all()
    write_csv(semantics, 'BDE01_Bond_Definition_Consistency.csv')
    write_contract()
    write_csv(dta, 'BDE02_DTA1_Value_Resolution.csv')
    write_csv(mapping, 'BDE02_Record_BDE_Mapping.csv')
    write_csv(separate, 'BDE02_DFT_Direct_vs_ML_Predicted.csv')
    write_csv(unresolved, 'BDE02_Unresolved_BDE_Registry.csv')
    write_csv(coverage, 'BDE04_Task_Paired_Coverage.csv')
    write_csv(checks, 'BDE04_Fold_Feasibility.csv')
    write_experiment_disposition(coverage)
    print(json.dumps({'historical_formulations': int(numerical.sum()), 'accepted_task_keys': int(coverage.DFT_Historical_Accepted_Rows.sum()),
                      'DTA1_formulations': len(dta), 'DTA1_task_keys': int(dta.Formal_Task_Keys_Count.sum()),
                      'fold_receipts': len(checks), 'legal_pairs': int(coverage.All_Folds_Supported.sum()), 'counted_fits': 0}))


if __name__ == '__main__':
    main()
