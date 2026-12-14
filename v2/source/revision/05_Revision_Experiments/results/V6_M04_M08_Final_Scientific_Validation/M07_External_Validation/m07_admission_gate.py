"""Fail-closed M07 admission audit. This module never opens outcome assets."""
from pathlib import Path
import csv
import sys


MODULE = Path(__file__).resolve().parent
sys.path.insert(0, str(MODULE.parent))
from validation_common import (HERE, P1, RESULTS, ROOT, TASKS, application_bindings, read, rel, save, save_json, sha)


FROZEN = RESULTS / 'AP13_M03_EF' / 'M07_External_Admission_Registry.csv'
FREEZE = RESULTS / 'AP13_M03_EF' / 'M07_External_Admission_Freeze.md'
AUDIT = ROOT / 'revision/02_M01_Audit/M01_D_External_Independence_Audit.csv'
PROTOCOL = 'M07.AP13.Endpoint_Admission_then_Blind_Prediction.1'
METADATA_COLUMNS = ['Record_Type', 'Record_ID', 'DOI', 'Canonical_Source_Key', 'Role',
                    'Prior_Exposure_Evidence', 'Missing_Evidence', 'Use_Constraint', 'Reported_Test_Conditions_JSON',
                    'V6_Source_Match_IDs', 'V6_Main_Structure_Match_IDs', 'V6_Scaffold_Match_IDs']
GATES = ('Approved_Per_Endpoint', 'Raw_Input_Locked', 'Model_Scene_Locked', 'AD_Frozen', 'Interval_Rule_Frozen',
         'Predictions_Written', 'Prediction_Hash_Sealed')


def label_access_allowed(row):
    return all(row.get(gate) is True for gate in GATES)


def compile_gate():
    candidates = read(FROZEN)
    assert len(candidates) == candidates.External_ID.nunique() == 27
    assert candidates.Audit_Status.eq('Missing_Evidence').all(), 'A changed admission record must be reviewed explicitly'
    sources = read(AUDIT, usecols=METADATA_COLUMNS).set_index('Record_ID', verify_integrity=True)
    release = {(r.Task, r.Scenario): r.Model_ID for r in application_bindings().itertuples()}
    outcomes, contact, experiments = [], [], []
    for row in candidates.itertuples():
        separated = 'Separate' in row.Intended_Use
        role = 'Retrospective_Separate_DDMP' if separated else 'Retrospective_Development_Contact_Not_Excluded'
        if row.External_ID in sources.index:
            source = sources.loc[row.External_ID]
            identity = source.DOI
            unresolved = source.Missing_Evidence
            contacts = source.Prior_Exposure_Evidence
        else:
            source = None
            identity = ''
            unresolved = row.Pending_Evidence
            contacts = 'Human-reported case; original-file and historical-contact audit pending'
        profile = {'External_ID': row.External_ID, 'Source_Group': row.Source_Group, 'DOI': identity,
                   'Evidence_Role': role, 'Historical_Contact': contacts, 'Audit_Status': row.Audit_Status,
                   'Protocol_ID': PROTOCOL, 'Cohort_ID': 'AP13_External_Candidates_Metadata_Only'}
        contact.append({**profile, 'Archive_Reference': row.Evidence,
                        'Direct_Candidate_Match': row.Direct_Candidate_Match,
                        'Independent_Blind_Qualification': 'Not_Established'})
        for task in TASKS:
            primary_scene = 'Pred-C' if task.startswith('Delta_') else 'Pred-A'
            scenes = [primary_scene, 'Pred-B'] if (task, 'Pred-B') in release else [primary_scene]
            for scene in scenes:
                item = {**profile, 'Task': task, 'Scenario': scene, 'Model_ID': release.get((task, scene), ''),
                        'Model_Bound': (task, scene) in release, 'Approved_Per_Endpoint': False,
                        'Raw_Input_Locked': False, 'Model_Scene_Locked': False, 'AD_Frozen': False,
                        'Interval_Rule_Frozen': False, 'Predictions_Written': False, 'Prediction_Hash_Sealed': False}
                reasons = ['AP13 per-endpoint Missing_Evidence; no signed complete specimen/formulation and test-method evidence']
                if row.Known_Condition_Gap and task in {'PHRR', 'THR', 'Delta_PHRR', 'Delta_THR'}:
                    reasons.append(row.Known_Condition_Gap)
                if scene == 'Pred-B':
                    reasons.append('Pre-inference availability and independent recipe/method-matched comparator are unverified')
                if scene == 'Pred-C':
                    reasons.append('Experimental pairing, common endpoint and conditions require same-series confirmation')
                item.update({'Decision': 'Withheld_Missing_Eligibility_Evidence', 'Reasons': '|'.join(reasons),
                             'Source_Evidence_Gap': unresolved, 'No_Imputed_Conditions_Or_Baseline': 'Yes',
                             'Label_Access_Allowed': label_access_allowed(item)})
                outcomes.append(item)
                experiments.append({k: item[k] for k in ('External_ID', 'Task', 'Scenario', 'Model_ID', 'Cohort_ID', 'Protocol_ID')}
                                   | {'Measurement_Release': 'Sealed', 'Measured_Value': '', 'Audit_Reference': row.Evidence,
                                      'Evidence_Status': row.Audit_Status, 'Known_Condition_Gap': row.Known_Condition_Gap})
    assert not any(label_access_allowed(row) for row in outcomes)
    code = sha(Path(__file__))
    save_json(MODULE / 'M07_External_Evaluation_Protocol.json', {
        'Protocol_ID': PROTOCOL, 'Preprediction_Gates': list(GATES), 'Label_Policy': 'All prerequisites before opening outcome data',
        'Inherited_Admission_SHA256': sha(FROZEN), 'Release_Binding_SHA256': sha(P1 / 'P104_Deployment_Model_Registry.csv'),
        'Metadata_Audit_SHA256': sha(AUDIT), 'Code_SHA256': code, 'Admitted_Endpoint_Scenes': 0,
        'Prospective_Source_Families_Admitted': 0, 'Retrospective_Candidates': 26, 'Separate_Human_Reported_Cases': 1,
        'Stop': 'No valid prediction queue; no unsealing or evaluation. Study source identity and methods without target access.'})
    save(MODULE / 'M07_External_Admission_Registry.csv', outcomes)
    save(MODULE / 'M07_Source_Contact_Registry.csv', contact)
    save(MODULE / 'M07_Experimental_Evidence.csv', experiments)
    save(MODULE / 'M07_Label_Unseal_Log.csv', [{'Protocol_ID': PROTOCOL, 'Labels_Opened': 0, 'Predictions_Written': 0,
        'Admitted_Endpoint_Scenes': 0, 'Status': 'Sealed_No_Admitted_Inputs', 'Domain_Status': 'Upstream rules remain separate; admission did not pass',
        'Interval_Status': 'No interval scored; no admitted input', 'Outside_Label_Asset_Accessed': 'No', 'Reason': 'M07 eligibility gate blocked before outcome access'}])
    keys = ['External_ID', 'Task', 'Scenario', 'Model_ID', 'Cohort_ID', 'Protocol_ID']
    save(MODULE / 'M07_External_Predictions.csv', [], columns=keys + ['Prediction', 'Lower', 'Upper', 'Domain', 'Prediction_SHA256'])
    save(MODULE / 'M07_External_Validation_Results.csv', [], columns=keys + ['Observed', 'Prediction', 'Abs_Error', 'Role', 'Domain', 'Covered'])
    save(MODULE / 'M07_External_Metrics_Disposition.csv', [{'Evidence_Role': role, 'Qualified_Records': 0,
        'Predicted_Records': 0, 'Scored_Records': 0, 'Independent_Studies': 0, 'MAE': '', 'RMSE': '', 'R2': '', 'PICP': '',
        'Status': 'Not_Estimable_No_Admitted_Endpoint_Inputs', 'Protocol_ID': PROTOCOL} for role in
        ('Direct_Candidate', 'Independent_Similar', 'Retrospective', 'DDMP_Separate')])
    save(MODULE / 'M07_Fit_Budget.csv', [{'Module': 'M07', 'Planned_Units': 0, 'Actual_Counted_Fit_Units': 0,
                                         'Stage': 'Eligibility_Metadata_Only', 'Protocol_ID': PROTOCOL}])
    print(f'{len(candidates)} sample candidates, {len(outcomes)} endpoint/scene holds. 0 predictions, 0 external labels exposed.', flush=True)
    return len(outcomes)


if __name__ == '__main__':
    compile_gate()
