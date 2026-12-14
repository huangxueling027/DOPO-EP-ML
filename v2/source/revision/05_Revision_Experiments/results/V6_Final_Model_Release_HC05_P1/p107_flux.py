"""Zero-fit heat-flux audit of the published HC05 PHRR and THR Pred-A bundles."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = HERE.parents[3]
PRIOR = RESULTS / 'V6_Final_Model_Release_MI05_HC05'
FROZEN = RESULTS / 'V6_Final_Frozen_Modeling_Data'
TASKS = ('PHRR', 'THR')
FLUX = 'Heat_Flux_kW_m2'
FLAG = FLUX + '_Unknown'

sys.path.insert(0, str(PRIOR))
import hc05_input as adapter
import hc05_release as release


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')


def rel(path):
    return path.relative_to(ROOT).as_posix()


def payload_digest(data):
    clean = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(clean.encode('utf-8')).hexdigest()


def write(name, table):
    result = HERE / name
    temporary = result.with_suffix('.tmp')
    pd.DataFrame(table).to_csv(temporary, encoding='utf-8-sig', lineterminator='\n', index=False)
    temporary.replace(result)


def choose_fixture(task, fixtures):
    declared = [record for record in fixtures if record['Task'] == task and record['Scenario'] == 'Pred-A'
                and record['Case'] == 'Cone_35_kW_m2']
    assert len(declared) == 1, task
    original = declared[0]
    assert original['Material']['conditions']['flux_kW_m2'] == 35.0
    assert float(original['Material']['conditions']['thickness_mm']) == 3.
    same = deepcopy(original['Material'])
    same['conditions']['flux_kW_m2'] = 50.0
    for record in fixtures:
        if record['Task'] == task and record['Scenario'] == 'Pred-A' and record['Case'] == 'Same_Formulation_At_50':
            assert record['Record_ID'] == original['Record_ID'] and record['Material'] == same
            break
    else:
        raise ValueError('No previously registered same-formulation 50 kW/m² fixture')
    template = deepcopy(original['Material'])
    template['conditions'].pop('flux_kW_m2')
    return original, same, payload_digest(template)


def changed(left, right):
    compare = np.isclose(left.to_numpy(dtype=float), right.to_numpy(dtype=float), rtol=0, atol=1e-12, equal_nan=True)
    return [col for idx, col in enumerate(left.columns) if not compare[0, idx]]


def tree_trace(model, matrix, flux_index):
    trees = list(model.estimators_)
    assert trees and len(matrix) == 2 and flux_index >= 0
    leaves_35, leaves_50 = model.apply(matrix)
    routed = [0, 0]
    fitted, tree_output_changes = 0, 0
    matrix_32 = np.asarray(matrix, dtype=np.float32, order='C')
    for tree in trees:
        features = tree.tree_.feature
        fitted += int((features == flux_index).any())
        path = tree.decision_path(matrix_32)
        for i in (0, 1):
            visited = path.indices[path.indptr[i]:path.indptr[i+1]]
            routed[i] += int((features[visited] == flux_index).any())
        predictions = tree.predict(matrix_32)
        tree_output_changes += int(not np.isclose(predictions[1], predictions[0], atol=1e-12, rtol=0))
    return dict(Estimator_Class=type(model).__name__, Trees_Total=len(trees), Trees_Fit_Any_Flux_Split=fitted,
                Trees_Visit_Flux_Split_35=routed[0], Trees_Visit_Flux_Split_50=routed[1],
                Trees_Leaf_Changes=int((leaves_35 != leaves_50).sum()), Trees_Prediction_Changes=tree_output_changes)


def smoke_without_default(task, payload):
    trials = [('Missing_Flux_Rejected', None), ('Legacy_Textual_Flux_Rejected', '35'), ('Zero_Flux_Rejected', 0.0)]
    receipts = []
    for scenario, value in trials:
        invalid = deepcopy(payload)
        if value is None:
            invalid['conditions'].pop('flux_kW_m2')
        else:
            invalid['conditions']['flux_kW_m2'] = value
        try:
            release.predict_raw(task, 'Pred-A', invalid)
        except ValueError as exc:
            receipts.append(f'{scenario}:{type(exc).__name__}: {exc}')
        else:
            raise AssertionError(f'{task}: invalid heat flux reached a prediction in {scenario}')
    return receipts


def cohort(task, bundle, formal, values):
    eligibility = formal[(formal.Task == task) & (formal.Formal_Admission == 'Yes')].set_index('Record_ID', verify_integrity=True)
    features = values[(values.Task == task) & (values.Formal_Admission == 'Yes')].set_index('Record_ID', verify_integrity=True)
    actual_members = pd.DataFrame(bundle['training_members']).set_index('Record_ID', verify_integrity=True)
    assert set(eligibility.index) == set(features.index) == set(actual_members.index)
    assert actual_members.Group_B_ID.eq(eligibility.loc[actual_members.index, 'Group_B_ID']).all()
    merged = actual_members.join(features[[FLUX, 'Thickness_mm', FLAG]], validate='one_to_one')
    merged[FLUX] = pd.to_numeric(merged[FLUX], errors='coerce')
    merged['Thickness_mm'] = pd.to_numeric(merged['Thickness_mm'], errors='coerce')
    assert merged[FLUX].isna().eq(merged[FLAG].eq('1')).all()
    return merged


def support_table(task, members, fixture, entry):
    evidence = f"{entry['Model_Path']}#training_members; {rel(FROZEN / 'V6_Final_Task_Feature_Values.csv')}; {rel(FROZEN / 'V6_Final_Task_Eligibility.csv')}"
    base = dict(Task=task, Scenario='Pred-A', Model_ID=entry['Model_ID'], Fixture_Record_ID=fixture['Record_ID'], Evidence=evidence)
    checks = []
    labels = [('Full_Fitted_Cohort', members), ('Fixture_Thickness_3mm', members[members.Thickness_mm.eq(3)])]
    for scope, subset in labels:
        v35, v50 = (subset[subset[FLUX].eq(v)] for v in (35, 50))
        common = sorted(set(v35.Group_B_ID) & set(v50.Group_B_ID))
        if scope == 'Full_Fitted_Cohort':
            observed = subset[FLUX].dropna()
            checks.append({**base, 'Scope': scope, 'Flux_kW_m2': 'All', 'Train_Records': len(subset),
                           'Train_Group_B': subset.Group_B_ID.nunique(), 'Observed_Flux_Min': observed.min(),
                           'Observed_Flux_Max': observed.max(), 'Unknown_Flux_Rows': subset[FLUX].isna().sum(),
                           'Unknown_Thickness_Rows': subset.Thickness_mm.isna().sum(), 'Both_Flux_Group_N': len(common),
                           'Both_Flux_Group_IDs': '|'.join(common), 'Condition_Pair_Interpretation':
                           'Shared Group-B may include different materials or conditions. This does not establish matched dual-flux measurements.'})
        for value, block in ((35, v35), (50, v50), (40, subset[subset[FLUX].eq(40)]), ('Unknown', subset[subset[FLUX].isna()])):
            if scope == 'Fixture_Thickness_3mm' and value not in (35, 50):
                continue
            checks.append({**base, 'Scope': scope, 'Flux_kW_m2': value, 'Train_Records': len(block),
                           'Train_Group_B': block.Group_B_ID.nunique(), 'Unknown_Thickness_Rows': block.Thickness_mm.isna().sum(),
                           'Both_Flux_Group_N': len(common), 'Both_Flux_Group_IDs': '|'.join(common),
                           'Condition_Pair_Interpretation': 'Membership support only; no independent causal thermal-response inference.'})
    return checks


def audit_task(task, entry, fixtures, formal, values):
    fixture, same50, fixed_digest = choose_fixture(task, fixtures)
    assert fixture['Model_ID'] == entry['Model_ID']
    for binding in entry['Import_Code']:
        path = release.pinned_path(binding['Path'], binding['SHA256'])
        sys.path.insert(0, str(path.parent))
    bundle = joblib.load(release.pinned_path(entry['Model_Path'], entry['Model_SHA256'], release_only=True))
    raw_columns = entry['Input_Columns']
    selected = entry['Estimator_Columns']
    assert bundle['input_columns'] == raw_columns and list(bundle['columns']) == selected
    assert FLUX in raw_columns and FLUX in selected and FLAG in raw_columns and FLAG in selected

    feature_rows, estimator_matrices = [], []
    adapter_original = adapter.raw_frame
    predict_original = release.original_prediction

    def trace_features(*args, **kwargs):
        result = adapter_original(*args, **kwargs)
        feature_rows.append(result.copy(deep=True))
        return result

    def trace_estimator(endpoint, model, matrix):
        assert endpoint == task and type(model) is type(bundle['model'])
        estimator_matrices.append(matrix.copy())
        return predict_original(endpoint, model, matrix)

    payloads = (fixture['Material'], same50, fixture['Material'])
    with patch.object(adapter, 'raw_frame', side_effect=trace_features), patch.object(release, 'original_prediction', side_effect=trace_estimator):
        predictions = [release.predict_raw(task, 'Pred-A', deepcopy(payload))[0] for payload in payloads]
    assert len(feature_rows) == len(estimator_matrices) == 3
    assert changed(feature_rows[0], feature_rows[1]) == [FLUX]
    assert all(ready.shape == (1, len(selected)) for ready in estimator_matrices)
    assert np.array_equal(estimator_matrices[0], estimator_matrices[2])
    assert predictions[0] == predictions[2]
    transformed = [pd.DataFrame(array, columns=selected) for array in estimator_matrices]
    assert changed(transformed[0], transformed[1]) == [FLUX]
    assert [row.at['prospective', FLUX] for row in feature_rows] == [35., 50., 35.]
    assert [row.at['prospective', FLAG] for row in feature_rows] == [0., 0., 0.]
    runtime_matrix = np.concatenate(estimator_matrices[:2], axis=0)
    base = dict(Task=task, Scenario='Pred-A', Model_ID=entry['Model_ID'], View=entry['View'],
                Model_Path=entry['Model_Path'], Model_SHA256=entry['Model_SHA256'], Fixture_Record_ID=fixture['Record_ID'],
                Fixture_Thickness_mm=fixture['Material']['conditions']['thickness_mm'], Non_Flux_Raw_Payload_SHA256=fixed_digest,
                Fixture_Source=rel(PRIOR / 'HC05_Prospective_Runtime_Fixtures.json'))
    feature_trace = [{**base, 'Sequence_Step': i, 'Feature': name, 'Input_Column_N': len(raw_columns),
                      'Raw_Input_Column_One_Based': raw_columns.index(name) + 1, 'Raw_Feature_Value': raw.iloc[0][name],
                      'Estimator_Column_N': len(selected), 'Selected_Column_One_Based': selected.index(name) + 1,
                      'Estimator_Value': transformed[i-1].iloc[0][name],
                      'Recorded_Raw_Flux_kW_m2': payloads[i-1]['conditions']['flux_kW_m2'],
                      'Feature_Source': rel(PRIOR / 'hc05_input.py'), 'Public_Resolver_Source': rel(PRIOR / 'hc05_release.py')}
                     for i, raw in enumerate(feature_rows, 1) for name in (FLUX, FLAG)]
    k = selected.index(FLUX)
    bounds = bundle['release_support'][FLUX]
    output = [prediction['Prediction'] for prediction in predictions]
    response = {**base, 'Fit_Units': 0, 'Raw_Changed_Columns': FLUX, 'Estimator_Changed_Columns': FLUX,
                'Flux_35_Prediction': output[0], 'Flux_50_Prediction': output[1], 'Repeat_35_Prediction': output[2],
                'Change_50_minus_35': output[1] - output[0], 'Unit': predictions[0]['Unit'],
                'Transformed_Train_Min': bounds['lower'], 'Transformed_Train_Max': bounds['upper'],
                'Defaults_Negative_Tests': ' | '.join(smoke_without_default(task, fixture['Material'])),
                'Raw_Adapter_Calls': len(feature_rows), 'Native_Estimator_Calls': len(estimator_matrices),
                'Sequence_35_50_35_Replay': 'Passed_Values_And_Inputs_No_Stale_Reuse',
                'Technical_Status': 'Confirmed_Compliant',
                'Scientific_Status': 'Potential_Risk',
                'Scope': 'One previously registered controlled input comparison; no ground truth consulted, no monotonicity rule imposed.',
                'Future_Cache_Boundary': 'If M09 adds a cache, use model/scene and complete raw payload including flux and thickness.',
                **tree_trace(bundle['model'], runtime_matrix, k)}
    fit = cohort(task, bundle, formal, values)
    return feature_trace, response, support_table(task, fit, fixture, entry)


def run():
    manifest = release.release_manifest()
    fixtures = json.loads((PRIOR / 'HC05_Prospective_Runtime_Fixtures.json').read_text(encoding='utf-8-sig'))
    formal = read_csv(FROZEN / 'V6_Final_Task_Eligibility.csv')
    features = read_csv(FROZEN / 'V6_Final_Task_Feature_Values.csv')
    traces, responses, support = [], [], []
    for task in TASKS:
        entry = release.resolve_from(manifest, task, 'Pred-A')
        trace, response, coverage = audit_task(task, entry, fixtures, formal, features)
        traces.extend(trace)
        responses.append(response)
        support.extend(coverage)
    write('P107_Heat_Flux_Input_Trace.csv', traces)
    write('P107_Heat_Flux_Response_Diagnostics.csv', responses)
    write('P107_Heat_Flux_Training_Support.csv', support)
    print(pd.DataFrame(responses)[['Task', 'Flux_35_Prediction', 'Flux_50_Prediction', 'Trees_Fit_Any_Flux_Split',
                                  'Trees_Visit_Flux_Split_35', 'Trees_Leaf_Changes', 'Fit_Units']].to_string(index=False))


if __name__ == '__main__':
    run()
