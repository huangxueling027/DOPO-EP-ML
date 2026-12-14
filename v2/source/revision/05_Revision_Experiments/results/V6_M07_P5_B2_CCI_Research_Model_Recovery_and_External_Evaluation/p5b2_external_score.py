"""P537 independent read-only archive join and descriptive scoring."""
import math

from p5b2_external import (B1, DELTA, HERE, P4, PREDICTIONS, PREDICTION_LOCK, ROSTER, UNIT,
                           archive, compact, csv_rows, digest, now, pinned_paths, rel, require,
                           safe, sha, verified_pins, verified_predictions, write_csv, write_json)
from p5b1_common import load
from p5b1_external import verified_predictions as verified_b1_predictions
from p5b1_external_score import numeric, performance


OUTCOME = P4 / 'P405_Final_External_Predictions.csv'
B1_PREDICTIONS = B1 / 'P517_B1_External_Predictions.csv'
METRICS = HERE / 'P537_CCI_External_Performance.csv'
COMMON = HERE / 'P537_Common_Cohort_Comparison.csv'
BASELINES = HERE / 'P537_Matched_Baseline_Comparator.csv'
RECEIPT = HERE / 'P537_CCI_External_Scoring_Receipt.json'
SAMPLE_KEYS = ('Record_ID', 'Source_ID', 'DOI', 'Series_ID')


def signed_b1(path, pins):
    index = B1 / 'P5B1_Artifacts_SHA256.csv'
    entries = [row for _, row in csv_rows(index) if row['Path'] == rel(path)]
    require(len(entries) == 1 and safe(path).stat().st_size == int(entries[0]['Bytes'])
            and sha(path) == entries[0]['SHA256'], f'B1 signed archive mismatch {rel(path)}')
    pins[index] = sha(safe(index))
    pins[path] = entries[0]['SHA256']


def indexed(rows, path):
    result = {}
    for line, row in rows:
        key = row['Record_ID'], row['Task']
        require(key not in result, f'Duplicate archive key {key} in {rel(path)}')
        result[key] = row | {'Join_Receipt': f'{rel(path)}:{line}'}
    return result


def b1_receipts(pins):
    for name in ('P517_B1_External_Prediction_Lock.json', 'P516_B1_External_Input_Lock.json',
                 'P516_B1_External_Frozen_Inputs.json', B1_PREDICTIONS.name,
                 'P513_Research_Model_Deployment_Manifest.json'):
        signed_b1(B1 / name, pins)
    _, inputs, manifest = verified_b1_predictions()
    outputs = indexed(csv_rows(B1_PREDICTIONS), B1_PREDICTIONS)
    frozen = {(row['Record_ID'], row['Task']): row for row in inputs['Rows']}
    return outputs, frozen, manifest


def same_specimen(sample, archived):
    return archived is not None and all(sample[key] == archived[key] for key in SAMPLE_KEYS)


def application_prediction(sample, archived, *, delta=False):
    task = DELTA[sample['Task']] if delta else sample['Task']
    stem = 'Application_Delta_' if delta else 'Application_'
    if (same_specimen(sample, archived) and archived['Task'] == task
            and archived['Observed_Unit'] == sample['Endpoint_Unit']
            and archived['Input_SHA256'] == sample['Raw_Input_SHA256']
            and archived['Model_ID'] == sample[stem + 'Model_ID']
            and archived['Scenario'] == sample[stem + 'Scenario'] == ('Pred-C' if delta else 'Pred-A')):
        return numeric(archived['Prediction'])
    return None


def baseline_methods(task):
    methods = {'Original_Pred_A': 'Original_Pred_A', 'Measured_Neat_Only': 'Control_Value'}
    if task in DELTA:
        methods.update(Measured_Neat_Plus_Original_Pred_C='Control_Plus_Original_Pred_C',
                       Measured_Neat_Plus_Research_Delta='Control_Plus_Research_Delta')
    return methods | {'Recovered_CCI_Absolute': 'Prediction'}


def research_delta(sample, key, b1):
    outputs, frozen, manifest = b1
    estimate, original = outputs.get(key), frozen.get(key)
    if estimate is None or original is None or estimate['Runtime_Status'] != 'Predicted':
        return None, '', ''
    release = manifest['Tasks'][key[1]]
    comparator = sample['Comparator']
    match = original['Comparator']
    require(release['Status'] == 'Equivalent_Released'
            and estimate['Model_ID'] == release['Model_ID'] and estimate['Protocol_ID'] == release['Protocol_ID']
            and estimate['Model_SHA256'] == release['Bundle_SHA256']
            and same_specimen(sample, estimate) and same_specimen(sample, original)
            and estimate['Input_Record_SHA256'] == digest(original)
            and estimate['Raw_Input_SHA256'] == sample['Raw_Input_SHA256'] == original['Raw_Input_SHA256']
            and estimate['Endpoint_Unit'] == sample['Endpoint_Unit']
            and match is not None and all(comparator[field] == match[field] for field in
                ('endpoint', 'unit', 'control_id', 'specimen_id', 'matched_conditions', 'conditions_verified', 'tier'))
            and math.isclose(comparator['value'], match['value'], abs_tol=1e-8, rel_tol=0),
            f'B1 research delta is incompatible with the CCI specimen or baseline {key}')
    return numeric(estimate['Prediction']), estimate['Model_ID'], estimate['Join_Receipt']


def score_rows(frozen, picks, outcome, b1, manifest):
    expected = {(row['Record_ID'], row['Task']): row for row in frozen if row['Predeclared_Potential']}
    require(picks.keys() == expected.keys() and len(expected) == 33, 'Invalid sealed inference key coverage')
    legal, common, baseline = [], [], []
    for key, pred in picks.items():
        rid, task = key
        sample = expected[key]
        release = manifest['Tasks'][task]
        require(pred['Input_Record_SHA256'] == digest(sample) and same_specimen(sample, pred)
                and pred['Raw_Input_SHA256'] == sample['Raw_Input_SHA256']
                and pred['Endpoint_Unit'] == sample['Endpoint_Unit']
                and pred['Model_ID'] == release.get('Model_ID', '') and pred['Protocol_ID'] == release['Protocol_ID']
                and pred['Model_SHA256'] == release.get('Bundle_SHA256', ''), f'Model/input seal mismatch {key}')
        record = {field: sample[field] for field in (*SAMPLE_KEYS, 'Task', 'Research_Scenario',
                                                    'Positive_Loading', 'Application_Model_ID', 'Application_Scenario')}
        record.update(Unit=sample['Endpoint_Unit'], Model_ID=pred['Model_ID'], Protocol_ID=pred['Protocol_ID'],
                      Route=pred['Route'], Runtime_Status=pred['Runtime_Status'], Runtime_Reason=pred['Runtime_Reason'],
                      Development_Independent=sample['Development_Independent'],
                      Strict_Independent_Preknown=False, Blind_Prospective_Claim=False,
                      Prediction_Receipt=pred['Join_Receipt'])
        cmp = sample['Comparator']
        if pred['Runtime_Status'] != 'Predicted':
            common.append(record | {'Status': pred['Runtime_Status']})
            if cmp:
                baseline.append(record | {'Status': pred['Runtime_Status'], 'Control_Record_ID': cmp['control_id']})
            continue
        truth = outcome[key]
        require(same_specimen(sample, truth) and truth['Observed_Unit'] == sample['Endpoint_Unit']
                and truth['Is_Neat'] == str(not sample['Positive_Loading']), f'Incompatible archived outcome {key}')
        observed, prediction = numeric(truth['Observed']), numeric(pred['Prediction'])
        record.update(Observed=observed, Prediction=prediction, Outcome_Receipt=truth['Join_Receipt'],
                      Residual_Prediction_Minus_Observed=prediction-observed)
        legal.append(record)
        original_a = application_prediction(sample, truth)
        common.append(record | dict(
            Status='Exact_Common_Specimen' if original_a is not None else 'No_Aligned_Application_Input',
            Original_Pred_A=original_a, Original_Pred_A_Receipt=truth['Join_Receipt'] if original_a is not None else '',
            Absolute_Error_Difference_CCI_Minus_Application=abs(prediction-observed)-abs(original_a-observed)
                if original_a is not None else None))
        if not cmp:
            continue
        control_id, measured = cmp['control_id'], cmp['value']
        control = outcome[control_id, task]
        require(control['Is_Neat'] == 'True' and control['Observed_Unit'] == sample['Endpoint_Unit']
                and all(control[key] == sample[key] for key in ('Source_ID', 'DOI', 'Series_ID'))
                and math.isclose(numeric(control['Observed']), measured, abs_tol=1e-8, rel_tol=0),
                f'Measured input differs from independent control observation {key}')
        matched = record | dict(Status='Matched_Historical_Control', Control_Record_ID=control_id,
                                Control_Value=measured, Control_Evidence=cmp['evidence_id'],
                                Control_Outcome_Receipt=control['Join_Receipt'],
                                Matched_Conditions=compact(cmp['matched_conditions']), Original_Pred_A=original_a,
                                Original_Pred_A_Receipt=truth['Join_Receipt'] if original_a is not None else '')
        if task in DELTA:
            delta_key = rid, DELTA[task]
            delta_truth = outcome.get(delta_key)
            old_delta = application_prediction(sample, delta_truth, delta=True)
            recovered_delta, b1_model, b1_receipt = research_delta(sample, delta_key, b1)
            if old_delta is not None or recovered_delta is not None:
                require(same_specimen(sample, delta_truth)
                        and delta_truth['Observed_Unit'] == sample['Endpoint_Unit']
                        and delta_truth['Paired_Baseline_ID_For_Evaluation_Only'] == control_id
                        and math.isclose(numeric(delta_truth['Observed']), observed-measured, abs_tol=1e-8, rel_tol=0),
                        f'Historical delta subtractand mismatch {delta_key}')
            matched.update(Original_Pred_C=old_delta, Research_Delta_Prediction=recovered_delta,
                           Control_Plus_Original_Pred_C=measured + old_delta if old_delta is not None else None,
                           Control_Plus_Research_Delta=measured + recovered_delta if recovered_delta is not None else None,
                           Original_Pred_C_Model_ID=sample['Application_Delta_Model_ID'] if old_delta is not None else '',
                           Original_Pred_C_Receipt=delta_truth['Join_Receipt'] if old_delta is not None else '',
                           Research_Delta_Model_ID=b1_model, Research_Delta_Receipt=b1_receipt,
                           Research_Delta_Target_Uses_Identical_Subtractand=True,
                           Delta_Add_Back_Interpretation='Retrospective absolute-scale diagnostic')
        baseline.append(matched)
    return legal, common, baseline


def scope_views(rows, source_ids, *, main):
    return [(main, '', rows),
            ('Matched_Modified', '', [row for row in rows if row['Research_Scenario'] == 'Historical_Conditional']),
            ('Neat_EP', '', [row for row in rows if not row['Positive_Loading']]),
            ('Strict_Independent_Preknown', '', []),
            *[('Source', source, [row for row in rows if row['Source_ID'] == source]) for source in sorted(source_ids)]]


def aggregate(frozen, legal, common, baseline, manifest):
    metrics, common_metrics, baseline_metrics = [], [], []
    for task in ROSTER:
        candidate = [row for row in frozen if row['Task'] == task]
        sources = {row['Source_ID'] for row in candidate}
        full = [row for row in legal if row['Task'] == task]
        joint = [row for row in common if row['Task'] == task and row['Status'] == 'Exact_Common_Specimen']
        matched = [row for row in baseline if row['Task'] == task and row['Status'] == 'Matched_Historical_Control']
        release = manifest['Tasks'][task]
        identity = dict(Task=task, Unit=UNIT[task], Model_ID=release.get('Model_ID', ''),
                        Protocol_ID=release['Protocol_ID'], Model_Release_Status=release['Status'])
        for scope, source, rows in [*scope_views(full, sources, main='Full_Legal'), ('Common_Application_Cohort', '', joint)]:
            potential = sum(row['Predeclared_Potential'] for row in candidate if not source or row['Source_ID'] == source)
            metrics.append(identity | dict(Scope=scope, Source_ID=source, Potential_N_For_Task_And_Source=potential,
                                           Interval_AD_Status='No_Matched_Statistical_Evidence')
                           | performance(task, rows))
        for scope, source, rows in scope_views(joint, sources, main='Common_Application_Cohort'):
            for estimator, field in [('Recovered_CCI_Absolute', 'Prediction'), ('Original_Pred_A', 'Original_Pred_A')]:
                common_metrics.append(identity | dict(Row_Type='Metric', Scope=scope, Source_ID=source, Estimator=estimator,
                                                       Application_Model_ID=rows[0]['Application_Model_ID'] if rows else '')
                                      | performance(task, rows, prediction=field))
        fields = baseline_methods(task)
        intersection = [row for row in matched if all(row.get(field) is not None for field in fields.values())]
        for estimator, field in fields.items():
            available = [row for row in matched if row.get(field) is not None]
            for scope, source, rows in [
                ('Available_For_Estimator', '', available), ('Joint_Legal_Method_Intersection', '', intersection),
                *[('Source_On_Joint_Intersection', source, [row for row in intersection if row['Source_ID'] == source])
                  for source in sorted(sources)],
            ]:
                baseline_metrics.append(identity | dict(Row_Type='Absolute_Metric', Scope=scope, Source_ID=source,
                    Estimator=estimator, Estimator_Interpretation=(
                        'Retrospective absolute-scale add-back diagnostic' if estimator in
                        ('Measured_Neat_Plus_Original_Pred_C', 'Measured_Neat_Plus_Research_Delta')
                        else 'Absolute performance estimate or measured control'))
                    | performance(task, rows, prediction=field))
    return metrics, common_metrics, baseline_metrics


def score():
    seal, inputs, manifest = verified_predictions()
    if RECEIPT.is_file():
        receipt = load(safe(RECEIPT))
        require(receipt['Prediction_Lock_SHA256'] == sha(PREDICTION_LOCK)
                and receipt['Prediction_SHA256'] == seal['Prediction_SHA256']
                and receipt['Fits'] == 0, 'Prior score does not match the sealed prediction')
        verified_pins(receipt['Read_Only_Archive_SHA256'] | receipt['Output_SHA256'])
        print(f'P537 verified the existing score checkpoint for {receipt["Scored_N"]} predictions.')
        return
    picks = indexed(csv_rows(PREDICTIONS), PREDICTIONS)
    pins = {}
    # External outcome/error archive is first accessed here, after locking and verification.
    outcome_path = archive(OUTCOME, pins)
    outcomes = indexed(csv_rows(outcome_path), outcome_path)
    b1 = b1_receipts(pins)
    legal, common, baseline = score_rows(inputs['Rows'], picks, outcomes, b1, manifest)
    metrics, common_metrics, baseline_metrics = aggregate(inputs['Rows'], legal, common, baseline, manifest)
    write_csv(METRICS, metrics)
    write_csv(COMMON, [dict(Row_Type='Specimen') | row for row in common] + common_metrics)
    write_csv(BASELINES, [dict(Row_Type='Specimen') | row for row in baseline] + baseline_metrics)
    verified_predictions()
    write_json(RECEIPT, dict(UTC=now(), Prediction_Lock_SHA256=sha(PREDICTION_LOCK),
         Prediction_SHA256=seal['Prediction_SHA256'], Read_Only_Archive_SHA256=pinned_paths(pins),
         Output_SHA256=pinned_paths({path: sha(path) for path in (METRICS, COMMON, BASELINES)}),
         Scored_N=len(legal), Exact_Common_N=sum(row['Status'] == 'Exact_Common_Specimen' for row in common),
         Matched_Control_N=sum(row['Status'] == 'Matched_Historical_Control' for row in baseline),
         Fits=0, External_Labels_Used_For_Model_Selection=False))
    print(f'P537 scored {len(legal)} immutable prediction rows.')


if __name__ == '__main__':
    score()
