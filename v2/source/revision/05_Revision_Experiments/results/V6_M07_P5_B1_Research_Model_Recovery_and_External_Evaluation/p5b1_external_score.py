"""Join outcomes read-only after the separate external prediction seal has been verified."""
from collections import defaultdict
import math
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr

from p5b1_common import HERE, RESULTS, csv, dump, rel, sha
from p5b1_external import (BASE_TASK, P4_PREDICTIONS, PREDICTIONS, PREDICTION_SEAL, ROSTER, UNIT,
                            archive, compact, csv_rows, digest, now, pinned_paths, require, verified_predictions)

APPROVED_DELTA_UNITS = {'Delta_LOI': 'percentage point (volume basis)', 'Delta_CY': 'percentage point (mass basis)',
                        'Delta_PHRR': UNIT['PHRR'], 'Delta_THR': UNIT['THR']}
APPROVED_ABSOLUTE_DELTAS = {'LOI': 'Delta_LOI', 'Char_yield': 'Delta_CY'}
ELIGIBLE = {'Predicted', 'Inherited_Exact_UL94'}


def numeric(value):
    number = float(value)
    require(math.isfinite(number), 'Non-finite sealed measurement or prediction')
    return number


def same_app(sample, archived, task, *, strict=False):
    """Require same source, specimen and raw endpoint inputs for any archive comparison."""
    if archived is None:
        return None
    unit = APPROVED_DELTA_UNITS[task] if task in APPROVED_DELTA_UNITS else UNIT[task]
    matches = all(archived[k] == sample[k] for k in ('Record_ID', 'Source_ID', 'DOI', 'Series_ID'))
    agrees = matches and archived['Task'] == task and archived['Observed_Unit'] == unit and (
        archived['Input_SHA256'] == sample['Raw_Input_SHA256'])
    if strict:
        agrees = agrees and archived['Scenario'] == sample['Application_Scenario'] and (
            archived['Model_ID'] == sample['Application_Model_ID'])
    return archived if agrees else None


def performance(task, rows, observed='Observed', prediction='Prediction'):
    basic = {'N': len(rows), 'Sources': len({r['Source_ID'] for r in rows}), 'Series': len({r['Series_ID'] for r in rows}),
             'Record_IDs': '|'.join(r['Record_ID'] for r in rows)}
    if not rows:
        return basic | {'Status': 'No_Qualified_Rows'}
    if task == 'UL94_V0':
        # The frozen P4 classification protocol uses P2's descriptive metric implementation.
        metrics_dir = RESULTS / 'V6_M07_P2_External_Error_Attribution_and_Model_Recovery_Audit'
        if str(metrics_dir) not in sys.path:
            sys.path.insert(0, str(metrics_dir))
        from p2_external import compute
        table = pd.DataFrame(rows).assign(Observed=[r[observed] for r in rows], Prediction=[r[prediction] for r in rows])
        return basic | compute(table, task) | {'Threshold': 0.5, 'Score_Kind': rows[0]['Score_Kind']}
    actual = np.array([r[observed] for r in rows], dtype=float)
    forecast = np.array([r[prediction] for r in rows], dtype=float)
    residual = forecast - actual
    sst = np.square(actual - actual.mean()).sum()
    estimate = len(rows) >= 2 and sst > 1e-10
    ranks = estimate and np.ptp(forecast) > 1e-10
    return basic | dict(Status='Descriptive' if estimate else 'Limited_N_Or_Target_Variation',
                        R2=float(1 - np.square(residual).sum() / sst) if estimate else None,
                        MAE=float(np.mean(np.abs(residual))), RMSE=float(np.sqrt(np.mean(np.square(residual)))),
                        Median_Abs_Error=float(np.median(np.abs(residual))), Bias_Prediction_Minus_Observed=float(residual.mean()),
                        Spearman=float(spearmanr(actual, forecast).statistic) if ranks else None,
                        Pearson=float(pearsonr(actual, forecast).statistic) if ranks else None,
                        Kendall=float(kendalltau(actual, forecast).statistic) if ranks else None)


def group_views(rows, complete_sources):
    groups = [('Full_Legal', '', rows),
              ('Positive_Loading', '', [r for r in rows if r['Positive_Loading']]),
              ('Neat_EP', '', [r for r in rows if not r['Positive_Loading']]),
              ('Historical_Conditional', '', [r for r in rows if r['Research_Scenario'] == 'Historical_Conditional']),
              ('No_Measured_Fallback', '', [r for r in rows if r['Research_Scenario'] == 'No_Measured_Fallback']),
              ('Strict_Independent_Preknown', '', [])]
    for source in sorted(complete_sources):
        groups.append(('Source', source, [r for r in rows if r['Source_ID'] == source]))
    return groups


def measure_sealed_rows(frozen, predictions, p4_rows):
    truth = {}
    for line, row in p4_rows:
        key = row['Record_ID'], row['Task']
        require(key not in truth, f'Ambiguous archived measurement key {key}')
        truth[key] = row | {'Score_Source': f'{rel(P4_PREDICTIONS)}:{line}'}
    by_key = {(row['Record_ID'], row['Task']): row for row in frozen}
    require(len(predictions) == len(by_key) == len({(r['Record_ID'], r['Task']) for r in predictions}), 'Invalid sealed key coverage')
    scored, common_details, baseline_details = [], [], []
    for pred in predictions:
        rid, task = pred['Record_ID'], pred['Task']
        endpoint = BASE_TASK.get(task, task)
        sample = by_key[rid, task]
        require(pred['Input_Record_SHA256'] == digest(sample), f'Inference input mismatches score join {(rid, task)}')
        receipt = dict(Record_ID=rid, Task=task, Source_ID=sample['Source_ID'], DOI=sample['DOI'], Series_ID=sample['Series_ID'],
                       Research_Scenario=sample['Research_Scenario'], Model_ID=pred['Model_ID'], Protocol_ID=pred['Protocol_ID'],
                       Application_Model_ID=sample['Application_Model_ID'], Application_Scenario=sample['Application_Scenario'],
                       Positive_Loading=sample['Positive_Loading'], Unit=sample['Endpoint_Unit'])
        if pred['Runtime_Status'] not in ELIGIBLE:
            common_details.append(receipt | {'Status': pred['Runtime_Status'], 'Reason': pred['Runtime_Reason']})
            if sample['Comparator']:
                baseline_details.append(receipt | {'Status': pred['Runtime_Status'], 'Reason': pred['Runtime_Reason'],
                                                   'Control_Record_ID': sample['Comparator']['control_id']})
            continue
        archived = truth[rid, task]
        require(all(sample[k] == archived[k] for k in ('Record_ID', 'Task', 'Source_ID', 'DOI', 'Series_ID')) and
                archived['Observed_Unit'] == sample['Endpoint_Unit'] and
                archived['Is_Neat'] == str(not sample['Positive_Loading']), f'Observed key or units disagree {(rid, task)}')
        actual, fitted = numeric(archived['Observed']), numeric(pred['Prediction'])
        row = receipt | dict(Observed=actual, Prediction=fitted, Residual_Prediction_Minus_Observed=fitted-actual,
                             Actual_Receipt=archived['Score_Source'], Runtime_Status=pred['Runtime_Status'],
                             Probability_Positive=pred['Probability_Positive'], Score_Kind=pred['Score_Kind'],
                             Threshold=pred['Threshold'], Lower=pred['Lower'], Upper=pred['Upper'])
        scored.append(row)
        app = same_app(sample, archived, task, strict=True)
        if app:
            app_prediction = numeric(app['Prediction'])
            if task == 'UL94_V0':
                require(fitted == app_prediction and numeric(pred['Probability_Positive']) == numeric(app['Probability_Positive'])
                        and numeric(pred['Threshold']) == numeric(app['Threshold']), f'UL94 exact prior output changed {rid}')
            common_details.append(row | dict(Status='Exact_Common_Specimen', Application_Prediction=app_prediction,
                                              Application_Score=app['Probability_Positive'], Application_Lower=app['Lower'],
                                              Application_Upper=app['Upper'], Absolute_Error_Delta=abs(fitted-actual)-abs(app_prediction-actual),
                                              Application_Receipt=app['Score_Source']))
        else:
            common_details.append(row | {'Status': 'No_Aligned_Application_Input',
                                         'Reason': 'Historical application identity, specimen, condition, or unit differs'})
        comparator = sample['Comparator']
        if comparator is None:
            continue
        control_id = comparator['control_id']
        measured = comparator['value']
        control_observation = truth[control_id, endpoint]
        require(control_observation['Observed_Unit'] == UNIT[endpoint]
                and math.isclose(measured, numeric(control_observation['Observed']), rel_tol=0, abs_tol=1e-8),
                f'Measured control disagrees with independent scoring receipt {(rid, task)}')
        diagnostic = task in BASE_TASK
        absolute = same_app(sample, truth.get((rid, endpoint)), endpoint)
        absolute_actual = numeric(absolute['Observed']) if absolute else actual if not diagnostic else None
        require(absolute_actual is not None, f'Missing legitimate absolute endpoint for matched delta {(rid, task)}')
        if diagnostic:
            require(math.isclose(absolute_actual - measured, actual, rel_tol=0, abs_tol=1e-8),
                    f'Historical delta direction or subtractand mismatch {(rid, task)}')
        app_delta_task = task if diagnostic else APPROVED_ABSOLUTE_DELTAS.get(task)
        old_delta = same_app(sample, truth.get((rid, app_delta_task)), app_delta_task) if app_delta_task else None
        if old_delta:
            require(old_delta['Paired_Baseline_ID_For_Evaluation_Only'] == control_id and
                    math.isclose(absolute_actual - measured, numeric(old_delta['Observed']), rel_tol=0, abs_tol=1e-8),
                    f'Historic delta application subtractand does not match {(rid, task)}')
        baseline_details.append(row | dict(Status='Matched_Historical_Control', Absolute_Endpoint=endpoint,
                                            Absolute_Observed=absolute_actual, Control_Record_ID=control_id,
                                            Control_Value=measured, Control_Evidence=comparator['evidence_id'],
                                            Matched_Conditions=compact(comparator['matched_conditions']),
                                            Application_Absolute_Prediction=numeric(absolute['Prediction']) if absolute else None,
                                            Control_Plus_Application_Delta=(measured + numeric(old_delta['Prediction'])) if old_delta else None,
                                            Research_Absolute_Diagnostic=measured + fitted if diagnostic else fitted,
                                            Research_Delta_Input_Target_Coupling=diagnostic,
                                            Research_Absolute_Estimate_Identity=('Add_Back_Diagnostic_Only' if diagnostic else 'Recovered_Absolute_Model'),
                                            Application_Absolute_Model_ID=absolute['Model_ID'] if absolute else '',
                                            Application_Delta_Model_ID=old_delta['Model_ID'] if old_delta else '',
                                            Application_Absolute_Receipt=absolute['Score_Source'] if absolute else '',
                                            Application_Delta_Receipt=old_delta['Score_Source'] if old_delta else ''))
    return scored, common_details, baseline_details


def summarize(frozen, predictions, manifest, scored, common_details, baseline_details):
    metrics, common_metrics, baseline_metrics = [], [], []
    for task in ROSTER:
        task_predictions = [r for r in predictions if r['Task'] == task]
        complete_sources = {r['Source_ID'] for r in frozen if r['Task'] == task}
        legal = [r for r in scored if r['Task'] == task]
        matches = [r for r in common_details if r['Task'] == task and r['Status'] == 'Exact_Common_Specimen']
        controls = [r for r in baseline_details if r['Task'] == task and r['Status'] == 'Matched_Historical_Control']
        release = manifest['Tasks'][task]
        identity = dict(Task=task, Model_ID=release['Model_ID'], Protocol_ID=release['Protocol_ID'])
        for scope, source, part in [*group_views(legal, complete_sources), ('Common_Application_Cohort', '', matches)]:
            metrics.append(identity | dict(Scope=scope, Source_ID=source, Potential_N=len(task_predictions),
                                           Model_Release_Status=release['Status'],
                                           Interval_AD_Status=('Exact_P4_Reuse' if task == 'UL94_V0' else 'Not_Evaluated_For_This_Identity'))
                           | performance(task, part))
        for scope, source, part in group_views(matches, complete_sources):
            if scope == 'Full_Legal':
                scope = 'Common_Application_Cohort'
            app = [row | dict(Probability_Positive=row['Application_Score'], Lower=row['Application_Lower'],
                              Upper=row['Application_Upper']) for row in part]
            for role, members, predictor in [('Research', part, 'Prediction'), ('Application', app, 'Application_Prediction')]:
                common_metrics.append(identity | dict(Row_Type='Metric', Scope=scope, Source_ID=source, Estimator=role,
                                                      Application_Model_ID=part[0]['Application_Model_ID'] if part else '')
                                      | performance(task, members, prediction=predictor))
        if task == 'UL94_V0':
            continue
        endpoint = BASE_TASK.get(task, task)
        comparators = [('Measured_Neat_Only', 'Control_Value'),
                       ('Original_Pred_A', 'Application_Absolute_Prediction'),
                       ('Measured_Neat_Plus_Original_Pred_C', 'Control_Plus_Application_Delta'),
                       ('Measured_Neat_Plus_Research_Delta' if task in BASE_TASK else 'Research_Absolute',
                        'Research_Absolute_Diagnostic')]
        for estimate, predictor in comparators:
            available = [r for r in controls if r.get(predictor) is not None]
            all_matched = [r for r in controls if all(r.get(field) is not None for _, field in comparators)]
            for scope, part in [('Available_For_This_Estimator', available), ('Joint_Four_Method_Intersection', all_matched)]:
                baseline_metrics.append(identity | dict(Row_Type='Absolute_Metric', Scope=scope, Absolute_Endpoint=endpoint,
                                                        Unit=UNIT[endpoint], Estimator=estimate,
                                                        Research_Delta_Input_Target_Coupling=task in BASE_TASK)
                                        | performance(endpoint, part, 'Absolute_Observed', predictor))
                if estimate in ('Original_Pred_A', 'Measured_Neat_Plus_Original_Pred_C') and scope == 'Available_For_This_Estimator':
                    for peer_label, peer_field in (comparators[0], comparators[-1]):
                        baseline_metrics.append(identity | dict(Row_Type='Absolute_Metric', Scope=f'Same_Cohort_As_{estimate}',
                                                                Absolute_Endpoint=endpoint, Unit=UNIT[endpoint], Estimator=peer_label,
                                                                Research_Delta_Input_Target_Coupling=task in BASE_TASK)
                                                | performance(endpoint, part, 'Absolute_Observed', peer_field))
        if task in BASE_TASK:
            for name, predictor in [('Measured_Neat_Only_Zero_Delta', 'Baseline_Delta'), ('Research_Delta', 'Prediction')]:
                baseline_metrics.append(identity | dict(Row_Type='Delta_Metric', Scope='Matched_Historical_Conditional',
                                                        Absolute_Endpoint=endpoint, Unit=UNIT[endpoint], Estimator=name,
                                                        Research_Delta_Input_Target_Coupling=True) | performance(
                                                            task, [r | {'Baseline_Delta': 0.0} for r in controls], prediction=predictor))
    return metrics, common_metrics, baseline_metrics


def score():
    seal, inputs, manifest = verified_predictions()
    picks = [row for _, row in csv_rows(PREDICTIONS)]
    pins = {}
    # This is the first executable path that reads scored outcomes or archived errors.
    outcome = archive(P4_PREDICTIONS, pins)
    scored, common_details, baseline_details = measure_sealed_rows(inputs['Rows'], picks, csv_rows(outcome))
    metrics, common, baseline = summarize(inputs['Rows'], picks, manifest, scored, common_details, baseline_details)
    csv('P518_Research_Model_External_Performance.csv', metrics)
    csv('P518_Research_Application_Common_Cohort.csv', [dict(Row_Type='Specimen') | row for row in common_details] + common)
    csv('P518_Matched_Baseline_Comparator.csv', [dict(Row_Type='Specimen') | row for row in baseline_details] + baseline)
    csv('P518_Sealed_Prediction_Scored_Residuals.csv', scored)
    # Confirm the immutable inference artifacts again after the separate evaluation.
    verified_predictions()
    files = [HERE / name for name in ('P518_Research_Model_External_Performance.csv',
             'P518_Research_Application_Common_Cohort.csv', 'P518_Matched_Baseline_Comparator.csv',
             'P518_Sealed_Prediction_Scored_Residuals.csv')]
    dump(HERE / 'P518_External_Scoring_Receipt.json', dict(UTC=now(), Prediction_Lock_SHA256=sha(PREDICTION_SEAL),
         Prediction_SHA256=seal['Prediction_SHA256'], Outcome_SHA256=pinned_paths(pins),
         Output_SHA256=pinned_paths({path: sha(path) for path in files}),
         Scored_N=len(scored), New_B1_Scored_N=sum(row['Task'] != 'UL94_V0' for row in scored),
         Exact_Common_N=sum(row['Status'] == 'Exact_Common_Specimen' for row in common_details), Fits=0,
         External_Labels_Used_For_Model_Selection=False))
    print(f'P518 scored {len(scored)} immutable prediction rows.')


if __name__ == '__main__':
    score()
