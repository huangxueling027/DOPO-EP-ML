"""Score sealed predictions against the independent experiment archive."""
import math

from p547_external import (ENDPOINTS, HERE, IDENTITY, P4, PREDICTION_LOCK, PREDICTIONS, ROSTER, UNITS,
    archive, common_fields_match, csv_rows, digest, load, now, pinned_paths, rel, require, safe, sha,
    verified_pins, verified_predictions, write_csv, write_json)
from p5b1_external_score import numeric, performance
from p539_s202_raw import raw

OUTCOMES = P4 / 'P405_Final_External_Predictions.csv'
PERFORMANCE = HERE / 'P548_S202_External_Performance.csv'
COMMON = HERE / 'P548_Common_Cohort_Comparison.csv'
COMPARATOR = HERE / 'P548_Matched_Baseline_Comparator.csv'
RECEIPT = HERE / 'P548_S202_External_Scoring_Receipt.json'


def index(path, keys=None):
    output = {}
    for line, row in csv_rows(path):
        key = row['Record_ID'], row['Task']
        if keys is not None and key not in keys:
            continue
        require(key not in output, f'Duplicate archive key {key} in {rel(path)}')
        output[key] = row | {'Join_Receipt': f'{rel(path)}:{line}'}
    return output


def applicable(sample, archived, task, *, absolute=False):
    scenario = 'Pred-A' if absolute or task == 'FS_MPa' else 'Pred-C'
    unit = raw.UNITS[task] if absolute else sample['Endpoint_Unit']
    model = sample['Application_Absolute_Model_ID' if absolute else 'Application_Model_ID']
    return (archived['Task'] == task and archived['Scenario'] == scenario
            and (absolute or sample['Application_Scenario'] == scenario) and archived['Observed_Unit'] == unit
            and common_fields_match(sample, archived, IDENTITY)
            and archived['Input_SHA256'] == sample['Raw_Input_SHA256'] and archived['Model_ID'] == model)


def aligned_outcome(sample, archived, endpoint, unit):
    require(archived is not None and common_fields_match(sample, archived, IDENTITY)
            and archived['Task'] == endpoint and archived['Observed_Unit'] == unit
            and archived['Is_Neat'] == str(not sample['Positive_Loading']),
            f'Incompatible experimental outcome for {sample["Record_ID"]}/{endpoint}')
    return numeric(archived['Observed'])


def score_row(sample, sealed, outcomes):
    rid, task = sample['Record_ID'], sample['Task']
    base = sample.get('Comparator')
    is_delta = task != 'FS_MPa'
    common = {key: sample[key] for key in (*IDENTITY, 'Task', 'Positive_Loading', 'Endpoint_Unit',
                                         'Research_Scenario', 'Development_Independent', 'Strict_Independent_Preknown',
                                         'Application_Model_ID', 'Application_Scenario')}
    common.update(Unit=sample['Endpoint_Unit'], Scale='Delta' if is_delta else 'Absolute',
                  Prediction_Receipt=sealed['Join_Receipt'], Blind_Prospective_Claim=False,
                  **{key: sealed[key] for key in ('Model_ID', 'Protocol_ID', 'Model_SHA256', 'Route',
                                                 'Runtime_Status', 'Runtime_Reason')})
    for field in ('Baseline_Tier', 'Physical_Anomaly'):
        common[field] = sealed.get(field, '')
    if sealed['Runtime_Status'] != 'Predicted':
        return common | {'Status': sealed['Runtime_Status']}, (
            common | {'Status': sealed['Runtime_Status'], 'Control_Record_ID': base['control_id']}
            if base else None)
    truth = outcomes[rid, task]
    observed = aligned_outcome(sample, truth, task, sample['Endpoint_Unit'])
    prediction = numeric(sealed['Prediction'])
    app = applicable(sample, truth, task)
    app_field = 'Original_Pred_C' if is_delta else 'Original_Pred_A'
    original = numeric(truth['Prediction']) if app else None
    common.update(Status='Exact_Common_Specimen' if app else 'No_Aligned_Application_Input', Observed=observed,
                  Prediction=prediction, Outcome_Receipt=truth['Join_Receipt'],
                  Residual_Prediction_Minus_Observed=prediction - observed,
                  Absolute_Error_Difference_Research_Minus_Application=abs(prediction-observed)-abs(original-observed)
                      if app else None,
                  **{app_field: original, f'{app_field}_Receipt': truth['Join_Receipt'] if app else ''})
    if not base:
        require(not is_delta, f'Reported external delta has no authentic subtractand for {rid}')
        return common, None
    endpoint = ENDPOINTS[task]
    absolute_unit = raw.UNITS[endpoint]
    control_id, value = base['control_id'], base['value']
    control = outcomes[control_id, endpoint]
    require(control['Is_Neat'] == 'True' and control_id != rid and control['Observed_Unit'] == absolute_unit
            and common_fields_match(sample, control, IDENTITY[1:])
            and math.isclose(numeric(control['Observed']), value, abs_tol=1e-8, rel_tol=0),
            f'Sealed input differed from independent Neat measurement for {rid}/{task}')
    absolute_truth = outcomes[rid, endpoint]
    absolute = aligned_outcome(sample, absolute_truth, endpoint, absolute_unit)
    if is_delta:
        require(truth['Paired_Baseline_ID_For_Evaluation_Only'] == control_id
                and math.isclose(observed, absolute-value, abs_tol=1e-8, rel_tol=0),
                f'Frozen delta subtractand differs for {rid}/{task}')
    comparator = common | dict(Status='Matched_Historical_Control', Absolute_Unit=absolute_unit,
        Observed_Absolute=absolute, Absolute_Outcome_Receipt=absolute_truth['Join_Receipt'],
        Control_Record_ID=control_id, Control_Value=value, Control_Evidence=base['evidence_id'],
        Control_Outcome_Receipt=control['Join_Receipt'])
    if is_delta:
        original_abs = applicable(sample, absolute_truth, endpoint, absolute=True)
        comparator.update(
            Original_Pred_A=numeric(absolute_truth['Prediction']) if original_abs else None,
            Original_Pred_A_Receipt=absolute_truth['Join_Receipt'] if original_abs else '',
            Control_Plus_Research_Delta=value + prediction,
            Control_Plus_Original_Pred_C=value + original if app else None,
            Measured_Neat_Only_Delta=0.0, Delta_Target_Uses_Identical_Subtractand=True,
            Delta_Add_Back_Interpretation='Retrospective absolute-scale diagnostic; shared measured Neat subtractand')
    return common, comparator


def views(rows, sources, overall):
    return [(overall, '', rows),
            ('Matched_Modified', '', [r for r in rows if r['Research_Scenario'] == 'Historical_Conditional']),
            ('Neat_EP', '', [r for r in rows if not r['Positive_Loading']]),
            ('Strict_Independent_Preknown', '', []),
            *[('Source', source, [r for r in rows if r['Source_ID'] == source]) for source in sorted(sources)]]


def metrics(task, rows, *, obs='Observed', pred='Prediction'):
    numbers = performance(task, rows, observed=obs, prediction=pred)
    numbers['Correlation_Status'] = (
        'Undefined_No_Qualified_Rows' if not rows else
        'Undefined_Limited_N_Or_Constant_Observed' if numbers['R2'] is None else
        'Undefined_Constant_Prediction' if numbers['Pearson'] is None else 'Descriptive')
    numbers['MedianAE'] = numbers.get('Median_Abs_Error')
    numbers['Bias'] = numbers.get('Bias_Prediction_Minus_Observed')
    return numbers


def aggregate(frozen, common, comparator, manifest):
    primary, app_metrics, baseline_metrics = [], [], []
    for task in ROSTER:
        candidate = [row for row in frozen if row['Task'] == task]
        sources = {row['Source_ID'] for row in candidate}
        rows = [row for row in common if row['Task'] == task and row['Runtime_Status'] == 'Predicted']
        joint = [row for row in rows if row['Status'] == 'Exact_Common_Specimen']
        matched = [row for row in comparator if row['Task'] == task and row['Status'] == 'Matched_Historical_Control']
        item = manifest['Tasks'][task]
        delta = task != 'FS_MPa'
        scale = 'Delta' if delta else 'Absolute'
        id_fields = dict(Task=task, Scale=scale, Unit=UNITS[task], Model_ID=item.get('Model_ID', ''),
                         Protocol_ID=item['Protocol_ID'], Model_SHA256=item.get('Native_Manifest_SHA256', ''),
                         Model_Release_Status=item['Status'], Model_Release_Reason=item.get('Reason', ''))
        for scope, source, view in [*views(rows, sources, 'Full_Legal'), ('Common_Application_Cohort', '', joint)]:
            limit = [row for row in candidate if not source or row['Source_ID'] == source]
            if scope == 'Matched_Modified':
                limit = [row for row in limit if row['Positive_Loading']]
            elif scope == 'Neat_EP':
                limit = [row for row in limit if not row['Positive_Loading']]
            elif scope == 'Strict_Independent_Preknown':
                limit = []
            primary.append(id_fields | dict(Scope=scope, Source_ID=source, Potential_N=len(limit),
                           Evidence_Compatible_N=sum(row['Evidence_Status'] == 'Confirmed_Endpoint_Evidence'
                                                     for row in limit),
                           Estimator='Recovered_S202_Delta' if delta else 'Recovered_S202_Absolute')
                           | metrics(task, view))
        app = 'Original_Pred_C' if delta else 'Original_Pred_A'
        for scope, source, view in views(joint, sources, 'Common_Application_Cohort'):
            for field in ('Prediction', app):
                app_metrics.append(id_fields | dict(Row_Type='Metric', Scope=scope, Source_ID=source,
                    Estimator=('Recovered_S202_Delta' if delta else 'Recovered_S202_Absolute')
                              if field == 'Prediction' else field)
                    | metrics(task, view, pred=field))
        methods = {'Measured_Neat_Only': 'Control_Value', 'Original_Pred_A': 'Original_Pred_A'}
        if delta:
            methods.update(Neat_Plus_Recovered_S202_Delta_Diagnostic='Control_Plus_Research_Delta',
                           Neat_Plus_Original_Pred_C_Diagnostic='Control_Plus_Original_Pred_C')
        else:
            methods['Recovered_S202_Absolute'] = 'Prediction'
        intersection = [row for row in matched if all(row.get(field) is not None for field in methods.values())]
        for method, field in methods.items():
            available = [row for row in matched if row.get(field) is not None]
            groups = [('Available_For_Estimator', '', available), ('Joint_Legal_Method_Intersection', '', intersection),
                      *[('Source_On_Joint_Intersection', source, [row for row in intersection
                                                                 if row['Source_ID'] == source])
                        for source in sorted(sources)]]
            for scope, source, view in groups:
                baseline_metrics.append(id_fields | dict(Row_Type='Absolute_Metric', Scale='Absolute',
                    Unit=raw.UNITS[ENDPOINTS[task]], Scope=scope, Source_ID=source, Estimator=method,
                    Estimator_Interpretation='Retrospective add-back diagnostic' if 'Diagnostic' in method else '')
                    | metrics(task, view, obs='Observed_Absolute', pred=field))
        if delta:
            delta_methods = {'Recovered_S202_Delta': 'Prediction', 'Original_Pred_C': 'Original_Pred_C',
                             'Measured_Neat_Only_No_Change': 'Measured_Neat_Only_Delta'}
            delta_joint = [row for row in matched if all(row.get(value) is not None for value in delta_methods.values())]
            for method, field in delta_methods.items():
                for scope, source, view in views(delta_joint, sources, 'Joint_Legal_Method_Intersection'):
                    baseline_metrics.append(id_fields | dict(Row_Type='Delta_Metric', Scope=scope, Source_ID=source,
                        Estimator=method) | metrics(task, view, pred=field))
    return primary, app_metrics, baseline_metrics


def score():
    seal, frozen, manifest = verified_predictions()
    if RECEIPT.exists():
        receipt = load(safe(RECEIPT))
        require(receipt['Prediction_Lock_SHA256'] == sha(PREDICTION_LOCK)
                and receipt['Prediction_SHA256'] == seal['Prediction_SHA256'], 'Prior score uses a different seal')
        verified_pins(receipt['Read_Only_Archive_SHA256'] | receipt['Output_SHA256'])
        print(f'P548 verified prior score of {receipt["Scored_N"]} keys.')
        return
    predictions = index(PREDICTIONS)
    require(predictions.keys() == {(row['Record_ID'], row['Task']) for row in frozen}, 'Prediction roster mismatch')
    needed = set()
    for row in frozen:
        key = row['Record_ID'], row['Task']
        pred = predictions[key]
        release = manifest['Tasks'][key[1]]
        require(common_fields_match(pred, row, (*IDENTITY, 'Task', 'Raw_Input_SHA256', 'Endpoint_Unit'))
                and pred['Input_Record_SHA256'] == digest(row)
                and pred['Model_ID'] == (release.get('Model_ID') or '')
                and pred['Model_SHA256'] == (release.get('Native_Manifest_SHA256') or '')
                and pred['Protocol_ID'] == release['Protocol_ID'], f'Prediction identity mismatch {key}')
        if pred['Runtime_Status'] == 'Predicted':
            require(release['Status'] == 'Equivalent_Released', f'Unreleased prediction for {key}')
            endpoint = ENDPOINTS[key[1]]
            needed.update((key, (key[0], endpoint)))
            if row.get('Comparator'):
                needed.add((row['Comparator']['control_id'], endpoint))
    pins = {}
    outcomes = index(archive(OUTCOMES, pins), needed) if needed else {}
    require(outcomes.keys() == needed, 'Independent experiment archive lacks declared outcome key')
    common, comparators = [], []
    for row in frozen:
        key = row['Record_ID'], row['Task']
        paired, baseline = score_row(row, predictions[key], outcomes)
        common.append(paired)
        if baseline is not None:
            comparators.append(baseline)
    summary, app_metrics, baseline_metrics = aggregate(frozen, common, comparators, manifest)
    write_csv(PERFORMANCE, summary)
    write_csv(COMMON, [dict(Row_Type='Specimen') | row for row in common] + app_metrics)
    write_csv(COMPARATOR, [dict(Row_Type='Specimen') | row for row in comparators] + baseline_metrics)
    verified_predictions()
    receipt = dict(UTC=now(), Prediction_Lock_SHA256=sha(PREDICTION_LOCK),
         Prediction_SHA256=seal['Prediction_SHA256'], Read_Only_Archive_SHA256=pinned_paths(pins),
         Output_SHA256=pinned_paths({path: sha(path) for path in (PERFORMANCE, COMMON, COMPARATOR)}),
         Scored_N=sum(row['Runtime_Status'] == 'Predicted' for row in common),
         Exact_Common_N=sum(row['Status'] == 'Exact_Common_Specimen' for row in common),
         Matched_Control_N=sum(row['Status'] == 'Matched_Historical_Control' for row in comparators),
         Strict_Independent_Preknown_N=0, Inference_Outcome_Separation='Predictions sealed before experiment join',
         External_Labels_Used_For_Model_Selection=False, Fits=0)
    write_json(RECEIPT, receipt)
    print(f'P548 scored {receipt["Scored_N"]} predictions, paired {receipt["Exact_Common_N"]} with application '
          f'predictions and verified {receipt["Matched_Control_N"]} Neat controls by matched specimen.')


if __name__ == '__main__':
    score()
