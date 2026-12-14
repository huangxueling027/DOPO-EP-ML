"""Independently verify and serve equivalent S202 releases without fitting."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
B2 = RESULTS / 'V6_M07_P5_B2_CCI_Research_Model_Recovery_and_External_Evaluation'
sys.path.insert(0, str(B2))
import p539_s202 as native
import p539_s202_raw as resolver
from p5b2_common import FROZEN, ROOT, checked, dump, load, read, rel, sha

stable, raw = resolver.stable, resolver.raw
release = resolver.release
MANIFEST = HERE / 'P546_S202_Deployment_Manifest.json'
RAW_REPORT = HERE / 'P546_S202_Raw_Input_Runtime_Replay.csv'
EQUIVALENCE = HERE / 'P546_S202_Protocol_Equivalence_Check.csv'
EVIDENCE = HERE / 'P546_S202_Frozen_Training_Raw_Fixtures.json'
HISTORICAL = stable.ancestor.jf.HISTORICAL_BASELINE
ELIGIBILITY = FROZEN / 'V6_Final_Task_Eligibility.csv'
ROW_VALUES = FROZEN / 'V6_Final_Task_Feature_Values.csv'
SOURCE_REGISTRY = RESULTS / 'M03_CD_P1_Batch02' / 'Target_Evidence_Registry.csv'
DPDDM_ASSET = ROOT / 'revision/03_Revision_Tracker/Literature_Repository/01_Training_Database_Papers/DPDDM.pdf'
FS_SOURCE = 'DPDDM, PDF p.3 §2.3–2.4 and p.12 Table 1/footnote b'

# Each pair uses a frozen training key; these choices are based on documented test context.
FIXTURE_KEYS = {
    'FS_MPa': [('DOPO_EP_0540', 'DOPO_EP_0539'), ('DOPO_EP_0539', None)],
    'Delta_LOI': [('DOPO_EP_0002', 'DOPO_EP_0001'), ('DOPO_EP_0006', 'DOPO_EP_0005'),
                  ('DOPO_EP_0031', None)],
    'Delta_CY': [('DOPO_EP_0002', 'DOPO_EP_0001'), ('DOPO_EP_0006', 'DOPO_EP_0005'),
                 ('DOPO_EP_0031', None)],
}
PATHS = {'FS_MPa': ('R3', 'Fallback'), 'Delta_LOI': ('C',),
         'Delta_CY': ('C', 'D', 'Fallback')}
CHECKS = ('Training cohort and Group-B', 'Frozen candidate menu and five native inner folds',
          'Original selection rule and historical protocol identity', 'Original target definition and transforms',
          'Legal comparator strata and Neat isolation', 'Raw feature order and effective-role masks',
          'Fit-member-only numerical support', 'Actual raw routing and neutral missingness',
          'Signed serialization and reload', 'Physical anomaly flags and numerical stability')
RAW_FIELDS = ('Task', 'Record_ID', 'Probe_Type', 'Model_ID', 'Protocol_ID', 'Route', 'Spec_ID', 'Path',
              'Baseline_Tier', 'Measured_Comparator', 'Comparator_Record_ID', 'Delta_Definition_Control',
              'Target_Transform', 'Endpoint_Evidence', 'Endpoint_Condition_Record', 'Raw_Matrix_Max_Abs_Error',
              'Prepared_Matrix_Max_Abs_Error', 'Role_Masked_Column_Count', 'Support_Triggered_Cells',
              'Prediction', 'Frozen_Matrix_Prediction', 'Reload_Max_Abs_Error', 'Physical_Anomaly',
              'Status', 'Evidence')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic_csv(path, rows, columns=None):
    stage = path.with_suffix('.csv.tmp')
    pd.DataFrame(rows, columns=columns).to_csv(stage, index=False, encoding='utf-8-sig')
    stage.replace(path)


def compare(left, right, context, *, atol=1e-9):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    require(left.shape == right.shape, f'{context}: shape mismatch')
    agreement = np.isclose(left, right, rtol=1e-10, atol=atol, equal_nan=True)
    require(agreement.all(), f'{context} mismatch at positions {np.flatnonzero(~agreement)[:12].tolist()}')
    finite = np.isfinite(left) & np.isfinite(right)
    return float(np.max(np.abs(left[finite] - right[finite]), initial=0))


def data_tables(task):
    values, _, structures = release.fixtures.source_data()
    opts = dict(verify_integrity=True)
    return (
        values[values.Task.eq(task)].set_index('Record_ID', **opts), structures,
        read(ELIGIBILITY).set_index(['Task', 'Record_ID'], **opts),
        read(HISTORICAL).set_index(['Task', 'Record_ID'], **opts),
    )


def actual_endpoint(task, rid, record, payload):
    endpoint, method, required = resolver.ENDPOINTS[task]
    condition_record = json.loads(record.Conditions_JSON)
    actual = {key: (condition_record[key] if key == 'atmosphere' else float(condition_record[key]))
              for key in required}
    require(payload['conditions'] == actual, f'{task}/{rid}: frozen payload and signed test conditions differ')
    if task == 'Delta_CY':
        require(float(condition_record['temperature_C']) == 700, 'Delta_CY requires 700 °C')
        actual['temperature_C'] = 700
    require(record.Formal_Admission == 'Yes' and bool(record.Evidence), f'Missing formal endpoint evidence {task}/{rid}')
    return dict(evidence_id=f'{rel(ELIGIBILITY)}:{task}/{rid}', specimen_id=rid,
                method=method, unit=raw.UNITS[endpoint], conditions=actual)


def actual_comparator(task, data, hist, evidence, cid, formal):
    rid = evidence['specimen_id']
    tier = hist.Evidence_Stratum
    endpoint = resolver.ENDPOINTS[task][0]
    control = formal.loc[(endpoint, cid)]
    value = float(hist.Measured_Raw_Value)
    require(hist.Role == 'Modified' and hist.Prior_Protocol_Differences == ''
            and data.groups[rid] == data.groups[cid]
            and value == float(hist.Baseline_Value) == data.baseline.loc[rid],
            f'{task}/{rid}: ineligible native measured baseline')
    require(control.DOI == hist.DOI and control.Role == 'Neat', f'{task}/{rid}: control source/role mismatch')
    if task == 'FS_MPa':
        evidence_registry = read(SOURCE_REGISTRY).set_index('Evidence_ID', verify_integrity=True)
        target_evidence = evidence_registry.loc[formal.loc[(task, rid)].Evidence]
        control_evidence = evidence_registry.loc[control.Evidence]
        require(target_evidence.Method == control_evidence.Method == 'Flexural_Strength'
                and target_evidence.State == control_evidence.State == 'Usable'
                and target_evidence.DOI == control_evidence.DOI == hist.DOI
                and target_evidence.Asset_Path == control_evidence.Asset_Path == rel(DPDDM_ASSET)
                and target_evidence.Asset_SHA256 == control_evidence.Asset_SHA256
                and target_evidence.Locator == control_evidence.Locator
                and target_evidence.Method_Locator == control_evidence.Method_Locator
                and target_evidence.Conditions_JSON == control_evidence.Conditions_JSON
                and float(control_evidence.Value) == value
                and (rid, cid) == ('DOPO_EP_0540', 'DOPO_EP_0539')
                and (target_evidence.Sample, control_evidence.Sample) == ('EP-1', 'EP'),
                'DPDDM experiment/control evidence failed')
        checked(DPDDM_ASSET, control_evidence.Asset_SHA256)
        pair_ref = f'{rel(SOURCE_REGISTRY)}:{target_evidence.name}|{control_evidence.name} | {FS_SOURCE}'
    else:
        pair = formal.loc[(task, rid)]
        require(cid == hist.Baseline_Record_ID == pair.Baseline_Record_ID
                and float(pair.Baseline_Value) == value == float(control.Admitted_Value)
                and pair.Pair_Provenance == 'Prior_Qualified_Control_ID'
                and 'Prior_Qualified_Control_ID' == hist.Frozen_Delta_Pair_Provenance,
                f'{task}/{rid}: target-definition control and recorded comparator differ')
        endpoint_target = formal.loc[(endpoint, rid)]
        compare([float(endpoint_target.Admitted_Value) - value, float(pair.Admitted_Value)],
                [data.labels.loc[rid]] * 2, f'{task}/{rid}: modified minus independently measured control')
        pair_ref = f'{rel(ELIGIBILITY)}:{task}/{rid}, control {endpoint}/{cid} | {pair.Evidence}'
    return dict(evidence, evidence_id=pair_ref, control_id=cid, role='Neat',
                source_class='Independent_Measured', tier=tier, value=value, matched_resin=True,
                matched_curing=True, matched_test=True,
                measured_before_inference=tier == 'Strict_Preknown' and hist.Prior_Frozen_Pred_B == 'Yes')


def row_parity(data, rid, view, path, payload, endpoint, comparator):
    core, extra, fragments, baseline, tier = resolver.build(
        data.task, list(data.frames[view]), path, payload, endpoint, comparator)
    require(list(core) == list(data.frames[view]) and list(extra) == list(data.extras[path]),
            f'{data.task}/{rid}/{view}/{path}: source column order differs')
    require(set(fragments) == set(data.applicability), f'{data.task}/{rid}: role fragment schema differs')
    masked = stable.descriptor.mask_frame(core, fragments)
    max_error = max(
        compare(core.iloc[0], data.frames[view].loc[rid], f'{data.task}/{rid}/{view}/{path} core'),
        compare(extra.iloc[0], data.extras[path].loc[rid], f'{data.task}/{rid}/{view}/{path} J2'),
        compare(masked.iloc[0], data.masked[view].loc[rid], f'{data.task}/{rid}/{view}/{path} mask'),
        compare([baseline], [data.baseline.loc[rid]], f'{data.task}/{rid} baseline'),
        max(compare([values.iloc[0]], [data.applicability[role].loc[rid]],
                    f'{data.task}/{rid}/{role} fragments') for role, values in fragments.items()),
    )
    if tier == 'Unavailable' and 'J2_Baseline_Available' in extra:
        require(extra['J2_Baseline_Available'].iloc[0] == 0
                and np.isnan(extra['J2_Matched_Baseline'].iloc[0]),
                f'{data.task}/{rid}: unavailable baseline is not the frozen neutral state')
    count = int((core.notna() & masked.isna()).to_numpy().sum())
    return max_error, count


def prepare_fixtures(data):
    task = data.task
    source, structures, formal, historical = data_tables(task)
    output = []
    for rid, cid in FIXTURE_KEYS[task]:
        row = source.loc[rid]
        experiment = formal.loc[(task, rid)]
        hist = historical.loc[(task, rid)]
        payload = release.fixtures.to_payload(task, row, structures)
        endpoint = actual_endpoint(task, rid, experiment, payload)
        comparator = actual_comparator(task, data, hist, endpoint, cid, formal) if cid else None
        tier = data.strata.loc[rid]
        require(tier == hist.Evidence_Stratum == (comparator['tier'] if comparator else 'Unavailable'),
                f'{task}/{rid}: raw probe differs from frozen inference availability')
        if comparator is None and task.startswith('Delta_'):
            require(experiment.Pred_C_Baseline_As_Model_Input == 'Prohibited'
                    and bool(experiment.Baseline_Record_ID),
                    f'{task}/{rid}: missing separation between frozen delta definition and raw operands')
        results = [row_parity(data, rid, view, path, payload, endpoint, comparator)
                   for view in data.frames
                   for path in PATHS[task] if path != 'R3' or cid]
        output.append(dict(Task=task, Record_ID=rid, Tier=tier, Payload=payload, Endpoint=endpoint,
                           Comparator=comparator, Evidence_Condition_Record=experiment.Conditions_JSON,
                           Endpoint_Source=experiment.Evidence, Role_Masked_Column_Count=max(x[1] for x in results),
                           Delta_Definition_Control=experiment.Baseline_Record_ID,
                           Max_Absolute_Raw_Error=max(x[0] for x in results)))
    return output


def load_released(task, manifest=None):
    item = (load(MANIFEST) if manifest is None else manifest)['Tasks'][task]
    require(item['Status'] == 'Equivalent_Released', f'No verified equivalent S202 deployment for {task}')
    run = HERE / 'S202_Runs' / task / 'deployment_manifest.json'
    require(ROOT / item['Native_Manifest_Path'] == run, 'Native manifest is outside the task run')
    bundle = load(checked(run, item['Native_Manifest_SHA256']))
    require(bundle['Task'] == task and all(bundle[key] == item[key] for key in
            ('Model_ID', 'Plan_SHA256', 'Historical_OOF_Identity', 'Components'))
            and item['Protocol_ID'] == bundle['Historical_OOF_Identity'],
            f'{task}: released and signed native identities differ')
    return item, load_components(task, bundle)


def load_components(task, bundle):
    models = {}
    for role, item in bundle['Components'].items():
        path = ROOT / item['Model_Path']
        require(path == HERE / 'S202_Runs' / task / f'{role}.joblib',
                'Component is outside the verified task run')
        models[role] = stable.joblib.load(checked(path, item['Model_SHA256']))
    return models


def anomaly(task, prediction, comparator):
    require(np.isfinite(prediction), 'Raw prediction is nonfinite')
    if task == 'FS_MPa':
        return 'Negative_Flexural_Strength' if prediction < 0 else ''
    if abs(prediction) > 100:
        return 'Delta_Outside_Full_Physical_Range'
    if comparator is not None and not 0 <= comparator['value'] + prediction <= 100:
        return 'Absolute_Add_Back_Outside_Physical_Range'
    return ''


def predict_raw(task, payload, *, endpoint_evidence, comparator=None):
    item, models = load_released(task)
    prediction, branch, tier = resolver.predict(task, models, payload, endpoint_evidence, comparator)
    return dict(Task=task, Model_ID=item['Model_ID'], Protocol_ID=item['Protocol_ID'],
                Model_SHA256=item['Native_Manifest_SHA256'], Prediction=prediction, Route=branch, Baseline_Tier=tier,
                Physical_Anomaly=anomaly(task, prediction, comparator))


def review_selection(data, folds, folder, ready):
    from p5b3_supplement import event_checkpoint, supplemental_events
    task = data.task
    plan, caps, *_ = native.make_plan(data, folds)
    require(plan == ready.Plan_SHA256, f'{task}: independent signed P539 identity mismatch')
    require((len(data.labels), len({data.groups[rid] for rid in data.labels.index})) ==
            (int(ready.Training_Rows), int(ready.Group_B)), f'{task}: training scope differs')
    ledger = load(folder / 'fit_operations.json')
    original_events = ledger['Events']
    events = original_events + (supplemental_events() if task == 'Delta_CY' else [])
    completed = {event['Key']: event for event in events
                 if event['Kind'] == 'Estimator' and event['Status'] == 'Completed'}
    require(tuple(ledger['Caps']) == caps and len(original_events) <= caps[1]
            and sum(event['Kind'] == 'Estimator' for event in original_events) <= caps[0],
            f'{task}: unauthorized fit counts')
    blocks, seen = [], set()
    for n, (train, held) in enumerate(folds, 1):
        tape = load(folder / f'deployment_inner_{n}.json')
        require(tape['Training_IDs'] == train and tape['Validation_IDs'] == held
                and tape['Results'].keys() == data.case['Registry'].keys(), f'{task}/fold {n}: roster or menu changed')
        for candidate, spec in data.case['Registry'].items():
            result = tape['Results'][candidate]
            fit, validation = (stable.ancestor.scope_ids(spec, data.baseline, cohort) for cohort in (train, held))
            key = result['Fit_Signature']
            require(result['Status'] == 'Success' and result['Training_Used_IDs'] == fit
                    and result['Prediction_IDs'] == validation and len(result['Prediction']) == len(validation)
                    and np.isfinite(result['Prediction']).all() and key in completed and key not in seen,
                    f'{task}/fold {n}/{candidate}: invalid or unsigned prediction')
            event = completed[key]
            checkpoint = checked(event_checkpoint(folder,event),event['Checkpoint_SHA256'])
            with checkpoint.open('rb') as stream:
                receipt = json.loads(stream.readline())
                cached = stable.joblib.load(stream)
            require(receipt['Identity'] == ledger['Identity'] and receipt['Key'] == key
                    and receipt['Kind'] == 'Estimator' and receipt['Attempt'] == event['Attempt']
                    and cached == result, f'{task}/fold {n}/{candidate}: checkpoint and prediction tape differ')
            seen.add(key)
        blocks.append(tape)
    decisions, scores, options, _ = stable.ancestor.regression_decisions(
        data.case, blocks, data.labels, data.groups, data.baseline)
    decision = decisions[native.TASKS[task][0]]
    require(load(folder / 'selection.json') ==
            dict(Decision=decision, Native_Candidate_Scores=scores, Native_Integrated_Options=options),
            f'{task}: original inner rule does not reproduce selection')
    return plan, decision, completed, seen, Counter(event['Kind'] for event in events)


def prepared(model, frame, extra, fragments):
    masked = stable.descriptor.mask_frame(frame, fragments)
    core = model.prep['Selector'].transform(masked).loc[:, model.prep['Core_Columns']]
    columns = model.prep['Extra_Stats']
    used = pd.concat((core, stable.j.transform_extras(extra, columns)), axis=1)
    observed = stable.actual_observations(masked, extra, list(frame.index), list(used))
    return used, observed


def review_component(data, role, candidate, item, model, completed, seen):
    from p5b3_supplement import event_checkpoint
    task = data.task
    spec = data.case['Registry'][candidate]
    path, view, transform = (spec[key] for key in ('Path', 'View', 'Transform'))
    ids = stable.ancestor.scope_ids(spec, data.baseline, data.labels.index.tolist())
    frame, extra = data.frames[view].loc[ids], data.extras[path].loc[ids]
    key = item['Fit_Signature']
    require(item['Role'] == role and model.spec == item['Spec'] == spec and item['Fit_IDs'] == ids
            and key in completed and key not in seen and model.mode == 'mask_support' and not model.classified,
            f'{task}/{role}: full-roster fit identity or estimator ledger differs')
    event = completed[key]
    folder = HERE / 'S202_Runs' / task
    require(load(folder / f'{role}.json') == item,
            f'{task}/{role}: component sidecar differs from deployment manifest')
    checked(event_checkpoint(folder,event),event['Checkpoint_SHA256'])
    require(list(model.prep['Selector'].columns) == model.prep['source_columns'] == item['Input_Columns'] == list(frame)
            and item['Extra_Columns'] == list(extra) and 0 <= item['Native_Matrix_Replay_Max_Abs_Error'] <= 1e-10,
            f'{task}/{role}: input schema or native matrix replay differs')
    state = item['Target_State']
    require(state == model.state and (state['Path'], state['Transform'], state['Shrink']) ==
            (path, transform, float(spec.get('Shrink', 1.))) and np.isfinite(
                [value for value in state.values() if isinstance(value, (int, float))]).all(),
            f'{task}/{role}: target state differs')
    if path == 'R3':
        b, y = data.baseline.loc[ids].to_numpy(), data.labels.loc[ids].to_numpy()
        alpha = float(spec.get('Alpha', 8.))
        center, scale, intercept = b.mean(), b.std(), y.mean()
        scale = scale if scale > 1e-12 else 1.
        standard = (b - center) / scale
        slope = np.dot(standard, y - intercept) / (np.dot(standard, standard) + alpha)
        compare([state[k] for k in ('Alpha', 'Baseline_Center', 'Baseline_Scale', 'Intercept', 'Slope_Standardized')],
                [alpha, center, scale, intercept, slope], f'{task}/{role}: fit-only R3 affine state')
    if transform in ('asinh', 'relative'):
        base = data.baseline.loc[ids]
        local = data.labels.loc[ids] - stable.mechanisms._offset(base, path, state)
        values = np.abs(local if transform == 'asinh' else base)
        nonzero = values[values > 0]
        median = float(nonzero.median()) if len(nonzero) else 0.
        if transform == 'asinh':
            compare([state['Asinh_Scale']], [max(stable.mechanisms.MIN_SCALE, median)], f'{task}/{role}: asinh scale')
        else:
            compare([state['Relative_Floor']], [max(stable.mechanisms.MIN_SCALE, .05 * median)],
                    f'{task}/{role}: relative floor')
    raw_matrix, observed = prepared(model, frame, extra, data.applicability)
    require(list(raw_matrix) == item['Features'], f'{task}/{role}: feature order differs from model receipt')
    support = model.support.serialized()
    require(support == item['Support_Statistics'], f'{task}/{role}: recorded support differs from loaded model')
    possible = [name for name in filter(stable.continuous_column, raw_matrix)
                if observed[name].notna().any()]
    require(set(possible) == set(support), f'{task}/{role}: support feature set differs')
    for name, rule in support.items():
        values = raw_matrix.loc[observed[name].notna(), name]
        low, median, high = values.quantile([.25, .5, .75])
        scale = max((high - low) / stable.IQR_TO_SIGMA, stable.SCALE_FLOOR)
        compare([rule[k] for k in ('lower', 'upper', 'center', 'scale', 'n_observed')],
                [values.min(), values.max(), median, scale, len(values)], f'{task}/{role}/{name}: fit-only support')
    seen.add(key)


def probe_row(probe, **details):
    comparator = probe['Comparator'] or {}
    return dict(Task=probe['Task'], Record_ID=probe['Record_ID'], Probe_Type='Actual_Frozen_Training_Record',
                Baseline_Tier=probe['Tier'], Measured_Comparator=comparator.get('value'),
                Comparator_Record_ID=comparator.get('control_id'),
                Delta_Definition_Control=probe['Delta_Definition_Control'], Endpoint_Evidence=probe['Endpoint_Source'],
                Endpoint_Condition_Record=probe['Evidence_Condition_Record'],
                Raw_Matrix_Max_Abs_Error=probe['Max_Absolute_Raw_Error'],
                Role_Masked_Column_Count=probe['Role_Masked_Column_Count'], **details)


def replay(data, probe, bundle, models, reloaded):
    task, rid = data.task, probe['Record_ID']
    payload, endpoint, comparator = (probe[key] for key in ('Payload', 'Endpoint', 'Comparator'))
    forecast = resolver.predict(task, models, payload, endpoint, comparator)
    prediction, role, tier = forecast
    require(tier == probe['Tier'] and role ==
            ('Fallback' if tier == 'Unavailable' and task != 'Delta_LOI' else 'Primary'),
            f'{task}/{rid}: deployed resolver route differs from native contract')
    model = models[role]
    path, view, transform = (model.spec[key] for key in ('Path', 'View', 'Transform'))
    frame, extra, fragments, _, _ = resolver.build(
        task, model.prep['source_columns'], path, payload, endpoint, comparator)
    frozen_frame, frozen_extra = data.frames[view].loc[[rid]], data.extras[path].loc[[rid]]
    raw_matrix, obs = prepared(model, frame, extra, fragments)
    frozen_matrix, frozen_obs = prepared(model, frozen_frame, frozen_extra, data.applicability)
    matrix, events = model.support.apply(raw_matrix, obs)
    expected_matrix, _ = model.support.apply(frozen_matrix, frozen_obs)
    require(list(matrix) == list(expected_matrix) == bundle['Components'][role]['Features']
            and np.isfinite(matrix.to_numpy()).all(), f'{task}/{rid}: nonfinite or misordered estimator inputs')
    error = compare(matrix, expected_matrix, f'{task}/{rid}: actual and frozen estimator matrices')
    _, raw_scores, kind = stable.m.predict(model.estimator, np.ascontiguousarray(expected_matrix.to_numpy()), False)
    expected = stable.mechanisms.restore(model.spec, raw_scores, data.baseline.loc[[rid]], model.state)
    require(kind == 'original_units', f'{task}/{rid}: estimator does not return original unit contract')
    compare([prediction], expected, f'{task}/{rid}: actual prediction versus frozen independent prediction', atol=1e-8)
    repeat = resolver.predict(task, reloaded, payload, endpoint, comparator)
    require(repeat[1:] == forecast[1:], f'{task}/{rid}: reloaded route differs')
    reload_error = compare([repeat[0]], [prediction], f'{task}/{rid}: reloaded result', atol=1e-10)
    physical = anomaly(task, prediction, comparator)
    return probe_row(probe, Model_ID=bundle['Model_ID'], Protocol_ID=bundle['Historical_OOF_Identity'],
                     Route=role, Spec_ID=model.spec['ID'], Path=path, Target_Transform=transform,
                     Prepared_Matrix_Max_Abs_Error=error, Support_Triggered_Cells=len(events),
                     Prediction=prediction, Frozen_Matrix_Prediction=float(expected[0]),
                     Reload_Max_Abs_Error=reload_error, Physical_Anomaly=physical,
                     Status='Confirmed_Compliant', Evidence='Actual raw payload equals frozen source and estimator matrices')


def reject_inputs(data, probes, models):
    task = data.task
    matched = next(probe for probe in probes if probe['Comparator'])
    unavailable = next(probe for probe in probes if probe['Comparator'] is None)
    broken = (
        (matched['Payload'], matched['Endpoint'], dict(matched['Comparator'], value=float('inf'))),
        (matched['Payload'], matched['Endpoint'], dict(matched['Comparator'], control_id=matched['Record_ID'])),
        (matched['Payload'], dict(matched['Endpoint'], conditions={}), matched['Comparator']),
        (unavailable['Payload'], unavailable['Endpoint'], matched['Comparator']),
    )
    for payload, evidence, control in broken:
        try:
            resolver.predict(task, models, payload, evidence, control)
        except ValueError:
            continue
        raise ValueError(f'{task}: an invalid raw comparator or condition reached the model')
    for bad in (float('inf'), float('nan')):
        try:
            anomaly(task, bad, None)
        except ValueError:
            continue
        raise ValueError(f'{task}: nonfinite output passed physical validation')


def accept(prefit=False):
    readiness = read(B2 / 'P539_S202_Execution_Readiness.csv').set_index('Task', verify_integrity=True)
    tasks, checks, rows, fixture_book = {}, [], [], {}
    for task in native.TASKS:
        ready = readiness.loc[task]
        folder = HERE / 'S202_Runs' / task
        source = folder / 'deployment_manifest.json'
        proposal = folder / 'single_task_reevaluation_proposal.json'
        item = dict(Task=task, Protocol_ID=ready.Protocol_ID, Plan_SHA256=ready.Plan_SHA256,
                    Historical_OOF_Identity=ready.Protocol_ID, Status='No_Equivalent_Release')
        tasks[task] = item
        proofs = {}
        try:
            data, folds = native.inputs(task)
            proofs[0] = 'P539 inputs verify the frozen ordered cohort, all comparator strata and P514 group-isolated memberships.'
            probes = prepare_fixtures(data)
            fixture_book[task] = probes
            proofs[4] = 'Native stratum identity checked against historical evidence; Neat carries no target or comparator.'
            proofs[5] = 'Frozen inputs, reconstructed ordered raw and J2 matrices, role fragment counts and masked tables agree.'
            if prefit:
                print(task, [(p['Record_ID'], p['Tier'], p['Max_Absolute_Raw_Error']) for p in probes], flush=True)
                continue
            if (folder / 'selection.json').is_file():
                plan, decision, completed, seen, counts = review_selection(data, folds, folder, ready)
                proofs[1] = 'All five Group-B scopes, frozen candidates and signed result checkpoints independently verified.'
                active = native.route(task, decision)
                proofs[2] = f'Frozen program reselects {decision["Recipe"]} {active}; historical route gate passes.'
            if not source.is_file():
                item['Reason'] = 'Awaiting the signed native full-cohort artifact.'
                failure = folder / 'Execution_Error.json'
                primary = folder / 'Primary.json'
                if failure.is_file():
                    failed = load(failure)
                    require(failed['Plan_SHA256'] == plan and failed['Charged_Operations'] == dict(counts),
                            f'{task}: execution-error receipt does not match persisted accounting')
                    item['Execution_Error_Path'] = rel(failure)
                    item['Reason'] = failed['Error']
                    if primary.is_file():
                        receipt = load(primary)
                        partial = load_components(task, dict(Components={'Primary':receipt}))['Primary']
                        review_component(data, 'Primary', active['Primary'], receipt, partial, completed, seen)
                        require(seen == set(completed), f'{task}: partial estimator inventory does not reconcile')
                        item.update(Partial_Primary_SHA256=receipt['Model_SHA256'],
                                    Partial_Primary_Receipt=rel(primary),
                                    Reason=f'{failed["Error"]}. Native {decision["Selected_Arm"]} selected. '
                                           f'Primary {active["Primary"]} verified. '
                                           f'Required full-roster fallback {active["Fallback"]} is not fitted.')
                rows.extend(probe_row(p, Status='Missing_Evidence', Evidence=item['Reason']) for p in probes)
                continue
            bundle = load(source)
            require(bundle['Task'] == task and bundle['Plan_SHA256'] == plan
                    and bundle['Historical_OOF_Identity'] == ready.Protocol_ID
                    and bundle['Model_ID'] == f'V6_M07_S202_FULL_{task}_{plan[:12]}'
                    and bundle['Decision'] == decision and bundle['Components'].keys() == active.keys()
                    and bundle['Actual_Operations'] == dict(counts)
                    and bundle['Actual_Conservative_Units'] == sum(counts.values()),
                    f'{task}: native signed bundle differs from reconstructed protocol')
            models, reloaded = load_components(task, bundle), load_components(task, bundle)
            for role, cid in active.items():
                review_component(data, role, cid, bundle['Components'][role], models[role], completed, seen)
            require(seen == set(completed), f'{task}: estimator checkpoint inventory has an unbound key')
            proofs[3] = 'Frozen original-unit definition and fitted inverse target state checked, including affine/asinh/relative if selected.'
            proofs[6] = 'Component support min/max/median/IQR/count independently traced to fitted rows and observed values.'
            task_rows = [replay(data, probe, bundle, models, reloaded) for probe in probes]
            reject_inputs(data, probes, models)
            rows.extend(task_rows)
            proofs[7] = 'Actual historical/preknown and unavailable routes independently replayed where present; neutral J2 missing values retained.'
            proofs[8] = 'Joblib model SHA-256, role receipt, independent reload and native prediction parity verified.'
            proofs[9] = 'Estimator matrices and predictions finite; physically impossible values flagged without clipping; malformed inputs rejected.'
            item.update(Status='Equivalent_Released', Reason='Real raw input, native selection, component, and reload gates passed.',
                        Model_ID=bundle['Model_ID'], Native_Manifest_Path=rel(source), Native_Manifest_SHA256=sha(source),
                        Components=bundle['Components'])
        except (ValueError, KeyError, IndexError, TypeError, OSError, ArithmeticError) as exc:
            if prefit:
                raise
            expected_identity_hold = proposal.is_file() and str(exc).startswith('Protocol identity changed:')
            item['Reason'] = f'{type(exc).__name__}: {exc}'
            if expected_identity_hold:
                item['Reason'] += f' See {rel(proposal)}.'
                item['Reevaluation_Proposal_Path'] = rel(proposal)
            status = 'Not_Applicable' if expected_identity_hold else 'Confirmed_Issue'
            rows.extend(probe_row(p, Status=status, Evidence=item['Reason']) for p in fixture_book.get(task, []))
        finally:
            if not prefit:
                for index, check in enumerate(CHECKS):
                    status = 'Confirmed_Compliant' if index in proofs else 'Missing_Evidence'
                    if index not in proofs and 'Reevaluation_Proposal_Path' in item:
                        status = 'Confirmed_Issue' if index == 2 else 'Not_Applicable'
                    elif index not in proofs and item.get('Reason', '').startswith(('ValueError:', 'KeyError:')):
                        status = 'Confirmed_Issue'
                    checks.append(dict(Task=task, Check=check, Status=status,
                                       Evidence=proofs.get(index, item.get('Reason', ''))))
                print(task, item['Status'], item.get('Reason'), flush=True)
    evidence_inputs = [HISTORICAL, ELIGIBILITY, ROW_VALUES, SOURCE_REGISTRY, DPDDM_ASSET]
    dump(EVIDENCE, dict(Inputs={rel(path): sha(path) for path in evidence_inputs}, Tasks=fixture_book))
    if not prefit:
        atomic_csv(EQUIVALENCE, checks)
        atomic_csv(RAW_REPORT, rows, RAW_FIELDS)
        dump(MANIFEST, dict(Stage='P546', Protocol_Runtime=rel(Path(__file__).resolve()),
                            Protocol_Runtime_SHA256=sha(Path(__file__)),
                            Runtime_Replay_SHA256=sha(RAW_REPORT), Equivalence_SHA256=sha(EQUIVALENCE),
                            Raw_Evidence_SHA256=sha(EVIDENCE), Tasks=tasks))
    return tasks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefit', action='store_true', help='only validate the real frozen input evidence')
    with threadpool_limits(limits=1):
        accept(prefit=parser.parse_args().prefit)
