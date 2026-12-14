"""Target-free eligibility and inference. Run the independent scorer after sealing."""
import argparse
from collections import Counter
import csv as csv_module
from datetime import datetime, timezone
import hashlib
import json
import math

from p5b1_common import HERE, ROOT, P4, P5A, RESULTS, csv, dump, load, rel, sha

M07P1 = RESULTS / 'V6_M07_P1_External_Evidence_Recovery'
MANUAL = ROOT / ('revision/03_Revision_Tracker/M07_External_Validation_Evidence/'
                 '02_Manual_Review/External_Validation_V6_Manual_Review.xlsx')
P4_PREDICTIONS = P4 / 'P405_Final_External_Predictions.csv'
PREFLIGHT = HERE / 'P516_B1_External_Preflight.json'
ELIGIBILITY = HERE / 'P516_B1_External_Input_Eligibility.csv'
INPUTS = HERE / 'P516_B1_External_Frozen_Inputs.json'
INPUT_SEAL = HERE / 'P516_B1_External_Input_Lock.json'
PREDICTIONS = HERE / 'P517_B1_External_Predictions.csv'
PREDICTION_SEAL = HERE / 'P517_B1_External_Prediction_Lock.json'
MANIFEST = HERE / 'P513_Research_Model_Deployment_Manifest.json'
UNIT = {'LOI': 'vol%', 'Tg': '°C', 'Char_yield': 'wt%', 'PHRR': 'kW/m²',
        'THR': 'MJ/m²', 'UL94_V0': 'binary V-0'}
BASE_TASK = {'Delta_PHRR': 'PHRR', 'Delta_THR': 'THR'}
CONTROL_COLUMNS = {'LOI': 'LOI', 'Char_yield': 'TGA_char_yield_pct',
                   'PHRR': 'PHRR_kW_m2', 'THR': 'THR_MJ_m2'}
ROSTER = {'LOI': (23, 7), 'Tg': (3, 1), 'Char_yield': (5, 2),
          'Delta_PHRR': (7, 0), 'Delta_THR': (7, 0), 'UL94_V0': (0, 30)}
UL_MODEL = 'V6_HC05_P1_Pred-A_UL94_HC04_Selected_Fusion_v1'
UL_HASH = '02172f34af3746d822445c10cf3226cb36a430cd5f7231734b6c17ffa3fb9a01'
UL_PROTOCOL = 'HC04|UL94_V0|-|Selected_Fusion'
UL_SCORE_KIND = 'HC04_Group_Held_Sigmoid_Then_Fusion'
PAYLOAD_FIELDS = {'material_role', 'loading_wt_pct', 'main', 'co', 'curing', 'conditions',
                  'preparation', 'curing_class', 'cure_temp_c'}
CONDITIONS = {'Thickness_mm': 'thickness_mm', 'Cone_Flux': 'flux_kW_m2', 'Atmosphere': 'atmosphere',
              'Ramp_C_min': 'ramp_C_min', 'thickness_mm': 'thickness_mm', 'frequency_Hz': 'frequency_Hz',
              'mode': 'mode', 'ramp_C_min': 'ramp_C_min'}


def now():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(obj):
    return hashlib.sha256(compact(obj).encode('utf-8')).hexdigest()


def safe(path):
    relative = path.relative_to(ROOT)
    require('..' not in relative.parts, f'Invalid workspace path: {path}')
    node = ROOT
    for part in relative.parts:
        node = node / part
        require(not (node.is_symlink() or node.is_junction()), f'Linked workspace input: {node}')
    require(node.is_file(), f'Missing workspace input: {node}')
    return node


def csv_rows(path):
    with safe(path).open(encoding='utf-8-sig', newline='') as handle:
        for line, row in enumerate(csv_module.DictReader(handle), 2):
            yield line, row


def archive(path, pins):
    if path.is_relative_to(P4):
        registry = P4 / 'Artifacts_SHA256.csv'
    elif path.is_relative_to(P5A):
        registry = P5A / 'P5A_Artifacts_SHA256.csv'
    else:
        registry = M07P1 / 'M07P1_Artifacts_SHA256.csv'
    matches = [row for _, row in csv_rows(registry) if row['Path'] == rel(path)]
    require(len(matches) == 1, f'Historical signature absent: {path}')
    proof, = matches
    require(sha(safe(path)) == proof['SHA256'] and path.stat().st_size == int(proof['Bytes']),
            f'Historical artifact changed: {path}')
    pins[registry], pins[path] = sha(safe(registry)), proof['SHA256']
    return path


def archive_payloads(pins):
    result = {}
    sources = [(M07P1 / 'M07P105_V6_External_Input_Registry.csv', 'Payload'),
               (P4 / 'P402_PreInference_Admission.csv', 'Payload_JSON'),
               (P4 / 'P403_DDMP_Target_Free_Payloads.json', 'Payload')]
    for path, field in sources:
        archive(path, pins)
        items = enumerate(load(path), 1) if path.suffix == '.json' else csv_rows(path)
        for line, row in items:
            if not row[field] or row['Task'] not in {*ROSTER, *BASE_TASK.values()}:
                continue
            payload = json.loads(row[field]) if isinstance(row[field], str) else row[field]
            measured_hash = row['Input_SHA256']
            require(digest(payload) == measured_hash and set(payload) <= PAYLOAD_FIELDS,
                    f'Invalid target-free payload {rel(path)}:{line}')
            key = row['Record_ID'], row['Task']
            require(key not in result or result[key][0] == payload, f'Conflicting raw evidence {key}')
            result[key] = payload, measured_hash, f'{rel(path)}:{line}'
    return result


def project_controls(permitted, pins):
    """Project only selected cells of distinct matched Neat controls from experimental receipts."""
    from openpyxl import load_workbook

    result = {}
    freeze = archive(M07P1 / 'M07P108_Input_And_Analysis_Freeze.json', pins)
    pins[MANUAL] = load(freeze)['Source_Pins'][rel(MANUAL)]
    require(sha(safe(MANUAL)) == pins[MANUAL], 'Signed P1 experimental workbook changed')
    workbook = load_workbook(MANUAL, read_only=True, data_only=True)
    try:
        raw = iter(workbook['Sheet1'].values)
        headers = {field: i for i, field in enumerate(next(raw)) if field}
        by_control = {}
        for control, endpoint in permitted:
            if control != 'DDMP_EP0':
                by_control.setdefault(control, set()).add(endpoint)
        for row in raw:
            control = row[headers['Record_ID']]
            for endpoint in sorted(by_control.get(control, ())):
                require(float(row[headers['Standardized_total_FR_wt_pct']]) == 0, f'Non-Neat control {control}')
                if endpoint == 'Char_yield':
                    require(float(row[headers['TGA_char_temp_C']]) == 700, f'Non-CY700 control {control}')
                field = CONTROL_COLUMNS[endpoint]
                result[control, endpoint] = (float(row[headers[field]]), UNIT[endpoint],
                                             f'{rel(MANUAL)}#Sheet1:{control}:{field}')
    finally:
        workbook.close()
    ddmp = archive(P4 / 'P403_DDMP_Experimental_Evidence.csv', pins)
    for line, row in csv_rows(ddmp):
        key = row['Record_ID'], row['Task']
        if key in permitted and key[0] == 'DDMP_EP0':
            require(row['Is_Neat'] == 'True' and row['Label_Audit_Status'] == 'Confirmed_Compliant',
                    f'Unverified DDMP control {key}')
            require(key[1] != 'Tg' or row['Experimental_Method'].startswith('DMA'), 'Non-DMA DDMP control')
            result[key] = float(row['Observed']), row['Observed_Unit'], f'{rel(ddmp)}:{line}:{row["Label_Locator"]}'
    require(result.keys() == permitted, 'Control projection differs from predeclared whitelist')
    return result


def source_conditions(row):
    raw = json.loads(row['Conditions_JSON'])
    result = {}
    for key, name in CONDITIONS.items():
        if raw.get(key) not in (None, ''):
            result[name] = raw[key] if name in ('mode', 'atmosphere') else float(raw[key])
    return raw, result


def prepare():
    pins = {}
    row_path = archive(P5A / 'P505_External_Task_Scenario_Eligibility.csv', pins)
    pair_path = archive(P5A / 'P505_External_Matched_Baseline_Registry.csv', pins)
    archive(P5A / 'P506_Predeclared_External_Evaluation_Contract.md', pins)
    metadata = {(row['Record_ID'], row['Task']): (line, row) for line, row in csv_rows(row_path)}
    keys = [key for key, (_, row) in metadata.items()
            if key[1] in ROSTER and row['P5B_Potential_Before_Guards'] == 'True']
    pairs = {(row['Record_ID'], row['Task']): (line, row) for line, row in csv_rows(pair_path)
             if row['Verified_Comparator_Usable_Before_Exact_Research_Guard'] == 'True'}
    permitted = {(pairs[key][1]['Candidate_Neat_Record_ID'], pairs[key][1]['Underlying_Absolute_Task'])
                 for key in keys if key in pairs}
    control_values = project_controls(permitted, pins)
    payloads = archive_payloads(pins)
    specimens = archive(M07P1 / 'M07P102_Specimen_Evidence_Registry.csv', pins)
    methods = {row['Record_ID']: row['Tg_Reported_Method'] for _, row in csv_rows(specimens)}
    ddmp = archive(P4 / 'P403_DDMP_PreInference_Admission.csv', pins)
    methods.update({row['Record_ID']: row['Experiment_Method'] for _, row in csv_rows(ddmp) if row['Task'] == 'Tg'})
    exposure = archive(P4 / 'P404_Final_External_Exposure_Registry.csv', pins)
    contact = {row['Record_ID']: {field: row[field] for field in ('Development_Independent', 'Evaluation_History')}
               for _, row in csv_rows(exposure)}
    rows = []
    for key in keys:
        rid, task = key
        endpoint = BASE_TASK.get(task, task)
        line, source = metadata[key]
        payload, payload_hash, payload_locator = payloads[key]
        source_raw, normalized = source_conditions(source)
        require(payload['conditions'] == normalized and digest(payload) == payload_hash,
                f'Conflicting actual conditions or raw payload hash {key}')
        neat = source['Material_Role'] == 'Neat_Zero'
        require(neat == (payload['material_role'] == 'Neat') == (float(source['Loading_wt_pct']) == 0)
                and float(source['Loading_wt_pct']) == payload['loading_wt_pct']
                and source['Actual_Main_Canonical_SMILES'] == payload['main'].get('smiles', ''),
                f'Conflicting material and formulation {key}')
        require(source['Strict_Independent_Preknown_Eligible'] == 'False', f'Unexpected strict prediction claim {key}')
        locator = f'{source["Source_File"]}#{source["Source_Locator"]}'
        endpoint_evidence = None
        missing = []
        if task == 'Tg':
            require(methods[rid].startswith('DMA'), f'Incompatible Tg modality {key}')
            endpoint_evidence = {'method': 'DMA', 'evidence_id': locator}
        if task == 'Char_yield':
            require(float(source_raw['Reported_Char_Temp_C']) == 700 and {'atmosphere', 'ramp_C_min'} <= normalized.keys(),
                    f'Incompatible CY700 endpoint or missing actual conditions {key}')
            endpoint_evidence = {'method': 'TGA', 'temperature_C': 700, 'evidence_id': locator}
        if task in BASE_TASK:
            require({'flux_kW_m2', 'thickness_mm'} <= normalized.keys(), f'Missing required actual cone condition {key}')
        if task == 'LOI' and not normalized:
            missing.append('LOI thickness and standard absent; historical shared series evidence only')
        comparator = None
        pair_evidence = ''
        control_receipt = ''
        if key in pairs:
            pair_line, pair = pairs[key]
            control = pair['Candidate_Neat_Record_ID']
            _, ctrl = metadata[control, endpoint]
            ctrl_raw, ctrl_normalized = source_conditions(ctrl)
            control_payload = payloads[control, endpoint][0]
            require(not neat and control != rid and control == source['Matched_Neat_Record_ID']
                    and ctrl['Material_Role'] == 'Neat_Zero' and ctrl['Loading_wt_pct'] in ('0', '0.0')
                    and ctrl_raw == source_raw and ctrl_normalized == normalized
                    and all(ctrl[field] == source[field] for field in ('Source_ID', 'DOI', 'Series_ID', 'Matrix', 'Hardener', 'Cure_Schedule'))
                    and all(control_payload[field] == payload[field] for field in ('curing', 'cure_temp_c'))
                    and pair['Strict_Independent_Preknown_Proof'] == 'False'
                    and pair['Historical_Not_Prospective_Contract'] == 'True', f'Mismatched measured control {key}')
            value, unit, control_receipt = control_values[control, endpoint]
            require(unit == pair['Control_Label_Units'] == UNIT[endpoint], f'Measured control unit mismatch {key}')
            pair_evidence = f'{rel(pair_path)}:{pair_line}; {pair["Matching_Evidence"]}'
            comparator = dict(value=value, endpoint=endpoint, unit=unit, evidence_id=f'{control_receipt}; {pair_evidence}',
                              control_id=control, specimen_id=rid, matched_conditions=normalized,
                              tier='Historical_Conditional', conditions_verified=True)
        require((comparator is not None) == bool(source['Matched_Neat_Record_ID']) and
                (task not in BASE_TASK or comparator is not None), f'Pair eligibility disagreement {key}')
        scene = 'Exact_UL94_Reuse' if task == 'UL94_V0' else (
            'Historical_Conditional' if comparator else 'No_Measured_Fallback')
        rows.append({field: source[field] for field in ('Record_ID', 'Task', 'Source_ID', 'DOI', 'Series_ID', 'Matrix',
                    'Hardener', 'Formulation', 'Cure_Schedule', 'Source_Independence', 'Sample_Independence')} | dict(
            Research_Scenario=scene, Research_Protocol_ID=source['Final_Research_Model_ID'],
            Application_Model_ID=source['Current_P104_Model_ID'], Application_Scenario=source['Current_P104_Scenario'],
            Payload=payload, Raw_Input_SHA256=payload_hash, Raw_Input_Receipt=payload_locator,
            Endpoint_Evidence=endpoint_evidence, Source_Test_Conditions=source_raw, Endpoint_Unit=UNIT[endpoint],
            Comparator=comparator, Control_Value_Receipt=control_receipt, Comparator_Pair_Evidence=pair_evidence,
            Strict_Independent_Preknown=False, Blind_Prospective_Claim=False, Positive_Loading=not neat,
            Missing_Scalar_Conditions=missing, Source_Evidence=locator, P505_Receipt=f'{rel(row_path)}:{line}',
            Preparation_Status='Eligible_For_Exact_Runtime' if task != 'UL94_V0' else 'Eligible_For_Exact_Reuse',
            **contact[rid]))
    require(len(rows) == 85 and len({row['Record_ID'] for row in rows}) == 30 and
            len({row['DOI'] for row in rows}) == 7, 'P505 roster dimensions changed')
    for task, (conditional, other) in ROSTER.items():
        counts = Counter(bool(row['Comparator']) for row in rows if row['Task'] == task)
        require((counts[True], counts[False]) == (conditional, other), f'P505 scenario counts changed {task}')
    return rows, pins


def classifier_receipts():
    pins = {}
    picks = {}
    archives = [M07P1 / 'M07P108_Model_Outputs_PreScore.csv', P4 / 'P402_PreScore_Predictions.csv',
                P4 / 'P403_DDMP_Predictions_PreScore.csv']
    for path in archives:
        for line, row in csv_rows(archive(path, pins)):
            if row['Task'] != 'UL94_V0' or row['Scenario'] != 'Pred-A' or row['Runtime_Status'] != 'Predicted':
                continue
            rid = row['Record_ID']
            require(rid not in picks and row['Model_ID'] == UL_MODEL, f'Conflicting inherited classifier {rid}')
            picks[rid] = {k: row.get(k, '') for k in ('Prediction', 'Probability_Positive', 'Score_Kind',
                          'Threshold', 'Protocol_ID', 'Lower', 'Upper', 'Input_SHA256')} | {'Receipt': f'{rel(path)}:{line}'}
    require(len(picks) == 30, 'Incomplete inherited classifier roster')
    return picks, pins


def pinned_paths(pins):
    return {rel(path): checksum for path, checksum in sorted(pins.items())}


def preflight():
    rows, sources = prepare()
    picks, classifier_sources = classifier_receipts()
    require(all(picks[row['Record_ID']]['Input_SHA256'] == row['Raw_Input_SHA256']
                for row in rows if row['Task'] == 'UL94_V0'), 'Inherited UL94 payload hashes differ')
    record = dict(Inputs_Prechecked=len(rows), Source_Count=len({row['DOI'] for row in rows}),
                  Specimen_Count=len({row['Record_ID'] for row in rows}), Measured_Paired_Keys=sum(bool(row['Comparator']) for row in rows),
                  Strict_Independent_Preknown=0, External_Outcome_Columns_Used=False, Fits=0,
                  Archived_Source_SHA256=pinned_paths(sources | classifier_sources),
                  Target_Free_Input_Digest=digest(rows),
                  Key_Eligibility=[{field: row[field] for field in ('Record_ID', 'Task', 'Source_ID', 'Research_Scenario',
                                   'Raw_Input_SHA256', 'Missing_Scalar_Conditions')} for row in rows])
    if PREFLIGHT.is_file():
        require(load(safe(PREFLIGHT)) == record, 'Existing target-free preflight receipt changed')
    else:
        dump(PREFLIGHT, record)
    return record


def verified_pins(pins):
    for path, checksum in pins.items():
        require(sha(safe(ROOT / path)) == checksum, f'Locked dependency changed: {path}')


def model_pins(manifest):
    pins = {MANIFEST: sha(safe(MANIFEST))}
    freeze = HERE / 'P511_Training_Freeze.json'
    pins[freeze] = manifest['Freeze_SHA256']
    for task in ROSTER:
        item = manifest['Tasks'][task]
        if item['Status'] not in ('Equivalent_Released', 'Exact_Reuse'):
            continue
        bundle_path = safe(ROOT / item['Bundle_Path'])
        require(sha(bundle_path) == item['Bundle_SHA256'], f'Release bundle changed for {task}')
        pins[bundle_path] = item['Bundle_SHA256']
        for component in load(bundle_path)['Components']:
            for entry in (component, component.get('Calibrator', {})):
                if 'Model_Path' in entry:
                    pins[ROOT / entry['Model_Path']] = entry['Model_SHA256']
    for name in ('p5b1_external.py', 'p5b1_external_score.py', 'p5b1_recovery.py', 'p5b1_raw.py', 'p5b1_common.py'):
        path = HERE / name
        pins[path] = sha(safe(path))
    verified_pins(pinned_paths(pins))
    return pins


def eligibility_view(row, artifact):
    comparator = row['Comparator'] or {}
    return {k: row[k] for k in ('Record_ID', 'Task', 'Source_ID', 'DOI', 'Series_ID', 'Research_Scenario',
            'Research_Protocol_ID', 'Endpoint_Unit', 'Positive_Loading', 'Matrix', 'Hardener', 'Formulation',
            'Cure_Schedule', 'Raw_Input_SHA256', 'Raw_Input_Receipt', 'Control_Value_Receipt', 'Comparator_Pair_Evidence',
            'Source_Evidence', 'P505_Receipt', 'Source_Independence', 'Sample_Independence', 'Development_Independent',
            'Evaluation_History', 'Strict_Independent_Preknown', 'Blind_Prospective_Claim', 'Preparation_Status')} | dict(
        Loading_wt_pct=row['Payload']['loading_wt_pct'],
        Raw_Payload_JSON=compact(row['Payload']), Endpoint_Evidence_JSON=compact(row['Endpoint_Evidence']),
        Source_Test_Conditions_JSON=compact(row['Source_Test_Conditions']),
        Missing_Scalar_Conditions='; '.join(row['Missing_Scalar_Conditions']),
        Control_Record_ID=comparator.get('control_id', ''), Control_Measurement=comparator.get('value', ''),
        Delta_Label_Coupled_With_Control=row['Task'] in BASE_TASK,
        Model_Release_Status=artifact['Status'], Model_Release_Reason=artifact.get('Reason', ''),
        Input_Record_SHA256=digest(row))


def freeze_inputs():
    if INPUT_SEAL.is_file():
        return verified_inputs()
    manifest = load(safe(MANIFEST))
    model = model_pins(manifest)
    rows, sources = prepare()
    picks, cls_sources = classifier_receipts()
    if PREFLIGHT.is_file():
        existing_preflight = load(safe(PREFLIGHT))
        require(existing_preflight['Target_Free_Input_Digest'] == digest(rows) and
                existing_preflight['Archived_Source_SHA256'] == pinned_paths(sources | cls_sources),
                'Final model-bound inputs differ from the target-free preflight')
        sources[PREFLIGHT] = sha(PREFLIGHT)
    existing = manifest['Tasks']['UL94_V0']
    require((existing['Status'], existing['Model_ID'], existing['Bundle_SHA256'], existing['Protocol_ID']) ==
            ('Exact_Reuse', UL_MODEL, UL_HASH, UL_PROTOCOL), 'No identical frozen UL94 release')
    threshold = load(ROOT / existing['Bundle_Path'])['Threshold']
    require(threshold == 0.5, 'Inherited classifier threshold changed')
    for original in picks.values():
        original['Threshold'] = original['Threshold'] or threshold
        original['Score_Kind'] = original['Score_Kind'] or UL_SCORE_KIND
    require(all(manifest['Tasks'][r['Task']]['Protocol_ID'] == r['Research_Protocol_ID'] for r in rows),
            'Experimental contract and model protocol differ')
    csv(ELIGIBILITY.name, [eligibility_view(row, manifest['Tasks'][row['Task']]) for row in rows])
    dump(INPUTS, {'Rows': rows, 'Exact_UL94_PreScore_Reuse': picks})
    pinned = model | sources | cls_sources | {INPUTS: sha(INPUTS), ELIGIBILITY: sha(ELIGIBILITY)}
    dump(INPUT_SEAL, dict(UTC=now(), Input_Count=len(rows), New_Potential_Keys=55, Exact_UL94_Keys=30,
                          Independent_Preknown_Count=0, Observation_Or_Error_Columns_Accessed=False,
                          Measured_Control_Read_Boundary='Only whitelist distinct same-series Neat endpoint measurements',
                          Model_And_Input_SHA256=pinned_paths(pinned),
                          Scope='Retrospective external source cohort with earlier label and error contact'))
    return verified_inputs()


def verified_inputs():
    seal = load(safe(INPUT_SEAL))
    require(seal['Observation_Or_Error_Columns_Accessed'] is False and seal['Input_Count'] == 85,
            'Input seal is not the locked target-free cohort')
    verified_pins(seal['Model_And_Input_SHA256'])
    return load(INPUTS), load(MANIFEST)


def prediction_row(row, registration, classifier, predictor):
    key = row['Record_ID'], row['Task']
    model_hash = registration.get('Bundle_SHA256', '')
    info = {field: row[field] for field in ('Record_ID', 'Task', 'Source_ID', 'DOI', 'Series_ID', 'Research_Scenario',
            'Endpoint_Unit', 'Positive_Loading', 'Raw_Input_SHA256', 'Strict_Independent_Preknown', 'Blind_Prospective_Claim')}
    info.update(Model_ID=registration.get('Model_ID', ''), Protocol_ID=registration['Protocol_ID'],
                Model_SHA256=model_hash, Input_Record_SHA256=digest(row), Prediction='', Route='', Runtime_Reason='',
                Runtime_Status='', Component_SHA256='', Path='', Probability_Positive='', Score_Kind='', Threshold='',
                Lower='', Upper='', Interval_Status='', AD_Status='', Prediction_Receipt='', Inherited_Evaluation_Protocol_ID='',
                Baseline_Tier='Historical_Conditional' if row['Comparator'] else 'Unavailable')
    if key[1] == 'UL94_V0':
        original = classifier[key[0]]
        require(original['Input_SHA256'] == row['Raw_Input_SHA256'], f'Inherited classifier input changed {key}')
        require(float(original['Threshold']) == 0.5 and 0 <= float(original['Probability_Positive']) <= 1 and
                float(original['Prediction']) == (float(original['Probability_Positive']) >= 0.5),
                f'Inherited classifier scores changed {key}')
        info.update({k: original[k] for k in ('Prediction', 'Probability_Positive', 'Score_Kind', 'Threshold', 'Lower', 'Upper')})
        return info | dict(Runtime_Status='Inherited_Exact_UL94', Prediction_Receipt=original['Receipt'],
                           Inherited_Evaluation_Protocol_ID=original['Protocol_ID'], Interval_Status='Inherited_P4', AD_Status='Inherited_P4')
    if registration['Status'] != 'Equivalent_Released':
        return info | dict(Runtime_Status='Held_Model_Equivalence', Runtime_Reason=registration.get('Reason') or registration['Status'])
    try:
        result = predictor(key[1], row['Payload'], comparator=row['Comparator'], endpoint_evidence=row['Endpoint_Evidence'])
    except ValueError as exc:
        return info | dict(Runtime_Status='Held_Exact_Runtime_Guard', Runtime_Reason=str(exc))
    require(all(result[field] == info[field] for field in ('Model_ID', 'Protocol_ID', 'Model_SHA256', 'Baseline_Tier')),
            f'Unexpected model or comparator route {key}')
    require(math.isfinite(result['Prediction']), f'Prediction is not finite {key}')
    return info | result | dict(Runtime_Status='Predicted', Prediction_Receipt='P513 exact runtime on locked raw input')


def seal_predictions():
    if PREDICTION_SEAL.is_file():
        return verified_predictions()
    inputs, manifest = freeze_inputs()
    from p5b1_recovery import predict_raw

    rows = [prediction_row(row, manifest['Tasks'][row['Task']], inputs['Exact_UL94_PreScore_Reuse'], predict_raw)
            for row in inputs['Rows']]
    csv(PREDICTIONS.name, rows)
    dump(PREDICTION_SEAL, dict(UTC=now(), Input_Lock_SHA256=sha(INPUT_SEAL), Prediction_SHA256=sha(PREDICTIONS),
                             Deployment_Manifest_SHA256=sha(MANIFEST), Sealed_Potential_Keys=len(rows),
                             Task_Dispositions={task: dict(Counter(r['Runtime_Status'] for r in rows if r['Task'] == task))
                                                for task in ROSTER},
                             Outcome_Values_Opened_For_Scoring=False, Fits=0,
                             Scoring_Entrypoint='python -B p5b1_external_score.py'))
    return verified_predictions()


def verified_predictions():
    seal = load(safe(PREDICTION_SEAL))
    inputs, manifest = verified_inputs()
    require(seal['Outcome_Values_Opened_For_Scoring'] is False and seal['Fits'] == 0
            and seal['Input_Lock_SHA256'] == sha(INPUT_SEAL)
            and seal['Prediction_SHA256'] == sha(safe(PREDICTIONS))
            and seal['Deployment_Manifest_SHA256'] == sha(MANIFEST), 'Prediction seal verification failed')
    return seal, inputs, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('check', 'freeze', 'predict'))
    args = parser.parse_args()
    if args.operation == 'check':
        record = preflight()
        print(f'P516 preflight: {record["Inputs_Prechecked"]} keys, {record["Measured_Paired_Keys"]} measured pair keys.')
    elif args.operation == 'freeze':
        rows, _ = freeze_inputs()
        print(f'P516 sealed {len(rows["Rows"])} inputs against the P513 manifest.')
    else:
        seal, _, _ = seal_predictions()
        print(compact(seal['Task_Dispositions']))


if __name__ == '__main__':
    main()
