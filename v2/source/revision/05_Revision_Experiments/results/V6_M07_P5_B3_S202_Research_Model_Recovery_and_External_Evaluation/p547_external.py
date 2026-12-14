"""Assemble target-free evidence, lock identities, and run released S202 predictors."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
B2 = HERE.parent / 'V6_M07_P5_B2_CCI_Research_Model_Recovery_and_External_Evaluation'
sys.path.append(str(B2))
from p5b2_external import (B1, MANUAL, M07P1, P4, P5A, P505_PAIRS, P505_ROWS, ROOT, SOURCE_EXPOSURE, PAYLOAD_FIELDS,
    archive, compact, csv_rows, digest, load, now, pinned_paths, rel, require, safe, sha, verified_pins,
    write_csv, write_json)
import p539_s202_raw as s202_raw

ROSTER = {'FS_MPa': (4, 2), 'Delta_LOI': (23, 0), 'Delta_CY': (5, 0)}
PROTOCOLS = {task: f'S202|{task}|S2_Fixed_Refit' for task in ROSTER}
ENDPOINTS = {task: s202_raw.ENDPOINTS[task][0] for task in ROSTER}
UNITS = {'FS_MPa': 'MPa', 'Delta_LOI': 'percentage point (volume basis)',
         'Delta_CY': 'percentage point (mass basis)'}
CONTROL_WHITELIST = {
    ('EXT_001', 'FS_MPa'),
    *((control, 'LOI') for control in ('EXT_001', 'EXT_005', 'EXT_012', 'EXT_018', 'EXT_023', 'DDMP_EP0')),
    ('EXT_005', 'Char_yield'), ('EXT_008', 'Char_yield'),
}
IDENTITY = ('Record_ID', 'Source_ID', 'DOI', 'Series_ID')
CONDITION_FIELDS = {'FS_MPa': {'Rate_mm_min': 'rate_mm_min'},
                    'Delta_LOI': {'Thickness_mm': 'thickness_mm', 'thickness_mm': 'thickness_mm'},
                    'Delta_CY': {'Ramp_C_min': 'ramp_C_min', 'Atmosphere': 'atmosphere'}}
PREFLIGHT = HERE / 'P547_S202_External_Preflight.json'
ELIGIBILITY = HERE / 'P547_S202_External_Eligibility.csv'
INPUTS = HERE / 'P547_S202_External_Frozen_Inputs.json'
INPUT_LOCK = HERE / 'P547_S202_External_Input_Lock.json'
PREDICTIONS = HERE / 'P547_S202_External_Predictions.csv'
PREDICTION_LOCK = HERE / 'P547_S202_External_Prediction_Lock.json'
MANIFEST = HERE / 'P546_S202_Deployment_Manifest.json'


def signed_sibling(path, registry, pins):
    signed, = [row for _, row in csv_rows(registry) if row['Path'] == rel(path)]
    require(safe(path).stat().st_size == int(signed['Bytes'])
            and sha(path) == signed['SHA256'], f'Signed prior artifact mismatch: {path}')
    pins[registry], pins[path] = sha(safe(registry)), signed['SHA256']
    return path


def freeze_sources(pins):
    signed_sibling(B2 / 'p539_s202_raw.py', B2 / 'P5B2_Artifacts_SHA256.csv', pins)
    for name in ('p547_external.py', 'p548_external_score.py'):
        path = HERE / name
        pins[path] = sha(safe(path))
    archive(P5A / 'P506_Predeclared_External_Evaluation_Contract.md', pins)


def evidence_conditions(task, row):
    recorded = json.loads(row['Conditions_JSON'])
    conditions = {key: recorded[field] if key == 'atmosphere' else float(recorded[field])
                  for field, key in CONDITION_FIELDS[task].items() if recorded.get(field) not in ('', None)}
    missing = s202_raw.ENDPOINTS[task][2] - conditions.keys()
    require(not missing, f'Missing actual endpoint condition: {", ".join(sorted(missing))}')
    expected = dict(conditions)
    if task == 'Delta_CY':
        require(str(recorded.get('Reported_Char_Temp_C')) == '700', 'Source must explicitly report char at 700 °C')
        expected['temperature_C'] = 700
    return conditions, expected


def load_payloads(pins):
    sources = (
        (M07P1 / 'M07P105_V6_External_Input_Registry.csv', 'Payload'),
        (P4 / 'P402_PreInference_Admission.csv', 'Payload_JSON'),
        (P4 / 'P403_DDMP_Target_Free_Payloads.json', 'Payload'),
    )
    payloads = {}
    for path, field in sources:
        archive(path, pins)
        rows = enumerate(load(path), 1) if path.suffix == '.json' else csv_rows(path)
        for line, row in rows:
            if row['Task'] not in {*ROSTER, *ENDPOINTS.values()} or not row[field]:
                continue
            payload = json.loads(row[field]) if isinstance(row[field], str) else row[field]
            key = row['Record_ID'], row['Task']
            require(digest(payload) == row['Input_SHA256'] and set(payload) <= PAYLOAD_FIELDS,
                    f'Invalid target-free raw payload {rel(path)}:{line}')
            require(key not in payloads or payload == payloads[key][0], f'Conflicting payload for {key}')
            payloads[key] = payload, row['Input_SHA256'], f'{rel(path)}:{line}'
    return payloads


def common_fields_match(left, right, fields):
    return all(left[field] == right[field] for field in fields)


def measured_control_sources(pins):
    from openpyxl import load_workbook

    b1_inputs = signed_sibling(B1 / 'P516_B1_External_Frozen_Inputs.json', B1 / 'P5B1_Artifacts_SHA256.csv', pins)
    comparators = {(row['Record_ID'], row['Task']): (row['Comparator'], n) for n, row in
                   enumerate(load(b1_inputs)['Rows'], 1) if row.get('Comparator') and
                   (row['Comparator']['control_id'], row['Task']) in CONTROL_WHITELIST}
    freeze = archive(M07P1 / 'M07P108_Input_And_Analysis_Freeze.json', pins)
    pins[MANUAL] = load(freeze)['Source_Pins'][rel(MANUAL)]
    require(sha(safe(MANUAL)) == pins[MANUAL], 'Signed manual workbook changed')
    book = load_workbook(MANUAL, read_only=True, data_only=True)
    try:
        sheet = book['Sheet1']
        columns = {name: i for i, name in enumerate(next(sheet.values), 1)}
        id_column = columns['Record_ID']
        matches = [i for i, (rid,) in enumerate(sheet.iter_rows(min_row=2, min_col=id_column,
                    max_col=id_column, values_only=True), 2) if rid == 'EXT_001']
        require(len(matches) == 1, 'FS control must be a unique whitelisted Neat specimen')
        index, = matches
        require(float(sheet.cell(index, columns['Standardized_total_FR_wt_pct']).value) == 0,
                'Whitelisted FS control is not Neat')
        cell = sheet.cell(index, columns['FS_MPa'])
        fs = float(cell.value), f'{rel(MANUAL)}#Sheet1:{cell.coordinate}:EXT_001:FS_MPa'
    finally:
        book.close()
    return comparators, fs


def measured_control(source, payload, method, unit, conditions, metadata, pairs, payloads, measured):
    key = source['Record_ID'], source['Task']
    if source['Material_Role'] == 'Neat_Zero':
        require(key not in pairs, f'Unexpected self comparator for {key}')
        return None
    line, pair = pairs[key]
    endpoint = ENDPOINTS[key[1]]
    control_id = pair['Candidate_Neat_Record_ID']
    control_key = control_id, endpoint
    _, control = metadata[control_key]
    control_payload, _, _ = payloads[control_key]
    fields = ('Source_ID', 'DOI', 'Series_ID', 'Matrix', 'Hardener', 'Cure_Schedule')
    require(control_key in CONTROL_WHITELIST and control_id != key[0]
            and control_id == source['Matched_Neat_Record_ID'] and pair['Underlying_Absolute_Task'] == endpoint
            and pair['Control_Label_Units'] == unit and pair['Strict_Independent_Preknown_Proof'] == 'False'
            and pair['Historical_Not_Prospective_Contract'] == 'True'
            and control['Material_Role'] == 'Neat_Zero' and control_payload['material_role'] == 'Neat'
            and float(control['Loading_wt_pct']) == control_payload['loading_wt_pct'] == 0
            and evidence_conditions(key[1], control)[1] == conditions
            and json.loads(control['Conditions_JSON']) == json.loads(source['Conditions_JSON'])
            and common_fields_match(source, control, fields) and common_fields_match(source, pair, fields[:3])
            and common_fields_match(payload, control_payload, ('curing', 'cure_temp_c')),
            f'Frozen control pairing evidence mismatched for {key}')
    comparators, fs = measured
    if endpoint == 'FS_MPa':
        value, value_receipt = fs
    else:
        original, item = comparators[key[0], endpoint]
        original_conditions = {key: value for key, value in conditions.items() if key != 'temperature_C'}
        require(original['control_id'] == control_id and original['specimen_id'] == key[0]
                and original['tier'] == 'Historical_Conditional' and original['conditions_verified']
                and original['endpoint'] == endpoint and original['unit'] == unit
                and original['matched_conditions'] == original_conditions, f'B1 control evidence mismatched for {key}')
        value = float(original['value'])
        value_receipt = f'{rel(B1 / "P516_B1_External_Frozen_Inputs.json")}#Rows[{item}]; {original["evidence_id"]}'
    require(math.isfinite(value) and value > 0, f'Missing measured Neat value for {key}')
    receipt = f'{rel(P505_PAIRS)}:{line}; {value_receipt}'
    return dict(evidence_id=receipt, specimen_id=key[0], control_id=control_id, method=method, unit=unit,
                conditions=conditions, role='Neat', source_class='Independent_Measured',
                tier='Historical_Conditional', value=value, matched_resin=True, matched_curing=True,
                matched_test=True, measured_before_inference=False)


def prepare():
    pins = {}
    freeze_sources(pins)
    payloads = load_payloads(pins)
    measured = measured_control_sources(pins)
    metadata = {(row['Record_ID'], row['Task']): (line, row)
                for line, row in csv_rows(archive(P505_ROWS, pins))}
    cohort = [(key, item) for key, item in metadata.items() if key[1] in ROSTER]
    require(len(cohort) == 90 and len({key[0] for key, _ in cohort}) == 30
            and len({row['Source_ID'] for _, (_, row) in cohort}) == 7, 'P505 external cohort changed')
    pairs = {(row['Record_ID'], row['Task']): (line, row) for line, row in csv_rows(archive(P505_PAIRS, pins))
             if row['Verified_Comparator_Usable_Before_Exact_Research_Guard'] == 'True'}
    contact = {row['Record_ID']: {key: row[key] for key in ('Development_Independent', 'Evaluation_History')}
               for _, row in csv_rows(archive(SOURCE_EXPOSURE, pins))}
    all_rows, frozen = [], []
    for key, (line, source) in cohort:
        rid, task = key
        endpoint, method, _ = s202_raw.ENDPOINTS[task]
        unit = s202_raw.raw.UNITS[endpoint]
        expect_modified = source['Material_Role'] != 'Neat_Zero'
        potential = source['P5B_Potential_Before_Guards'] == 'True'
        receipt = f'{rel(P505_ROWS)}:{line}'
        require(source['Strict_Independent_Preknown_Eligible'] == 'False'
                and source['Final_Research_Model_ID'] == PROTOCOLS[task], f'Unexpected research identity {key}')
        row = {field: source[field] for field in (*IDENTITY, 'Task', 'Matrix', 'Hardener', 'Cure_Schedule',
                                                    'Source_Independence', 'Sample_Independence')}
        row.update(Predeclared_Potential=potential, Positive_Loading=expect_modified, Endpoint_Unit=UNITS[task],
                   Protocol_ID=PROTOCOLS[task], Research_Scenario=('Historical_Conditional' if expect_modified
                   else 'Neat_No_Measured_Fallback'), Strict_Independent_Preknown=False,
                   Blind_Prospective_Claim=False, Application_Model_ID=source['Current_P104_Model_ID'],
                   Application_Scenario=source['Current_P104_Scenario'],
                   Application_Absolute_Model_ID=metadata[rid, endpoint][1]['Current_P104_Model_ID'],
                   Source_Evidence=f'{source["Source_File"]}#{source["Source_Locator"]}',
                   Source_Test_Conditions=json.loads(source['Conditions_JSON']), P505_Receipt=receipt,
                   P505_Disposition=source['P5A_Eligibility_Disposition'],
                   P505_Reason=source['Reason_or_Hard_Conditions'], **contact[rid])
        if not potential:
            row.update(Evidence_Status='Withheld_Predeclared_Evidence', Evidence_Reason=row['P505_Disposition'])
            all_rows.append(row)
            continue
        payload, raw_hash, payload_receipt = payloads[key]
        require((payload['material_role'] != 'Neat') == expect_modified == (float(source['Loading_wt_pct']) > 0)
                and float(source['Loading_wt_pct']) == payload['loading_wt_pct']
                and source['Actual_Main_Canonical_SMILES'] == payload['main'].get('smiles', ''),
                f'Frozen raw formulation role, loading or structure mismatch for {key}')
        if source['Source_ID'] == 'MFD' and expect_modified:
            require('P402_PreInference_Admission.csv' in payload_receipt, f'MFD saturation adjudication missing for {key}')
        if source['Source_ID'] == 'DDMP':
            require('P403_DDMP_Target_Free_Payloads.json' in payload_receipt, f'Actual DDMP guard missing for {key}')
        row.update(Payload=payload, Raw_Input_SHA256=raw_hash, Raw_Input_Receipt=payload_receipt,
                   Candidate_Control_Record_ID=source['Matched_Neat_Record_ID'])
        try:
            conditions, expected = evidence_conditions(task, source)
        except ValueError as exc:
            row.update(Evidence_Status='Held_Missing_Endpoint_Evidence', Evidence_Reason=str(exc))
        else:
            require(payload['conditions'] == conditions, f'Endpoint evidence versus payload conditions mismatch {key}')
            endpoint_evidence = dict(evidence_id=f'{receipt}; {row["Source_Evidence"]}', specimen_id=rid,
                                     method=method, unit=unit, conditions=expected)
            comparator = measured_control(source, payload, method, unit, expected, metadata, pairs, payloads, measured)
            _, tier = s202_raw.resolve(task, payload, endpoint_evidence, comparator)
            row.update(Endpoint_Evidence=endpoint_evidence, Comparator=comparator, Baseline_Tier=tier,
                       Evidence_Status='Confirmed_Endpoint_Evidence', Evidence_Reason='')
        all_rows.append(row)
        frozen.append(row)
    for task, expected in ROSTER.items():
        counts = Counter(row['Positive_Loading'] for row in frozen if row['Task'] == task)
        require((counts[True], counts[False]) == expected, f'P505 potential count changed for {task}')
    actual_whitelist = {(row['Comparator']['control_id'], ENDPOINTS[row['Task']])
                        for row in frozen if row.get('Comparator')}
    require(actual_whitelist == CONTROL_WHITELIST, 'Comparator whitelist differs from evidenced cohort')
    return all_rows, frozen, pins


def preflight():
    rows, frozen, pins = prepare()
    receipt = dict(Roster_Count=len(rows), Potential_Count=len(frozen), Specimen_Count=30, Source_Count=7,
                   Evidence_Compatible_Count_By_Task={task: sum(row['Task'] == task and
                       row['Evidence_Status'] == 'Confirmed_Endpoint_Evidence' for row in frozen) for task in ROSTER},
                   Frozen_Roster_SHA256=digest(rows), Frozen_Potential_SHA256=digest(frozen),
                   Source_And_Code_SHA256=pinned_paths(pins), Strict_Independent_Preknown_Count=0,
                   Permitted_Measured_Neat_Comparator_Keys=sorted([list(key) for key in CONTROL_WHITELIST]),
                   Comparator_Projection_Source=[rel(P505_PAIRS), rel(B1 / 'P516_B1_External_Frozen_Inputs.json'),
                                                 rel(MANUAL) + '#Sheet1:EXT_001:FS_MPa'],
                   Evaluation_Outcome_Or_Error_Columns_Accessed=False,
                   Comparator_Cells_Used_Only_For_Distinct_Modified_Inputs=True, Fits=0)
    if PREFLIGHT.exists():
        require(load(safe(PREFLIGHT)) == receipt, 'Preflight identity changed')
    else:
        write_json(PREFLIGHT, receipt)
    print(json.dumps(receipt['Evidence_Compatible_Count_By_Task'], sort_keys=True))
    return rows, frozen


def model_inventory(manifest):
    require(set(manifest['Tasks']) == set(ROSTER), 'P546 manifest task set changed')
    paths = {MANIFEST: sha(safe(MANIFEST)), HERE / 'p546_s202.py': sha(safe(HERE / 'p546_s202.py'))}
    for task, entry in manifest['Tasks'].items():
        require(entry['Protocol_ID'] == PROTOCOLS[task], f'Unexpected P546 protocol for {task}')
        require(entry['Status'] in ('Equivalent_Released', 'No_Equivalent_Release'),
                f'P546 task decision not final for {task}')
        if entry['Status'] == 'Equivalent_Released':
            native = ROOT / entry['Native_Manifest_Path']
            paths[native] = entry['Native_Manifest_SHA256']
            require(safe(native).is_relative_to(HERE) and sha(native) == paths[native],
                    f'S202 native manifest mismatch for {task}')
            for component in entry['Components'].values():
                file = ROOT / component['Model_Path']
                require(safe(file).is_relative_to(HERE), f'S202 model out of stage directory for {task}')
                paths[file] = component['Model_SHA256']
    pins = pinned_paths(paths)
    verified_pins(pins)
    return pins


def verify_prediction_bytes(path, seal):
    require(path.stat().st_size == seal['Prediction_Bytes']
            and sha(path) == seal['Prediction_SHA256'], 'Sealed prediction bytes changed')


def verified_predictions():
    seal = load(safe(PREDICTION_LOCK))
    verify_prediction_bytes(safe(PREDICTIONS), seal)
    require(seal['Input_Lock_SHA256'] == sha(safe(INPUT_LOCK)), 'Prediction input-lock SHA256 mismatch')
    locked = load(INPUT_LOCK)
    verified_pins(locked['Model_And_Input_SHA256'])
    manifest = load(safe(MANIFEST))
    require(all(locked['Model_And_Input_SHA256'].get(name) == value
                for name, value in model_inventory(manifest).items()), 'Sealed model identity mismatch')
    inputs = load(safe(INPUTS))
    require(len(inputs) == seal['Potential_Count'] == 34 and digest(inputs) == locked['Frozen_Potential_SHA256'],
            'Sealed frozen potential rows changed')
    return seal, inputs, manifest


def eligibility_row(row, model):
    values = {field: value if not isinstance(value, (dict, list)) else compact(value) for field, value in row.items()}
    compatible = row['Evidence_Status'] == 'Confirmed_Endpoint_Evidence'
    values.update(Model_Release_Status=model['Status'], Model_Release_Reason=model.get('Reason', ''),
                  Model_ID=model.get('Model_ID', ''), Model_SHA256=model.get('Native_Manifest_SHA256', ''),
                  Runtime_Admission_Stage=('Pending_Exact_Runtime' if model['Status'] == 'Equivalent_Released'
                  else 'Held_Model_Equivalence') if compatible else row['Evidence_Status'])
    return values


def predict():
    if PREDICTION_LOCK.exists():
        seal, _, _ = verified_predictions()
        print(f'Verified P547 sealed rows: {seal["Status_Counts"]}')
        return
    from p546_s202 import predict_raw

    manifest = load(safe(MANIFEST))
    model_pins = model_inventory(manifest)
    all_rows, frozen = preflight()
    receipt = load(PREFLIGHT)
    write_csv(ELIGIBILITY, [eligibility_row(row, manifest['Tasks'][row['Task']]) for row in all_rows])
    write_json(INPUTS, frozen)
    input_pins = receipt['Source_And_Code_SHA256'] | model_pins | pinned_paths(
        {path: sha(safe(path)) for path in (PREFLIGHT, ELIGIBILITY, INPUTS)})
    verified_pins(input_pins)
    write_json(INPUT_LOCK, dict(UTC=now(), Frozen_Potential_SHA256=digest(frozen),
                               Model_And_Input_SHA256=input_pins, Potential_Count=34,
                               Evaluation_Outcome_Or_Error_Columns_Accessed=False, Fits=0))
    locked_sha = sha(INPUT_LOCK)
    forecasts = []
    for row in frozen:
        task = row['Task']
        model = manifest['Tasks'][task]
        result = {field: row[field] for field in (*IDENTITY, 'Task', 'Endpoint_Unit', 'Raw_Input_SHA256',
                                                  'Positive_Loading', 'Research_Scenario')}
        result.update(Input_Record_SHA256=digest(row), Model_ID=model.get('Model_ID', ''),
                      Protocol_ID=model['Protocol_ID'], Model_SHA256=model.get('Native_Manifest_SHA256', ''),
                      Runtime_Status='', Runtime_Reason='', Prediction=None, Route='', Baseline_Tier='',
                      Physical_Anomaly='')
        if row['Evidence_Status'] != 'Confirmed_Endpoint_Evidence':
            result.update(Runtime_Status=row['Evidence_Status'], Runtime_Reason=row['Evidence_Reason'])
        elif model['Status'] != 'Equivalent_Released':
            result.update(Runtime_Status='Held_Model_Equivalence', Runtime_Reason=model['Reason'])
        else:
            try:
                forecast = predict_raw(task, row['Payload'], endpoint_evidence=row['Endpoint_Evidence'],
                                       comparator=row['Comparator'])
            except ValueError as exc:
                result.update(Runtime_Status='Held_Runtime_Contract', Runtime_Reason=str(exc))
            else:
                require(common_fields_match(forecast, result, ('Task', 'Model_ID', 'Protocol_ID', 'Model_SHA256'))
                        and forecast['Baseline_Tier'] == row['Baseline_Tier']
                        and math.isfinite(forecast['Prediction']), 'Inference identity or numeric contract changed')
                result.update(Runtime_Status='Predicted', **forecast)
        forecasts.append(result)
    require(sha(INPUT_LOCK) == locked_sha, 'Input lock changed during inference')
    verified_pins(input_pins)
    write_csv(PREDICTIONS, forecasts)
    counts = dict(Counter(row['Runtime_Status'] for row in forecasts))
    write_json(PREDICTION_LOCK, dict(UTC=now(), Prediction_SHA256=sha(PREDICTIONS),
         Prediction_Bytes=PREDICTIONS.stat().st_size, Potential_Count=len(forecasts), Status_Counts=counts,
         Input_Lock_SHA256=locked_sha, Evaluation_Outcome_Or_Error_Columns_Accessed=False,
         Historical_Conditional_Baseline_Only=True, Fits=0))
    verified_predictions()
    print(f'P547 sealed {len(forecasts)} keys: {counts}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('preflight', 'predict'))
    operation = parser.parse_args().operation
    (preflight if operation == 'preflight' else predict)()
