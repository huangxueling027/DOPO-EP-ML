"""P536 preparation and inference. The separate scorer opens outcome rows after the seal."""
import argparse
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
B1 = HERE.parent / 'V6_M07_P5_B1_Research_Model_Recovery_and_External_Evaluation'
sys.path.append(str(B1))
from p5b1_common import load, rel, sha, store
from p5b1_external import (MANUAL, M07P1, P4, P5A, PAYLOAD_FIELDS, ROOT, archive, compact,
                          csv_rows, digest, now, pinned_paths, require, safe, verified_pins)


ROSTER = {'PHRR': (7, 2), 'THR': (7, 2), 'TS_MPa': (10, 5)}
UNIT = {'PHRR': 'kW/m²', 'THR': 'MJ/m²', 'TS_MPa': 'MPa'}
PROTOCOL = {'PHRR': 'CCI|PHRR|-|C_Inner_Weight', 'THR': 'CCI|THR|-|C_Inner_Weight',
            'TS_MPa': 'CCI|TS_MPa|-|B_Routed'}
DELTA = {'PHRR': 'Delta_PHRR', 'THR': 'Delta_THR'}
CONTROL_COLUMNS = {'PHRR': 'PHRR_kW_m2', 'THR': 'THR_MJ_m2', 'TS_MPa': 'TS_MPa'}
CONTROL_WHITELIST = {(rid, task) for task, ids in {
    'PHRR': ('EXT_005', 'EXT_012'), 'THR': ('EXT_005', 'EXT_012'),
    'TS_MPa': ('EXT_001', 'EXT_005', 'EXT_008', 'EXT_023')}.items() for rid in ids}
ENDPOINT_CONDITIONS = {'Cone_Flux': 'flux_kW_m2', 'Thickness_mm': 'thickness_mm',
                       'Rate_mm_min': 'rate_mm_min', 'rate_mm_min': 'rate_mm_min'}
P505_ROWS = P5A / 'P505_External_Task_Scenario_Eligibility.csv'
P505_PAIRS = P5A / 'P505_External_Matched_Baseline_Registry.csv'
SOURCE_EXPOSURE = P4 / 'P404_Final_External_Exposure_Registry.csv'
SPECIMENS = M07P1 / 'M07P102_Specimen_Evidence_Registry.csv'
TRAINING_FREEZE = HERE / 'P530_CCI_Training_Freeze.json'
MANIFEST = HERE / 'P534_CCI_Deployment_Manifest.json'
PREFLIGHT = HERE / 'P536_CCI_External_Preflight.json'
INPUTS = HERE / 'P536_CCI_External_Frozen_Inputs.json'
INPUT_LOCK = HERE / 'P536_CCI_External_Input_Lock.json'
ELIGIBILITY = HERE / 'P536_CCI_External_Eligibility.csv'
PREDICTIONS = HERE / 'P536_CCI_External_Predictions.csv'
PREDICTION_LOCK = HERE / 'P536_CCI_External_Prediction_Lock.json'


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    require(bool(fields), f'No output schema for {path.name}')
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    store(path, '\ufeff' + output.getvalue())


def write_json(path, value):
    store(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def load_payloads(pins):
    records = {}
    sources = (
        (M07P1 / 'M07P105_V6_External_Input_Registry.csv', 'Payload'),
        (P4 / 'P402_PreInference_Admission.csv', 'Payload_JSON'),
        (P4 / 'P403_DDMP_Target_Free_Payloads.json', 'Payload'),
    )
    for path, field in sources:
        archive(path, pins)
        items = enumerate(load(path), 1) if path.suffix == '.json' else csv_rows(path)
        for line, row in items:
            if row['Task'] not in ROSTER or not row[field]:
                continue
            key = row['Record_ID'], row['Task']
            payload = json.loads(row[field]) if isinstance(row[field], str) else row[field]
            require(digest(payload) == row['Input_SHA256'] and set(payload) <= PAYLOAD_FIELDS,
                    f'Invalid target-free raw payload at {rel(path)}:{line}')
            require(key not in records or records[key][0] == payload, f'Conflicting raw payloads for {key}')
            records[key] = payload, row['Input_SHA256'], f'{rel(path)}:{line}'
    return records


def project_controls(requested, pins):
    """Only the fixed P505 control cells may be selected from the experimental workbook."""
    from openpyxl import load_workbook

    require(requested == CONTROL_WHITELIST, 'Unexpected externally measured comparator request')
    freeze = archive(M07P1 / 'M07P108_Input_And_Analysis_Freeze.json', pins)
    pins[MANUAL] = load(freeze)['Source_Pins'][rel(MANUAL)]
    require(sha(safe(MANUAL)) == pins[MANUAL], 'Signed P1 experimental workbook changed')
    workbook = load_workbook(MANUAL, read_only=True, data_only=True)
    controls = {}
    try:
        sheet = workbook['Sheet1']
        columns = {value: index for index, value in enumerate(next(sheet.values), 1)}
        id_column = columns['Record_ID']
        identities = {row[0]: i for i, row in enumerate(
            sheet.iter_rows(min_row=2, min_col=id_column, max_col=id_column, values_only=True), 2)}
        for control, endpoint in sorted(requested):
            index = identities[control]
            loading_column = columns['Standardized_total_FR_wt_pct']
            require(float(sheet.cell(index, loading_column).value) == 0, f'Non-Neat control {control}')
            field = CONTROL_COLUMNS[endpoint]
            cell = sheet.cell(index, columns[field])
            value = float(cell.value)
            require(math.isfinite(value) and value > 0, f'Invalid verified comparator {(control, endpoint)}')
            controls[control, endpoint] = value, f'{rel(MANUAL)}#Sheet1:{cell.coordinate}:{control}:{field}'
    finally:
        workbook.close()
    return controls


def conditions(row):
    source = json.loads(row['Conditions_JSON'])
    mapped = {name: float(source[field]) for field, name in ENDPOINT_CONDITIONS.items()
              if source.get(field) not in (None, '')}
    return source, mapped


def material_facts(rid, source, signed_specimens):
    line, material = signed_specimens[rid]
    require(material['Cure_Schedule_From_Source'] == source['Cure_Schedule']
            and material['Matrix_Source_Label'] == source['Matrix']
            and material['Curing_Agent'] == source['Hardener']
            and float(material['Standardized_Total_FR_wt_pct']) == 0, f'THR material evidence changed for {rid}')
    holds = [part.strip() for part in source['Cure_Schedule'].split(';')]
    dwell = [re.fullmatch(r'\d+(?:\.\d+)?\s*°C\s+(\d+(?:\.\d+)?)\s+h', hold) for hold in holds]
    require(all(dwell), f'THR material evidence lacks explicit stage holds for {rid}')
    resin = float(material['EP_Mass_Or_Fraction'])
    hardener = float(material['Curing_Mass_Or_Fraction'])
    require(resin > 0 and hardener > 0, f'THR material evidence lacks positive amounts for {rid}')
    facts = dict(curing_mass_per_100_resin=100 * hardener / resin,
                 cure_isothermal_dwell_h=sum(float(stage[1]) for stage in dwell))
    # Native codebook accepts chemically explicit DGEBA. A commercial E-51 grade alone remains unknown.
    if material['Matrix_Source_Label'].split(',', 1)[0] == 'DGEBA E-51':
        facts['resin_class'] = 'DGEBA'
    locator = f'{rel(SPECIMENS)}:{line}; {material["PDF_File"]}#{material["Formulation_Evidence"]}; {material["Matrix_Evidence"]}'
    return facts, locator


def prepare():
    pins = {}
    archive(P5A / 'P506_Predeclared_External_Evaluation_Contract.md', pins)
    metadata = {(row['Record_ID'], row['Task']): (line, row)
                for line, row in csv_rows(archive(P505_ROWS, pins))}
    endpoints = {key: item for key, item in metadata.items() if key[1] in ROSTER}
    potential = {key for key, (_, row) in endpoints.items() if row['P5B_Potential_Before_Guards'] == 'True'}
    pairs = {(row['Record_ID'], row['Task']): (line, row) for line, row in csv_rows(archive(P505_PAIRS, pins))
             if (row['Record_ID'], row['Task']) in potential
             and row['Verified_Comparator_Usable_Before_Exact_Research_Guard'] == 'True'}
    requested = {(row['Candidate_Neat_Record_ID'], row['Underlying_Absolute_Task']) for _, row in pairs.values()}
    controls = project_controls(requested, pins)
    payloads = load_payloads(pins)
    signed_specimens = {row['Record_ID']: (line, row) for line, row in csv_rows(archive(SPECIMENS, pins))
                        if (row['Record_ID'], 'THR') in potential and float(row['Standardized_Total_FR_wt_pct']) == 0}
    contact = {row['Record_ID']: {key: row[key] for key in ('Development_Independent', 'Evaluation_History')}
               for _, row in csv_rows(archive(SOURCE_EXPOSURE, pins))}
    rows = []
    for key, (line, source) in endpoints.items():
        rid, task = key
        admitted = key in potential
        neat = source['Material_Role'] == 'Neat_Zero'
        raw_conditions, mapped = conditions(source)
        payload, payload_hash, payload_locator = payloads.get(key, (None, '', ''))
        require(source['Strict_Independent_Preknown_Eligible'] == 'False'
                and source['Final_Research_Model_ID'] == PROTOCOL[task], f'Unexpected independence or protocol {key}')
        if admitted:
            require(payload is not None and payload['conditions'] == mapped and digest(payload) == payload_hash,
                    f'Conflicting conditions or raw payload hash for {key}')
            require(neat == (payload['material_role'] == 'Neat') == (float(source['Loading_wt_pct']) == 0)
                    and float(source['Loading_wt_pct']) == payload['loading_wt_pct']
                    and source['Actual_Main_Canonical_SMILES'] == payload['main'].get('smiles', ''),
                    f'Conflicting role, loading, or molecular structure for {key}')
            require(task == 'TS_MPa' or {'flux_kW_m2', 'thickness_mm'} <= mapped.keys(),
                    f'Missing real cone condition for {key}')
        comparator, control_receipt, pair_receipt = None, '', ''
        if key in pairs:
            pair_line, pair = pairs[key]
            control = pair['Candidate_Neat_Record_ID']
            control_source = endpoints[control, task][1]
            control_payload = payloads[control, task][0]
            fields = ('Source_ID', 'DOI', 'Series_ID', 'Matrix', 'Hardener', 'Cure_Schedule')
            require(not neat and control != rid and control == source['Matched_Neat_Record_ID']
                    and pair['Underlying_Absolute_Task'] == task and pair['Control_Label_Units'] == UNIT[task]
                    and control_source['Material_Role'] == 'Neat_Zero'
                    and float(control_source['Loading_wt_pct']) == 0
                    and conditions(control_source) == (raw_conditions, mapped)
                    and all(control_source[field] == source[field] == pair[field] for field in fields[:3])
                    and all(control_source[field] == source[field] for field in fields[3:])
                    and all(control_payload[field] == payload[field] for field in ('curing', 'cure_temp_c'))
                    and pair['Strict_Independent_Preknown_Proof'] == 'False'
                    and pair['Historical_Not_Prospective_Contract'] == 'True', f'Invalid historical control for {key}')
            value, control_receipt = controls[control, task]
            pair_receipt = f'{rel(P505_PAIRS)}:{pair_line}; {pair["Matching_Evidence"]}'
            comparator = dict(value=value, endpoint=task, unit=UNIT[task], control_id=control, specimen_id=rid,
                              matched_conditions=mapped, conditions_verified=True, tier='Historical_Conditional',
                              evidence_id=f'{control_receipt}; {pair_receipt}')
        require(not admitted or (comparator is not None) == (not neat), f'Unexpected potential-cohort scene {key}')
        old_delta = metadata.get((rid, DELTA.get(task)), (None, {}))[1]
        expected = {'rate_mm_min'} if task == 'TS_MPa' else {'flux_kW_m2', 'thickness_mm'}
        material, material_receipt = material_facts(rid, source, signed_specimens) if admitted and neat and task == 'THR' else (None, '')
        rows.append({field: source[field] for field in (
            'Record_ID', 'Task', 'Source_ID', 'DOI', 'Series_ID', 'Matrix', 'Hardener', 'Formulation', 'Cure_Schedule',
            'Source_Independence', 'Sample_Independence', 'P5A_Eligibility_Disposition', 'Reason_or_Hard_Conditions')}
            | dict(Predeclared_Potential=admitted, Research_Protocol_ID=PROTOCOL[task],
                   Research_Scenario=('Historical_Conditional' if comparator else
                                      'Neat_No_Measured_Fallback' if neat else 'Outside_Predeclared_Roster'),
                   Application_Model_ID=source['Current_P104_Model_ID'],
                   Application_Scenario=source['Current_P104_Scenario'],
                   Application_Delta_Model_ID=old_delta.get('Current_P104_Model_ID', ''),
                   Application_Delta_Scenario=old_delta.get('Current_P104_Scenario', ''),
                   Payload=payload, Raw_Input_SHA256=payload_hash, Raw_Input_Receipt=payload_locator,
                   Source_Test_Conditions=raw_conditions, Normalized_Conditions=mapped, Endpoint_Unit=UNIT[task],
                   Comparator=comparator, Control_Value_Receipt=control_receipt, Comparator_Pair_Evidence=pair_receipt,
                   Material_Evidence=material, Material_Evidence_Receipt=material_receipt,
                   Strict_Independent_Preknown=False, Blind_Prospective_Claim=False, Positive_Loading=not neat,
                   Missing_Scalar_Conditions=sorted(expected - mapped.keys()),
                   Source_Evidence=f'{source["Source_File"]}#{source["Source_Locator"]}',
                   P505_Receipt=f'{rel(P505_ROWS)}:{line}', **contact[rid]))
    require(len(rows) == 90 and len({r['Source_ID'] for r in rows}) == 7 and len(potential) == 33,
            'Predeclared cohort dimensions changed')
    for task, expected in ROSTER.items():
        count = Counter(bool(r['Comparator']) for r in rows if r['Task'] == task and r['Predeclared_Potential'])
        require((count[True], count[False]) == expected, f'Predeclared scenario counts changed for {task}')
    return rows, pins, controls


def preflight():
    rows, pins, controls = prepare()
    receipt = dict(Roster_Count=len(rows), Potential_Count=33, Source_Count=7,
                   Target_Free_Input_Digest=digest(rows), Archived_Source_SHA256=pinned_paths(pins),
                   Measured_Control_Whitelist=[{'Control_ID': key[0], 'Task': key[1], 'Receipt': value[1]}
                                               for key, value in sorted(controls.items())],
                   Evaluation_Outcome_Or_Error_Columns_Accessed=False,
                   Measured_Controls_Only_Used_For_Distinct_Modified_Inputs=True, Fits=0)
    if PREFLIGHT.is_file():
        require(load(safe(PREFLIGHT)) == receipt, 'Preflight changed since prior run')
    else:
        write_json(PREFLIGHT, receipt)
    return receipt


def model_pins(manifest):
    pins = {MANIFEST: sha(safe(MANIFEST)), TRAINING_FREEZE: manifest['Freeze_SHA256']}
    # Use the stage's frozen code dependencies. Scored historical outcome archives remain outside this lock.
    freeze = load(safe(TRAINING_FREEZE))
    for name, checksum in freeze['Input_SHA256'].items():
        path = ROOT / name
        if path.suffix == '.py':
            pins[path] = checksum
    for name in ('p5b2_external.py', 'p5b2_external_score.py'):
        path = HERE / name
        pins[path] = sha(safe(path))
    for task, protocol in PROTOCOL.items():
        item = manifest['Tasks'][task]
        require(item['Protocol_ID'] == protocol, f'Frozen protocol differs for {task}')
        if item['Status'] == 'Equivalent_Released':
            path = safe(ROOT / item['Bundle_Path'])
            pins[path] = item['Bundle_SHA256']
            require(sha(path) == item['Bundle_SHA256'], f'Bundle changed for {task}')
            bundle = load(path)
            require((bundle['Model_ID'], bundle['Protocol_ID'], bundle['Task'], bundle['Freeze_SHA256'])
                    == (item['Model_ID'], protocol, task, manifest['Freeze_SHA256']), f'Wrong bundle identity for {task}')
            for component in bundle['Components'].values():
                pins[ROOT / component['Model_Path']] = component['Model_SHA256']
    verified_pins(pinned_paths(pins))
    return pins


def eligibility_row(row, registration):
    control = row['Comparator'] or {}
    return {key: value for key, value in row.items()
            if key not in ('Payload', 'Comparator', 'Source_Test_Conditions', 'Normalized_Conditions',
                           'Missing_Scalar_Conditions', 'Material_Evidence')} | dict(
        Raw_Payload_JSON=compact(row['Payload']), Source_Test_Conditions_JSON=compact(row['Source_Test_Conditions']),
        Normalized_Conditions_JSON=compact(row['Normalized_Conditions']),
        Material_Evidence_JSON=compact(row['Material_Evidence']),
        Missing_Scalar_Conditions='; '.join(row['Missing_Scalar_Conditions']),
        Control_Record_ID=control.get('control_id', ''), Control_Value=control.get('value', ''),
        Runtime_Admission_Stage=('Pending_Exact_Runtime' if row['Predeclared_Potential'] and
            registration['Status'] == 'Equivalent_Released' else
            'Held_Model_Equivalence' if row['Predeclared_Potential'] else 'Withheld_Predeclared_Evidence'),
        Model_Release_Status=registration['Status'], Model_Release_Reason=registration.get('Reason', ''),
        Input_Record_SHA256=digest(row))


def verified_inputs():
    seal = load(safe(INPUT_LOCK))
    require(seal['Evaluation_Outcome_Or_Error_Columns_Accessed'] is False and seal['Potential_Count'] == 33,
            'Input lock fails predeclared isolation')
    verified_pins(seal['Model_And_Input_SHA256'])
    inputs = load(safe(INPUTS))
    require(len(inputs['Rows']) == 90 and sum(r['Predeclared_Potential'] for r in inputs['Rows']) == 33,
            'Input lock roster coverage changed')
    return inputs, load(safe(MANIFEST))


def freeze_inputs():
    if INPUT_LOCK.is_file():
        return verified_inputs()
    manifest = load(safe(MANIFEST))
    models = model_pins(manifest)
    rows, source_pins, _ = prepare()
    checked = preflight()
    require(checked['Target_Free_Input_Digest'] == digest(rows), 'Model-bound inputs differ from preflight')
    write_csv(ELIGIBILITY, [eligibility_row(row, manifest['Tasks'][row['Task']]) for row in rows])
    write_json(INPUTS, {'Rows': rows})
    pins = models | source_pins | {path: sha(path) for path in (INPUTS, ELIGIBILITY, PREFLIGHT)}
    write_json(INPUT_LOCK, dict(UTC=now(), Potential_Count=33, Roster_Count=len(rows),
                               Model_And_Input_SHA256=pinned_paths(pins),
                               Evaluation_Outcome_Or_Error_Columns_Accessed=False,
                               External_Development_History='P404 previously exposed retrospective validation',
                               Strict_Independent_Preknown_Count=0))
    return verified_inputs()


def prediction_row(row, item, predict_raw):
    require(row['Predeclared_Potential'], 'Only predeclared potential rows may enter inference')
    info = {key: row[key] for key in (
        'Record_ID', 'Task', 'Source_ID', 'DOI', 'Series_ID', 'Research_Scenario', 'Endpoint_Unit',
        'Raw_Input_SHA256', 'Positive_Loading', 'Strict_Independent_Preknown', 'Blind_Prospective_Claim')}
    info.update(Model_ID=item.get('Model_ID', ''), Protocol_ID=item['Protocol_ID'],
                Model_SHA256=item.get('Bundle_SHA256', ''), Input_Record_SHA256=digest(row),
                Prediction='', Route='', Runtime_Reason='', Runtime_Status='',
                Baseline_Tier='Historical_Conditional' if row['Comparator'] else 'Unavailable')
    if item['Status'] != 'Equivalent_Released':
        return info | dict(Runtime_Status='Held_Model_Equivalence', Runtime_Reason=item.get('Reason') or item['Status'])
    try:
        result = predict_raw(row['Task'], row['Payload'], comparator=row['Comparator'],
                             material_evidence=row['Material_Evidence'])
    except ValueError as exc:
        return info | dict(Runtime_Status='Held_Exact_Runtime_Guard', Runtime_Reason=str(exc))
    require(all(result[key] == info[key] for key in ('Model_ID', 'Protocol_ID', 'Model_SHA256', 'Baseline_Tier')),
            f'Runtime identity or comparator route differs {(row["Record_ID"], row["Task"])}')
    require(math.isfinite(result['Prediction']), 'Nonfinite external prediction')
    return info | result | dict(Runtime_Status='Predicted', Prediction_Receipt='P534 exact raw runtime')


def verified_predictions():
    seal = load(safe(PREDICTION_LOCK))
    inputs, manifest = verified_inputs()
    require(seal['Outcome_Values_Opened_For_Scoring'] is False and seal['Fits'] == 0
            and seal['Sealed_Potential_Keys'] == 33
            and seal['Input_Lock_SHA256'] == sha(safe(INPUT_LOCK))
            and seal['Prediction_SHA256'] == sha(safe(PREDICTIONS))
            and seal['Deployment_Manifest_SHA256'] == sha(safe(MANIFEST)), 'Prediction seal verification failed')
    return seal, inputs, manifest


def seal_predictions():
    if PREDICTION_LOCK.is_file():
        return verified_predictions()
    inputs, manifest = freeze_inputs()
    from p5b2_recovery import predict_raw

    rows = [prediction_row(row, manifest['Tasks'][row['Task']], predict_raw)
            for row in inputs['Rows'] if row['Predeclared_Potential']]
    write_csv(PREDICTIONS, rows)
    write_json(PREDICTION_LOCK, dict(UTC=now(), Input_Lock_SHA256=sha(INPUT_LOCK), Prediction_SHA256=sha(PREDICTIONS),
                                    Deployment_Manifest_SHA256=sha(MANIFEST), Sealed_Potential_Keys=len(rows),
                                    Task_Dispositions={task: dict(Counter(r['Runtime_Status'] for r in rows if r['Task'] == task))
                                                       for task in ROSTER},
                                    Fits=0, Outcome_Values_Opened_For_Scoring=False,
                                    Scoring_Entrypoint='python -B p5b2_external_score.py'))
    return verified_predictions()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('check', 'freeze', 'predict'))
    operation = parser.parse_args().operation
    if operation == 'check':
        record = preflight()
        print(f'P536 checked {record["Potential_Count"]} potential keys and {len(record["Measured_Control_Whitelist"])} control cells.')
    elif operation == 'freeze':
        frozen, _ = freeze_inputs()
        print(f'P536 locked {len(frozen["Rows"])} candidate and exclusion decisions.')
    else:
        seal, _, _ = seal_predictions()
        print(compact(seal['Task_Dispositions']))


if __name__ == '__main__':
    main()
