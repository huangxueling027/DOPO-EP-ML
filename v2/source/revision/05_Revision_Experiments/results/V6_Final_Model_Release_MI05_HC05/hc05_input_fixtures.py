"""Input-only regression tests against deterministically rebuilt, admitted prior rows."""
from functools import lru_cache
import json
import sys

import numpy as np
import pandas as pd

from hc05_input import (BASELINE_COLUMNS, MEASUREMENT_FLAGS, UNITS, ContractViolation, RESULTS, frozen, legacy, normalize_payload,
                        raw_frame)

sys.path.insert(0, str(RESULTS / 'V6_Targeted_Model_Optimization'))
from targeted_features import structure_options


@lru_cache(maxsize=1)
def source_data():
    values = pd.read_csv(frozen.ROW_VALUES, encoding='utf-8-sig', keep_default_na=False, dtype=str)
    values = values[values.Formal_Admission.eq('Yes')]
    schema = json.loads(frozen.MANIFEST.read_text(encoding='utf-8-sig'))
    return values, schema, structure_options()


def to_payload(task, row, structures):
    endpoint = legacy.BASE_ENDPOINT.get(task, task)
    neat = row['Preparation_Not_Applicable'] == '1'
    reactive = row['Reactive_Resin_Replacement'] == '1'
    conditions = {}
    numerical = {'Thickness_mm': 'thickness_mm', 'Heat_Flux_kW_m2': 'flux_kW_m2',
                 **frozen.features.TASK_CONDITION_MAP.get(endpoint, {})}
    for col, key in numerical.items():
        if row[col]:
            conditions[key] = float(row[col])
    for mode in frozen.features.DMA_MODES:
        if row[f'DMA_Mode_{mode}'] == '1':
            conditions['mode'] = mode
            break
    for label in ('Air', 'N2', 'Other'):
        if row[f'TGA_Atmosphere_{label}'] == '1':
            conditions['atmosphere'] = label
    cure = None
    if row['Curing_Class_AromaticDiamine'] == '1':
        cure = 'aromatic_diamine'
    elif row['Curing_Class_Anhydride'] == '1':
        cure = 'anhydride'
    elif row['Curing_Identity_Unknown'] == '0' and row['Curing_Present'] == '1':
        cure = 'other'
    result = {'material_role': 'Neat' if neat else 'Reactive_Resin_Replacement' if reactive else 'Modified',
              'loading_wt_pct': float(row['Loading_wtPct']) if row['Loading_wtPct'] else None,
              'conditions': conditions,
              'curing_class': cure,
              'cure_temp_c': float(row['Cure_Temp_C']) if row['Cure_Temp_C'] else None,
              'preparation': next((name for name in legacy.PREP_CATEGORIES.values() if row[f'Preparation_{name}'] == '1'), None)}
    if reactive:
        result['reactive_resin_mass_fraction_wt_pct'] = float(row['Reactive_Resin_Mass_Fraction_wtPct'])
    for name in legacy.ROLE_NAMES:
        state = 'Present' if row[f'{name}_Present'] == '1' else 'Absent' if row[f'{name}_Absent'] == '1' else 'Unknown'
        body = {'state': state, 'smiles': structures[row[f'{name}_Key']] if row[f'{name}_Key'] else None}
        if name != 'Curing':
            share = row[f'{name}_FR_Mass_Share']
            if share:
                body['share'] = float(share)
        result[name.lower()] = body
    return result


def frozen_fixture(task, columns, *, flux=None, material_role='Modified', feature_support=None):
    """Return an admitted raw input whose exact generated vector matches the frozen block.

    Optional feature_support orders the choice without looking at outcome values.
    """
    values, schema, structures = source_data()
    wanted = values[values.Task.eq(task)].copy()
    if flux is not None:
        wanted = wanted[pd.to_numeric(wanted.Heat_Flux_kW_m2, errors='coerce').eq(flux)]
    if material_role == 'Modified':
        wanted = wanted[wanted.Reactive_Resin_Replacement.eq('0') & wanted.Preparation_Not_Applicable.eq('0')]
    else:
        wanted = wanted[wanted.Preparation_Not_Applicable.eq('1')]
    scene = 'Pred-C' if task in legacy.BASE_ENDPOINT else 'Pred-A'
    view = schema['Tasks'][task]
    vec_columns = [view['Columns'].index(name) for name in columns]
    rows = dict(zip(view['Record_ID'], range(len(view['Record_ID']))))
    with np.load(frozen.MATRICES, allow_pickle=False) as archive:
        matrix = archive[task]
    for row in wanted.to_dict('records'):
        rec_id = row['Record_ID']
        source = matrix[rows[rec_id], vec_columns]
        try:
            payload = to_payload(task, row, structures)
            normalize_payload(task, scene, payload)
            actual = raw_frame(task, scene, payload, columns).to_numpy()[0]
            if np.allclose(source, actual, atol=1e-9, rtol=1e-11, equal_nan=True):
                if feature_support is not None and not feature_support(actual):
                    continue
                return payload, rec_id
        except (ContractViolation, KeyError):
            continue
    raise ContractViolation(f'no losslessly representable frozen fixture for {task} ({flux=} {material_role=})')


def strict_frozen_fixture(task, columns, *, flux=None, feature_support=None):
    """Use a previously approved archived pair solely for exact input and CLI smoke replay."""
    values, schema, structures = source_data()
    source = RESULTS / 'V6_Targeted_Model_Optimization' / 'Baseline_Eligibility.csv'
    paired = pd.read_csv(source, encoding='utf-8-sig', keep_default_na=False, dtype=str)
    paired = paired[paired.Task.eq(task) & paired.Prior_Frozen_Pred_B.eq('Yes') & paired.Pair_Admission.eq('Yes')]
    paired = paired.set_index('Record_ID', verify_integrity=True)
    wanted = values[values.Task.eq(task) & values.Record_ID.isin(paired.index)]
    if flux is not None:
        wanted = wanted[pd.to_numeric(wanted.Heat_Flux_kW_m2, errors='coerce').eq(flux)]
    view = schema['Tasks'][task]
    idx = {key: pos for pos, key in enumerate(view['Record_ID'])}
    with np.load(frozen.MATRICES, allow_pickle=False) as archive:
        matrix = archive[task]
    for row in wanted.to_dict('records'):
        rec_id = row['Record_ID']
        comparator = paired.loc[rec_id]
        reference = comparator['Baseline_Record_ID']
        if not reference:
            continue
        baseline = float(comparator['Baseline_Value'])
        obj = to_payload(task, row, structures)
        archived = json.loads(comparator['Baseline_Conditions_JSON'] or '{}')
        if not obj['conditions'].keys() <= archived.keys():
            continue
        converted = {key: archived[key] if key in {'mode', 'atmosphere'} else float(archived[key])
                     for key in obj['conditions']}
        obj['preknown_baseline'] = {'source_class': 'Independent_Measured', 'endpoint': task, 'unit': UNITS[task],
                                    'value': baseline, 'evidence_id': f'Frozen_Preknown:{rec_id}→{reference}',
                                    'test_conditions': converted,
                                    **{key: True for key in MEASUREMENT_FLAGS}}
        expect = np.array([baseline if name in BASELINE_COLUMNS else matrix[idx[rec_id], view['Columns'].index(name)]
                           for name in columns], dtype=float)
        try:
            actual = raw_frame(task, 'Pred-B', obj, columns).to_numpy()[0]
            if np.allclose(expect, actual, atol=1e-9, rtol=1e-11, equal_nan=True):
                if feature_support is not None and not feature_support(actual):
                    continue
                return obj, rec_id
        except ContractViolation:
            continue
    raise ContractViolation(f'no losslessly representable strict frozen fixture for {task} ({flux=})')
