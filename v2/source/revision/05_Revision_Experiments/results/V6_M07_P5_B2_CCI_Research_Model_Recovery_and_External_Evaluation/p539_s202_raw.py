"""Validate declared endpoint and measured control evidence for S202 raw inputs."""
import math

import numpy as np
import pandas as pd

from p5b2_common import B1
from p5b1_raw import PREP_OPERANDS, raw, release, stable

jf = stable.ancestor.jf
ENDPOINTS = {
    'FS_MPa': ('FS_MPa', 'Flexural', {'rate_mm_min'}),
    'Delta_LOI': ('LOI', 'LOI', {'thickness_mm'}),
    'Delta_CY': ('Char_yield', 'TGA', {'ramp_C_min', 'atmosphere'}),
}
ENDPOINT_FIELDS = {'evidence_id', 'specimen_id', 'method', 'unit', 'conditions'}
CONTROL_FIELDS = ENDPOINT_FIELDS | {
    'control_id', 'role', 'source_class', 'tier', 'value', 'matched_resin',
    'matched_curing', 'matched_test', 'measured_before_inference',
}


def identity(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def same_conditions(observed, expected):
    return (isinstance(observed,dict) and observed == expected
            and all(isinstance(value,str) if key == 'atmosphere' else type(value) in (int,float)
                    for key,value in observed.items()))


def resolve(task, payload, endpoint_evidence, comparator=None):
    endpoint, method, required_conditions = ENDPOINTS[task]
    scene = 'Pred-C' if task.startswith('Delta_') else 'Pred-A'
    *_, conditions, _, _, _, _ = raw.normalize_payload(task, scene, payload)
    if set(conditions) != required_conditions:
        raise ValueError('Actual endpoint test conditions must be explicitly recorded')
    normalized_conditions = dict(conditions)
    if task == 'Delta_CY':
        if raw.frozen.m02.atmosphere_features(conditions)['TGA_Atmosphere_Unknown']:
            raise ValueError('CY700 requires an evidence-backed actual TGA atmosphere')
        normalized_conditions['temperature_C'] = 700
    raw.fields(endpoint_evidence, ENDPOINT_FIELDS, set(), 'independent endpoint evidence')
    if (not all(identity(endpoint_evidence[key]) for key in ('evidence_id', 'specimen_id'))
            or endpoint_evidence['method'] != method
            or endpoint_evidence['unit'] != raw.UNITS[endpoint]
            or not same_conditions(endpoint_evidence['conditions'],normalized_conditions)):
        raise ValueError('Evidence must match the specimen method, unit and actual conditions')
    if comparator is None:
        return np.nan, 'Unavailable'
    raw.fields(comparator, CONTROL_FIELDS, set(), 'independent measured comparator evidence')
    tier = comparator['tier']
    if (payload['material_role'] == 'Neat'
            or not all(identity(comparator[key]) for key in ('control_id', 'evidence_id'))
            or comparator['specimen_id'] != endpoint_evidence['specimen_id']
            or comparator['control_id'].casefold() == endpoint_evidence['specimen_id'].casefold()
            or comparator['role'] != 'Neat'
            or comparator['source_class'] != 'Independent_Measured'
            or comparator['method'] != method
            or comparator['unit'] != raw.UNITS[endpoint]
            or not same_conditions(comparator['conditions'],normalized_conditions)
            or not all(comparator[key] is True for key in ('matched_resin', 'matched_curing', 'matched_test'))
            or type(comparator['measured_before_inference']) is not bool
            or tier not in ('Historical_Conditional', 'Strict_Preknown')
            or (tier == 'Strict_Preknown' and not comparator['measured_before_inference'])):
        raise ValueError('Independently recorded comparator is incompatible with the endpoint or provenance')
    return raw.number(comparator['value'], 'actual measured control', 0,
                      None if task == 'FS_MPa' else 100), tier


def build(task, columns, path, payload, endpoint_evidence, comparator=None):
    """Return raw core, J2 extras, fragment counts, comparator and evidence stratum."""
    if path not in {'FS_MPa': ('R3','Fallback'), 'Delta_LOI': ('C',),
                    'Delta_CY': ('C','D','Fallback')}[task]:
        raise ValueError('Candidate path cannot serve this S202 protocol')
    baseline, tier = resolve(task, payload, endpoint_evidence, comparator)
    if path == 'R3' and not math.isfinite(baseline):
        raise ValueError('R3 requires a legal measured comparator')
    scene = 'Pred-C' if task.startswith('Delta_') else 'Pred-A'
    core, fragments = release.matrix(payload, columns, task=task)
    operands = raw.raw_frame(task, scene, payload, PREP_OPERANDS).iloc[0].to_dict()
    operands.update(Task=task, Record_ID=endpoint_evidence['specimen_id'])
    physical = jf.physical_row(operands)
    values = {name: physical[name] for name in jf.FR_COLUMNS}
    if path in ('C', 'D'):
        value = None if tier == 'Unavailable' else baseline
        facts = dict(Measured_Raw_Value=value, Baseline_Value=value, Evidence_Stratum=tier,
                     Role='Modified' if comparator else payload['material_role'],
                     Baseline_Record_ID=comparator['control_id'] if comparator else '')
        features = jf.baseline_row(operands, facts)
        values.update({name: features[name] for name in (jf.BASE_COLUMNS if path == 'D' else jf.BASE_COLUMNS[:2])})
    return core, pd.DataFrame([values], index=core.index, dtype=float), fragments, baseline, tier


def predict(task, predictors, payload, endpoint_evidence, comparator=None):
    """Predict the active S202 branch in the formal endpoint's original units."""
    _, tier = resolve(task, payload, endpoint_evidence, comparator)
    role = 'Fallback' if tier == 'Unavailable' and task != 'Delta_LOI' else 'Primary'
    predictor = predictors[role]
    frame, extra, fragments, base, tier = build(
        task, predictor.prep['source_columns'], predictor.spec['Path'],
        payload, endpoint_evidence, comparator)
    result, kind = predictor.predict(frame, extra, pd.Series(base, index=frame.index), applicability=fragments)
    if kind != 'original_units' or not np.isfinite(result).all():
        raise ValueError('Invalid S202 original-unit prediction')
    return float(result[0]), role, tier
