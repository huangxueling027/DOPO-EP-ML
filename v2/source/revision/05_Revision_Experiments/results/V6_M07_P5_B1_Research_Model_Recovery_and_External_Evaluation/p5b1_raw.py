"""Exact feature reconstruction for registered B1 inputs, with isolated comparator evidence."""
import math
import sys

import numpy as np
import pandas as pd

from p5b1_common import HC04, P1

for directory in (HC04, P1):
    sys.path.insert(0, str(directory))
import p1_ul94 as release

raw = release.raw
stable = release.stable
jf = stable.ancestor.jf
ENDPOINT = {'Delta_PHRR': 'PHRR', 'Delta_THR': 'THR'}
TIERS = {'Historical_Conditional', 'Strict_Preknown'}
COMPARATOR_FIELDS = {'value','endpoint','unit','evidence_id','control_id','specimen_id','matched_conditions',
                     'tier','conditions_verified'}
PREP_OPERANDS = ('Loading_wtPct','Loading_Unknown','Additive_Loading_Not_Applicable',
                 'Main_Present','Co_Present','FR_Element_Profile_Unknown','Dual_FR_Present','Dual_FR_Presence_Unknown',
                 'FR_Theoretical_P_wtPct','FR_Theoretical_N_wtPct','FR_Theoretical_S_wtPct','FR_Theoretical_B_wtPct',
                 'FR_Theoretical_Si_wtPct')
CONE_OPERANDS = ('Thickness_mm','Thickness_mm_Unknown','Heat_Flux_kW_m2','Heat_Flux_kW_m2_Unknown')


def require_endpoint(task, evidence):
    if task not in ('Tg','Char_yield'):
        return
    method = 'DMA' if task == 'Tg' else 'TGA'
    if not isinstance(evidence, dict) or evidence.get('method') != method or not str(evidence.get('evidence_id','')).strip():
        raise ValueError(f'{task} requires an evidence-backed {method} endpoint')
    if task == 'Char_yield' and evidence.get('temperature_C') != 700:
        raise ValueError('CY700 requires an evidence-backed 700 °C endpoint')


def comparator_value(task, payload, evidence):
    if evidence is None:
        return np.nan, 'Unavailable'
    endpoint = ENDPOINT.get(task,task)
    if not isinstance(evidence, dict) or set(evidence) != COMPARATOR_FIELDS:
        raise ValueError('Comparator evidence must use the signed schema')
    for field in ('evidence_id','control_id','specimen_id'):
        if not isinstance(evidence[field],str) or not evidence[field].strip():
            raise ValueError(f'Missing comparator identity: {field}')
    if (payload['material_role'] == 'Neat' or evidence['control_id'] == evidence['specimen_id'] or
            evidence['endpoint'] != endpoint or evidence['unit'] != raw.UNITS[endpoint] or
            evidence['tier'] not in TIERS or evidence['conditions_verified'] is not True):
        raise ValueError('Baseline provenance, role, unit or endpoint does not match')
    if not isinstance(evidence['matched_conditions'],dict):
        raise ValueError('Comparator test conditions must be a mapping')
    if evidence['matched_conditions'] != payload['conditions']:
        raise ValueError('Comparator and queried endpoint conditions do not match')
    value = raw.number(evidence['value'], 'recorded measured baseline', 0)
    if endpoint in ('LOI','Char_yield') and value > 100:
        raise ValueError('Measured baseline percentage is outside physical bounds')
    return value, evidence['tier']


def build_raw(task, columns, path, payload, comparator=None, endpoint_evidence=None):
    require_endpoint(task, endpoint_evidence)
    baseline, tier = comparator_value(task,payload,comparator)
    core, fragments = release.matrix(payload, columns, task=task)
    scene = 'Pred-C' if task in ENDPOINT else 'Pred-A'
    operands = PREP_OPERANDS + (CONE_OPERANDS if task in ENDPOINT else ())
    operands_raw = raw.raw_frame(task,scene,payload,operands).iloc[0].to_dict()
    operands_raw.update(Task=task,Record_ID=comparator['specimen_id'] if comparator else '__prospective__')
    physical = jf.physical_row(operands_raw)
    physical_keys = [*jf.FR_COLUMNS, *(jf.CONE_COLUMNS if task in jf.CONE else ())]
    if path == 'H':
        values = dict(J2_Matched_Baseline=baseline, Historical_Baseline_Strict_Available=float(tier=='Strict_Preknown'),
                      Historical_Baseline_Conditional_Available=float(tier=='Historical_Conditional'),
                      Historical_Baseline_Available=float(tier in TIERS))
    else:
        values = {key:physical[key] for key in physical_keys}
        if path in ('C','D','R2'):
            recorded = baseline if math.isfinite(baseline) else None
            facts = dict(Measured_Raw_Value=recorded,Baseline_Value=recorded,Evidence_Stratum=tier,Role='Modified',
                         Baseline_Record_ID=comparator['control_id'] if comparator else '')
            computed = jf.baseline_row(operands_raw,facts)
            keys = jf.BASE_COLUMNS if path=='D' else jf.BASE_COLUMNS[:2]
            values.update({key:computed[key] for key in keys})
    extra = pd.DataFrame([values],index=core.index,dtype=float)
    return core, extra, fragments, baseline, tier
