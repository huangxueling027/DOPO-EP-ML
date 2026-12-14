"""Prospective raw-structure input adapter for frozen V6 feature protocols."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
for directory in ('V6_Final_Frozen_Modeling_Data', 'V6_Final_Technical_Closure_and_BDE_Recovery',
                  'V6_Numerical_Stability_Correction'):
    sys.path.insert(0, str(RESULTS / directory))
import frozen_features as frozen
from stability_descriptor import SHAPE_DESCRIPTORS
from tech_contract import ContractViolation, FeatureInputContract

features = frozen.features
legacy = frozen.legacy
SCENES = {'Pred-A', 'Pred-B', 'Pred-C'}
FORMULATION_ROLES = {'Modified', 'Neat', 'Reactive_Resin_Replacement'}
ROLES = ('Main', 'Co', 'Curing')
REQUIRED = {'material_role', 'loading_wt_pct', 'main', 'co', 'curing', 'conditions'}
OPTIONAL = {'preparation', 'curing_class', 'cure_temp_c', 'reactive_resin_mass_fraction_wt_pct', 'preknown_baseline'}
CONDITION_FIELDS = {'LOI': {'thickness_mm'}, 'PHRR': {'thickness_mm', 'flux_kW_m2'},
                    'THR': {'thickness_mm', 'flux_kW_m2'}, 'UL94_V0': {'thickness_mm'},
                    'Tg': {'frequency_Hz', 'ramp_C_min', 'mode'}, 'TS_MPa': {'rate_mm_min'},
                    'FS_MPa': {'rate_mm_min'}, 'Char_yield': {'ramp_C_min', 'atmosphere'}}
UNITS = {'LOI': 'vol%', 'PHRR': 'kW/m²', 'THR': 'MJ/m²', 'Tg': '°C',
         'TS_MPa': 'MPa', 'FS_MPa': 'MPa', 'Char_yield': 'wt%'}
MEASUREMENT_FLAGS = {'measured_before_inference', 'matched_resin', 'matched_curing', 'matched_test'}
MEASUREMENT_FIELDS = {'value', 'unit', 'endpoint', 'evidence_id', 'source_class', 'test_conditions'} | MEASUREMENT_FLAGS
BASELINE_COLUMNS = {'Verified_Preknown_Baseline', 'Extra_Known_Matched_Baseline'}
FORBIDDEN_COLUMNS = {'Record_ID', 'Group_B_ID', 'Reference', 'DOI', 'Admitted_Value', 'Synergy', *legacy.TASKS}


def fields(obj, required, optional, label):
    if not isinstance(obj, dict) or not required <= obj.keys() or not obj.keys() <= required | optional:
        raise ContractViolation(f'invalid {label} fields; required {sorted(required)}, optional {sorted(optional)}')


def number(value, label, lower, upper=None, *, allow_none=False):
    if value is None and allow_none:
        return None
    if type(value) not in (int, float) or not np.isfinite(value) or value < lower or (upper is not None and value > upper):
        raise ContractViolation(f'invalid or wrong-type {label}')
    return float(value)


def parse_roles(payload):
    states, smiles, shares = {}, {}, {}
    for name in ROLES:
        item = payload[name.lower()]
        fields(item, {'state'}, {'smiles'} if name == 'Curing' else {'smiles', 'share'}, name)
        state, structure = item['state'], item.get('smiles')
        if not isinstance(state, str) or state not in {'Present', 'Absent', 'Unknown'}:
            raise ContractViolation(f'invalid {name} actual state')
        if structure is not None and (not isinstance(structure, str) or not structure.strip() or state != 'Present'):
            raise ContractViolation(f'invalid {name} structure or absent/unknown role carries a structure')
        encoded = legacy.canonical_encoded(structure) if structure is not None else ''
        if structure is not None and not encoded:
            raise ContractViolation(f'unparseable {name} structure; use JSON null for explicitly unknown')
        states[name], smiles[name] = state, encoded
        if name == 'Curing':
            continue
        share = number(item.get('share'), f'{name} share', 0, 1, allow_none=True)
        if ((state == 'Absent' and share not in (None, 0)) or (state == 'Present' and share == 0)
                or (state == 'Unknown' and share is not None)):
            raise ContractViolation(f'{name} share conflicts with actual role')
        shares[name] = 0.0 if state == 'Absent' else share
    left, right = (shares[role] for role in ('Main', 'Co'))
    if None not in (left, right) and any(states[x] == 'Present' for x in ('Main', 'Co')) and not np.isclose(left + right, 1, atol=1e-8):
        raise ContractViolation('known active FR shares must sum to one')
    return states, smiles, (left, right)


def scene_baseline(task, scene, payload):
    if scene != 'Pred-B':
        if 'preknown_baseline' in payload:
            raise ContractViolation('this prospective scene forbids a measured comparator')
        return None
    if task not in legacy.BASELINE_TASKS or payload['material_role'] == 'Neat':
        raise ContractViolation('this endpoint/material has no permitted Pred-B comparator')
    comparator = payload.get('preknown_baseline')
    fields(comparator, MEASUREMENT_FIELDS, set(), 'independent baseline measurement')
    if (comparator['source_class'] != 'Independent_Measured' or comparator['endpoint'] != task
            or comparator['unit'] != UNITS[task] or any(comparator[key] is not True for key in MEASUREMENT_FLAGS)
            or not isinstance(comparator['evidence_id'], str) or not comparator['evidence_id'].strip()):
        raise ContractViolation('Pred-B requires an independently measured, matched, preknown comparator')
    raw_conditions = payload['conditions']
    baseline_conditions = comparator['test_conditions']
    fields(baseline_conditions, set(raw_conditions), set(), 'measured comparator endpoint conditions')
    for key, val in raw_conditions.items():
        other = baseline_conditions[key]
        if key in {'mode', 'atmosphere'}:
            match = isinstance(other, str) and val.strip().casefold() == other.strip().casefold()
        else:
            normalized = number(other, f'measured comparator {key}', np.nextafter(0.0, 1.0))
            match = abs(val - normalized) < 1e-10
        if not match:
            raise ContractViolation(f'measured comparator test condition does not match: {key}')
    return number(comparator['value'], 'measured comparator', 0)


def normalize_payload(task, scene, payload):
    if not isinstance(task, str) or not isinstance(scene, str) or task not in legacy.TASKS or scene not in SCENES or (task in legacy.BASE_ENDPOINT) != (scene == 'Pred-C'):
        raise ContractViolation('task and scenario do not match the release contract')
    fields(payload, REQUIRED, OPTIONAL, 'raw formulation')
    role = payload['material_role']
    if not isinstance(role, str) or role not in FORMULATION_ROLES:
        raise ContractViolation('unrecognized material_role')
    states, smiles, shares = parse_roles(payload)
    dose = number(payload['loading_wt_pct'], 'total additive loading', 0, 100, allow_none=True)
    mass = number(payload.get('reactive_resin_mass_fraction_wt_pct'), 'reactive resin mass fraction', 0, 100, allow_none=True)
    neat, reactive = role == 'Neat', role == 'Reactive_Resin_Replacement'
    if neat and (dose != 0 or states['Main'] != 'Absent' or states['Co'] != 'Absent'):
        raise ContractViolation('Neat must have explicit zero loading and neither FR role present')
    if reactive and (dose != 0 or not mass or states['Main'] != 'Present' or states['Co'] != 'Absent' or not smiles['Main']):
        raise ContractViolation('reactive resin must identify main, positive reactive mass and zero additive loading')
    if (not reactive and mass is not None) or (not neat and not reactive and (dose == 0 or states['Main'] == states['Co'] == 'Absent')):
        raise ContractViolation('material role conflicts with loading or represented composition')
    conditions = payload['conditions']
    endpoint = legacy.BASE_ENDPOINT.get(task, task)
    mandatory = {'thickness_mm', 'flux_kW_m2'} if endpoint in legacy.CONES else (
        {'thickness_mm'} if scene == 'Pred-B' and endpoint == 'LOI' else set())
    fields(conditions, mandatory, CONDITION_FIELDS[endpoint], 'planned endpoint conditions')
    for key, value in conditions.items():
        if key in {'mode', 'atmosphere'}:
            if not isinstance(value, str) or not value.strip():
                raise ContractViolation(f'invalid condition {key}')
        else:
            number(value, key, np.nextafter(0.0, 1.0))
    prep = payload.get('preparation')
    if prep is not None and (prep not in legacy.PREP_CATEGORIES.values() or neat):
        raise ContractViolation('preparation must be prospectively declared and applicable')
    curing = payload.get('curing_class')
    if (curing is not None and (not isinstance(curing, str) or curing not in {'aromatic_diamine', 'anhydride', 'other'}
                                or states['Curing'] != 'Present')):
        raise ContractViolation('curing class conflicts with explicit identity state')
    temperature = number(payload.get('cure_temp_c'), 'curing temperature', np.nextafter(0.0, 1.0), 500, allow_none=True)
    baseline = scene_baseline(task, scene, payload)
    return states, smiles, shares, dose, mass, conditions, prep, curing, temperature, baseline


def check_frame(frame, feature_names):
    columns = tuple(feature_names)
    FeatureInputContract(columns).check(frame)
    return frame


def verify_s1_scope(payload, selected_columns):
    """Refuse disjoint structures where an unchanged trained shape input is selected."""
    _, smiles, _ = parse_roles(payload)
    for role, structure in smiles.items():
        if not structure:
            continue
        affected = {f'{role}_RDKit_{name}' for name in SHAPE_DESCRIPTORS} & set(selected_columns)
        if affected and len(Chem.GetMolFrags(Chem.MolFromSmiles(structure))) > 1:
            raise ContractViolation(f'disconnected {role} has unsupported selected Hall-Kier input(s): {sorted(affected)}')


def raw_frame(task, scene, payload, feature_names, *, s1=False):
    """Build one array row in the exact input order declared by a bound checkpoint."""
    states, smiles, shares, dose, mass, conditions, prep, curing, temp, comparator = normalize_payload(task, scene, payload)
    columns = tuple(feature_names)
    if not columns or len(set(columns)) != len(columns) or FORBIDDEN_COLUMNS & set(columns):
        raise ContractViolation('illegal published schema')
    if any(c.startswith(('EP_matrix_', 'BDE_', 'Reported_Planned_')) for c in columns):
        raise ContractViolation('published schema includes historical or unauthorized prospective input')
    if len(BASELINE_COLUMNS.intersection(columns)) != int(scene == 'Pred-B'):
        raise ContractViolation('published comparator schema conflicts with requested scene')
    neat = payload['material_role'] == 'Neat'
    values = dict(Loading_wtPct=dose, Loading_Unknown=int(dose is None), Cure_Temp_C=temp, Cure_Temp_Unknown=int(temp is None),
                  Verified_Preknown_Baseline=comparator, Preparation_Not_Applicable=int(neat),
                  Extra_Known_Matched_Baseline=comparator,
                  Preparation_Unknown=int(prep is None and not neat), Curing_Identity_Unknown=int(not (smiles['Curing'] or curing)),
                  Curing_Class_AromaticDiamine=int(curing == 'aromatic_diamine'), Curing_Class_Anhydride=int(curing == 'anhydride'),
                  Reactive_Resin_Replacement=int(mass is not None),
                  Reactive_Resin_Mass_Fraction_wtPct=0 if mass is None else mass,
                  Additive_Loading_Not_Applicable=int(mass is not None))
    values.update({f'Preparation_{name}': int(prep == name) for name in legacy.PREP_CATEGORIES.values()})
    frozen.apply_conditions(values, {'Task': task, 'Conditions_JSON': json.dumps(conditions)})
    features.append_role_columns(values, states, smiles)
    features.append_formulation(values, states, smiles, shares, dose if mass is None else mass)
    rows = [legacy.computed_chemistry(x) for x in smiles.values() if x]
    # The union admits only deterministic V6 features, including absent/unknown role columns.
    allowed = set(values)
    for view in features.VIEW_MODES:
        allowed.update(frozen.view_columns(task, view, 'combined', scene))
    if set(columns).difference(allowed):
        raise ContractViolation(f'unknown generated features: {sorted(set(columns) - allowed)}')
    if s1:
        verify_s1_scope(payload, columns)
    array = features.raw_matrix([values], {row['Molecule_Key']: row for row in rows}, columns)
    return check_frame(pd.DataFrame(array, columns=columns, index=['prospective']), columns)


def fixture(task, *, flux=35.0, variant='ordinary'):
    """Transparent synthetic chemistry smoke input with no outcome or DFT data."""
    endpoint = legacy.BASE_ENDPOINT.get(task, task)
    conditions = {'thickness_mm': 3.0, 'flux_kW_m2': flux} if endpoint in legacy.CONES else {}
    if endpoint in {'LOI', 'UL94_V0'}:
        conditions = {'thickness_mm': 3.0}
    if endpoint == 'Tg':
        conditions = {'frequency_Hz': 1.0, 'ramp_C_min': 5.0, 'mode': 'single_cantilever'}
    if endpoint in {'TS_MPa', 'FS_MPa'}:
        conditions = {'rate_mm_min': 2.0}
    if endpoint == 'Char_yield':
        conditions = {'ramp_C_min': 10.0, 'atmosphere': 'N2'}
    obj = dict(material_role='Modified', loading_wt_pct=10.0, main={'state': 'Present', 'smiles': 'O=[PH]1Oc2ccccc2-c2ccccc21', 'share': 1.0},
               co={'state': 'Absent'}, curing={'state': 'Present', 'smiles': 'Nc1ccc(Cc2ccc(N)cc2)cc1'},
               conditions=conditions, preparation='additive', cure_temp_c=120.0, curing_class='aromatic_diamine')
    if variant == 'neat':
        obj.update(material_role='Neat', loading_wt_pct=0, main={'state': 'Absent'}, preparation=None)
    elif variant == 'unknown':
        obj['main']['smiles'] = None
    elif variant == 'fragment':
        obj['curing']['smiles'] += '.CC'
    elif variant != 'ordinary':
        raise ValueError(f'unknown fixture {variant}')
    return obj
