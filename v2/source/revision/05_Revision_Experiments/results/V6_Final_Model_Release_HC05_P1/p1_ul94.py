"""Full-roster reconstruction of the registered HC04 UL94 fusion protocol."""
import argparse
from collections import Counter
from copy import copy
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = HERE.parents[3]
HC04 = RESULTS / 'V6_Historical_Champion_Integration' / 'HC03_HC04'
HC05 = RESULTS / 'V6_Final_Model_Release_MI05_HC05'
RUN = HERE / 'P105_UL94_Full_Fit'
PLAN = HERE / 'P105_UL94_Deployment_Preregistration.json'
BUNDLE = HERE / 'P105_UL94_Optimized_Deployment.json'
FIT_EVENTS = RUN / 'fit_units.jsonl'
PROBE = '__UNLABELLED_PROSPECTIVE_PROBE__'
MODEL_ID = 'V6_HC05_P1_Pred-A_UL94_HC04_Selected_Fusion_v1'
CAP = 400

for directory in (HC04, HC05):
    sys.path.insert(0, str(directory))
import hc04_run as hc
import hc04_engine as engine
import hc05_input as raw
import hc05_input_fixtures as fixtures

stable = hc.stable


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def pinned(path, checksum):
    real = ROOT / path
    if not real.resolve().is_relative_to(ROOT) or sha(real) != checksum:
        raise ValueError(f'Model/input digest mismatch: {path}')
    return real


def matrix(payload, columns, task='UL94_V0'):
    chemistry = stable.jh.chemistry
    scene = 'Pred-C' if task.startswith('Delta_') else 'Pred-A'
    states, smiles, shares, dose, mass, conditions, prep, curing, temperature, _ = raw.normalize_payload(task, scene, payload)
    base = [column for column in columns if column not in chemistry.ADDED]
    primary = raw.raw_frame(task, scene, payload, base)
    role_fields = dict(Loading_wtPct=dose, Loading_Unknown=int(dose is None),
                       Additive_Loading_Not_Applicable=int(mass is not None))
    raw.features.append_role_columns(role_fields, states, smiles)
    raw.features.append_formulation(role_fields, states, smiles, shares, dose if mass is None else mass)
    restored = chemistry.make_feature_row(role_fields, {role_fields[f'{k}_Key']: v for k, v in smiles.items() if v})
    for column in columns:
        if column in chemistry.ADDED:
            primary[column] = np.nan if restored[column] is None else float(restored[column])
    if set(primary.columns) != set(columns):
        raise ValueError('Augmented model raw inputs disagree with the registered HC04 view')
    primary = primary.loc[:, columns]
    raw.check_frame(primary, columns)
    fragment_counts = {role: pd.Series([len(Chem.GetMolFrags(Chem.MolFromSmiles(value))) if value else
                                       0 if states[role] == 'Absent' else np.nan], index=primary.index)
                       for role, value in smiles.items()}
    return primary, fragment_counts


class CountedLedger(engine.FitLedger):
    """Extend the original ledger to include actual preprocessing and estimator calls."""

    def __post_init__(self):
        super().__post_init__()
        self.phase = 'Tune'
        self.fit_events = [json.loads(row) for row in FIT_EVENTS.read_text(encoding='utf8').splitlines()] if FIT_EVENTS.exists() else []

    def count(self, stage, units, name):
        super().charge(stage, units)
        event = dict(Phase=stage, Component=name, Units=units, Cumulative=self.rows['Actual_Fits'])
        with FIT_EVENTS.open('a', encoding='utf-8') as output:
            output.write(json.dumps(event) + '\n')
        self.fit_events.append(event)

    def charge(self, stage, count, *, affine=False):
        self.phase = stage
        import inspect
        caller = inspect.currentframe().f_back.f_code.co_name
        self.count(stage, count, 'Calibrator' if caller == 'cal_fold' else 'Estimator')


class AccountedArrays(stable.SplitArrays):
    def get(self, spec, requested, saved=None, audit=False):
        if spec['Path'] != 'UL94' or self.data.extras:
            raise ValueError('Only the exact no-extra UL94 route is authorized')
        return super().get(spec, requested, saved=saved, audit=audit)


def split_receipts(data, spec, seed):
    ids = list(data.labels.index)
    final = [list(stable.split(data, number)) for number in hc.OUTER]
    meta = [{'ID': str(i), 'Train': train, 'Held': held,
             'Tune': hc.split_arrays(data, train, 3, seed + 10 * i, False)}
            for i, (train, held) in enumerate(hc.split_arrays(data, ids, 3, seed, False), 1)]
    for train, val in final + [[f['Train'], f['Held']] for f in meta] + [p for f in meta for p in f['Tune']]:
        if set(train) & set(val) or {data.groups[r] for r in train} & {data.groups[r] for r in val}:
            raise ValueError('Record/group crosses an HC04 deployment selection partition')
        if set(data.labels.loc[train]) != {0., 1.} or set(data.labels.loc[val]) != {0., 1.}:
            raise ValueError('No legal binary group-held partition')
    if sorted(rid for _, val in final for rid in val) != sorted(ids):
        raise ValueError('Original final group folds do not cover the full roster exactly once')
    return final, meta


def attach_probe(data, payload, old_record):
    result = copy(data)
    frames = {}
    for view, original in data.frames.items():
        candidate, fragments = matrix(payload, list(original.columns))
        if not np.allclose(candidate.iloc[0], original.loc[old_record], rtol=1e-10, atol=1e-9, equal_nan=True):
            bad = np.flatnonzero(~np.isclose(candidate.iloc[0], original.loc[old_record], rtol=1e-10, atol=1e-9, equal_nan=True))
            raise ValueError(f'Raw augmented {view} replay differs from frozen training inputs: {original.columns[bad].tolist()[:8]}')
        candidate.index = [PROBE]
        frames[view] = pd.concat([original, candidate])
    result.frames = frames
    result.applicability = {role: pd.concat([serie, pd.Series([fragments[role].iloc[0]], index=[PROBE])])
                            for role, serie in data.applicability.items()}
    result.__post_init__()
    return result


def develop():
    cfg_frozen, hc_hash = hc.checked_freeze()
    spec = cfg_frozen['Tasks']['UL94_V0']
    cfg, ledger, groups, parts, _ = stable.parent_inputs()
    cfg['Family_Definitions'] = cfg_frozen['Family_Definitions']
    case = next(row for row in cfg['Cases'] if row['Task'] == 'UL94_V0')
    cfg['Cases'] = [case]
    for protocol in spec['Protocols'].values():
        for candidate in protocol['Direct']:
            case['Registry'][candidate['ID']] = candidate
    data = next(stable.cases(cfg, ledger, groups, parts))
    menu = engine.frozen_menu(data, spec)
    data.frames = {view: data.frames[view] for view in dict.fromkeys(c['View'] for c in menu.values())}
    data.__post_init__()
    final, meta = split_receipts(data, spec, cfg_frozen['Seed'])
    schema = read_json(stable.FROZEN / 'V6_Final_Feature_Matrix_Schema.json')['Tasks']['UL94_V0']
    payload, old_record = fixtures.frozen_fixture('UL94_V0', schema['Arms']['Pred-A/compact/combined']['columns'])
    augmented = attach_probe(data, payload, old_record)
    plan = dict(Task='UL94_V0', Scenario='Pred-A', Source_HC04_SHA256=hc_hash, Max_Count=CAP,
                Original_Outer_Memberships_As_Deployment_Internal_Selection=final, Meta=meta,
                Confirmed_Mode='HC04 exact phase algorithm with no new menu/weight/selection/calibration rule',
                Empty_Probe_Outcome=PROBE, Real_Raw_Probe_From_Frozen_Record=old_record,
                Full_Training_Members=[dict(Record_ID=rid, Group_B_ID=data.groups[rid]) for rid in data.labels.index],
                Menu=spec['Protocols'], Weights=spec['Weights'], Seed=cfg_frozen['Seed'])
    if PLAN.exists() and read_json(PLAN) != plan:
        raise ValueError('Existing preregistration is different')
    engine.atomic_json(PLAN, plan)
    RUN.mkdir(exist_ok=True)
    fit = CountedLedger(RUN / 'budget.json', sha(PLAN), CAP)
    native_features = stable.h.fit_features
    native_support = stable.RobustSupport.fit

    def counted_features(*args, **kwargs):
        fit.count(fit.phase, 1, 'Feature_Selector')
        return native_features(*args, **kwargs)

    def counted_support(*args, **kwargs):
        fit.count(fit.phase, 1, 'Support_Transform')
        return native_support(*args, **kwargs)

    stable.h.fit_features = counted_features
    stable.RobustSupport.fit = counted_support
    previous_prepare = engine.prepared

    def accounted_prepare(data, requested, arrays, ledger, phase, audit=False):
        fit.phase = phase
        return previous_prepare(data, requested, arrays, ledger, phase, audit=audit)

    engine.prepared = accounted_prepare
    meta_parts = {name: [] for name in spec['Pair']}
    for i in meta:
        forecasts, oof, selection, errors, _ = engine.run_phase(data, 'Full', 'Meta', i['ID'], spec['Protocols'], menu,
            i['Train'], i['Held'], i['Tune'], RUN / 'Meta' / i['ID'], fit, sha(PLAN))
        if errors:
            raise ValueError(f'Original HC04 candidates failed: {errors[:2]}')
        engine.atomic_json(RUN / 'Meta' / i['ID'] / 'receipt.json', dict(OOF=oof, Selection=selection, Plan_SHA256=sha(PLAN)))
        for name, values in forecasts.items():
            meta_parts[name].append(values)
        print(f"Completed HC04 group-held meta fold {i['ID']}", flush=True)
    roster = list(data.labels.index)
    candidates = [pd.concat(meta_parts[name]).loc[roster] for name in spec['Pair']]
    weight, choices = engine.choose_weight(data.labels.loc[roster], *candidates, spec['Weights'], True)
    held = [PROBE]
    final_dir = RUN / 'Full_Roster'
    trials = [engine.tuning_fold(data, menu, final_dir / 'Tune' / str(i), left, right, fit, sha(PLAN))
              for i, (left, right) in enumerate(final, 1)]
    arr = AccountedArrays(augmented, roster, held)
    receipt = []
    for route in spec['Pair']:
        winner, score, trace = engine.select_route(data, spec['Protocols'][route]['Direct'], trials, final, 'All')
        new = engine.refit_component(augmented, winner, arr, 'Outer', final_dir / 'Models', fit, sha(PLAN))
        probability = pd.Series(new['Prediction'], index=held)
        _, cal = engine.cal_fold(data, winner['ID'], trials, roster, held, probability, 'Outer',
                                final_dir / 'Calibration', fit, sha(PLAN))
        receipt.append(dict(Protocol=route, Selection=winner, Internal_Selection_Macro_F1=score,
                            Trace=trace, Model_Path=new['Model_Path'], Model_SHA256=new['Model_SHA256'],
                            Applied_Columns=list(data.frames[winner['View']].columns), Calibrator=cal))
    engine.atomic_json(BUNDLE, dict(Model_ID=MODEL_ID, Meth='Registered HC04 Selection + Group-held meta fusion',
                                   Weight=weight, Weight_Trials=choices, Components=receipt, Raw_Fixture=payload,
                                   Plan_SHA256=sha(PLAN), Threshold=.5, Full_Training_Keys=len(roster),
                                   Group_Count=len({data.groups[rid] for rid in roster})))
    print(f"Actual counted fits {sum(item['Units'] for item in fit.fit_events)}", flush=True)


def predict_raw(task, scene, payload):
    if (task, scene) != ('UL94_V0', 'Pred-A'):
        raise ValueError('The optimized resolver only serves UL94_V0/Pred-A')
    receipt = read_json(BUNDLE)
    if receipt.get('Plan_SHA256') != sha(PLAN) or len(receipt['Components']) != 2:
        raise ValueError('Optimized HC04 deployment binding does not match preregistration')
    forecasts = []
    for item in receipt['Components']:
        original = joblib.load(pinned(item['Model_Path'], item['Model_SHA256']))
        cal = joblib.load(pinned(item['Calibrator']['Model_Path'], item['Calibrator']['Model_SHA256']))
        values, fragments = matrix(payload, item['Applied_Columns'])
        # Native normalisation can omit a mask when every observed fit/probe row is connected.
        if original.mode not in stable.MASKED_MODES:
            raw.verify_s1_scope(payload, original.prep['Core_Columns'])
        raw_score, kind = original.predict(values, applicability=fragments)
        if kind != 'raw_probability' or list(cal.classes_) != [0, 1]:
            raise ValueError('HC04 components must use comparable calibrated probability scales')
        forecasts.append(float(cal.predict_proba(engine.calibration_input(raw_score))[0, 1]))
    score = receipt['Weight'] * forecasts[0] + (1. - receipt['Weight']) * forecasts[1]
    engine.check_probabilities(np.asarray([score]))
    return [{'Task': task, 'Scenario': scene, 'Unit': 'binary V-0', 'Model_ID': MODEL_ID,
             'Prediction': int(score >= receipt['Threshold']), 'Probability_Positive': score,
             'Threshold': receipt['Threshold'], 'Score_Kind': 'HC04_Group_Held_Sigmoid_Then_Fusion'}]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['fit', 'replay'])
    with threadpool_limits(limits=1):
        if parser.parse_args().operation == 'fit':
            develop()
        else:
            print(json.dumps(predict_raw('UL94_V0', 'Pred-A', read_json(BUNDLE)['Raw_Fixture'])))
