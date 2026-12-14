"""Scenario-specific V6 release resolver with no historical-model fallback."""
from argparse import ArgumentParser
import hashlib
import importlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MANIFEST = HERE / 'HC05_Model_Release_Manifest.json'
PIN = HERE / 'HC05_Model_Release_Manifest.sha256'
SCENARIOS = {'Pred-A', 'Pred-B', 'Pred-C'}


class ReleaseRejected(ValueError):
    """An artifact, input, or scene failed the release policy."""


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def pinned_path(relative, checksum, *, release_only=False):
    path = ROOT / relative
    base = HERE if release_only else ROOT
    if not path.is_file() or not path.resolve().is_relative_to(base) or sha(path) != checksum:
        raise ReleaseRejected(f'Artifact identity mismatch: {relative}')
    return path


def release_manifest():
    if not MANIFEST.is_file() or not PIN.is_file() or sha(MANIFEST) != PIN.read_text(encoding='ascii').strip():
        raise ReleaseRejected('V6 release manifest is missing or its digest does not match')
    data = json.loads(MANIFEST.read_text(encoding='utf-8-sig'))
    if data.get('Release_ID') != 'V6_Final_Model_Release_MI05_HC05':
        raise ReleaseRejected('Only the MI05/HC05 V6 release identifier is accepted')
    return data


def verify_scene(task, scenario):
    if scenario not in SCENARIOS:
        raise ReleaseRejected(f'Unsupported prediction scenario: {scenario}')
    if task.startswith('Delta_') != (scenario == 'Pred-C'):
        raise ReleaseRejected('Absolute and direct delta tasks use distinct release scenarios')


def resolve_from(manifest, task, scenario):
    verify_scene(task, scenario)
    matches = [entry for entry in manifest['Bindings'] if (entry['Task'], entry['Scenario']) == (task, scenario)]
    if len(matches) != 1 or matches[0]['Status'] != 'Released':
        detail = matches[0]['Reason'] if len(matches) == 1 else 'No unique binding'
        raise ReleaseRejected(f'{task}/{scenario} is not released: {detail}')
    entry = matches[0]
    for record in manifest['Pinned_Code_And_Data']:
        pinned_path(record['Path'], record['SHA256'])
    return entry


def named_matrix(frame, columns):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ReleaseRejected('A nonempty named pandas feature matrix is required')
    if not frame.columns.is_unique or list(frame.columns) != list(columns):
        raise ReleaseRejected('Feature names and order do not match the exact trained schema')
    if any(dtype.kind not in 'fiu' for dtype in frame.dtypes):
        raise ReleaseRejected('Only numeric typed columns may enter the trained estimator')
    if np.isinf(frame.to_numpy(dtype=float)).any():
        raise ReleaseRejected('Infinite feature values are outside the input contract')
    return frame


def original_prediction(task, model, X):
    if task == 'UL94_V0':
        if not hasattr(model, 'predict_proba') or list(model.classes_) != [0, 1]:
            raise ReleaseRejected('Released UL94 requires binary probabilities with labels 0 and 1')
        prob = model.predict_proba(X)[:, 1]
        if not np.isfinite(prob).all() or not np.logical_and(0 <= prob, prob <= 1).all():
            raise ReleaseRejected('Classifier returned illegal probabilities')
        return [{'Prediction': int(p >= .5), 'Probability_Positive': float(p), 'Threshold': .5,
                 'Score_Kind': 'Raw_Probability_M06_Calibration_Pending'} for p in prob]
    values = np.asarray(model.predict(X), dtype=float)
    if not np.isfinite(values).all():
        raise ReleaseRejected('Estimator returned nonfinite physical predictions')
    if (not task.startswith('Delta_') and (values < 0).any()) or (task in {'LOI', 'Char_yield'} and (values > 100).any()):
        raise ReleaseRejected('Estimator prediction is outside the endpoint physical boundary')
    return [{'Prediction': float(value), 'Score_Kind': 'Original_Units'} for value in values]


def selected_topology_guard(material, trained_columns):
    """Refuse a disconnected graph when the exact M02 fit selected its shape index."""
    topology = {'kappa1', 'kappa2', 'kappa3', 'phi'}
    for role, prefix in (('main', 'Main_'), ('co', 'Co_'), ('curing', 'Curing_')):
        part = material.get(role, {})
        if not isinstance(part, dict) or str(part.get('state', '')).casefold() != 'present':
            continue
        smiles = part.get('smiles') or ''
        selected = [c for c in trained_columns if c.startswith(prefix) and c.rsplit('_', 1)[-1].casefold() in topology]
        if isinstance(smiles, str) and '.' in smiles and selected:
            raise ReleaseRejected(f'Disconnected {role} structure is incompatible with selected topology columns: {selected}')


def predict_from_features(entry, frame):
    task, scenario = entry['Task'], entry['Scenario']
    verify_scene(task, scenario)
    named_matrix(frame, entry['Input_Columns'])
    from hc05_input import check_frame

    check_frame(frame, entry['Input_Columns'])
    if entry['Bundle_Kind'] not in {'M02_Full_Fit', 'Targeted_Strict_Preknown_Full_Subset_Fit'}:
        raise ReleaseRejected('Unsupported V6 full-training payload type')
    for record in entry.get('Import_Code', []):
        path = pinned_path(record['Path'], record['SHA256'])
        sys.path.insert(0, str(path.parent))
        importlib.import_module(path.stem)
    model_path = pinned_path(entry['Model_Path'], entry['Model_SHA256'], release_only=True)
    bundle = joblib.load(model_path)
    if (bundle['task'], bundle['scene'], bundle['freeze_sha256'], list(bundle['columns'])) != (
        task, scenario, entry['Search_Freeze_SHA256'], entry['Estimator_Columns'],
    ):
        raise ReleaseRejected('Bundle task, scene, search hash or estimator features differ from release')
    ready = bundle['selector'].transform(frame).loc[:, entry['Estimator_Columns']]
    if not np.isfinite(ready.to_numpy(dtype=float)).all():
        raise ReleaseRejected('Training-compatible preprocessing returned nonfinite features')
    support = bundle.get('release_support')
    if support is None:
        raise ReleaseRejected('No training-derived support guard in the release bundle')
    excessive = []
    for column, rule in support.items():
        values = ready[column].to_numpy(dtype=float)
        if ((values < rule['lower'] - 1e-10) | (values > rule['upper'] + 1e-10) | (np.abs(values) > 8)).any():
            excessive.append(column)
    if excessive:
        raise ReleaseRejected('Severe out-of-support continuous inputs: ' + ', '.join(excessive))
    result = original_prediction(task, bundle['model'], ready.to_numpy(dtype=float))
    for record in result:
        record.update(Task=task, Scenario=scenario, Model_ID=entry['Model_ID'], Unit=entry['Unit'])
    return result


def predict_raw(task, scenario, material):
    manifest = release_manifest()
    entry = resolve_from(manifest, task, scenario)
    adapter = importlib.import_module(manifest['Raw_Adapter_Module'])
    raw = adapter.raw_frame(task, scenario, material, entry['Input_Columns'])
    adapter.verify_s1_scope(material, entry['Estimator_Columns'])
    return predict_from_features(entry, raw)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('task')
    parser.add_argument('scenario', choices=sorted(SCENARIOS))
    parser.add_argument('input_path', type=Path, help='JSON object containing a prospective material input')
    args = parser.parse_args()
    try:
        material = json.loads(args.input_path.read_text(encoding='utf-8-sig'))
        print(json.dumps(predict_raw(args.task, args.scenario, material), ensure_ascii=False))
    except (ReleaseRejected, ValueError, OSError, KeyError) as exc:
        parser.exit(2, f'Rejected: {exc}\n')


if __name__ == '__main__':
    main()
