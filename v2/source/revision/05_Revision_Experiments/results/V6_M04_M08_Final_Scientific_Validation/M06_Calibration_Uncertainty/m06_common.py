"""Shared paths and strict identities for M06. No external-label inputs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
RESULTS = STAGE.parent
ROOT = HERE.parents[4]
FROZEN = RESULTS / 'V6_Final_Frozen_Modeling_Data'
P1 = RESULTS / 'V6_Final_Model_Release_HC05_P1'
HC05 = RESULTS / 'V6_Final_Model_Release_MI05_HC05'
HC04 = RESULTS / 'V6_Historical_Champion_Integration' / 'HC03_HC04'
S202 = RESULTS / 'V6_Final_BDE_and_S2_Optimization'
ALPHA = .1


def csv_in(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')


def json_in(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def csv_out(name, data):
    path = HERE / name
    partial = path.with_suffix(path.suffix + '.tmp')
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    frame.to_csv(partial, index=False, encoding='utf-8-sig', lineterminator='\n')
    partial.replace(path)


def json_out(path, data):
    partial = path.with_suffix(path.suffix + '.tmp')
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    partial.replace(path)


def sha(path):
    with path.open('rb') as resource:
        return hashlib.file_digest(resource, 'sha256').hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def key(kind, task, scene, model):
    return dict(Task=task, Scenario=scene, Model_ID=model,
                Cohort_ID='Formal_Frozen_Roster' if kind != 'Research' else 'Formal_Research_Existing_Outer_Roster',
                Protocol_ID={'Application':'M06_Fixed_Released_Recipe_Empirical_GB90',
                             'Research':'M06_Archive_Inner_Empirical_GB90',
                             'Class':'M06_HC04_Existing_Calibrated_Probability_Diagnostic'}[kind])


def width(errors, groups):
    """Weighted order statistic, one equal total weight per calibration group."""
    data = pd.DataFrame({'error': np.asarray(errors, dtype=float), 'group': np.asarray(groups)})
    assert not data.empty and np.isfinite(data.error).all() and data.error.ge(0).all()
    if data.group.nunique() < 8:
        raise ValueError('Fewer than eight calibration Group-Bs; an empirical tail is not supported')
    data['weight'] = 1. / data.groupby('group').error.transform('size')
    data = data.sort_values('error', kind='stable')
    position = int(np.searchsorted(data.weight.cumsum().to_numpy(), (1-ALPHA)*data.weight.sum(), side='left'))
    return float(data.error.iloc[position])


def primary():
    target = csv_in(FROZEN/'V6_Final_Task_Eligibility.csv').query('Formal_Admission == "Yes"')
    folds = csv_in(FROZEN/'V6_Final_Fold_Membership.csv').query('Analysis_Set == "Primary_Group_B_Final"')
    assert len(target) == 4186 and target.Group_B_ID.nunique() == 121
    return target, folds


def partition(folds, task, outer, inner):
    labels = ('inner_train','inner_validation') if inner else ('outer_train','outer_test')
    part = folds[(folds.Task == task) & (folds.Outer_Fold == str(outer)) & (folds.Inner_Fold == str(inner or ''))]
    assert set(part.Split_Role) == set(labels) and part.Record_ID.is_unique
    training, held = [part[part.Split_Role.eq(role)].set_index('Record_ID').Group_B_ID for role in labels]
    assert set(training).isdisjoint(held) and set(training.index).isdisjoint(held.index)
    return training, held
