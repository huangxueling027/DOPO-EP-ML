"""Train one fixed estimator family in two otherwise identical P–X BDE arms."""

import argparse
from hashlib import sha256
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FROZEN = HERE.parent / 'V6_Final_Frozen_Modeling_Data'
SCHEMA = FROZEN / 'V6_Final_Feature_Matrix_Schema.json'
MATRIX = FROZEN / 'V6_Final_Feature_Matrices.npz'
FOLDS = FROZEN / 'V6_Final_Fold_Membership.csv'
PREVIOUS_MANIFEST = HERE.parent / 'V6_Final_BDE_and_S2_Optimization' / 'Final_BDE_S2_Artifacts_SHA256.csv'
COHORTS = HERE / 'PX04_Cohort_Membership.csv'
COVERAGE = HERE / 'PX04_Task_Paired_Coverage.csv'
SUPPORT = HERE / 'PX04_Fold_Feasibility.csv'
FREEZE = HERE / 'PX05_Search_Freeze.json'
EVENTS = HERE / 'PX05_Fit_Events.jsonl'
FITS_LIMIT = 1200
BOND_TYPES = ('P-H', 'P-C', 'P-N', 'P-O', 'P-S')
TASKS = ('PHRR', 'THR', 'TS_MPa', 'FS_MPa', 'Tg', 'Delta_PHRR', 'Delta_THR', 'Char_yield', 'Delta_CY',
         'LOI', 'UL94_V0', 'Delta_LOI')
PARAMETERS = {'n_estimators': 48, 'max_depth': 6, 'min_samples_leaf': 3, 'max_features': 1.0, 'n_jobs': 1}


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def digest(path):
    with path.open('rb') as fp:
        from hashlib import file_digest
        return file_digest(fp, 'sha256').hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def passed(value):
    return str(value).casefold() in {'true', 'yes', '1'}


def known_schema_view(task):
    return ('Pred-C' if task.startswith('Delta_') else 'Pred-A') + '/compact/combined'


def common_columns(task, schema):
    prescribed = schema['Tasks'][task]['Arms'][known_schema_view(task)]['columns']
    if any('baseline' in s.casefold() or 'matrix_' in s.casefold() or 'bde' in s.casefold() for s in prescribed):
        raise ValueError(f'Post-experiment feature in {task} frozen compact main view')
    # A fixed role-symmetric exclusion makes this new simple learner independent of
    # the disconnected-graph shape descriptors while retaining all other legal inputs.
    columns = [s for s in prescribed if s.rsplit('_', 1)[-1].casefold() not in {'kappa1', 'kappa2', 'kappa3', 'phi'}]
    if len(columns) != len(set(columns)):
        raise ValueError(f'Duplicate feature columns for {task}')
    return columns


def cohort_for(cohorts, task, cohort):
    part = cohorts[(cohorts.Task == task) & (cohorts.Cohort == cohort)].copy().set_index('Record_ID', verify_integrity=True)
    if part.empty or not part.Bond_Type.isin(BOND_TYPES).all():
        raise ValueError(f'Invalid cohort/BDE bond type: {task}/{cohort}')
    part['Target'] = pd.to_numeric(part.Target, errors='raise')
    part['BDE_kJ_mol'] = pd.to_numeric(part.BDE_kJ_mol, errors='raise')
    if not np.isfinite(part[['Target', 'BDE_kJ_mol']]).all().all() or (part.BDE_kJ_mol <= 0).any():
        raise ValueError(f'Invalid target or BDE information: {task}/{cohort}')
    return part


def task_splits(task, part, membership):
    inherited = membership[(membership.Task == task) & membership.Record_ID.isin(part.index)].copy()
    if not inherited.Group_B_ID.eq(inherited.Record_ID.map(part.Group_B_ID)).all():
        raise ValueError(f'Group mismatch {task}')
    held_outer = inherited[inherited.Split_Role.eq('outer_test')]
    if not held_outer.Record_ID.is_unique or set(held_outer.Record_ID) != set(part.index):
        raise ValueError(f'Duplicate or missing outer held rows: {task}')
    if not held_outer.Outer_Fold.eq(held_outer.Record_ID.map(part.Outer_Fold)).all():
        raise ValueError(f'Incorrect outer metadata: {task}')
    for outer in range(1, 6):
        folded = inherited[inherited.Outer_Fold.eq(str(outer))]
        for inner in range(6):
            labels = ('outer_train', 'outer_test') if inner == 0 else ('inner_train', 'inner_validation')
            block = folded[folded.Inner_Fold.eq(str(inner) if inner else '')]
            f, v = (block[block.Split_Role.eq(label)].Record_ID.tolist() for label in labels)
            if len(f) != len(set(f)) or len(v) != len(set(v)) or set(f) & set(v) or \
                    set(part.loc[f].Group_B_ID) & set(part.loc[v].Group_B_ID):
                raise ValueError(f'Group or record overlap in {task} {outer}/{inner}')
            if len(set(part.loc[f].Group_B_ID)) < 2 or not v or part.loc[f].BDE_kJ_mol.nunique() < 2:
                raise ValueError(f'Training support or BDE variability is inadequate in {task} {outer}/{inner}')
            if task == 'UL94_V0' and (set(part.loc[f].Target) != {0, 1} or set(part.loc[v].Target) != {0, 1}):
                raise ValueError(f'Incomplete UL94 class coverage in {outer}/{inner}')
            yield outer, inner, sorted(f), sorted(v)


def freeze():
    if FREEZE.exists():
        raise RuntimeError('The search is already frozen')
    prior = read_csv(PREVIOUS_MANIFEST).set_index('Path')
    for path in (SCHEMA, MATRIX, FOLDS):
        if prior.at[relative(path), 'SHA256'] != digest(path):
            raise ValueError(f'Input differs from accepted protected hash: {path}')
    membership = read_csv(FOLDS).query('Analysis_Set == "Primary_Group_B_Final"')
    covered = read_csv(COVERAGE).set_index('Task', verify_integrity=True)
    cohorts = read_csv(COHORTS)
    schema = read_json(SCHEMA)
    plan = []
    total = 0
    for cohort, support_field in (('AB_DFT_PX', 'AB_All_Folds_Supported'), ('C_DFT_PLUS_ML_PX', 'C_All_Folds_Supported')):
        for task in TASKS:
            gate = passed(covered.at[task, support_field])
            if cohort.startswith('C_'):
                gate &= int(covered.at[task, 'ML_Eligible_Rows']) > 0
            reason = 'Frozen group/target/BDE support or same-endpoint ML gate did not pass'
            splits = []
            if gate:
                if total + 90 <= FITS_LIMIT:
                    part = cohort_for(cohorts, task, cohort)
                    splits = list(task_splits(task, part, membership))
                    total += 90
                    reason = ''
                else:
                    reason = '1200 fit unit cap, later in registered priority'
            plan.append({'Task': task, 'Cohort': cohort, 'Status': 'Scheduled' if splits else 'Not_Executed',
                         'Reason': reason, 'Planned_Units': 90 if splits else 0, 'Splits': splits,
                         'View': known_schema_view(task), 'Common_Columns': common_columns(task, schema)})
    definition = {'Status': 'Frozen_Pre_Fit', 'Fit_Cap': FITS_LIMIT, 'Planned_Units': total, 'Plan': plan,
                  'Runner_SHA256': digest(Path(__file__)),
                  'Inputs': {relative(path): digest(path) for path in (SCHEMA, MATRIX, FOLDS, COVERAGE, COHORTS, SUPPORT)},
                  'Design': 'Exact A/B same frozen cohort, training lists, feature base and seed. B appends raw historical P–X BDE in kJ/mol.',
                  'Model': {'Regression': 'ExtraTreesRegressor', 'Classification': 'ExtraTreesClassifier', **PARAMETERS},
                  'Seed': '42000 + 100 * outer + inner; same for both arms',
                  'Fit_Accounting': 'One shared train-only median imputer and two estimator.fit calls per split. Trees internal to one ExtraTrees estimator follow existing constituent_count convention.',
                  'Selection': 'Predeclared single model and view. 25 inner validations per task/paired cohort saved as diagnostics; no candidate ranking, no score-dependent tuning.',
                  'Common_Feature_Policy': 'Frozen compact/combined without any measured baseline. Kappa1/2/3 and Phi removed symmetrically; append fixed actual P–X one-hot in both arms.',
                  'Threshold': .5, 'Report': 'Regression pooled R2/MAE/RMSE/equal-group MAE, classification Macro-F1/AP/ROC, plus folds and fixed-OOF Group-B bootstrap',
                  'Stop': 'Fail closed on hash, fit budget, missing fold/class/group support, or nonfinite prediction. Ignore outer performance for any decision.'}
    save_json(FREEZE, definition)
    print(f'{total} units frozen, {total // 90} paired cohorts', flush=True)


class FitLedger:
    def __init__(self, cap, path=EVENTS):
        self.cap, self.path = cap, path
        self.charges = set()
        self.total = 0
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                event = json.loads(line)
                if event['Key'] in self.charges or event['Running_Total'] != self.total + 1:
                    raise ValueError('Inconsistent counted fit log')
                self.charges.add(event['Key'])
                self.total += 1

    def charge(self, key):
        if key in self.charges:
            raise RuntimeError(f'Fit was already started without reusable checkpoint: {key}')
        if self.total == self.cap:
            raise RuntimeError('Frozen fit budget exhausted')
        self.total += 1
        with self.path.open('a', encoding='utf-8') as fp:
            fp.write(json.dumps({'Key': key, 'Units': 1, 'Running_Total': self.total}) + '\n')
        self.charges.add(key)


def arrays(task, columns, part, schema, archive):
    definition = schema['Tasks'][task]
    positions = {s: i for i, s in enumerate(definition['Columns'])}
    base = pd.DataFrame(archive[task][:, [positions[c] for c in columns]],
                        index=definition['Record_ID'], columns=columns).loc[part.index]
    assert np.allclose(pd.Series(definition['Target'], index=definition['Record_ID']).loc[part.index].astype(float),
                       part.Target, rtol=1e-12, atol=1e-10), task
    assert pd.Series(definition['Group_B_ID'], index=definition['Record_ID']).loc[part.index].eq(part.Group_B_ID).all(), task
    for bond in BOND_TYPES:
        base['PX_Bond_Type_' + bond] = part.Bond_Type.eq(bond).astype(float)
    if np.isinf(base.to_numpy()).any():
        raise ValueError(f'Invalid infinite common feature: {task}')
    return base


def payload(receipt):
    path = ROOT / receipt['Path']
    if not path.resolve().is_relative_to(HERE) or digest(path) != receipt['SHA256']:
        raise ValueError(f'Saved fitted artifacts changed: {path}')
    return joblib.load(path)


def model_receipt(path, obj):
    pending = path.with_suffix('.tmp')
    joblib.dump(obj, pending, compress=3)
    pending.replace(path)
    return {'Path': relative(path), 'SHA256': digest(path)}


def fit_partition(folder, ledger, plan, outer, inner, train, held, x, part, freeze_hash):
    task, cohort = plan['Task'], plan['Cohort']
    fold_receipt = folder / 'partition.json'
    identity = {'Task': task, 'Cohort': cohort, 'Outer_Fold': outer, 'Inner_Fold': inner,
                'Train': train, 'Held': held, 'Freeze_SHA256': freeze_hash}
    if fold_receipt.exists():
        previous = read_json(fold_receipt)
        if previous['Identity'] != identity:
            raise ValueError('Recovered fold receipt does not match frozen partition')
        for model in previous['Models'].values():
            path = ROOT / model['Path']
            if not path.resolve().is_relative_to(HERE) or digest(path) != model['SHA256']:
                raise ValueError('Existing checkpoint hash mismatch')
        return
    slug = f'{task}/{cohort}/{outer}/{inner}'
    folder.mkdir(exist_ok=True, parents=True)
    preprocessing = folder / 'preprocessor.json'
    if preprocessing.exists():
        imputer_meta = read_json(preprocessing)
        imputer = payload(imputer_meta)
    else:
        ledger.charge(slug + '/Common_Median_Imputer')
        imputer = SimpleImputer(strategy='median', keep_empty_features=True).fit(x.loc[train])
        imputer_meta = model_receipt(folder / 'preprocessor.joblib', imputer)
        save_json(preprocessing, imputer_meta)
    x_train, x_held = imputer.transform(x.loc[train]), imputer.transform(x.loc[held])
    assert np.isfinite(x_train).all() and np.isfinite(x_held).all()
    predictions, models = {}, {'Preprocessor': imputer_meta}
    classified = task == 'UL94_V0'
    for arm in ('Without_BDE', 'With_BDE'):
        estimator_path = folder / f'{arm}.json'
        with_bde = arm == 'With_BDE'
        f = np.column_stack((x_train, part.loc[train].BDE_kJ_mol)) if with_bde else x_train
        v = np.column_stack((x_held, part.loc[held].BDE_kJ_mol)) if with_bde else x_held
        if estimator_path.exists():
            models[arm] = read_json(estimator_path)
            model = payload(models[arm])
        else:
            ledger.charge(slug + '/' + arm + '_Estimator')
            constructor = ExtraTreesClassifier if classified else ExtraTreesRegressor
            model = constructor(random_state=42000 + 100 * outer + inner, **PARAMETERS).fit(f, part.loc[train].Target)
            models[arm] = model_receipt(folder / f'{arm}.joblib', model)
            save_json(estimator_path, models[arm])
        if classified:
            assert model.classes_.tolist() == [0, 1]
            score = model.predict_proba(v)[:, 1]
            pred = (score >= .5).astype(int)
        else:
            score = None
            pred = model.predict(v)
        assert np.isfinite(pred).all() and (score is None or np.isfinite(score).all())
        predictions[arm] = {'Prediction': pred.tolist(), 'Probability': None if score is None else score.tolist()}
    save_json(fold_receipt, {'Identity': identity, 'Models': models, 'Predictions': predictions,
                            'Common_Columns': x.columns.tolist(), 'Group_Overlap': 0})


def run():
    frozen = read_json(FREEZE)
    freeze_hash = digest(FREEZE)
    if frozen['Runner_SHA256'] != digest(Path(__file__)):
        raise ValueError('Implementation changed after freeze')
    for rp, expected in frozen['Inputs'].items():
        if digest(ROOT / rp) != expected:
            raise ValueError(f'Input changed after freeze: {rp}')
    schema, cohorts = read_json(SCHEMA), read_csv(COHORTS)
    ledger = FitLedger(frozen['Planned_Units'])
    with np.load(MATRIX, allow_pickle=False) as archive, threadpool_limits(limits=1):
        for plan in frozen['Plan']:
            if plan['Status'] != 'Scheduled':
                continue
            task, cohort = plan['Task'], plan['Cohort']
            part = cohort_for(cohorts, task, cohort)
            x = arrays(task, plan['Common_Columns'], part, schema, archive)
            for outer, inner, train, held in plan['Splits']:
                folder = HERE / 'PX05_Runs' / task / cohort / f'outer_{outer}' / f'split_{inner}'
                fit_partition(folder, ledger, plan, outer, inner, train, held, x, part, freeze_hash)
            print(f'{task} {cohort} complete ({len(part)} rows); cumulative {ledger.total}', flush=True)
    if ledger.total != frozen['Planned_Units']:
        raise ValueError('Executed fit receipts do not match frozen count')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('freeze', 'run'))
    (freeze if parser.parse_args().phase == 'freeze' else run)()
