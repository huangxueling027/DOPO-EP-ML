"""Full-roster refits using the unchanged, accepted M02 menu and selection rule."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = HERE.parents[3]
FROZEN = RESULTS / 'V6_Final_Frozen_Modeling_Data'
M02 = RESULTS / 'V6_M02_Primary_Modeling'
STABILITY = RESULTS / 'V6_Numerical_Stability_Correction'
SOURCE_OOF = FROZEN / 'M02_Formal_Run/V6_Final_M02_OOF.csv'
RUNS = HERE / 'HC05_Fit_Runs'
PLAN = HERE / 'HC05_Deployment_Fit_Preregistration.json'
sys.path[:0] = [str(M02), str(FROZEN), str(STABILITY)]
import m02_train as m
from freeze_training_search import FILES, EXPECTED, verify_frozen
from stability_preprocessor import continuous_column
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def rel(path):
    return path.relative_to(ROOT).as_posix()


def cost(family, definitions, option):
    units = m.constituent_count(family, definitions[family][option])
    # SVR additionally fits the already registered target StandardScaler.
    return units, int(family == 'SVR')


def definitions_for(config, task):
    return config['Family_Definitions']['Classification' if task == 'UL94_V0' else 'Regression']


def preregister():
    config, digest = verify_frozen()
    cases = [c for c in config['Cases'] if c['Analysis_Set'] == m.PRIMARY]
    assert len(cases) == 12
    entries, rows = {}, []
    for case in cases:
        task = case['Task']
        definitions = definitions_for(config, task)
        candidates = list(map(m.settings, case['Candidates']))
        views = list(dict.fromkeys(c[0] for c in candidates))
        weighted = [cost(fam, definitions, opt) for _, _, fam, opt in candidates]
        # The refit winner is not known a priori, so reserve the worst frozen-menu cost.
        cap = 5 * (sum(sum(item) for item in weighted) + len(views)) + max(map(sum, weighted)) + 1
        entries[task] = {'Case': case, 'Max_Units': cap, 'Views': views, 'Scenario': m.scenario(task),
                         'Full_Training_Records': EXPECTED[task]}
        rows.append({'Task': task, 'Scenario': m.scenario(task), 'Status': 'Planned_Exact_Existing_M02_Protocol',
                     'Training_Rows': EXPECTED[task], 'Selection_Partitions': 5, 'Existing_Options': len(candidates),
                     'Train_Views_Per_Partition': len(views), 'Maximum_Counted_Units': cap,
                     'Rationale': 'Same original train-only selector, family menu, seed, scoring and tie-break; no measured baseline.'})
        if m.scenario(task) == 'Pred-A':
            rows.append({'Task': task, 'Scenario': 'Pred-B', 'Status': 'Blocked_Pending_Exact_Protocol_Reconstruction',
                         'Training_Rows': '', 'Selection_Partitions': '', 'Existing_Options': '',
                         'Train_Views_Per_Partition': '', 'Maximum_Counted_Units': 0,
                         'Rationale': 'No authenticated full-roster condition-specific bundle; strict preknown is separate from historical mixed routes. Requires exact original routing and crossfit, not a fold winner.'})
        else:
            rows.append({'Task': task, 'Scenario': 'Conditional_Delta', 'Status': 'Blocked_Pending_Exact_Protocol_Reconstruction',
                         'Training_Rows': '', 'Selection_Partitions': '', 'Existing_Options': '',
                         'Train_Views_Per_Partition': '', 'Maximum_Counted_Units': 0,
                         'Rationale': 'Conditional Delta requires exact fold-fit baseline-input and role semantics; archived fold model is not deployment.'})
    freeze = {'Protocol': 'Existing M02 formal algorithm, full-roster deployment only', 'Input_Freeze_SHA256': digest,
              'Runner_SHA256': m.sha(Path(__file__)), 'Inherited_Trainer_SHA256': m.sha(Path(m.__file__)),
              'Tasks': entries, 'Selection_Roles': ['outer_train', 'outer_test'],
              'Selection_Note': 'Original outer Group-B memberships reused only as internal release folds on full training data. Saved OOF remains the original nested evaluation. These development scores are not external validation.',
              'Source_OOF': rel(SOURCE_OOF), 'Source_OOF_SHA256': m.sha(SOURCE_OOF),
              'Total_Maximum_Counted_Units': sum(t['Max_Units'] for t in entries.values()),
              'Count_Rule': 'One selector per fitted view; one fit per estimator constituent; one separately trained target scaler for SVR. Attempts charged before execution. No additional menus.'}
    if PLAN.exists():
        if m.read_json(PLAN) != freeze:
            raise RuntimeError('Existing deployment plan differs from exact input binding')
    else:
        m.save_json(PLAN, freeze)
        m.write_csv(HERE / 'HC05_Deployment_Fit_Plan.csv', rows)
    return freeze


class FitLedger:
    def __init__(self, path, cap):
        self.path = path
        self.cap = cap
        self.events = []
        if path.exists():
            self.events = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        self.keys = {event['Key'] for event in self.events}
        if len(self.keys) != len(self.events) or self.total > cap:
            raise ValueError('Invalid pre-existing fit charge ledger')

    @property
    def total(self):
        return sum(sum(event['Counts'].values()) for event in self.events)

    def charge(self, key, counts):
        required = sum(counts.values())
        if key in self.keys or self.total + required > self.cap:
            raise ValueError(f'Repeated or out-of-budget authorized fit: {key}')
        event = {'Key': key, 'Counts': counts, 'Running_Total': self.total + required}
        with self.path.open('a', encoding='utf-8') as out:
            out.write(json.dumps(event) + '\n')
        self.events.append(event)
        self.keys.add(key)


def primary_inputs(task):
    admission = {r['Record_ID']: r for r in m.table(FROZEN / FILES['ledger'])
                 if r['Formal_Admission'] == 'Yes' and r['Task'] == task}
    group_map = {rid: row['Group_B_ID'] for rid, row in admission.items()}
    labels = pd.Series({rid: float(admission[rid]['Target_Usable']) for rid in sorted(admission)})
    if task == 'UL94_V0':
        labels = labels.astype(int)
    folds = defaultdict(lambda: defaultdict(list))
    for row in m.table(FROZEN / FILES['folds']):
        if row['Analysis_Set'] != m.PRIMARY or row['Task'] != task or row['Inner_Fold']:
            continue
        rid = row['Record_ID']
        if group_map[rid] != row['Group_B_ID']:
            raise ValueError('Frozen membership group disagrees with admission')
        folds[int(row['Outer_Fold'])][row['Split_Role']].append(rid)
    held = []
    for row in folds.values():
        train, test = row['outer_train'], row['outer_test']
        assert len(train) == len(set(train)) and len(test) == len(set(test))
        assert set(train) | set(test) == set(admission) and not set(train) & set(test)
        assert not {group_map[rid] for rid in train} & {group_map[rid] for rid in test}
        held.extend(test)
    assert len(admission) == EXPECTED[task] and len(folds) == 5
    assert len(held) == len(set(held)) == len(admission)
    assert np.isfinite(labels.to_numpy()).all()
    return labels, group_map, folds


def selection(task, fold, train, held, views, settings, labels, group_map, definitions, seed, ledger):
    classified = task == 'UL94_V0'
    entries = {}
    for view, frame in views.items():
        ledger.charge(f'{fold}/{view}/selector', {'Feature_Selector': 1})
        fit, val, _, prep = m.make_selection(frame, train, held, labels.loc[train], classified)
        arrays = {}
        y_held = labels.loc[held]
        for pos, (v, k, fam, opt) in enumerate(settings):
            if v != view:
                continue
            if k not in arrays:
                columns = m.columns_for_k(fit.columns, prep.ranks_, k)
                arrays[k] = (fit.loc[:, list(columns)].to_numpy(), val.loc[:, list(columns)].to_numpy())
            tr, te = arrays[k]
            units, scaler = cost(fam, definitions, opt)
            ledger.charge(f'{fold}/{pos}/fit', {'Estimator': units, 'Target_Scaler': scaler})
            try:
                model = m.estimator(fam, opt, definitions, classified, seed)
                model.fit(tr, labels.loc[train].to_numpy())
                p, s, _ = m.predict(model, te, classified)
                if not np.isfinite(p).all() or not np.isfinite(s).all():
                    raise ValueError('Nonfinite prediction')
                groups = [group_map[rid] for rid in held]
                loss = m.candidate_loss(y_held, p, s, groups, classified)
                entries[str(pos)] = {'Loss': loss, 'Groups': len(set(groups)), 'Status': 'Success'}
            except Exception as error:
                entries[str(pos)] = {'Status': 'Failed', 'Error': f'{type(error).__name__}: {error}'[:350]}
    return entries


def train_task(task):
    started = perf_counter()
    freeze = m.read_json(PLAN)
    config = m.read_json(FROZEN / FILES['config'])
    freeze_hash = m.sha(PLAN)
    entry = freeze['Tasks'][task]
    case = entry['Case']
    job = RUNS / task
    job.mkdir(parents=True, exist_ok=True)
    receipt_path = job / 'full_fit_receipt.json'
    if receipt_path.exists():
        existing = m.read_json(receipt_path)
        assert existing['Plan_SHA256'] == freeze_hash and m.sha(ROOT / existing['Model_Path']) == existing['Model_SHA256']
        return existing
    if (m.sha(FROZEN / FILES['config']) != freeze['Input_Freeze_SHA256'] or
            m.sha(Path(__file__)) != freeze['Runner_SHA256']):
        raise ValueError('Deployment code or predecessor configuration differs from plan')
    model_path = job / 'model.joblib'
    definitions = definitions_for(config, task)
    settings = list(map(m.settings, case['Candidates']))
    seed = config['Seed']
    classified = task == 'UL94_V0'
    labels, group_map, folds = primary_inputs(task)
    schema = m.read_json(FROZEN / FILES['schema'])
    ledger = FitLedger(job / 'fit_events.jsonl', entry['Max_Units'])
    with np.load(FROZEN / FILES['matrix'], allow_pickle=False) as npz, threadpool_limits(limits=1):
        views = {v: m.arm_frame(task, f'{m.scenario(task)}/{v}/combined', npz, schema).loc[labels.index]
                 for v in entry['Views']}
        CV = []
        for fold, values in sorted(folds.items()):
            train, held = values['outer_train'], values['outer_test']
            path = job / f'selection_{fold}.json'
            if path.exists():
                checked = m.read_json(path)
                assert checked['Plan_SHA256'] == freeze_hash and checked['Train'] == train and checked['Held'] == held
            else:
                metrics = selection(task, fold, train, held, views, settings, labels, group_map, definitions, seed, ledger)
                checked = {'Plan_SHA256': freeze_hash, 'Fold': fold, 'Train': train, 'Held': held, 'Candidates': metrics}
                m.save_json(path, checked)
            CV.append(checked['Candidates'])
        scores = []
        for i in range(len(settings)):
            assessments = [fold[str(i)] for fold in CV]
            if all(a['Status'] == 'Success' for a in assessments):
                loss = (float(np.mean([a['Loss'] for a in assessments])) if classified else
                        float(np.average([a['Loss'] for a in assessments], weights=[a['Groups'] for a in assessments])))
                scores.append((i, loss))
        best_loss = min(loss for _, loss in scores)
        idx = min((i for i, loss in scores if loss <= best_loss + 1e-12),
                  key=lambda i: (math.inf if settings[i][1] is None else settings[i][1], i))
        view, k, family, option = settings[idx]
        train = labels.index.tolist()
        ledger.charge('Full_Roster/selector', {'Feature_Selector': 1})
        prep = m.FinalFoldFeatureSelection(views[view].columns, k=len(views[view].columns), classification=classified)
        matrix = prep.fit(views[view].loc[train], labels).transform(views[view].loc[train])
        cols = m.columns_for_k(matrix.columns, prep.ranks_, k)
        continuous = [c for c in cols if continuous_column(c)]
        support = {c: {'lower': float(matrix[c].min()), 'upper': float(matrix[c].max())} for c in continuous}
        units, scaler = cost(family, definitions, option)
        ledger.charge('Full_Roster/estimator', {'Estimator': units, 'Target_Scaler': scaler})
        model = m.estimator(family, option, definitions, classified, seed)
        model.fit(matrix.loc[:, list(cols)].to_numpy(), labels.to_numpy())
        p, s, kind = m.predict(model, matrix.loc[:, list(cols)].iloc[:1].to_numpy(), classified)
        if not np.isfinite(p).all() or not np.isfinite(s).all():
            raise ValueError('Full-roster fit produced a nonfinite smoke prediction')
        model_id = f'V6_HC05_M02_{m.scenario(task)}_{task}_v1'
        members = [{'Record_ID': rid, 'Group_B_ID': group_map[rid]} for rid in train]
        winner = {'Position': idx + 1, **case['Candidates'][idx], 'Parameters': definitions[family][option],
                  'Selection_Loss': next(loss for i, loss in scores if i == idx)}
        payload = {'selector': prep, 'columns': cols, 'input_columns': list(views[view].columns), 'model': model,
                   'task': task, 'scene': m.scenario(task), 'view': view, 'score_kind': kind,
                   'freeze_sha256': freeze['Input_Freeze_SHA256'], 'training_members': members,
                   'release_support': support, 'model_id': model_id, 'fit_receipt': rel(receipt_path)}
        temp = model_path.with_suffix('.tmp')
        joblib.dump(payload, temp, compress=3)
        temp.replace(model_path)
    result = {'Task': task, 'Scenario': m.scenario(task), 'Status': 'Fit_Complete_Pending_End_To_End',
              'Model_Path': rel(model_path), 'Model_SHA256': m.sha(model_path), 'Model_ID': model_id,
              'Source_OOF': freeze['Source_OOF'], 'Source_OOF_SHA256': freeze['Source_OOF_SHA256'],
              'Plan_SHA256': freeze_hash, 'Input_Freeze_SHA256': freeze['Input_Freeze_SHA256'],
              'Training_Rows': len(train), 'Training_Group_B': len(set(group_map.values())),
              'Training_Members': members, 'Input_Columns': payload['input_columns'], 'Selected_Columns': list(cols),
              'Winner': winner, 'Score_Kind': kind, 'Fit_Units': ledger.total, 'Maximum_Units': entry['Max_Units'],
              'Failed_Candidate_Assessments': sum(c['Status'] != 'Success' for fold in CV for c in fold.values()),
              'Historical_Protocol': 'M02 original no-measured-baseline frozen menu; full-data selection scores are internal only',
              'Seconds': round(perf_counter() - started, 3)}
    m.save_json(receipt_path, result)
    return result


def summarize(freeze, failure):
    rows, budgets = [], []
    for task, entry in freeze['Tasks'].items():
        path = RUNS / task / 'full_fit_receipt.json'
        receipt = m.read_json(path) if path.exists() else {}
        events = FitLedger(RUNS / task / 'fit_events.jsonl', entry['Max_Units'])
        counts = {key: sum(e['Counts'].get(key, 0) for e in events.events)
                  for key in ('Feature_Selector', 'Estimator', 'Target_Scaler')}
        status = receipt.get('Status', 'Blocked_Dependency_Or_Fit_Failure' if task in failure else 'Not_Run')
        rows.append({k: v for k, v in receipt.items() if k not in {'Training_Members', 'Input_Columns', 'Selected_Columns', 'Winner'}} |
                    {'Task': task, 'Scenario': entry['Scenario'], 'Status': status,
                     'Fit_Receipt': rel(path) if path.exists() else '', 'Failure': failure.get(task, '')})
        budgets.append({'Task': task, 'Scenario': entry['Scenario'], 'Status': status, **counts,
                        'Actual_Counted_Fit_Units': events.total, 'Planned_Maximum_Units': entry['Max_Units']})
        conditional = 'Pred-B' if entry['Scenario'] == 'Pred-A' else 'Conditional_Delta'
        budgets.append({'Task': task, 'Scenario': conditional, 'Status': 'Blocked_No_Exact_Deployment_Protocol',
                        'Feature_Selector': 0, 'Estimator': 0, 'Target_Scaler': 0,
                        'Actual_Counted_Fit_Units': 0, 'Planned_Maximum_Units': 0})
    budgets.append({'Task': 'ALL', 'Scenario': 'All', 'Status': 'Fit_Ledger_Total',
                    **{k: sum(r[k] for r in budgets) for k in ('Feature_Selector', 'Estimator', 'Target_Scaler',
                                                              'Actual_Counted_Fit_Units', 'Planned_Maximum_Units')}})
    m.write_csv(HERE / 'HC05_Deployment_Fit_Budget.csv', budgets)
    m.write_csv(HERE / 'HC05_Fitted_Bundle_Index.csv', rows)


def run(workers):
    freeze = preregister()
    failure = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(train_task, task): task for task in m.TASKS}
        for future in as_completed(jobs):
            task = jobs[future]
            try:
                result = future.result()
                print(task, 'fit', result['Fit_Units'], result['Winner']['Family'], result['Score_Kind'], flush=True)
            except Exception as error:
                failure[task] = f'{type(error).__name__}: {error}'
                print(task, failure[task], flush=True)
            summarize(freeze, failure)
    if failure:
        raise RuntimeError(f'Full-roster fits blocked for {failure}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('plan', 'run'))
    parser.add_argument('--workers', type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    if args.phase == 'plan':
        design = preregister()
        print('Preregistered tasks', len(design['Tasks']), 'max units', design['Total_Maximum_Counted_Units'])
    else:
        run(args.workers)
