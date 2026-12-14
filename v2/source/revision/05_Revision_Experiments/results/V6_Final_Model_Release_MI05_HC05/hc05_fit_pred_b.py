"""Rebuild the existing strict-preknown targeted arm on its exact full paired roster."""
from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter

import hc05_fit as base

HERE, ROOT, FROZEN, RUNS, m = base.HERE, base.ROOT, base.FROZEN, base.RUNS, base.m
TARGETED = HERE.with_name('V6_Targeted_Model_Optimization')
RECEIPT = HERE / 'HC05_Pred_B_Deployment_Preregistration.json'
COHORT = 'Paired_Approved_Preknown'
TASKS = {'LOI': 39, 'PHRR': 29, 'THR': 29}
sys.path.insert(0, str(TARGETED))
import targeted_runner as t
from stability_preprocessor import continuous_column
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def data():
    config, digest = t.verify_config()
    formal = {r['Record_ID']: r['Group_B_ID'] for r in m.table(FROZEN / base.FILES['ledger']) if r['Formal_Admission'] == 'Yes'}
    member = {(r['Task'], r['Record_ID']): r for r in m.table(FROZEN / base.FILES['ledger'])
              if r['Formal_Admission'] == 'Yes' and r['Pred_B_Eligible'] == 'Yes'}
    pairs = m.table(t.BASE_VALUES)
    evidence = {(r['Task'], r['Record_ID']): r for r in pairs if r['Pair_Admission'] == 'Yes'}
    result = {}
    for task, n in TASKS.items():
        case = next(c for c in config['Cases'] if c['Cohort'] == COHORT and c['Task'] == task)
        assert case['Records'] == n
        indexed = defaultdict(lambda: defaultdict(list))
        for row in m.table(t.BASE_FOLDS):
            if row['Task'] != task or row['Analysis_Set'] != COHORT or row['Inner_Fold']:
                continue
            rid = row['Record_ID']
            key = task, rid
            assert member[key]['Group_B_ID'] == formal[rid] == row['Group_B_ID']
            assert evidence[key]['Role'] == 'Modified'
            control = row['Matched_Baseline_Record_ID']
            assert control and control != rid and evidence[key]['Control_Group_B_ID'] == formal[rid]
            indexed[int(row['Outer_Fold'])][row['Split_Role']].append(rid)
        ids = sorted({r for fold in indexed.values() for r in fold['outer_test']})
        assert len(ids) == n and len(indexed) == 5 and sum(len(fold['outer_test']) for fold in indexed.values()) == n
        for fold in indexed.values():
            t.audited_partition(fold['outer_train'], fold['outer_test'], formal, set(ids))
        vals = pd.Series({rid: float(evidence[task, rid]['Baseline_Value']) for rid in ids})
        labels = pd.Series({rid: float(member[task, rid]['Target_Usable']) for rid in ids})
        assert np.isfinite(vals).all() and np.isfinite(labels).all()
        result[task] = {'case': case, 'ids': ids, 'temporary_deployment_folds': indexed, 'labels': labels,
                        'known_baseline': vals, 'groups': {rid: formal[rid] for rid in ids}}
    return config, digest, result


def plan(config, digest, rows):
    oof = TARGETED / 'V6_Targeted_OOF.csv'
    governed = (t.CONFIG, t.BASE_VALUES, t.BASE_FOLDS, oof, FROZEN / base.FILES['config'])
    targeted_manifest = {r['Path']: r['SHA256'] for r in m.table(TARGETED / 'V6_Targeted_Artifacts_SHA256.csv')}
    for path in governed[:-1]:
        assert targeted_manifest[path.name] == m.sha(path)
    definition = {'Study': 'Existing exact Paired_Approved_Preknown arm B; no measured baseline substitution',
                  'Frozen_Targeted_Config_SHA256': digest, 'Runner_SHA256': m.sha(Path(__file__)),
                  'Input_Hashes': {base.rel(path): m.sha(path) for path in governed},
                  'Release_Selection_Protocol': 'Use the original five paired outer Group-B memberships for full-data internal selection on recorded P1-P4 only. Exact equal-group MAE and original lower-K/menu tie breaker. No external performance estimate.',
                  'Source_OOF': base.rel(oof), 'Source_OOF_Cohort': COHORT, 'Source_OOF_Arm': 'B',
                  'Source_OOF_SHA256': m.sha(oof), 'Strict_Role': 'Actual modified formulation with independently verified preknown, named comparator and matched conditions',
                  'Feature_Contract': f'Native Targeted selector and {t.BASE_COL}; no inference-only numeric graft.',
                  'Tasks': []}
    for task, meta in rows.items():
        case = meta['case']
        menu = [c for c in case['Candidates'] if c['ID'] in case['Arms']['B']['Candidate_IDs']]
        assert len(menu) == 4 and case['Arms']['B']['Objective'] == 'V6_Loss'
        assert all(c['Family'] in {'Ridge', 'RF'} and c['View'] == 'descriptors' for c in menu)
        definition['Tasks'].append({'Task': task, 'Scenario': 'Pred-B', 'Training_Rows': len(meta['ids']),
                                    'Groups': len(set(meta['groups'].values())), 'Menu': menu,
                                    'Max_Units': 33, 'Strict_Baseline_Feature': t.BASE_COL})
    if RECEIPT.exists():
        assert definition == m.read_json(RECEIPT)
    else:
        m.save_json(RECEIPT, definition)
    return definition


def compute(entry, meta, config, definition, archive, schema):
    task, menu = entry['Task'], entry['Menu']
    folder = RUNS / f'{task}_Pred_B'
    folder.mkdir(parents=True, exist_ok=True)
    ledger = base.FitLedger(folder / 'fit_events.jsonl', entry['Max_Units'])
    fit_receipt = folder / 'full_fit_receipt.json'
    plan_hash = m.sha(RECEIPT)
    if fit_receipt.exists():
        result = m.read_json(fit_receipt)
        assert result['Plan_SHA256'] == plan_hash and m.sha(ROOT / result['Model_Path']) == result['Model_SHA256']
        return result
    rows = meta['ids']
    labels, groups = meta['labels'], meta['groups']
    model_definitions = config['Family_Definitions']['Regression']
    frame = m.arm_frame(task, 'Pred-A/descriptors/combined', archive, schema).loc[rows].assign(
        **{t.BASE_COL: meta['known_baseline']})
    assessment = defaultdict(list)
    for fold, member in sorted(meta['temporary_deployment_folds'].items()):
        train, test = member['outer_train'], member['outer_test']
        check_file = folder / f'selection_{fold}.json'
        if check_file.exists():
            cached = m.read_json(check_file)
            assert cached['Plan_SHA256'] == plan_hash and cached['Train'] == train and cached['Held'] == test
            candidates = cached['Candidates']
        else:
            ledger.charge(f'{fold}/preprocessing', {'Feature_Selector': 1, 'Baseline_Scale': 1})
            x_fit, x_test, prep = t.fit_transform(frame, train, test, labels.loc[train], False)
            candidates = {}
            for c in menu:
                ledger.charge(f'{fold}/{c["ID"]}/estimator', {'Estimator': 1})
                candidates[c['ID']] = t.evaluate_inner(c, (x_fit, x_test, prep), labels.loc[train], labels.loc[test],
                                                      [groups[r] for r in test], model_definitions, False, config['Seed'])
            m.save_json(check_file, {'Plan_SHA256': plan_hash, 'Train': train, 'Held': test, 'Candidates': candidates})
        for cid, c in candidates.items():
            assessment[cid].append(c)
    score = {cid: {'V6_Loss': (sum(c['Group_Error_Sum'] for c in folds) / sum(c['Group_Count'] for c in folds))
                  if all(c['Status'] == 'Success' for c in folds) else None} for cid, folds in assessment.items()}
    winner = t.pick_winner(menu, score, 'V6_Loss')
    ledger.charge('Full_Roster/preprocessing', {'Feature_Selector': 1, 'Baseline_Scale': 1})
    fit, _, prep = t.fit_transform(frame, rows, [], labels.loc[rows], False)
    columns = t.selected_columns(fit, prep, winner['K'])
    model = m.estimator(winner['Family'], winner['Option'], model_definitions, False, config['Seed'])
    ledger.charge('Full_Roster/estimator', {'Estimator': 1})
    model.fit(fit.loc[:, list(columns)].to_numpy(), labels.to_numpy())
    prediction, _, score_kind = m.predict(model, fit.loc[:, list(columns)].iloc[:1].to_numpy(), False)
    assert np.isfinite(prediction).all()
    members = [{'Record_ID': r, 'Group_B_ID': groups[r]} for r in rows]
    continuous = [c for c in columns if continuous_column(c) or c == t.BASE_COL]
    support = {c: {'lower': float(fit[c].min()), 'upper': float(fit[c].max())} for c in continuous}
    source_freeze = definition['Input_Hashes'][base.rel(FROZEN / base.FILES['config'])]
    model_id = f'V6_HC05_TARGETED_Pred-B_{task}_v1'
    payload = {'selector': prep, 'columns': columns, 'input_columns': list(frame.columns), 'model': model,
               'task': task, 'scene': 'Pred-B', 'view': 'descriptors', 'score_kind': score_kind,
               'freeze_sha256': source_freeze, 'training_members': members, 'release_support': support,
               'model_id': model_id, 'fit_receipt': base.rel(fit_receipt), 'strict_baseline_feature': t.BASE_COL}
    model_path = folder / 'model.joblib'
    temporary = model_path.with_suffix('.tmp')
    joblib.dump(payload, temporary, compress=3)
    temporary.replace(model_path)
    result = {'Task': task, 'Scenario': 'Pred-B', 'Status': 'Fit_Complete_Pending_End_To_End', 'Model_ID': model_id,
              'Model_Path': base.rel(model_path), 'Model_SHA256': m.sha(model_path),
              'Source_OOF': definition['Source_OOF'], 'Source_OOF_SHA256': definition['Source_OOF_SHA256'],
              'Source_OOF_Cohort': COHORT, 'Source_OOF_Arm': 'B', 'Plan_SHA256': plan_hash,
              'Input_Freeze_SHA256': source_freeze, 'Training_Rows': len(rows), 'Training_Group_B': len(set(groups.values())),
              'Training_Members': members, 'Fit_Units': ledger.total, 'Maximum_Units': entry['Max_Units'],
              'Input_Columns': list(frame.columns), 'Selected_Columns': list(columns), 'Score_Kind': score_kind,
              'Winner': {'View': winner['View'], 'Family': winner['Family'], 'K_Max_Ranked_Numeric': winner['K'],
                         'Parameter_Option': winner['Option'], 'Parameters': model_definitions[winner['Family']][winner['Option']],
                         'Selection_Loss': score[winner['ID']]['V6_Loss']},
              'Historical_Protocol': definition['Release_Selection_Protocol'],
              'Failed_Candidate_Assessments': sum(c['Status'] != 'Success' for folds in assessment.values() for c in folds)}
    m.save_json(fit_receipt, result)
    return result


def main():
    started = perf_counter()
    config, digest, rows = data()
    definition = plan(config, digest, rows)
    schema = m.read_json(FROZEN / base.FILES['schema'])
    index, budgets = [], []
    with np.load(FROZEN / base.FILES['matrix'], allow_pickle=False) as archive, threadpool_limits(limits=1):
        for entry in definition['Tasks']:
            task = entry['Task']
            result = compute(entry, rows[task], config, definition, archive, schema)
            row = {k: v for k, v in result.items() if k not in {'Training_Members', 'Input_Columns', 'Selected_Columns', 'Winner'}}
            row['Fit_Receipt'] = base.rel(RUNS / f'{task}_Pred_B' / 'full_fit_receipt.json')
            index.append(row)
            ledger = base.FitLedger(RUNS / f'{task}_Pred_B' / 'fit_events.jsonl', entry['Max_Units'])
            counters = {key: sum(e['Counts'].get(key, 0) for e in ledger.events)
                        for key in ('Feature_Selector', 'Baseline_Scale', 'Estimator')}
            budgets.append({'Task': task, 'Scenario': 'Pred-B', 'Status': result['Status'], **counters,
                            'Actual_Counted_Fit_Units': ledger.total, 'Planned_Maximum_Units': entry['Max_Units']})
            m.write_csv(HERE / 'HC05_Pred_B_Fitted_Bundle_Index.csv', index)
            m.write_csv(HERE / 'HC05_Pred_B_Deployment_Fit_Budget.csv', budgets)
            print(task, 'Pred-B', result['Winner']['Family'], result['Fit_Units'], flush=True)
    print('Completed exact strict Pred-B fits in seconds', round(perf_counter() - started, 2))


if __name__ == '__main__':
    main()
