"""Refit only the already published M02 winner on exact grouped partitions for UQ."""
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from m06_common import ALPHA, FROZEN, HC05, HERE, P1, RESULTS, ROOT, csv_out, json_in, json_out, key, partition, primary, rel, sha

for directory in ('V6_M02_Primary_Modeling','V6_Numerical_Stability_Correction'):
    sys.path.insert(0, str(RESULTS/directory))
from m02_train import arm_frame, columns_for_k, constituent_count, estimator, make_selection, settings
from stability_preprocessor import continuous_column


PLAN = HERE/'M06_App_Fit_Preregistration.json'
RUNS = HERE/'App_Interval_Checkpoints'
TRAIN = FROZEN/'V6_Train_Search_Freeze.json'
POLICY = 'Existing selected settings only, no candidate search. Empirical grouped intervals; timing-adapted historical winner.'


def plan():
    app_path = P1/'P104_Deployment_Release_Manifest.json'
    data = json_in(app_path)
    model_config = json_in(TRAIN)
    definitions = model_config['Family_Definitions']['Regression']
    files = (app_path, TRAIN, FROZEN/'V6_Final_Fold_Membership.csv', FROZEN/'V6_Final_Task_Eligibility.csv',
             FROZEN/'V6_Final_Feature_Matrix_Schema.json', FROZEN/'V6_Final_Feature_Matrices.npz')
    entries = {}
    for binding in data['Bindings']:
        task = binding['Task']
        if (binding['Status'] != 'Released' or '_M02_' not in binding['Model_ID'] or
                task == 'UL94_V0' or binding['Scenario'] not in ('Pred-A','Pred-C')):
            continue
        model_path = ROOT/binding['Model_Path']
        receipt = model_path.parent/'full_fit_receipt.json'
        winner = json_in(receipt)['Winner']
        view, k, family, option = settings(winner)
        assert sha(model_path) == binding['Model_SHA256'] and json_in(receipt)['Model_ID'] == binding['Model_ID']
        units = {'Feature_Selector':1, 'Estimator_Constituents':constituent_count(family, definitions[family][option]),
                 'Target_Scaler':int(family == 'SVR')}
        entries[task] = dict(Scenario=binding['Scenario'], Model_ID=binding['Model_ID'], View=view, K=k, Family=family,
                             Option=option, Settings=definitions[family][option], Fit_Units_Split=sum(units.values()),
                             Fit_Unit_Types=units, Maximum_Units=30*sum(units.values()),
                             Release_Model=binding['Model_Path'], Release_SHA256=binding['Model_SHA256'],
                             Winner_Receipt=rel(receipt), Winner_Receipt_SHA256=sha(receipt))
    return {'Tasks':entries, 'Inputs':{rel(p):sha(p) for p in files}, 'Seed':model_config['Seed'],
            'Workers':2, 'Thread_Limit':1, 'Nominal_Coverage':1-ALPHA, 'Scope':POLICY,
            'Maximum_Units':sum(v['Maximum_Units'] for v in entries.values()),
            'Selection_Registered': 'One previously released candidate per task, 5 outer + 25 inner group fits. Outermost holdouts never in their interval residual fit.',
            'Inference_Residuals': 'Five group-held fixed recipe refits on full cohort, for descriptive future error bounds. Recipe chosen from same development data; no split-conformal guarantee.',
            'Stop': 'Any mismatch to release/frozen groups or nonfinite estimate stops. Only resume completed checkpoints, with actual ledger retained.'}


def task_run(task):
    registered = json_in(PLAN)
    specification = registered['Tasks'][task]
    seed = registered['Seed']
    scenario = specification['Scenario']
    target, groups = primary()
    truth = target[target.Task.eq(task)].set_index('Record_ID').Target_Usable.astype(float)
    schema = json_in(FROZEN/'V6_Final_Feature_Matrix_Schema.json')
    with np.load(FROZEN/'V6_Final_Feature_Matrices.npz', allow_pickle=False) as store:
        frame = arm_frame(task, f"{scenario}/{specification['View']}/combined", store, schema).loc[truth.index]
    assert 'Verified_Preknown_Baseline' not in frame.columns and not any('BDE' in c for c in frame.columns)
    definitions = json_in(TRAIN)['Family_Definitions']['Regression']
    family, option, k = (specification[c] for c in ('Family','Option','K'))
    folder = RUNS / task
    folder.mkdir(parents=True, exist_ok=True)
    events_path = folder/'fit_units.jsonl'
    events = {e['Partition']:e['Fit_Units'] for e in (json_in_line(s) for s in events_path.read_text(encoding='utf-8').splitlines())} if events_path.exists() else {}
    total = sum(events.values())
    all_records = []
    for outer in range(1, 6):
        outer_train, outer_held = partition(groups, task, outer, 0)
        for inner in range(6):
            training, held = partition(groups, task, outer, inner)
            if inner:
                assert set(training.index) | set(held.index) == set(outer_train.index)
                assert not (set(training) | set(held)) & set(outer_held)
            split = f'{outer}/{inner}'
            path = folder / f'outer_{outer}_inner_{inner}.json'
            identity = {'Task':task,'Scenario':scenario,'Outer_Fold':outer,'Inner_Fold':inner,
                        'Train':training.index.tolist(),'Held':held.index.tolist(), 'Plan_SHA256':sha(PLAN)}
            if path.exists():
                receipt = json_in(path)
                assert events[split] == specification['Fit_Units_Split'] and receipt['Partition'] == identity
            else:
                spend = specification['Fit_Units_Split']
                assert split not in events and total + spend <= specification['Maximum_Units']
                total += spend
                with events_path.open('a', encoding='utf-8') as stream:
                    stream.write(serial(dict(Partition=split, Fit_Units=spend, **specification['Fit_Unit_Types'], Cumulative=total))+'\n')
                with threadpool_limits(limits=1):
                    x, test, _, selector = make_selection(frame, training.index, held.index, truth.loc[training.index], False)
                    cols = list(columns_for_k(x.columns, selector.ranks_, k))
                    fit = estimator(family, option, definitions, False, seed)
                    fit.fit(x[cols].to_numpy(), truth.loc[training.index].to_numpy())
                    prediction = fit.predict(test[cols].to_numpy())
                assert np.isfinite(prediction).all()
                cont = [c for c in cols if continuous_column(c)]
                limits = test[cont].lt(x[cont].min()-1e-10) | test[cont].gt(x[cont].max()+1e-10) | test[cont].abs().gt(8)
                predicted = [dict(**key('Application',task,scenario,specification['Model_ID']), Record_ID=rid,
                                  Group_B_ID=held[rid], Outer_Fold=outer, Inner_Fold=inner, Target=truth[rid],
                                  Prediction=float(y), Calibration_Independent_Of_Outer_Test='Yes' if inner else 'Outer_Held',
                                  Fold_Local_Input_Support='Would_Reject' if bool(limits.loc[rid].any()) else 'Supported')
                             for rid,y in zip(held.index,prediction,strict=True)]
                receipt = dict(Partition=identity, Predictions=predicted, Select_Cols=cols,
                               Value_Scope='Group-held replica at published fixed settings; model registry unchanged')
                json_out(path, receipt)
            all_records.extend(receipt['Predictions'])
    csv_out(f'M06_App_{task}_Crossfit.csv', all_records)
    return task, total, len(all_records)


def json_in_line(string):
    import json
    return json.loads(string)


def serial(obj):
    import json
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def main():
    calculated = plan()
    if PLAN.exists():
        assert json_in(PLAN) == calculated
    else:
        json_out(PLAN, calculated)
    print('Frozen max fit units',calculated['Maximum_Units'],flush=True)
    total = sum(1 for _ in calculated['Tasks'])
    with ProcessPoolExecutor(max_workers=min(total, calculated['Workers'])) as pool:
        for result in pool.map(task_run, calculated['Tasks']):
            print(result,flush=True)


if __name__ == '__main__':
    main()
