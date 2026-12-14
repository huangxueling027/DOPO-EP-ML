"""Deploy the two original HC04 guarded no-measured Delta protocols."""
import argparse
from copy import copy
import json
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import p1_ul94 as native
from p1_ul94 import HERE, PROBE, engine, fixtures, hc, pinned, raw, read_json, rel, sha, stable


TASK_PROTOCOL = {'Delta_LOI': 'Direct_Delta', 'Delta_CY': 'Direct_Delta_CY'}
CAP = 100


def root(task):
    return HERE / f'P105_{task}_Full_Fit'


def bundle(task):
    return HERE / f'P105_{task}_Optimized_Deployment.json'


def prereg(task):
    return HERE / f'P105_{task}_Deployment_Preregistration.json'


def physical(task, payload, columns, index):
    journal = stable.ancestor.jf
    states, smiles, shares, dose, mass, conditions, prep, curing, temperature, _ = raw.normalize_payload(task, 'Pred-C', payload)
    row = {'Task': task, 'Loading_wtPct': dose, 'Loading_Unknown': int(dose is None),
           'Additive_Loading_Not_Applicable': int(mass is not None)}
    raw.features.append_role_columns(row, states, smiles)
    raw.features.append_formulation(row, states, smiles, shares, dose if mass is None else mass)
    raw.frozen.apply_conditions(row, {'Task': task, 'Conditions_JSON':json.dumps(conditions)})
    values=journal.physical_row(row)
    if not set(columns) <= values.keys():
        raise ValueError('Unexpected nonphysical inputs in Direct Delta route')
    return pd.DataFrame([[np.nan if values[c] is None else values[c] for c in columns]], columns=columns,index=index)


def cloned(data, payload, known):
    local = copy(data)
    frame = data.frames['descriptors']
    core, fragments = native.matrix(payload, list(frame.columns), data.task)
    extra = physical(data.task,payload,list(data.extras['Fallback'].columns),core.index)
    for actual, expected in [(core,frame.loc[known]),(extra,data.extras['Fallback'].loc[known])]:
        if not np.allclose(actual.iloc[0],expected,equal_nan=True,rtol=1e-10,atol=1e-9):
            bad = ~np.isclose(actual.iloc[0],expected,equal_nan=True,rtol=1e-10,atol=1e-9)
            raise ValueError(f'Physical or augmented feature golden replay differs: {actual.columns[bad].tolist()}')
    core.index = extra.index = [PROBE]
    local.frames = {'descriptors': pd.concat([frame,core])}
    local.extras = {'Fallback':pd.concat([data.extras['Fallback'],extra])}
    local.baseline = pd.concat([data.baseline,pd.Series([np.nan],index=[PROBE])])
    local.applicability = {role: pd.concat([s,pd.Series([fragments[role].iloc[0]],index=[PROBE])])
                           for role,s in data.applicability.items()}
    local.__post_init__()
    return local


def develop(task):
    inherited, source_sha = hc.checked_freeze()
    cfg, admission, groups, folds, _ = stable.parent_inputs()
    cfg['Family_Definitions'] = inherited['Family_Definitions']
    case = next(c for c in cfg['Cases'] if c['Task'] == task)
    cfg['Cases'] = [case]
    protocol = TASK_PROTOCOL[task]
    options = inherited['Tasks'][task]['Protocols'][protocol]['Direct']
    assert len(options) == 2 and all(opt['Path'] == 'Fallback' and opt['View'] == 'descriptors' for opt in options)
    for option in options:
        case['Registry'][option['ID']] = option
    data = next(stable.cases(cfg,admission,groups,folds))
    data.frames = {'descriptors':data.frames['descriptors']}
    data.__post_init__()
    # This is the original Group-B partition of the full roster for new internal selection, not new validation.
    splits = [list(stable.split(data, number)) for number in hc.OUTER]
    roster = list(data.labels.index)
    assert sorted(rid for train,val in splits for rid in val) == sorted(roster)
    task_schema = read_json(stable.FROZEN/'V6_Final_Feature_Matrix_Schema.json')['Tasks'][task]
    fixture, known = fixtures.frozen_fixture(task,task_schema['Arms']['Pred-C/compact/combined']['columns'])
    augmented = cloned(data,fixture,known)
    plan = dict(Task=task, Scenario='Pred-C', Historical_Protocol=protocol, No_Premeasured_Baseline=True,
                Source_HC04_SHA256=source_sha, Max_Count=CAP, Actual_Original_Member_Partitions=splits,
                Full_Training_Members=[dict(Record_ID=rid,Group_B_ID=data.groups[rid]) for rid in roster],
                Historical_Menu=options, Probe_Outcome_Missing_ID=PROBE, Probe_From_Frozen_Record=known)
    if prereg(task).exists() and read_json(prereg(task)) != plan:
        raise ValueError('Saved plan differs')
    engine.atomic_json(prereg(task),plan)
    folder=root(task)
    folder.mkdir(exist_ok=True)
    native.FIT_EVENTS = folder/'fit_units.jsonl'
    fit=native.CountedLedger(folder/'budget.json',sha(prereg(task)),CAP)
    sel, support, scale, old_prepared = stable.h.fit_features, stable.RobustSupport.fit, stable.j.apply_extras, engine.prepared

    def charge(call, component):
        def wrapped(*args, **kwargs):
            fit.count(fit.phase, 1, component)
            return call(*args, **kwargs)
        return wrapped

    def prepare(data, request, arrays, ledger, phase, audit=False):
        fit.phase=phase
        return old_prepared(data,request,arrays,ledger,phase,audit=audit)

    stable.h.fit_features=charge(sel,'Feature_Selector')
    stable.RobustSupport.fit=charge(support,'Support_Transform')
    stable.j.apply_extras=charge(scale,'Other_Preprocessing')
    engine.prepared=prepare
    try:
        menu={item['ID']:item for item in options}
        trials=[engine.tuning_fold(data,menu,folder/'Tune'/str(i),train,val,fit,sha(prereg(task)))
                for i,(train,val) in enumerate(splits,1)]
        errors=[record['Error'] for trial in trials for record in trial.values() if record['Status']=='Failed']
        if errors:
            raise ValueError(f'Original Delta candidates failed: {errors}')
        winner,score,trace=engine.select_route(data,options,trials,splits,'All')
        arrays = stable.SplitArrays(augmented,roster,[PROBE])
        result=engine.refit_component(augmented,winner,arrays,'Outer',folder/'Model',fit,sha(prereg(task)))
        engine.atomic_json(bundle(task),dict(Task=task, Model_ID=f'V6_HC05_P1_Pred-C_{task}_HC04_{protocol}_v1',
                           Historical_Protocol=protocol, Selection=winner, Internal_R2=score, Score_Basis='Training-only choices',
                           Trace=trace, Model_Path=result['Model_Path'], Model_SHA256=result['Model_SHA256'],
                           Plan_SHA256=sha(prereg(task)), Applied_Columns=list(data.frames['descriptors'].columns),
                           Physical_Columns=list(data.extras['Fallback'].columns), Raw_Fixture=fixture,
                           Training_Count=len(roster), Independent_Group_Count=len({data.groups[rid] for rid in roster})))
    finally:
        stable.h.fit_features,stable.RobustSupport.fit,stable.j.apply_extras,engine.prepared=sel,support,scale,old_prepared
    print(json.dumps({'task':task,'fits':sum(item['Units'] for item in fit.fit_events)}),flush=True)


def predict_raw(task, scene, payload):
    if task not in TASK_PROTOCOL or scene != 'Pred-C':
        raise ValueError('Only HC04 registered direct delta scenes are supported')
    receipt=read_json(bundle(task))
    if receipt['Plan_SHA256'] != sha(prereg(task)):
        raise ValueError('Optimized direct delta binding differs from preregistration')
    fitted=joblib.load(pinned(receipt['Model_Path'],receipt['Model_SHA256']))
    core,fragments=native.matrix(payload,receipt['Applied_Columns'],task)
    extra=physical(task,payload,receipt['Physical_Columns'],core.index)
    if fitted.mode not in stable.MASKED_MODES:
        raw.verify_s1_scope(payload,fitted.prep['Core_Columns'])
    pred,kind=fitted.predict(core,extra,applicability=fragments)
    if kind != 'original_units' or not np.isfinite(pred).all():
        raise ValueError('Optimized direct delta must predict finite original-scale difference')
    return [{'Task':task,'Scenario':scene,'Model_ID':receipt['Model_ID'],'Prediction':float(pred[0]),
             'Unit':'percentage point (volume basis)' if task=='Delta_LOI' else 'percentage point (mass basis)',
             'Score_Kind':'Original_Units'}]


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=TASK_PROTOCOL)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        develop(args.task)
