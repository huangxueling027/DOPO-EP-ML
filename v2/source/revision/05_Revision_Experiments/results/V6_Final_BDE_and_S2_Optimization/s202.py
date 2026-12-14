"""Pre-register and execute a fixed-recipe numerical stability intervention."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
STABLE = HERE.with_name('V6_Numerical_Stability_Correction')
sys.path.insert(0, str(STABLE))
import stability_runner as s

TECH = HERE.with_name('V6_Final_Technical_Closure_and_BDE_Recovery')
ARCHIVE = STABLE / 'Stability_OOF.csv'
FREEZE = HERE / 'S202_Search_And_Stability_Freeze.json'
BUDGET = HERE / 'S202_Unit_Events.jsonl'
TASKS = {'FS_MPa': 'R3', 'Delta_LOI': 'C', 'Delta_CY': 'Integrated'}
FOLD = range(1, 6)
LIMIT = 360


def read(path):
    return pd.read_csv(path, encoding='utf-8-sig', keep_default_na=False)


def csv_out(name, rows):
    path = HERE / name
    tmp = path.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp, encoding='utf-8-sig', index=False)
    tmp.replace(path)


def recorded(path, expected):
    if not path.resolve().is_relative_to(s.ROOT) or s.m.sha(path) != expected:
        raise ValueError(f'Protected artifact differs: {path}')
    return s.m.read_json(path) if path.suffix == '.json' else path


def rel(path):
    return path.relative_to(s.ROOT).as_posix()


def freeze():
    cfg, ledger, groups, parts, ih = s.parent_inputs()
    stability_hashes = {r['Path']:r['SHA256'] for r in s.m.table(STABLE / 'Stability_Artifacts_SHA256.csv')}
    recorded(ARCHIVE, stability_hashes[ARCHIVE.name])
    audit = read(TECH / 'TECH04_S2_Stability_Compatibility.csv')
    scoped = audit[audit.Check.eq('Runtime_Train_Support') & audit.Task.isin(TASKS)]
    assert len(scoped) == 30 and not scoped.S2_Runtime.astype(str).eq('True').any()
    archive = read(ARCHIVE)
    output, rows = {}, []
    for c in cfg['Cases']:
        task = c['Task']
        if task not in TASKS:
            continue
        output[task] = {}
        for outer in FOLD:
            folder = STABLE / 'Runs' / task / f'outer_{outer}'
            receipt = folder / 'checkpoint.json'
            body = recorded(receipt, stability_hashes[receipt.relative_to(STABLE).as_posix()])
            arm = TASKS[task]
            protocol = body['Protocols']['S1_Mask']
            archived_arm = protocol['Arms'][arm]
            recipe = protocol['Decisions'][arm]
            assert recipe['Recipe'] in {'Candidate','Route'} and not recipe.get('Residual_ID')
            held = archive[(archive.Task == task) & (archive.Outer_Fold == outer) & (archive.Protocol == 'S1_Mask') & (archive.Arm == arm)]
            assert len(held) > 0
            this = {'Receipt': rel(receipt), 'Receipt_SHA256': stability_hashes[receipt.relative_to(STABLE).as_posix()],
                    'Decision': recipe, 'Components': {}}
            for entry in archived_arm['Selection']['Components']:
                role = entry['Role']
                spec = c['Registry'][entry['Selection']['Candidate_ID']]
                contract = scoped[(scoped.Task == task) & (scoped.Outer_Fold == outer) & (scoped.Archive_Branch == role)]
                assert len(contract) == 1 and contract.iloc[0].Model_SHA256 == entry['Model_SHA256']
                family = spec['Family']
                opt = cfg['Family_Definitions']['Regression'][family][spec['Option']]
                constituent = s.m.constituent_count(family,opt)
                active = role == 'Primary' or held.Routing.eq('Direct_Fallback').any()
                model = s.ROOT / entry['Model_Path']
                recorded(model, entry['Model_SHA256'])
                outer_max = (1 + constituent) if active else 0
                inner_max = 0
                inner_receipts = {}
                if role == 'Primary':
                    inner_max = 5 * (2 + constituent + int(spec['Path'] != 'Direct'))
                    for inner in FOLD:
                        parent = s.PRIOR / 'Runs' / task / f'outer_{outer}' / f'inner_{inner}.json'
                        digest = ih[parent.relative_to(s.PRIOR).as_posix()]
                        inner_receipts[str(inner)] = {'Path':rel(parent),'SHA256':digest}
                this['Components'][role] = {'Spec':spec,'Model_Path':entry['Model_Path'],'Model_SHA256':entry['Model_SHA256'],
                                            'Estimator_Units':constituent, 'Outer_Units':outer_max, 'Inner_Units':inner_max,
                                            'Inner_Receipts':inner_receipts, 'Active_Outer':bool(active)}
                rows.append(dict(Task=task, Outer_Fold=outer, Component=role, Archived_S1_Model=entry['Model_Path'],
                                 Archived_Model_SHA256=entry['Model_SHA256'], Archived_S2='None_Compatible',
                                 Planned_Outer_Units=outer_max, Planned_Inner_Units=inner_max,
                                 Reuse='Reuse exact fold-fitted selector, extras and target map; refit support and estimator' if active else
                                       'Unused archived fallback retained; no fit',
                                 Basis='TECH04 runtime contract + hashed S1 checkpoint; no matching S2 protocol in Stability_OOF.csv'))
            output[task][str(outer)] = this
    maximum = sum(r['Planned_Inner_Units']+r['Planned_Outer_Units'] for r in rows)
    assert maximum <= LIMIT, maximum
    frozen = dict(Tasks=output, Max_Units=maximum, S2_Budget_Limit=LIMIT,
                  Study='Controlled S2 intervention on archived S1 recipe selected by original inner data; no new selection.',
                  Inner='All five original inner primary splits per outer. Diagnostic only, since selected recipe uses those same inner labels. Fallback fixed from inherited selection.',
                  Outer='Fit support and new estimator per active prediction route, with exact hashed same-training-member S1 selector, extra statistics, and response map. No new feature selection, calibration or meta estimators.',
                  Arms=['S1_Archive','S2_Fixed_Refit','Direct_Delta_S1'],
                  Source_OOF_SHA256=stability_hashes[ARCHIVE.name],
                  Source_Stability_Manifest_SHA256=s.m.sha(STABLE/'Stability_Artifacts_SHA256.csv'),
                  Source_Integrated_Manifest_SHA256=s.m.sha(s.PRIOR/'Integrated_Artifacts_SHA256.csv'),
                  Source_Frozen_Membership_SHA256=s.m.sha(s.FROZEN/'V6_Final_Fold_Membership.csv'),
                  Unit_Rule='Selector=1, fitted extras=1 when used, support=1, native estimator constituents counted. No new fitted baseline or calibrator; R3 brings exact group-held training affine state.',
                  Stop='Stop before cap or explicit scientific/identity/integrity mismatch. Failed and attempted fit steps consume budget.',
                  Range_Protection=dict(Absolute_Z_Limit=s.LIMIT, Scale_Floor=s.SCALE_FLOOR, IQR_Conversion=s.IQR_TO_SIGMA))
    s.m.save_json(FREEZE, frozen)
    csv_out('S202_Existing_S2_Reuse_Check.csv', rows)
    print(f'S202 search frozen at {maximum}/{LIMIT} countable units',flush=True)


def charge(frozen, unit_key, kind, units=1):
    history = [json.loads(line) for line in BUDGET.read_text(encoding='utf-8').splitlines()] if BUDGET.exists() else []
    spent = sum(r['Units'] for r in history)
    if spent + units > frozen['Max_Units']:
        raise RuntimeError(f'Fitted budget exhausted at {spent}; cannot authorize {unit_key}/{kind}')
    row = dict(Key=unit_key, Kind=kind, Units=units, Running_Units=spent+units)
    with BUDGET.open('a',encoding='utf-8') as fp:
        fp.write(json.dumps(row)+'\n')


def outer_matrix(data, spec, fit_ids, ids, native):
    native_mode = getattr(native,'mode','raw')
    native_frame = (data.masked if native_mode in s.MASKED_MODES else data.frames)[spec['View']]
    prep = native.prep
    frame = data.masked[spec['View']]
    chosen = prep['Core_Columns']
    if not frame.loc[fit_ids + ids,chosen].equals(native_frame.loc[fit_ids + ids,chosen]):
        raise ValueError('S1 outer archive did not use equivalent topology handling on selected features')
    extra = data.extras.get(spec['Path'])
    columns = prep['Core_Columns'] + list(prep['Extra_Stats'])
    core = prep['Selector'].transform(frame.loc[fit_ids+ids]).loc[:,prep['Core_Columns']]
    if prep['Extra_Stats']:
        core = core.join(s.j.transform_extras(extra.loc[fit_ids+ids],prep['Extra_Stats']))
    observed = s.actual_observations(frame,extra,fit_ids+ids,columns)
    return core,observed


def guard(left, right, left_raw, right_raw, frozen, key):
    charge(frozen,key,'Support')
    support = s.RobustSupport.fit(left,left_raw)
    x, _ = support.apply(left,left_raw,audit=False)
    z, events = support.apply(right,right_raw,audit=True)
    return support, x, z, events


def score_native(data,spec,state,estimator,z,held_ids):
    _,score,kind = s.m.predict(estimator,np.ascontiguousarray(z.to_numpy()),False)
    assert kind == 'original_units'
    p = s.mechanisms.restore(spec,score,data.baseline.loc[held_ids],state)
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite S2 original-scale prediction')
    return p


def inner_component(data, outer, inner, component, frozen, folder):
    receipt = component['Inner_Receipts'][str(inner)]
    path = folder / f'inner_{inner}.json'
    train, held = s.split(data,str(outer),str(inner))
    key = f'{data.task}/{outer}/Inner/{inner}/Primary'
    if path.exists():
        ck = s.m.read_json(path)
        if ck['Freeze_SHA256'] != s.m.sha(FREEZE) or ck['Fold_Membership'] != {'Train':train,'Validation':held}:
            raise ValueError('Wrong resumed S2 inner split')
        return
    old = recorded(s.ROOT / receipt['Path'], receipt['SHA256'])
    s.verify_inner(old,train,held)
    spec = component['Spec']
    f = s.ancestor.scope_ids(spec,data.baseline,train)
    v = s.ancestor.scope_ids(spec,data.baseline,held)
    assert set(map(data.groups.__getitem__,f)).isdisjoint(map(data.groups.__getitem__,v))
    state = old['Results'][spec['ID']].get('Target_State')
    if spec['Path']=='R3' and not state:
        raise ValueError('R3 needs exact source affine fit')
    target, state = s.response(data,spec,f,state)
    frame = data.masked[spec['View']]
    extra = data.extras.get(spec['Path'])
    charge(frozen,key,'Core_Selector')
    shared = s.h.fit_features(frame,f,v,target,False)
    if extra is not None:
        charge(frozen,key,'Extra_Scale')
    x,z,cols,_,_ = s.j.make_arrays(frame,extra,f,v,target,False,spec['K'],shared=shared)
    x = pd.DataFrame(x,index=f,columns=cols)
    z = pd.DataFrame(z,index=v,columns=cols)
    support,x,z,events = guard(x,z,s.actual_observations(frame,extra,f,cols),
                               s.actual_observations(frame,extra,v,cols),frozen,key)
    charge(frozen,key,'Estimator_Constituents',component['Estimator_Units'])
    model = s.h.model_for(spec,data.definitions,False,data.seed)
    model.fit(x.to_numpy(),target.to_numpy())
    pred = score_native(data,spec,state,model,z,v)
    s.m.save_json(path,dict(Freeze_SHA256=s.m.sha(FREEZE),Candidate=spec,Fold_Membership={'Train':train,'Validation':held},
                            Fitted_Train=f,Validated=v,Group_Overlap=0,Features=cols,
                            Support_Statistics=support.serialized(),Support_Events=len(events),
                            Predicted=pred.tolist(),Validation_Target=data.labels.loc[v].tolist(),
                            Scope='Fixed selected recipe diagnostic; same inner data informed historical configuration'))


def outer_component(data, outer, role, component, train, held, frozen, folder):
    spec = component['Spec']
    f = s.ancestor.scope_ids(spec,data.baseline,train)
    v = s.ancestor.scope_ids(spec,data.baseline,held)
    assert set(map(data.groups.__getitem__,f)).isdisjoint(map(data.groups.__getitem__,v))
    path = folder / f'{role}.json'
    if path.exists():
        prior = s.m.read_json(path)
        assert prior['Freeze_SHA256'] == s.m.sha(FREEZE) and prior['Fit_IDs'] == f and prior['Held_IDs'] == v
        assert s.m.sha(s.ROOT / prior['New_Model_Path']) == prior['New_Model_SHA256']
        return prior
    key = f'{data.task}/{outer}/Outer/{role}'
    source = recorded(s.ROOT / component['Model_Path'],component['Model_SHA256'])
    old = s.joblib.load(source)
    cols = old.prep['Core_Columns'] + list(old.prep['Extra_Stats'])
    old_selector = old.prep['Selector']
    assert hasattr(old_selector,'columns') or hasattr(old_selector,'ranks_')
    sel_spec = old.spec if hasattr(old,'spec') else old.candidate
    assert spec == sel_spec, (spec,sel_spec)
    matrix, raw = outer_matrix(data,spec,f,v,old)
    assert list(matrix.columns) == cols
    target,state = s.response(data,spec,f,old.state)
    assert set(state) == set(old.state) and all(
        np.isclose(state[k],old.state[k],rtol=1e-13,atol=1e-13) if isinstance(state[k],(float,int)) else state[k]==old.state[k]
        for k in state)
    support,x,z,events = guard(matrix.loc[f],matrix.loc[v],raw.loc[f],raw.loc[v],frozen,key)
    charge(frozen,key,'Estimator_Constituents',component['Estimator_Units'])
    model = s.h.model_for(spec,data.definitions,False,data.seed)
    model.fit(x.to_numpy(),target.to_numpy())
    pred = score_native(data,spec,state,model,z,v)
    native = s.StabilityPredictor(spec,old.prep,model,state,False,support,'mask_support')
    frame = data.frames[spec['View']].loc[v]
    extra = data.extras.get(spec['Path'])
    replay,_ = native.predict(frame,None if extra is None else extra.loc[v],data.baseline.loc[v],applicability=data.applicability)
    if not np.allclose(replay,pred,rtol=0,atol=1e-10):
        raise ValueError('Serialized S2 predicts differently from in-memory fit')
    model_path,model_sha = s.j.dump_model(native,folder/f'{role}.joblib')
    receipt = dict(Freeze_SHA256=s.m.sha(FREEZE),Fold=outer,Task=data.task,Role=role,Spec=spec,Fit_IDs=f,Held_IDs=v,
                   Group_Overlap=0,New_Model_Path=model_path,New_Model_SHA256=model_sha,
                   Archived_Model_Path=component['Model_Path'],Archived_Model_SHA256=component['Model_SHA256'],
                   Prediction=pred.tolist(),Features=cols,Support_Events=events,
                   Support_Statistics=support.serialized())
    s.m.save_json(path,receipt)
    return receipt


def run():
    frozen = s.m.read_json(FREEZE)
    recorded(ARCHIVE,frozen['Source_OOF_SHA256'])
    recorded(s.FROZEN / 'V6_Final_Fold_Membership.csv',frozen['Source_Frozen_Membership_SHA256'])
    cfg, ledger, groups, parts, _ = s.parent_inputs()
    cfg = {**cfg,'Cases':[c for c in cfg['Cases'] if c['Task'] in TASKS]}
    archive = read(ARCHIVE)
    for data in s.cases(cfg,ledger,groups,parts):
        for outer in FOLD:
            folder = HERE / 'S202_Runs' / data.task / f'outer_{outer}'
            folder.mkdir(parents=True,exist_ok=True)
            plan = frozen['Tasks'][data.task][str(outer)]
            receipt = recorded(s.ROOT/plan['Receipt'],plan['Receipt_SHA256'])
            train,held = s.split(data,str(outer))
            primary = plan['Components']['Primary']
            for inner in FOLD:
                inner_component(data,outer,inner,primary,frozen,folder)
            active = {r:outer_component(data,outer,r,c,train,held,frozen,folder)
                      for r,c in plan['Components'].items() if c['Active_Outer']}
            p = pd.Series(active['Primary']['Prediction'],index=active['Primary']['Held_IDs'])
            archived = archive[(archive.Task==data.task)&(archive.Arm==TASKS[data.task])&
                               (archive.Protocol=='S1_Mask')&(archive.Outer_Fold==outer)].set_index('Record_ID').loc[held]
            assert (archived.Target == data.labels.loc[held]).all()
            if plan['Decision']['Recipe'] == 'Route':
                valid = data.baseline.loc[held].dropna().index
                assert set(valid) == set(archived.index[archived.Routing.eq('Route')])
                fallback = active.get('Fallback')
                p = p.loc[valid] if fallback is None else s.ancestor.routed(p.loc[valid],pd.Series(
                    fallback['Prediction'],index=fallback['Held_IDs']))
            p = p.loc[held]
            records = archived.reset_index()[['Record_ID','Outer_Fold','Group_B_ID','Target','Routing','Baseline_Stratum']]
            records['Task'] = data.task
            records['S1_Prediction'] = archived.Prediction.to_numpy()
            records['S2_Prediction'] = p.to_numpy()
            s.m.save_json(folder/'fold_complete.json',dict(Freeze_SHA256=s.m.sha(FREEZE),Rows=records.to_dict('records')))
            print(f'Completed {data.task} outer {outer} ({len(held)} rows)',flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        if '--freeze' in sys.argv:
            if FREEZE.exists():
                raise SystemExit('S202 frozen configuration already exists')
            freeze()
        elif '--run' in sys.argv:
            run()
        else:
            raise SystemExit('Use --freeze or --run')
