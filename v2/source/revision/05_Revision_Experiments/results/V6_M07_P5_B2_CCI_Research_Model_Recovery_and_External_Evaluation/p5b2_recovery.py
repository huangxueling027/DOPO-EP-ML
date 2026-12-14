"""Reconstruct the signed CCI protocol using only full-roster development folds."""
import argparse
from contextlib import contextmanager
from copy import copy
from functools import lru_cache
import hashlib
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from p5b2_common import (B1, CAPS, CCI, FOCUSED, FREEZE, HC04, HERE, MANIFEST, MI, P5A, ROOT, RUN, SIZES,
                         check_all, checked, csv, dump, load, read, rel, sha)
from p5b1_recovery import accounted, fixtures, frozen_identity
from p5b2_raw import build, comparator_value, raw, stable, verify_condition_gate

sys.path[:0] = [str(CCI),str(FOCUSED),str(MI)]
import cci_runner as cci
import focused_runner as focus


def signature(values):
    return hashlib.sha256(json.dumps(values,ensure_ascii=False,sort_keys=True,separators=(',',':'),
                                     allow_nan=False).encode()).hexdigest()


def native_inputs():
    gate = load(B1/'P514_CCI_Proposed_Full_Training_Gate.json')
    mi = load(MI/'MI03_Search_Freeze.json')
    focused = load(FOCUSED/'F04_Search_Freeze.json')
    hc = load(HC04/'HC04_Search_Freeze.json')
    roster = read(B1/'P514_CCI_Roster_Routes.csv').set_index(['Task','Record_ID'],verify_integrity=True)
    data = focus.sources()
    menus = {}
    for task in CAPS:
        d = data[task]
        expected = gate['Tasks'][task]['Group_B']
        if dict(d.g)!=expected or (len(d.y),d.g.nunique())!=SIZES[task]:
            raise ValueError(f'{task} roster/groups differ from P514')
        ancestry = roster.loc[task].reindex(d.y.index)
        if not ancestry.Role.equals(d.meta.Role) or not ancestry.Baseline_Stratum.equals(d.meta.Baseline_Stratum):
            raise ValueError(f'{task} role/baseline signature differs from P514')
        if task=='PHRR':
            recipes={s['ID']:s for s in mi['Tasks'][task]['Recipes']}
            donor=d.case.case['Registry']['I061']
            signed=gate['Tasks'][task]['Active_Menu'][1]['Registered_Recipe']
            if donor!=signed:
                raise ValueError('PHRR donor no longer matches the signed CCI receipt')
            pair=[candidate('Anchor',recipes['I065']),candidate('Donor',donor),candidate('Fallback',recipes['I014'])]
        elif task=='THR':
            import p5b2_thr
            pair=p5b2_thr.recipes(d,mi,focused)
        else:
            native=hc['Tasks'][task]['Protocols']['Stable_Residual_R1']
            signed_anchors=[row['Spec'] for row in gate['Tasks'][task]['Active_Menu'] if row['Side']=='Anchor']
            if any(spec not in native['Known'] for spec in signed_anchors):
                raise ValueError('TS signed CCI anchor differs from the supplied HC04 menu')
            pair = [candidate('Anchor',spec) for spec in signed_anchors]
            pair += [candidate('Donor',spec,'Focused') for spec in focused['Tasks'][task]['Menu']['Conditional']['additive']]
            pair += [candidate('Fallback',spec) for spec in native['Direct']]
        if len({s['ID'] for s in pair})!=len(pair):
            raise ValueError(f'{task} duplicates a candidate identifier')
        menus[task]=pair
    return data,menus,gate,roster


def candidate(bank,spec,kind='Stable'):
    spec = {**spec, 'Mode':'mask_support'} if kind=='Stable' else spec
    return dict(ID=spec['ID'],Kind=kind,Bank=bank,Spec=spec)


def partitions(data,gate):
    from sklearn.model_selection import GroupKFold
    order=list(gate['Group_B'])
    folds=[([order[i] for i in a],[order[i] for i in b])
           for a,b in GroupKFold(n_splits=5).split(order,groups=data.g.loc[order])]
    expected=[[row['Train'],row['Held']] for row in gate['Proposed_Inner_Splits']]
    if [list(pair) for pair in folds]!=expected or signature(order)!=gate['Ordered_Roster_SHA256']:
        raise ValueError('New deployment partitions differ from the approved P514 definition')
    for tr,va in folds:
        focus.assert_separated(data,tr,va)
        known = data.meta.Baseline.notna()
        neat = data.meta.Role.eq('Neat')
        if not known.loc[tr].any() or not known.loc[va].any() or not neat.loc[tr].any() or not neat.loc[va].any():
            raise ValueError(f'Empty CCI legal validation route: {data.task}')
    assert sorted(r for _,held in folds for r in held)==sorted(order)
    return folds


def scope(data):
    return data.meta.Role.eq('Neat') if data.task=='THR' else data.meta.Role.eq('Modified') & data.meta.Baseline.notna()


def inner_candidates(task,menu):
    omitted = {'PHRR':{'Fallback'},'THR':{'Known'},'TS_MPa':set()}[task]
    return [choice for choice in menu if choice['Bank'] not in omitted]


def exact_fits(data, menu):
    for choice in menu:
        if choice['Kind']=='Stable':
            spec = choice['Spec']
            if spec['View'] not in data.case.frames or stable.fit_cost(data.case,spec)!=1:
                raise ValueError(f'No exact single-estimator frame for {data.task}/{choice["ID"]}')
            option=data.case.definitions[spec['Family']][spec['Option']]
            if 'Parameters' in spec and spec['Parameters']!=option:
                raise ValueError(f'Native source parameters differ for {choice["ID"]}')
            choice['Estimator_Parameters']=option
        else:
            choice['Estimator_Parameters']=choice['Spec']['Parameters']


def available_fixtures(d):
    source,_,structures=fixtures.source_data()
    rows=source[source.Task.eq(d.task)].set_index('Record_ID',verify_integrity=True)
    types = {
        'Neat':d.meta.Role.eq('Neat'),
        'Matched':d.meta.Role.eq('Modified') & d.meta.Baseline.notna(),
        'Unmatched_Modified':d.meta.Role.eq('Modified') & d.meta.Baseline.isna()}
    result={}
    for name,mask in types.items():
        for rid in mask[mask].index:
            try:
                payload=fixtures.to_payload(d.task,rows.loc[rid].to_dict(),structures)
                verify_condition_gate(d.task,payload)
                registration=d.meta.loc[rid]
                baseline=None
                if name=='Matched':
                    baseline=dict(value=float(registration.Baseline),endpoint=d.task,unit=raw.UNITS[d.task],
                        evidence_id=f'P514_CCI_Roster_Routes:{d.task}/{rid}', control_id=registration.Comparator_ID or f'Ledger_Pair:{rid}',
                        specimen_id=rid,matched_conditions=payload['conditions'],tier=registration.Baseline_Stratum,conditions_verified=True)
                for view,frame in d.case.frames.items():
                    rebuilt,_,counts,number,_=build(d.task,list(frame.columns),'Fallback',payload,baseline)
                    if not np.allclose(frame.loc[rid],rebuilt.iloc[0],rtol=1e-10,atol=1e-9,equal_nan=True):
                        raise ValueError(f'{view} chemistry parity')
                    if not np.isclose(number,d.case.baseline.loc[rid],equal_nan=True):
                        raise ValueError('Baseline parity')
                    if any(not np.isclose(series.iloc[0],d.case.applicability[role].loc[rid],equal_nan=True)
                           for role,series in counts.items()):
                        raise ValueError('FR role fragment parity')
                conditions=list(payload['conditions'])
                material=None
                if d.task=='THR':
                    import p5b2_thr
                    material=p5b2_thr.material_from_frozen(d.material.loc[rid])
                result[name]=dict(Record_ID=rid,Payload=payload,Comparator=baseline,Recorded_Conditions=conditions,Material=material)
                break
            except (ValueError,KeyError,RuntimeError,ArithmeticError):
                continue
        else:
            if mask.any():
                raise ValueError(f'No provenance-compatible fixture for {d.task}/{name}')
    if not {'Neat','Matched'}<=result.keys():
        raise ValueError(f'{d.task} lacks required zero-target runtime route probes')
    return result


def pinned_inputs():
    previous=read(B1/'P5B1_Artifacts_SHA256.csv')
    if len(previous)!=149 or not previous.Path.is_unique:
        raise ValueError('B1 accepted artifact receipt is inconsistent')
    inherited=read(B1/'P511_Protected_Input_Registry.csv')
    pins={}
    for row in pd.concat([previous[['Path','SHA256','Bytes']],inherited[['Path','SHA256','Bytes']]]).itertuples(index=False):
        path=checked(ROOT/row.Path,row.SHA256)
        if path.stat().st_size!=int(row.Bytes) or (row.Path in pins and pins[row.Path]!=row.SHA256):
            raise ValueError(f'Signed byte count or hash differs: {row.Path}')
        pins[row.Path]=row.SHA256
    for path in [B1/'P5B1_Artifacts_SHA256.csv',CCI/'cci_runner.py',FOCUSED/'focused_runner.py',
                 FOCUSED/'F04_Search_Freeze.json',MI/'MI03_Search_Freeze.json',MI/'mi_stage.py',HC04/'HC04_Search_Freeze.json',
                 HERE/'p5b2_common.py',HERE/'p5b2_raw.py',HERE/'p5b2_recovery.py',HERE/'p5b2_thr.py']:
        pins[rel(path)]=sha(path)
    return pins


def prepare():
    pins = pinned_inputs()
    data, menus, gate, routes = native_inputs()
    history=frozen_identity()
    tasks,members={},[]
    for task,d in data.items():
        folds=partitions(d,gate['Tasks'][task])
        menu=menus[task]
        exact_fits(d,menu)
        fixtures_=available_fixtures(d)
        order=list(gate['Tasks'][task]['Group_B'])
        slot={rid:i for i,(_,held) in enumerate(folds,1) for rid in held}
        for index,rid in enumerate(order,1):
            members.append(dict(Task=task,Record_ID=rid,Group_B_ID=d.g.loc[rid],Full_Training_Order=index,
                Held_In_Deployment_Inner_Fold=slot[rid],Source_Route=routes.loc[(task,rid),'Route'],
                Baseline_Stratum=d.meta.at[rid,'Baseline_Stratum'],Material_Role=d.meta.at[rid,'Role']))
        tasks[task]=dict(Task=task,Protocol_ID=history.loc[task,'Model_ID'],Historical_Pooled_OOF=history.loc[task,'Pooled_OOF_Recomputed'],
              Full_Ordered_Roster=order,Group_B=gate['Tasks'][task]['Group_B'],Route_Counts=gate['Tasks'][task]['Route_Counts'],
              Target_Signature=hashlib.sha256(d.y.loc[order].to_numpy().tobytes()).hexdigest(),Seed=d.case.seed,Folds=folds,Menu=menu,
              Probe_Fixtures=fixtures_,Weights=list(cci.WEIGHTS),Fit_Cap=list(CAPS[task]),
              Native_View_Columns={view:list(frame.columns) for view,frame in d.case.frames.items()},
              Native_Extra_Columns={path:list(frame.columns) for path,frame in d.case.extras.items()},
              Focused_Base_Columns=list(d.base_frame.columns),
              Input_Contract='HC05 actual-role chemistry; approved same-condition distinct comparator when supplied; MI/Foc columns gated separately',
              Selection='Frozen group-held original-unit pooled SSE. First candidate breaks SSE ties, lower donor weight breaks grid ties. TS fallback uses HC04 unavailable-row R2 with 1e-12 tolerance.')
        print(task,len(order),'training keys',list(fixtures_),[c['ID'] for c in menu],flush=True)
    freeze=dict(Input_SHA256=pins,Tasks=tasks,Maximum_Base_Fits=79,Maximum_Conservative_Units=323,S202_Fits=0,
                Model_ID_Rule='V6_M07_P5_B2_<Task>_CCI_Full_Roster_v1')
    if FREEZE.is_file() and load(FREEZE)!=freeze:
        raise ValueError('Existing CCI preregistration differs. No fit is permitted against a changed identity.')
    dump(FREEZE,freeze)
    csv('P530_Protected_Input_Registry.csv',[dict(Path=path,SHA256=digest,Bytes=(ROOT/path).stat().st_size,
         Status='Confirmed_Compliant') for path,digest in sorted(pins.items())])
    csv('P534_CCI_Training_Member_Registry.csv',members)


class Ledger:
    """An attempted stateful operation is charged before it runs."""
    def __init__(self,task,path,freeze_hash):
        self.task,self.path,self.freeze_hash = task,path,freeze_hash
        self.base_cap,self.cap=CAPS[task]
        self.scope=''
        self.run=load(path) if path.exists() else dict(Freeze_SHA256=freeze_hash,Events=[],Cache_Hits=0,Failures=[])
        if self.run['Freeze_SHA256']!=freeze_hash:
            raise ValueError('Fit ledger belongs to another training freeze')

    def save(self):
        dump(self.path,self.run)

    def count(self,category):
        events=self.run['Events']
        if len(events)>=self.cap or (category=='Base_Estimator' and
              sum(e['Category']=='Base_Estimator' for e in events)>=self.base_cap):
            raise ValueError(f'{self.task} hard fit budget exhausted')
        events.append(dict(Task=self.task,Category=category,Scope=self.scope,Number=len(events)+1))
        self.save()


class FocusedLedger:
    def __init__(self,ledger):
        self.ledger=ledger

    def count(self,phase,branch,recipe):
        self.ledger.count('Base_Estimator')


def stable_fit(data,choice,train,held,ledger,folder,full):
    d=data.case
    spec=choice['Spec']
    material_vocab={}
    if data.task=='THR':
        import p5b2_thr
        d,material_vocab=p5b2_thr.stable_case(data,choice,train)
    if spec['Path']=='R3' or spec['Transform']=='relative':
        ledger.count('Affine_Or_Target_State')
    prepared=stable.SplitArrays(d,train,held).get(spec,spec['Mode'],audit=full)
    if not prepared.held_ids or len({d.groups[r] for r in prepared.fit_ids})<2:
        raise ValueError(f'No viable native scope for {data.task}/{choice["ID"]}')
    ledger.count('Base_Estimator')
    if full:
        output=stable.make_outer_component(d,spec,prepared,folder)
        predictions=output['Prediction'].tolist()
        evidence={key:output[key] for key in ('Selection','Model_Path','Model_SHA256')}
    else:
        output=stable.ancestor.fit_candidate(spec,prepared.arrays,prepared.fit_ids,prepared.held_ids,
                    prepared.target,prepared.state,d.baseline,d.definitions,d.seed,False)
        predictions=output['Prediction']
        evidence=dict(Effective_K=output['Effective_K'],Features=output['Features'],Prepared_Input_SHA256=prepared.arrays[-1])
    return dict(Prediction=dict(zip(prepared.held_ids,predictions,strict=True)),Fitted=prepared.fit_ids,
        Material_Vocabulary=material_vocab,Input_Columns=list(d.frames[spec['View']].columns),
        Extra_Columns=list(d.extras[spec['Path']].columns),**evidence)


def focused_fit(data,choice,train,held,ledger,folder,full):
    spec=choice['Spec']
    if data.task=='THR':
        branch='Base'
        fit_ids=[r for r in train if data.meta.at[r,'Role']=='Neat']
        held_ids=list(held)
        target=state=None
    else:
        branch='Known_additive'
        fit_ids=[r for r in train if pd.notna(data.meta.at[r,'Baseline'])]
        held_ids=[r for r in held if pd.notna(data.meta.at[r,'Baseline'])]
        target,state=focus.effect_target(data.y.loc[fit_ids],data.meta.loc[fit_ids,'Baseline'],'additive',
                                         weights=focus.group_weights(data.g.loc[fit_ids]))
    trial=focus.Trial(data,train,held,ledger.scope,folder,FocusedLedger(ledger),outer=full)
    predicted=trial.estimate(spec,branch,fit_ids,held_ids,target=target,state=state)
    if state:
        predicted=pd.Series(focus.effect_prediction(predicted,data.meta.loc[held_ids,'Baseline'],state),index=held_ids)
    detail=trial.details[branch+'__'+spec['ID']]
    evidence={key:detail[key] for key in ('Model_Path','Model_SHA256') if key in detail}
    frame=data.base_frame if spec['View']=='base' else data.case.frames[spec['View']]
    return dict(Prediction=predicted.to_dict(),Fitted=fit_ids,Input_Columns=list(frame.columns),
                Extra_Columns=[],Selection=detail,**evidence)


def checkpoint(data,choice,train,held,ledger,folder,full=False):
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/f'{choice["ID"]}.json'
    inputs=dict(Train=train,Held=held,Recipe=choice,Freeze_SHA256=ledger.freeze_hash,Scope=ledger.scope)
    if path.is_file():
        saved=load(path)
        if saved['Identity']!=inputs:
            raise ValueError(f'Cached output training identity mismatch: {path}')
        result=saved['Result']
        if full:
            checked(ROOT/result['Model_Path'],result['Model_SHA256'])
        ledger.run['Cache_Hits']+=1
        ledger.save()
        return result
    try:
        worker=stable_fit if choice['Kind']=='Stable' else focused_fit
        result=worker(data,choice,train,held,ledger,folder,full)
        if not np.isfinite(list(result['Prediction'].values())).all():
            raise ValueError('Nonfinite restored-unit prediction')
        dump(path,dict(Identity=inputs,Result=result))
        return result
    except (ValueError,ArithmeticError,RuntimeError,TypeError,KeyError) as exc:
        ledger.run['Failures'].append(dict(Scope=ledger.scope,Error=f'{type(exc).__name__}: {exc}'))
        ledger.save()
        raise


def decide(data,menu,tapes):
    task=data.task
    wanted=scope(data)
    wanted=list(wanted[wanted].index)
    metrics={}
    winners={}
    for choice in inner_candidates(task,menu):
        cid=choice['ID']
        rows=list(data.meta.index[data.meta.Baseline.isna()]) if choice['Bank']=='Fallback' else wanted
        if not set(rows)<=set(tapes[cid].index):
            raise ValueError(f'{task}/{cid} missing signed route validation rows')
        metrics[cid]=cci.inner_error(data.y,tapes[cid].loc[rows])
    for bank in ('Anchor','Donor','Fallback','Known'):
        candidates=[choice['ID'] for choice in menu if choice['Bank']==bank]
        if not candidates:
            continue
        if len(candidates)==1:
            winners[bank]=candidates[0]
        elif bank=='Fallback':
            if any(metrics[c]['R2'] is None for c in candidates):
                raise ValueError('TS fallback lacked the frozen R2 objective')
            best=-np.inf
            for candidate_id in candidates:
                if metrics[candidate_id]['R2']>best+1e-12:
                    best=metrics[candidate_id]['R2']
                    winners[bank]=candidate_id
        else:
            winners[bank]=min(candidates,key=lambda c:metrics[c]['SSE'])
    w,grid=None,[]
    if task=='TS_MPa':
        winner=min((winners['Anchor'],winners['Donor']),key=lambda c:metrics[c]['SSE'])
    else:
        winner=None
        w,tab=cci.select_weight(tapes[winners['Anchor']].loc[wanted],tapes[winners['Donor']].loc[wanted],data.y)
        grid=[dict(Weight=weight,**score) for weight,score in tab.items()]
    return dict(Bank_Winners=winners,Routed_Winner=winner,Donor_Weight=w,Candidate_Scores=metrics,Weight_Scores=grid)


def extend(data,probes):
    """Append target-free aliases with probe-only groups for fit-time transform checks."""
    output=copy(data)
    case=copy(data.case)
    copies={f'__B2_PROBE_{role}__':p['Record_ID'] for role,p in probes.items()}
    def aug(frame):
        extra=frame.loc[list(copies.values())].copy()
        extra.index=list(copies)
        return pd.concat([frame,extra])
    case.frames={name:aug(frame) for name,frame in case.frames.items()}
    case.extras={name:aug(frame) for name,frame in case.extras.items()}
    case.applicability={role:aug(values) for role,values in case.applicability.items()}
    case.baseline=aug(case.baseline)
    case.groups={**case.groups,**{rid:rid for rid in copies}}
    case.__post_init__()
    output.case=case
    output.meta=aug(data.meta)
    output.meta.loc[list(copies),'Group_B_ID']=list(copies)
    output.base_frame=aug(data.base_frame)
    output.material=aug(data.material)
    output.roles=aug(data.roles)
    return output,list(copies)


def fit_task(task):
    plan=load(FREEZE)
    check_all(plan['Input_SHA256'])
    p=plan['Tasks'][task]
    data,_,_,_=native_inputs()
    current=data[task]
    order=p['Full_Ordered_Roster']
    if hashlib.sha256(current.y.loc[order].to_numpy().tobytes()).hexdigest()!=p['Target_Signature']:
        raise ValueError('Frozen full-roster target signature mismatch')
    path=RUN/task
    path.mkdir(parents=True,exist_ok=True)
    fp=sha(FREEZE)
    completed=path/'bundle.json'
    if completed.is_file():
        old=load(completed)
        if old['Freeze_SHA256']!=fp:
            raise ValueError('Existing bundle belongs to another freeze')
        for part in old['Components'].values():
            checked(ROOT/part['Model_Path'],part['Model_SHA256'])
        print(task,'verified existing bundle; zero new fits',flush=True)
        return
    lock=path/'active.lock'
    try:
        with lock.open('x',encoding='utf-8') as handle:
            handle.write(str(os.getpid()))
    except FileExistsError as exc:
        raise ValueError(f'{task} already has a process lock') from exc
    ledger=Ledger(task,path/'fit_operations.json',fp)
    try:
        menu=p['Menu']
        active=inner_candidates(task,menu)
        blocks={candidate['ID']:[] for candidate in active}
        with threadpool_limits(limits=1),accounted(ledger):
            for index,(train,held) in enumerate(p['Folds'],1):
                for choice in active:
                    ledger.scope=f'Inner_{index}/{choice["ID"]}'
                    result=checkpoint(current,choice,train,held,ledger,path/'Inner'/str(index))
                    blocks[choice['ID']].append(pd.Series(result['Prediction'],dtype=float))
                print(task,'closed inner fold',index,flush=True)
            tapes={cid:pd.concat(frames) for cid,frames in blocks.items()}
            if any(not series.index.is_unique for series in tapes.values()):
                raise ValueError('Deployment inner validation used duplicate keys')
            selection=decide(current,menu,tapes)
            augmented,held=extend(current,p['Probe_Fixtures'])
            selected={}
            ids=set(selection['Bank_Winners'].values())
            for choice in menu:
                if choice['ID'] not in ids:
                    continue
                ledger.scope=f'Full_Roster/{choice["ID"]}'
                result=checkpoint(augmented,choice,order,held,ledger,path/'Models',full=True)
                selected[choice['ID']]=dict(Recipe=choice,**result)
        dump(completed,dict(Task=task,Model_ID=f'V6_M07_P5_B2_{task}_CCI_Full_Roster_v1',Protocol_ID=p['Protocol_ID'],
             Freeze_SHA256=fp,Components=selected,Full_Roster=len(order),Group_B=current.g.nunique(),**selection))
        print(task,'full roster bundle recorded',len(ledger.run['Events']),'charged units',flush=True)
    finally:
        lock.unlink()


@lru_cache(maxsize=32)
def load_model(path,digest):
    return joblib.load(checked(ROOT/path,digest))


def predict_component(task,component,payload,comparator,material):
    recipe=component['Recipe']
    spec=recipe['Spec']
    predictor=load_model(component['Model_Path'],component['Model_SHA256'])
    path=spec['Path'] if recipe['Kind']=='Stable' else 'Fallback'
    core,extra,fragments,baseline,tier=build(task,component['Input_Columns'],path,payload,comparator)
    bx=pd.Series([baseline],index=core.index)
    if recipe['Kind']=='Stable':
        if task=='THR':
            import p5b2_thr
            extra=p5b2_thr.raw_extras(recipe,payload,core,extra,material)
        if list(extra.columns)!=component['Extra_Columns'] or list(predictor.prep['Selector'].columns)!=list(core.columns):
            raise ValueError('Raw stable columns differ from fit-only signature')
        if predictor.mode not in stable.MASKED_MODES:
            raw.verify_s1_scope(payload,predictor.prep['Core_Columns'])
        if predictor.spec!=spec:
            raise ValueError('Fitted stable specification differs from frozen recipe')
        out,kind=predictor.predict(core,extra,bx,applicability=fragments)
        if kind!='original_units':
            raise ValueError('Unrestored stable target units')
    else:
        if predictor['Spec']!=spec or list(predictor['Training_IDs'])!=component['Fitted']:
            raise ValueError('Focused fit identity differs from the manifest')
        frame=stable.descriptor.mask_frame(core,fragments)
        prep=predictor['Preprocessing']
        if list(prep['Selector'].columns)!=list(core.columns):
            raise ValueError('Focused core order differs from the manifest')
        selected=prep['Selector'].transform(frame).loc[:,prep['Core_Columns']]
        additional=None
        if spec['Material']:
            import p5b2_thr
            additional=p5b2_thr.focused_material_raw(spec,payload,material,predictor['Material_Categories'],prep['Extra_Stats'])
            additional.index=selected.index
        if prep['Extra_Stats']:
            if additional is None:
                raise ValueError('Missing Focused fitted extra-block contract')
            selected=pd.concat([selected,stable.j.transform_extras(additional,prep['Extra_Stats'])],axis=1)
        observed=stable.actual_observations(frame,additional,list(frame.index),list(selected.columns))
        selected,_=predictor['Support'].apply(selected,observed,audit=False)
        out=predictor['Estimator'].predict(selected.to_numpy())
        if predictor['Target_State']:
            out=focus.effect_prediction(out,bx,predictor['Target_State'])
    if len(out)!=1 or not np.isfinite(out).all():
        raise ValueError('Original-unit CCI output is nonfinite')
    return float(out[0])


def route(task,model,payload,comparator):
    winners=model['Bank_Winners']
    neat=payload['material_role']=='Neat'
    available=comparator is not None
    if task=='PHRR':
        if not available:
            return 'Full_Fallback',(winners['Fallback'],),(1.,)
        selected=(winners['Anchor'],winners['Donor'])
        return 'Matched_CCI_Fusion',selected,(1-model['Donor_Weight'],model['Donor_Weight'])
    if task=='THR':
        if neat:
            selected=(winners['Anchor'],winners['Donor'])
            return 'Neat_CCI_Fusion',selected,(1-model['Donor_Weight'],model['Donor_Weight'])
        return ('Matched_R3',(winners['Known'],),(1.,)) if available else ('Full_Fallback',(winners['Anchor'],),(1.,))
    return ('Matched_Bank_Winner',(model['Routed_Winner'],),(1.,)) if available else ('Full_Fallback',(winners['Fallback'],),(1.,))


def forecast(task,registered,bundle,payload,comparator,material):
    verify_condition_gate(task,payload)
    _,tier=comparator_value(task,payload,comparator)
    name,active,weights=route(task,bundle,payload,comparator)
    values={key:predict_component(task,bundle['Components'][key],payload,comparator,material) for key in active}
    prediction=sum(values[key]*weight for key,weight in zip(active,weights,strict=True))
    return dict(Task=task,Prediction=float(prediction),Route=name,Baseline_Tier=tier,Model_ID=registered['Model_ID'],
       Protocol_ID=registered['Protocol_ID'],Model_SHA256=registered['Bundle_SHA256'],Component_Predictions=values,
       Component_Weights=dict(zip(active,weights,strict=True)),Interval_Status='Not_Evaluated_For_This_Identity',
       AD_Status='Statistical_AD_Not_Evaluated')


def predict_raw(task,payload,*,comparator=None,material_evidence=None):
    lock=load(MANIFEST)
    item=lock['Tasks'][task]
    if item['Status']!='Equivalent_Released':
        raise ValueError(f'No verified equivalent CCI deployment for {task}')
    bundle=load(checked(ROOT/item['Bundle_Path'],item['Bundle_SHA256']))
    if (bundle['Freeze_SHA256'],bundle['Model_ID'],bundle['Protocol_ID'],bundle['Task'])!= (
         lock['Freeze_SHA256'],item['Model_ID'],item['Protocol_ID'],task):
        raise ValueError('Manifest does not match the locked CCI bundle')
    return forecast(task,item,bundle,payload,comparator,material_evidence)


def replay(task,plan,item,bundle):
    rows=[]
    for name,probe in plan['Probe_Fixtures'].items():
        aliases=f'__B2_PROBE_{name}__'
        offered=probe['Payload'],probe['Comparator'],probe['Material']
        result=forecast(task,item,bundle,*offered)
        for cid,pred in result['Component_Predictions'].items():
            fitted=bundle['Components'][cid]
            if not np.isclose(pred,fitted['Prediction'][aliases],rtol=1e-9,atol=1e-8):
                raise ValueError(f'Native transformed vs raw prediction differs: {task}/{cid}/{name}')
        load_model.cache_clear()
        if result!=forecast(task,item,bundle,*offered):
            raise ValueError(f'Serialized replay is not stable: {task}/{name}')
        rows.append(dict(Task=task,Probe_Record_ID=probe['Record_ID'],Probe_Type=name,Route=result['Route'],Prediction=result['Prediction'],
             Baseline_Tier=result['Baseline_Tier'],Component_Predictions_JSON=json.dumps(result['Component_Predictions']),
             Model_ID=result['Model_ID'],Status='Confirmed_Compliant'))
    if task=='TS_MPa':
        probe=plan['Probe_Fixtures']['Matched']
        result=forecast(task,item,bundle,probe['Payload'],None,probe['Material'])
        if result['Route']!='Full_Fallback':
            raise ValueError('TS unknown baseline path could not be invoked')
        rows.append(dict(Task=task,Probe_Record_ID=probe['Record_ID'],Probe_Type='Comparator_Withheld',Route=result['Route'],
            Prediction=result['Prediction'],Baseline_Tier=result['Baseline_Tier'],Model_ID=result['Model_ID'],
            Status='Confirmed_Compliant'))
    return rows


def receipt_review(task,p,data,bundle):
    native={choice['ID']:choice for choice in p['Menu']}
    tapes={}
    for choice in inner_candidates(task,p['Menu']):
        name=choice['ID']
        parts=[]
        for i,(tr,va) in enumerate(p['Folds'],1):
            saved=load(RUN/task/'Inner'/str(i)/f'{name}.json')
            identity=saved['Identity']
            assert identity['Train']==tr and identity['Held']==va and identity['Recipe']==choice
            assert identity['Freeze_SHA256']==bundle['Freeze_SHA256']
            result=saved['Result']
            assert set(result['Fitted'])<=set(tr) and set(result['Prediction'])<=set(va)
            parts.append(pd.Series(result['Prediction'],dtype=float))
        tapes[name]=pd.concat(parts)
        if not tapes[name].index.is_unique:
            raise ValueError(f'Replay uncovered duplicated inner validation predictions {task}/{name}')
    retrieved=decide(data,p['Menu'],tapes)
    for key,value in retrieved.items():
        if bundle[key]!=value:
            raise ValueError(f'Independent selection receipt replay differs at {task}/{key}')
    for name,component in bundle['Components'].items():
        if component['Recipe']!=native[name]:
            raise ValueError(f'Full refit used an unauthorized recipe {task}/{name}')
        role=native[name]
        base=p['Full_Ordered_Roster']
        if role['Kind']=='Stable':
            expected=stable.ancestor.scope_ids(role['Spec'],data.case.baseline,base)
        else:
            relevant=scope(data)
            expected=[rid for rid in base if relevant.at[rid]]
        if component['Fitted']!=expected:
            raise ValueError(f'Full refit members differ for {task}/{name}')
        checked(ROOT/component['Model_Path'],component['Model_SHA256'])


def accept():
    freeze=load(FREEZE)
    check_all(freeze['Input_SHA256'])
    data,_,_,_=native_inputs()
    fp=sha(FREEZE)
    manifest={}
    runtime,checks,selection=[],[],[]
    for task,p in freeze['Tasks'].items():
        bundle_path=RUN/task/'bundle.json'
        try:
            model=load(bundle_path)
            if model['Freeze_SHA256']!=fp or model['Protocol_ID']!=p['Protocol_ID']:
                raise ValueError('Frozen receipt and native model identity differ')
            if (model['Full_Roster'],model['Group_B'])!=SIZES[task]:
                raise ValueError('Full-roster model receipt size mismatch')
            receipt_review(task,p,data[task],model)
            item=dict(Status='Equivalent_Released',Model_ID=model['Model_ID'],Protocol_ID=p['Protocol_ID'],
                      Bundle_Path=rel(bundle_path),Bundle_SHA256=sha(bundle_path),Full_Roster=model['Full_Roster'],Group_B=model['Group_B'],
                      Reason='Native exact recipes, verified group-held choice, three-route raw probe and reload')
            runtime.extend(replay(task,p,item,model))
            for name,info in model['Candidate_Scores'].items():
                selection.append(dict(Task=task,Candidate=name,Type='Inner_Candidate',**info,
                            Accepted_Bank_Winner=name in model['Bank_Winners'].values(),
                            Accepted_Route_Winner=name==model['Routed_Winner']))
            for score in model['Weight_Scores']:
                selection.append(dict(Task=task,Type='Weight_Grid',**score,Accepted_Bank_Winner=score['Weight']==model['Donor_Weight']))
            for name,entry in model['Components'].items():
                selection.append(dict(Task=task,Candidate=name,Type='Full_Roster_Component',Model_Path=entry['Model_Path'],
                            Model_SHA256=entry['Model_SHA256'],Training_Rows=len(entry['Fitted']),
                            Active_Route_Winner=name==model['Routed_Winner']))
        except (OSError,ValueError,ArithmeticError,RuntimeError,KeyError,AssertionError,AttributeError) as exc:
            item=dict(Status='Blocked_Protocol_Equivalence',Model_ID='',Protocol_ID=p['Protocol_ID'],Bundle_Path='',Bundle_SHA256='',
                       Reason=f'{type(exc).__name__}: {exc}')
        manifest[task]=item
        checks.append(dict(Task=task,Protocol_ID=p['Protocol_ID'],Historical_OOF=p['Historical_Pooled_OOF'],
             Status='Confirmed_Compliant' if item['Status']=='Equivalent_Released' else 'Missing_Evidence',
             Criteria='Roster, group-held menu, training state, ordered inputs, raw masks and comparators, routes, native inverse, reload and no external selection',
             Evidence=item['Bundle_Path'],Reason=item['Reason']))
        name={'PHRR':'P531_PHRR_Full_Data_Recovery.csv','THR':'P532_THR_Full_Data_Recovery.csv','TS_MPa':'P533_TS_Full_Data_Recovery.csv'}[task]
        route_rows=read(B1/'P514_CCI_Roster_Routes.csv').query(f'Task == "{task}"').to_dict('records')
        if len(route_rows)!=SIZES[task][0]:
            raise ValueError('Recovery route roster differs from frozen scope')
        csv(name,[dict(**row,Deployment_Model_ID=item['Model_ID'],Status=item['Status'],Protocol_ID=p['Protocol_ID'],
                       Bundle_SHA256=item['Bundle_SHA256'],Outcome_Used_In_Deployment_Route=False) for row in route_rows])
        print(task,item['Status'],item['Reason'],flush=True)
    csv('P534_CCI_Protocol_Equivalence_Check.csv',checks)
    csv('P534_CCI_Raw_Input_Runtime_Replay.csv',runtime,columns=['Task','Probe_Record_ID','Probe_Type','Route','Prediction',
                                'Baseline_Tier','Component_Predictions_JSON','Model_ID','Status'])
    csv('P534_CCI_Model_Selection_Receipts.csv',selection,columns=['Task','Candidate','Type','R2','SSE','MAE','Rows','Weight',
        'Accepted_Bank_Winner','Accepted_Route_Winner','Model_Path','Model_SHA256','Training_Rows','Active_Route_Winner'])
    dump(MANIFEST,dict(Freeze_SHA256=fp,Tasks=manifest,Existing_Application_Bindings_Untouched=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('prepare','fit','accept'))
    parser.add_argument('--task',choices=list(CAPS))
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.operation=='prepare':
            prepare()
        elif args.operation=='fit' and args.task:
            fit_task(args.task)
        elif args.operation=='accept':
            accept()
        else:
            parser.error('provide --task for a stage-local fit')


if __name__=='__main__':
    main()
