"""Preregister, fit, verify and replay the exact B1 full-training protocols."""
import argparse
from contextlib import contextmanager
from copy import copy
import hashlib
from functools import lru_cache
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from p5b1_common import CAPS, FROZEN, HC04, HERE, MI, P1, P5A, ROOT, TASK_PROTOCOLS, checked, csv, dump, load, read, rel, sha, store
from p5b1_raw import ENDPOINT, build_raw, raw, release, stable

hc = release.hc
engine = release.engine
fixtures = release.fixtures
FREEZE = HERE / 'P511_Training_Freeze.json'
MANIFEST = HERE / 'P513_Research_Model_Deployment_Manifest.json'
RUN = HERE / 'B1_Runs'
UL94 = 'V6_HC05_P1_Pred-A_UL94_HC04_Selected_Fusion_v1'
TASK_NAMES = list(CAPS)


def frozen_identity():
    return read(P5A / 'P501_Final_12_Research_Model_Identity.csv').set_index('Task',verify_integrity=True)


def native_cases():
    frozen_hc, hc_sha = hc.checked_freeze()
    config, ledger, groups, parts, _ = stable.parent_inputs()
    config['Family_Definitions'] = frozen_hc['Family_Definitions']
    config['Cases'] = [case for case in config['Cases'] if case['Task'] in CAPS]
    mi_path = MI / 'MI03_Search_Freeze.json'
    frozen_mi = load(mi_path)
    for path, digest in frozen_mi['Input_SHA256'].items():
        checked(ROOT / path, digest)
    mi_recipes = frozen_mi['Tasks']['Delta_PHRR']['Recipes']
    if [recipe['ID'] for recipe in mi_recipes] != ['I004','I022']:
        raise ValueError('MI03 recipe signature differs')
    protocols = {task: frozen_hc['Tasks'][task]['Protocols'][name] for task,name in TASK_PROTOCOLS.items()
                 if task != 'Delta_PHRR'}
    protocols['Delta_PHRR'] = {'Direct': [dict(mi_recipes[0], Mode='mask_support')],
                               'Known': [dict(mi_recipes[1], Mode='mask_support')]}
    for case in config['Cases']:
        task = case['Task']
        case['Registry'] = {candidate['ID']:candidate for role in ('Direct','Known')
                            for candidate in protocols[task][role]}
    inputs = stable.jh.read_input_tables()
    data = {item.task:item for item in stable.cases(config,ledger,groups,parts)}
    for item in data.values():
        hc.configure_old_baseline(item,inputs)
    # The MI03 original A uses the Integrated definitions. The exact two parameter sets must match.
    for item in mi_recipes:
        if data['Delta_PHRR'].definitions[item['Family']][item['Option']] != item['Parameters']:
            raise ValueError('MI03 Arm A estimator parameters differ')
    return data, protocols, hc_sha, sha(mi_path)


def pinned_inputs():
    paths = {}
    previous = read(P5A / 'P5A_Artifacts_SHA256.csv')
    if len(previous) != 37 or not previous.Path.is_unique:
        raise ValueError('P5-A accepted receipt has changed shape')
    for row in previous.itertuples(index=False):
        path = checked(ROOT / row.Path,row.SHA256)
        if path.stat().st_size != int(row.Bytes):
            raise ValueError(f'P5-A byte count differs: {row.Path}')
        paths[row.Path] = row.SHA256
    baseline = read(P5A / 'P5A_Protected_Input_Registry.csv')
    for row in baseline.itertuples(index=False):
        path = checked(ROOT / row.Path,row.SHA256)
        if path.stat().st_size != int(row.Bytes):
            raise ValueError(f'Frozen input byte count differs: {row.Path}')
        paths[row.Path] = row.SHA256
    for path in (ROOT/'AGENTS.md', P5A/'P5A_Artifacts_SHA256.csv', HC04/'HC04_Search_Freeze.json',
                 MI/'MI03_Search_Freeze.json', HERE/'p5b1_raw.py',HERE/'p5b1_common.py',HERE/'p5b1_recovery.py'):
        paths[rel(path)] = sha(path)
    expected_database = '6277d1ea9883aef8b1c6e9de57878a8cbead1cdbc7480f17052404e3614fc89e'
    checked(FROZEN/'data_v6_final_frozen.csv',expected_database)
    csv('P511_Protected_Input_Registry.csv',[dict(Path=path,SHA256=digest,Bytes=(ROOT/path).stat().st_size,
        Status='Confirmed_Compliant') for path,digest in sorted(paths.items())])
    return paths


def choose_folds(data, needs_baseline, seed):
    ids = list(data.labels.index)
    options = [list(stable.split(data, number)) for number in hc.OUTER]

    def lawful(parts):
        if len(parts) != 5 or sorted(r for _,held in parts for r in held) != sorted(ids):
            return False
        for train, held in parts:
            if set(train)|set(held) != set(ids) or {data.groups[r] for r in train}&{data.groups[r] for r in held}:
                return False
            if needs_baseline:
                b = data.baseline.loc[train].notna()
                h = data.baseline.loc[held].notna()
                if b.sum()<8 or len({data.groups[r] for r in b[b].index})<3 or not h.any() or not (~h).any():
                    return False
        return True

    if lawful(options):
        return options,'Original_GroupB_Five_Outer_Members_Reused_As_Deployment_Inner'
    options = hc.split_arrays(data, ids, 5, seed, needs_baseline)
    if not lawful(options):
        raise ValueError(f'Group isolation and both baseline paths not supported for {data.task}')
    return options,'Native_HC04_Group_Splitter_For_Deployment_Only'


def endpoint_fixture(task,rid):
    evidence_id = f'V6_Final_Task_Feature_Values:{task}/{rid}'
    if task=='Tg':
        return dict(method='DMA',evidence_id=evidence_id)
    if task=='Char_yield':
        return dict(method='TGA',temperature_C=700,evidence_id=evidence_id)
    return None


def arrays_match(left,right):
    return list(left.columns)==list(right.columns) and np.allclose(left.to_numpy(),right.to_numpy(),
               rtol=1e-10,atol=1e-9,equal_nan=True)


def replay_fixtures(data, protocol, pairs):
    source,_,structures = fixtures.source_data()
    rows = source[source.Task.eq(data.task)].set_index('Record_ID',verify_integrity=True)
    found = {}
    specs = {candidate['ID']:candidate for role in ('Direct','Known') for candidate in protocol[role]}
    full_roles = ('Strict_Preknown','Historical_Conditional','Unavailable')
    for tier in full_roles:
        if not data.strata.eq(tier).any():
            continue
        applicable = [spec for spec in specs.values() if tier in ('Strict_Preknown','Historical_Conditional')
                      or spec['Path'] not in stable.ancestor.KNOWN_PATHS]
        failures = []
        for rid in data.strata[data.strata.eq(tier)].index:
            row = rows.loc[rid].to_dict()
            try:
                payload = fixtures.to_payload(data.task,row,structures)
                b = None
                if pd.notna(data.baseline.loc[rid]):
                    endpoint = ENDPOINT.get(data.task,data.task)
                    pair = pairs.loc[(data.task,rid)]
                    b = dict(value=float(data.baseline.loc[rid]),endpoint=endpoint,unit=raw.UNITS[endpoint],
                             evidence_id=f'P503_Baseline_Availability_And_Leakage_Audit:{data.task}/{rid}',
                             control_id=pair.Named_Control_Record_ID or f'FROZEN_CONTROL_OF_{rid}',specimen_id=rid,
                             tier=tier,matched_conditions=payload['conditions'],conditions_verified=True)
                evidence = endpoint_fixture(data.task,rid)
                for spec in applicable:
                    original = data.frames[spec['View']].loc[[rid]]
                    core,extra,frags,base,_ = build_raw(data.task,list(original.columns),spec['Path'],payload,b,evidence)
                    if not arrays_match(original,core):
                        columns = list(original.columns[~np.isclose(original.iloc[0], core.iloc[0],
                                                        rtol=1e-10,atol=1e-9,equal_nan=True)])
                        raise ValueError(f'core parity {spec["ID"]}: {columns[:8]}')
                    before = data.extras[spec['Path']].loc[[rid]]
                    if not arrays_match(before,extra):
                        raise ValueError(f'extra parity {spec["ID"]}: {list(extra)} vs {list(before)}')
                    if not np.isclose(base,data.baseline.loc[rid],equal_nan=True):
                        raise ValueError('raw baseline differs from the signed input')
                    for role,frag in frags.items():
                        if not np.isclose(frag.iloc[0],data.applicability[role].loc[rid],equal_nan=True):
                            raise ValueError(f'{role} fragment parity differs')
                found[tier] = dict(Record_ID=rid,Payload=payload,Comparator=b,Endpoint_Evidence=evidence,
                                   Candidate_IDs=[c['ID'] for c in applicable])
                break
            except (ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
                if len(failures)<5:
                    failures.append(f'{rid}: {exc}')
        else:
            raise ValueError(f'No raw-to-matrix parity fixture {data.task}/{tier}: {failures}')
    return found


def prepare():
    pins = pinned_inputs()
    data,protocols,hc_sha,mi_sha = native_cases()
    registry = frozen_identity()
    baseline = read(P5A/'P503_Baseline_Availability_And_Leakage_Audit.csv').set_index(['Task','Record_ID'],verify_integrity=True)
    tasks,members = {},[]
    for task in TASK_NAMES:
        item,protocol = data[task],protocols[task]
        identities = list(item.labels.index)
        reference = registry.loc[task]
        if len(identities) != int(reference.Records) or len({item.groups[r] for r in identities}) != int(reference.Group_B):
            raise ValueError(f'Frozen roster mismatch: {task}')
        if set(identities) != set(baseline.loc[task].index):
            raise ValueError(f'Input contract roster mismatch: {task}')
        known_after = set(baseline.loc[task].query("Effective_Uses_Measured_Baseline == 'True'").index)
        if known_after != set(item.baseline.dropna().index):
            raise ValueError(f'Signed measured baseline eligibility mismatch: {task}')
        option = 'fixed native paths, no inner selection'
        folds = []
        if task != 'Delta_PHRR':
            folds, option = choose_folds(item,bool(protocol['Known']),item.seed)
        try:
            probes = replay_fixtures(item,protocol,baseline)
            status,reason = 'Frozen_Ready_For_Fit',''
        except ValueError as exc:
            status,reason,probes = 'Blocked_Before_Fit',str(exc),{}
        paths = {part['ID']:part for role in ('Direct','Known') for part in protocol[role]}
        task_record = dict(Task=task,Status=status,Reason=reason,Research_Model_ID=reference.Model_ID,
            Native_Protocol=TASK_PROTOCOLS[task],Native_Protocol_SHA256=mi_sha if task=='Delta_PHRR' else hc_sha,
            Historical_OOF=reference.Pooled_OOF_Recomputed,Frozen_Training_Record_IDs=identities,
            Target_Signature=hashlib.sha256(item.labels.to_numpy().tobytes()).hexdigest(),
            Five_Inner_Folds=folds,Fold_Method=option,Seed=item.seed,Protocol=protocol,
            Component_Input_Columns={cid:list(item.frames[cfg['View']].columns) for cid,cfg in paths.items()},
            Component_Extra_Columns={cid:list(item.extras[cfg['Path']].columns) for cid,cfg in paths.items()},
            Parameters={cid:item.definitions[cfg['Family']][cfg['Option']] for cid,cfg in paths.items()},
            Base_Fit_Cap=CAPS[task][0],Conservative_Fit_Cap=CAPS[task][1],Probe_Fixtures=probes,
            Route='R3 or RelativeDelta for admitted measured comparator, otherwise fallback' if protocol['Known'] else 'Native full direct path with measured inputs or original neutral missing state',
            Selection_Rule='Native MI03 Arm A fixed paths' if task=='Delta_PHRR' else 'Original pooled R2 in original units, native tie order and scenario-specific held mask')
        tasks[task] = task_record
        for rid in identities:
            slots = [index for index,(_,held) in enumerate(folds,1) if rid in held]
            tier = str(item.strata.loc[rid])
            members.append(dict(Task=task,Record_ID=rid,Group_B_ID=item.groups[rid],Member_Order=len(members)+1,
                Full_Cohort=True,Matched_Route_Eligible=rid in known_after,Baseline_Stratum=tier,
                Deployment_Inner_Held=slots[0] if slots else '',Native_Full_Training_Recipe=TASK_PROTOCOLS[task]))
    plan = dict(Tasks=tasks,Input_SHA256=pins,Model_ID_Rule='V6_M07_P5_B1_<task>_Full_Roster_v1',
                Base_Fit_Cap=62,Conservative_Fit_Cap=260,C_Class_Fit_Cap=0,Calibration_Fits=0)
    if FREEZE.is_file() and load(FREEZE) != plan:
        raise ValueError('Existing training freeze differs; stop before any fitting')
    dump(FREEZE,plan)
    csv('P512_B1_Training_Member_Registry.csv',members)
    for task,row in tasks.items():
        print(task,row['Status'],row['Reason'],{key:p['Record_ID'] for key,p in row['Probe_Fixtures'].items()},flush=True)


class Ledger:
    """Charge each stateful operation before invocation and keep restart counts."""
    def __init__(self,task, path, fingerprint):
        self.task,self.path,self.fingerprint = task,path,fingerprint
        self.base_cap,self.cap = CAPS[task]
        self.scope = ''
        persisted = load(path) if path.is_file() else dict(Freeze_SHA256=fingerprint,Events=[],Cache_Hits=0,Failures=[])
        if persisted['Freeze_SHA256'] != fingerprint:
            raise ValueError('Persistent fit ledger belongs to another freeze')
        self.events,self.hits,self.failures = persisted['Events'],persisted['Cache_Hits'],persisted['Failures']
        self.rows = {'Actual_Fits':len(self.events)}

    def save(self):
        dump(self.path,dict(Freeze_SHA256=self.fingerprint,Events=self.events,Cache_Hits=self.hits,Failures=self.failures))

    def count(self,component,number=1):
        base = sum(r['Category']=='Base_Estimator' for r in self.events)
        if len(self.events)+number>self.cap or (component=='Base_Estimator' and base+number>self.base_cap):
            raise engine.BudgetExhausted(f'{self.task} reached {self.base_cap}/{self.cap}')
        for _ in range(number):
            self.events.append(dict(Category=component,Scope=self.scope,Order=len(self.events)+1,Task=self.task))
        self.rows['Actual_Fits'] = len(self.events)
        self.save()

    def charge(self,phase,count,*,affine=False):
        self.count('Affine_Or_Target_State' if affine else 'Base_Estimator',count)

    def reuse(self):
        self.hits += 1
        self.save()

    def failed(self,count):
        self.failures.append(dict(Scope=self.scope,Charged_Operations=count))
        self.save()


@contextmanager
def accounted(ledger):
    owners = [(stable.h,'fit_features','Feature_Selector'),(stable.RobustSupport,'fit','Support_Transformer'),
              (stable.j,'apply_extras','Other_Preprocessing')]
    originals = [(owner,attr,getattr(owner,attr),owner.__dict__[attr],category) for owner,attr,category in owners]
    def wrapper(original,category):
        def count(*args,**kwargs):
            ledger.count(category)
            return original(*args,**kwargs)
        return count
    try:
        for owner,attr,original,descriptor,category in originals:
            wrapped = wrapper(original,category)
            setattr(owner,attr,staticmethod(wrapped) if isinstance(descriptor,classmethod) else wrapped)
        yield
    finally:
        for owner,attr,_,descriptor,_ in originals:
            setattr(owner,attr,descriptor)


def probe_case(data, probes):
    augmented = copy(data)
    names = {tier:f'__P5B1_PROBE_{tier}__' for tier in probes}
    ids = {names[tier]:fixture['Record_ID'] for tier,fixture in probes.items()}
    def extend(frame):
        simulated = frame.loc[list(ids.values())].copy()
        simulated.index = list(ids)
        return pd.concat([frame,simulated])
    augmented.frames = {key:extend(frame) for key,frame in data.frames.items()}
    augmented.extras = {key:extend(frame) for key,frame in data.extras.items()}
    augmented.applicability = {key:extend(serie) for key,serie in data.applicability.items()}
    augmented.baseline = extend(data.baseline)
    augmented.__post_init__()
    return augmented,list(ids)


def fit_task(data,plan,protocol):
    task = data.task
    folder = RUN / task
    folder.mkdir(parents=True,exist_ok=True)
    completed = folder/'bundle.json'
    fp = sha(FREEZE)
    if completed.exists():
        previous = load(completed)
        if previous['Freeze_SHA256']!=fp:
            raise ValueError('Existing model bundle belongs to a different freeze')
        for comp in previous['Components']:
            checked(ROOT/comp['Model_Path'],comp['Model_SHA256'])
        print(f'{task}: reuse verified completed bundle',flush=True)
        return
    if plan['Status']!='Frozen_Ready_For_Fit':
        print(f'{task}: {plan["Reason"]}',flush=True)
        return
    ledger = Ledger(task,folder/'fit_operations.json',fp)
    augmented,held = probe_case(data,plan['Probe_Fixtures'])
    train = plan['Frozen_Training_Record_IDs']
    arrays = stable.SplitArrays(augmented,train,held)
    components = []
    with accounted(ledger):
        trials = []
        if task != 'Delta_PHRR':
            menu = engine.frozen_menu(data,{'Protocols':{TASK_PROTOCOLS[task]:protocol}})
            for index,(left,right) in enumerate(plan['Five_Inner_Folds'],1):
                ledger.scope=f'Tune_{index}'
                trials.append(engine.tuning_fold(data,menu,folder/'Tune'/str(index),left,right,ledger,fp))
                print(f'{task}: inner fold {index}/5 certified',flush=True)
        for branch in ('Direct','Known'):
            specs = protocol[branch]
            if not specs:
                continue
            scope = 'Known' if branch=='Known' else 'Unavailable' if protocol['Known'] else 'All'
            if task=='Delta_PHRR':
                spec,score,details = specs[0],None,[]
            else:
                spec,score,details = engine.select_route(data,specs,trials,plan['Five_Inner_Folds'],scope)
                if any(row['Errors'] for row in details):
                    raise ValueError(f'Native candidate evaluation failed in {task}/{branch}')
            ledger.scope=f'Full_Refit_{branch}'
            checkpoint = folder/'Models'/f'{spec["ID"]}.json'
            if task=='Delta_PHRR' and spec['Transform']=='relative' and not checkpoint.exists():
                ledger.count('Affine_Or_Target_State')
            final = engine.refit_component(augmented,spec,arrays,'Outer',folder/'Models',ledger,fp)
            if final['Status']!='Success':
                raise ValueError(f'Failed full component {task}/{branch}: {final}')
            components.append(dict(Branch=branch,Winner=spec,Inner_Score=score,Trace=details,Selection_Scope=scope,
                     Input_Columns=plan['Component_Input_Columns'][spec['ID']],
                     Extra_Columns=plan['Component_Extra_Columns'][spec['ID']],**final))
    dump(completed,dict(Task=task,Model_ID=f'V6_M07_P5_B1_{task}_Full_Roster_v1',Protocol_ID=plan['Research_Model_ID'],
        Freeze_SHA256=fp,Components=components,Full_Roster=len(train)))
    print(f'{task}: full roster fitted, {len(ledger.events)} accounted operations',flush=True)


def authorized_fit(task):
    plan = load(FREEZE)
    for path,digest in plan['Input_SHA256'].items():
        checked(ROOT/path,digest)
    data,protocols,_,_ = native_cases()
    directory = RUN/task
    directory.mkdir(parents=True,exist_ok=True)
    lock = directory/'active.lock'
    with lock.open('x',encoding='utf-8') as file:
        file.write(str(os.getpid()))
    try:
        with threadpool_limits(limits=1):
            fit_task(data[task],plan['Tasks'][task],protocols[task])
    finally:
        lock.unlink()


@lru_cache(maxsize=32)
def load_component(path, digest):
    return joblib.load(checked(ROOT/path,digest))


def component_prediction(task,registry,component,payload,comparator,evidence):
    raw_core,extra,fragments,baseline,tier = build_raw(task,component['Input_Columns'],
                     component['Winner']['Path'],payload,comparator,evidence)
    predictor = load_component(component['Model_Path'],component['Model_SHA256'])
    if predictor.spec != component['Winner']:
        raise ValueError('Serialized candidate does not match the selected native recipe')
    if list(predictor.prep['Selector'].columns) != component['Input_Columns']:
        raise ValueError('Serialized feature ordering does not match the preregistration')
    if list(extra.columns) != component['Extra_Columns']:
        raise ValueError('Live extra feature contract does not match the signed fit')
    if predictor.mode not in stable.MASKED_MODES:
        raw.verify_s1_scope(payload,predictor.prep['Core_Columns'])
    vector,kind = predictor.predict(raw_core,extra,pd.Series([baseline],index=raw_core.index),applicability=fragments)
    if kind!='original_units' or len(vector)!=1 or not np.isfinite(vector[0]):
        raise ValueError('Forecast was not returned in finite original target units')
    return dict(Prediction=float(vector[0]),Route=component['Branch'],Path=component['Winner']['Path'],
                Model_ID=registry['Model_ID'],Protocol_ID=registry['Protocol_ID'],
                Model_SHA256=registry['Bundle_SHA256'],Component_SHA256=component['Model_SHA256'],
                Baseline_Tier=tier,Interval_Status='Not_Evaluated_For_This_Identity',AD_Status='Statistical_AD_Not_Evaluated')


def predict_raw(task,payload,*,comparator=None,endpoint_evidence=None):
    manifest = load(MANIFEST)
    registration = manifest['Tasks'][task]
    if registration['Status'] != 'Equivalent_Released':
        raise ValueError(f'No recovered equivalent full-roster artifact for {task}')
    bundle = load(checked(ROOT/registration['Bundle_Path'],registration['Bundle_SHA256']))
    if bundle['Freeze_SHA256'] != manifest['Freeze_SHA256']:
        raise ValueError('Exact full-roster bundle and manifest do not agree')
    if bundle['Task'] != task or bundle['Model_ID'] != registration['Model_ID'] or bundle['Protocol_ID'] != registration['Protocol_ID']:
        raise ValueError('Full-roster identity differs from the locked release')
    routes = {r['Branch']:r for r in bundle['Components']}
    component = routes['Known'] if 'Known' in routes and comparator is not None else routes['Direct']
    return component_prediction(task,registration,component,payload,comparator,endpoint_evidence)


def ul94_reuse(identity):
    registry = read(P1/'P104_Deployment_Model_Registry.csv')
    row = registry[(registry.Model_ID==UL94)&(registry.Status=='Released')].iloc[0]
    bundle = load(checked(ROOT/row.Model_Path,row.Model_SHA256))
    checked(ROOT/row.Resolver_Path,row.Resolver_SHA256)
    if row.Archived_ID != identity.Model_ID or bundle['Full_Training_Keys']!=580 or bundle['Group_Count']!=120:
        raise ValueError('Previously approved UL94 identity is inconsistent')
    before = []
    for item in bundle['Components']:
        for entry in (item,item['Calibrator']):
            checked(ROOT/entry['Model_Path'],entry['Model_SHA256'])
            before.append(entry['Model_SHA256'])
    return dict(Task='UL94_V0',Status='Exact_Reuse',Model_ID=UL94,Protocol_ID=identity.Model_ID,
                Bundle_Path=row.Model_Path,Bundle_SHA256=row.Model_SHA256,Full_Roster=580,Group_B=120,
                Components=before,Reason='Existing signed exact full-roster release; threshold and calibration unchanged')


def accept_task(task,plan,data,identity):
    bundle_path = RUN/task/'bundle.json'
    if not bundle_path.is_file():
        return dict(Task=task,Status=plan['Status'] if plan['Status']!='Frozen_Ready_For_Fit' else 'Blocked_Fit_Missing',
                    Model_ID='',Protocol_ID=identity.Model_ID,Bundle_Path='',Bundle_SHA256='',Full_Roster=0,
                    Group_B=0,Reason=plan['Reason'] or 'No verified native full-roster fit receipt'),[],[]
    bundle = load(bundle_path)
    if bundle['Freeze_SHA256']!=sha(FREEZE) or bundle['Protocol_ID']!=identity.Model_ID:
        raise ValueError('Bundle has a different registered protocol or training freeze')
    model = dict(Task=task,Status='Equivalent_Released',Model_ID=bundle['Model_ID'],Protocol_ID=bundle['Protocol_ID'],
                 Bundle_Path=rel(bundle_path),Bundle_SHA256=sha(bundle_path),Full_Roster=bundle['Full_Roster'],
                 Group_B=int(identity.Group_B),Reason='Native refit, target-independent raw probe, persistent hash, no external labels')
    replay, selection = [],[]
    for component in bundle['Components']:
        spec = component['Winner']
        branch = component['Branch']
        if spec not in plan['Protocol'][branch]:
            raise ValueError('Fitted component is outside the approved candidate bank')
        if component['Input_Columns']!=plan['Component_Input_Columns'][spec['ID']]:
            raise ValueError('Refit used a different pre-transform feature schema')
        if component['Training_Used_IDs']!=stable.ancestor.scope_ids(spec,data.baseline,plan['Frozen_Training_Record_IDs']):
            raise ValueError('Full fit used different ordered training route members')
        expected_score = component['Inner_Score']
        trace = component['Trace']
        if task=='Delta_PHRR':
            if trace or expected_score is not None:
                raise ValueError('MI03 fixed Arm A path was retuned')
        elif not trace or max(row['Score'] for row in trace if row['Score'] is not None)-expected_score>1e-12:
            raise ValueError('Registered inner winner differs from native fold-wide selection')
        for trial in trace or [dict(Candidate_ID=spec['ID'],Score=None,Path=spec['Path'],Mode=spec['Mode'])]:
            selection.append(dict(Task=task,Branch=branch,Winner=trial['Candidate_ID']==spec['ID'],
               Candidate_ID=trial['Candidate_ID'],Native_Path=trial['Path'],Requested_Mode=trial['Mode'],
               Internal_Original_Unit_Score=trial['Score'],Selection_Scope=component['Selection_Scope'],
               Trace_JSON=json.dumps(trial,ensure_ascii=False,allow_nan=False),
               Fitted_Model=component['Model_Path'] if trial['Candidate_ID']==spec['ID'] else ''))
        for probe, native in zip(component['Prediction_IDs'],component['Prediction'],strict=True):
            tier = probe.removeprefix('__P5B1_PROBE_').removesuffix('__')
            fixture = plan['Probe_Fixtures'][tier]
            result = component_prediction(task,model,component,fixture['Payload'],fixture['Comparator'],fixture['Endpoint_Evidence'])
            load_component.cache_clear()
            repeat = component_prediction(task,model,component,fixture['Payload'],fixture['Comparator'],fixture['Endpoint_Evidence'])
            if not np.isclose(result['Prediction'],native,rtol=1e-10,atol=1e-8) or result!=repeat:
                raise ValueError(f'Reload raw replay differs from original-scale native path: {task}/{branch}/{tier}')
            replay.append(dict(Task=task,Branch=branch,Baseline_Tier=tier,Probe_Record_ID=fixture['Record_ID'],
                Expected_Original_Units=native,Replayed_Original_Units=result['Prediction'],
                Replay_And_Reload='Confirmed_Compliant',Component_SHA256=component['Model_SHA256'],Use='Target-free internal fixture'))
        if not component['Prediction_IDs']:
            raise ValueError('No independent raw input replay exists for this component')
    return model,replay,selection


def accept():
    frozen = load(FREEZE)
    for path,digest in frozen['Input_SHA256'].items():
        checked(ROOT/path,digest)
    data,_,_,_ = native_cases()
    catalog = frozen_identity()
    registry = {'UL94_V0':ul94_reuse(catalog.loc['UL94_V0'])}
    replay, selection = [],[]
    for task in TASK_NAMES:
        try:
            item,probes,trials = accept_task(task,frozen['Tasks'][task],data[task],catalog.loc[task])
        except (ValueError,RuntimeError,ArithmeticError,AttributeError) as exc:
            unapproved = RUN/task/'bundle.json'
            item = dict(Task=task,Status='Blocked_Protocol_Equivalence',Model_ID='',Protocol_ID=catalog.loc[task,'Model_ID'],
                        Bundle_Path='',Bundle_SHA256='',Full_Roster=0,Group_B=0,Reason=str(exc),
                        Unapproved_Bundle=rel(unapproved) if unapproved.is_file() else '')
            probes,trials = [],[]
        registry[task] = item
        replay.extend(probes)
        selection.extend(trials)
        print(task,item['Status'],item['Reason'],flush=True)
    csv('P512_B1_Model_Selection_Receipts.csv',selection,columns=['Task','Branch','Winner','Candidate_ID','Native_Path',
        'Requested_Mode','Internal_Original_Unit_Score','Selection_Scope','Trace_JSON','Fitted_Model'])
    csv('P512_B1_Full_Data_Model_Registry.csv',list(registry.values()))
    checks = ['Full_Training_Members','Frozen_Candidate_And_Selection','Raw_Feature_Contract','Training_Support',
              'Measured_And_Unknown_Routing','Target_Inverse','Serialize_And_Reload','Stable_Original_Unit_Prediction','No_External_Outcome_Input']
    csv('P513_Protocol_Equivalence_Check.csv',[dict(Task=task,Check=check,
        Status='Confirmed_Compliant' if item['Status'] in ('Equivalent_Released','Exact_Reuse') else 'Missing_Evidence',
        Evidence=item['Bundle_Path'],Details=item['Reason']) for task,item in registry.items() for check in checks])
    csv('P513_Raw_Input_Runtime_Replay.csv',replay,columns=['Task','Branch','Baseline_Tier','Probe_Record_ID',
        'Expected_Original_Units','Replayed_Original_Units','Replay_And_Reload','Component_SHA256','Use'])
    dump(MANIFEST,dict(Freeze_SHA256=sha(FREEZE),Tasks=registry,Official_Application_Bindings_Untouched=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('prepare','fit','accept'))
    parser.add_argument('--task',choices=TASK_NAMES)
    args=parser.parse_args()
    if args.operation=='prepare':
        prepare()
    elif args.operation=='accept':
        accept()
    elif args.task:
        authorized_fit(args.task)
    else:
        parser.error('Specify one frozen task for the fit operation')


if __name__=='__main__':
    main()
