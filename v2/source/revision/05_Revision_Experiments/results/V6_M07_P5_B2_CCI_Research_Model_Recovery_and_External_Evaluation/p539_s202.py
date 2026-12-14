"""P539 zero-fit preflight and separately authorized native S1→S202 recovery."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from p5b2_common import B1, HERE, ROOT, csv, dump, load, read, rel, sha
from p539_s202_raw import build, raw, stable

TASKS = {'FS_MPa': ('R3', 228, 51, 172, 82, 414, 1311),
         'Delta_LOI': ('C', 468, 121, 450, 27, 138, 445),
         'Delta_CY': ('Integrated', 148, 43, 131, 30, 154, 492)}
P514 = {
    'P514_S1_S202_Ancestor_Selection_Registry.csv': '662368ddc05cd45a3fd0dc6f5eebcce49220a0c3c99a17279f170d05590c8724',
    'P514_S1_S202_Proposed_Inner_Membership.csv': '9217ca288edc71000a0678fe5890f3e4e246b851f3a38c63687cb5bba88a3556',
    'P514_S1_S202_Recovery_Procedure.md': '49c19dd2027d3b30685d20f4a9570407c9bb701668cee873091f8d60096c0182',
}
STRATA = {'FS_MPa': (172,0,56), 'Delta_LOI': (411,39,18), 'Delta_CY': (122,9,17)}
TIERS = ('Historical_Conditional', 'Strict_Preknown', 'Unavailable')
KINDS = ('Estimator', 'Core_Selector', 'J2_Preprocessing', 'Affine', 'Target_State', 'Support')
INNER = 'S1_Deployment_Inner'
FULL = 'S202_Deployment_Full'


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def signature(value):
    return sha256(canonical(value).encode()).hexdigest()


def array_signature(values):
    array = np.ascontiguousarray(values)
    digest = sha256(canonical((str(array.dtype), array.shape)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def candidate_signature(**fields):
    return signature(fields)


def authorize(approval, task, plan, budget):
    if (not isinstance(approval, dict)
            or approval.get('authorization') != 'P539_S202_FULL_DATA_FITTING'
            or approval.get('task') != task or approval.get('plan_sha256') != plan
            or not isinstance(approval.get('authority_reference'), str)
            or not approval['authority_reference'].strip()
            or (approval.get('base_fit_cap'), approval.get('unit_cap')) != budget):
        raise PermissionError('Separate task authorization must bind the verified P539 plan and caps')


def route(task, decision):
    expected = 'Candidate' if task == 'Delta_LOI' else 'Route'
    if (decision['Recipe'] != expected or
            (task == 'Delta_CY' and decision['Selected_Arm'] != 'Conditional_Direct')):
        raise ValueError('Protocol identity changed: separate single-task reevaluation required')
    selected = {'Primary': decision['Candidate_ID']}
    if expected == 'Route':
        selected['Fallback'] = decision['Fallback_ID']
    return selected


def inputs(task):
    for filename, digest in P514.items():
        path = B1 / filename
        if path.resolve() != path or not path.is_file() or sha(path) != digest:
            raise ValueError(f'P514 inheritance changed: {filename}')
    registry = read(B1 / next(iter(P514)))
    membership = read(B1 / list(P514)[1])
    cfg, ledger, groups, partitions, _ = stable.parent_inputs()
    cfg = {**cfg, 'Cases': [c for c in cfg['Cases'] if c['Task'] == task]}
    data, = stable.cases(cfg, ledger, groups, partitions)
    historical = registry[registry.Task.eq(task)]
    if (len(historical) != 5
            or any(historical[field].ne('Confirmed_Compliant').any()
                   for field in ('Selection_Replay_Status','Artifact_Replay_Status'))
            or historical.Menu_Freeze_SHA256.ne(stable.PARENT_FREEZE).any()):
        raise ValueError('Expected five verified ancestor records and the frozen Integrated menu')
    case = data.case
    case['Registry'] = {spec['ID']: spec for spec in case['Menu']}
    arm, count, n_groups, known, menu, _, _ = TASKS[task]
    if (len(data.labels) != count or len({groups[x] for x in data.labels.index}) != n_groups
            or data.baseline.notna().sum() != known or data.seed != 42
            or len(case['Menu']) != menu or historical.S1_Arm.ne(arm).any()
            or any(json.loads(ids) != list(case['Registry']) for ids in historical.Registered_Menu_Ordered_IDs_JSON)
            or tuple(int(data.strata.eq(tier).sum()) for tier in TIERS) != STRATA[task]
            or any(stable.fit_cost(data, spec) != 1 for spec in case['Menu'])):
        raise ValueError('Frozen menu order, membership, comparator strata, seed or constituents differ')
    selected = membership[membership.Task.eq(task)]
    if (len(selected) != 5 * count or set(selected.Deployment_Inner_Fold) != set('12345')
            or set(selected.Role) != {'Train','Validation'}
            or any(groups[row.Record_ID] != row.Group_B_ID for row in selected.itertuples())):
        raise ValueError('P514 proposed Inner membership has invalid keys or Group-B')
    folds = []
    roster = set(data.labels.index)
    for fold in '12345':
        rows = selected[selected.Deployment_Inner_Fold.eq(fold)]
        train, held = (rows.loc[rows.Role.eq(role),'Record_ID'].tolist() for role in ('Train','Validation'))
        if (not train or not held or len(set(train + held)) != count
                or set(train + held) != roster or not {groups[r] for r in train}.isdisjoint(groups[r] for r in held)
                or (train, held) != stable.split(data, fold)):
            raise ValueError(f'P514 proposed Inner membership changed: {task}/{fold}')
        folds.append((train, held))
    if Counter(rid for _, held in folds for rid in held) != Counter(roster):
        raise ValueError('P514 membership does not hold each record out exactly once')
    return data, folds


class Split:
    """Compute once per exact operation signature within one stage and fold."""

    def __init__(self, data, stage, fold, train, held, charge=None):
        self.data, self.stage, self.fold = data, stage, fold
        self.train, self.held, self.charge = train, held, charge
        self.scopes, self.frames = {}, {}
        self.cache = {}

    def scope(self, path):
        matched = path in stable.ancestor.KNOWN_PATHS
        if matched not in self.scopes:
            fit, held = (stable.ancestor.scope_ids({'Path':path},self.data.baseline,ids)
                         for ids in (self.train,self.held))
            y, b = self.data.labels.loc[fit], self.data.baseline.loc[fit]
            key = signature((self.data.task,self.stage,self.fold,fit,held,
                             array_signature(y.to_numpy()),array_signature(b.to_numpy()) if matched else None))
            self.scopes[matched] = (fit,held,key)
        return self.scopes[matched]

    def feature_frame(self, spec):
        view = spec['View']
        fit, held, scope = self.scope(spec['Path'])
        key = (view,scope)
        if key not in self.frames:
            frame = self.data.masked[view].loc[fit + held]
            self.frames[key] = (frame, signature((list(frame.columns),array_signature(frame.to_numpy()))))
        return self.frames[key]

    def operation_keys(self, specs):
        """Plan deterministic operation keys without calculating fitted state."""
        inventories = {kind:set() for kind in KINDS}
        extra = self.extra_groups(specs)
        for spec in specs:
            path = spec['Path']
            _, _, scope = self.scope(path)
            response, affine, scale = self.target_keys(spec)
            _, core = self.feature_frame(spec)
            inventories['Core_Selector'].add(signature((scope,'Core_Selector',core,response)))
            if affine is not None:
                inventories['Affine'].add(affine)
            if scale is not None:
                inventories['Target_State'].add(scale)
        inventories['J2_Preprocessing'].update(key for key, _ in extra.values())
        return inventories

    def target_keys(self, spec):
        path, kind = spec['Path'], spec['Transform']
        _, _, scope = self.scope(path)
        alpha = float(spec.get('Alpha',8.)) if path == 'R3' else None
        effect = 'affine' if alpha is not None else ('subtract' if path in stable.ancestor.RESIDUAL else 'direct')
        affine = signature((scope,'Affine',alpha)) if alpha is not None else None
        scale = signature((scope,'Target_State',effect,alpha,kind)) if kind in ('asinh','relative') else None
        return signature((scope,effect,alpha,kind)), affine, scale

    def extra_groups(self, specs):
        groups = {}
        for spec in specs:
            path = spec['Path']
            fit, held, scope = self.scope(path)
            extras = self.data.extras[path].loc[fit + held]
            if scope not in groups:
                groups[scope] = extras.copy()
                continue
            shared = groups[scope]
            overlap = shared.columns.intersection(extras.columns)
            if not shared.loc[:, overlap].equals(extras.loc[:, overlap]):
                raise ValueError('J2 columns share a name but have different raw inputs')
            added = extras.columns.difference(shared.columns, sort=False)
            if len(added):
                groups[scope] = shared.join(extras.loc[:, added])
        return {scope:(signature((scope,'J2_Preprocessing',list(frame.columns),
                                  array_signature(frame.to_numpy()))),frame)
                for scope,frame in groups.items()}

    def reuse(self, kind, key, compute):
        if key not in self.cache:
            if kind is not None:
                self.charge(kind,key)
            self.cache[key] = compute()
        return self.cache[key]

    def response(self, spec):
        path, transform = spec['Path'],spec['Transform']
        fit, _, _ = self.scope(path)
        y = self.data.labels.loc[fit]
        b = self.data.baseline.loc[fit] if path in stable.ancestor.KNOWN_PATHS else None
        mech = stable.mechanisms
        response_key, affine_key, scale_key = self.target_keys(spec)
        state = dict(Path=path,Transform=transform,Shrink=float(spec.get('Shrink',1.)))
        if affine_key is not None:
            state.update(self.reuse('Affine',affine_key,lambda: mech._affine_state(
                y.to_numpy(),b.to_numpy(),float(spec.get('Alpha',8.)))))
        local = y if path not in stable.ancestor.RESIDUAL else y - mech._offset(b,path,state)
        if transform == 'asinh':
            state['Asinh_Scale'] = self.reuse('Target_State',scale_key,lambda: max(
                mech.MIN_SCALE,mech._median_nonzero_scale(local.to_numpy())))
            local = self.reuse(None,response_key,lambda: np.arcsinh(local/state['Asinh_Scale']))
        elif transform == 'relative':
            state['Relative_Floor'] = self.reuse('Target_State',scale_key,lambda: max(
                mech.MIN_SCALE,0.05*mech._median_nonzero_scale(b.to_numpy())))
            local = self.reuse(None,response_key,lambda: local/np.maximum(b.abs(),state['Relative_Floor']))
        elif transform != 'native':
            raise ValueError(f'Unauthorized S202 transform: {transform}')
        return local, state

    def prepared(self, spec, extra_groups):
        path = spec['Path']
        fit, held, scope = self.scope(path)
        frame, core_raw_key = self.feature_frame(spec)
        target, state = self.response(spec)
        target_key = array_signature(target.to_numpy())
        core_key = signature((scope,'Core_Selector',core_raw_key,self.target_keys(spec)[0]))
        left,right,selector = self.reuse('Core_Selector',core_key,lambda: stable.h.fit_features(
            frame,fit,held,target,False))
        x,z,cols,semantic = stable.h.sliced(left,right,selector,spec['K'])
        extra_key, extras = extra_groups[scope]
        a,b,stats = self.reuse('J2_Preprocessing',extra_key,lambda: stable.j.apply_extras(
            extras.loc[fit],extras.loc[held]))
        stats = {name:stats[name] for name in self.data.extras[path] if name in stats}
        x = np.ascontiguousarray(np.column_stack((x,a[list(stats)].to_numpy())))
        z = np.ascontiguousarray(np.column_stack((z,b[list(stats)].to_numpy())))
        columns = cols + list(stats)
        prep = {'Selector':selector,'Core_Columns':cols,'Extra_Stats':stats,'source_columns':list(frame)}
        prep_key = signature((core_key,extra_key,cols,stats))
        return x,z,columns,semantic,prep,prep_key,fit,held,target,target_key,state


def possible_components(data):
    menu = data.case['Menu']
    primary_paths = {'FS_MPa': {'R3'}, 'Delta_LOI': {'C'}, 'Delta_CY': {'C','D'}}[data.task]
    primary = [spec for spec in menu if spec['Path'] in primary_paths]
    if data.task == 'Delta_LOI':
        return [(spec,) for spec in primary]
    return list(product(primary,(spec for spec in menu if spec['Path'] == 'Fallback')))


def budget_for(data, folds):
    menu = data.case['Menu']
    inner = Counter({'Estimator':len(folds)*len(menu)})
    per_fold, signatures = {}, []
    for number, (train,held) in enumerate(folds, 1):
        split = Split(data,INNER,number,train,held)
        keys = split.operation_keys(menu)
        signatures.append({kind:sorted(values) for kind,values in keys.items()})
        row = {kind:len(values) for kind,values in keys.items()}
        row['Estimator'] = len(menu)
        inner.update({kind:count for kind,count in row.items() if kind != 'Estimator'})
        per_fold[number] = row
    full = Split(data,FULL,0,data.labels.index.tolist(),[])
    candidates = []
    for specs in possible_components(data):
        keys = full.operation_keys(specs)
        signatures.append({kind:sorted(values) for kind,values in keys.items()})
        row = {kind:len(values) for kind,values in keys.items()}
        row.update(Estimator=len(specs), Support=len(specs))
        candidates.append(row)
    lower, upper = (choose(candidates,key=lambda row:sum(row.values())) for choose in (min,max))
    return inner, lower, upper, per_fold, signature(signatures)


def make_plan(data, folds):
    task = data.task
    inner, lower, upper, per_fold, operation_plan = budget_for(data,folds)
    base = inner['Estimator'] + upper['Estimator']
    high = sum(inner.values()) + sum(upper.values())
    files = {rel(B1 / name):digest for name,digest in P514.items()}
    native = (stable,stable.ancestor,stable.descriptor,stable.h,stable.j,stable.mechanisms,
              stable.ancestor.jf,stable.jh.chemistry)
    for path in (HERE/'p539_s202.py', HERE/'p539_s202_raw.py',
                 stable.PRIOR/'Integrated_Search_Freeze.json', *(Path(module.__file__) for module in native)):
        if path.resolve() != path or not path.is_relative_to(ROOT):
            raise ValueError('Unexpected source path in S202 plan')
        files[rel(path)] = sha(path)
    plan = signature(dict(task=task,files=files,folds=folds,menu=data.case['Menu'],
                          operation_plan=operation_plan,inner=per_fold,full_min=lower,full_cap=upper))
    return plan, (base,high), inner, lower, upper, per_fold


class FitLedger:
    def __init__(self, path, caps):
        self.path, self.caps, self.counts = path, caps, Counter()

    def charge(self, kind, key):
        proposed = self.counts + Counter({kind:1})
        if proposed['Estimator'] > self.caps[0] or sum(proposed.values()) > self.caps[1]:
            raise RuntimeError(f'P539 task authorization cap reached before {kind}')
        with self.path.open('a',encoding='utf-8') as stream:
            stream.write(canonical(dict(Kind=kind,Key=key,Units=1,
                                        Base_Fits=proposed['Estimator'],Total_Units=sum(proposed.values())))+'\n')
        self.counts = proposed


def estimator_key(data, split, role, spec, x, z, columns, prep, fit, held, target, state):
    return candidate_signature(task=data.task,stage=split.stage,role=role,fold=split.fold,
        spec=spec,fit=fit,held=held,arrays=signature((columns,array_signature(x),array_signature(z))),
        prep=prep,target=target,state=state,seed=data.seed,
        parameters=data.definitions[spec['Family']][spec['Option']])


def inner_entry(data, split, spec, extra_groups):
    x,z,columns,_,_,prep_key,fit,held,target,target_key,state = split.prepared(spec,extra_groups)
    key = estimator_key(data,split,'Menu_Candidate',spec,x,z,columns,prep_key,fit,held,target_key,state)

    def fit_predict():
        model = stable.h.model_for(spec,data.definitions,False,data.seed)
        model.fit(x,target.to_numpy())
        _, scores, kind = stable.m.predict(model,z,False)
        values = stable.mechanisms.restore(spec,scores,data.baseline.loc[held],state)
        return dict(Status='Success',Prediction_IDs=held,Training_Used_IDs=fit,
                    Prediction=values.tolist(),Score_Kind=kind,Fit_Signature=key,
                    Prepared_Input_SHA256=stable.h.input_signature(x,z,columns),Target_State=state)

    return split.reuse('Estimator',key,fit_predict)


def full_component(data, split, role, spec, extra_groups, folder):
    x,z,columns,_,prep,prep_key,fit,held,target,target_key,state = split.prepared(spec,extra_groups)
    frame, _ = split.feature_frame(spec)
    raw = stable.actual_observations(frame,data.extras[spec['Path']],fit,columns)
    prepared = pd.DataFrame(x,index=fit,columns=columns)
    # Support is component-scoped. Candidate and role remain explicit even when two schemas coincide.
    support_key = signature((data.task,split.stage,role,spec,fit,held,columns,prep_key,
                             array_signature(x),array_signature(raw.to_numpy()),target_key,state))
    support = split.reuse('Support',support_key,lambda: stable.RobustSupport.fit(prepared,raw))
    supported,_ = support.apply(prepared,raw,audit=False)
    x = np.ascontiguousarray(supported.to_numpy())
    key = estimator_key(data,split,role,spec,x,z,columns,support_key,fit,held,target_key,state)
    split.charge('Estimator',key)
    model = stable.h.model_for(spec,data.definitions,False,data.seed)
    model.fit(x,target.to_numpy())
    predictor = stable.StabilityPredictor(spec,prep,model,state,False,support,'mask_support')
    model_path, model_sha = stable.j.dump_model(predictor,folder/f'{role}.joblib')
    saved_path = ROOT/model_path
    if sha(saved_path) != model_sha:
        raise ValueError('New S202 trained model hash differs')
    saved = stable.joblib.load(saved_path)
    _, direct_scores, _ = stable.m.predict(model,x,False)
    reconstructed = stable.mechanisms.restore(spec,direct_scores,data.baseline.loc[fit],state)
    replay, _ = saved.predict(data.frames[spec['View']].loc[fit],data.extras[spec['Path']].loc[fit],
                              data.baseline.loc[fit],applicability=data.applicability)
    error = float(np.max(np.abs(replay-reconstructed)))
    if error > 1e-10:
        raise ValueError('Reloaded S202 component diverges from its training feature pipeline')
    receipt = dict(Role=role,Spec=spec,Fit_IDs=fit,Fit_Signature=key,Model_Path=model_path,
                   Model_SHA256=model_sha,Features=columns,Target_State=state,
                   Support_Statistics=support.serialized(),Native_Matrix_Replay_Max_Abs_Error=error)
    dump(folder/f'{role}.json',receipt)
    return receipt


def execute(data, folds, plan, budget, approval):
    task = data.task
    authorize(approval,task,plan,budget)
    folder = HERE/'P539_S202_Future_Runs'/task/plan
    if folder.resolve() != folder:
        raise ValueError('Unsafe S202 output path')
    folder.mkdir(parents=True,exist_ok=False)
    ledger = FitLedger(folder/'fit_operations.jsonl',budget)
    menu = data.case['Menu']
    held_results = []
    dump(folder/'authorization_binding.json',dict(Task=task,Plan_SHA256=plan,Base_Fit_Cap=budget[0],
         Conservative_Unit_Cap=budget[1],Authority_Reference=approval['authority_reference']))
    for number,(train,held) in enumerate(folds,1):
        split = Split(data,INNER,number,train,held,ledger.charge)
        extras = split.extra_groups(menu)
        results = dict(Training_IDs=train,Validation_IDs=held,
                       Results={spec['ID']:inner_entry(data,split,spec,extras) for spec in menu})
        dump(folder/f'deployment_inner_{number}.json',results)
        held_results.append(results)
    decisions,scores,integrated,_ = stable.ancestor.regression_decisions(
        data.case,held_results,data.labels,data.groups,data.baseline)
    decision = decisions[TASKS[task][0]]
    dump(folder/'selection.json',dict(Decision=decision,Native_Candidate_Scores=scores,
                                      Native_Integrated_Options=integrated))
    try:
        active = route(task,decision)
    except ValueError as exc:
        dump(folder/'single_task_reevaluation_proposal.json',dict(Task=task,Plan_SHA256=plan,
            Reason=str(exc),Observed_Decision=decision,Status='Pending_Authorization',
            Proposal=['Register Direct_Routed as a different Delta_CY protocol and freeze its matched and unavailable routing.',
                      'Use a separately authorized, task-only Group-B held-out cohort with selection confined to training groups.',
                      'Compare original-unit pooled R2, MAE and RMSE plus matched/unavailable cohort results.',
                      'Keep the accepted Conditional_Direct S202 OOF and application binding independently traceable.',
                      'Obtain separate approval for the evaluation design, fit budget and evidence-backed raw replays.']))
        raise
    split = Split(data,FULL,0,data.labels.index.tolist(),[],ledger.charge)
    specs = {role:data.case['Registry'][key] for role,key in active.items()}
    extras = split.extra_groups(list(specs.values()))
    models = {role:full_component(data,split,role,spec,extras,folder) for role,spec in specs.items()}
    dump(folder/'deployment_manifest.json',dict(Model_ID=f'V6_M07_S202_FULL_{task}_{plan[:12]}',
        Task=task,Plan_SHA256=plan,Historical_OOF_Identity=f'S202|{task}|S2_Fixed_Refit',
        Decision=decision,Components=models,Actual_Operations=dict(ledger.counts),
        Actual_Conservative_Units=sum(ledger.counts.values()),Raw_Endpoint_Replay='Missing_Evidence',
        Deployment_Status='Missing_Evidence',Original_Application_Binding_Changed=False))


def raw_preflight(data):
    """Exercise registered raw schemas with disclosed synthetic endpoint evidence."""
    task = data.task
    payload = raw.fixture(task)
    method, unit = {'FS_MPa':('Flexural','MPa'), 'Delta_LOI':('LOI','vol%'),
                    'Delta_CY':('TGA','wt%')}[task]
    conditions = dict(payload['conditions'])
    if task == 'Delta_CY':
        conditions['temperature_C'] = 700
    endpoint = dict(evidence_id='synthetic-endpoint',specimen_id='synthetic-modified',
                    method=method,unit=unit,conditions=conditions)
    control = dict(endpoint,evidence_id='synthetic-control',control_id='synthetic-neat',
                   value=28,role='Neat',source_class='Independent_Measured',matched_resin=True,
                   matched_curing=True,matched_test=True,tier='Strict_Preknown',
                   measured_before_inference=True)
    paths = {'FS_MPa':('R3','Fallback'), 'Delta_LOI':('C',), 'Delta_CY':('C','D','Fallback')}[task]
    views = {(spec['View'],spec['Path']) for spec in data.case['Menu'] if spec['Path'] in paths}
    for view,path in sorted(views):
        comparators = (None,control) if task == 'Delta_LOI' else (None if path=='Fallback' else control,)
        for comparator in comparators:
            expected_core = list(data.frames[view])
            core,extra,_,_,_ = build(task,expected_core,path,payload,endpoint,comparator)
            if list(core) != expected_core or list(extra) != list(data.extras[path]):
                raise ValueError(f'Raw resolver schema differs from native S202: {task}/{view}/{path}')
    return len(views)


def prepare():
    readiness,reuse,budgets = [],[],[]
    for task,(arm,count,groups,known,menu,original_base,original_units) in TASKS.items():
        data,folds = inputs(task)
        view_count = raw_preflight(data)
        plan,(base,units),inner,lower,upper,per_fold = make_plan(data,folds)
        history,strict,unavailable = STRATA[task]
        readiness.append(dict(Task=task,Stage='P539',Protocol_ID=f'S202|{task}|S2_Fixed_Refit',
            S1_Arm=arm,Training_Rows=count,Group_B=groups,Inner_Folds=len(folds),Menu_Candidates=menu,
            Actual_Measured_Comparator_Rows=known,Historical_Conditional_Rows=history,
            Strict_Preknown_Rows=strict,Unavailable_Rows=unavailable,
            P514_Hash_Status='Confirmed_Compliant',Full_Training_Entry_Status='Confirmed_Compliant',
            Raw_Resolver_Implementation='p539_s202_raw.py',Synthetic_View_Path_Count=view_count,
            Synthetic_Raw_Schema_Status='Confirmed_Compliant',Raw_Replay_Status='Missing_Evidence',
            Status='Pending_Authorization',Plan_SHA256=plan,Actual_Base_Fits=0,Actual_Units=0,
            Identity_Gate=('Stop before full fit and save a task-only reevaluation proposal if Direct_Routed wins.'
                           if task=='Delta_CY' else 'Retain native primary and routing decision.'),
            Remaining_Gate='Separate task/plan/caps authorization and evidence-backed reload/raw endpoint replay before deployment.',
            Commands='python -B p539_s202.py --prepare; python -B p539_s202.py --execute TASK --approval FILE',
            Evidence='P514_S1_S202_Ancestor_Selection_Registry.csv | P514_S1_S202_Proposed_Inner_Membership.csv | P514_S1_S202_Recovery_Procedure.md'))
        for kind in KINDS:
            status = {
                'Estimator': ('No eligible existing estimator or prediction cache',
                    '75 prior nested receipts and 24 selected outer models are different stages or roles. Proposed deployment folds match old outer memberships, not the old nested selection roster and role. Estimator/candidate/role and prediction-cache keys retain train + held IDs, seed, parameters, input arrays, preprocessor and restoration state.'),
                'Core_Selector': ('Share identical native selector inputs by scope',
                    'One fit per ordered fit/held group, masked core bytes/columns and mathematically identical training response. Family, option and K do not enter native fit_features. K slicing follows selector fit.'),
                'J2_Preprocessing': ('Reuse columnwise J2 standardization within each exact split',
                    'Overlap must agree in ordered fit/held arrays. Native apply_extras is column-independent; union is computed once per scope and original path-specific ordered subsets are restored. Relative targets do not enter J2 state.'),
                'Affine': ('Share FS R3 affine fit at exact alpha and fit scope',
                    'Same ordered FS response/baseline bytes and alpha; shrink applies only at restoration.'),
                'Target_State': ('Share identical training asinh/relative scale requests',
                    'Exact training response/baseline, effect, affine state and transform. Path and shrink are retained in each estimator restoration state.'),
                'Support': ('Use fresh full S202 support per active role',
                    'Held-fold support has different members and stage. S202 consumes selected S1 prep/state on full roster and applies native support before its only full-cohort estimator fit.'),
            }[kind]
            reuse.append(dict(Task=task,Operation=kind,Action=status[0],Evidence=status[1],
                Status='Confirmed_Compliant',Source='p539_s202.py | P514_S1_S202_Recovery_Procedure.md',
                Future_Inner_Operation_Count=inner[kind],
                Future_Full_Operation_Count_In_Max_Total_Configuration=upper[kind],Actual_Fits=0))
        budgets.append(dict(Task=task,Native_Menu_Per_Fold=menu,Necessary_Inner_Estimator_Fits=inner['Estimator'],
            Necessary_Full_S202_Estimator_Fits=upper['Estimator'],Omitted_Intermediate_S1_Full_Estimators=2,
            Omitted_Fixed_S202_Inner_Diagnostics=5,Minimum_Legal_Base_Fits=base,
            Minimum_Legal_Units=sum(inner.values())+sum(lower.values()),
            Required_Cap_Base_Fits=base,Required_Cap_Units=units,
            Original_Full_Scheme_Base_Fits=original_base,Original_Full_Scheme_Units=original_units,
            Original_With_Diagnostics_Base_Fits=original_base+5,
            Original_With_Diagnostics_Units=original_units+(20 if task=='FS_MPa' else 25),
            Inner_Operations_JSON=canonical(per_fold),Full_Min_Operations_JSON=canonical(lower),
            Full_Cap_Operations_JSON=canonical(upper),Existing_Estimator_Or_Prediction_Cache_Hits=0,
            Actual_Base_Fits=0,Actual_Conservative_Units=0,Status='Pending_Authorization',
            Budget_Basis='Exact operation grouping and unchanged complete menu; full range across admissible winning candidate tuples. S1 full preprocessing/target state retained, intermediate S1 estimator omitted.',
            Plan_SHA256=plan))
    csv('P539_S202_Execution_Readiness.csv',readiness)
    csv('P539_S202_Exact_Reuse_Registry.csv',reuse)
    csv('P539_S202_Proposed_Minimal_Fit_Budget.csv',budgets)
    for row in budgets:
        print(row['Task'],row['Minimum_Legal_Base_Fits'],row['Minimum_Legal_Units'],row['Required_Cap_Units'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare',action='store_true',help='Zero-fit P539 preflight')
    action.add_argument('--execute',choices=tuple(TASKS),help='Separately authorized execution')
    parser.add_argument('--approval',help='Task authorization JSON issued for future execution')
    args = parser.parse_args()
    if args.prepare:
        if args.approval is not None:
            parser.error('--prepare takes no approval and performs zero fits')
        prepare()
        return
    if not args.approval:
        parser.error('--execute requires separate task/plan/caps approval')
    approval = load(Path(args.approval))
    if not isinstance(approval,dict) or approval.get('authorization') != 'P539_S202_FULL_DATA_FITTING':
        raise PermissionError('No dedicated execution authorization')
    data,folds = inputs(args.execute)
    plan,caps,*_ = make_plan(data,folds)
    execute(data,folds,plan,caps,approval)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
