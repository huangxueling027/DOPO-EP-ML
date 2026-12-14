"""Run the immutable P539 selections with P541 durable checkpoint management."""
import argparse
from contextlib import contextmanager
import json
import msvcrt
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from p541_checkpoint import OperationStore, atomic, encoded, stamp

HERE=Path(__file__).resolve().parent
B2=HERE.parent/'V6_M07_P5_B2_CCI_Research_Model_Recovery_and_External_Evaluation'
ROOT=HERE.parents[3]
RUN=HERE/'S202_Runs'
APPROVALS=HERE/'Task_Authorizations'
AUTHORITY=Path('LOCAL_INPUT_REQUIRED')
LOCK=HERE/'P541_Execution_Lock.json'
EXPECTED={
    'Delta_LOI':('3622ad835d56914b812a7ec287f6b8cc900eff0f93e984262f8bd293a673e8a8',136,165),
    'FS_MPa':('dfa101ddc788484dfb56eea0321ba37185a152f858158ca890fbaf721af027a2',412,504),
    'Delta_CY':('9164610929fefbb1e7cf25b1c52aa9c068e34acc67e8444e39013c58a5ea2fb4',152,183),
}
sys.path.insert(0,str(B2))
import p539_s202 as native
from p5b2_common import checked, load, read, sha

stable=native.stable


def relative(path):
    return path.relative_to(ROOT).as_posix()


def output(name,rows):
    path=HERE/name
    atomic(path,pd.DataFrame(rows).to_csv(index=False).encode('utf-8-sig'))


def json_save(path,body):
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic(path,encoded(body)+b'\n')


def exact_inputs():
    source=read(B2/'P5B2_Artifacts_SHA256.csv')
    inherited=read(B2/'P530_Protected_Input_Registry.csv')
    if len(source)!=156 or not source.Path.is_unique:
        raise ValueError('Expected the user-accepted B2 archive receipt')
    pinned={}
    for row in pd.concat([source[['Path','SHA256','Bytes']],inherited[['Path','SHA256','Bytes']]]).itertuples(index=False):
        path=checked(ROOT/row.Path,row.SHA256)
        if path.stat().st_size!=int(row.Bytes) or (row.Path in pinned and pinned[row.Path]!=row.SHA256):
            raise ValueError(f'Conflicting inherited bytes or hash: {row.Path}')
        pinned[row.Path]=row.SHA256
    for path in (B2/'P5B2_Artifacts_SHA256.csv',HERE/'p541_checkpoint.py',HERE/'p5b3_resume.py',
                 HERE/'P541_Resume_Green.log'):
        pinned[relative(path)]=sha(path)
    return pinned


def prepare():
    green=(HERE/'P541_Resume_Green.log').read_text(encoding='utf-8-sig')
    if 'Ran 5 tests' not in green or not green.rstrip().endswith('OK'):
        raise RuntimeError('P541 interruption and resume tests must pass before fitting')
    pins=exact_inputs()
    authority_sha=sha(AUTHORITY)
    approvals,members,verified=[],[],{}
    signed=read(B2/'P539_S202_Proposed_Minimal_Fit_Budget.csv').set_index('Task',verify_integrity=True)
    for task,(expected,base,units) in EXPECTED.items():
        data,folds=native.inputs(task)
        plan,budget,*_=native.make_plan(data,folds)
        row=signed.loc[task]
        if (plan,*budget)!=(expected,base,units) or (row.Plan_SHA256,int(row.Required_Cap_Base_Fits),int(row.Required_Cap_Units))!=(expected,base,units):
            json_save(HERE/f'P541_{task}_Identity_Mismatch.json',dict(Task=task,Actual_Plan=plan,Actual_Caps=budget,
                      Authorized_Plan=expected,Authorized_Caps=[base,units],Status='Blocked_Before_Fit'))
            raise PermissionError(f'{task} recomputed native plan mismatches the user authorization')
        approval=dict(authorization='P539_S202_FULL_DATA_FITTING',task=task,plan_sha256=plan,
              authority_reference=f'{AUTHORITY.as_posix()} §§3,16 (SHA256 {authority_sha})',base_fit_cap=base,unit_cap=units)
        native.authorize(approval,task,plan,budget)
        path=APPROVALS/f'{task}.json'
        if path.is_file() and load(path)!=approval:
            raise PermissionError(f'Existing authorization document conflicts for {task}')
        json_save(path,approval)
        approvals.append(dict(**approval,Approval_File=relative(path),Approval_SHA256=sha(path),Status='Confirmed_Compliant'))
        order=list(data.labels.index)
        slot={rid:number for number,(_,held) in enumerate(folds,1) for rid in held}
        for i,rid in enumerate(order,1):
            members.append(dict(Task=task,Record_ID=rid,Group_B_ID=data.groups[rid],Full_Training_Order=i,
                  Development_Inner_Held=slot[rid],Evidence_Stratum=data.strata[rid],Measured_Input=data.baseline.notna()[rid]))
        verified[task]=dict(Plan_SHA256=plan,Caps=list(budget),Approval=relative(path),Approval_SHA256=sha(path),
                          Records=len(order),Group_B=len({data.groups[rid] for rid in order}))
        print(f'{task}: verified authorized plan {plan}; {len(order)} records; caps {base}/{units}',flush=True)
    full=dict(Authority_SHA256=authority_sha,Inputs=pins,Tasks=verified)
    if LOCK.is_file() and load(LOCK)!=full:
        raise ValueError('Existing P541 lock differs. Do not start any fit.')
    json_save(LOCK,full)
    output('P541_Protected_Input_Registry.csv',[dict(Path=path,SHA256=digest,Bytes=(ROOT/path).stat().st_size,
               Status='Confirmed_Compliant') for path,digest in sorted(pins.items())])
    output('P541_Task_Approval_Registry.csv',approvals)
    output('P546_S202_Training_Member_Registry.csv',members)


@contextmanager
def exclusive_task(path):
    with path.open('a+b') as handle:
        if path.stat().st_size==0:
            handle.write(b'P541')
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError('A task with this deployment identity is already open') from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


class DurableSplit(native.Split):
    """Native P539 data path. Only the operation cache storage is extended."""

    def __init__(self,data,stage,fold,train,held,store):
        super().__init__(data,stage,fold,train,held)
        self.store=store

    def reuse(self,kind,key,compute):
        if key not in self.cache:
            self.cache[key]=compute() if kind is None else self.store.operation(kind,key,compute)
        return self.cache[key]


def full_component(data,split,role,spec,extra_groups,folder):
    """P539 full fit with persisted support and estimator checkpoints."""
    x,z,columns,_,prep,prep_key,fit,held,target,target_key,state=split.prepared(spec,extra_groups)
    frame,_=split.feature_frame(spec)
    observed=stable.actual_observations(frame,data.extras[spec['Path']],fit,columns)
    prepared=pd.DataFrame(x,index=fit,columns=columns)
    support_key=native.signature((data.task,split.stage,role,spec,fit,held,columns,prep_key,
                   native.array_signature(x),native.array_signature(observed.to_numpy()),target_key,state))
    support=split.reuse('Support',support_key,lambda:stable.RobustSupport.fit(prepared,observed))
    supported,_=support.apply(prepared,observed,audit=False)
    x=np.ascontiguousarray(supported.to_numpy())
    key=native.estimator_key(data,split,role,spec,x,z,columns,support_key,fit,held,target_key,state)
    def fit_once():
        model=stable.h.model_for(spec,data.definitions,False,data.seed)
        model.fit(x,target.to_numpy())
        return model
    model=split.reuse('Estimator',key,fit_once)
    predictor=stable.StabilityPredictor(spec,prep,model,state,False,support,'mask_support')
    model_path,model_sha=stable.j.dump_model(predictor,folder/f'{role}.joblib')
    verify=stable.joblib.load(checked(ROOT/model_path,model_sha))
    _,scores,_=stable.m.predict(model,x,False)
    direct=stable.mechanisms.restore(spec,scores,data.baseline.loc[fit],state)
    replay,_=verify.predict(data.frames[spec['View']].loc[fit],data.extras[spec['Path']].loc[fit],
                            data.baseline.loc[fit],applicability=data.applicability)
    error=float(np.max(np.abs(replay-direct)))
    if not np.isfinite(error) or error>1e-10:
        raise ValueError('Reloaded component disagrees with its signed native matrix pipeline')
    receipt=dict(Role=role,Spec=spec,Fit_IDs=fit,Fit_Signature=key,Model_Path=model_path,Model_SHA256=model_sha,
              Features=columns,Input_Columns=prep['source_columns'],Extra_Columns=list(data.extras[spec['Path']].columns),
              Target_State=state,Support_Statistics=support.serialized(),Native_Matrix_Replay_Max_Abs_Error=error)
    json_save(folder/f'{role}.json',receipt)
    return receipt


def run_body(task,data,folds,plan,caps,folder,store):
    complete=folder/'deployment_manifest.json'
    if complete.is_file():
        prior=load(complete)
        if prior['Plan_SHA256']!=plan:
            raise ValueError('Completed full-roster artifact plan mismatch')
        for model in prior['Components'].values():
            checked(ROOT/model['Model_Path'],model['Model_SHA256'])
        if prior['Actual_Operations']!=dict(store.counts):
            raise ValueError('Completed full-roster artifact accounting differs')
        for event in store.events:
            if event['Status']=='Completed' and sha(store.checkpoint(event))!=event['Checkpoint_SHA256']:
                raise ValueError('Completed operation cache checksum differs')
        print(f'{task}: exact full-roster checkpoints reused; no new fits',flush=True)
        return
    menu=data.case['Menu']
    blocks=[]
    for number,(train,held) in enumerate(folds,1):
        part=DurableSplit(data,native.INNER,number,train,held,store)
        extras=part.extra_groups(menu)
        block=dict(Training_IDs=train,Validation_IDs=held,Results={})
        for index,spec in enumerate(menu,1):
            result=native.inner_entry(data,part,spec,extras)
            if (not np.isfinite(result['Prediction']).all() or not set(result['Prediction_IDs'])<=set(held)
                    or not set(result['Training_Used_IDs'])<=set(train)):
                raise ValueError('Nonfinite predictions or training-group crossover in S1 tape')
            block['Results'][spec['ID']]=result
            if index%20==0 or index==len(menu):
                print(f'{task}: fold {number} candidate {index}/{len(menu)}; cumulative fits {store.counts["Estimator"]}',flush=True)
        json_save(folder/f'deployment_inner_{number}.json',block)
        blocks.append(block)
    decisions,scores,integrated,_=stable.ancestor.regression_decisions(data.case,blocks,data.labels,data.groups,data.baseline)
    decision=decisions[native.TASKS[task][0]]
    json_save(folder/'selection.json',dict(Decision=decision,Native_Candidate_Scores=scores,Native_Integrated_Options=integrated))
    try:
        active=native.route(task,decision)
    except ValueError as exc:
        json_save(folder/'single_task_reevaluation_proposal.json',dict(Task=task,Plan_SHA256=plan,Reason=str(exc),
              Observed_Decision=decision,Status='Pending_Authorization',Final_Fit_Started=False,
              Proposal='Freeze Direct_Routed as a separate protocol; propose task-only nested Group-B evaluation of original units plus matched/unavailable strata; obtain separate fit and release approval. Keep the Conditional_Direct historical OOF unchanged.'))
        print(task,'identity hold',decision,flush=True)
        return
    part=DurableSplit(data,native.FULL,0,list(data.labels.index),[],store)
    specs={role:data.case['Registry'][cid] for role,cid in active.items()}
    extras=part.extra_groups(list(specs.values()))
    models={role:full_component(data,part,role,spec,extras,folder) for role,spec in specs.items()}
    json_save(complete,dict(Model_ID=f'V6_M07_S202_FULL_{task}_{plan[:12]}',Task=task,Plan_SHA256=plan,
                Historical_OOF_Identity=f'S202|{task}|S2_Fixed_Refit',Decision=decision,Components=models,
                Actual_Operations=dict(store.counts),Actual_Conservative_Units=sum(store.counts.values()),
                Reused_Cached_Operations_This_Execution=store.cache_hits,Recovered_Interrupted_Receipts=store.recovered,
                Raw_Endpoint_Replay='Missing_Evidence',Deployment_Status='Awaiting_P546_Real_Input_Equivalence',
                Original_Application_Binding_Changed=False))
    print(f'{task}: native full-roster fit completed {dict(store.counts)}',flush=True)


def execute(task):
    locked=load(LOCK)
    if sha(AUTHORITY)!=locked['Authority_SHA256']:
        raise PermissionError('Authority text differs from the training lock')
    for path,digest in locked['Inputs'].items():
        checked(ROOT/path,digest)
    row=locked['Tasks'][task]
    approval=load(checked(ROOT/row['Approval'],row['Approval_SHA256']))
    data,folds=native.inputs(task)
    plan,caps,*_=native.make_plan(data,folds)
    if (plan,*caps)!=EXPECTED[task] or (plan,list(caps))!=(row['Plan_SHA256'],row['Caps']):
        raise PermissionError('Recomputed P539 execution identity differs')
    native.authorize(approval,task,plan,caps)
    folder=RUN/task
    folder.mkdir(parents=True,exist_ok=True)
    context=native.signature((task,plan,list(caps),row['Approval_SHA256'],sha(LOCK)))
    with exclusive_task(folder/'execution.guard'):
        store=OperationStore(folder,context,caps)
        try:
            run_body(task,data,folds,plan,caps,folder,store)
        except Exception as exc:
            json_save(folder/'Execution_Error.json',dict(Task=task,Plan_SHA256=plan,Error=f'{type(exc).__name__}: {exc}',
                UTC=stamp(),Charged_Operations=dict(store.counts)))
            raise


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('operation',choices=('prepare','fit'))
    cli.add_argument('--task',choices=list(EXPECTED))
    args=cli.parse_args()
    with threadpool_limits(limits=1):
        if args.operation=='prepare':
            prepare()
        elif args.task is None:
            cli.error('--task is required for fit')
        else:
            execute(args.task)


if __name__=='__main__':
    main()
