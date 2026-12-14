"""Preserve the blocked release and spend one separately authorized fallback fit."""
import argparse
from collections import Counter
from shutil import copy2

from threadpoolctl import threadpool_limits

from p5b3_resume import (EXPECTED, HERE, LOCK, ROOT, RUN, DurableSplit, OperationStore,
                         checked, exclusive_task, full_component, json_save, load, native,
                         output, read, relative, sha, stamp, stable)

TASK='Delta_CY'
PLAN=EXPECTED[TASK][0]
ARCHIVE=HERE/'Blocked_For_Review_Snapshot'
AUTH=HERE/'Task_Authorizations/Delta_CY_Fallback_Supplement.json'
FOLDER=RUN/TASK
SUPPLEMENT=FOLDER/'Supplemental_Fallback_Only'
STAGE_INDEX='P5B3_Artifacts_SHA256.csv'
VERSIONED=(STAGE_INDEX,'P5B3_Final_Recovery_And_External_Report.md',
    'P545_Delta_CY_Full_Data_Recovery.csv','P542_Exact_Reuse_Execution_Registry.csv',
    'P546_S202_Protocol_Equivalence_Check.csv','P546_S202_Raw_Input_Runtime_Replay.csv',
    'P546_S202_Deployment_Manifest.json','P546_S202_Raw_Input_Evidence.json',
    'P547_S202_External_Eligibility.csv','P547_S202_External_Input_Lock.json',
    'P547_S202_External_Frozen_Inputs.json','P547_S202_External_Predictions.csv',
    'P547_S202_External_Prediction_Lock.json','P548_S202_External_Performance.csv',
    'P548_Matched_Baseline_Comparator.csv','P548_Common_Cohort_Comparison.csv',
    'P548_S202_External_Scoring_Receipt.json','P549_Final_12_Task_Model_Registry.csv',
    'P549_Final_12_Task_Research_Performance.csv','P549_Final_Research_External_Predictions.csv',
    'P549_Final_Research_External_Performance.csv','P550_Remaining_Optimization_Necessity.csv',
    'P551_Final_Model_Downstream_Consistency.csv','P551_Actual_Fit_Budget.csv',
    'P5B3_Final_Tests.log','p546_s202.py','p5b3_finalize.py','test_p549_integrity.py',
    'S202_Runs/Delta_CY/fit_operations.json','S202_Runs/Delta_CY/Execution_Error.json')


def snapshot():
    receipt=ARCHIVE/'Snapshot.json'
    if receipt.is_file():
        for item,digest in load(receipt)['Snapshots'].items():
            checked(ARCHIVE/item,digest)
        return
    index=read(HERE/STAGE_INDEX)
    if len(index)!=946 or not index.Path.is_unique:
        raise ValueError('Unexpected blocked-stage inventory')
    for row in index.itertuples(index=False):
        path=checked(ROOT/row.Path,row.SHA256)
        if path.stat().st_size!=int(row.Bytes):
            raise ValueError(f'Snapshot byte count mismatch {row.Path}')
    copies={}
    for name in VERSIONED:
        source=HERE/name
        if not source.is_file():
            continue
        destination=ARCHIVE/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        copy2(source,destination)
        copies[name]=sha(source)
        checked(destination,copies[name])
    json_save(receipt,dict(Snapshots=copies,Prior_Stage='BLOCKED_FOR_REVIEW',Prior_Manifest_Rows=946,
              Snapshot_UTC=stamp(),Original_Plan_SHA256=PLAN))
    print(f'Preserved blocked-stage bytes for {len(copies)} versioned files.',flush=True)


class NeedEstimator(Exception):
    def __init__(self,key):
        self.key=key


class FallbackCache:
    """Serve verified original artifacts or the single bound supplemental estimator."""
    def __init__(self,original,supplement=None,allowed_key=None):
        self.original,self.supplement,self.allowed_key=original,supplement,allowed_key
        self.reused=[]

    def operation(self,kind,key,compute):
        event=self.original.by_operation.get((kind,key))
        if event and event['Status']=='Completed':
            value,digest=self.original.open_checkpoint(event)
            self.reused.append(dict(Kind=kind,Key=key,Attempt=event['Attempt'],SHA256=digest))
            return value
        if kind!='Estimator':
            raise PermissionError(f'Missing signed {kind} result. Additional preprocessing is outside the supplement.')
        if self.supplement is None:
            raise NeedEstimator(key)
        if key!=self.allowed_key:
            raise PermissionError('Fallback estimator signature differs from the exact authorized operation')
        return self.supplement.operation(kind,key,compute)


def validate_authority():
    approval=load(AUTH)
    if (approval['Task'],approval['Plan_SHA256'],approval['Original_Task_Caps'],approval['Effective_Task_Caps'],
        approval['Additional_Base_Fits'],approval['Additional_Conservative_Units'])!=(TASK,PLAN,[152,183],[153,184],1,1):
        raise ValueError('Supplement authorization identity differs')
    checked(FOLDER/'fit_operations.json',approval['Original_Ledger_SHA256'])
    checked(FOLDER/'Primary.json',approval['Original_Primary_Receipt_SHA256'])
    checked(FOLDER/'selection.json',approval['Original_Selection_SHA256'])
    return approval


def supplemental_events():
    """Composite audit view. The original authorization and ledger remain independently intact."""
    if not AUTH.is_file():
        return []
    approval=validate_authority()
    path=SUPPLEMENT/'fit_operations.json'
    if not path.is_file():
        return []
    payload=load(path)
    if payload['Identity']!=native.signature(('Delta_CY_Fallback_Supplement',sha(AUTH))) or payload['Caps']!=[1,1]:
        raise ValueError('Supplement ledger does not bind this authorization')
    events=payload['Events']
    if len(events)>1 or any(row['Kind']!='Estimator' or row['Key']!=approval['Fallback_Fit_Signature'] for row in events):
        raise ValueError('Supplement contains an unauthorized operation')
    return [dict(**row,Supplemental=True) for row in events]


def event_checkpoint(folder,event):
    parent=SUPPLEMENT if event.get('Supplemental') else folder
    return parent/'Operation_Checkpoints'/f'{event["Attempt"]:04d}.checkpoint'


def fit():
    snapshot()
    frozen=load(LOCK)
    for name,digest in frozen['Inputs'].items():
        checked(ROOT/name,digest)
    data,folds=native.inputs(TASK)
    plan,caps,*_=native.make_plan(data,folds)
    if (plan,caps)!=(PLAN,(152,183)):
        raise PermissionError('Original P539 plan or approved base caps changed')
    locked=frozen['Tasks'][TASK]
    original_approval=load(checked(ROOT/locked['Approval'],locked['Approval_SHA256']))
    native.authorize(original_approval,TASK,plan,caps)
    context=native.signature((TASK,plan,list(caps),locked['Approval_SHA256'],sha(LOCK)))
    with exclusive_task(FOLDER/'execution.guard'):
        original=OperationStore(FOLDER,context,caps)
        if len(original.events)!=183 or original.counts['Estimator']!=152:
            raise PermissionError('Unexpected original operation totals')
        states=Counter((row['Kind'],row['Status']) for row in original.events)
        if states['Estimator','Completed']!=151 or states['Estimator','Interrupted']!=1:
            raise PermissionError('Original interrupted fit accounting differs')
        for row in original.events:
            if row['Status']=='Completed':
                checked(original.checkpoint(row),row['Checkpoint_SHA256'])
        decision=load(FOLDER/'selection.json')['Decision']
        active=native.route(TASK,decision)
        if active!={'Primary':'I016','Fallback':'I005'}:
            raise PermissionError('Original Conditional_Direct selection differs')
        selection_sha=sha(FOLDER/'selection.json')
        primary=load(FOLDER/'Primary.json')
        checked(ROOT/primary['Model_Path'],primary['Model_SHA256'])
        if primary['Spec']!=data.case['Registry'][active['Primary']]:
            raise PermissionError('Verified primary is not the original chosen primary')
        original_sha=sha(FOLDER/'fit_operations.json')
        primary_sha=sha(FOLDER/'Primary.json')
        for name,digest in (('fit_operations.json',original_sha),('Primary.json',primary_sha),('selection.json',selection_sha)):
            old=load(ARCHIVE/'Snapshot.json')['Snapshots'].get(f'S202_Runs/Delta_CY/{name}')
            if old and old!=digest:
                raise PermissionError(f'Original checkpoint differs from the blocked snapshot: {name}')
        if (FOLDER/'deployment_manifest.json').is_file():
            validate_authority()
            current=load(FOLDER/'deployment_manifest.json')
            if current['Components']['Primary']!=primary or len(supplemental_events())!=1:
                raise ValueError('Previously completed supplemented deployment differs')
            for item in current['Components'].values():
                checked(ROOT/item['Model_Path'],item['Model_SHA256'])
            print('Supplemented deployment already present. No fitting invoked.',flush=True)
            return
        specs={role:data.case['Registry'][cid] for role,cid in active.items()}
        probe=FallbackCache(original)
        split=DurableSplit(data,native.FULL,0,list(data.labels.index),[],probe)
        extras=split.extra_groups(list(specs.values()))
        try:
            full_component(data,split,'Fallback',specs['Fallback'],extras,FOLDER)
        except NeedEstimator as gate:
            estimator_key=gate.key
        else:
            raise PermissionError('Expected exactly one missing fallback estimator')
        approval=dict(Task=TASK,Plan_SHA256=PLAN,Protocol='Conditional_Direct',Fallback_Candidate='I005',
            Authority_Reference='Current user message “M07-P5-B3 ΔCY最后一次后备拟合及完整部署补充授权”, §1–12',
            Original_Authorization=locked['Approval'],Original_Authorization_SHA256=locked['Approval_SHA256'],
            Original_Task_Caps=[152,183],Effective_Task_Caps=[153,184],Effective_Stage_Caps=[701,853],
            Additional_Base_Fits=1,Additional_Conservative_Units=1,Fallback_Fit_Signature=estimator_key,
            Original_Ledger_SHA256=original_sha,Original_Primary_Receipt_SHA256=primary_sha,
            Original_Selection_SHA256=selection_sha,Reused_Preprocessing=probe.reused)
        if AUTH.is_file() and load(AUTH)!=approval:
            raise PermissionError('Existing supplement authorization differs')
        if not AUTH.is_file():
            json_save(AUTH,approval)
        store=OperationStore(SUPPLEMENT,native.signature(('Delta_CY_Fallback_Supplement',sha(AUTH))),(1,1))
        cache=FallbackCache(original,store,estimator_key)
        split=DurableSplit(data,native.FULL,0,list(data.labels.index),[],cache)
        fallback=full_component(data,split,'Fallback',specs['Fallback'],split.extra_groups(list(specs.values())),FOLDER)
        events=supplemental_events()
        if len(events)!=1 or events[0]['Status']!='Completed' or cache.reused!=probe.reused:
            raise ValueError('Full fallback receipt does not match the one authorized operation')
        validate_authority()
        totals=original.counts+Counter({'Estimator':1})
        json_save(FOLDER/'deployment_manifest.json',dict(Model_ID=f'V6_M07_S202_FULL_{TASK}_{PLAN[:12]}',Task=TASK,
            Plan_SHA256=PLAN,Historical_OOF_Identity=f'S202|{TASK}|S2_Fixed_Refit',Decision=decision,
            Components={'Primary':primary,'Fallback':fallback},Actual_Operations=dict(totals),
            Actual_Conservative_Units=sum(totals.values()),Supplement_Authorization=relative(AUTH),
            Supplement_Authorization_SHA256=sha(AUTH),Supplemental_Operations=1,Raw_Endpoint_Replay='Missing_Evidence',
            Deployment_Status='Awaiting_P546_Real_Input_Equivalence',Original_Application_Binding_Changed=False))
        print(f'Delta_CY fallback {fallback["Spec"]["ID"]}; one supplemental estimator; {totals["Estimator"]}/{sum(totals.values())} cumulative.',flush=True)


def retire_seals():
    snapshot()
    manifest=load(HERE/'P546_S202_Deployment_Manifest.json')
    if manifest['Tasks'][TASK]['Status']!='Equivalent_Released':
        raise ValueError('The new P546 release has not passed validation')
    prior=load(ARCHIVE/'Snapshot.json')['Snapshots']
    target=ARCHIVE/'Prior_Live_Seal_Receipts'
    target.mkdir(exist_ok=True)
    for name in ('P547_S202_External_Prediction_Lock.json','P548_S202_External_Scoring_Receipt.json'):
        file=HERE/name
        if (target/name).is_file():
            checked(target/name,prior[name])
        else:
            checked(file,prior[name]).rename(target/name)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('operation',choices=('snapshot','fit','retire-seals'))
    with threadpool_limits(limits=1):
        {'snapshot':snapshot,'fit':fit,'retire-seals':retire_seals}[cli.parse_args().operation]()
