"""Paired, fixed-menu information-source ablation on the unchanged V6 partitions."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import hashlib
import json
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             mean_absolute_error, r2_score, roc_auc_score)
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
ROOT = HERE.parents[4]
FROZEN = RESULTS / 'V6_Final_Frozen_Modeling_Data'
TARGETED = RESULTS / 'V6_Targeted_Model_Optimization'
PX = RESULTS / 'V6_Final_PX_BDE_Incremental_Modeling'
P1 = RESULTS / 'V6_Final_Model_Release_HC05_P1'
RUN = HERE / 'Runs'
PLAN = HERE / 'M04_Execution_Freeze.json'
ARMS = {'conditions_only': 'Conditions-only', 'molecular_only': 'Molecular-only', 'combined': 'Combined'}
TASKS = ('LOI', 'PHRR', 'THR', 'UL94_V0', 'Tg', 'TS_MPa', 'FS_MPa', 'Char_yield',
         'Delta_LOI', 'Delta_PHRR', 'Delta_THR', 'Delta_CY')
PROTOCOL = 'M04_Frozen_Compact_ExtraTrees_Fixed_v1'
COHORT = 'Primary_Group_B_Final'
ESTIMATOR = {'n_estimators': 48, 'max_depth': 6, 'min_samples_leaf': 3, 'max_features': 1.0, 'n_jobs': 1}
BOOT_REPS = 2000
BOOT_SEED = 401720


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def read(path):
    return pd.read_csv(path, dtype=str, encoding='utf-8-sig', keep_default_na=False)


def js(path):
    return Path(path).read_text(encoding='utf-8-sig')


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def csv_out(name, data):
    path = HERE / name
    temp = path.with_suffix('.tmp')
    pd.DataFrame(data).to_csv(temp, index=False, encoding='utf-8-sig', lineterminator='\n')
    temp.replace(path)


def scene(task):
    return 'Pred-C' if task.startswith('Delta_') else 'Pred-A'


def identity(task, arm):
    return {'Task': task, 'Arm': ARMS[arm], 'Model_ID': f'{PROTOCOL}|{task}|{arm}',
            'Scenario': scene(task), 'Cohort_ID': COHORT, 'Protocol_ID': PROTOCOL}


def feature_columns(entry, task):
    views = {arm: [col for col in entry['Arms'][f'{scene(task)}/compact/{arm}']['columns']
                   if not re.search(r'_RDKit_(Kappa[123]|Phi)$', col, flags=re.I)] for arm in ARMS}
    c, m, a = (set(views[name]) for name in ARMS)
    assert len(c | m) == len(a) and c|m == a
    assert all(len(value) == len(set(value)) for value in views.values())
    assert not any(re.search(r'RDKit|morgan|MACCS|fingerprint|Structure_Has_', col, re.I) for col in c)
    assert not any(re.search(r'FR_Theoretical|Loading|Temperat|Cure_Temp|Preparation|Flux|Thickness|Mass_Share|_Rate_', col, re.I) for col in m)
    assert not any(re.search(r'BDE|EP_matrix|Baseline|Record_ID|Group_B_ID|Reference|Synergy', col, re.I) for col in a)
    assert {'FR_Theoretical_P_wtPct','FR_Theoretical_N_over_P_Atomic','FR_Share_Entropy','FR_Share_Simpson'} <= c
    return views


def partition_members(folds, task, part):
    scoped = folds[folds.Task.eq(task)]
    map_group = part.Group_B_ID
    assert scoped.Record_ID.map(map_group).eq(scoped.Group_B_ID).all()
    partitions = []
    outer_ids = []
    for outer in range(1, 6):
        block = scoped[scoped.Outer_Fold.eq(str(outer))]
        outer_train = set(block.loc[block.Split_Role.eq('outer_train'), 'Record_ID'])
        for inner in range(6):
            labels = ('outer_train', 'outer_test') if not inner else ('inner_train', 'inner_validation')
            selection = block[block.Inner_Fold.eq(str(inner) if inner else '')]
            train, held = (sorted(selection[selection.Split_Role.eq(label)].Record_ID) for label in labels)
            assert set(selection.Split_Role) == set(labels)
            assert len(train) == len(set(train)) and len(held) == len(set(held))
            assert not set(train)&set(held) and not set(map_group.loc[train])&set(map_group.loc[held])
            assert set(train).union(held) == (outer_train if inner else set(part.index))
            if task == 'UL94_V0':
                assert set(part.loc[train,'Target']) == set(part.loc[held,'Target']) == {0,1}
            if not inner:
                outer_ids.extend(held)
            partitions.append((outer, inner, train, held))
    assert len(outer_ids) == part.shape[0] and len(set(outer_ids)) == part.shape[0]
    return partitions


def inputs():
    index = read(P1 / 'Final_HC05_P1_Artifacts_SHA256.csv').set_index('Path', verify_integrity=True)
    core = {key: FROZEN / path for key, path in (
        ('Schema','V6_Final_Feature_Matrix_Schema.json'),('Matrix','V6_Final_Feature_Matrices.npz'),
        ('Eligibility','V6_Final_Task_Eligibility.csv'),('Folds','V6_Final_Fold_Membership.csv'))}
    hashed = {rel(path): digest(path) for path in core.values()}
    assert all(index.at[path,'SHA256']==checksum for path,checksum in hashed.items())
    schema = json.loads(js(core['Schema']))['Tasks']
    folds = read(core['Folds']).query('Analysis_Set == @COHORT')
    eligibility = read(core['Eligibility']).query('Formal_Admission == "Yes"')
    assert len(eligibility)==4186 and eligibility.Group_B_ID.nunique()==121
    by_task = {}
    with np.load(core['Matrix'],allow_pickle=False) as source:
        for task in TASKS:
            entry = schema[task]
            claims = eligibility[eligibility.Task.eq(task)].set_index('Record_ID',verify_integrity=True)
            main = entry['Row_Indexes']['main']
            identifiers = [entry['Record_ID'][i] for i in main]
            assert set(identifiers)==set(claims.index) and len(identifiers)==len(claims)
            part = claims.loc[identifiers,['Group_B_ID','Target_Usable','Pred_B_Eligible']].copy()
            part['Target'] = pd.to_numeric(part.pop('Target_Usable'),errors='raise')
            assert part.Group_B_ID.eq(pd.Series(np.asarray(entry['Group_B_ID'])[main],index=part.index)).all()
            assert np.allclose(part.Target, np.asarray(entry['Target'],dtype=float)[main], atol=1e-10,rtol=1e-12)
            cols = feature_columns(entry,task)
            full = pd.DataFrame(source[task][main],index=identifiers,columns=entry['Columns'])
            views = {arm:full[columns].copy() for arm,columns in cols.items()}
            assert all(not np.isinf(a.to_numpy()).any() for a in views.values())
            by_task[task]=(part,views,partition_members(folds,task,part))
    return by_task,hashed


def freeze(by_task, hashed):
    policy={'Protocol_ID':PROTOCOL,'Cohort_ID':COHORT,'Scope':'Independent fixed diagnostic; no tuned channel or champion choice',
            'Estimator':ESTIMATOR,'Fold_Schedule':'25 existing inner fixed diagnostics plus 5 unchanged outer held fits/task/arm',
            'Seed_Rule':'41000 + 100*Outer + Inner, same in all arms and tasks',
            'Bootstrap':{'Group_Draws':BOOT_REPS,'Seed':BOOT_SEED,'Units':'Paired Group-B; fixed OOF only'},
            'Counted_Units':'One median imputer and one estimator per unique task/arm/split, charged before fit',
            'Fit_Units_Maximum':2160,'Preprocessor':'SimpleImputer median, fit train-only; all-empty train columns retain zero sentinel',
            'Stability':'Exclude Kappa1/2/3 and Phi for every material role; identical rule across arms',
            'Clinical_Output':'Regression original scale; UL94 raw positive probability and threshold 0.5',
            'Stop':'Fail closed on any input hash, group, coverage, fit-count, or nonfinite discrepancy', 'Inputs':hashed,
            'Runner_SHA256':digest(Path(__file__)),
            'Tasks':{task:{'Scenario':scene(task),'Arms':{arm:list(a.columns) for arm,a in views.items()},
                           'Records':len(part),'Groups':part.Group_B_ID.nunique(), 'Splits':splits}
                     for task,(part,views,splits) in by_task.items()}}
    if PLAN.exists() and json.loads(js(PLAN))!=json.loads(json.dumps(policy)):
        raise ValueError('Frozen M04 recipe differs; existing checkpoints cannot be reused')
    if not PLAN.exists():
        save(PLAN,policy)
    fit_count=sum(len(arms)*len(splits)*2 for _,arms,splits in by_task.values())
    assert fit_count==policy['Fit_Units_Maximum']


def run_partition(task, arm, part, frame, split, plan_hash):
    outer,inner,train,held=split
    folder=RUN / task / arm / f'outer_{outer}' / f'split_{inner}'
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/'result.json'
    ledger=folder/'fit_events.json'
    expected={'Freeze_SHA256':plan_hash,'Outer_Fold':outer,'Inner_Fold':inner,'Train':train,'Held':held}
    if receipt.exists():
        current=json.loads(js(receipt))
        assert expected=={k:current[k] for k in expected}
        assert json.loads(js(ledger))['Units']==2
        assert not current['Model_Path'] or digest(ROOT/current['Model_Path'])==current['Model_SHA256']
        return
    if ledger.exists():
        raise ValueError(f'Charged incomplete fit {task}/{arm}/{outer}/{inner}; no automatic duplicate')
    save(ledger,{'Units':1,'Current':'Median_Imputer_Charged'})
    imputer=SimpleImputer(strategy='median',keep_empty_features=True)
    x_train=imputer.fit_transform(frame.loc[train])
    x_held=imputer.transform(frame.loc[held])
    seed=41000+100*outer+inner
    classified=task=='UL94_V0'
    save(ledger,{'Units':2,'Current':'Estimator_Charged'})
    model=(ExtraTreesClassifier if classified else ExtraTreesRegressor)(random_state=seed,**ESTIMATOR)
    model.fit(x_train,part.loc[train,'Target'])
    score=model.predict_proba(x_held)[:,1] if classified else model.predict(x_held)
    prediction=(score>=.5).astype(int) if classified else score
    assert np.isfinite(score).all() and np.isfinite(prediction).all()
    payload=folder/'model.joblib'
    if not inner:
        temp=payload.with_suffix('.tmp')
        joblib.dump({'Preprocessor':imputer,'Estimator':model,'Input_Columns':list(frame.columns),'Scope':identity(task,arm)},temp,compress=3)
        temp.replace(payload)
    save(receipt,expected | {'Prediction':prediction.tolist(),'Score':score.tolist(),'Seed':seed,
         'Model_Path':rel(payload) if not inner else '', 'Model_SHA256':digest(payload) if not inner else ''})


def metric(task, df):
    y,p=df.Target,df.Prediction
    if task=='UL94_V0':
        return dict(Primary_Metric='Macro-F1',Primary=f1_score(y,p,average='macro',labels=[0,1],zero_division=0),
                    Balanced_Accuracy=balanced_accuracy_score(y,p),AP=average_precision_score(y,df.Score),
                    ROC_AUC=roc_auc_score(y,df.Score),Brier=brier_score_loss(y,df.Score))
    absolute=(y-p).abs()
    return dict(Primary_Metric='R2',Primary=r2_score(y,p),MAE=mean_absolute_error(y,p),
                RMSE=float(np.sqrt(np.square(y-p).mean())), Equal_Group_MAE=absolute.groupby(df.Group_B_ID).mean().mean())


def grouped_delta(task,left,right,seed=BOOT_SEED,reps=BOOT_REPS):
    mids=['Record_ID','Group_B_ID','Outer_Fold','Target']
    both=left[mids+['Prediction']].merge(right[mids+['Prediction']],on=mids,validate='one_to_one',suffixes=('_a','_b'))
    assert len(both)==len(left)==len(right)
    rng=np.random.default_rng(seed)
    grouped=list(both.groupby('Group_B_ID',sort=True))
    draw=rng.integers(0,len(grouped),size=(reps,len(grouped)))
    if task=='UL94_V0':
        def counts(block,pred):
            return np.bincount((2*block.Target+block[pred]).astype(int),minlength=4)
        def macro(agg):
            negative,fp,fn,positive=agg.T
            return .5*(2*negative/np.maximum(2*negative+fp+fn,1)+2*positive/np.maximum(2*positive+fp+fn,1))
        bootstrap=[]
        for prefix in ('a','b'):
            values=np.asarray([counts(block,'Prediction_'+prefix) for _,block in grouped])
            bootstrap.append(macro(values[draw].sum(axis=1)))
        deltas=bootstrap[1]-bootstrap[0]
        additional={}
    else:
        def moments(g):
            y=g.Target
            return [len(g),y.sum(),np.square(y).sum(),*(np.square(y-g['Prediction_'+i]).sum() for i in ('a','b')),
                    ((y-g.Prediction_b).abs()-(y-g.Prediction_a).abs()).mean()]
        values=np.asarray([moments(g) for _,g in grouped])
        n,total,squared,sse_a,sse_b,mae=values[draw].sum(axis=1).T
        tss=squared-total**2/n
        deltas=(sse_a-sse_b)/np.where(tss>1e-12,tss,np.nan)
        lo,hi=np.quantile(mae/draw.shape[1],[.025,.975])
        additional={'Delta_Equal_Group_MAE':values[:,5].mean(),'Equal_Group_MAE_CI95_Lower':lo,'Equal_Group_MAE_CI95_Upper':hi}
    lo,hi=np.nanquantile(deltas,[.025,.975])
    return dict(Delta_Primary_CI95_Lower=lo,Delta_Primary_CI95_Upper=hi,Valid_Bootstrap_Draws=int(np.isfinite(deltas).sum()),**additional)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['freeze','fit'])
    ns=parser.parse_args()
    data,hashes=inputs()
    freeze(data,hashes)
    if ns.phase=='freeze':
        print('Frozen 2160 counted M04 fit units; 1080 Group-B partitions',flush=True)
        return
    plan_hash=digest(PLAN)
    for task,(part,views,splits) in data.items():
        jobs=[(task,arm,part,frame,split,plan_hash) for arm,frame in views.items() for split in splits]
        with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda args:run_partition(*args),jobs))
        print(f'Completed {task}: three arms × 30 exact frozen partitions',flush=True)


if __name__=='__main__':
    main()
