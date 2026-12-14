"""Frozen, group-aware reliability diagnostics, separate from released models."""

import csv
import hashlib
import json
import math
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, r2_score, roc_auc_score)
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RESULTS = HERE.parent.parent
FROZEN = RESULTS / 'V6_Final_Frozen_Modeling_Data'
P1 = RESULTS / 'V6_Final_Model_Release_HC05_P1'
ARCHIVE = ROOT / 'results/scientific_validation/FINAL_grouping_sensitivity_5x5'
TASKS = ('LOI', 'PHRR', 'THR', 'UL94_V0', 'Tg', 'TS_MPa', 'FS_MPa', 'Char_yield', 'Delta_LOI',
         'Delta_PHRR', 'Delta_THR', 'Delta_CY')
CORE = TASKS[:4]
MAJOR = TASKS[:7]
SEED = 2026120705
NULL_REPEATS = 999
ALPHA = 12.0
REPEATS = 5
SIZES = (.25, .50, .75, 1.)
FROZEN_SET = 'Primary_Group_B_Final'
RIDGE_ID = 'M05_Ridge_Alpha12_FixedSmallProspective'
ROLES = ('Main', 'Co', 'Curing')
DESCRIPTORS = ('MolWt', 'LogP', 'TPSA', 'HBD', 'HBA', 'FractionCSP3', 'RingCount')
CORE_FIELDS = {'Loading_wtPct', 'Loading_Unknown', 'Thickness_mm', 'Heat_Flux_kW_m2', 'Cure_Temp_C',
    'Reactive_Resin_Mass_Fraction_wtPct', 'Main_FR_Mass_Share', 'Co_FR_Mass_Share', 'FR_Theoretical_P_wtPct',
    'FR_Theoretical_N_wtPct', 'FR_Theoretical_S_wtPct', 'FR_Theoretical_B_wtPct', 'FR_Theoretical_Si_wtPct',
    'FR_Share_Entropy', 'FR_Share_Simpson', 'Dual_FR_Present', 'Reactive_Resin_Replacement'} | {
        f'{role}_{state}' for role in ROLES for state in ('Present', 'Absent', 'Structure_Unknown', 'Presence_Unknown')
    } | {f'{role}_RDKit_{name}' for role in ROLES for name in DESCRIPTORS}


def rel(path):
    return path.relative_to(ROOT).as_posix()


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')


def js(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(name, rows):
    dest = HERE / name
    temporary = dest.with_suffix('.tmp')
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(temporary, index=False, encoding='utf-8-sig', lineterminator='\n')
    temporary.replace(dest)


def dump(name, obj):
    dest = HERE / name
    temp = dest.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(dest)


def scene(task):
    return 'Pred-C' if task.startswith('Delta_') else 'Pred-A'


def classifier(task):
    return task == 'UL94_V0'


def scoped(task, model, protocol, cohort=FROZEN_SET, scenario=None):
    return dict(Task=task, Model_ID=model, Scenario=scenario or scene(task), Cohort_ID=cohort, Protocol_ID=protocol)


def metrics(task, y, p, g, probabilities=None):
    y, p, g = np.asarray(y), np.asarray(p), np.asarray(g)
    out = {'N': len(y), 'Group_Count': len(set(g))}
    if classifier(task):
        out.update(Macro_F1=f1_score(y, p, labels=[0, 1], average='macro', zero_division=0),
                   Balanced_Accuracy=balanced_accuracy_score(y, p) if len(set(y)) == 2 else np.nan)
        for key, a, b in [('TN', 0, 0), ('FP', 0, 1), ('FN', 1, 0), ('TP', 1, 1)]:
            out[key] = int(np.sum((y == a) & (p == b)))
        if probabilities is not None:
            out['Brier'] = brier_score_loss(y, probabilities)
            if len(set(y)) == 2:
                out['AP'] = average_precision_score(y, probabilities)
                out['ROC_AUC'] = roc_auc_score(y, probabilities)
    else:
        error = np.abs(y-p)
        out.update(R2=r2_score(y, p, force_finite=False) if len(y) > 1 and np.unique(y).size > 1 else np.nan,
                   MAE=error.mean(), RMSE=np.sqrt(np.square(error).mean()),
                   Equal_Group_MAE=pd.Series(error).groupby(g).mean().mean())
    out['Primary'] = out['Macro_F1' if classifier(task) else 'R2']
    return out


def frozen_inputs():
    table = read(FROZEN / 'V6_Final_Task_Eligibility.csv').query('Formal_Admission == "Yes"')
    membership = read(FROZEN / 'V6_Final_Fold_Membership.csv').query('Analysis_Set == @FROZEN_SET')
    held = membership.query('Split_Role == "outer_test"')[['Task', 'Record_ID', 'Group_B_ID', 'Outer_Fold']]
    truth = table.merge(held, on=['Task', 'Record_ID', 'Group_B_ID'], validate='one_to_one')
    truth['Target'] = truth.Target_Usable.astype(float)
    assert len(table) == len(truth) == 4186 and truth.Group_B_ID.nunique() == 121
    assert truth.groupby(['Task', 'Group_B_ID']).Outer_Fold.nunique().eq(1).all()
    return truth, membership


def feature_list(meta, task):
    allowed = meta['Arms'][scene(task) + '/compact/combined']['columns']
    use = [c for c in allowed if c in CORE_FIELDS]
    assert 'Loading_wtPct' in use and any('_RDKit_' in s for s in use)
    assert not any('baseline' in s.casefold() or 'bde' in s.casefold() or 'kappa' in s.casefold() for s in use)
    return use


def matrices():
    spec = js(FROZEN / 'V6_Final_Feature_Matrix_Schema.json')['Tasks']
    archive = np.load(FROZEN / 'V6_Final_Feature_Matrices.npz', allow_pickle=False)
    result = {}
    for task in MAJOR:
        meta = spec[task]
        names = feature_list(meta, task)
        ix = [meta['Columns'].index(c) for c in names]
        result[task] = pd.DataFrame(archive[task][:, ix], index=meta['Record_ID'], columns=names)
    return result


def freeze(x):
    core_partitions = len(CORE) * 5
    maximum_lc = len(MAJOR) * 5 * ((len(SIZES)-1)*REPEATS + 1)
    fields = [FROZEN / name for name in ('V6_Final_Fold_Membership.csv','V6_Final_Task_Eligibility.csv',
                 'V6_Final_Feature_Matrix_Schema.json','V6_Final_Feature_Matrices.npz')]
    fields += [P1 / 'P108_Final_Research_OOF.csv', P1 / 'P104_Deployment_Model_Registry.csv']
    plan = {'Protocol_ID': 'M05_GroupB_Diagnostics_v1', 'Existing_Fold_Set': FROZEN_SET,
            'Inputs': {rel(path): sha(path) for path in fields}, 'Runner_SHA256': sha(Path(__file__)),
            'Tasks': list(TASKS), 'Training_Only_Preprocessing': 'Per-feature finite median then centered scaled RMS on training; all missing trains use designated zero, scale one.',
            'Input_Order': {t: list(frame.columns) for t, frame in x.items()}, 'Ridge_Alpha': ALPHA,
            'Classification': 'Squared-error Ridge binary surrogate, threshold 0.5, output margin uncalibrated',
            'Seed': SEED, 'Y_Diagnostic_Repeats': NULL_REPEATS, 'Learning_Curve_Replicates': REPEATS,
            'Learning_Curve_Group_Fractions': SIZES, 'Expected_Max': {'Dummy_Train_Statistics': 145,
                'Y_Logical_Coefficient_Fits': core_partitions*(NULL_REPEATS+1), 'Y_Shared_Preprocess_Fits': core_partitions,
                'Y_Numerical_Multi_RHS_Solves': core_partitions, 'LC_Coefficient_Fits': maximum_lc,
                'LC_Preprocess_Fits': maximum_lc},
            'Group_Null': 'Not_Executed_Inferential; Group-B outcome vectors and experimental condition roles lack an established exchangeability or symmetry contract.',
            'Exploratory_Perturbation': 'Whole training-group symmetric reflections around record-weighted training-fold mean (regression) or group-wise binary complement (classification). Same Group-B sign for a repetition across outer partitions. Never resample validation labels. Raw tail fraction is descriptive only, no p-values.',
            'Stop': 'No ranking, adaptation, repairs using outer labels, cross-group overlap, or exceeding the frozen maximum.'}
    path = HERE / 'M05_Execution_Protocol.json'
    if path.exists():
        assert js(path) == json.loads(json.dumps(plan)), 'M05 configuration changed after freeze'
    else:
        dump(path.name, plan)
    return plan


def supervised_source(entry):
    source = entry.Source_OOF
    if source.startswith('['):
        source, = json.loads(source)
    scores = read(ROOT / source).query('Task == @entry.Task')
    if entry.Scenario == 'Pred-B':
        scores = scores.query('Cohort == "Paired_Approved_Preknown" and Arm == "B"')
        cohort = 'Paired_Approved_Preknown'
    elif entry.Archived_ID:
        name = entry.Archived_ID.split('|')[-1]
        scores = scores.query('Arm == @name and Part == "Outer" and Protocol == @name')
        cohort = FROZEN_SET
    else:
        cohort = FROZEN_SET
    assert len(scores) == int(float(entry.Train_Count)) and scores.Record_ID.is_unique
    return scores, cohort, source


def aligned(scores, truth):
    joined = scores.merge(truth[['Task','Record_ID','Group_B_ID','Target']], on=['Task','Record_ID','Group_B_ID'],
                          suffixes=('', '_Frozen'), validate='one_to_one')
    assert len(joined) == len(scores)
    assert np.allclose(joined.Target.astype(float), joined.Target_Frozen.astype(float), atol=1e-10, rtol=1e-12)
    assert joined.groupby('Group_B_ID').Outer_Fold.nunique().eq(1).all()
    return joined


def dummy(truth):
    collection, references = {}, []
    for task, rows in truth.groupby('Task'):
        collection[(task,FROZEN_SET)] = rows
    research = read(P1/'P108_Final_Research_OOF.csv')
    scenes = read(P1/'P102_Research_Model_Scenario_Registry.csv').set_index('Task')
    app = read(P1/'P104_Deployment_Model_Registry.csv').query('Binding_Role == "Active_Application_Binding" and Status == "Released"')
    for task, scores in research.groupby('Task'):
        rows = aligned(scores, truth)
        assert set(zip(rows.Record_ID, rows.Outer_Fold)) == set(zip(collection[task,FROZEN_SET].Record_ID, collection[task,FROZEN_SET].Outer_Fold))
        references.append((scoped(task, scores.Model_ID.iloc[0], 'Frozen_Research_Outer_Protocol', scenario=scenes.at[task,'Scenario']),
                           rows, rel(P1/'P108_Final_Research_OOF.csv'), 'Research_Archived_Outers'))
    for entry in app.itertuples():
        scores, cohort, source = supervised_source(entry)
        rows = aligned(scores, truth)
        if cohort == FROZEN_SET:
            assert set(zip(rows.Record_ID, rows.Outer_Fold)) == set(zip(collection[entry.Task,cohort].Record_ID, collection[entry.Task,cohort].Outer_Fold))
        else:
            collection[entry.Task,cohort] = rows
        product = scoped(entry.Task,entry.Model_ID,'Published_Application_Original_OOF_Reference',cohort,entry.Scenario)
        primary = reference_metrics(entry.Task, rows)['Primary']
        assert np.isclose(primary, float(entry.Reference_Pooled), atol=1e-10,rtol=1e-12)
        references.append((product, rows, source, 'Historical_Protocol_Reference_For_Released_Application'))
    predictions, all_metrics, compared = [], [], []
    for (task,cohort), rows in collection.items():
        local = rows.copy()
        local['Target'] = local.Target.astype(float)
        scenario = 'Pred-B' if cohort != FROZEN_SET else scene(task)
        for fold, held in local.groupby('Outer_Fold'):
            train = local[local.Outer_Fold.ne(fold)]
            assert not set(train.Group_B_ID) & set(held.Group_B_ID)
            y = train.Target.to_numpy()
            methods = [('Train_Mean',float(y.mean()),None),('Train_Median',float(np.median(y)),None)]
            if classifier(task):
                prior = float(y.mean())
                methods = [('Train_Prior_And_Majority', float(prior>.5), prior)]
            for kind, pred, score in methods:
                identity = scoped(task,'M05_Dummy_'+kind,'Dummy_TrainFold_Only_v1',cohort,scenario)
                rows_out = held[['Record_ID','Group_B_ID','Outer_Fold','Target']].assign(**identity,Prediction=pred,
                    Score=score,Method=kind,Train_Records=len(train), Train_Groups=train.Group_B_ID.nunique(),
                    Probability_Basis='Train class prior; label from deterministic majority; tie class 0' if classifier(task) else '')
                predictions.append(rows_out)
    detailed = pd.concat(predictions,ignore_index=True)
    for (task, cohort, kind), rows in detailed.groupby(['Task','Cohort_ID','Method']):
        labels = ['Pooled_OOF', *sorted(rows.Outer_Fold.unique())]
        for label in labels:
            q = rows if label == 'Pooled_OOF' else rows[rows.Outer_Fold.eq(label)]
            stats = metrics(task,q.Target,q.Prediction,q.Group_B_ID,q.Score if classifier(task) else None)
            all_metrics.append({**{x:q[x].iloc[0] for x in ('Task','Cohort_ID','Model_ID','Scenario','Protocol_ID')},
                                'Scope':label,'Method':kind,**stats})
    for identity, scores, source, status in references:
        task,cohort = identity['Task'],identity['Cohort_ID']
        q = detailed[(detailed.Task == task)&(detailed.Cohort_ID==cohort)&(detailed.Method!='Train_Median')]
        matched = scores.merge(q[['Record_ID','Group_B_ID','Outer_Fold','Target','Prediction','Score','Model_ID']],
            on=['Record_ID','Group_B_ID','Outer_Fold'],suffixes=('', '_Dummy'),validate='one_to_one')
        assert len(matched)==len(scores)==len(q)
        assert np.allclose(matched.Target.astype(float),matched.Target_Dummy.astype(float))
        for label in ['Pooled_OOF', *sorted(matched.Outer_Fold.unique())]:
            part = matched if label=='Pooled_OOF' else matched[matched.Outer_Fold.eq(label)]
            m = reference_metrics(task,part)
            d = metrics(task,part.Target.astype(float),part.Prediction_Dummy,part.Group_B_ID,
                        part.Score_Dummy if classifier(task) else None)
            compared.append({**identity,'Scope':label,'Reference_Type':status,'Archived_OOF_Source':source,
                'Dummy_Model_ID':part.Model_ID_Dummy.iloc[0] if 'Model_ID_Dummy' in part else 'M05_Dummy_'+('Train_Prior_And_Majority' if classifier(task) else 'Train_Mean'),
                **{'Model_'+k:v for k,v in m.items()},**{'Dummy_'+k:v for k,v in d.items()},
                'Gain_Over_Dummy_Primary':m['Primary']-d['Primary']})
    write('M05_Dummy_OOF.csv',detailed)
    write('M05_Dummy_Metrics.csv',all_metrics)
    write('M05_Dummy_Model_Comparison.csv',compared)
    return sum(5*(1 if classifier(task) else 2) for task,_ in collection)


def reference_metrics(task, rows):
    probability = None
    if classifier(task) and 'Score_Kind' in rows and rows.Score_Kind.str.contains('probability',case=False).all():
        probability = rows.Score.astype(float)
    return metrics(task,rows.Target.astype(float),rows.Prediction.astype(float),rows.Group_B_ID,probability)


def train_transform(train, held):
    t, h = np.asarray(train,dtype=float), np.asarray(held,dtype=float)
    assert t.ndim == h.ndim == 2 and t.shape[1] == h.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        center = np.nanmedian(np.where(np.isfinite(t), t, np.nan), axis=0)
    center = np.where(np.isfinite(center), center, 0.)
    t = np.where(np.isfinite(t), t, center)
    h = np.where(np.isfinite(h), h, center)
    mu, std = t.mean(axis=0), t.std(axis=0)
    std = np.where(std>1e-12,std,1.)
    return (t-mu)/std, (h-mu)/std


def ridge(train, held, y):
    """Each target column has independent coefficients at a common fixed penalty."""
    inputs, values = train_transform(train, held)
    y = np.asarray(y,dtype=float)
    intercept = y.mean(axis=0)
    gram = inputs.T @ inputs + ALPHA * np.eye(inputs.shape[1])
    fitted = np.linalg.solve(gram, inputs.T @ (y-intercept))
    return values @ fitted + intercept


def check_folds(truth, membership, task):
    local = truth[truth.Task.eq(task)].set_index('Record_ID', drop=False).sort_index()
    for fold, held in local.groupby('Outer_Fold'):
        marked = membership[membership.Task.eq(task)&membership.Outer_Fold.eq(fold)&membership.Inner_Fold.eq('')]
        train = local[local.Outer_Fold.ne(fold)]
        assert set(marked[marked.Split_Role.eq('outer_train')].Record_ID)==set(train.Record_ID)
        assert set(marked[marked.Split_Role.eq('outer_test')].Record_ID)==set(held.Record_ID)
        assert not set(train.Group_B_ID)&set(held.Group_B_ID)
        yield fold,train,held


def primary_many(task,y,p):
    y = np.asarray(y,dtype=float)
    if not classifier(task):
        sst = ((y-y.mean())**2).sum()
        assert sst > 0
        return 1-((y[:,None]-p)**2).sum(axis=0)/sst
    predicted = p>=.5
    actual = y[:,None]==1.
    tp = np.sum(predicted & actual,axis=0)
    tn = np.sum(~predicted & ~actual,axis=0)
    mis = np.sum(predicted != actual,axis=0)
    tot_pos = 2*tp+mis
    tot_neg = 2*tn+mis
    return .5*(np.divide(2*tp,tot_pos,out=np.zeros_like(tp,dtype=float),where=tot_pos>0)+
               np.divide(2*tn,tot_neg,out=np.zeros_like(tn,dtype=float),where=tot_neg>0))


def disturbances(task, y, signs):
    if classifier(task):
        return .5 + signs*(y[:,None]-.5)
    centre = y.mean()
    return centre + signs*(y[:,None]-centre)


def randomization(truth,membership,x):
    per_rep,per_fold,gate,group_table = [],[],[],[]
    repetitions = NULL_REPEATS+1
    for idx, task in enumerate(CORE):
        local = truth[truth.Task.eq(task)]
        sign_groups = sorted(local.Group_B_ID.unique())
        task_seed = SEED+1000*idx
        seeds = [task_seed+j for j in range(repetitions)]
        rng = np.ones((len(sign_groups),repetitions),dtype=np.int8)
        for rep in range(1,repetitions):
            rng[:,rep] = np.random.default_rng(seeds[rep]).choice([-1,1],size=len(sign_groups))
        signs = pd.DataFrame(rng,index=sign_groups)
        for g, p in local.groupby('Group_B_ID'):
            group_table.append({**scoped(task,RIDGE_ID,'M05_Group_Exchangeability_Assessment_v1'),
                'Group_B_ID':g,'Rows':len(p),'DOI_Count':p.DOI.nunique(),'Planned_Conditions_Count':p.Conditions_JSON.nunique(),
                'Source_Count':p.Reference.nunique(),'Distinct_Material_Roles':p.Role.nunique(),
                'Named_Baselines':p.loc[p.Baseline_Record_ID.ne(''),'Baseline_Record_ID'].nunique(),
                'Positive_Class_Rows':p.Target.eq(1).sum() if classifier(task) else None})
        for fold, tr, he in check_folds(truth,membership,task):
            sizes = tr.groupby('Group_B_ID').size().value_counts().sort_index()
            gate.append({**scoped(task,RIDGE_ID,'M05_Group_Exchangeability_Assessment_v1'),
                'Outer_Fold':fold,'Training_Group_Count':tr.Group_B_ID.nunique(),
                'Training_Group_Size_Histogram_JSON':json.dumps({int(k):int(v) for k,v in sizes.items()}),
                'Same_Size_Pairs_Count':sum(math.comb(int(v),2) for v in sizes),
                'Training_Unique_Conditions':tr.Conditions_JSON.nunique(),'Train_Named_Baseline_Rows':int(tr.Baseline_Record_ID.ne('').sum()),
                'Strict_Test_Status':'Not_Executed_Exchangeability_Not_Established',
                'Why':'Equal cardinality does not establish joint outcome symmetry conditional on varying method, roles or shared control.'})
            y = tr.Target.to_numpy()
            noisy = disturbances(task,y,signs.loc[tr.Group_B_ID].to_numpy())
            assert np.array_equal(noisy[:,0],y) or np.allclose(noisy[:,0],y,rtol=0,atol=1e-12)
            noisy[:,0]=y
            p = ridge(x[task].loc[tr.Record_ID], x[task].loc[he.Record_ID], noisy)
            score = primary_many(task,he.Target,p)
            for rep,val in enumerate(score):
                per_fold.append({**scoped(task,RIDGE_ID,'M05_Exploratory_Group_Perturbation_v1'),
                                 'Outer_Fold':fold,'Replicate':rep,'Seed':seeds[rep],'Primary':val,
                                 'Train_Records':len(tr),'Train_Groups':tr.Group_B_ID.nunique(),
                                 'Held_Records':len(he),'Held_Groups':he.Group_B_ID.nunique(),
                                 'Modified_Train_Groups':int((signs.loc[tr.Group_B_ID.unique(),rep]<0).sum()),
                                 'Perturbed_Class_Support':int(np.unique(noisy[:,rep]).size) if classifier(task) else None})
            for rep in range(repetitions):
                per_rep.append((task,fold,rep,seeds[rep],he.Target.to_numpy(),p[:,rep]))
    temp = {}
    for t,f,r,seed,y,p in per_rep:
        temp.setdefault((t,r,seed),[]).append((y,p))
    points = []
    for (task,r,seed),chunks in temp.items():
        primary = primary_many(task,np.concatenate([v[0] for v in chunks]),np.concatenate([v[1] for v in chunks])[:,None])[0]
        points.append({**scoped(task,RIDGE_ID,'M05_Exploratory_Group_Perturbation_v1'),'Replicate':r,'Seed':seed,
                       'Kind':'Observed_Fixed_Model' if r==0 else 'Exploratory_Disturbance','Pooled_Primary':primary,
                       'Formal_P_Value':'','Statistical_Status':'Exploratory_Not_An_Exchangeable_Null'})
    full = pd.DataFrame(points)
    pooled = []
    for t, q in full.groupby('Task'):
        obs = q[q.Replicate.eq(0)].Pooled_Primary.item()
        shadow = q[q.Replicate.ne(0)].Pooled_Primary
        assert len(shadow)==NULL_REPEATS
        pooled.append({**scoped(t,RIDGE_ID,'M05_Exploratory_Group_Perturbation_v1'),'Observed_Primary':obs,
                       'Formal_Repeats':0,'Exploratory_Repeats':len(shadow),'Perturbed_Mean':shadow.mean(),
                       'Perturbed_Q025':shadow.quantile(.025), 'Perturbed_Q975':shadow.quantile(.975),
                       'Descriptive_Tail_Fraction_Not_P_Value':float((shadow>=obs).mean()),'Formal_P_Value':'',
                       'Inference':'Not_Executed; no justified Group-B exchangeability/conditional symmetry'})
    write('M05_Y_Group_Exchangeability.csv',gate)
    write('M05_Y_Group_Inventory.csv',group_table)
    write('M05_Y_Exploratory_Replicates.csv',full)
    write('M05_Y_Exploratory_By_Fold.csv',per_fold)
    write('M05_Y_Zero_Distribution_Summary.csv',pooled)
    return len(per_fold)


def learning_curves(truth,membership,x):
    runs, forecasts, memberships = [], [], []
    for idx, task in enumerate(MAJOR):
        scope = scoped(task,RIDGE_ID,'M05_Nested_Group_Subsets_Fixed_Learner_v1')
        for fold, tr, he in check_folds(truth,membership,task):
            groups = sorted(tr.Group_B_ID.unique())
            for fraction in SIZES:
                count = max(2,math.ceil(fraction*len(groups)))
                reps = range(REPEATS) if fraction < 1 else [0]
                for rep in reps:
                    seed = SEED+100000+(1000*idx)+(10*int(fold))+rep
                    ordered = np.random.default_rng(seed).permutation(groups)
                    training = tr[tr.Group_B_ID.isin(ordered[:count])]
                    assert len(training) and not set(training.Group_B_ID)&set(he.Group_B_ID)
                    desc = {**scope,'Outer_Fold':fold,'Requested_Group_Fraction':fraction,'Repeat':rep,'Seed':seed,
                        'Train_Group_Count':training.Group_B_ID.nunique(),'Train_Records':len(training),
                        'Full_Outer_Train_Groups':len(groups),'Held_Group_Count':he.Group_B_ID.nunique(),'Held_Records':len(he)}
                    if len(training) < 5 or (classifier(task) and training.Target.nunique()!=2):
                        runs.append({**desc,'Status':'Skipped_Training_Size_Or_Class_Support'})
                        continue
                    predictions = ridge(x[task].loc[training.Record_ID], x[task].loc[he.Record_ID], training.Target)
                    pred = (predictions>=.5).astype(int) if classifier(task) else predictions
                    runs.append({**desc,'Status':'Complete',**metrics(task,he.Target,pred,he.Group_B_ID)})
                    pred_rows = he[['Record_ID','Group_B_ID','Target']].assign(**desc,Prediction=pred,Score=predictions)
                    forecasts.append(pred_rows)
                    memberships.append(training[['Record_ID','Group_B_ID']].assign(**desc))
    hold = pd.DataFrame(runs)
    write('M05_Learning_Curve_Fold_Runs.csv',hold)
    write('M05_Learning_Curve_Training_Membership.csv',pd.concat(memberships,ignore_index=True))
    write('M05_Learning_Curve_OOF.csv',pd.concat(forecasts,ignore_index=True))
    valid = hold[hold.Status.eq('Complete')]
    agg = valid.groupby(['Task','Model_ID','Scenario','Cohort_ID','Protocol_ID','Requested_Group_Fraction']).agg(
              Actual_Train_Groups_Mean=('Train_Group_Count','mean'),Actual_Train_Groups_Min=('Train_Group_Count','min'),
              Actual_Train_Groups_Max=('Train_Group_Count','max'),Actual_Train_Records_Mean=('Train_Records','mean'),
              Score_Mean=('Primary','mean'), Score_SD=('Primary','std'), Number_Of_Fold_Replicates=('Primary','size')).reset_index()
    write('M05_Learning_Curve_Summary.csv',agg)
    return len(valid)


def grouping_archive():
    config = js(ARCHIVE/'run_config.json')
    assert set(config['split_strategies'])=={'molecule','scaffold','reference'}
    rows=[]
    for task in CORE:
        for route in ('molecule','scaffold','reference'):
            path=ARCHIVE/task/route/'formulation/without_BDE'/f'{task}_nested_summary.csv'
            if not path.is_file():
                if route=='molecule':
                    path=ROOT/'results/scientific_validation/FINAL_core_fixed_baseline_inclusive_5x5'/task/route/'formulation/without_BDE'/f'{task}_nested_summary.csv'
            q=read(path)
            assert len(q)==1 and q.iloc[0].split_strategy==route and q.iloc[0].use_BDE=='0'
            q=q.iloc[0]
            field='outer_Macro_F1' if classifier(task) else 'outer_R2'
            rows.append({**scoped(task,'Historical_FINAL_'+route,'M05_Archived_Group_Sensitivity_Descriptive',
                         'Historical_FINAL_Task_Roster','Historical_formulation_baseline_inclusive'),
                         'Archive_Split':route,'Historical_Records':int(q.n_valid_formal_rows),
                         'Completed_Outer_Folds':int(q.outer_splits_completed),'Primary_Metric':'Macro_F1' if classifier(task) else 'R2',
                         'Outer_Mean':float(q[field+'_mean']),'Outer_SD':float(q[field+'_std']),
                         'Archive':rel(path),'Archive_SHA256':sha(path),'Archive_View':q.configured_current_view,'Archive_K':q.configured_current_k,
                         'Meaning':{'molecule':'Nominal combination identity','scaffold':'Scaffold key with historical fallback',
                                    'reference':'Original literature string grouping'}[route],
                         'Reuse_Boundary':'Different historical protocol, inputs and/or records; not current Group-B validation or paired contrast.'})
    write('M05_Archived_Grouping_Sensitivity.csv',rows)


def sample_support(truth, membership, x):
    rows=[]
    for task in MAJOR:
        for fold, train, held in check_folds(truth,membership,task):
            group_sizes=train.groupby('Group_B_ID').size()
            fixed=x[task].loc[train.Record_ID]
            rows.append({**scoped(task,RIDGE_ID,'M05_Feature_And_Sample_Support_v1'),
                         'Outer_Fold':fold,'Fixed_Features':fixed.shape[1],
                         'Train_Observed_Nonconstant_Features':int(fixed.nunique().gt(1).sum()),
                         'Train_All_Missing_Features':int(fixed.isna().all().sum()),
                         'Train_Records':len(train),'Train_Groups':len(group_sizes),'Max_Train_Group_Rows':int(group_sizes.max()),
                         'Held_Records':len(held),'Held_Groups':held.Group_B_ID.nunique(),
                         'Train_Group_To_Dimension':len(group_sizes)/fixed.shape[1],
                         'Feature_Composition':'Fixed compact prospective dosing/conditions, theory elements, actual role flags and simple RDKit descriptors'})
    write('M05_Feature_And_Sample_Support.csv',rows)


def main():
    truth,membership = frozen_inputs()
    x=matrices()
    plan=freeze(x)
    print('M05 plan pinned before fit',flush=True)
    d=dummy(truth)
    print('Dummy done',d,flush=True)
    with threadpool_limits(limits=1):
        y=randomization(truth,membership,x)
        print('Group-coherent exploratory disturbances done',y,flush=True)
        lc=learning_curves(truth,membership,x)
        print('Group learning curve done',lc,flush=True)
    grouping_archive()
    sample_support(truth,membership,x)
    expected=plan['Expected_Max']
    counts={'Dummy_Train_Statistics':d,'Y_Logical_Coefficient_Fits':y,'Y_Shared_Preprocess_Fits':20,
           'Y_Numerical_Multi_RHS_Solves':20,'LC_Coefficient_Fits':lc,'LC_Preprocess_Fits':lc}
    assert all(n<=expected[k] for k,n in counts.items())
    output=[]
    for name,actual in counts.items():
        output.append(dict(Model_ID=RIDGE_ID if not name.startswith('Dummy') else 'M05_Train_Fold_Dummy',
                           Scenario='Pred-A_and_Pred-C' if not name.startswith('Dummy') else 'Pred-A_B_C',
                           Cohort_ID=FROZEN_SET,Protocol_ID=plan['Protocol_ID'],Counting_Unit=name,
                           Planned=expected[name],Actual=actual,Counted_In_Total=int(not name.startswith('Y_Numerical'))))
    output.append(dict(Model_ID='M05_All',Scenario='Declared_Scopes',Cohort_ID=FROZEN_SET,Protocol_ID=plan['Protocol_ID'],
                       Counting_Unit='TOTAL',Planned=sum(n for k,n in expected.items() if not k.startswith('Y_Numerical')),
                       Actual=sum(n for k,n in counts.items() if not k.startswith('Y_Numerical')),Counted_In_Total=0))
    write('M05_Fit_Budget.csv',output)
    print('M05 total accounting',counts,flush=True)


if __name__ == '__main__':
    main()
