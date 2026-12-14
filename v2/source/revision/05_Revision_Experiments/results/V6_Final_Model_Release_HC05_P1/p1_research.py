"""Freeze the twelve manually nominated research estimands without estimator fitting."""
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, r2_score, roc_auc_score)


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = HERE.parents[3]
PREVIOUS = RESULTS / 'V6_Final_Model_Release_MI05_HC05'
FROZEN = RESULTS / 'V6_Final_Frozen_Modeling_Data'
TECH = RESULTS / 'V6_Final_Technical_Closure_and_BDE_Recovery'
HC04 = RESULTS / 'V6_Historical_Champion_Integration/HC03_HC04'
CCI = RESULTS / 'V6_Champion_Component_Integration'
S2 = RESULTS / 'V6_Final_BDE_and_S2_Optimization'
MI03 = RESULTS / 'V6_Material_Information_Enhancement/MI02P1_MI03_MI04'
KEYS = ['Task', 'Record_ID', 'Group_B_ID', 'Outer_Fold']
EXPECTED = {'LOI': ('Historical_Input_Compatible', .713775), 'PHRR': ('C_Inner_Weight', .605174),
            'THR': ('C_Inner_Weight', .521334), 'UL94_V0': ('Selected_Fusion', .787470),
            'Tg': ('Support_Residual_R3', .604586), 'TS_MPa': ('B_Routed', .564943),
            'FS_MPa': ('S2_Fixed_Refit', .655423), 'Char_yield': ('Conditional_CY700', .206329),
            'Delta_LOI': ('S2_Fixed_Refit', .505508), 'Delta_PHRR': ('A', .210162),
            'Delta_THR': ('J2_Derived_Compatible', .312037), 'Delta_CY': ('S2_Fixed_Refit', .169530)}
S2_TASKS = {'FS_MPa', 'Delta_LOI', 'Delta_CY'}


@lru_cache(maxsize=25)
def read(path):
    return pd.read_csv(path, encoding='utf-8-sig', low_memory=False)


def js(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


def rel(path):
    return path.relative_to(ROOT).as_posix()


def sha(path):
    assert path.resolve().is_relative_to(ROOT) and path.is_file(), path
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def save(name, rows):
    dest = HERE / name
    temp = dest.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(temp, index=False, encoding='utf-8-sig', lineterminator='\n')
    temp.replace(dest)


def metrics(block, task):
    y, pred = block.Target, block.Prediction
    counts = {'Records': len(block), 'Groups': block.Group_B_ID.nunique()}
    if task == 'UL94_V0':
        score = block.Score
        assert set(y) == {0, 1} and score.between(0, 1).all()
        assert np.array_equal((score >= .5).astype(int), pred)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        macro = f1_score(y, pred, average='macro')
        return {**counts, 'Metric': 'Macro_F1', 'Primary_Value': macro, 'Macro_F1': macro,
                'Average_Precision': average_precision_score(y, score), 'ROC_AUC': roc_auc_score(y, score),
                'Brier': brier_score_loss(y, score), 'Balanced_Accuracy': balanced_accuracy_score(y, pred),
                'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp}
    error = (pred-y).abs()
    return {**counts, 'Metric': 'R2', 'Primary_Value': r2_score(y, pred), 'MAE': error.mean(),
            'RMSE': np.sqrt(np.square(error).mean()), 'Equal_Group_MAE': error.groupby(block.Group_B_ID).mean().mean()}


def fixed_roster():
    admission = read(FROZEN / 'V6_Final_Task_Eligibility.csv').query('Formal_Admission == "Yes"')
    folds = read(FROZEN / 'V6_Final_Fold_Membership.csv').query('Analysis_Set == "Primary_Group_B_Final"')
    hold = folds.query('Split_Role == "outer_test"')
    cols = ['Task', 'Record_ID', 'Group_B_ID', 'Target_Usable', 'Role', 'Pred_B_Eligible', 'Unit']
    formal = hold[KEYS].merge(admission[cols], on=KEYS[:3], validate='one_to_one')
    assert len(formal) == len(admission) == 4186 and formal.Group_B_ID.nunique() == 121
    return formal, folds


def candidate_oof(record, roster):
    task = record['Task']
    model_id = record['Current_Manual_ID']
    arm, rounded = EXPECTED[task]
    assert model_id.split('|')[-1] == arm
    sources = json.loads(record['OOF']) if task not in S2_TASKS else [rel(S2/'S202_OOF.csv')]
    assert len(sources) == 1
    path = ROOT / sources[0]
    base = read(path)
    q = base[base.Task.eq(task) & base.Arm.eq(arm)].copy()
    if 'Part' in q:
        q = q[q.Part.eq('Outer')]
    q = roster[roster.Task.eq(task)].merge(q, on=KEYS, validate='one_to_one', suffixes=('_Frozen', ''))
    assert len(q) == int(record['Records']) and q.Group_B_ID.nunique() == int(record['Groups'])
    assert np.isfinite(q[['Target', 'Prediction']]).all().all()
    assert np.allclose(q.Target, q.Target_Usable, rtol=1e-11, atol=1e-9)
    assert q.groupby('Group_B_ID').Outer_Fold.nunique().eq(1).all()
    for output, alternatives in {'Baseline_Stratum': ['Evidence_Stratum'], 'Routing': ['Route'],
                                 'Score': ['Prediction'], 'Score_Kind': []}.items():
        if output not in q:
            q[output] = next((q[col] for col in alternatives if col in q), 'original_units' if output == 'Score_Kind' else '')
    if 'Baseline_Usable' in q:
        used = q.Baseline_Usable.astype(str).str.casefold().isin({'true', 'yes'})
    elif task in S2_TASKS:
        used = q.Routing.eq('Route')
    else:
        used = q.Baseline_Stratum.isin({'Historical_Conditional', 'Strict_Preknown'})
    assert not (used & q['Role_Frozen' if 'Role_Frozen' in q else 'Role'].eq('Neat')).any()
    assert used.sum() == record['Current_Manual_Baseline_Use_Rows']
    q['Uses_Measured_Baseline'] = used
    q['Model_ID'], q['Source'], q['Source_Arm'] = model_id, sources[0], arm
    results = metrics(q, task)
    pooled = results['Primary_Value']
    assert np.isclose(pooled, record['Current_Manual_Pooled'], rtol=1e-11, atol=1e-10) and abs(pooled-rounded) < 5.1e-7
    parts = [{**metrics(x, task), 'Task': task, 'Model_ID': model_id, 'Outer_Fold': int(f), 'Source_OOF': sources[0]}
             for f,x in q.groupby('Outer_Fold')]
    assert len(parts) == 5
    values = [part['Primary_Value'] for part in parts]
    mean, sd = np.mean(values), np.std(values, ddof=1)
    assert np.allclose([mean,sd], [record['Current_Manual_Fold_Mean'], record['Current_Manual_Fold_SD']], rtol=1e-10, atol=1e-9)
    return q, parts, {**results, 'Pooled': pooled, 'Fold_Mean': mean, 'Fold_SD': sd, 'OOF_Source': sources[0], 'OOF_SHA256': sha(path)}


def publish_oof():
    roster, folds = fixed_roster()
    master = read(PREVIOUS / 'MI05_Final_12_Task_Master_Performance.csv')
    decision = read(PREVIOUS / 'MI05_Final_Model_Selection_Decisions.csv').set_index('Task', verify_integrity=True)
    assert set(master.Task) == set(EXPECTED)
    rows, tables, sources = {}, [], []
    for row in master.to_dict('records'):
        task = row['Task']
        record = {**row, **decision.loc[task].to_dict()}
        q, parts, values = candidate_oof(record, roster)
        cols = KEYS + ['Target', 'Prediction', 'Score', 'Score_Kind', 'Baseline_Stratum', 'Routing',
                       'Uses_Measured_Baseline', 'Model_ID', 'Source', 'Source_Arm']
        q['Frozen_Material_Role'] = q['Role_Frozen' if 'Role_Frozen' in q else 'Role']
        sources.append(q[cols + ['Frozen_Material_Role']])
        tables.extend(parts)
        rows[task] = (record, q, values)
    joined = pd.concat(sources, ignore_index=True)
    assert len(joined) == 4186 and not joined.duplicated(KEYS).any()
    save('P108_Final_Research_OOF.csv', joined)
    save('P108_Final_12_Task_Fold_Metrics.csv', tables)
    print('Frozen research OOF checked:', len(joined), 'rows and', len(tables), 'fold metric rows', flush=True)
    return rows, folds


def exact(predictions, reference):
    aligned = pd.Series(predictions, dtype=float).sort_index()
    other = pd.Series(reference, dtype=float).sort_index()
    assert aligned.index.is_unique and other.index.is_unique and aligned.index.equals(other.index)
    assert np.isfinite(aligned).all() and np.isfinite(other).all()
    delta = float(np.max(np.abs(aligned-other)))
    assert np.allclose(aligned, other, rtol=1e-11, atol=1e-9), delta
    return delta


def verify_partitions(train, held, expected_train, expected_held):
    assert set(train) == expected_train and set(held) == expected_held
    assert len(train) == len(set(train)) and len(held) == len(set(held))


def split_ids(folds, task, number):
    parts = folds[folds.Task.eq(task) & folds.Outer_Fold.eq(number) & folds.Inner_Fold.isna()]
    a, b = (parts[parts.Split_Role.eq(role)] for role in ('outer_train', 'outer_test'))
    assert not set(a.Group_B_ID).intersection(b.Group_B_ID)
    return set(a.Record_ID), set(b.Record_ID)


def check_component_scope(receipt, training, held):
    for keys, accepted in ((('Train_IDs','Actual_Train_IDs','Fit_IDs','Training_IDs'), training),
                           (('Held_IDs','Prediction_IDs'), held)):
        for key in keys:
            if key in receipt:
                assert set(receipt[key]).issubset(accepted), key


def fit_hash(path, expected):
    actual = sha(ROOT / path)
    assert actual == expected, path
    return actual


def replay(task, model_id, number, q, train, held):
    arm = EXPECTED[task][0]
    picked = q.set_index('Record_ID')
    base = {'Task': task, 'Model_ID': model_id, 'Outer_Fold': number, 'Records': len(q),
            'Full_Training_Replay': 'No', 'New_Fit_Units': 0, 'Group_Overlap_Count': 0,
            'Scope': 'Archived outer-fold research predictions'}
    extra, components = {}, []
    if task in S2_TASKS:
        folder = S2 / 'S202_Runs' / task / f'outer_{number}'
        path = folder / 'fold_complete.json'
        recorded = pd.DataFrame(js(path)['Rows']).set_index('Record_ID')
        assert set(recorded.index) == held and set(recorded.Task) == {task}
        exact(recorded.Target, picked.Target)
        merged = {}
        for side in ('Primary','Fallback'):
            signed = folder / f'{side}.json'
            if not signed.exists():
                continue
            component = js(signed)
            check_component_scope(component, train, held)
            actual_ids = component['Held_IDs']
            all_predictions = pd.Series(component['Prediction'], index=actual_ids, dtype=float)
            active = recorded.Routing.eq('Direct_Fallback')
            use = set(recorded.index[active if side == 'Fallback' else ~active])
            assert use.issubset(all_predictions.index) and not (set(merged) & use)
            merged.update(all_predictions.loc[sorted(use)].to_dict())
            fit_hash(component['New_Model_Path'], component['New_Model_SHA256'])
            components.append(component['New_Model_Path'])
        exact(merged, recorded.S2_Prediction)
        delta = exact(merged, picked.Prediction)
        check = 'Saved_Active_S2_Components_Reassembled_And_Checked'
    elif task in {'PHRR','THR','TS_MPa'}:
        path = CCI / 'Runs' / task / f'outer_{number}' / 'selection.json'
        details = js(path)
        verify_partitions(details['Train'], details['Held'], train, held)
        branch = (['Winner'] if arm == 'B_Routed' else ['Anchor','Donor'])
        predictions = []
        for key in branch:
            cid = details[key]
            component = js(path.parent / f'{cid}_outer.json')
            verify_partitions(component['Train'], component['Held'], train, held)
            assert set(component['Prediction']) == set(details['Scope'])
            predictions.append(pd.Series(component['Prediction'], dtype=float))
        control = pd.Series(details['Predictions']['A_Historical'], dtype=float)
        weight = float(details['Donor_Weight']) if len(predictions) == 2 else 1.0
        actual = predictions[0] if len(predictions) == 1 else (1-weight)*predictions[0]+weight*predictions[1]
        control.loc[actual.index] = actual
        exact(control, details['Predictions'][arm])
        delta = exact(control, picked.Prediction)
        extra = {'Route_Weights_JSON': dump({'Selected': [details[k] for k in branch], 'Donor_Weight':weight,
                                             'Held_Route_Rows':len(actual)})}
        check = 'Saved_Components_Routes_And_Inner_Learned_Weights_Reassembled_And_Checked'
    elif task == 'Delta_PHRR':
        path = MI03 / 'Runs' / task / f'outer_{number}' / f'outer_{number}.json'
        details = js(path)
        source_selection = js(path.with_name('selection.json'))
        assert source_selection['Outer_Artifact_SHA256'] == sha(path)
        verify_partitions(details['Train'], details['Held'], train, held)
        delta = exact(dict(zip(details['Held'], details['Predictions'][arm], strict=True)), picked.Prediction)
        extra = {'Route_Weights_JSON': dump({'Control': arm, 'Archive_Inner_Choice':source_selection['Inner_Choice']})}
        check = 'Saved_Control_A_Routed_Predictions_And_Selection_Signature_Checked'
    else:
        path = HC04 / 'Runs' / task / f'outer_{number}' / 'checkpoint.json'
        details = js(path)
        outer = pd.DataFrame(details['Outer_OOF'])
        sources = outer[outer.Arm.eq(arm)].set_index('Record_ID')
        assert set(sources.index) == held
        delta = exact(sources.Prediction, picked.Prediction)
        if task == 'UL94_V0':
            binding = next(v for v in details['Selections'] if v['Phase']=='Outer' and v['Protocol']==arm)
            left, right = binding['Pair']
            weight = binding['Weight_First']
            p = weight*outer[outer.Arm.eq(left)].set_index('Record_ID').Score + (
                1-weight)*outer[outer.Arm.eq(right)].set_index('Record_ID').Score
            exact(p, picked.Score)
            exact((p >= .5).astype(int), picked.Prediction)
            for branch in (left, right):
                recipe = next(v for v in details['Selections'] if v['Phase']=='Outer' and v['Protocol']==branch)
                check_component_scope(recipe, train, held)
                scope = recipe['Calibration']
                assert set(scope['Train_IDs']) == set(scope['Tune_OOF_IDs']) == train
                fit_hash(scope['Model_Path'], scope['Model_SHA256'])
                components.append(scope['Model_Path'])
            extra = {'Route_Weights_JSON': dump({'Pair':binding['Pair'], 'Weight_First':weight, 'Threshold':.5})}
            check = 'Archived_Calibrated_Fusion_Reassembled_And_Checked'
        else:
            check = 'Saved_Native_Outer_Predictions_And_Train_Receipts_Checked'
            for recipe in details['Selections']:
                if recipe['Phase']=='Outer' and recipe['Protocol']==arm:
                    check_component_scope(recipe, train, held)
    return {**base, **extra, 'Replay_Check': check, 'Status': 'Confirmed_Compliant',
            'Max_Absolute_Difference': delta, 'Receipt': rel(path), 'Receipt_SHA256': sha(path),
            'Supplemental_Component_Paths_JSON': dump(components)}


def feature_rows(task, model_id, paths):
    feature = read(TECH / 'TECH02_Feature_Input_Contract_Check.csv')
    runtime = read(TECH / 'TECH03_Deployment_Replay_Check.csv')
    stable = read(TECH / 'TECH04_S2_Stability_Compatibility.csv')
    stage = read(S2 / 'S202_Stability_Before_After.csv')
    result = []
    for path in paths:
        if task in S2_TASKS:
            match = stage[(stage.Task == task) & stage.Model_Path.eq(path) & stage.Scope.eq('Active_Component')]
            assert len(match) == 1
            row = match.iloc[0]
            fit_hash(path, row.Model_SHA256)
            receipt = js((ROOT/path).with_suffix('.json'))
            assert path == receipt['New_Model_Path']
            spec = receipt['Spec']
            columns = receipt['Features']
            directly_measured = [col for col in columns if any(x in col.casefold() for x in ('baseline','matrix_'))]
            result.append({'Task':task, 'Model_ID':model_id, 'Outer_Fold':int(row.Outer_Fold),
                           'Branch':row.Branch, 'Model_Path':path, 'Model_SHA256':row.Model_SHA256,
                           'Fitted_Preprocessor':'S202 native archived selector + train-fitted support', 'Estimator':spec.get('Family'),
                           'Selected_Columns_JSON':dump(columns), 'Selected_Count':len(columns),
                           'Estimator_Config_JSON':dump(spec), 'S1_Scope':'Accepted prior role-aware applicable topology mask',
                           'S2_Scope':'S202 training support actual refit (fold-only)',
                           'Serialized_Contract_Evidence':rel((ROOT/path).with_suffix('.json')),
                           'Direct_Baseline_Columns_JSON':dump(directly_measured), 'Status':'Confirmed_Compliant'})
        else:
            matches = feature[feature.Task.eq(task) & feature.Model_Path.eq(path) & feature.Check.eq('Serialized_Input_Signature')]
            checks = runtime[runtime.Task.eq(task) & runtime.Model_Path.eq(path)]
            rests = stable[stable.Task.eq(task) & stable.Model_Path.eq(path) & stable.Check.eq('Runtime_Train_Support')]
            assert len(matches) and len(checks) and len(rests), (task,path,len(matches),len(checks),len(rests))
            row = matches.iloc[0]
            fit_hash(path, row.Model_SHA256)
            assert matches.Status.eq('Confirmed_Compliant').all()
            assert not row.Experimental_Synergy_Label_Inputs or pd.isna(row.Experimental_Synergy_Label_Inputs)
            columns = json.loads(row.Selected_Names_JSON)
            assert len(columns) == int(row.Selected_Feature_Count) and len(set(columns)) == len(columns)
            directly_measured = [col for col in columns if any(x in col.casefold() for x in ('baseline','matrix_'))]
            result.append({'Task':task, 'Model_ID':model_id, 'Outer_Fold':int(row.Outer_Fold), 'Branch':row.Archive_Branch,
                           'Model_Path':path, 'Model_SHA256':row.Model_SHA256, 'Fitted_Preprocessor':checks.iloc[0].Preprocessor,
                           'Estimator':checks.iloc[0].Estimator, 'Selected_Columns_JSON':dump(columns), 'Selected_Count':len(columns),
                           'Ordered_Input_Columns_JSON':row.Input_Names_JSON, 'Ordered_Input_SHA256':row.Input_Schema_SHA256,
                           'S1_Scope':str(rests.iloc[0].S1_Masked_Runtime), 'S2_Scope':str(rests.iloc[0].S2_Runtime),
                           'Serialized_Contract_Evidence':rel(TECH/'TECH02_Feature_Input_Contract_Check.csv'),
                           'Direct_Baseline_Columns_JSON':dump(directly_measured), 'Status':'Confirmed_Compliant'})
        assert not any('bde' in c.casefold() or 'synergy_flag' in c.casefold() for c in columns), path
    assert result
    return result


def build():
    rows, folds = publish_oof()
    research, rechecks, features, scenarios, replays, bindings = [], [], [], [], [], []
    for task, (record, q, value) in rows.items():
        model = record['Current_Manual_ID']
        paths = json.loads(record['Current_Manual_Archived_Components'])
        assert len(paths) == len(set(paths)) and paths
        steps = [replay(task, model, int(fold), part, *split_ids(folds, task, int(fold)))
                 for fold, part in q.groupby('Outer_Fold')]
        inspected = feature_rows(task, model, paths)
        observed = q.Uses_Measured_Baseline
        strict = observed & q.Baseline_Stratum.eq('Strict_Preknown')
        historical = observed & q.Baseline_Stratum.eq('Historical_Conditional')
        assert (strict | historical).equals(observed)
        delta_conditional = task.startswith('Delta_') and bool(observed.any())
        scene = ('Conditional_Delta_With_Fallback' if delta_conditional else 'Pred-C_Direct_Delta' if task.startswith('Delta_') else
                 'Historical_Conditional_Mixed_Or_Neutral_Fallback' if observed.any() else 'No_Measured_Baseline')
        caveat = 'Same-library development selection after reviewing past validation; outer-fold OOF retained; not independent external evaluation.'
        use = {'Measured_Baseline_Rows': int(observed.sum()), 'Measured_Baseline_Groups': q.loc[observed,'Group_B_ID'].nunique(),
               'Strict_Preknown_Rows': int(strict.sum()), 'Strict_Preknown_Groups': q.loc[strict,'Group_B_ID'].nunique(),
               'Historical_Conditional_Rows': int(historical.sum()), 'Historical_Conditional_Groups': q.loc[historical,'Group_B_ID'].nunique()}
        scenarios.append({'Task':task, 'Model_ID':model, 'Scenario':scene, **use,
                          'No_Measured_Baseline_Rows':int((~observed).sum()), 'No_Measured_Baseline_Groups':q.loc[~observed,'Group_B_ID'].nunique(),
                          'OOF_Routes_JSON':dump({str(k):int(v) for k,v in q.Routing.fillna('Native_Checkpoint').value_counts().items()}),
                          'Delta_Baseline_Mathematical_Coupling':'Yes: measured comparator is also the subtractand' if delta_conditional else 'No',
                          'Input_Contract':'Frozen role, preparation and no-BDE inputs; exact stored branches and S1/S2 where signed.',
                          'Prospective_Qualification':'Strict rows counted as a distinct stratum; mixed results are not strict Pred-B results.',
                          'Development_Caveat':caveat})
        archive_gap = 'Exact approved full-roster native selection and any routed comparator / cross-fitted fusion needed before publishing this research recipe.'
        paper = {'Task':task, 'Model_ID':model, 'Research_Status':'Research_Evaluation_Frozen',
                 'Deployment_Status':'Deployment_Not_Available_For_Archived_Research_Recipe', **value, 'Scenario':scene, **use,
                 'History_Observed_Max_ID':record['Current_Historical_High_ID'],
                 'History_Observed_Max_Pooled':record['Current_Historical_High_Pooled'],
                 'Original_Preregistered_ID':record['Original_Recommendation_ID'],
                 'Original_Preregistered_Status':record['Original_Status'], 'Original_Preregistered_Pooled':record['Original_Pooled'],
                 'Archived_Component_Count':len(paths), 'Our_Freeze_Basis':'User exact selection; paired frozen row and native outer checkpoint verification',
                 'Unit':q['Unit_Frozen' if 'Unit_Frozen' in q else 'Unit'].iloc[0],
                 'Source_Run':rel((ROOT/value['OOF_Source']).parent), 'Deployment_Minimum_Gap':archive_gap,'Development_Caveat':caveat}
        research.append(paper)
        rechecks.append({**paper,'Expected_Rounded_User_Primary':EXPECTED[task][1],
                         'Verified_Exact_Frozen_Keys':len(q),'Native_Using_Saved_Predictions_Folds':len(steps),
                         'Max_Native_Checkpoint_Delta':max(step['Max_Absolute_Difference'] for step in steps),
                         'No_Outer_Group_Crossing':True,'No_Experimental_Label_Difference':True,
                         'Duplicate_OOF':False,'Nonfinite_OOF':False})
        features.extend(inspected)
        replays.extend(steps)
        bindings.append({'Task':task,'Model_ID':model,'OOF_Source':value['OOF_Source'],'OOF_SHA256':value['OOF_SHA256'],
                         'Research_Status':paper['Research_Status'],'Research_Deployment_Status':paper['Deployment_Status'],
                         'Research_Deployment_Minimum_Gap':archive_gap,'Scenario':scene,
                         'Model_Components':[{'Path':f['Model_Path'],'SHA256':f['Model_SHA256'],
                                              'Outer_Fold':f['Outer_Fold'],'Branch':f['Branch']} for f in inspected],
                         'Calibration_And_Other_Supplemental_Components':sorted({p for r in steps for p in
                                                                               json.loads(r['Supplemental_Component_Paths_JSON'])}),
                         'Read_Only_Replay_Registry':'P103_Research_Model_Replay_Results.csv',
                         'Serialized_Input_Registry':'P101_Research_Model_Feature_Contract.csv'})
        print('Research candidate verified:', task, f'{value["Pooled"]:.9f}', 'components', len(paths), flush=True)
    save('P101_Final_Research_Model_Registry.csv',research)
    save('P101_Research_Model_OOF_Recheck.csv',rechecks)
    save('P101_Research_Model_Feature_Contract.csv',features)
    save('P102_Research_Model_Scenario_Registry.csv',scenarios)
    save('P103_Research_Model_Replay_Results.csv',replays)
    manifest = {'Release_ID':'V6_Final_Model_Release_HC05_P1_Research', 'Training_Fits':0,
                'Scientific_Scope':'Twelve archived legal 5x5 Group-B research evaluations', 'Release_Bindings':bindings}
    (HERE/'P103_Research_Model_Release_Manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    build()
