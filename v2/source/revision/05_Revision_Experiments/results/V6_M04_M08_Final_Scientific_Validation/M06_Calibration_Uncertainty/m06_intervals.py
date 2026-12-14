"""Build empirical intervals from archived or newly group-held training residuals."""
import hashlib
import importlib.util

import numpy as np
import pandas as pd

from m06_common import ALPHA, FROZEN, HERE, P1, ROOT, STAGE, csv_in, csv_out, json_in, key, partition, primary, rel, sha, width


KEYS = ['Task','Scenario','Model_ID','Cohort_ID','Protocol_ID']


def frame_numbers(data):
    result = data.copy()
    result[['Target','Prediction']] = result[['Target','Prediction']].apply(pd.to_numeric, errors='raise')
    result['Residual'] = result.Target-result.Prediction
    result['Absolute_Error'] = result.Residual.abs()
    assert np.isfinite(result[['Target','Prediction']]).all().all()
    return result


def check_unique(calibration, test):
    assert calibration.Record_ID.is_unique and test.Record_ID.is_unique
    assert set(calibration.Record_ID).isdisjoint(test.Record_ID) and set(calibration.Group_B_ID).isdisjoint(test.Group_B_ID)


def append_interval(calibration, test):
    check_unique(calibration, test)
    distance = width(calibration.Absolute_Error, calibration.Group_B_ID)
    staged = test.assign(Nominal_Coverage=1-ALPHA, Half_Width=distance, Lower=test.Prediction-distance,
                         Upper=test.Prediction+distance, Calibration_Rows=len(calibration), Calibration_Groups=calibration.Group_B_ID.nunique(),
                         Calibration_Membership_SHA256=hashlib.sha256('\n'.join(sorted(calibration.Record_ID)).encode()).hexdigest())
    return staged.assign(Covered=staged.Target.between(staged.Lower, staged.Upper), Width=2*distance)


def attach_domain(results):
    source = STAGE/'M08_SHAP_Applicability_Domain'/'M08_AD_Per_Record.csv'
    keys = ['Task','Model_ID','Outer_Fold','Record_ID']
    source_columns = keys+['Scenario','Cohort_ID','Group_B_ID','Target','Domain','Rule_SHA256']
    references = csv_in(source)[source_columns].rename(columns={name:f'AD_{name}' for name in source_columns if name not in keys})
    results['Outer_Fold'] = results.Outer_Fold.astype(str)
    merged = results.merge(references, on=keys, validate='one_to_one', how='left')
    assert merged.AD_Domain.notna().all() and merged.AD_Group_B_ID.eq(merged.Group_B_ID).all()
    np.testing.assert_allclose(merged.AD_Target.astype(float), merged.Target, rtol=0, atol=1e-10)
    is_app = merged.Study.eq('Application_Fixed_Recipe')
    assert merged.loc[is_app,'AD_Scenario'].eq(merged.loc[is_app,'Scenario']).all()
    assert merged.loc[is_app,'AD_Cohort_ID'].eq('Formal_Full_Roster').all()
    assert merged.loc[~is_app,'AD_Cohort_ID'].eq('HC05P1_Research_Full_Roster').all()
    assert merged.loc[~is_app & merged.Task.ne('Delta_LOI'),'AD_Scenario'].eq(merged.loc[~is_app & merged.Task.ne('Delta_LOI'),'Scenario']).all()
    merged['AD_Reference_Interpretation'] = np.where(is_app,
        'Same archived release recipe, frozen cohort and training folds; diagnostic interval centers are fresh held-group replicas',
        'Exact research archive route, frozen cohort and training-fold references; corrected Delta_LOI scenario if applicable')
    return merged.drop(columns=['AD_Target','AD_Group_B_ID'])


def evaluation():
    app_frames = [frame_numbers(csv_in(file)) for file in sorted(HERE.glob('M06_App_*_Crossfit.csv'))]
    assert len(app_frames) == 9
    app = pd.concat(app_frames, ignore_index=True)
    native_cal = frame_numbers(csv_in(HERE/'M06_Research_Calibration_Residuals.csv'))
    native_test = frame_numbers(csv_in(HERE/'M06_Research_Interval_Outer_Targets.csv'))
    groups, coverage_paths, inference_resid = [], [], []
    heat = csv_in(FROZEN/'V6_Final_Task_Feature_Values.csv')[['Task','Record_ID','Heat_Flux_kW_m2']]
    assert not heat.duplicated(['Task','Record_ID']).any()
    for columns, samples in app.groupby(KEYS + ['Outer_Fold'],sort=False):
        outer, cal = samples[samples.Inner_Fold.eq('0')], samples[~samples.Inner_Fold.eq('0')]
        assert set(outer.Calibration_Independent_Of_Outer_Test) == {'Outer_Held'}
        assert set(cal.Calibration_Independent_Of_Outer_Test) == {'Yes'}
        groups.append(append_interval(cal,outer).assign(Study='Application_Fixed_Recipe',
                            Baseline_Stratum='No_Measured_Input', Calibration_Route='All',
                            Evaluation_Interpretation='Group-isolated outer and inner; fixed released winner selected on this same library'))
        inference_resid.append(outer.assign(Residual_Evidence='Fixed recipe on original 5 Group-B partitions of complete release roster'))
    for columns, samples in native_test.groupby(KEYS + ['Outer_Fold'],sort=False):
        take = pd.Series(True,index=native_cal.index)
        for field, value in zip(KEYS+['Outer_Fold'],columns, strict=True):
            take &= native_cal[field].eq(value)
        cal = native_cal.loc[take]
        try:
            groups.append(append_interval(cal,samples).assign(Study='Research_Archive_Exact_Route',
                           Fold_Local_Input_Support='M08_Separate_Identity_Match_Required',
                           Evaluation_Interpretation='Group-held inner research route; candidate/weights may be adaptive within outer training'))
        except ValueError as err:
            coverage_paths.append(dict(zip(KEYS+['Outer_Fold'],columns,strict=True))|
                                  dict(Reason=str(err),Unscored_Records=len(samples)))
    results = pd.concat(groups, ignore_index=True).merge(heat, on=['Task','Record_ID'], validate='many_to_one',how='left')
    assert not results.duplicated(KEYS + ['Record_ID']).any()
    results = attach_domain(results)
    results['Heat_Flux_Stratum'] = results.Heat_Flux_kW_m2.replace('', 'Unavailable_or_Not_Applicable')
    csv_out('M06_Regression_Interval_OOF.csv', results)
    columns = list(dict.fromkeys(KEYS+['Outer_Fold','Inner_Fold','Record_ID','Group_B_ID','Target','Prediction','Residual','Absolute_Error']))
    csv_out('M06_Application_Inner_Calibration_Residuals.csv', app[app.Inner_Fold.ne('0')][columns])
    csv_out('M06_Research_Calibration_Residuals.csv', native_cal)
    csv_out('M06_Interval_Missing_Support.csv', pd.DataFrame(coverage_paths,columns=KEYS+['Outer_Fold','Reason','Unscored_Records']))
    metric_rows = []
    official, _ = primary()
    for identity, subset in results.groupby(KEYS+['Study'],sort=False):
        metadata = dict(zip(KEYS+['Study'],identity,strict=True))
        strata = [('Pooled','All_Evaluable',subset)]
        for dimension in ('Outer_Fold','Baseline_Stratum','Fold_Local_Input_Support','AD_Domain'):
            strata.extend((dimension,str(name),block) for name,block in subset.groupby(dimension))
        if metadata['Task'] in {'PHRR','THR','Delta_PHRR','Delta_THR'}:
            strata.extend(('Heat_Flux_Stratum',str(name),block) for name,block in subset.groupby('Heat_Flux_Stratum'))
        n_formal = int(official.Task.eq(metadata['Task']).sum())
        for dimension,value,part in strata:
            picp = float(part.Covered.mean())
            metric_rows.append(dict(**metadata, Stratum=dimension, Stratum_Value=value, Records=len(part),
                                    Formal_Scope_Records=n_formal, Groups=part.Group_B_ID.nunique(),
                                    Outer_Evaluable_Rows=len(subset), PICP=picp, PICP_Minus_Nominal=picp-(1-ALPHA),
                                    PICP_Equal_Group=part.groupby('Group_B_ID').Covered.mean().mean(),
                                    MPIW=part.Width.mean(), Interval_Width_Median=part.Width.median(),
                                    Minimum_Calibration_Group_Count=int(part.Calibration_Groups.min()),
                                    Status='Empirical_Only', Interpretation=part.Evaluation_Interpretation.iloc[0]))
    csv_out('M06_Regression_Interval_Evaluation.csv', metric_rows)
    return pd.concat(inference_resid, ignore_index=True), results


def p1_tuning_residual(binding):
    task = binding['Task']
    path = P1/f'P105_{task}_Optimized_Deployment.json'
    plan_path = P1/f'P105_{task}_Deployment_Preregistration.json'
    native = json_in(path)
    assert native['Model_ID'] == binding['Model_ID'] and native['Plan_SHA256'] == sha(plan_path)
    assert sha(ROOT/native['Model_Path']) == native['Model_SHA256']
    target, folds = primary()
    truth = target[target.Task.eq(task)].set_index('Record_ID').Target_Usable.astype(float)
    out = []
    for outer in range(1,6):
        tr, va = partition(folds,task,outer,0)
        receipt_path = P1/f'P105_{task}_Full_Fit'/'Tune'/str(outer)/(native['Selection']['ID']+'.json')
        receipt = json_in(receipt_path)
        assert set(receipt['Train'])==set(tr.index) and set(receipt['Held'])==set(va.index)
        result = receipt['Result']
        assert set(result['Prediction_IDs']) == set(va.index) and result['Status']=='Success'
        for rid,pred in zip(result['Prediction_IDs'],result['Prediction'],strict=True):
            out.append(dict(**key('Application',task,'Pred-C',binding['Model_ID']), Outer_Fold=str(outer), Inner_Fold='0',
                            Record_ID=rid, Group_B_ID=va[rid], Prediction=pred, Target=truth[rid],
                            Residual_Evidence=rel(receipt_path), Calibration_Independent_Of_Outer_Test='No_Separate_Interval_Assessment'))
    assert len(out)==len(truth) and len({r['Record_ID'] for r in out})==len(out)
    return frame_numbers(pd.DataFrame(out))


def inference(app):
    entries, residuals = [], [app]
    bindings = json_in(P1/'P104_Deployment_Release_Manifest.json')['Bindings']
    for record in bindings:
        if record['Status'] != 'Released' or record['Task']=='UL94_V0':
            continue
        scope = key('Application',record['Task'],record['Scenario'],record['Model_ID'])
        model_hash = record['Model_SHA256']
        selected = app[app.Model_ID.eq(record['Model_ID'])]
        status = 'Available_Empirical_Only'
        if len(selected):
            provenance = 'Fixed published individual recipe with 5 group-held replicas; nested empirical outer assessment available for fixed recipe'
        elif record['Task'] in {'Delta_LOI','Delta_CY'} and record['Scenario']=='Pred-C':
            selected = p1_tuning_residual(record)
            residuals.append(selected)
            provenance = 'Same chosen HC04 recipe group-held archived tuning predictions. No separate interval OOF assessment; adaptive to same library.'
        else:
            status = 'Unavailable_For_Exact_Released_Scope'
            provenance = 'Strict preknown small matched release has no audited same-scope calibrated interval. Pred-A intervals cannot transfer.'
        fields = dict(**scope, Status=status, Coverage_Claim='None', Nominal_Coverage=1-ALPHA,
                      Deployment_Model_SHA256=model_hash, Model_Path=record['Model_Path'], Limitation=provenance,
                      Evidence_Gate='Authoritative P104 raw resolver must first accept the identical task/scene/model')
        if len(selected):
            assert selected.Record_ID.is_unique
            fields |= dict(Calibration_Records=len(selected),Calibration_Groups=selected.Group_B_ID.nunique(),
                           Half_Width=width(selected.Absolute_Error,selected.Group_B_ID))
        entries.append(fields)
    csv_out('M06_Deployment_Interval_Rules.csv', entries)
    csv_out('M06_Deployment_Interval_Calibration_Residuals.csv', pd.concat(residuals,ignore_index=True))
    return entries


def interval_for(task, scene, model_id, point):
    """Decorate accepted P104 inference; never route, clip, or reuse another scenario."""
    if not np.isfinite(point):
        raise ValueError('Nonfinite point forecast')
    contract = json_in(HERE/'M06_Uncertainty_Protocol.json')
    rule_path = HERE/'M06_Deployment_Interval_Rules.csv'
    if sha(rule_path) != contract['Runtime']['Rules_SHA256']:
        raise ValueError('Empirical interval rule digest mismatch')
    rules = csv_in(rule_path)
    selected = rules[(rules.Task==task) & (rules.Scenario==scene) & (rules.Model_ID==model_id)]
    if len(selected)!=1 or selected.Status.iloc[0]!='Available_Empirical_Only':
        raise ValueError('No empirical interval for exact application binding')
    row = selected.iloc[0]
    artifact = ROOT/row.Model_Path
    if not artifact.resolve().is_relative_to(ROOT) or sha(artifact)!=row.Deployment_Model_SHA256:
        raise ValueError('Application model failed interval hash binding')
    half = float(row.Half_Width)
    return dict(Lower=float(point-half),Upper=float(point+half),Nominal_Coverage=float(row.Nominal_Coverage),
                Interpretation='Group-balanced empirical width; no coverage guarantee', Model_ID=model_id, Scenario=scene,
                Task=task, Cohort_ID=row.Cohort_ID, Protocol_ID=row.Protocol_ID)


def predict_with_interval(task, scene, payload):
    """Run the authoritative release resolver before appending an empirical interval."""
    resolver = P1/'p1_apply.py'
    contract = json_in(HERE/'M06_Uncertainty_Protocol.json')
    if sha(resolver) != contract['Runtime']['Raw_Resolver_SHA256']:
        raise ValueError('Published raw resolver failed M06 hash binding')
    spec = importlib.util.spec_from_file_location('_m06_p1_apply', resolver)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    outcomes = module.predict_raw(task,scene,payload)
    result = []
    for item in outcomes:
        if (item['Task'],item['Scenario']) != (task, scene) or item['Score_Kind'].casefold() != 'original_units':
            raise ValueError('Expected exact-task and scene-bound original-unit regression output')
        result.append(item|{'Empirical_Interval':interval_for(task,scene,item['Model_ID'],item['Prediction'])})
    return result


if __name__ == '__main__':
    a, b = evaluation()
    c = inference(a)
    print('Regression interval evaluation rows',len(b),'application interval rules available',sum(bool(d.get('Half_Width')) for d in c))
