"""Publish final-research-only literature results and frozen reliability diagnostics."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from r01_r02_external import (
    B3, FINAL, HERE, INTERVAL, LAB, LB_POINTS, LB_SCORES, LOCK, META, MODEL, P4, P549, PROSPECTIVE, ROOT, SCENES,
    SCORE, SCORE_RECEIPT, SEAL, body, digest, encoded, key, read, rel, safe, timestamp, trusted, verify_seal, write,
    write_json, write_text,
)
from lb_summary import metrics

sys.path.append(str(LAB / 'LB08_Additional_Statistical_Evidence'))
from lb08_statistics import regression_stats, source_intervals

COMBINED = 'Descriptive_Mixed_Matched_Preferred_Else_Unknown'
BOUNDARY = 'Supplementary literature evaluation with prior development contact and repeated source/formulation cohorts'
FINAL_POINTS = 'R03_Final_Research_External_Predictions.csv'
PERF = 'R03_Final_12_Task_Performance.csv'
SCENARIO_PERF = 'R03_Final_Scenario_Performance.csv'
RELIABILITY = 'R03_Final_External_Reliability_Statistics.csv'
LIMITS_50 = 'R03_50kW_Modified_Contract_Review.csv'
CHECKPOINT = 'R03_External_Statistics_Checkpoint.json'
CONDITIONS = LAB / 'LB02_Experimental_Condition_Registry.csv'
FORMS = LAB / 'LB02_Experimental_Formulation_Registry.csv'
ELIG = LAB / 'LB03_Final_Disposition.csv'
P4_SCORES = P4 / 'P405_Final_External_Predictions.csv'


def with_row(frame, name):
    return frame.assign(**{name:frame.index+2})


def require_interval(row, rules):
    """A signed width is only usable on the same deployment, route, and material cohort."""
    if row['Task'] == 'UL94_V0':
        return 'Pred-A', np.nan, 'Fixed calibrated class probability; no registered per-case probability interval'
    if row['Neat']:
        cohort = 'Neat_EP'
    elif row['Scenario'] == SCENES[2]:
        cohort = 'Matched_Modified'
    else:
        cohort = 'Modified_No_Measured_Fallback'
    index = row['Task'],cohort
    if index not in rules.index:
        return cohort, np.nan, 'No frozen F02 width for this material and baseline cohort'
    rule = rules.loc[index]
    assert (rule.Research_Deployment_ID, rule.Research_Deployment_SHA256, rule.Historical_Research_Protocol_ID) == (
        row['Model_ID'],row['Model_SHA256'],row['Protocol_ID'])
    if not rule.Half_Width:
        return cohort, np.nan, rule.Reason
    if rule.Actual_External_Route != row['Actual_Route']:
        return cohort, np.nan, f'Frozen route {rule.Actual_External_Route} differs from actual route {row["Actual_Route"]}'
    return cohort, float(rule.Half_Width), 'Frozen F02 same-route and same-material empirical width'


def numerical(frame, columns):
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors='raise')


def assemble(pins, model):
    points = with_row(pins.csv(safe(LB_POINTS)), 'Source_Data_Row')
    history = points.loc[points.Scenario.ne(SCENES[0])].copy()
    p549 = with_row(pins.csv(safe(P549)), 'Historical_Data_Row').rename(columns={'Record_ID':'Specimen_ID'})
    lb03 = with_row(pins.csv(safe(LB_SCORES)), 'Historical_Data_Row')
    p549.DOI = p549.DOI.str.strip().str.casefold()
    lb03.DOI = lb03.DOI.str.strip().str.casefold()
    p549 = p549.set_index(list(META), verify_integrity=True)
    lb03 = lb03.set_index([*META,'Scenario'], verify_integrity=True)
    legacy_conditions = pins.csv(safe(P4_SCORES), usecols=['DOI','Record_ID','Task','Thickness_mm',
        'LOI_Thickness_mm','UL94_Thickness_mm','Cone_Thickness_mm','Observed_Unit','Specimen_Dimensions_mm',
        'Rate_mm_min','Experiment_Method']).rename(columns={'Record_ID':'Specimen_ID'})
    legacy_conditions.DOI = legacy_conditions.DOI.str.strip().str.casefold()
    legacy_conditions = with_row(legacy_conditions, 'Condition_Data_Row').set_index(list(META), verify_integrity=True)
    interval = pins.csv(safe(INTERVAL)).set_index(['Task','Cohort'],verify_integrity=True)
    literature_units = pins.csv(safe(LAB / 'LB02_Experimental_Target_Registry.csv'),
        usecols=['Specimen_ID','Task','Units']).set_index(['Specimen_ID','Task'],verify_integrity=True)
    rows = []
    for row in history.to_dict('records'):
        is_p5 = row['Stage'] == 'Inherited_P5'
        record = p549.loc[key(row)] if is_p5 else lb03.loc[(*key(row),row['Scenario'])]
        proof = P549 if is_p5 else LB_SCORES
        assert float(record.Observed) == float(row['Observed']) and float(record.Prediction) == float(row['Prediction'])
        assert record.Model_ID == row['Model_ID'] and record.Protocol_ID == row['Protocol_ID']
        route = record['Route' if is_p5 else 'Actual_Route']
        route_proof = f'{rel(proof)}:{int(record.Historical_Data_Row)}#' + ('Route' if is_p5 else 'Actual_Route')
        if is_p5 and row['Task'] == 'UL94_V0':
            assert record.Research_Scenario == 'Exact_UL94_Reuse' and record.Score_Kind == 'HC04_Group_Held_Sigmoid_Then_Fusion'
            route = 'Exact_Reused_Pred-A'
            route_proof = f'{rel(proof)}:{int(record.Historical_Data_Row)}#Research_Scenario,Score_Kind'
        assert route, key(row)
        row.update(Actual_Route=route, Route_Receipt=route_proof, Model_SHA256=record.Model_SHA256,
                   Baseline_Tier=record.Baseline_Tier, Condition_Receipt=f'{rel(LB_POINTS)}:{row["Source_Data_Row"]}',
                   Prediction_Receipt=f'{rel(proof)}:{int(record.Historical_Data_Row)}',
                   Underlying_Prediction_Receipt=record.get('Prediction_Receipt',record.get('Prediction_Seal','')),
                   Outcome_Receipt=(record.get('Outcome_Receipt') or f'{rel(proof)}:{int(record.Historical_Data_Row)}#Observed'),
                   Endpoint_Unit=(record.get('Endpoint_Unit') or ''),
                   Interval_Source=rel(INTERVAL), Independent_Preknown_At_Prediction=False,
                   Role=record.get('Role') or ('Neat' if row['Neat']=='True' else 'Modified'),
                   Neat=row['Neat'] == 'True', Evaluation_Boundary=BOUNDARY)
        if not row['Thickness'] and key(row) in legacy_conditions.index:
            conditions = legacy_conditions.loc[key(row)]
            for column in ('Cone_Thickness_mm','LOI_Thickness_mm','UL94_Thickness_mm','Thickness_mm'):
                if conditions[column]:
                    row['Thickness'] = conditions[column]
                    row['Condition_Receipt'] = f'{rel(P4_SCORES)}:{int(conditions.Condition_Data_Row)}#{column}'
                    break
        if not row['Endpoint_Unit'] and key(row) in legacy_conditions.index:
            row['Endpoint_Unit'] = legacy_conditions.loc[key(row)].Observed_Unit
        if not row['Endpoint_Unit']:
            row['Endpoint_Unit'] = literature_units.loc[(row['Specimen_ID'],row['Task']),'Units']
        rows.append(row)
    joined = read(HERE / SCORE)
    lock = body(HERE / LOCK)
    raw = {key(row):row for row in lock['Rows']}
    for row in joined.to_dict('records'):
        payload = raw[key(row)]['Payload']
        receipt = raw[key(row)]['Original_Raw_Receipt']
        if not row['Thickness'] and key(row) in legacy_conditions.index:
            conditions = legacy_conditions.loc[key(row)]
            for column in ('Cone_Thickness_mm','LOI_Thickness_mm','UL94_Thickness_mm','Thickness_mm'):
                if conditions[column]:
                    row['Thickness'] = conditions[column]
                    receipt = f'{rel(P4_SCORES)}:{int(conditions.Condition_Data_Row)}#{column}'
                    break
        endpoint = raw[key(row)]['Endpoint_Evidence'] or {}
        old_record = p549.loc[key(row)] if key(row) in p549.index else None
        unit = endpoint.get('unit') or (old_record.Endpoint_Unit if old_record is not None else '')
        row.update(Stage='R02_Additional_Research', Probability_Positive='', Threshold='', Interval_Source=rel(INTERVAL),
                   Endpoint_Unit=unit, Condition_Receipt=receipt, Prediction_Receipt=SEAL,
                   Route_Receipt='R02_External_Predictions_Before_Labels.csv#Actual_Route',
                   Source_Data_Row='', Neat=payload['material_role']=='Neat',
                   Independent_Preknown_At_Prediction=False, Evaluation_Boundary=BOUNDARY)
        rows.append(row)
    result = pd.DataFrame(rows)
    numerical(result,['Observed','Prediction','Probability_Positive','Threshold','Flow','Thickness','Lower','Upper'])
    assert len(history) == 231 and len(result) == 231 + len(joined)
    assert not result.duplicated([*META,'Scenario','Model_ID']).any()
    assert not result.Independent_Preknown_At_Prediction.any()
    assert result.Model_ID.eq(result.Task.map(model.Model_ID)).all()
    assert result.Model_SHA256.eq(result.Task.map(model.Model_SHA256)).all()
    assert result.Protocol_ID.eq(result.Task.map(model.Protocol_ID)).all()
    intervals = [require_interval(row, interval) for row in result.to_dict('records')]
    result[['Interval_Cohort','Interval_Half_Width','Interval_Explanation']] = pd.DataFrame(intervals, index=result.index)
    result['Inherited_Or_R02_Reported_Lower'] = result['Lower']
    result['Inherited_Or_R02_Reported_Upper'] = result['Upper']
    result['Lower'] = result.Prediction-result.Interval_Half_Width
    result['Upper'] = result.Prediction+result.Interval_Half_Width
    result['Interval_Width'] = result.Upper-result.Lower
    result['Covered'] = pd.Series(pd.NA,dtype='boolean',index=result.index)
    eligible = result.Interval_Width.notna()
    result.loc[eligible,'Covered'] = result.loc[eligible,'Observed'].between(result.loc[eligible,'Lower'],result.loc[eligible,'Upper'])
    result['Residual_Prediction_Minus_Observed'] = np.where(result.Task.ne('UL94_V0'),result.Prediction-result.Observed,np.nan)
    result['Absolute_Error'] = result.Residual_Prediction_Minus_Observed.abs()
    result['BA_Pair_Mean'] = np.where(result.Task.ne('UL94_V0'),(result.Prediction+result.Observed)/2,np.nan)
    result['Source_Scenario_Copies'] = result.groupby(list(META)).Task.transform('size')
    result['Descriptive_Mixed_Selected'] = result.Scenario.eq(SCENES[2]) | result.Source_Scenario_Copies.eq(1)
    assert result.loc[result.Descriptive_Mixed_Selected].groupby(list(META)).size().eq(1).all()
    cls = result.loc[result.Task.eq('UL94_V0')]
    assert cls.Probability_Positive.between(0,1).all() and cls.Threshold.eq(0.5).all()
    assert cls.Actual_Route.eq('Exact_Reused_Pred-A').all()
    assert cls.Prediction.eq(cls.Probability_Positive.ge(0.5).astype(int)).all()
    assert result.groupby(list(META)).Observed.agg(lambda v:v.max()-v.min()).le(1e-7).all()
    return result


def panel(task, frame):
    values = [('All_Legal',frame,'','',''), ('Modified',frame.loc[~frame.Neat],'','',''),
              ('Neat_EP',frame.loc[frame.Neat],'','','')]
    for doi, sub in frame.groupby('DOI',sort=True):
        values.append(('By_Source',sub,doi,'',''))
    if task in ('PHRR','THR','Delta_PHRR','Delta_THR'):
        for flow in (35,50):
            values.append(('Cone_Flux',frame.loc[frame.Flow.eq(flow)],'',flow,''))
        for (flow,thick),sub in frame.groupby(['Flow','Thickness'],sort=True):
            values.append(('Cone_Flux_And_Actual_Thickness',sub,'',flow,thick))
    for thick,sub in frame.groupby('Thickness',sort=True):
        values.append(('Actual_Reported_Thickness',sub,'','',thick))
    if frame.Thickness.isna().any():
        values.append(('Thickness_Unreported_In_Verified_Inputs',frame.loc[frame.Thickness.isna()],'','',''))
    return values


def statistic_frames(points, model):
    scenario_perf, reliability, task_perf = [], [], []
    for task,current in model.iterrows():
        task_points=points.loc[points.Task.eq(task)]
        mixed = task_points.loc[task_points.Descriptive_Mixed_Selected]
        scenarios = {
            SCENES[1]: task_points.loc[task_points.Scenario.eq(SCENES[1])],
            SCENES[2]: task_points.loc[task_points.Scenario.eq(SCENES[2])],
            PROSPECTIVE: task_points.loc[task_points.Scenario.eq(PROSPECTIVE)],
            COMBINED: mixed,
        }
        assert all(not frame.duplicated(list(META)).any() for frame in scenarios.values())
        identity = dict(Task=task,Model_ID=current.Model_ID,Model_SHA256=current.Model_SHA256,Protocol_ID=current.Protocol_ID)
        task_perf.append(dict(**identity,Scenario=COMBINED,
            Unknown_Scored_N=len(scenarios[SCENES[1]]),Retrospective_Scored_N=len(scenarios[SCENES[2]]),
            Prospective_Independent_Scored_N=len(scenarios[PROSPECTIVE]),
            Final_Prediction_Rows=len(task_points),Unique_Mixed_Experimental_Keys=len(mixed),
            Matched_Preferred_Selected_N=int(mixed.Scenario.eq(SCENES[2]).sum()),
            Unknown_Fallback_Selected_N=int(mixed.Scenario.eq(SCENES[1]).sum()),
            Scope='Mixed descriptive performance. Prefer verified historical match per key then use unknown baseline.',
            **metrics(mixed)))
        for scene,frame in scenarios.items():
            for scope,part,doi,flux,thick in panel(task,frame):
                common = dict(**identity,Scenario=scene,Scope=scope,DOI=doi,Flux_kW_m2=flux,Actual_Thickness_mm=thick,
                    Audit_Status='Confirmed_Compliant' if len(part) else 'Missing_Evidence',
                    Evidence_Gap=('No genuine independently preknown matched baseline has been verified' if scene==PROSPECTIVE
                        else 'No legal cases in this stratum') if part.empty else '',
                    Baseline_Interpretation='Mixed descriptive cohort; separate rows report each actual baseline scenario' if scene==COMBINED else scene)
                actual = metrics(part)
                scenario_perf.append(dict(**common,**actual))
                covered = part.loc[part.Interval_Width.notna()]
                stats = {}
                if task != 'UL94_V0' and len(part):
                    stats.update(regression_stats(part.Observed.to_numpy(),part.Prediction.to_numpy()))
                    stats.update(source_intervals(part.assign(Cluster=part.DOI)))
                elif task=='UL94_V0':
                    stats = {name:actual.get(name) for name in ('TN','FP','FN','TP','Macro_F1','Accuracy','Balanced_Accuracy',
                        'Brier','ECE_5_equal_width','AP','PR_AUC_Trapezoid','ROC_AUC')}
                reliability.append(dict(**common,Scored_N=len(part),DOI_Sources=part.DOI.nunique(),
                    Actual_Routes='|'.join(sorted(part.Actual_Route.unique())), Covered_Eligible_N=len(covered),
                    Interval_Missing_N=len(part)-len(covered) if task!='UL94_V0' else '',
                    Interval_Covered_N=int(covered.Covered.sum()) if len(covered) else '',
                    PICP=float(covered.Covered.mean()) if len(covered) else '',
                    MPIW=float(covered.Interval_Width.mean()) if len(covered) else '',
                    Interval_Explanation=' | '.join(sorted(part.Interval_Explanation.unique())),
                    AD_Status_Counts_JSON=encoded(dict(Counter(part.AD_Status))),
                    Interval_Method=rel(INTERVAL), AD_Method=rel(FINAL/'F03_AD_Predeclared_Rules.json'),
                    **stats))
    return task_perf, scenario_perf, reliability


def limited_contract_review(pins, model):
    form = with_row(pins.csv(safe(FORMS)), 'Form_Row')
    eligible = with_row(pins.csv(safe(ELIG),usecols=['Specimen_ID','Task','Scenario','Runtime_Status','Runtime_Reason',
        'Reason','Audit_Status']), 'Admission_Row').set_index([*META[1:],'Scenario'],verify_integrity=True)
    cond = with_row(pins.csv(safe(CONDITIONS),usecols=['Specimen_ID','Task','Conditions_JSON','Condition_Locator',
        'Admission_Reason']), 'Condition_Row').set_index(['Specimen_ID','Task'],verify_integrity=True)
    cases = []
    for specimen in form.loc[form.Source_ID.isin(['LIT03','LIT04']) & form.Role.ne('Neat')].itertuples(index=False):
        for task in ('PHRR','THR'):
            record = cond.loc[(specimen.Specimen_ID,task)]
            admitted = eligible.loc[(specimen.Specimen_ID,task,SCENES[1])]
            raw = json.loads(record.Conditions_JSON)
            assert raw['flux_kW_m2'] == 50 and admitted.Runtime_Status == 'No_Inference'
            assert specimen.Evidence_Status == 'Potential_Risk' and admitted.Audit_Status == 'Missing_Evidence'
            cases.append(dict(DOI=specimen.DOI.casefold(),Specimen_ID=specimen.Specimen_ID,Task=task,
                Material='D-E2PG' if specimen.Source_ID=='LIT03' else '[DAmim]Ps',
                Signed_Model_ID=model.at[task,'Model_ID'],Signed_Model_SHA256=model.at[task,'Model_SHA256'],
                Protocol_ID=model.at[task,'Protocol_ID'],Signed_Resolver=model.at[task,'Resolver'],
                Flux_kW_m2=raw['flux_kW_m2'],Actual_Thickness_mm=raw.get('thickness_mm'),
                Formulation_Receipt=f'{rel(FORMS)}:{specimen.Form_Row}', Condition_Receipt=f'{rel(CONDITIONS)}:{record.Condition_Row}',
                Prior_Gate_Receipt=f'{rel(ELIG)}:{admitted.Admission_Row}', Gate='Held_Missing_Signed_Role_Input_Mapping',
                Reason=specimen.Admission_Reason, Scientific_Role=specimen.Scientific_Role,
                New_Inferences=0,Audit_Status='Missing_Evidence'))
    assert len(cases) == 16 and len({row['Specimen_ID'] for row in cases})==8
    return cases


def publish(refresh=False):
    seal = verify_seal()
    score_receipt = body(HERE / SCORE_RECEIPT)
    assert seal['Sealed_UTC'] <= score_receipt['Scored_UTC']
    assert score_receipt['Prediction_Seal_SHA256'] == digest(HERE / SEAL)
    for file,sha in score_receipt['SHA256'].items():
        assert digest(HERE / file) == sha, file
    if (HERE / CHECKPOINT).exists():
        verify()
        if not refresh:
            return
    pins = trusted()
    models = read(HERE / MODEL).set_index('Task',verify_integrity=True)
    points = assemble(pins,models)
    performance, scenario, reliability = statistic_frames(points,models)
    limited = limited_contract_review(pins,models)
    write(FINAL_POINTS,points)
    write(PERF,performance)
    write(SCENARIO_PERF,scenario)
    write(RELIABILITY,reliability)
    write(LIMITS_50,limited)
    cls = points.loc[points.Task.eq('UL94_V0')].copy()
    cls['External_Fixed_Probability_Bin'] = np.digitize(cls.Probability_Positive, np.linspace(0,1,6)[1:-1])+1
    cls['Probability_Error'] = cls.Probability_Positive-cls.Observed
    write('R03_UL94_Calibrated_Probability_By_Case.csv',cls)
    write('R03_UL94_Fixed_Probability_Reliability_Bins.csv', cls.groupby(['Scenario','External_Fixed_Probability_Bin'],
        as_index=False).agg(N=('Observed','size'),DOI_Count=('DOI','nunique'),Observed_V0_Fraction=('Observed','mean'),
                            Mean_Frozen_Probability=('Probability_Positive','mean')))
    write('R03_Residual_And_Bland_Altman_Per_Key.csv',points.loc[points.Task.ne('UL94_V0'),[
          'Task','Model_ID','Model_SHA256','Protocol_ID','DOI','Specimen_ID','Actual_Route','Scenario','Source_ID',
          'Role','Neat','Flow','Thickness','Observed','Prediction','Residual_Prediction_Minus_Observed','Absolute_Error',
          'BA_Pair_Mean','Descriptive_Mixed_Selected','Prediction_Receipt','Outcome_Receipt']])
    y_contract = LAB / 'LB08_Additional_Statistical_Evidence' / 'R3_06_Exploratory_Y_Perturbation.csv'
    pins.pin(safe(y_contract))
    write('R03_Formal_Y_Scrambling_Status.csv', [dict(Task=t, Model_ID=m.Model_ID, Formal_Repeats=0, Formal_P_Value='',
        Reason='No defensible material-group exchangeability under the frozen grouped design; current fit budget is zero',
        Prior_Source=rel(y_contract), Audit_Status='Missing_Evidence') for t,m in models.iterrows()])
    for program in (LAB/'lb_summary.py', LAB/'LB08_Additional_Statistical_Evidence'/'lb08_statistics.py'):
        pins.pin(safe(program))
    write('R03_Protected_Inputs.csv',list(pins.used.values()))
    counts = points.Scenario.value_counts().to_dict()
    boundary = f'''# R03 最终科研外验

仅纳入 12 项冻结科研模型。继承 231 条已封存预测，本轮先锁定无实测基体输入，再封存预测，最后连接实验标签。最终 {len(points)} 条合法预测覆盖 {points.DOI.nunique()} 个文献来源、{points[['DOI','Specimen_ID']].drop_duplicates().shape[0]} 个试样、{points.loc[points.Descriptive_Mixed_Selected].shape[0]} 个不同试样–任务键。无实测基体 {counts.get(SCENES[1],0)} 条，回顾性匹配 {counts.get(SCENES[2],0)} 条，真正预测前独立已知基体 {counts.get(PROSPECTIVE,0)} 条。

综合统计对每个试样–任务键优先选取合法回顾性匹配场景，其余取合法未知基体。综合表混合两种预测场景。场景分表按实际输入独立呈现总体、改性、Neat EP、文献来源、热流及有证据的实际厚度。回归偏差定义为预测减实测。Bland–Altman 使用两值均值和同方向差值。满足 LB08 原要求的分层继承整篇 DOI 成组重抽样，其区间为描述统计。单类或无变异的分类、相关性和拟合优度指标按可识别性留空。

F02 区间按原部署、实际分路和材料情景匹配。覆盖率分母只含可用冻结区间的案例，并报告缺口和均宽。UL94 沿用固定校准概率、0.5 分类阈值和五个等宽概率箱。F03 沿用既有适用域规则并保留实际分路的支持证据。拟合预算为零。正式 Y-scrambling p 值缺失的原因登记在表中。

D-E2PG 和 [DAmim]Ps 的 8 个 50 kW/m² 改性试样在 PHRR 和 THR 逐项核对签署合同。反应型共树脂和离子型共固化的角色与配方映射尚无相应签署证据。保留原合法 Neat EP 工况和实际厚度。

[科研外验逐点](R03_Final_Research_External_Predictions.csv) · [分场景评估](R03_Final_Scenario_Performance.csv) · [可靠性](R03_Final_External_Reliability_Statistics.csv) · [50 kW/m² 合同核查](R03_50kW_Modified_Contract_Review.csv)
'''
    write_text('R03_External_Statistics_Methods.md',boundary)
    artifacts = (FINAL_POINTS,PERF,SCENARIO_PERF,RELIABILITY,LIMITS_50,'R03_UL94_Calibrated_Probability_By_Case.csv',
                 'R03_UL94_Fixed_Probability_Reliability_Bins.csv','R03_Residual_And_Bland_Altman_Per_Key.csv',
                 'R03_Formal_Y_Scrambling_Status.csv','R03_Protected_Inputs.csv','R03_External_Statistics_Methods.md')
    write_json(CHECKPOINT,dict(Completed_UTC=timestamp(),Statistics_Program_SHA256=digest(Path(__file__)),
        Prediction_Seal_SHA256=digest(HERE / SEAL),
        Label_Join_Receipt_SHA256=digest(HERE / SCORE_RECEIPT),Prediction_Rows=len(points),
        Unique_Specimen_Task_Keys=int(points.Descriptive_Mixed_Selected.sum()),Scenario_Counts=counts,
        Scored_Specimens=int(points[['DOI','Specimen_ID']].drop_duplicates().shape[0]),DOI_Sources=points.DOI.nunique(),
        New_Performance_Model_Fits=0,New_Calibrator_Fits=0,New_AD_Estimator_Fits=0,
        SHA256={file:digest(HERE / file) for file in artifacts}))
    verify()


def verify():
    verified = body(HERE / CHECKPOINT)
    for file,sha in verified['SHA256'].items():
        assert digest(HERE / file)==sha, file
    all_points = read(HERE / FINAL_POINTS)
    model = read(HERE / MODEL).set_index('Task')
    perf = read(HERE / PERF)
    assert len(perf)==len(model)==12 and perf.Task.is_unique
    assert len(all_points)==verified['Prediction_Rows'] and not all_points.duplicated([*META,'Scenario','Model_ID']).any()
    assert all_points.Model_ID.eq(all_points.Task.map(model.Model_ID)).all()
    assert all_points.Model_SHA256.eq(all_points.Task.map(model.Model_SHA256)).all()
    assert all_points.Protocol_ID.eq(all_points.Task.map(model.Protocol_ID)).all()
    assert all_points[['DOI','Specimen_ID']].drop_duplicates().shape[0]==verified['Scored_Specimens']==38
    assert all_points.DOI.nunique()==verified['DOI_Sources']==11
    assert all_points.Descriptive_Mixed_Selected.eq('True').sum()==verified['Unique_Specimen_Task_Keys']
    assert all_points.Independent_Preknown_At_Prediction.eq('False').all()
    assert all_points.loc[all_points.Task.eq('UL94_V0'),'Stage'].ne('R02_Additional_Research').all()
    assert read(HERE / 'R03_Formal_Y_Scrambling_Status.csv').Formal_P_Value.eq('').all()
    assert all(verified[key]==0 for key in ('New_Performance_Model_Fits','New_Calibrator_Fits','New_AD_Estimator_Fits'))
    print('R03 verified',verified['Prediction_Rows'],'predictions,',verified['Unique_Specimen_Task_Keys'],
          'unique specimen-task keys;',verified['Scenario_Counts'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh-statistics', action='store_true', help='Rebuild derived statistics from existing seals only')
    publish(refresh=parser.parse_args().refresh_statistics)

