"""Freeze exactly the unscored final-research external scenarios and run signed inference."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent / 'V6_Final_Research_Model_Reliability_and_Interpretation'
LAB = HERE.parent / 'V6_M07_M09_Literature_Benchmark_And_Final_Screening_Preparation'
sys.path[:0] = [str(FINAL), str(LAB)]
from final_inputs import B1, B2, B3, P4, P5A, ROOT, body, digest, encoded, read, rel
from final_identity import APPS, INPUT_CONTRACT, RELEASE
from lb_external import SCENES, pin_inputs

IDENTITY = FINAL / 'F01_Final_12_Task_Model_Identity_Registry.csv'
INTERVAL = FINAL / 'F02_Research_Model_Interval_Registry.csv'
AD = FINAL / 'F03_Final_Model_AD_Contract.csv'
EXPLAIN = FINAL / 'F04_Final_Interpretation_Method_Registry.csv'
LB_POINTS = LAB / 'LB04_All_Observed_Predicted_Points.csv'
LB_SCORES = LAB / 'LB03_New_External_Predictions.csv'
P549 = B3 / 'P549_Final_Research_External_Predictions.csv'
MODEL = 'R01_Final_12_Research_Model_Registry.csv'
COVERAGE = 'R02_External_Scenario_Coverage_Matrix.csv'
ELIGIBILITY = 'R02_Additional_External_Eligibility.csv'
LOCK = 'R02_External_Prediction_Lock.json'
CHECKPOINT = 'R02_External_Inference_Checkpoint.json'
PRE = 'R02_External_Predictions_Before_Labels.csv'
SEAL = 'R02_External_Prediction_Seal.json'
SCORE = 'R02_Additional_Research_External_Predictions.csv'
SCORE_RECEIPT = 'R02_External_Label_Join_Receipt.json'
PROSPECTIVE = 'D_Research_Prospective_Independent_Known'
META = ('DOI', 'Specimen_ID', 'Task')
EXPECT = dict(LOI=23, PHRR=7, THR=7, UL94_V0=0, Tg=3, TS_MPa=10, FS_MPa=5, Char_yield=5,
              Delta_LOI=23, Delta_PHRR=7, Delta_THR=7, Delta_CY=5)
STAGES = ((B1, 'P5B1', 'P516_B1_External_Frozen_Inputs.json'),
          (B2, 'P5B2', 'P536_CCI_External_Frozen_Inputs.json'),
          (B3, 'P5B3', 'P547_S202_External_Frozen_Inputs.json'))


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write(name, rows):
    path = HERE / name
    temp = path.with_suffix(path.suffix + '.tmp')
    pd.DataFrame(rows).to_csv(temp, index=False, encoding='utf-8-sig')
    temp.replace(path)


def write_text(name, value):
    path = HERE / name
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(value, encoding='utf-8')
    temp.replace(path)


def write_json(name, value):
    write_text(name, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def safe(path):
    current = ROOT
    for part in path.relative_to(ROOT).parts:
        assert part != '..', path
        current /= part
        assert not current.is_symlink() and not current.is_junction(), current
    assert current.is_file(), current
    return current


def pin(pins, path, sha=None):
    return pins.pin(safe(path), sha)


def file_receipt(pins, path, sha=None):
    return pins.used[rel(pin(pins, path, sha))]


def key(row):
    return tuple(row[field] for field in META)


def stable_rows(frame, selected):
    return frame[list(selected)].drop_duplicates().to_dict('records')


def raw_hash(value):
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def trusted():
    pins = pin_inputs()
    pins.add_index(pin(pins, LAB / 'Artifacts_SHA256.csv'))
    for directory, prefix, _ in STAGES:
        pins.add_index(pin(pins, directory / f'{prefix}_Artifacts_SHA256.csv'))
    pins.add_index(pin(pins, P5A / 'P5A_Artifacts_SHA256.csv'))
    return pins


def registry():
    if (HERE / 'R01_Registry_Checkpoint.json').exists():
        check_r01()
        print('R01 verified registry checkpoint')
        return
    pins = trusted()
    identity = pins.csv(safe(IDENTITY)).set_index('Task', verify_integrity=True)
    deployed = pins.csv(safe(RELEASE)).set_index('Task', verify_integrity=True)
    native_input = pins.csv(safe(INPUT_CONTRACT)).set_index('Task', verify_integrity=True)
    app = pins.csv(safe(APPS))
    intervals = pins.csv(safe(INTERVAL))
    domains = pins.csv(safe(AD))
    explanations = pins.csv(safe(EXPLAIN)).set_index('Task', verify_integrity=True)
    scenes_file = FINAL / 'F01_Research_And_Application_Scenario_Contract.csv'
    scenes = pins.csv(safe(scenes_file)).query('Scope == "Research"')
    assert set(identity.index) == set(deployed.index) == set(EXPECT)
    assert len(app) == 15 and not app.duplicated(['Task', 'Scenario']).any()
    assert len(explanations) == 12
    rows = []
    for task, model in identity.iterrows():
        actual = deployed.loc[task]
        fields = ['Research_Deployment_ID', 'Research_Deployment_SHA256', 'Historical_Research_Protocol_ID']
        assert model[fields].to_list() == actual[fields].to_list(), task
        model_id, sha, protocol = model[fields]
        pin(pins, ROOT / model.Signed_Native_Bundle, sha)
        pin(pins, ROOT / model.Bound_Resolver, model.Bound_Resolver_SHA256)
        tr = domains.loc[domains.Task.eq(task)]
        ir = intervals.loc[intervals.Task.eq(task)]
        x = explanations.loc[task]
        ident = ('Model_ID', 'Model_SHA256', 'Protocol_ID')
        for frame, columns in ((tr, ident), (ir, tuple(fields)), (x.to_frame().T, ident)):
            assert set(map(tuple, frame[list(columns)].to_numpy())) == {(model_id, sha, protocol)}, task
        for c in tr[['Component_Artifact', 'Component_SHA256']].drop_duplicates().itertuples(index=False):
            if c.Component_Artifact:
                pin(pins, ROOT / c.Component_Artifact, c.Component_SHA256)
        apps = app.loc[app.Task.eq(task)]
        app_fields = ['Scenario', 'Model_ID', 'Model_SHA256', 'Protocol_ID', 'Model_Path', 'Resolver_Path', 'Resolver_SHA256']
        historical = stable_rows(apps, app_fields)
        exact = [entry for entry in historical if (entry['Model_ID'], entry['Model_SHA256']) == (model_id, sha)]
        assert len(exact) == int(task == 'UL94_V0')
        for entry in historical:
            pin(pins, ROOT / entry['Model_Path'], entry['Model_SHA256'])
            pin(pins, ROOT / entry['Resolver_Path'], entry['Resolver_SHA256'])
            entry.update(Use='Historical_Comparator', Exact_Research_Artifact_Identity=(entry in exact))
        task_scenes = scenes.loc[scenes.Task.eq(task)]
        rows.append(dict(Task=task, Model_ID=model_id, Model_SHA256=sha, Protocol_ID=protocol,
            Use='Final_Research_Model', Deployment_Stage=model.Deployment_Stage, Bundle=model.Signed_Native_Bundle,
            Resolver=model.Bound_Resolver, Resolver_SHA256=model.Bound_Resolver_SHA256,
            Native_Route_Receipt=model.Native_Active_Route_Receipt, Native_Routes_JSON=model.Native_Replay_Routes_JSON,
            Raw_And_Selected_Ordered_Feature_Contract_JSON=encoded(stable_rows(tr, ['Route','Material_Scenario',
                'Component','Component_Prediction_Weight','Component_Artifact','Component_SHA256',
                'Component_Raw_Ordered_Columns_JSON','Component_Selected_Ordered_Features_JSON','Native_Path'])),
            Baseline_Contract=model.Baseline_Contract,
            Signed_Task_Input_Contract_JSON=encoded(native_input.loc[task].to_dict()),
            Scenario_Contract_JSON=encoded(stable_rows(task_scenes, ['Scenario','Input_Use','Historical_Reference_Count',
                'External_Strict_Preknown_N','Endpoint_Conditions_And_Contract'])),
            Interval_Contract=rel(INTERVAL),
            Interval_Cohorts_JSON=encoded(stable_rows(ir, ['Cohort','Interval_Status','Half_Width','Actual_External_Route',
                'Threshold','Calibration_Component_SHA256s','Calibration_Group_B_IDs_SHA256'])),
            AD_Contract=rel(AD), AD_Rule_IDs='|'.join(sorted(tr.Rule_ID.unique())),
            Explanation_Contract=rel(EXPLAIN), Explanation_Method=x.Method, Explanation_Limit=x.Limit,
            Historical_Application_Use='Historical_Comparator', Historical_Application_Bindings_JSON=encoded(historical),
            Exact_UL94_Reuse=bool(exact), F01_Identity_Source=rel(IDENTITY), P549_Identity_Source=rel(RELEASE),
            Audit_Status='Confirmed_Compliant'))
    write(MODEL, rows)
    name = 'R01_Final_Model_Use_Contract.md'
    write_text(name, '''# R01 最终科研模型使用合同

正式科研外验、解释、设计、筛选及论文性能采用 R01 明细内 12 项冻结科研模型。F01 与 P549 逐项复核真实模型、哈希和协议，原始解析器及次序、分路、区间、适用域和解释身份均随清单登记。

15 个原应用方案保留 Historical_Comparator 身份及原绑定。UL94 两种登记持有相同工件、协议及固定 0.5 阈值，继承既有冻结概率及外验调用。

未知实测基体的推理仅调用签署的无实测基体分路。回顾性匹配基体和真正预测前独立基体分别依证据登记。Neat EP 的目标值在推理时屏蔽。条件、试样角色、结构或真实输入无法确认的情形保留门禁结论。

F02 经验区间限其冻结身份、分路和支持范围。F03 统计适用域与运行时硬门分别登记。F04/F05 解释继承其原样本、分路和证据限制。历史分组 OOF、已签署部署、调参和阈值原样保留。

证据：[R01 模型登记](R01_Final_12_Research_Model_Registry.csv) · [R01 输入回执](R01_Protected_Inputs.csv)
''')
    write('R01_Protected_Inputs.csv', list(pins.used.values()))
    write_json('R01_Registry_Checkpoint.json', dict(Completed_UTC=timestamp(), Models=len(rows), Historical_Bindings=len(app),
               Fits=0, Inferences=0, SHA256={file:digest(HERE / file) for file in (MODEL, name, 'R01_Protected_Inputs.csv')}))
    check_r01()
    print(f'R01 verified {len(rows)} research identities and {len(app)} historical bindings')


def check_r01():
    stage = body(HERE / 'R01_Registry_Checkpoint.json')
    assert stage['Models'] == 12 and stage['Historical_Bindings'] == 15
    assert all(digest(HERE / file) == sha for file, sha in stage['SHA256'].items())
    for row in read(HERE / 'R01_Protected_Inputs.csv').to_dict('records'):
        assert digest(safe(ROOT / row['Path'])) == row['SHA256'], row['Path']


def historical_key_frames(pins):
    """Only identity, coverage, and provenance columns are opened before scoring."""
    point_columns = ['Stage', 'Task', 'Scenario', 'Model_ID', 'Protocol_ID', 'Source_ID', 'DOI', 'Specimen_ID']
    points = pins.csv(safe(LB_POINTS), usecols=point_columns)
    lb_columns = point_columns[1:] + ['Model_SHA256', 'Independent_Preknown_At_Prediction']
    late = pins.csv(safe(LB_SCORES), usecols=lb_columns)
    p549_columns = ['Task', 'Model_ID', 'Protocol_ID', 'Source_ID', 'DOI', 'Record_ID', 'Model_SHA256',
                    'Strict_Independent_Preknown', 'Baseline_Tier']
    old = pins.csv(safe(P549), usecols=p549_columns).rename(columns={'Record_ID': 'Specimen_ID'})
    old.DOI = old.DOI.str.strip().str.casefold()
    late.DOI = late.DOI.str.strip().str.casefold()
    old['Scenario'] = old.Baseline_Tier.map(
        lambda tier: SCENES[2] if tier == 'Historical_Conditional' else SCENES[1])
    assert old.Strict_Independent_Preknown.eq('False').all()
    assert late.Independent_Preknown_At_Prediction.eq('False').all()
    return points, old, late


def signed_raw(pins, task):
    stage = STAGES[0] if task in ('LOI', 'UL94_V0', 'Tg', 'Char_yield', 'Delta_PHRR', 'Delta_THR') else (
        STAGES[1] if task in ('PHRR', 'THR', 'TS_MPa') else STAGES[2])
    directory, _, name = stage
    path = pin(pins, directory / name)
    data = body(path)
    rows = data['Rows'] if isinstance(data, dict) else data
    return path, {(entry['Record_ID'], entry['Task']): (index, entry)
                  for index, entry in enumerate(rows) if entry['Task'] == task}


def prepare():
    check_r01()
    if (HERE / LOCK).exists():
        lock = check_lock()
        print(f'R02 verified existing input lock, {len(lock["Rows"])} raw inputs')
        return
    pins = trusted()
    points, old, late = historical_key_frames(pins)
    model = read(HERE / MODEL).set_index('Task', verify_integrity=True)
    history = pd.concat([old, late.loc[late.Scenario.ne(SCENES[0])]], ignore_index=True)
    attached = points.loc[points.Scenario.ne(SCENES[0])].merge(
        history, on=[*META, 'Scenario', 'Model_ID', 'Protocol_ID', 'Source_ID'], validate='one_to_one')
    assert len(points) == 438 and len(points[['DOI', 'Specimen_ID']].drop_duplicates()) == 38
    assert points.DOI.nunique() == 11 and len(old) == 147 and len(attached) == len(history) == 231
    assert attached.Model_ID.eq(attached.Task.map(model.Model_ID)).all()
    assert attached.Model_SHA256.eq(attached.Task.map(model.Model_SHA256)).all()
    assert attached.Protocol_ID.eq(attached.Task.map(model.Protocol_ID)).all()
    no = {key(row) for row in attached.loc[attached.Scenario.eq(SCENES[1])].to_dict('records')}
    matched = {key(row) for row in attached.loc[attached.Scenario.eq(SCENES[2])].to_dict('records')}
    applied = points.loc[points.Scenario.eq(SCENES[0])]
    apps = {key(row) for row in applied.to_dict('records')}
    gaps = sorted((matched | apps) - no)
    assert (len(no), len(matched), len(no & matched), len(no | matched), len(apps)) == (105, 126, 29, 202, 207)
    assert len(gaps) == 102 and len(set(gaps) & matched) == 97
    assert all(Counter(gap[2] for gap in gaps)[task] == n for task, n in EXPECT.items())
    assert sum(EXPECT.values()) == len(gaps)
    p505 = pin(pins, P5A / 'P505_External_Task_Scenario_Eligibility.csv')
    p505_columns = ['Record_ID','Task','Source_ID','DOI','Material_Role','Loading_wt_pct','Actual_Main_Canonical_SMILES',
                    'Conditions_JSON','Source_File','Source_Locator','P5A_Eligibility_Disposition','Reason_or_Hard_Conditions']
    meta = read(p505, usecols=p505_columns).reset_index(names='Data_Row_Zero_Index').set_index(
        ['Record_ID','Task'], verify_integrity=True)
    receipt_index = points.assign(Data_Row=points.index+2).set_index([*META,'Scenario'], verify_integrity=True)
    raw = {task:signed_raw(pins, task) for task, n in EXPECT.items() if n}
    coverage = []
    decisions = []
    cohort = []
    for row in points.to_dict('records'):
        ident = key(row)
        coverage.append(dict(**row, Model_Use='Historical_Comparator' if row['Scenario'] == SCENES[0] else 'Final_Research_Model',
            Model_SHA256='' if row['Scenario'] == SCENES[0] else model.at[row['Task'],'Model_SHA256'],
            Coverage_Status='Inherited_Scored', Evidence=f'{rel(LB_POINTS)}:{int(receipt_index.loc[(*ident,row["Scenario"])].Data_Row)}'))
    for doi, specimen, task in gaps:
        current = model.loc[task]
        source = meta.loc[(specimen,task)]
        assert source.DOI.strip().casefold() == doi
        ident = dict(DOI=doi, Specimen_ID=specimen, Task=task, Source_ID=source.Source_ID, Scenario=SCENES[1],
                     Model_ID=current.Model_ID, Protocol_ID=current.Protocol_ID, Model_SHA256=current.Model_SHA256)
        path, library = raw[task]
        position, archived = library.get((specimen,task), (None, {}))
        payload = archived.get('Payload')
        endpoint = archived.get('Endpoint_Evidence')
        material = archived.get('Material_Evidence')
        evidence = f'{rel(p505)}:{int(source.Data_Row_Zero_Index)+2}'
        source_evidence = f'{source.Source_File}#{source.Source_Locator}'
        provenance = archived.get('Raw_Input_Receipt','')
        source_row = f'{rel(path)}#Rows[{position}]' if position is not None else ''
        reason = ''
        if not payload:
            reason = source.Reason_or_Hard_Conditions or source.P5A_Eligibility_Disposition
        elif task in {'FS_MPa','Delta_LOI','Delta_CY'} and not endpoint:
            reason = archived.get('Evidence_Reason') or 'Signed native endpoint receipt missing'
        elif task in {'Tg','Char_yield'} and not endpoint:
            reason = 'Signed native endpoint method receipt missing'
        if payload:
            assert raw_hash(payload) == archived['Raw_Input_SHA256'] and bool(provenance), (specimen,task)
            assert archived['DOI'].strip().casefold() == doi and archived['Source_ID'] == source.Source_ID
            assert (payload['material_role'] == 'Neat') == (source.Material_Role == 'Neat_Zero')
            assert float(source.Loading_wt_pct) == payload['loading_wt_pct']
            assert source.Actual_Main_Canonical_SMILES == payload['main'].get('smiles', '')
            assert set(payload) <= {'material_role','loading_wt_pct','main','co','curing','conditions','preparation','curing_class','cure_temp_c'}
        decision = dict(**ident, Role=payload['material_role'] if payload else source.Material_Role,
                        Prior_Matched=(doi,specimen,task) in matched, Prior_Application=(doi,specimen,task) in apps,
                        P505_Metadata_Receipt=evidence, Signed_Raw_Projection=source_row, Original_Raw_Receipt=provenance,
                        Source_Evidence=source_evidence, Admission='Held_Missing_Evidence' if reason else 'Locked_For_Native_Gateway',
                        Admission_Reason=reason, Resolver=current.Resolver, Resolver_SHA256=current.Resolver_SHA256)
        decisions.append(decision)
        if not reason:
            pin(pins, ROOT / current.Resolver, current.Resolver_SHA256)
            cohort.append(dict(**decision, Payload=payload, Endpoint_Evidence=endpoint, Material_Evidence=material,
                               Comparator=None, Raw_Input_SHA256=archived['Raw_Input_SHA256']))
        coverage.append(dict(**ident, Stage='R02', Model_Use='Final_Research_Model', Coverage_Status=decision['Admission'],
                             Evidence=evidence))
    for task in model.index:
        row = model.loc[task]
        coverage.append(dict(Task=task, Scenario=PROSPECTIVE, Model_ID=row.Model_ID, Model_SHA256=row.Model_SHA256,
                             Protocol_ID=row.Protocol_ID, Stage='R02', Model_Use='Final_Research_Model',
                             Coverage_Status='Missing_Evidence', Evidence='No verified independently timed exact comparator'))
    write('R02_Preflight_Eligibility.csv', decisions)
    write('R02_Preflight_Coverage.csv', coverage)
    write_json(LOCK, dict(Stage='Target_Free_Inputs_Locked', Locked_UTC=timestamp(),
        No_Measured_Matrix_Potential=len(decisions), Inherited_Research_Predictions=len(attached),
        Candidate_Keys=len(cohort), Baseline_Values_Admitted=0, External_Outcome_Columns_Loaded=False,
        New_Performance_Model_Fits=0, New_Calibrator_Fits=0, New_AD_Estimator_Fits=0,
        Registry_SHA256=digest(HERE / MODEL), Program_SHA256=digest(Path(__file__)),
        Preflight_SHA256={name:digest(HERE / name) for name in ('R02_Preflight_Eligibility.csv','R02_Preflight_Coverage.csv')},
        Signed_Input_Receipts=list(pins.used.values()), Rows=cohort))
    check_lock()
    print(f'R02 locked {len(cohort)}/102 target-free raw inputs; no comparator or outcome supplied')


def check_lock():
    lock = body(HERE / LOCK)
    assert lock['Program_SHA256'] == digest(Path(__file__))
    assert lock['Registry_SHA256'] == digest(HERE / MODEL)
    assert lock['External_Outcome_Columns_Loaded'] is False
    assert all(digest(HERE / name) == sha for name, sha in lock['Preflight_SHA256'].items())
    for proof in lock['Signed_Input_Receipts']:
        assert digest(safe(ROOT / proof['Path'])) == proof['SHA256'], proof['Path']
    assert all(row['Comparator'] is None and raw_hash(row['Payload']) == row['Raw_Input_SHA256'] for row in lock['Rows'])
    return lock


def infer():
    lock = check_lock()
    if (HERE / SEAL).exists():
        verify_seal()
        print('R02 verified existing prediction seal')
        return
    from final_explanations import Runtime
    from F03_apply_to_F05 import supports
    import F03_ad as ad

    pins = trusted()
    runtime = Runtime(pins)
    ad_registry, routes = ad.catalog()
    observations = ad.observations(ad_registry, routes)
    minimum = pins.json(safe(FINAL / 'F03_AD_Predeclared_Rules.json'))['Minimum_Groups']
    interval = pins.csv(safe(INTERVAL)).set_index(['Task','Cohort'], verify_integrity=True)
    geometries = {}
    lock_sha = digest(HERE / LOCK)
    progress = body(HERE / CHECKPOINT) if (HERE / CHECKPOINT).exists() else {'Lock_SHA256':lock_sha,'Rows':[]}
    assert progress['Lock_SHA256'] == lock_sha
    results = progress['Rows']
    assert [key(row) for row in results] == [key(row) for row in lock['Rows'][:len(results)]]
    with threadpool_limits(limits=1):
        for entry in lock['Rows'][len(results):]:
            task, payload = entry['Task'], entry['Payload']
            row = {field:value for field,value in entry.items() if field not in ('Payload','Endpoint_Evidence','Material_Evidence','Comparator')}
            stage = runtime.model.at[task,'Deployment_Stage']
            try:
                if stage == 'P5-B1':
                    result = runtime.b1.predict_raw(task,payload,comparator=None,endpoint_evidence=entry['Endpoint_Evidence'])
                elif stage == 'P5-B2':
                    result = runtime.b2.predict_raw(task,payload,comparator=None,material_evidence=entry['Material_Evidence'])
                else:
                    assert stage == 'P5-B3'
                    result = runtime.b3.predict_raw(task,payload,comparator=None,endpoint_evidence=entry['Endpoint_Evidence'])
            except ValueError as error:
                row.update(Runtime_Status='Rejected_By_Frozen_Gateway',Runtime_Reason=str(error))
            else:
                assert all(result[name] == entry[name] for name in ('Model_ID','Model_SHA256','Protocol_ID'))
                assert math.isfinite(result['Prediction']) and result['Baseline_Tier'] == 'Unavailable'
                route = result['Route']
                obs = ad.external_observation(task, dict(Record_ID=entry['Specimen_ID'], DOI=entry['DOI'],
                    **{k:entry[k] for k in ('Payload','Comparator','Endpoint_Evidence','Material_Evidence')}))
                signed_route = ad.route_name(task, obs['Categories']['Role'], obs['Tier'], routes)
                assert signed_route == route, (task, route, signed_route)
                adinfo = supports(task, route, obs, routes, observations, geometries, minimum)
                cohort = 'Neat_EP' if payload['material_role'] == 'Neat' else 'Modified_No_Measured_Fallback'
                width = None
                gap = 'No F02 interval registry entry for the signed material scenario'
                if (task,cohort) in interval.index:
                    rule = interval.loc[(task,cohort)]
                    gap = rule.Reason
                    if rule.Half_Width and rule.Actual_External_Route == route:
                        width = float(rule.Half_Width)
                prediction = float(result['Prediction'])
                row.update(Runtime_Status='Predicted', Runtime_Reason='', Prediction=prediction, Actual_Route=route,
                    Baseline_Tier=result['Baseline_Tier'], Physical_Anomaly=result.get('Physical_Anomaly',''),
                    Lower=None if width is None else prediction-width, Upper=None if width is None else prediction+width,
                    Interval_Cohort=cohort, Interval_Reason=gap,
                    Thickness=payload['conditions'].get('thickness_mm'), Flow=payload['conditions'].get('flux_kW_m2'),
                    Component_Predictions=encoded(result.get('Component_Predictions',{})),
                    Component_Weights=encoded(result.get('Component_Weights',{})),
                    Component_SHA256=result.get('Component_SHA256',''), **adinfo)
            results.append(row)
            write_json(CHECKPOINT, progress)
            print(task, entry['Specimen_ID'], row['Runtime_Status'], row['Runtime_Reason'], flush=True)
    for source,(sha,_) in ad.INPUTS.items():
        pin(pins, ROOT / source, sha)
    write(PRE, results)
    write('R02_Runtime_Input_Receipts.csv', list(pins.used.values()))
    write_json(SEAL, dict(Sealed_UTC=timestamp(), Lock_SHA256=lock_sha, Predictions_SHA256=digest(HERE / PRE),
        Runtime_Receipts_SHA256=digest(HERE / 'R02_Runtime_Input_Receipts.csv'), Attempts=len(results),
        Successful=sum(row['Runtime_Status'] == 'Predicted' for row in results), Outcome_Join_Performed=False,
        New_Performance_Model_Fits=0, New_Calibrator_Fits=0, New_AD_Estimator_Fits=0))
    verify_seal()
    print('R02 sealed', dict(Counter(row['Runtime_Status'] for row in results)))


def verify_seal():
    lock = check_lock()
    seal = body(HERE / SEAL)
    assert lock['Locked_UTC'] <= seal['Sealed_UTC']
    assert seal['Outcome_Join_Performed'] is False and seal['Attempts'] == lock['Candidate_Keys']
    assert seal['Lock_SHA256'] == digest(HERE / LOCK) and seal['Predictions_SHA256'] == digest(HERE / PRE)
    assert seal['Runtime_Receipts_SHA256'] == digest(HERE / 'R02_Runtime_Input_Receipts.csv')
    for row in read(HERE / 'R02_Runtime_Input_Receipts.csv').to_dict('records'):
        assert digest(safe(ROOT / row['Path'])) == row['SHA256'], row['Path']
    return seal


def score():
    seal = verify_seal()
    if (HERE / SCORE_RECEIPT).exists():
        receipt = body(HERE / SCORE_RECEIPT)
        assert digest(HERE / SEAL) == receipt['Prediction_Seal_SHA256']
        assert all(digest(HERE / file) == sha for file,sha in receipt['SHA256'].items())
        print('R02 verified existing post-seal outcome join')
        return
    history = read(safe(LB_POINTS), usecols=[*META,'Observed','Scenario','Source_ID']).assign(Outcome_Data_Row=lambda p:p.index+2)
    grouped = dict(tuple(history.groupby(list(META),sort=False)))
    pred = read(HERE / PRE)
    joined = []
    for row in pred.query('Runtime_Status == "Predicted"').to_dict('records'):
        same = grouped[key(row)]
        values = same.Observed.astype(float)
        assert len(values) and values.max()-values.min() <= 1e-7
        assert same.Source_ID.eq(row['Source_ID']).all()
        chosen = same.loc[same.Scenario.eq(SCENES[2])]
        chosen = same if chosen.empty else chosen
        outcome = chosen.iloc[0]
        y = float(outcome.Observed)
        p = float(row['Prediction'])
        joined.append(dict(**row, Observed=y, Absolute_Error=abs(p-y), Residual_Prediction_Minus_Observed=p-y,
                           Outcome_Receipt=f'{rel(LB_POINTS)}:{int(outcome.Outcome_Data_Row)}#Observed',
                           Prediction_Seal_SHA256=digest(HERE / SEAL), Neat=row['Role']=='Neat',
                           Independent_Preknown_At_Prediction=False, Evaluation_Boundary='Supplementary literature with development contact'))
    assert len(joined) == seal['Successful']
    join_columns = [*pred.columns,'Observed','Absolute_Error','Residual_Prediction_Minus_Observed','Outcome_Receipt',
                    'Prediction_Seal_SHA256','Neat','Independent_Preknown_At_Prediction','Evaluation_Boundary']
    write(SCORE, pd.DataFrame(joined, columns=join_columns))
    dispositions = read(HERE / 'R02_Preflight_Eligibility.csv').merge(
        pred[[*META,'Runtime_Status','Runtime_Reason']], on=list(META), how='left', validate='one_to_one')
    dispositions['Runtime_Status'] = dispositions.Runtime_Status.fillna('No_Inference_Missing_Evidence')
    dispositions['Runtime_Reason'] = dispositions.Runtime_Reason.fillna(dispositions.Admission_Reason)
    dispositions['Audit_Status'] = dispositions.Runtime_Status.map(
        {'Predicted':'Confirmed_Compliant','Rejected_By_Frozen_Gateway':'Confirmed_Issue',
         'No_Inference_Missing_Evidence':'Missing_Evidence'})
    write(ELIGIBILITY, dispositions)
    coverage = read(HERE / 'R02_Preflight_Coverage.csv')
    status = dispositions.set_index(list(META)).Runtime_Status
    planned = coverage.Stage.eq('R02') & coverage.Specimen_ID.ne('')
    coverage.loc[planned,'Coverage_Status'] = [status.loc[key(row)] for row in coverage.loc[planned].to_dict('records')]
    assert not coverage.duplicated([*META,'Scenario','Model_ID']).any()
    write(COVERAGE, coverage)
    write_json(SCORE_RECEIPT, dict(Scored_UTC=timestamp(), Prediction_Seal_SHA256=digest(HERE / SEAL),
        Outcome_Source=rel(LB_POINTS), Outcome_SHA256=digest(safe(LB_POINTS)), Joined_Rows=len(joined),
        SHA256={file:digest(HERE / file) for file in (SCORE,ELIGIBILITY,COVERAGE)}))
    print('R02 outcome join after seal:', len(joined), dict(Counter(dispositions.Runtime_Status)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['registry','prepare','infer','score'])
    globals()[parser.parse_args().step]()

