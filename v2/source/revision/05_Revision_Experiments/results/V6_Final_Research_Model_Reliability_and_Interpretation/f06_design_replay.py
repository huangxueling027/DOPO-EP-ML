"""Response replay for an existing six-endpoint formulation and signed cone probes."""
from copy import deepcopy
import argparse
import hashlib
import math
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

from final_identity import APPS, BASELINE, EXT_KEYS, RELEASE
from final_inputs import B1, B2, DESIGN_TASKS, FROZEN, HERE, P1, P6A, RESULTS, ROOT, ProtectedInputs, encoded, read, rel, write

HC05 = RESULTS / 'V6_Final_Model_Release_MI05_HC05'
P3 = RESULTS / 'V6_M07_P3_Limited_Deployment_Model_Optimization'
FIXTURE = 'DOPO_EP_0227'


def clone_condition(payload, flux, thickness):
    result = deepcopy(payload)
    result['conditions']['flux_kW_m2'] = float(flux)
    result['conditions']['thickness_mm'] = float(thickness)
    return result


def main(complete_tg=False):
    auditor = ProtectedInputs()
    registries = ['P5B1_Artifacts_SHA256.csv', 'P5B2_Artifacts_SHA256.csv']
    for folder, index in zip((B1, B2), registries, strict=True):
        auditor.add_index(auditor.pin(folder / index))
    release = auditor.csv(RELEASE).set_index('Task')
    apps = auditor.csv(APPS)
    native_apps = apps[apps.Scenario.eq('Pred-A')].set_index('Task')
    for stage, name in ((B1, 'P513_Research_Model_Deployment_Manifest.json'),
                        (B2, 'P534_CCI_Deployment_Manifest.json')):
        for task, item in auditor.json(stage / name)['Tasks'].items():
            if task not in DESIGN_TASKS:
                continue
            bundle = auditor.json(auditor.pin(
                ROOT / item['Bundle_Path'], release.at[task,'Research_Deployment_SHA256']))
            components = bundle.get('Components', {})
            components = components.values() if isinstance(components, dict) else components
            for comp in components:
                if isinstance(comp, dict) and comp.get('Model_Path') and comp.get('Model_SHA256'):
                    auditor.pin(ROOT / comp['Model_Path'], comp['Model_SHA256'])
    for task in DESIGN_TASKS:
        app = native_apps.loc[task]
        auditor.pin(ROOT / app.Model_Path, app.Model_SHA256)
        auditor.pin(ROOT / app.Resolver_Path, app.Resolver_SHA256)

    source = auditor.csv(FROZEN / 'V6_Final_Task_Feature_Values.csv')
    evidence = auditor.csv(FROZEN / 'V6_Final_Task_Eligibility.csv')
    trusted = auditor.csv(BASELINE).set_index(['Task','Record_ID'], verify_integrity=True)
    external = auditor.csv(EXT_KEYS, usecols=['Task','Cone_flux_kW_m2','Strict_Independent_Preknown'])
    assert external.Strict_Independent_Preknown.eq('False').all()
    cone = external.Task.isin(['PHRR','THR','Delta_PHRR','Delta_THR'])
    assert pd.to_numeric(external.loc[cone,'Cone_flux_kW_m2']).eq(35).all()
    conditions = auditor.csv(B1 / 'P514_CCI_Roster_Routes.csv')
    plan = auditor.json(B2 / 'P530_CCI_Training_Freeze.json')
    historical = auditor.csv(B2 / 'P535_Heat_Flux_Thickness_Response.csv')
    auditor.pin(P6A / 'P602_THR_Local_Optimization_Plan.md')
    for module in (B1/'p5b1_recovery.py', B2/'p5b2_recovery.py', HC05/'hc05_input_fixtures.py',
                   P1/'p1_apply.py', P3/'P300_SFD_BOZ_Material_Information.csv'):
        auditor.pin(module)

    for folder in (HC05, P1, B1, B2):
        sys.path.insert(0, str(folder))
    import p1_apply
    import p5b1_recovery
    import p5b2_recovery
    from hc05_input_fixtures import source_data, to_payload
    _, _, structures = source_data()

    source = source[source.Formal_Admission.eq('Yes')].set_index(['Task','Record_ID'], verify_integrity=True)
    evidence = evidence[evidence.Formal_Admission.eq('Yes')].set_index(['Task','Record_ID'], verify_integrity=True)
    query = {task: to_payload(task, source.loc[(task,FIXTURE)].to_dict(), structures) for task in DESIGN_TASKS}
    chemical = [encoded({k:v for k,v in payload.items() if k != 'conditions'}) for payload in query.values()]
    assert len(set(chemical)) == 1
    assert {evidence.at[(task,FIXTURE),'Group_B_ID'] for task in DESIGN_TASKS} == {'GB_DOPO_EP_0227'}
    assert all(item['material_role']=='Modified' for item in query.values())
    compiled = read(HERE/'F06_Heat_Flux_And_Reference_Matrix_Contract.csv').to_dict('records') if complete_tg else []
    counts = read(HERE/'F06_Actual_Inference_Registry.csv').to_dict('records') if complete_tg else []
    assert not complete_tg or len(counts)==31
    produced = {}

    def call(task, source_id, payload, scenario, probe, path='Research', comparator=None, material=None,
             required_refusal=False, endpoint_evidence=None):
        assert 'preknown_baseline' not in payload
        record = dict(Task=task, Reference_Record_ID=source_id, Model_Context=path, Scenario=scenario,
                      Probe=probe, Input_Payload_JSON=encoded(payload), Comparator_JSON=encoded(comparator),
                      Material_Evidence_JSON=encoded(material), Endpoint_Evidence_JSON=encoded(endpoint_evidence),
                      Flux_kW_m2=payload['conditions'].get('flux_kW_m2'),
                      Thickness_mm=payload['conditions'].get('thickness_mm'),
                      Independent_External_50_N=0, Strict_Preknown_External_N=0)
        recipe = {k:v for k,v in payload.items() if k!='conditions'}
        record['Recipe_SHA256'] = hashlib.sha256(encoded(recipe).encode()).hexdigest()
        result = {}
        try:
            if path == 'Original_Application' or task == 'UL94_V0':
                assert comparator is None
                result = p1_apply.predict_raw(task,'Pred-A',payload)[0]
            elif task in ('PHRR','THR','TS_MPa'):
                result = p5b2_recovery.predict_raw(task,payload,comparator=comparator,material_evidence=material)
            else:
                result = p5b1_recovery.predict_raw(task,payload,comparator=comparator,endpoint_evidence=endpoint_evidence)
        except (ValueError, RuntimeError, KeyError) as error:
            record.update(Audit_Status='Confirmed_Compliant' if required_refusal else 'Missing_Evidence',
                          Response_Status='Expected_Refusal' if required_refusal else 'Unavailable',
                          Detail=f'{type(error).__name__}: {error}')
        else:
            assert not required_refusal, f'Unexpected acceptance of invalid comparator {task}'
            expected = release.at[task,'Research_Deployment_ID'] if path=='Research' else native_apps.at[task,'Model_ID']
            assert result['Model_ID']==expected
            prediction = result['Probability_Positive'] if task=='UL94_V0' else result['Prediction']
            assert math.isfinite(prediction)
            record.update(Audit_Status='Confirmed_Compliant', Response_Status='Replayed', Model_ID=result['Model_ID'],
                          Model_SHA256=release.at[task,'Research_Deployment_SHA256'] if path=='Research' else native_apps.at[task,'Model_SHA256'],
                          Prediction=prediction, Route=result.get('Route', 'Pred-A'),
                          Components_JSON=encoded(result.get('Component_Predictions')),
                          Component_Weights_JSON=encoded(result.get('Component_Weights')),
                          Baseline_Tier=result.get('Baseline_Tier', ''),
                          Detail='Engineering response of the documented formulation; no new experimental result.')
        counts.append(dict(Task=task, Model_Context=path, Probe=probe, Prediction_Gateway_Attempts=1,
                           Successful_Gateway_Responses=int(bool(result)), New_Performance_Fits=0))
        compiled.append(record)
        return record

    tg_row=evidence.loc[('Tg',FIXTURE)]
    assert tg_row.Method_Label=='DMA_historical_or_source_verified'
    assert '"method":"DMA"' in tg_row.Conditions_JSON
    tg_receipt=dict(method='DMA', evidence_id=f'V6_Final_Task_Eligibility.csv:Tg/{FIXTURE} ({tg_row.Evidence_Class})')
    if complete_tg:
        initial=[r for r in compiled if r['Task']=='Tg' and r['Model_Context']=='Research']
        assert len(initial)==1 and initial[0]['Response_Status']=='Unavailable'
        assert 'evidence-backed DMA endpoint' in initial[0]['Detail']
        initial[0].update(Probe='Missing_DMA_Endpoint_Evidence_Gate',Response_Status='Expected_Refusal',
                          Audit_Status='Confirmed_Compliant')
        with threadpool_limits(limits=1):
            replay=call('Tg',FIXTURE,query['Tg'],'No_Measured_Matrix','Common_Existing_Formulation',endpoint_evidence=tg_receipt)
        assert replay['Response_Status']=='Replayed'
        save(compiled,counts,auditor)
        return

    with threadpool_limits(limits=1):
        for task, origin in query.items():
            settings = [(35,2),(35,3),(35,4),(50,2),(50,3),(50,4)] if task in ('PHRR','THR') else [(None,None)]
            for flux, mm in settings:
                payload = clone_condition(origin,flux,mm) if flux else origin
                res = call(task,FIXTURE,payload,'No_Measured_Matrix','Common_Existing_Formulation',
                           endpoint_evidence=tg_receipt if task=='Tg' else None)
                if task=='UL94_V0':
                    res['Original_Application_Exact_Reuse'] = True
                elif (flux,mm) in ((35,3),(50,3),(None,None)):
                    call(task,FIXTURE,payload,'No_Measured_Matrix','Common_Existing_Formulation','Original_Application')
                if flux:
                    matched = conditions[conditions.Task.eq(task)
                        & pd.to_numeric(conditions.Heat_Flux_kW_m2,errors='coerce').eq(flux)
                        & pd.to_numeric(conditions.Thickness_mm,errors='coerce').eq(mm)]
                    res.update(Archived_Joint_Row_Support=len(matched), Archived_Joint_Group_B_Support=matched.Group_B_ID.nunique())
                    produced[task,flux,mm] = res

        for task in ('PHRR','THR'):
            fixture = plan['Tasks'][task]['Probe_Fixtures']['Matched']
            matched = call(task,fixture['Record_ID'],fixture['Payload'],'Retrospective_Matched_Matrix',
                           'Signed_35_3_Reference', comparator=fixture['Comparator'],material=fixture['Material'])
            assert matched['Response_Status']=='Replayed'
            altered = clone_condition(fixture['Payload'],50,3)
            call(task,fixture['Record_ID'],altered,'Invalid_Borrowed_35_kW_m2_Reference','Mismatch_Gate_Flux',
                 comparator=fixture['Comparator'],material=fixture['Material'],required_refusal=True)
            altered = clone_condition(fixture['Payload'],35,4)
            call(task,fixture['Record_ID'],altered,'Invalid_Borrowed_3_mm_Reference','Mismatch_Gate_Thickness',
                 comparator=fixture['Comparator'],material=fixture['Material'],required_refusal=True)
            original = query[task]
            row = trusted.loc[(task,FIXTURE)]
            assert original['conditions']['flux_kW_m2']==50 and original['conditions']['thickness_mm']==3
            assert row.Effective_Uses_Measured_Baseline=='True' and row.Pair_Ledger_Admitted=='Yes'
            assert row.Named_Control_Record_ID=='DOPO_EP_0226'
            comparator = dict(value=float(row.Measured_Input_Value), endpoint=task,
                              unit='kW/m²' if task=='PHRR' else 'MJ/m²',
                              evidence_id=f'P503:{task}/{FIXTURE}', control_id=row.Named_Control_Record_ID,
                              specimen_id=FIXTURE, matched_conditions=original['conditions'],
                              tier=row.Baseline_Stratum, conditions_verified=True)
            matched = call(task,FIXTURE,original,'Retrospective_Matched_Matrix','Same_Existing_Formulation_At_Recorded_50',
                           comparator=comparator, material={} if task=='THR' else None)
            assert matched['Response_Status']=='Replayed'

    for (task, flux, mm), record in produced.items():
        p35=produced[task,35,mm].get('Prediction')
        p50=produced[task,50,mm].get('Prediction')
        p3=produced[task,flux,3].get('Prediction')
        this=record.get('Prediction')
        record['Same_Recipe_50_Minus_35'] = p50-p35 if p35 is not None and p50 is not None else None
        record['Same_Recipe_Thickness_Minus_3'] = this-p3 if this is not None and p3 is not None else None

    for row in historical.itertuples():
        assert row.Model_ID==release.at[row.Task,'Research_Deployment_ID']
        compiled.append(dict(Task=row.Task, Reference_Record_ID=row.Reference_Record, Model_Context='Research_Archived_P535',
                             Scenario='Recorded_Matrix_If_Provided', Probe=row.Probe, Route=row.Route,
                             Flux_kW_m2=row.Heat_Flux, Thickness_mm=row.Thickness_mm, Prediction=row.Prediction,
                             Model_ID=row.Model_ID, Model_SHA256=release.at[row.Task,'Research_Deployment_SHA256'],
                             Archived_Joint_Row_Support=row.Support_Count, Archived_Joint_Group_B_Support=row.Support_Groups,
                             Same_Recipe_50_Minus_35=row.Prediction_50_minus_35, Response_Status='Identity_Checked_Reuse',
                             Detail=row.Support_Boundary, Audit_Status=row.Status, Archived_Source=rel(B2/'P535_Heat_Flux_Thickness_Response.csv')))
    save(compiled,counts,auditor)


def save(compiled, counts, auditor):
    write('F06_Heat_Flux_And_Reference_Matrix_Contract.csv', compiled)
    write('F06_Actual_Inference_Registry.csv', counts)
    write('F06_Protected_Inputs.csv', sorted(auditor.used.values(),key=lambda row:row['Path']))
    print(f'F06 attempts={len(counts)}, successful={sum(int(r["Successful_Gateway_Responses"]) for r in counts)}, fits=0')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--complete-tg',action='store_true')
    main(parser.parse_args().complete_tg)
