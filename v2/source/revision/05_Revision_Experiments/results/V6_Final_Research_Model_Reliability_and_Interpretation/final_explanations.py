"""F04/F05 target-free evaluation of fixed inputs with the accepted V6 runtimes."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from final_inputs import (
    B1, B2, B3, DESIGN_TASKS, FROZEN, HERE, M48, P1, P4, ROOT,
    ProtectedInputs, encoded, read, rel, write,
)

M08 = M48 / 'M08_SHAP_Applicability_Domain'
LOCK = P4 / 'I102_Probe_Input_Lock.json'
PLAN = P4 / 'I102_I104_Probe_Preregistration.json'
CLOSURE = 1e-8
ATOL, RTOL = 1e-10, 1e-12
CAUTION = 'Local full-model association in fixed computational scenes. Chemistry and formulation shifts are coupled. No chemical causality, population ranking or cross-endpoint material performance.'
DELTA_CAUTION = 'Frozen delta response equals modified absolute target minus its documented comparator. An admitted measured comparator may also enter X or response restoration. A sensitivity involving it reflects mathematical coupling and possibly a route change.'
RULES = {
    'R01': ('P–X linkage and linked heteroatom stoichiometry', ('E01',)),
    'R02': ('Aromatic backbone and benzannulation', ('E02',)),
    'R03': ('Diaryl linker identity and heteroatom composition', ('E03', 'E04')),
    'R04': ('One versus two DOPO motifs with coupled alkene consumption', ('E05', 'E06')),
    'R05': ('Additional phenolic hydroxyl on reactive formulation', ('E07',)),
}


def check_locked_pair(a, b):
    edited = deepcopy(a)
    edited['main']['smiles'] = b['main']['smiles']
    if a['main']['smiles'] == b['main']['smiles'] or edited != b:
        raise ValueError('Locked pair must change exactly main.smiles')


def compare_scores(a, b):
    if np.isclose(a, b, atol=ATOL, rtol=RTOL):
        return 'Indistinguishable', 'Zero'
    return 'Nonzero_Response', 'Up' if b > a else 'Down'


def require_weighted_closure(values, weights, prediction):
    if values.keys() != weights.keys() or any(weight < 0 for weight in weights.values()) or not math.isclose(sum(weights.values()), 1., abs_tol=1e-12):
        raise ValueError('Invalid registered fusion weights')
    error = abs(sum(weights[key] * value for key, value in values.items()) - prediction)
    if error > CLOSURE:
        raise ValueError('Full-function weighted closure failed')
    return error


def hash_json(value):
    return sha256(encoded(value).encode('utf-8')).hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(encoded(value) + '\n', encoding='utf-8')
    tmp.replace(path)


def ordered_dict(series):
    return {key: None if pd.isna(val) else float(val) for key, val in series.items()}


class Runtime:
    def __init__(self, pins):
        for path in (B1, B2, B3, P1, P4):
            sys.path.insert(0, str(path))
        import p5b1_recovery as b1
        import p5b2_recovery as b2
        import p546_s202 as b3
        import p1_apply
        import i102_i104_runtime as m08p1

        self.b1, self.b2, self.b3, self.p1, self.m08p1 = b1, b2, b3, p1_apply, m08p1
        self.stable, self.release = b1.stable, b1.release
        self.pins = pins
        self.rows, self.evidence, self.vectors, self.payloads = [], [], {}, []
        for path in (B1/'P5B1_Artifacts_SHA256.csv', B2/'P5B2_Artifacts_SHA256.csv', P4/'Artifacts_SHA256.csv', M08/'M08_Artifacts_SHA256.csv'):
            pins.add_index(pins.pin(path))
        self.model = pins.csv(B3 / 'P549_Final_12_Task_Model_Registry.csv').set_index('Task', verify_integrity=True)
        self.apps = pins.csv(P4 / 'P401_Final_Model_Binding_Registry.csv').query('Scenario == "Pred-A"').set_index('Task', verify_integrity=True)
        self.groups = pins.csv(FROZEN / 'Group_B_Final_Membership.csv').set_index('Record_ID', verify_integrity=True).Group_B_ID.to_dict()
        self.reg1, self.reg2, self.reg3 = (pins.json(stage.MANIFEST)['Tasks'] for stage in (b1, b2, b3))
        self.ul_bundle = pins.json(ROOT / self.apps.loc['UL94_V0', 'Model_Path'], self.model.loc['UL94_V0', 'Research_Deployment_SHA256'])
        self.ul_components = self.ul_bundle['Components']
        for item in self.ul_components:
            for asset in (item, item['Calibrator']):
                pins.pin(ROOT / asset['Model_Path'], asset['Model_SHA256'])
        for task, row in self.model.iterrows():
            if task == 'UL94_V0':
                if (row.Research_Deployment_ID, row.Research_Deployment_SHA256) != tuple(self.apps.loc[task, ['Model_ID', 'Model_SHA256']]):
                    raise ValueError('UL94 exact-reuse identity failed')
                continue
            registrations = {'P5-B1': self.reg1, 'P5-B2': self.reg2, 'P5-B3': self.reg3}
            item = registrations[row.Deployment_Stage][task]
            if row.Deployment_Stage == 'P5-B3':
                bundle = pins.json(ROOT / item['Native_Manifest_Path'], row.Research_Deployment_SHA256)
                components = bundle['Components'].values()
            else:
                bundle = pins.json(ROOT / item['Bundle_Path'], row.Research_Deployment_SHA256)
                components = bundle['Components']
                if isinstance(components, dict):
                    components = components.values()
            for component in components:
                pins.pin(ROOT / component['Model_Path'], component['Model_SHA256'])

    def vector(self, predictor, frame, extra, fragments):
        stable = self.stable
        masked = stable.descriptor.mask_frame(frame, fragments) if predictor.mode in stable.MASKED_MODES else frame
        selected = predictor.prep['Selector'].transform(masked).loc[:, predictor.prep['Core_Columns']]
        if predictor.prep['Extra_Stats']:
            transformed = stable.j.transform_extras(extra, predictor.prep['Extra_Stats'])
            selected = pd.concat((selected, transformed), axis=1)
        if predictor.support is not None:
            observed = stable.actual_observations(masked, extra, list(masked.index), list(selected.columns))
            selected, _ = predictor.support.apply(selected, observed, audit=False)
        return ordered_dict(selected.iloc[0])

    def call(self, task, context, record, payload, *, comparator=None, endpoint=None, material=None):
        number = len(self.rows) + 1
        call = f'F04F05-{number:03d}'
        model = self.model.loc[task]
        data = dict(Payload=payload, Comparator=comparator, Endpoint_Evidence=endpoint, Material_Evidence=material)
        self.payloads.append(dict(Call_ID=call, **data))
        trace, vectors, probabilities, cci_trace = [], [], [], []
        stable, release = self.stable, self.release
        restore, original_predict = stable.mechanisms.restore, stable.StabilityPredictor.predict
        focused_effect = self.b2.focus.effect_prediction
        cci_prediction = self.b2.predict_component
        cal_input = release.engine.calibration_input

        def trace_restore(spec, values, base, state):
            restored = restore(spec, values, base, state)
            path = spec.get('Path', 'Fallback')
            offset = stable.mechanisms._offset(np.asarray(base), path, state)
            trace.append(dict(Estimator_Score=float(values[0]), Restored_Component_Output=float(restored[0]),
                              Offset=float(np.asarray(offset).reshape(-1)[0]), Native_Path=path,
                              Target_Transform=state['Transform'], State=state, Restore_Contract='Native integrated restoration'))
            return restored

        def trace_focused(values, base, state):
            restored = focused_effect(values, base, state)
            offset = focused_effect(np.zeros_like(values), base, state)
            trace.append(dict(Estimator_Score=float(values[0]), Restored_Component_Output=float(restored[0]),
                              Offset=float(offset[0]), Native_Path='Focused effect', Target_Transform=state['mode'],
                              State=state, Restore_Contract='Focused effect prediction'))
            return restored

        def trace_predict(instance, frame, extra=None, baseline=None, *, applicability=None):
            result = original_predict(instance, frame, extra, baseline, applicability=applicability)
            vectors.append(dict(Feature_Values=self.vector(instance, frame, extra, applicability),
                                Candidate=instance.spec.get('ID', ''), Predictor_Mode=instance.mode))
            return result

        def trace_calibration(score):
            probabilities.append(float(np.asarray(score).reshape(-1)[0]))
            return cal_input(score)

        def trace_cci(task, component, payload, comparator, material):
            before = len(trace)
            value = cci_prediction(task, component, payload, comparator, material)
            if len(trace) == before:
                # The Focused direct component supplies original-scale predictions without effect restoration.
                if component['Recipe']['Kind'] != 'Focused':
                    raise ValueError('No native restoration trace for active Stable component')
                trace.append(dict(Estimator_Score=value, Restored_Component_Output=value, Offset=0.,
                                  Native_Path='Focused direct', Target_Transform=component['Recipe']['Spec']['Transform'],
                                  State={}, Restore_Contract='Issued Focused original-scale direct component'))
            if len(trace) != before + 1:
                raise ValueError('CCI component emitted multiple restoration traces')
            cci_trace.append(trace[-1])
            return value

        base_endpoint = {'Delta_LOI': 'LOI', 'Delta_PHRR': 'PHRR', 'Delta_THR': 'THR', 'Delta_CY': 'Char_yield'}.get(task, task)
        unit = 'V-0 calibrated probability' if task == 'UL94_V0' else self.b1.raw.UNITS[base_endpoint]
        row = dict(Call_ID=call, Task=task, Context=context, Unit=unit, Reference_Record_ID=record,
                   Group_B_ID=self.groups.get(record, ''), Input_SHA256=hash_json(data), Model_ID=model.Research_Deployment_ID,
                   Model_SHA256=model.Research_Deployment_SHA256, Protocol_ID=model.Historical_Research_Protocol_ID,
                   Estimator_Fits=0, Status='Confirmed_Compliant')
        with ExitStack() as stack:
            for obj, method, fn in ((self.b2, 'predict_component', trace_cci),
                                    (stable.mechanisms, 'restore', trace_restore), (stable.StabilityPredictor, 'predict', trace_predict),
                                    (self.b2.focus, 'effect_prediction', trace_focused), (release.engine, 'calibration_input', trace_calibration)):
                stack.enter_context(patch.object(obj, method, fn))
            try:
                if task == 'UL94_V0':
                    out = self.p1.predict_raw(task, 'Pred-A', payload)[0]
                    score = out['Probability_Positive']
                    route = 'Exact_Released_Pred-A_Sigmoid_Then_Fusion'
                    out.update(Route=route, Baseline_Tier='Unavailable', Model_SHA256=row['Model_SHA256'], Prediction=score,
                               Protocol_ID=row['Protocol_ID'], Class=out['Prediction'])
                elif model.Deployment_Stage == 'P5-B1':
                    out = self.b1.predict_raw(task, payload, comparator=comparator, endpoint_evidence=endpoint)
                elif model.Deployment_Stage == 'P5-B2':
                    out = self.b2.predict_raw(task, payload, comparator=comparator, material_evidence=material)
                else:
                    out = self.b3.predict_raw(task, payload, endpoint_evidence=endpoint, comparator=comparator)
            except ValueError as exc:
                row.update(Status='Missing_Evidence', Failure=f'{type(exc).__name__}: {exc}',
                           Active_Components_Inferred=len(trace) if not probabilities else len(probabilities))
                self.rows.append(row)
                return row
        if (out['Model_ID'], out['Model_SHA256'], out['Protocol_ID']) != (row['Model_ID'], row['Model_SHA256'], row['Protocol_ID']):
            raise ValueError(f'{task}: live model identity mismatch')
        if task == 'UL94_V0':
            values, weights = {}, {}
            for item, p_raw, weight in zip(self.ul_components, probabilities, (self.ul_bundle['Weight'], 1 - self.ul_bundle['Weight']), strict=True):
                cal = release.joblib.load(ROOT / item['Calibrator']['Model_Path'])
                restored = float(cal.predict_proba(cal_input(np.asarray([p_raw])))[0, 1])
                name = item['Selection']['ID']
                values[name], weights[name] = restored, weight
                trace.append(dict(Estimator_Score=p_raw, Restored_Component_Output=restored, Offset=None,
                                  Native_Path='UL94 calibrated probability', Target_Transform='Frozen group-held sigmoid',
                                  State=dict(Calibrator_SHA256=item['Calibrator']['Model_SHA256']),
                                  Restore_Contract='Independent calibration replay of captured actual raw probability'))
        else:
            values = out.get('Component_Predictions', {out['Route']: out['Prediction']})
            weights = out.get('Component_Weights', {out['Route']: 1.})
        if cci_trace and cci_trace != trace:
            raise ValueError('CCI restoration trace order differs from issued component order')
        closure = require_weighted_closure(values, weights, out['Prediction'])
        self.vectors[call] = vectors
        row.update(Prediction=out['Prediction'], Route=out['Route'], Baseline_Tier=out['Baseline_Tier'],
                   Component_Predictions_JSON=encoded(values), Component_Weights_JSON=encoded(weights),
                   Absolute_Fusion_Closure_Error=closure, Class=out.get('Class'), Threshold=out.get('Threshold'),
                   Physical_Anomaly=out.get('Physical_Anomaly', ''), Comparator_Evidence_ID=comparator['evidence_id'] if comparator else '',
                   Active_Components_Inferred=len(values), Calibration_Probability_Evaluations=2 * len(values) if task == 'UL94_V0' else 0,
                   Baseline_Timing_Use='Archived training fixture tiers only. No independent prospective evaluation claim.',
                   Runtime_Use='Complete issued raw function in route/endpoint units')
        self.rows.append(row)
        if len(trace) > len(values) or len(trace) == len(values) and any(
                not math.isclose(t['Restored_Component_Output'], v, rel_tol=RTOL, abs_tol=CLOSURE)
                for t, v in zip(trace, values.values(), strict=True)):
            raise ValueError(f'{task}: traced component output differs from issued prediction')
        evidence_base = dict(Task=task, Model_ID=row['Model_ID'], Model_SHA256=row['Model_SHA256'],
                             Protocol_ID=row['Protocol_ID'], Context=context, Call_A=call, Route_A=row['Route'],
                             Reference_Record_ID=record, Group_B_ID=row['Group_B_ID'], Unit=unit, Scope='Active component; complete issued output in this route separately recorded',
                             Raw_Endpoint_Output=out['Prediction'], Source='F04_F05_Prediction_Call_Registry.csv',
                             Status='Confirmed_Compliant')
        for idx, (component, value) in enumerate(values.items()):
            transformed = trace[idx] if len(trace) == len(values) else None
            self.evidence.append(dict(**evidence_base, Method='Prediction-component arithmetic', Component=component,
                Value=value, Weight=weights[component], Weighted_Contribution=weights[component] * value,
                Estimator_Score=transformed['Estimator_Score'] if transformed else None,
                Target_Transform=transformed['Target_Transform'] if transformed else 'Direct original-scale component or mixed-family trace',
                Offset=transformed['Offset'] if transformed else None,
                Restored_Signal_Net_Offset=(value - transformed['Offset']) if transformed and transformed['Offset'] is not None else None,
                Restore_State_JSON=encoded(transformed) if transformed else '', Closure_Error=closure,
                Limit=DELTA_CAUTION if task.startswith('Delta_') else CAUTION))
        return row


def contrast(runtime, left, right, context, block):
    if 'Prediction' not in left or 'Prediction' not in right:
        return
    left_identity = (left['Task'], left['Model_ID'], left['Model_SHA256'], left['Reference_Record_ID'])
    right_identity = (right['Task'], right['Model_ID'], right['Model_SHA256'], right['Reference_Record_ID'])
    if left_identity != right_identity:
        raise ValueError('Contrast does not have matching endpoint, model and recipe')
    task = left['Task']
    runtime.evidence.append(dict(Task=task, Model_ID=left['Model_ID'], Model_SHA256=left['Model_SHA256'],
        Protocol_ID=left['Protocol_ID'], Context=context, Unit=left['Unit'], Reference_Record_ID=left['Reference_Record_ID'],
        Group_B_ID=left['Group_B_ID'], Call_A=left['Call_ID'], Call_B=right['Call_ID'], Route_A=left['Route'], Route_B=right['Route'],
        Scope='Complete issued raw prediction function. Route can change in baseline-availability contrasts.',
        Method='Legal paired raw block sensitivity', Feature_Block=block,
        Prediction_A=left['Prediction'], Prediction_B=right['Prediction'], Value=right['Prediction'] - left['Prediction'],
        Route_Changed=left['Route'] != right['Route'], Source='F04_F05_Prediction_Call_Registry.csv',
        Limit=DELTA_CAUTION if task.startswith('Delta_') else CAUTION, Status='Confirmed_Compliant'))


def frozen_samples(b1_freeze, b2_freeze, b3_freeze):
    for task, item in b1_freeze['Tasks'].items():
        for name, fixture in item['Probe_Fixtures'].items():
            yield task, name, fixture, fixture['Endpoint_Evidence'], None
    for task, item in b2_freeze['Tasks'].items():
        for name, fixture in item['Probe_Fixtures'].items():
            yield task, name, fixture, None, fixture['Material']
    for task, samples in b3_freeze['Tasks'].items():
        for fixture in samples:
            yield task, fixture['Tier'], fixture, fixture['Endpoint'], None


def explanation_samples(runtime, b1_freeze, b2_freeze, b3_freeze):
    for task, name, fixture, endpoint, material in frozen_samples(b1_freeze, b2_freeze, b3_freeze):
        rid, payload, comparator = (fixture[key] for key in ('Record_ID', 'Payload', 'Comparator'))
        recorded = runtime.call(task, f'F04_signed_{name}', rid, payload, comparator=comparator, endpoint=endpoint, material=material)
        if comparator is not None:
            withheld = runtime.call(task, f'F04_signed_{name}_comparator_withheld', rid, payload, endpoint=endpoint, material=material)
            contrast(runtime, recorded, withheld, f'{name}: comparator withheld at identical recipe and conditions', 'Measured comparator availability and its induced model route')


def exact_ul94_shap(runtime):
    pins = runtime.pins
    identity_path = M08 / 'M08_Application_Explanation_Identity.csv'
    item = pins.csv(identity_path).query('Task == "UL94_V0"').iloc[0]
    protocol = pins.json(M08 / 'M08_Application_SHAP_Protocol.json')
    source = M08 / 'M08_Application_SHAP_Local.csv'
    values = pins.csv(source).query('Task == "UL94_V0"')
    model = runtime.model.loc['UL94_V0']
    pins.pin(ROOT / runtime.apps.loc['UL94_V0', 'Resolver_Path'], runtime.apps.loc['UL94_V0', 'Resolver_SHA256'])
    if (item.Model_ID, item.Model_SHA256, item.Scenario) != (model.Research_Deployment_ID, model.Research_Deployment_SHA256, 'Pred-A'):
        raise ValueError('Prior SHAP exact model and scene identity failed')
    if set(values.Model_ID) != {item.Model_ID} or set(values.Scenario) != {item.Scenario} or set(values.Protocol_ID) != {protocol['Protocol_ID']}:
        raise ValueError('Prior SHAP evidence identity failed')
    references = []
    for rid, group in values.groupby('Record_ID', sort=False):
        item0 = group.iloc[0]
        reference = item0.Reference_Record_IDs.split('|')
        reference_groups = item0.Reference_Group_IDs.split('|')
        if ([runtime.groups[key] for key in reference] != reference_groups or runtime.groups[rid] != item0.Group_B_ID
                or item0.Group_B_ID in reference_groups or group.Feature_Block.nunique() != len(protocol['Blocks'])):
            raise ValueError('Prior SHAP cohort/background mismatch')
        error = abs(float(item0.Reference_Score) + group.SHAP.astype(float).sum() - float(item0.Exact_Full_Score))
        if error > CLOSURE:
            raise ValueError('Prior SHAP additivity error in exact release')
        references.append(dict(Record_ID=rid, Group_B_ID=item0.Group_B_ID, Background_Record_IDs=reference, Background_Group_B_IDs=reference_groups))
        for row in group.itertuples(index=False):
            runtime.evidence.append(dict(Task='UL94_V0', Model_ID=row.Model_ID, Model_SHA256=item.Model_SHA256,
                Protocol_ID=model.Historical_Research_Protocol_ID, Method='Exact reused whole-function grouped raw Shapley',
                Method_Protocol=row.Protocol_ID, Scope='Complete calibrated Pred-A probability on finite training probe panel',
                Context=row.Cohort_ID, Reference_Record_ID=rid, Group_B_ID=row.Group_B_ID, Unit='V-0 calibrated probability',
                Feature_Block=row.Feature_Block, Value=float(row.SHAP), Reference_Score=float(row.Reference_Score),
                Raw_Endpoint_Output=float(row.Exact_Full_Score), Closure_Error=error, Background_Record_IDs=row.Reference_Record_IDs,
                Background_Group_B_IDs=row.Reference_Group_IDs, Source=rel(source), Limit=CAUTION, Status='Confirmed_Compliant'))
    return dict(Previous_Raw_Calls=int(float(item.Native_Prediction_Calls)), Sampling_Seed=protocol['Seed'],
                Source=rel(source), Background_JSON=encoded(references), Archived_N_Explained=len(references))


def vector_comparison(runtime, left, right):
    av, bv = (runtime.vectors.get(row['Call_ID'], []) for row in (left, right))
    if len(av) != len(bv) or not av:
        return []
    changes = []
    for a, b in zip(av, bv, strict=True):
        if (a['Candidate'], a['Feature_Values'].keys()) != (b['Candidate'], b['Feature_Values'].keys()):
            raise ValueError('Editing changed the active feature contract')
        x, y = a['Feature_Values'], b['Feature_Values']
        changed = {name: (x[name], y[name]) for name in x if (x[name] is None) != (y[name] is None)
                   or x[name] is not None and y[name] is not None and not np.isclose(x[name], y[name], atol=ATOL, rtol=RTOL)}
        changes.append(dict(Candidate=a['Candidate'], Predictor_Mode=a['Predictor_Mode'], Active_Selected_Features=len(x),
                            Vector_A_SHA256=hash_json(x), Vector_B_SHA256=hash_json(y), Coordinates_Changed=changed))
    return changes


def structure_edits(runtime, lock, plan):
    expected = {(pair[0], task) for pair in plan['Pairs'] for task in DESIGN_TASKS}
    actual = {(row['Pair_ID'], row['Task']) for row in lock['Pairs']}
    if expected != actual or len(lock['Pairs']) != len(expected):
        raise ValueError('Inherited edit panel differs from the exact seven by six design')
    rows = []
    for item in lock['Pairs']:
        task, pair, rid = (item[key] for key in ('Task', 'Pair_ID', 'Recipe_Record_ID'))
        a, b = item['Payload_A'], item['Payload_B']
        model = runtime.model.loc[task]
        row = {key: val for key, val in item.items() if key not in ('Payload_A', 'Payload_B', 'Model_ID', 'Model_SHA256', 'Scenario')}
        row.update(Model_ID=model.Research_Deployment_ID, Model_SHA256=model.Research_Deployment_SHA256,
                   Protocol_ID=model.Historical_Research_Protocol_ID,
                   Scenario='Unknown measured matrix; original endpoint-specific M08-P1 recipe',
                   Matrix_Evidence='Comparator withheld by the frozen M08-P1 unknown-matrix scene',
                   Recipe_Evidence=rel(LOCK), Computed_Block='Main SMILES, regenerated descriptors and coupled composition features',
                   Limit=CAUTION, Prior_Application_Model_ID=item['Model_ID'], Prior_Application_SHA256=item['Model_SHA256'])
        if a is None or b is None:
            row.update(Status='Missing_Evidence', Response_Status='No_Qualifying_Actual_Training_Recipe')
        else:
            check_locked_pair(a, b)
            endpoint = runtime.b1.endpoint_fixture(task, rid)
            results = [runtime.call(task, f'F05_{pair}_{side}', rid, payload, endpoint=endpoint) for side, payload in (('A', a), ('B', b))]
            left, right = results
            row.update(Fixed_Raw_Recipe_JSON=encoded({**a, 'main': {k: v for k, v in a['main'].items() if k != 'smiles'}}),
                       Conditions_JSON=encoded(a['conditions']), Chemistry_A_JSON=encoded(runtime.m08p1.formulation_chemistry(task, a)),
                       Chemistry_B_JSON=encoded(runtime.m08p1.formulation_chemistry(task, b)))
            for side, score in zip(('A', 'B'), results, strict=True):
                for key in ('Call_ID', 'Prediction', 'Route', 'Baseline_Tier', 'Unit', 'Class', 'Failure', 'Input_SHA256', 'Physical_Anomaly'):
                    row[f'{key}_{side}'] = score.get(key)
            if 'Prediction' in left and 'Prediction' in right:
                status, direction = compare_scores(left['Prediction'], right['Prediction'])
                changes = vector_comparison(runtime, left, right)
                if changes and direction != 'Zero' and not any(change['Coordinates_Changed'] for change in changes):
                    raise ValueError('Prediction changed while all traced active model coordinates remained identical')
                row.update(Status='Confirmed_Compliant', Response_Status=status, Response_Direction=direction,
                           Delta_B_Minus_A=right['Prediction'] - left['Prediction'], Active_Vector_Trace_JSON=encoded(changes),
                           Active_Selected_Changed_Count=len({col for change in changes for col in change['Coordinates_Changed']}) if changes else None,
                           AD_Status='Raw resolver gates applied. See F03 for independent statistical support rules; pair-specific AD classification not assumed.')
                contrast(runtime, left, right, f'F05 fixed structure edit {pair}', 'Main structure and induced derived features')
            else:
                row.update(Status='Missing_Evidence', Response_Status='Hard_Refusal_Or_Runtime_Failure')
        rows.append(row)
    return rows


def design_rules(rows):
    out = []
    for rule, (dimension, pairs) in RULES.items():
        for task in DESIGN_TASKS:
            eligible = [r for r in rows if r['Task'] == task and r['Pair_ID'] in pairs]
            scored = [r for r in eligible if r.get('Delta_B_Minus_A') not in (None, '')]
            directions = Counter(row['Response_Direction'] for row in scored)
            direction = 'No_Qualified_Response' if not scored else 'Single_Local_Contrast' if len(scored) == 1 else 'Consistent_In_Panel' if len(directions) == 1 else 'Mixed_In_Panel'
            advice = 'Consider the observed contrast as a recipe-specific model hypothesis for checking.' if scored else 'Preserve the probe and record the missing recipe or hard-gate evidence.'
            out.append(dict(Rule_ID=rule, Edit_Dimension=dimension, Task=task, Model_ID=eligible[0]['Model_ID'],
                Model_SHA256=eligible[0]['Model_SHA256'], Pair_IDs='|'.join(pairs), N_Recorded=len(eligible), N_Evaluated=len(scored),
                N_Flat=directions['Zero'], Pattern=direction, Direction_Counts_JSON=encoded(dict(directions)),
                N_Both_Within_Observed_Support=sum(r.get('AD_Status_A') == r.get('AD_Status_B') == 'Within_Observed_Support' for r in scored),
                N_Missing_Statistical_Route_Reference=sum('Missing_Route_Reference' in (r.get('AD_Status_A'), r.get('AD_Status_B')) for r in scored),
                Pair_Signed_Deltas_JSON=encoded({r['Pair_ID']: float(r['Delta_B_Minus_A']) for r in scored}),
                Reference_Recipes_JSON=encoded({r['Pair_ID']: r['Recipe_Record_ID'] for r in scored}),
                Route_JSON=encoded({r['Pair_ID']: r['Route_A'] for r in scored}), Model_Evidence='F05_Final_Structure_Edit_Response.csv',
                F04_Evidence='F04_Final_Model_SHAP_And_Contribution_Evidence.csv', Use=advice, Limit=CAUTION,
                Status='Potential_Risk' if scored else 'Missing_Evidence'))
    return out


def join_ad():
    """Add locked F03 support without running a predictor again."""
    source = 'F03_F05_Structure_Edit_AD.csv'
    ad = read(HERE / source).set_index('Call_ID', verify_integrity=True)
    edit_file = 'F05_Final_Structure_Edit_Response.csv'
    edits = read(HERE / edit_file).to_dict('records')
    used = set()
    for row in edits:
        for side in ('A', 'B'):
            call = row[f'Call_ID_{side}']
            if not call:
                continue
            result = ad.loc[call]
            fields = ('Task', 'Pair_ID', 'Model_ID', 'Model_SHA256')
            if any(row[key] != result[key] for key in fields) or (side, row[f'Input_SHA256_{side}']) != (result.Side, result.Input_SHA256):
                raise ValueError(f'Structure AD join does not match the actual raw call {call}')
            used.add(call)
            for key in ('AD_Status', 'Warning_Reasons', 'Evidence_Gaps', 'Rule_ID', 'Reference_Recipe_Group_B_Excluded'):
                row[f'{key}_{side}'] = result[key]
            row['AD_Source'] = source
        if row.get('AD_Source'):
            row['AD_Status'] = 'Independent F03 evaluation by side. Raw gate admission and statistical reference support are separate.'
    if used != set(ad.index):
        raise ValueError('Structure AD file includes calls outside the fixed probe panel')
    write(edit_file, edits)
    write('F05_Design_Rule_Evidence_Registry.csv', design_rules(edits))


def registry(runtime, inherited):
    output = []
    for task, model in runtime.model.iterrows():
        attempts = [r for r in runtime.rows if r['Task'] == task]
        valid = [r for r in attempts if r['Status'] == 'Confirmed_Compliant']
        contrasts = [r for r in runtime.evidence if r['Task'] == task and r['Method'] == 'Legal paired raw block sensitivity']
        methods = 'Exact reused whole-function grouped raw Shapley; component arithmetic and paired raw structure sensitivity' if task == 'UL94_V0' else 'Complete raw function paired sensitivity and active-component prediction arithmetic'
        candidate_basis = 'Signed P511/P530/P546 route fixtures; locked M08-P1 endpoint recipes for six principal objectives'
        keys = sorted({(r['Reference_Record_ID'], r['Group_B_ID']) for r in attempts})
        output.append(dict(Task=task, Endpoint='DMA Tg' if task == 'Tg' else 'CY700' if task == 'Char_yield' else task,
            Model_ID=model.Research_Deployment_ID, Model_SHA256=model.Research_Deployment_SHA256,
            Protocol_ID=model.Historical_Research_Protocol_ID, Deployment_Stage=model.Deployment_Stage, Method=methods,
            Reused_SHAP_Scope='Exact calibrated raw Pred-A probability finite panel' if task == 'UL94_V0' else 'Not_Applicable',
            Whole_Function_SHAP_Status='Confirmed_Compliant' if task == 'UL94_V0' else 'Missing_Evidence',
            Whole_Function_SHAP_Limit='Restricted finite-panel raw-block cohorts; no generalization claim.' if task == 'UL94_V0' else 'Mixed branch inputs and dependent chemistry/conditioning blocks lack a validated legal coalition background. Fixed actual raw contrasts use their existing physical evidence.',
            Routes_Observed='|'.join(sorted({r['Route'] for r in valid})), Training_Reference_Selection=candidate_basis,
            Training_Reference_Record_And_Group_JSON=encoded(keys), N_Unique_Training_Reference_Rows=len(keys),
            Sampling_Rule='Deterministic reuse of signed fixtures and preregistered endpoints; no randomized selection or response-based filtering',
            Sampling_Seed=inherited['Sampling_Seed'] if task == 'UL94_V0' else 'Not_Applicable',
            Archived_SHAP_N_Explained=inherited['Archived_N_Explained'] if task == 'UL94_V0' else 0,
            Archived_SHAP_Background_JSON=inherited['Background_JSON'] if task == 'UL94_V0' else '',
            Archived_SHAP_Actual_Raw_Calls=inherited['Previous_Raw_Calls'] if task == 'UL94_V0' else 0,
            New_Raw_Runtime_Attempts=len(attempts), New_Raw_Runtime_Completed=len(valid), New_Raw_Runtime_Failed=len(attempts) - len(valid),
            New_F04_Runtime_Attempts=sum(r['Context'].startswith('F04_') for r in attempts),
            New_F05_Runtime_Attempts=sum(r['Context'].startswith('F05_') for r in attempts),
            New_Active_Estimator_Evaluations=sum(r.get('Active_Components_Inferred', 0) for r in attempts),
            New_Probability_Calibrator_Evaluations=sum(r.get('Calibration_Probability_Evaluations', 0) for r in attempts),
            N_Complete_Function_Contrasts=len(contrasts), New_Estimator_Fits=0,
            Evidence='F04_Final_Model_SHAP_And_Contribution_Evidence.csv', Status='Confirmed_Compliant' if valid else 'Missing_Evidence',
            Limit=DELTA_CAUTION if task.startswith('Delta_') else CAUTION))
    return output


def main():
    pins = ProtectedInputs()
    runtime = Runtime(pins)
    plan = pins.json(PLAN)
    probe = pins.json(LOCK)
    pins.pin(PLAN, probe['Preregistration_SHA256'])
    pins.pin(FROZEN / 'V6_Final_Task_Feature_Values.csv', probe['Frozen_Task_Values_SHA256'])
    pins.pin(runtime.p1.MANIFEST, probe['Binding_SHA256'])
    freezes = (runtime.b1.FREEZE, runtime.b2.FREEZE, runtime.b3.EVIDENCE)
    b1, b2, b3 = (pins.json(path) for path in freezes)
    inherited = exact_ul94_shap(runtime)
    for module in (runtime.b1, runtime.b2, runtime.b3, runtime.p1, runtime.release, runtime.stable, runtime.stable.mechanisms,
                   runtime.b2.focus, runtime.b3.resolver, runtime.b1.raw, runtime.m08p1):
        pins.pin(Path(module.__file__).resolve())
    save_json(HERE / 'F04_F05_Fixed_Replay_Protocol.json', dict(
        Estimator_Fits=0, F05_Prior_Edit_Lock=rel(LOCK), F04_Prior_Route_Fixtures=[rel(path) for path in freezes],
        F05_Method='Use the preregistered no-matrix raw payload for each pair and endpoint. Only main SMILES changes.',
        F04_Method='Replay each signed route fixture and its comparator-withheld counterpart where originally measured. Include complete F05 raw block contrasts and trace the issued component arithmetic. Reuse the exact signed UL94 raw grouped Shapley values.',
        Phenotype_Data='Fits, external labels and candidate generation are outside the fixed replay.',
        Pair_Absolute_Tolerance=ATOL, Pair_Relative_Tolerance=RTOL, Component_Closure_Tolerance=CLOSURE))
    with threadpool_limits(limits=1):
        explanation_samples(runtime, b1, b2, b3)
        edits = structure_edits(runtime, probe, plan)
    write('F04_Final_Interpretation_Method_Registry.csv', registry(runtime, inherited))
    write('F04_Final_Model_SHAP_And_Contribution_Evidence.csv', runtime.evidence)
    write('F05_Final_Structure_Edit_Response.csv', edits)
    write('F05_Design_Rule_Evidence_Registry.csv', design_rules(edits))
    write('F04_F05_Prediction_Call_Registry.csv', runtime.rows)
    save_json(HERE / 'F04_F05_Exact_Runtime_Payloads.json', runtime.payloads)
    write('F04_F05_Protected_Inputs.csv', list(pins.used.values()))
    print('Raw calls', len(runtime.rows), 'completed', sum(r['Status'] == 'Confirmed_Compliant' for r in runtime.rows), 'new estimator fits 0')
    print('Evidence methods', dict(Counter(row['Method'] for row in runtime.evidence)))
    print('Structure responses', dict(Counter(row['Response_Status'] for row in edits)))


if __name__ == '__main__':
    if sys.argv[1:] == ['join-ad']:
        join_ad()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit('Use no argument for fixed replay or join-ad for the downstream AD join')
