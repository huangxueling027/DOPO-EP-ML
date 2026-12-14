"""Exact feature-source Shapley values of pinned, actually routed research components."""
import json
from math import factorial
from pathlib import Path
import re
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from validation_common import P1, RESULTS, ROOT, j, read, rel, save, save_json, sha

TECH = RESULTS / 'V6_Final_Technical_Closure_and_BDE_Recovery'
S202 = RESULTS / 'V6_Final_BDE_and_S2_Optimization'
HC = RESULTS / 'V6_Historical_Champion_Integration/HC03_HC04'
CCI = RESULTS / 'V6_Champion_Component_Integration'
PRIMARY = ('LOI', 'PHRR', 'THR', 'UL94_V0', 'Tg', 'TS_MPa', 'FS_MPa')
PROTOCOL = 'M08.Research.Active_Component.Grouped_Exact_Intervention.1'
COHORT = 'HC05P1_Research_Frozen_Routed_Exemplars'
BASELINE = 'Matched_Measured_Baseline'


def group_for(column):
    lowered = column.casefold()
    if re.search(r'baseline|matched|ep_matrix', lowered):
        return BASELINE
    if re.search(r'unknown|absent|present|missing|not_applicable', lowered):
        return 'Role_And_Missingness'
    if re.search(r'cure_temp|preparat|curing_class|_temperature', lowered):
        return 'Cure_And_Preparation'
    if re.search(r'thickness|flux|frequency|ramp|_rate_|atmosphere|dma_mode|tga_heating', lowered):
        return 'Test_Conditions'
    if re.search(r'wtpct|loading|fraction|share|entropy|simpson', lowered) and not re.search(r'theor|element|rdkit|morgan', lowered):
        return 'Formulation_Proportions'
    if re.search(r'theor|element|_structure_has_|_mass_ratio|_atomic_ratio', lowered):
        return 'Elemental_Composition_And_Interactions'
    if re.search(r'morgan|maccs|rdkit|similar|tanimoto|curing|main_|co_|molecule|scaffold', lowered):
        return 'Molecular_Structure'
    return 'Other_Legal_Input'


def partition(columns, has_restore=False):
    names = list(columns) + (['External_Comparator_For_Original_Unit_Restoration'] if has_restore else [])
    groups = {}
    for index, column in enumerate(names):
        group = BASELINE if column.startswith('External_Comparator_') else group_for(column)
        groups.setdefault(group, []).append(index)
    return dict(sorted(groups.items())), names


def exact_shapley(evaluate, query, reference, blocks):
    """Enumerate all 2^k coalitions for grouped interventional Shapley values."""
    count = len(blocks)
    assert count > 0
    matrix = np.repeat(reference[None, :], 1 << count, axis=0)
    for bit, indices in enumerate(blocks.values()):
        selected = np.flatnonzero(np.arange(len(matrix)) & (1 << bit))
        matrix[np.ix_(selected, indices)] = query[indices]
    values = np.asarray(evaluate(matrix), dtype=float)
    assert values.shape == (len(matrix),) and np.isfinite(values).all()
    shap = {}
    for bit, group in enumerate(blocks):
        mask = 1 << bit
        shap[group] = sum(factorial(coalition.bit_count()) * factorial(count-coalition.bit_count()-1) / factorial(count) *
                          (values[coalition | mask] - values[coalition]) for coalition in range(len(matrix)) if not coalition & mask)
    assert abs(values[-1] - values[0] - sum(shap.values())) <= 1e-9 * max(abs(values[-1]), abs(values[0]), 1)
    return values[-1], values[0], shap


def selected_route(task, fold, branch, final, directory):
    if task in {'FS_MPa', 'Delta_LOI', 'Delta_CY'}:
        flag = final.Routing.eq('Direct_Fallback')
        return set(final.index[flag if branch == 'Fallback' else ~flag]), None
    if task in {'PHRR', 'THR', 'TS_MPa'}:
        detail = j(directory['cci'] / 'Runs' / task / f'outer_{fold}' / 'selection.json')
        exact = set(detail['Scope'])
        weights = ({detail['Winner']: 1.} if task == 'TS_MPa' else
                   {detail['Anchor']: 1. - float(detail['Donor_Weight']), detail['Donor']: float(detail['Donor_Weight'])})
        if branch in weights:
            return (exact if weights[branch] > 1e-12 else set()), weights[branch]
        route = final.Routing.str.contains('No_Measured') if 'Fallback' in branch else ~final.Routing.str.contains('No_Measured')
        return set(final.index[route]) - exact, None
    if task == 'Tg':
        flag = final.Routing.eq('Matched_Baseline')
        return set(final.index[flag if branch.endswith('/Known') else ~flag]), None
    if task == 'Delta_PHRR':
        flag = final.Uses_Measured_Baseline.astype(str).str.casefold().isin({'yes', 'true', '1'})
        return set(final.index[~flag if branch == 'Fallback' else flag]), None
    return set(final.index), None


def same(left, right):
    return bool(np.isclose(left, right, rtol=1e-7, atol=1e-8))


def archived_scope(f, model_path, traces, is_s202):
    if is_s202:
        receipt = j(model_path.with_suffix('.json'))
        if receipt['New_Model_SHA256'] != f['Model_SHA256'] or receipt['New_Model_Path'] != f['Model_Path']:
            raise ValueError('S202 model checksum or lineage mismatch')
        return receipt['Fit_IDs'], receipt['Held_IDs'], receipt['Prediction'], rel(model_path.with_suffix('.json'))
    match = traces.loc[traces.Model_Path.eq(f['Model_Path']) & traces.Outer_Fold.astype(float).eq(float(f['Outer_Fold']))
                       & traces.Archive_Branch.eq(f['Branch'])]
    if len(match) != 1:
        raise ValueError(f'Expected one pinned TECH03 receipt, found {len(match)}')
    row = match.iloc[0]
    if row.Model_SHA256 != f['Model_SHA256'] or row.Frozen_Group_Overlaps not in {'0', '0.0'}:
        raise ValueError('TECH03 model checksum or archived group overlap mismatch')
    return row.Actual_Train_IDs.split('|'), row.Held_IDs.split('|'), None, row.Comparison_Path


def training_donors(fit, groups, baselines, has_restore):
    references = []
    seen = set()
    for rid in sorted(fit):
        if groups[rid] in seen or (has_restore and not np.isfinite(baselines[rid])):
            continue
        references.append(rid)
        seen.add(groups[rid])
        if len(references) == 2:
            return references
    raise ValueError('Fewer than two compatible distinct training groups')


def calibration(tech, branch, fold, outer_train, outer_held):
    detail = j(HC / 'Runs' / 'UL94_V0' / f'outer_{fold}' / 'checkpoint.json')
    row, = [p for p in detail['Selections'] if p['Phase'] == 'Outer' and p['Protocol'] == branch.split('/')[0]]
    cal = row['Calibration']
    path = ROOT / cal['Model_Path']
    tech.prep_input_path(path)
    if sha(path) != cal['Model_SHA256'] or not set(cal['Train_IDs']).issubset(outer_train) or set(cal['Train_IDs']) & outer_held:
        raise ValueError('Calibrator hash or fold signature differs')
    receipt_path = path.with_name(path.name.replace('_calibrator.joblib', '_calibration.json'))
    signed = j(receipt_path)
    if (set(signed['Held']) != outer_held or set(signed['Train']) != outer_train
            or signed['Calibration']['Model_SHA256'] != cal['Model_SHA256']):
        raise ValueError('Calibrator replay receipt does not match the frozen partition')
    scores = dict(zip(signed['Held'], signed['Calibrated'], strict=True))
    return joblib.load(path), cal['Model_Path'], cal['Model_SHA256'], scores, rel(receipt_path)


def selected_feature_support(tech, before, after, observed, fit, routed, exemplar, support, events, key):
    triggers = {}
    routed_set = set(routed)
    for event in events:
        if event['Record_ID'] in routed_set:
            triggers.setdefault(event['Feature'], []).append(event)
    results = []
    for feature in before.columns:
        if not tech.stable.continuous_column(feature):
            continue
        train = before.loc[fit, feature][observed.loc[fit, feature].notna()]
        held = before.loc[routed, feature][observed.loc[routed, feature].notna()]
        final = after.loc[held.index, feature]
        lo, hi = (float(train.min()), float(train.max())) if not train.empty else (None, None)
        outside = held[held.lt(lo - 1e-12) | held.gt(hi + 1e-12)] if lo is not None else held.iloc[:0]
        changed = held[~np.isclose(held, final, atol=1e-12, rtol=0.)]
        clipped = triggers.get(feature, [])
        rule = support.rules.get(feature) if support is not None else None
        results.append({**key, 'Feature': feature, 'Feature_Source': group_for(feature), 'Training_Observed_Count': len(train),
                        'Routed_Held_Observed_Count': len(held), 'Training_Observed_Min': lo, 'Training_Observed_Max': hi,
                        'Routed_Held_Before_S2_Min': None if held.empty else float(held.min()),
                        'Routed_Held_Before_S2_Max': None if held.empty else float(held.max()),
                        'Routed_Held_After_Native_Guard_Min': None if final.empty else float(final.min()),
                        'Routed_Held_After_Native_Guard_Max': None if final.empty else float(final.max()),
                        'Routed_Outside_Train_N': len(outside), 'Outside_Train_Record_IDs': '|'.join(outside.index),
                        'Native_Rescale_Or_Limit_Changed_N': len(changed), 'Guard_Clamp_Event_Count': len(clipped),
                        'Guard_Clamp_Record_IDs': '|'.join(event['Record_ID'] for event in clipped),
                        'Guard_Clamp_Reasons_JSON': json.dumps({event['Record_ID']: event['Reason'] for event in clipped}),
                        'Serialized_Training_Center': rule.center if rule is not None else None,
                        'Serialized_Training_Scale': rule.scale if rule is not None else None,
                        'Exemplar_Record_ID': exemplar, 'Exemplar_Actual_Observed': exemplar in held.index,
                        'Exemplar_Before_S2_Value': float(before.loc[exemplar, feature]),
                        'Exemplar_After_Native_Guard': float(after.loc[exemplar, feature]),
                        'Support_Guard_Present': support is not None})
    return results


def explain(f, key, final, data, focused, material, traces, tech, directories):
    fold, branch, task = key['Outer_Fold'], key['Component'], key['Task']
    model_path = ROOT / f['Model_Path']
    is_s202 = model_path.is_relative_to(S202)
    fit, held, archived, comparison_path = archived_scope(f, model_path, traces, is_s202)
    if len(fit) != len(set(fit)) or len(held) != len(set(held)):
        raise ValueError('Repeated IDs in archived role signatures')
    active, weight = selected_route(task, fold, branch, final, directories)
    routed = sorted(active & set(held))
    if not routed:
        return None
    subject = routed[0]
    tech.prep_input_path(model_path)
    if sha(model_path) != f['Model_SHA256']:
        raise ValueError('Component hash mismatch')
    outer_train, outer_held = map(set, tech.stable.split(data, str(fold)))
    group_fit = {data.groups[i] for i in fit}
    if (not set(fit).issubset(outer_train) or not set(held).issubset(outer_held)
            or group_fit & {data.groups[i] for i in held} or set(final.index) != outer_held):
        raise ValueError('Archived fit/held partition or Group-B overlap')
    model, prep, raw, extra, spec, mode, support, payload = tech.build_inputs(data, joblib.load(model_path), fit, focused, material)
    if set(prep['Selector'].fit_ids_) != set(fit):
        raise ValueError('Serialized selector and receipt fit IDs differ')
    before, observed, _ = tech.extract_prepared(model, prep, raw, extra, data, mode, None)
    prepared, events = support.apply(before, observed, audit=True) if support is not None else (before, [])
    if list(prepared.columns) != json.loads(f['Selected_Columns_JSON']):
        raise ValueError('Actual transformed column order differs from the frozen release')
    estimate = model['Estimator'] if payload else model.estimator
    state = model['Target_State'] if payload else getattr(model, 'state', None)
    has_restore = bool(state) and (payload or spec['Path'] in tech.stable.mechanisms.KNOWN_BASELINE_PATHS)
    refs = training_donors(fit, data.groups, data.baseline, has_restore)
    matrix = prepared.loc[[subject, *refs]].to_numpy(dtype=float)
    if has_restore:
        matrix = np.column_stack((matrix, data.baseline.loc[[subject, *refs]].to_numpy(dtype=float)))
    assert np.isfinite(matrix).all(), 'Nonfinite actual prepared input'
    cal_model, cal_path, cal_sha, archived_scores, cal_receipt = (
        calibration(tech, branch, fold, outer_train, outer_held) if data.classified else (None, '', '', {}, ''))
    if data.classified:
        import hc04_engine

    def restore_predictions(value, baseline):
        if payload:
            if spec['Transform'] == 'log1p':
                value = np.expm1(value)
            return tech.focus.effect_prediction(value, baseline, state) if state else value
        return tech.stable.mechanisms.restore(spec, value, baseline, state) if state is not None else value

    def evaluate(what):
        values = np.ascontiguousarray(what[:, :prepared.shape[1]])
        if data.classified:
            _, score, kind = tech.stable.m.predict(estimate, values, True)
            assert kind == 'raw_probability' and list(cal_model.classes_) == [0, 1], kind
            return cal_model.predict_proba(hc04_engine.calibration_input(score))[:, 1]
        baseline = pd.Series(what[:, -1]) if has_restore else pd.Series(np.nan, index=range(len(what)))
        return restore_predictions(estimate.predict(values), baseline)

    native, native_scale = tech.positive_predict(model, prepared.loc[[subject]], data, [subject], payload)
    native = float(np.asarray(native)[0])
    if data.classified:
        native = float(cal_model.predict_proba(hc04_engine.calibration_input(np.array([native])))[0, 1])
        archive_residual = native - archived_scores[subject]
        assert same(native, archived_scores[subject]), 'Archived sigmoid probability differs'
        comparison_path = cal_receipt
    else:
        archive_residual = None
        if archived is None:
            original_arm = traces.loc[traces.Model_Path.eq(f['Model_Path']) & traces.Archive_Branch.eq(branch), 'Arm'].iloc[0]
            old, old_path = tech.expected_component(model_path, task, fold, original_arm, branch, held, data)
            if isinstance(old, dict):
                archived = [old[subject]] if subject in old else None
            elif old is not None:
                archived = [old[held.index(subject)]]
            if archived is not None:
                comparison_path = old_path
        else:
            archived = [archived[held.index(subject)]]
        if archived is None and (task not in {'PHRR', 'THR', 'TS_MPa'} or weight in {1., None}):
            archived = [float(final.loc[subject, 'Prediction'])]
            comparison_path = rel(P1 / 'P108_Final_Research_OOF.csv')
        if archived is not None:
            archive_residual = native - float(archived[0])
            assert same(native, float(archived[0])), f'Native component differs from archived replay: {native}, {archived[0]}'

    blocks, names = partition(prepared.columns, has_restore)
    decompositions = [exact_shapley(evaluate, matrix[0], reference, blocks) for reference in matrix[1:]]
    full = decompositions[0][0]
    assert all(same(full, d[0]) for d in decompositions) and same(full, native), f'Full coalition differs from native component: {full} vs {native}'
    expected = float(np.mean([d[1] for d in decompositions]))
    values = {group: float(np.mean([d[2][group] for d in decompositions])) for group in blocks}
    residual = float(full - expected - sum(values.values()))
    assert abs(residual) <= 1e-9 * max(abs(full), abs(expected), 1.)
    if task == 'Delta_LOI':
        key = {**key, 'Scenario': 'Comparator_Informed_Delta_Conditional_And_Unavailable_Route'}
    final_output = float(final.loc[subject, 'Score' if data.classified else 'Prediction'])
    complete = not data.classified and weight in {None, 1.} and same(final_output, native)
    identity = {**key, 'Record_ID': subject, 'Group_B_ID': str(data.groups[subject]), 'Routing': final.loc[subject, 'Routing'],
                'Baseline_Stratum': final.loc[subject, 'Baseline_Stratum'], 'Component_Fold_Weight_When_Applicable': weight,
                'Archive_Component_Comparison_Path': comparison_path, 'Archive_Component_Residual': archive_residual,
                'Replayed_Native_Output': native, 'Component_Output': float(full), 'Final_Research_OOF_Prediction': float(final.loc[subject, 'Prediction']),
                'Output_Scale': 'Calibrated_Component_Positive_Class_Probability' if data.classified else 'Original_Endpoint_Units',
                'Frozen_Final_Output_On_Comparison_Scale': final_output,
                'Attribution_Scope': 'Actual_Full_Value_Given_This_Route' if complete else 'Component_Only_Not_Whole_Fusion',
                'Native_Score_Kind': native_scale, 'Calibrator_Path': cal_path, 'Calibrator_SHA256': cal_sha,
                'Background_Record_IDs': '|'.join(refs), 'Background_Group_B_IDs': '|'.join(str(data.groups[i]) for i in refs),
                'Actual_Fit_Record_Count': len(fit), 'Signed_Held_Record_Count': len(held), 'Routed_Held_Records': len(routed),
                'Group_Overlap_Count': 0, 'Empirical_Shared_Reference_Count': len(refs),
                'Expected_Component_Output': expected, 'Additivity_Residual': residual, 'Coalition_Evaluations': 2 * (1 << len(blocks))}
    local = [{**identity, 'Feature_Source': group, 'Shapley_Value': value,
              'Input_Column_Count': len(blocks[group]), 'Input_Columns_JSON': json.dumps([names[i] for i in blocks[group]])}
             for group, value in values.items()]
    support_rows = selected_feature_support(tech, before, prepared, observed, fit, routed, subject, support, events, key)
    return local, {**identity, 'Status': 'Confirmed_Compliant'}, support_rows


def whole_fusions(frame):
    """Combine signed values only when both fitted components share the same interventions."""
    full = []
    for (task, fold), rows in frame.loc[frame.Task.isin(['UL94_V0', 'PHRR', 'THR'])].groupby(['Task', 'Outer_Fold']):
        classified = task == 'UL94_V0'
        if classified:
            config_path = HC / 'Runs' / task / f'outer_{fold}' / 'checkpoint.json'
            info, = [p for p in j(config_path)['Selections'] if p['Phase'] == 'Outer' and p['Protocol'] == 'Selected_Fusion']
            components = [f'{name}/Direct' for name in info['Pair']]
            weights = np.array([info['Weight_First'], 1.-info['Weight_First']])
        else:
            config_path = CCI / 'Runs' / task / f'outer_{fold}' / 'selection.json'
            info = j(config_path)
            components = [info['Anchor'], info['Donor']]
            weights = np.array([1.-info['Donor_Weight'], info['Donor_Weight']])
            if len(set(components)) != 2 or (weights <= 1e-12).any():
                continue
        identity = rows.drop_duplicates('Component').set_index('Component').reindex(components)
        if (identity.Record_ID.nunique() != 1 or identity.Background_Record_IDs.nunique() != 1
                or identity.Component_Output.isna().any()):
            continue
        prediction = float(weights @ identity.Component_Output.to_numpy())
        assert all(same(prediction, x) for x in identity.Frozen_Final_Output_On_Comparison_Scale)
        expectation = float(weights @ identity.Expected_Component_Output.to_numpy())
        source = rows.pivot(index='Feature_Source', columns='Component', values='Shapley_Value').reindex(columns=components).fillna(0.)
        signed = source @ weights
        residual = prediction - expectation - signed.sum()
        assert abs(residual) <= 1e-9 * max(abs(prediction), 1.)
        mapping = dict(zip(components, weights, strict=True))
        for block, value in signed.items():
            item = identity.iloc[0]
            full.append({'Task': item.Task, 'Model_ID': item.Model_ID, 'Scenario': item.Scenario, 'Cohort_ID': item.Cohort_ID,
                         'Protocol_ID': item.Protocol_ID, 'Record_ID': item.Record_ID, 'Group_B_ID': item.Group_B_ID,
                         'Outer_Fold': int(fold), 'Component': 'Selected_Fusion_Whole_Probability' if classified else 'Whole_Weighted_Output_In_Chosen_Route',
                         'Output_Scale': 'Final_Calibrated_Positive_Probability' if classified else 'Original_Endpoint_Units',
                         'Feature_Source': block, 'Shapley_Value': float(value),
                         'Expected_Component_Output': expectation, 'Frozen_Final_Output_On_Comparison_Scale': prediction,
                         'Additivity_Residual': float(residual), 'Background_Record_IDs': item.Background_Record_IDs,
                         'Background_Group_B_IDs': item.Background_Group_B_IDs,
                         'Weight_Receipt_Relative_Path': rel(config_path), 'Component_Weights_JSON': json.dumps(mapping),
                         'Scope': ('Actual weighted probability before threshold.' if classified else 'Actual weighted endpoint value on fixed route.') +
                                  ' Exact signed linearity on matched held subject, training backgrounds and common source coalitions.'})
    return pd.DataFrame(full)


def plot(summary):
    import matplotlib.pyplot as plt

    for title, tasks in [('Primary', PRIMARY), ('Auxiliary_And_Delta', sorted(set(summary.Task) - set(PRIMARY)))]:
        if not tasks:
            continue
        fig, axes = plt.subplots((len(tasks)+1)//2, 2, figsize=(12, 2.75 * ((len(tasks)+1)//2)))
        for ax, task in zip(np.asarray(axes).flatten(), tasks):
            available = summary[summary.Task.eq(task)]
            if available.empty:
                ax.set_axis_off()
                continue
            whole = 'Selected_Fusion_Whole_Probability' if task == 'UL94_V0' else 'Whole_Weighted_Output_In_Chosen_Route'
            component = (whole if available.Component.eq(whole).any() else
                         available.groupby('Component').Exemplars.max().sort_values(ascending=False, kind='stable').index[0])
            relevant = available[available.Component.eq(component)].sort_values('Mean_Absolute')
            ax.barh(relevant.Feature_Source.str.replace('_', ' '), relevant.Mean_Absolute, color='#286A74')
            ax.set_title(f'{task} · {component}', fontsize=9, loc='left')
            ax.tick_params(axis='both', labelsize=7)
            ax.set_xlabel('Mean |grouped Shapley| in component output units', fontsize=7)
        for ax in np.asarray(axes).flatten()[len(tasks):]:
            ax.set_axis_off()
        fig.suptitle('Frozen research model components · routed held exemplars', x=.1, ha='left')
        fig.tight_layout()
        for suffix in ('pdf', 'svg'):
            fig.savefig(HERE / f'M08_Research_SHAP_{title}.{suffix}', bbox_inches='tight')
        plt.close(fig)


def local_plot(frame, complete):
    import matplotlib.pyplot as plt

    examples = [frame[(frame.Task == 'Tg') & (frame.Outer_Fold == 1) & frame.Component.str.endswith('/Known')],
                complete[(complete.Task == 'UL94_V0') & complete.Outer_Fold.eq(1)] if len(complete) else frame[(frame.Task == 'UL94_V0') & (frame.Outer_Fold == 1)].head(7)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, rows in zip(axes, examples):
        if rows.empty:
            ax.set_axis_off()
            continue
        q = rows.sort_values('Shapley_Value')
        ax.barh(q.Feature_Source.str.replace('_', ' '), q.Shapley_Value,
                color=['#9A523E' if value < 0 else '#286A74' for value in q.Shapley_Value])
        first = q.iloc[0]
        ax.set_title(f'{first.Task} · {first.Record_ID} · outer {first.Outer_Fold}', fontsize=9)
        ax.tick_params(axis='both', labelsize=7)
        ax.set_xlabel(f'Exact signed contribution · reference {first.Expected_Component_Output:.3g}', fontsize=8)
        ax.axvline(0, color='#525252', lw=.75)
    fig.tight_layout()
    for suffix in ('pdf', 'svg'):
        fig.savefig(HERE / f'M08_Research_SHAP_Local_Examples.{suffix}', bbox_inches='tight')
    plt.close(fig)


def launch():
    import matplotlib
    matplotlib.use('Agg')
    sys.path.insert(0, str(TECH))
    import run_technical_closure as tech

    features = read(P1 / 'P101_Research_Model_Feature_Contract.csv')
    research = read(P1 / 'P108_Final_Research_OOF.csv')
    scenes = read(P1 / 'P102_Research_Model_Scenario_Registry.csv').set_index('Task').Scenario.to_dict()
    traces = read(TECH / 'TECH03_Deployment_Replay_Check.csv').query('Model_Path != "" and Actual_Train_IDs != ""')
    config, ledger, groups, parts, _ = tech.stable.parent_inputs()
    hc, _ = tech.hc4.checked_freeze()
    for case in config['Cases']:
        for protocol in hc['Tasks'][case['Task']]['Protocols'].values():
            for candidate in protocol['Direct'] + protocol['Known']:
                case['Registry'][candidate['ID']] = candidate
    cases = {data.task: data for data in tech.stable.cases(config, ledger, groups, parts)}
    raw = tech.stable.jh.read_input_tables()
    for data in cases.values():
        tech.hc4.configure_old_baseline(data, raw)
    focused = tech.focus.sources()
    material = tech.material_stage.read(tech.MI / 'MI02P1_Updated_Material_Features.csv').set_index(['Task', 'Record_ID'])
    config_path = HERE / 'M08_Research_SHAP_Protocol.json'
    save_json(config_path, {'Protocol_ID': PROTOCOL, 'Cohort_ID': COHORT,
          'Evaluation': 'All combinations of at most 8 named source groups on the fitted, transformed component input; arithmetic mean of two empirical training references.',
          'Sampling': 'Per active frozen component-fold, first lexical actually-routed held row; first two lexical group-diverse training rows with comparator where restoration needs it. Deterministic, no outcomes determine selection.',
          'Scope': 'Component estimator with native restoration or UL94 sigmoid on fixed route. An actual linear fusion is reconstructed from signed Shapley terms only when held IDs, training references and source coalitions align.',
          'Interpretation': 'Grouped interventional rather than conditional; hybrids of correlated transformed inputs may be off the physical manifold. Source blocks can include derived interactions.',
          'Fit_Units': 0, 'Source_Feature_Binding_SHA256': sha(P1 / 'P101_Research_Model_Feature_Contract.csv'),
          'Source_OOF_SHA256': sha(P1 / 'P108_Final_Research_OOF.csv')})
    results, receipt, failures, support_rows = [], [], [], []
    with threadpool_limits(limits=1):
        for f in features.to_dict('records'):
            task, fold, branch = f['Task'], int(f['Outer_Fold']), f['Branch']
            key = {'Task': task, 'Model_ID': f['Model_ID'], 'Scenario': scenes[task], 'Cohort_ID': COHORT, 'Protocol_ID': PROTOCOL,
                   'Outer_Fold': fold, 'Component': branch, 'Model_Path': f['Model_Path'], 'Model_SHA256': f['Model_SHA256']}
            final = research[research.Task.eq(task) & research.Outer_Fold.eq(str(fold))].set_index('Record_ID')
            try:
                values = explain(f, key, final, cases[task], focused, material, traces, tech, {'cci': CCI})
                if values is None:
                    receipt.append({**key, 'Status': 'Not_Applicable_Inactive_Or_No_Signed_Routed_Held_Rows'})
                    continue
                local, record, continuous = values
                results.extend(local)
                receipt.append(record)
                support_rows.extend(continuous)
            except Exception as exc:
                failures.append({**key, 'Status': 'Missing_Evidence', 'Reason': f'{type(exc).__name__}: {exc}'})
                receipt.append(failures[-1])
            print(task, fold, branch, receipt[-1]['Status'], receipt[-1].get('Reason', ''), flush=True)
    if not results:
        raise RuntimeError(f'No exact research attributions produced: {failures[:4]}')
    save(HERE / 'M08_Research_SHAP_Model_Identity_And_Replay.csv', receipt)
    frame = pd.DataFrame(results)
    save(HERE / 'M08_Research_SHAP_Values.csv', frame)
    save(HERE / 'M08_Research_Selected_Feature_Support.csv', support_rows)
    full = whole_fusions(frame)
    save(HERE / 'M08_Research_SHAP_Whole_Fusions.csv', full)
    save(HERE / 'M08_Research_SHAP_Whole_UL94.csv', full[full.Task.eq('UL94_V0')] if len(full) else full)
    group = ['Task', 'Model_ID', 'Scenario', 'Cohort_ID', 'Protocol_ID', 'Component', 'Output_Scale', 'Feature_Source']
    summary = pd.concat((frame[group + ['Shapley_Value']], full[group + ['Shapley_Value']]) if len(full) else (frame,)).groupby(group).Shapley_Value.agg(Exemplars='size', Mean_Signed='mean', Mean_Absolute=lambda v: v.abs().mean()).reset_index()
    save(HERE / 'M08_Research_SHAP_Source_Summary.csv', summary)
    plot(summary)
    local_plot(frame, full)
    eligible = sorted(frame.Task.unique())
    save_json(HERE / 'M08_Research_SHAP_Summary.json', {'Protocol_ID': PROTOCOL, 'Tasks_Covered': eligible,
              'Primary_Tasks_Covered': sorted(set(eligible) & set(PRIMARY)), 'Component_Fold_Explanations': len(receipt)-len(failures)-
                  sum(r['Status'].startswith('Not_Applicable') for r in receipt), 'Component_Fold_Missing': len(failures),
              'Rows': len(frame), 'Maximum_Additivity_Residual': float(frame.Additivity_Residual.abs().max()),
              'Research_Component_Output_Equals_Whole_Conditional_Route_With_One_Component': sum(r.get('Attribution_Scope') == 'Actual_Full_Value_Given_This_Route' for r in receipt),
              'Whole_UL94_Folds': int(full.loc[full.Task.eq('UL94_V0'), 'Outer_Fold'].nunique()) if len(full) else 0,
              'Whole_Weighted_Folds_By_Task': full.groupby('Task').Outer_Fold.nunique().astype(int).to_dict() if len(full) else {},
              'Selected_Continuous_Feature_Support_Rows': len(support_rows),
              'Fit_Units': 0, 'Scope': 'Exact grouped component Shapley on fixed route; trained component with native restoration/calibrator when applicable'})
    print(f'{len(frame)} attributable source groups; {eligible}; {len(failures)} omitted with evidence. No fits.', flush=True)


if __name__ == '__main__':
    launch()
