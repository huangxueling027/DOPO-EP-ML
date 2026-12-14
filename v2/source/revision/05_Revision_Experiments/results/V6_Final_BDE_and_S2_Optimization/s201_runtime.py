"""Audit archived S1 components without fitting or consulting held targets."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
TECH = HERE.parent / 'V6_Final_Technical_Closure_and_BDE_Recovery'
sys.path.insert(0, str(TECH))
import run_technical_closure as old


KEY = ['Task', 'Arm', 'Outer_Fold', 'Archive_Branch', 'Model_Path']
TASKS = {'FS_MPa', 'Delta_LOI', 'Delta_CY'}
TOLERANCE = 1e-8


def approved_file(path, manifest):
    if path.resolve() != path or not path.is_relative_to(old.ROOT):
        raise ValueError(f'Linked or out-of-scope evidence path: {path}')
    if old.hash_file(path) != manifest.loc[old.rel(path), 'SHA256']:
        raise ValueError(f'Artifact differs from accepted manifest: {path}')


def routed(branch, recorded_route):
    route_to_branch = {'Direct': 'Primary', 'Route': 'Primary', 'Direct_Fallback': 'Fallback'}
    if recorded_route not in route_to_branch:
        raise ValueError(f'Unsupported archived router state: {recorded_route}')
    return route_to_branch[recorded_route] == branch


def accepted_inputs():
    manifest_path = TECH / 'Technical_BDE_Artifacts_SHA256.csv'
    if old.hash_file(manifest_path) != '56c39abdf607d9cd7bdd463cc9531fcafdc2d0e7aceb39653ce7292953088e70':
        raise ValueError('Accepted TECH manifest differs from verified final report')
    manifest = old.read(manifest_path).set_index('Path', verify_integrity=True)
    paths = [TECH / 'TECH04_S2_Stability_Compatibility.csv', TECH / 'TECH03_Deployment_Replay_Check.csv']
    for path in paths:
        approved_file(path, manifest)
    support, replay = map(old.read, paths)
    scope = support.loc[support.Task.isin(TASKS) & support.Check.eq('Runtime_Train_Support')
                        & support.S2_Runtime.astype(str).eq('False')]
    detail = support.loc[support.Task.isin(TASKS) & support.Check.eq('Continuous_Support_Exceedance')]
    replay = replay.loc[replay.Task.isin(TASKS) & replay.Check.eq('Native_Held_Component_Replay')].copy()
    replay['Outer_Fold'] = replay.Outer_Fold.astype(float)
    merged = scope.merge(replay[KEY + ['Actual_Train_IDs', 'Held_IDs', 'Archive_Exact_Comparison']], on=KEY, validate='one_to_one')
    if len(merged) != 30 or merged.Extreme_Abs_Z_Record_Feature_Pairs.astype(float).sum() != 192:
        raise ValueError('Accepted archived support census changed')
    stable_data = old.STABLE / 'Stability_OOF.csv'
    stable_manifest = old.read(old.STABLE / 'Stability_Artifacts_SHA256.csv')
    entry = stable_manifest[stable_manifest.Path.str.replace('\\', '/').str.endswith('Stability_OOF.csv')]
    if len(entry) != 1 or old.hash_file(stable_data) != entry.iloc[0].SHA256:
        raise ValueError('Stability OOF does not match the accepted manifest')
    oof = old.read(stable_data)
    # Fields unrelated to routing or predictions, including held true values, are discarded.
    oof = oof.loc[oof.Task.isin(TASKS) & oof.Protocol.eq('S1_Mask'),
                  ['Task', 'Arm', 'Outer_Fold', 'Record_ID', 'Group_B_ID', 'Prediction', 'Routing', 'Baseline_Stratum']]
    return manifest, merged, detail, oof


def load_cases():
    stable = old.stable
    cfg, ledger, groups, parts, _ = stable.parent_inputs()
    cfg = {**cfg, 'Cases': [case for case in cfg['Cases'] if case['Task'] in TASKS]}
    cases = {data.task: data for data in stable.cases(cfg, ledger, groups, parts)}
    raw = stable.jh.read_input_tables()
    for data in cases.values():
        old.hc4.configure_old_baseline(data, raw)
    return cases


def split_statistics(estimator, width):
    """Return exact split use for the archived sklearn tree families."""
    if not hasattr(estimator, 'estimators_'):
        return None
    trees = np.array(estimator.estimators_, dtype=object).ravel()
    if any(not hasattr(tree, 'tree_') for tree in trees):
        raise ValueError('Unregistered ensemble in accepted S1 components')
    features = np.concatenate([tree.tree_.feature for tree in trees])
    thresholds = np.concatenate([tree.tree_.threshold for tree in trees])
    return [(int(np.sum(features == index)), thresholds[features == index]) for index in range(width)]


def limit_violation(task, values):
    values = np.asarray(values)
    if task == 'FS_MPa':
        return ~np.isfinite(values) | (values < 0)
    return ~np.isfinite(values) | (np.abs(values) > 100)


def audit_component(row, case, detail, oof, manifest):
    path = old.ROOT / row.Model_Path
    old.prep_input_path(path)
    approved_file(path, manifest)
    if manifest.loc[row.Model_Path, 'SHA256'] != row.Model_SHA256:
        raise ValueError('Archived component hash records disagree')
    obj = old.joblib.load(path)
    fit_ids = tuple(obj.prep['Selector'].fit_ids_)
    ids = row.Held_IDs.split('|')
    train, held = old.stable.split(case, str(int(row.Outer_Fold)))
    if tuple(row.Actual_Train_IDs.split('|')) != fit_ids or not set(fit_ids) <= set(train) or not set(ids) <= set(held):
        raise ValueError('Archived input IDs differ from original fold or runtime')
    model, prep, frame, extra, spec, mode, support, payload = old.build_inputs(case, obj, fit_ids, None, None)
    if support is not None or payload:
        raise ValueError('Expected an archived native S1-only component')
    extra_held = extra.loc[ids] if extra is not None else None
    extra_train = extra.loc[list(fit_ids)] if extra is not None else None
    prepared, observed, _ = old.extract_prepared(model, prep, frame.loc[ids], extra_held, case, mode, support)
    ptrain, otrain, _ = old.extract_prepared(model, prep, frame.loc[list(fit_ids)], extra_train, case, mode, support)
    pred, kind = old.positive_predict(model, prepared, case, ids, payload)
    pred = pd.Series(pred, index=ids)
    stem = KEY[:3]
    selected_oof = oof.loc[oof[stem].eq(pd.Series({key: getattr(row, key) for key in stem})).all(axis=1)].set_index('Record_ID')
    routed_ids = [r for r in ids if routed(row.Archive_Branch, selected_oof.at[r, 'Routing'])]
    if len(routed_ids) and not np.allclose(pred.loc[routed_ids], selected_oof.loc[routed_ids, 'Prediction'].astype(float),
                                          atol=TOLERANCE, rtol=0):
        raise ValueError(f'Native-scale replay disagrees with archived routed OOF: {row.Task}/{row.Outer_Fold}/{row.Archive_Branch}')
    details = detail.loc[detail[KEY].eq(pd.Series({key: getattr(row, key) for key in KEY})).all(axis=1)]
    meta = {key: getattr(row, key) for key in KEY}
    estimator = model.estimator
    tree_stats = split_statistics(estimator, prepared.shape[1])
    if tree_stats is None and not hasattr(estimator, 'coef_'):
        raise ValueError('Unexpected estimator without tree or linear evidence')
    output, joint = [], prepared.copy()
    for f in details.itertuples():
        feature = f.Feature
        source = ptrain.loc[otrain[feature].notna(), feature]
        lower, upper = float(source.min()), float(source.max())
        if not np.allclose([lower, upper], [float(f.Observed_Training_Min), float(f.Observed_Training_Max)], atol=1e-9):
            raise ValueError('Runtime training range differs from TECH04')
        if f.Extreme_Record_IDs == '':
            continue
        extreme = f.Extreme_Record_IDs.split('|')
        if len(extreme) != int(float(f.Above_Absolute_8_Rows)) or not prepared.loc[extreme, feature].abs().gt(8).all():
            raise ValueError('Pinned severe signal census differs from runtime')
        if not observed.loc[extreme, feature].notna().all():
            raise ValueError('An imputed value was recorded as a severe observed signal')
        col = prepared.columns.get_loc(feature)
        original = prepared.loc[extreme, feature]
        clipped = original.clip(lower, upper)
        values = prepared.loc[extreme].assign(**{feature: clipped})
        one, _ = old.positive_predict(model, values, case, extreme, payload)
        joint.loc[extreme, feature] = clipped
        risk = limit_violation(row.Task, one)
        for idx, record in enumerate(extreme):
            old_value, new_value = float(original[record]), float(clipped[record])
            if tree_stats is None:
                coefficient = float(np.asarray(estimator.coef_).ravel()[col])
                split_count = crossing = None
            else:
                coefficient = None
                split_count, thresholds = tree_stats[col]
                crossing = int(np.sum((old_value <= thresholds) != (new_value <= thresholds)))
            output.append(dict(meta, Feature=feature, Record_ID=record, Group_B_ID=case.groups[record],
                               Actual_Routing=selected_oof.at[record, 'Routing'], Branch_Used=record in routed_ids,
                               Baseline_Stratum=selected_oof.at[record, 'Baseline_Stratum'], Estimator=type(estimator).__name__,
                               Has_Kernel_Mapping=False, Selected_Position_Zero_Based=col,
                               Original_Observed_Feature=float(observed.at[record, feature]), Original_Model_Input=old_value,
                               Observed_Training_Min=lower, Observed_Training_Max=upper, Clipped_Model_Input=new_value,
                               Outside_Training_Support=old_value < lower - 1e-12 or old_value > upper + 1e-12,
                               Linear_Coefficient=coefficient, Tree_Feature_Splits=split_count,
                               Tree_Thresholds_Crossed=crossing, Native_Component_Prediction=float(pred[record]),
                               Single_Clip_Component_Prediction=float(one[idx]), Single_Clip_Change=float(one[idx] - pred[record]),
                               Single_Clip_Physical_Violation=bool(risk[idx]),
                               Evidence='TECH04 saved-S1 range; runtime old-scale diagnostic, no fit, no target, no S2 claim'))
    if len(output) != int(float(row.Extreme_Abs_Z_Record_Feature_Pairs)):
        raise ValueError('Severe signal details do not cover the accepted census')
    joint_pred, _ = old.positive_predict(model, joint, case, ids, payload)
    joint_values = pd.Series(joint_pred, index=ids)
    delta = (joint_values - pred).abs()
    for event in output:
        record = event['Record_ID']
        event['Joint_Clip_Component_Prediction'] = float(joint_values[record])
        event['Joint_Clip_Change'] = float(joint_values[record] - pred[record])
        event['Archive_Routed_Prediction'] = float(selected_oof.at[record, 'Prediction'])
        event['Native_Physical_Violation'] = bool(limit_violation(row.Task, [pred[record]])[0])
    replay = dict(meta, Estimator=type(estimator).__name__, Predictor_Path=spec['Path'], Target_Transform=spec['Transform'],
                  Score_Kind=kind, Model_SHA256=row.Model_SHA256, Input_Count=prepared.shape[1], Fit_Units=0,
                  Train_Count=len(fit_ids), Train_Group_Count=len({case.groups[r] for r in fit_ids}),
                  Held_Count=len(ids), Held_Group_Count=len({case.groups[r] for r in ids}),
                  Group_Overlap=len({case.groups[r] for r in fit_ids} & {case.groups[r] for r in ids}),
                  Native_Routed_Count=len(routed_ids), Native_Exact_Routed_Count=len(routed_ids),
                  Native_Finite_Count=int(np.isfinite(pred).sum()), Native_Physical_Violations=int(limit_violation(row.Task, pred).sum()),
                  Joint_Clip_Physical_Violations=int(limit_violation(row.Task, joint_values).sum()),
                  Severe_Signals=len(output), Severe_Signals_Actually_Routed=sum(q['Branch_Used'] for q in output),
                  Severe_Unique_Held_Records=len({q['Record_ID'] for q in output}),
                  Native_Prediction_Min=float(pred.min()), Native_Prediction_Max=float(pred.max()),
                  Joint_Clip_Changed_Held_Rows=int(delta.gt(TOLERANCE).sum()),
                  Joint_Clip_Changed_Routed_Rows=int(delta.loc[routed_ids].gt(TOLERANCE).sum()),
                  Joint_Clip_Max_Abs_Change=float(delta.max()),
                  Joint_Clip_Routed_Max_Abs_Change=float(delta.loc[routed_ids].max()) if routed_ids else None,
                  Runtime_S1_Mask=mode in old.stable.MASKED_MODES,
                  Evidence='TECH03 fit/held memberships, TECH04 severe signals, Stability_OOF S1_Mask branch assignments')
    return output, replay


def save(name, rows):
    file = HERE / name
    tmp = file.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp, index=False, encoding='utf-8-sig', lineterminator='\n')
    tmp.replace(file)


def main():
    manifest, scope, detail, oof = accepted_inputs()
    cases = load_cases()
    signals, replays = [], []
    with old.threadpool_limits(limits=1):
        for row in scope.itertuples(index=False):
            events, receipt = audit_component(row, cases[row.Task], detail, oof, manifest)
            signals.extend(events)
            replays.append(receipt)
    tasks = pd.DataFrame(signals).groupby('Task')
    assert tasks.size().to_dict() == {'FS_MPa': 33, 'Delta_LOI': 54, 'Delta_CY': 105}
    save('S201_Extrapolation_Impact_Registry.csv', signals)
    save('S201_Runtime_Component_Replay.csv', replays)
    print(json.dumps({task: {'signals': len(t), 'routed_signals': int(t.Branch_Used.sum()),
                           'affected_routed_unique_records': int(t.loc[t.Branch_Used & t.Joint_Clip_Change.abs().gt(TOLERANCE), 'Record_ID'].nunique()),
                           'max_abs_routed_joint_change': float(t.loc[t.Branch_Used, 'Joint_Clip_Change'].abs().max())}
                      for task, t in tasks}, ensure_ascii=False))


if __name__ == '__main__':
    main()
