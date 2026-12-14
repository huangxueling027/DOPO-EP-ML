"""Recover only native group-held calibration predictions for named research arms."""
import numpy as np
import pandas as pd

from m06_common import HC04, P1, RESULTS, ROOT, S202, csv_in, csv_out, json_in, key, partition, primary, rel


CCI = RESULTS/'V6_Champion_Component_Integration'
MI = RESULTS/'V6_Material_Information_Enhancement/MI02P1_MI03_MI04'


def hc04(task, outer, folds):
    routes = {'LOI':'Historical_Input_Compatible','Tg':'Support_Residual_R3',
              'Char_yield':'Conditional_CY700','Delta_THR':'J2_Derived_Compatible'}
    folder = HC04/'Runs'/task/f'outer_{outer}'
    receipt = json_in(folder/'checkpoint.json')
    selected = {r['Branch']:r for r in receipt['Selections'] if r['Phase']=='Outer' and r['Protocol']==routes[task]}
    if 'Direct' not in selected:
        raise ValueError('No native direct branch in HC04 selection')
    out = []
    for inner in range(1, 6):
        tr, va = partition(folds, task, outer, inner)
        pieces = {}
        for branch, picked in selected.items():
            file = folder/'Outer/Tune'/str(inner)/(picked['Candidate_ID']+'.json')
            stored = json_in(file)
            assert set(stored['Train']) == set(tr.index) and set(stored['Held']) == set(va.index)
            result = stored['Result']
            assert result['Status']=='Success' and set(result['Training_Used_IDs']) <= set(tr.index)
            assert set(result['Prediction_IDs']) <= set(va.index)
            pieces[branch] = pd.Series(result['Prediction'], index=result['Prediction_IDs'], dtype=float)
        combined = pieces['Direct'].copy()
        assert set(combined.index) == set(va.index)
        if 'Known' in pieces:
            combined.loc[pieces['Known'].index] = pieces['Known']
        out.extend((rid, va[rid], inner, float(value), rel(file)) for rid,value in combined.items())
    return out, 'Complete native HC04 inner archive, candidate-selection-adaptive', 'All'


def s2(task, outer, folds, test, matched_ids):
    folder = S202/'S202_Runs'/task/f'outer_{outer}'
    out = []
    main = json_in(folder/'Primary.json')
    is_full = set(main['Held_IDs']) == set(test.Record_ID)
    # Some S202 branches fit the entire roster but are routed only for matched baselines.
    is_full = is_full and not test.Routing.eq('Direct_Fallback').any()
    applicable = test if is_full else test[test.Uses_Measured_Baseline.str.casefold().eq('true')]
    native = pd.Series(main['Prediction'], index=main['Held_IDs'], dtype=float)
    assert native.index.is_unique and set(applicable.Record_ID) <= set(native.index)
    np.testing.assert_allclose(native.loc[applicable.Record_ID], applicable.Prediction.astype(float), rtol=0, atol=1e-10)
    for inner in range(1, 6):
        tr, va = partition(folds, task, outer, inner)
        file = folder/f'inner_{inner}.json'
        item = json_in(file)
        assert set(item['Fold_Membership']['Train']) == set(tr.index) and set(item['Fold_Membership']['Validation']) == set(va.index)
        assert set(item['Fitted_Train']) <= set(tr.index) and set(item['Validated']) <= set(va.index)
        out.extend((rid, va[rid], inner, float(value), rel(file)) for rid,value in zip(item['Validated'],item['Predicted'],strict=True)
                   if is_full or rid in matched_ids)
    return out, ('Fixed native S202 primary valid archive; no optimized fallback interval' if not is_full else
                 'Complete native S202 selected primary archive'), 'All' if is_full else 'Measured'


def cci(task, outer, folds, tape, plans):
    route = plans[(plans.Task == task) & (plans.Outer_Fold == str(outer))].iloc[0]
    donor = route['Donor'] if task in {'PHRR','TS_MPa'} else route['Selected_B']
    weight = float(route['Donor_Weight'])
    inner_oof = tape[(tape.Task == task) & (tape.Outer_Fold == str(outer))]
    left = inner_oof[inner_oof.Component.eq(route.Anchor)].set_index('Record_ID',verify_integrity=True)
    right = inner_oof[inner_oof.Component.eq(donor)].set_index('Record_ID',verify_integrity=True)
    assert set(left.index) == set(right.index) and len(left)
    right = right.loc[left.index]
    assert left.Inner_Fold.eq(right.Inner_Fold).all() and left.Group_B_ID.eq(right.Group_B_ID).all()
    source = rel(CCI/'CCI_Inner_Route_OOF.csv')
    out = []
    for inner, sub in left.groupby('Inner_Fold'):
        tr, va = partition(folds, task, outer, int(inner))
        assert set(sub.index) <= set(va.index) and va.loc[sub.index].eq(sub.Group_B_ID).all()
        assert not set(sub.Group_B_ID) & set(tr)
        score = (1-weight)*sub.Prediction.astype(float) + weight*right.loc[sub.index].Prediction.astype(float)
        out.extend((rid, va[rid], int(inner), float(value), source) for rid,value in score.items())
    return out, 'Native CCI inner component mix with scalar fixed by the outer-training selection; unmatched archive path unavailable', 'Neat' if task=='THR' else 'Measured'


def mi03(task, outer, folds):
    # This arm includes composite offsets selected from the same fold. Only recover a documented full native vector.
    folder = MI/'Runs'/task/f'outer_{outer}'
    out = []
    for inner in range(1,6):
        tr, va = partition(folds, task, outer, inner)
        file = folder/f'inner_{outer}_{inner}.json'
        record = json_in(file)
        assert set(record['Train']) == set(tr.index) and set(record['Held']) == set(va.index)
        assert len(record['Predictions']['A']) == len(record['Held'])
        out.extend((rid, va[rid], inner, float(value), rel(file)) for rid,value in zip(record['Held'],record['Predictions']['A'],strict=True))
    return out, 'Complete native MI03 Control A inner archive; scope includes its existing comparator routing', 'All'


def build():
    target, folds = primary()
    lookup = target.set_index(['Task','Record_ID']).Target_Usable.astype(float)
    registry = csv_in(P1/'P102_Research_Model_Scenario_Registry.csv').set_index('Task')
    full = csv_in(P1/'P108_Final_Research_OOF.csv').query('Task != "UL94_V0"')
    # Frozen prior status uses a route-derived indicator for S2 Delta-LOI. Exact deployed columns establish actual dependency.
    dependency = []
    for outer in range(1, 6):
        path = S202/'S202_Runs'/'Delta_LOI'/f'outer_{outer}'/'Primary.json'
        feature_names = json_in(path)['Features']
        selected = 'J2_Matched_Baseline' in feature_names
        changed = full.Task.eq('Delta_LOI') & full.Outer_Fold.eq(str(outer))
        actual = changed & full.Baseline_Stratum.isin({'Strict_Preknown','Historical_Conditional'}) & selected
        full.loc[changed,'Uses_Measured_Baseline'] = ['True' if finite else 'False' for finite in actual[changed]]
        dependency.append(dict(**key('Research','Delta_LOI','Conditional_Delta_Research',registry.at['Delta_LOI','Model_ID']),
                               Outer_Fold=outer, Matched_Baseline_Feature_Selected=selected, Comparator_Available_Rows=int(actual.sum()),
                               Feature_Receipt=rel(path), Previous_Registry_Exception='S2 Direct routing name alone does not identify predictor inputs; P1 preserved'))
    csv_out('M06_Research_Input_Dependency_Exception.csv', dependency)
    tape, plans = (csv_in(CCI/file) for file in ('CCI_Inner_Route_OOF.csv','CCI_Outer_Selections.csv'))
    calib, evaluation, gaps = [], [], []
    for (task, outer_text), test in full.groupby(['Task','Outer_Fold'],sort=False):
        outer = int(outer_text)
        scenario = registry.at[task,'Scenario'] if task!='Delta_LOI' else 'Conditional_Delta_Research'
        tags = key('Research',task,scenario,registry.at[task,'Model_ID'])
        held = test.set_index('Record_ID').Group_B_ID
        try:
            if task in {'LOI','Tg','Char_yield','Delta_THR'}:
                rows, caveat, route = hc04(task, outer, folds)
            elif task in {'FS_MPa','Delta_LOI','Delta_CY'}:
                matched = full[full.Task.eq(task) & full.Uses_Measured_Baseline.str.casefold().eq('true')]
                rows, caveat, route = s2(task, outer, folds, test, set(matched.Record_ID))
            elif task in {'PHRR','THR','TS_MPa'}:
                rows, caveat, route = cci(task, outer, folds, tape, plans)
            else:
                rows, caveat, route = mi03(task, outer, folds)
        except (KeyError, OSError, ValueError, AssertionError) as exc:
            gaps.append(dict(**tags, Outer_Fold=outer, Status='Blocked_Native_Calibration_Archive', Reason=str(exc)[:250], Covered_Rows=0, Uncovered_Rows=len(test)))
            continue
        assert len(rows)==len({row[0] for row in rows})
        for rid,group,inner,value,source in rows:
            assert group not in set(held) and rid not in held.index and np.isfinite(value)
            calib.append(dict(**tags, Outer_Fold=outer, Inner_Fold=inner, Record_ID=rid, Group_B_ID=group,
                              Target=lookup[task,rid], Prediction=value, Evidence=source, Archive_Scope=route, Limitation=caveat))
        permitted = (test.Uses_Measured_Baseline.str.casefold().eq('true') if route=='Measured' else
                     test.Routing.eq('Neat_No_Measured') if route=='Neat' else pd.Series(True,index=test.index))
        gaps.append(dict(**tags,Outer_Fold=outer, Status='Native_Partial_Route' if not permitted.all() else 'Native_Full_Archive',
                         Reason=caveat, Covered_Rows=int(permitted.sum()), Uncovered_Rows=int((~permitted).sum())))
        for row in test[permitted].itertuples():
            evaluation.append(dict(**tags, Outer_Fold=outer, Record_ID=row.Record_ID, Group_B_ID=row.Group_B_ID,
                                   Target=float(row.Target),Prediction=float(row.Prediction),Baseline_Stratum=row.Baseline_Stratum,
                                   Routing=row.Routing, Calibration_Route=route, Evidence=row.Source))
    csv_out('M06_Research_Calibration_Residuals.csv', calib)
    csv_out('M06_Research_Interval_Outer_Targets.csv', evaluation)
    csv_out('M06_Research_Interval_Path_Support.csv', gaps)
    return len(calib),len(evaluation)


if __name__ == '__main__':
    print(build())
