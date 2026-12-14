"""Audit and evaluate the released UL94 protocol's existing grouped calibration."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, roc_auc_score)

from m06_common import HC04, P1, ROOT, csv_in, csv_out, json_in, key, partition, primary, rel, sha


def bins(frame):
    indices = np.minimum(np.floor(10 * frame.Score).astype(int), 9)
    out = []
    for i in range(10):
        part = frame.loc[indices.eq(i)]
        out.append(dict(Bin=i+1, Lower=i/10, Upper=(i+1)/10, Rows=len(part),
                        Mean_Probability=float(part.Score.mean()) if len(part) else None,
                        Observed_Fraction=float(part.Target.mean()) if len(part) else None,
                        ECE_Contribution=float(len(part)*abs(part.Score.mean()-part.Target.mean())/len(frame)) if len(part) else 0.))
    return out


def scores(frame):
    out = dict(Rows=len(frame), Groups=frame.Group_B_ID.nunique(), Threshold=.5,
               Brier=brier_score_loss(frame.Target, frame.Score), ECE=sum(row['ECE_Contribution'] for row in bins(frame)),
               ROC_AUC=roc_auc_score(frame.Target, frame.Score), Average_Precision=average_precision_score(frame.Target, frame.Score),
               Macro_F1=f1_score(frame.Target, frame.Prediction, average='macro'),
               Balanced_Accuracy=balanced_accuracy_score(frame.Target, frame.Prediction))
    out.update(zip(('TN','FP','FN','TP'), confusion_matrix(frame.Target, frame.Prediction, labels=[0,1]).ravel(), strict=True))
    return out


def extract_probabilities(file):
    item = json_in(file)
    result = item.get('Result', item)
    return pd.Series(result['Prediction'], index=result['Prediction_IDs'], dtype=float)


def audit():
    _, memberships = primary()
    model = csv_in(P1/'P101_Final_Research_Model_Registry.csv').set_index('Task').loc['UL94_V0','Model_ID']
    original = csv_in(P1/'P108_Final_Research_OOF.csv').query('Task == "UL94_V0"')
    assert original.Model_ID.eq(model).all() and original.Score_Kind.eq('calibrated_probability').all()
    assert len(original) == 580 and original.Record_ID.is_unique
    official = original.copy()
    for field in ('Target','Score','Prediction'):
        official[field] = pd.to_numeric(official[field], errors='raise')
    assert official.Score.between(0.,1.).all() and official.Prediction.eq(official.Score.ge(.5)).all()
    tags = key('Class','UL94_V0','Pred-A',model)
    published = json_in(P1/'P105_UL94_Optimized_Deployment.json')
    release_plan = json_in(P1/'P105_UL94_Deployment_Preregistration.json')
    full_train = set(official.Record_ID)
    release_tags = key('Class','UL94_V0','Pred-A',published['Model_ID'])
    evidence, folds, binned = [], [], []
    for outer, rows in official.groupby('Outer_Fold'):
        train, held = partition(memberships,'UL94_V0',int(outer),0)
        assert set(held.index) == set(rows.Record_ID)
        folder = HC04 / 'Runs/UL94_V0' / f'outer_{outer}'
        checkpoint = json_in(folder / 'checkpoint.json')
        chosen = [row for row in checkpoint['Selections'] if row.get('Phase') == 'Outer' and row.get('Calibration')]
        pair = next(row for row in checkpoint['Selections'] if row.get('Phase') == 'Outer' and row['Protocol'] == 'Selected_Fusion')
        forecasts = {}
        for sel in chosen:
            cal = sel['Calibration']
            assert sha(ROOT/cal['Model_Path']) == cal['Model_SHA256'] and sha(ROOT/sel['Model_Path']) == sel['Model_SHA256']
            assert set(train.index) == set(cal['Train_IDs']) == set(cal['Tune_OOF_IDs'])
            assert set(cal['Train_IDs']).isdisjoint(rows.Record_ID)
            for inner in range(1,6):
                train_sub, held_sub = partition(memberships,'UL94_V0',int(outer),inner)
                p = folder / 'Outer/Tune' / str(inner) / f"{sel['Candidate_ID']}.json"
                record = json_in(p)
                assert set(record['Train']) == set(train_sub.index) and set(record['Held']) == set(held_sub.index)
                assert set(record['Result']['Prediction_IDs']) == set(held_sub.index)
            raw = extract_probabilities((ROOT/sel['Model_Path']).with_suffix('.json'))
            assert set(raw.index) == set(rows.Record_ID)
            clipped = np.clip(raw, cal['Prob_Clip'], 1-cal['Prob_Clip'])
            forecasts[sel['Protocol']] = expit(cal['Coefficient'] * logit(clipped) + cal['Intercept'])
            evidence.append(dict(**tags, Outer_Fold=outer, Component=sel['Protocol'], Method=cal['Method'],
                                 Fitting_Rows=len(cal['Train_IDs']), Fitting_Groups=train.nunique(),
                                 Outer_Overlap=0, Score_Kind='calibrated_probability', Calibrator=cal['Model_Path'],
                                 Calibrator_SHA256=cal['Model_SHA256'], Weight_First=pair['Weight_First'],
                                 Threshold=.5, Evidence=rel(folder/'checkpoint.json'), Release_Scope='Historical group-held OOF'))
        mix = pair['Weight_First']*forecasts[pair['Pair'][0]] + (1-pair['Weight_First'])*forecasts[pair['Pair'][1]]
        assert np.allclose(mix.loc[rows.Record_ID], rows.Score, atol=1e-12, rtol=0)
        scoped = dict(**tags, Outer_Fold=outer)
        folds.append(dict(**scoped, **scores(rows)))
        binned.extend(dict(**scoped, **row) for row in bins(rows))
    for component in published['Components']:
        cal = component['Calibrator']
        assert sha(ROOT/cal['Model_Path']) == cal['Model_SHA256'] and sha(ROOT/component['Model_Path']) == component['Model_SHA256']
        assert set(cal['Train_IDs']) == set(cal['Tune_OOF_IDs']) == full_train
        for i, (tr, va) in enumerate(release_plan['Original_Outer_Memberships_As_Deployment_Internal_Selection'], 1):
            held_rows = set(official[official.Outer_Fold.eq(str(i))].Record_ID)
            assert held_rows == set(va) and set(tr) == full_train - held_rows
            f = P1 / 'P105_UL94_Full_Fit/Full_Roster/Tune' / str(i) / f"{component['Selection']['ID']}.json"
            check = json_in(f)
            assert set(check['Train']) == set(tr) and set(check['Held']) == set(va)
        evidence.append(dict(**release_tags, Outer_Fold='Full_Roster_Refit', Component=component['Protocol'], Method=cal['Method'],
                             Fitting_Rows=len(full_train), Fitting_Groups=official.Group_B_ID.nunique(), Outer_Overlap='',
                             Score_Kind='calibrated_probability', Calibrator=cal['Model_Path'], Calibrator_SHA256=cal['Model_SHA256'],
                             Weight_First=published['Weight'], Threshold=published['Threshold'],
                             Evidence=rel(P1/'P105_UL94_Deployment_Preregistration.json'),
                             Release_Scope='Full-roster training; corresponding historical protocol OOF only; no new test qualification'))
    summary = dict(**tags, Outer_Fold='Pooled', **scores(official))
    csv_out('M06_UL94_Probability_Evaluation.csv', [summary,*folds])
    csv_out('M06_UL94_Reliability_Bins.csv', [dict(**tags, Outer_Fold='Pooled', **row) for row in bins(official)] + binned)
    csv_out('M06_UL94_Calibration_Contract.csv', evidence)
    csv_out('M06_UL94_Probability_OOF.csv', official.assign(Scenario=tags['Scenario'], Cohort_ID=tags['Cohort_ID'],
                                                           Protocol_ID=tags['Protocol_ID'], Threshold=.5))
    return summary


if __name__ == '__main__':
    print(audit())
