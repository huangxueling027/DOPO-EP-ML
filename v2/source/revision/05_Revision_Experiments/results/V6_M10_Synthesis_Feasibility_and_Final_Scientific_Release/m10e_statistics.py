"""Re-evaluate archived scores without any estimator or calibration fit."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import auc, average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score

from m10a_roles import HERE, M09, RESULTS, ROOT, read, sha, write

FINAL=RESULTS/'V6_Final_Research_Model_Reliability_and_Interpretation'
OOF=FINAL/'Figure_Research_OOF_Points.csv'
EXT=M09/'R03_Final_Research_External_Predictions.csv'


def rho(y,p):
    x=rankdata(y)
    z=rankdata(p)
    x-=x.mean()
    z-=z.mean()
    norm=np.linalg.norm(x)*np.linalg.norm(z)
    return float(x@z/norm) if norm else np.nan


def spearman_interval(frame,scope,seed_id):
    source_groups=[g.index.to_numpy() for _,g in frame.groupby('DOI',sort=True)]
    result=dict(Records=len(frame),Source_Clusters=len(source_groups),Resamples=0,Usable_Resamples=0,
                Spearman=None,Lower_95pct=None,Upper_95pct=None,
                Status='Undefined_Or_Insufficient_Source_Support',Condition='DOI or catalog-linked source cluster')
    if len(frame)<2:
        return result
    yy=frame.Observed.astype(float)
    pp=frame.Prediction.astype(float)
    result['Spearman']=rho(yy.to_numpy(),pp.to_numpy())
    if len(source_groups)<5 or not np.isfinite(result['Spearman']):
        return result
    seed=int(hashlib.sha256((seed_id+' '+scope).encode()).hexdigest()[:8],16)
    rng=np.random.default_rng(seed)
    draws=[]
    for _ in range(2000):
        ids=rng.integers(0,len(source_groups),size=len(source_groups))
        indexes=np.concatenate([source_groups[i] for i in ids])
        value=rho(yy.loc[indexes].to_numpy(),pp.loc[indexes].to_numpy())
        if np.isfinite(value):
            draws.append(value)
    result.update(Resamples=2000,Usable_Resamples=len(draws),Seed=seed)
    if len(draws)>=1000:
        result.update(Lower_95pct=float(np.quantile(draws,.025)),Upper_95pct=float(np.quantile(draws,.975)),
                      Status='Descriptive_Source_Cluster_Percentile_Bounds')
    return result


def classify(y,p,prob,positive,bins,threshold):
    assert positive in (0,1)
    a=(y==positive).astype(int)
    b=(p==positive).astype(int)
    q=prob if positive==1 else 1-prob
    tn,fp,fn,tp=confusion_matrix(a,b,labels=[0,1]).ravel()
    effective=np.minimum((q*bins).astype(int),bins-1)
    result=dict(Positive_Class='V0' if positive==1 else 'Non_V0',
                Records=len(y),Positive_Class_N=int(a.sum()),Other_Class_N=int(len(y)-a.sum()),
                TP=int(tp),FP=int(fp),FN=int(fn),TN=int(tn),Threshold_On_Published_P_V0=threshold,
                Predicted_Polarity='P(V0) >= 0.5' if positive==1 else 'P(V0) < 0.5',
                Precision=tp/(tp+fp) if tp+fp else None,Recall=tp/(tp+fn) if tp+fn else None,
                F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,Brier=float(np.mean((a-q)**2)),
                ECE=float(sum((effective==i).mean()*abs(a[effective==i].mean()-q[effective==i].mean())
                              for i in set(effective))),ECE_Bins=bins)
    if len(set(a))==2:
        precision,recall,_=precision_recall_curve(a,q)
        result.update(AP=average_precision_score(a,q),PR_AUC_Trapezoidal=auc(recall,precision),ROC_AUC=roc_auc_score(a,q),
                      Ranking_Metric_Status='Both observed classes')
    else:
        result['Ranking_Metric_Status']='Single observed class; AP, PR-AUC and ROC-AUC withheld'
    return result


def main():
    assert (HERE/'M10D_Checkpoint.json').is_file()
    external=read(EXT)
    oof=read(OOF)
    assert len(external)==328 and len(oof)==4186
    regress=external[external.Task.ne('UL94_V0')].copy()
    summary=[]
    for (task,scenario), rows in regress.groupby(['Task','Scenario']):
        sets={'All_Scored':rows,'Modified':rows[rows.Neat.eq('False')],'Neat_EP':rows[rows.Neat.eq('True')]}
        for scope,v in sets.items():
            summary.append(dict(Task=task,Scenario=scenario,Scope=scope,**spearman_interval(v,scope,f'{task}/{scenario}'),
                                Interpretation='Descriptive external source bootstrap with development-contact and sparse-cluster limits.'))
    write('M10E_External_Spearman_Source_Intervals.csv',summary)
    uc=oof[oof.Task.eq('UL94_V0')]
    ux=external[external.Task.eq('UL94_V0')]
    assert len(uc)==580 and len(ux)==37 and uc.Score_Kind.eq('calibrated_probability').all()
    groups=[('Historical_Group_Held_OOF','All',uc,'Target','Score',10)]
    groups.extend(('Historical_Group_Held_OOF',f'Fold_{fold}',sub,'Target','Score',10) for fold,sub in uc.groupby('Outer_Fold'))
    groups.extend(('Supplementary_External_No_Measured',k,v,'Observed','Probability_Positive',5) for k,v in
                  (('All',ux),('Modified',ux[ux.Neat.eq('False')]),('Neat_EP',ux[ux.Neat.eq('True')])))
    groups.extend(('Supplementary_External_No_Measured',f'Source_{k}',v,'Observed','Probability_Positive',5)
                  for k,v in ux.groupby('Source_ID'))
    metrics=[]
    for evaluation,scope,rows,target,score,bins in groups:
        y=rows[target].astype(float).to_numpy()
        p=rows.Prediction.astype(float).to_numpy()
        assert np.isin(y,[0,1]).all() and np.isin(p,[0,1]).all()
        prob=rows[score].astype(float).to_numpy()
        assert np.array_equal(p,(prob>=.5).astype(int))
        for pos in (1,0):
            metrics.append(dict(Evaluation=evaluation,Scope=scope,Model_ID=rows.Model_ID.iat[0],
                  **classify(y,p,prob,pos,bins,.5),Evidence='Inherited P108 group-held and R03 sealed final predictions'))
    write('M10E_UL94_Class_Oriented_Metrics.csv',metrics)
    write('M10E_Extra_Statistics_Consumed_Inputs.csv',[
        dict(Path=p.relative_to(ROOT).as_posix(),SHA256=sha(p),Bytes=p.stat().st_size) for p in (OOF,EXT)])
    print(f'{len(summary)} external Spearman rows ({sum(r["Usable_Resamples"]>=1000 for r in summary)} with bounds), '
          f'{len(metrics)} class-oriented UL94 rows, 0 performance/calibration/AD fits')


if __name__=='__main__':
    main()
