"""Frozen-model six-endpoint multiobjective analysis. No estimator fitting."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
FINAL = RESULTS / 'V6_Final_Research_Model_Reliability_and_Interpretation'
LB = RESULTS / 'V6_M07_M09_Literature_Benchmark_And_Final_Screening_Preparation'
RULES = HERE / 'M09B_Ranking_Rules.json'
RULE_SHA = '0de467e12a2e4249d9926d9874da1632ec989db49302786e6e8dfc60b2d1e608'
PRED = HERE / 'M09B_Research_Model_Predictions.csv'
SUPPORT = HERE / 'M09B_AD_And_Interval_Registry.csv'
ABC = ('Primary-3', 'Sensitivity-4', 'Tradeoff-6')
NAMES = dict(zip(ABC, ('M09B_Pareto_Three_Objectives.csv','M09B_Pareto_Four_Objectives.csv','M09B_Pareto_Six_Objectives.csv')))
KEY = ['Structure_ID', 'Scenario_ID', 'Flux_kW_m2', 'Task']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return pd.read_csv(path, encoding='utf-8-sig', keep_default_na=False, dtype=str)


def write(name, rows):
    out=HERE/name
    tmp=out.with_suffix(out.suffix+'.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False,encoding='utf-8-sig')
    tmp.replace(out)


def loss_matrix(frame, objectives):
    """Transform physical quantities to minimization and declared precision."""
    return np.column_stack([np.round(frame[k].astype(float).to_numpy(), 12) * (1 if goal=='min' else -1)
                            for k,goal in objectives.items()])


def fronts(loss):
    """Compute layered non-dominance, preserving exact ties."""
    dominates = np.all(loss[:, None, :] <= loss[None, :, :], axis=2) & np.any(
        loss[:, None, :] < loss[None, :, :], axis=2)
    degree = dominates.sum(axis=0)
    layers = np.zeros(len(loss),dtype=int)
    for layer in range(1,len(loss)+1):
        frontier=np.flatnonzero(degree==0)
        if not len(frontier):
            break
        layers[frontier]=layer
        degree[frontier]=-1
        degree-=dominates[frontier].sum(axis=0)
    assert np.all(layers>0)
    return layers


def ranking(frame, objectives):
    if frame.empty:
        return frame.assign(Pareto_Layer=pd.Series(dtype=int), Mean_Loss_Percentile=pd.Series(dtype=float),
                            Competition_Rank=pd.Series(dtype=int),Tie_Size=pd.Series(dtype=int))
    loss=loss_matrix(frame,objectives)
    n=len(frame)
    percentile=(rankdata(loss,axis=0,method='average')-1)/max(n-1,1)
    scored=frame.assign(Pareto_Layer=fronts(loss), Mean_Loss_Percentile=percentile.mean(axis=1).round(12))
    scored=scored.sort_values(['Pareto_Layer','Mean_Loss_Percentile','Structure_ID'],kind='stable').reset_index(drop=True)
    quality=['Pareto_Layer','Mean_Loss_Percentile']
    scored['Competition_Rank']=scored.groupby(quality,sort=False).Pareto_Layer.transform(lambda x:x.index[0]+1)
    scored['Tie_Size']=scored.groupby(quality,sort=False).Pareto_Layer.transform('size')
    return scored


def leading(table,n):
    return set(table.loc[table.Competition_Rank.le(n),'Structure_ID'])


def compare(left,right,code,context,description):
    """Compare rankings already computed on the identical comparison roster."""
    l=left.set_index('Structure_ID',verify_integrity=True)
    r=right.set_index('Structure_ID',verify_integrity=True)
    assert set(l.index)==set(r.index)
    n=len(l)
    result=dict(Comparison=code,Context=context,Common_Candidates=n,Description=description,
                Comparison_Scope='Identical candidate keys, model system and approved formulation')
    rho=None
    if n>=2 and l.Competition_Rank.nunique()>1 and r.Competition_Rank.nunique()>1:
        rho=float(spearmanr(l.Competition_Rank,r.loc[l.index,'Competition_Rank']).statistic)
    result['Spearman_Rank']=rho
    for cutoff in (10,20):
        a,b=leading(left,cutoff),leading(right,cutoff)
        union=a|b
        result.update({f'Left_Top{cutoff}_N':len(a),f'Right_Top{cutoff}_N':len(b),
                       f'Top{cutoff}_Common_N':len(a&b),f'Top{cutoff}_Jaccard':len(a&b)/len(union) if union else None,
                       f'Top{cutoff}_Common_IDs':'|'.join(sorted(a&b))})
    a,b=set(l.index[l.Pareto_Layer.eq(1)]),set(r.index[r.Pareto_Layer.eq(1)])
    result.update(Left_Front_N=len(a),Right_Front_N=len(b),Front_Common_N=len(a&b),
                  Front_Jaccard=len(a&b)/len(a|b) if a|b else None)
    return result


def endpoints(frame,objectives,favorable):
    adjusted=frame.copy()
    for key,goal in objectives.items():
        if key=='UL94_V0':
            continue
        use_upper=(goal=='max')==favorable
        adjusted[key]=adjusted[key+('_Upper' if use_upper else '_Lower')]
    return adjusted


def interval_stress(frame,objectives):
    columns=[key+suffix for key in objectives if key!='UL94_V0' for suffix in ('_Lower','_Upper')]
    good=frame.dropna(subset=columns)
    low=endpoints(good,objectives,False)
    high=endpoints(good,objectives,True)
    if len(good):
        worst,best=loss_matrix(low,objectives),loss_matrix(high,objectives)
        certain=((worst[:,None,:]<=best[None,:,:]).all(axis=2)&(worst[:,None,:]<best[None,:,:]).any(axis=2))
        np.fill_diagonal(certain,False)
        retention=pd.Series(~certain.any(axis=0),index=good.Structure_ID)
    else:
        retention=pd.Series(dtype=bool)
    return good,low,high,retention


def probability_stress(frame,sign):
    pattern=frame.Structure_ID.map(lambda s: 1 if int(hashlib.sha256(s.encode()).hexdigest()[0],16)%2 else -1)
    return frame.assign(UL94_V0=(frame.UL94_V0 + sign*0.05*pattern).clip(0,1))


def prepare():
    assert digest(RULES)==RULE_SHA
    assert (HERE/'M09A_Candidate_Freeze.json').is_file()
    rules=json.loads(RULES.read_text(encoding='utf-8'))
    library=read(HERE/'M09A_Combined_Candidate_Library.csv')
    assert library.Structure_ID.is_unique
    pred=read(PRED)
    pred=pred[pred.Runtime_Status.eq('Predicted')].copy()
    identity=read(FINAL/'F01_Final_12_Task_Model_Identity_Registry.csv').set_index('Task')
    for r in pred.itertuples():
        assert (r.Model_ID,r.Model_SHA256)==tuple(identity.loc[r.Task,['Research_Deployment_ID','Research_Deployment_SHA256']])
    supplemental=read(SUPPORT)
    mergekey=['Prediction_ID'] if 'Prediction_ID' in pred and 'Prediction_ID' in supplemental else KEY
    desired=[c for c in ('AD_Status','Lower','Upper','Domain_Use','R3_08_Multi_Role_Smax_And_Murcko') if c not in pred and c in supplemental]
    if desired:
        source=supplemental[mergekey+desired].drop_duplicates()
        pred=pred.merge(source,on=mergekey,how='left',validate='one_to_one')
    assert {'Lower','Upper','AD_Status'}.issubset(pred)
    if 'Domain_Use' in pred:
        pred.loc[~pred.Domain_Use.eq('Within_Observed_Computational_Support') &
                 pred.AD_Status.eq('Within_Observed_Support'),'AD_Status']='Joint_Or_Field_Support_Limits'
    assert set(pred.Structure_ID).issubset(set(library.Structure_ID))
    pred['Value']=pd.to_numeric(pred.Prediction,errors='coerce')
    cls=pred.Task.eq('UL94_V0')
    pred.loc[cls,'Value']=pd.to_numeric(pred.loc[cls,'Probability_Positive'],errors='coerce')
    assert pred.Value.notna().all() and np.isfinite(pred.Value).all()
    assert pred.loc[cls,'Value'].between(0,1).all()
    pred.Flux_kW_m2=pd.to_numeric(pred.Flux_kW_m2,errors='coerce')
    generic=pred[pred.Flux_kW_m2.isna()]
    assert not generic.Task.isin(['PHRR','THR']).any()
    pred=pd.concat([pred[pred.Flux_kW_m2.notna()],*(generic.assign(Flux_kW_m2=f) for f in rules['Flux_kW_m2'])])
    assert not pred.duplicated(KEY).any()
    for col in ('Lower','Upper'):
        pred[col]=pd.to_numeric(pred[col],errors='coerce')
    bounds=pred[pred.Lower.notna()&pred.Upper.notna()]
    assert bounds.Lower.le(bounds.Upper).all()
    idx=KEY[:3]
    numbers=pred.pivot(index=idx,columns='Task',values='Value')
    for goal in rules['Objective_Sets']['Tradeoff-6']:
        if goal not in numbers:
            numbers[goal]=np.nan
    for column in ('AD_Status','Lower','Upper'):
        for task,value in pred.groupby('Task'):
            numbers[task+'_'+column]=value.set_index(idx)[column]
        for goal in rules['Objective_Sets']['Tradeoff-6']:
            if goal+'_'+column not in numbers:
                numbers[goal+'_'+column]=np.nan
    return rules,library,numbers.reset_index()


def main():
    rules,library,numbers=prepare()
    aims=rules['Objective_Sets']
    out={a:[] for a in ABC}
    ledger=[]
    comparison_rows=[]
    strata={}
    for (scene,flux),available in numbers.groupby(['Scenario_ID','Flux_kW_m2'],sort=True):
        context=f'{scene}/{flux:g}'
        cohorts={}
        for code in ABC:
            objective=aims[code]
            part=available.dropna(subset=list(objective)).copy()
            cohorts[code]=part
            domains=[key+'_AD_Status' for key in objective]
            part['Full_Observed_AD_Support']=part[domains].eq('Within_Observed_Support').all(axis=1)
            part['Overall_Use']=np.where(part.Full_Observed_AD_Support,'Observed_Computational_Support_Only','Exploratory_AD_Limit')
            point=ranking(part,objective)
            clean,pess,opt,retention=interval_stress(part,objective)
            point['Supported_Empirical_Widths_For_All_Regressions']=point.Structure_ID.isin(clean.Structure_ID)
            point['Undominated_Under_Interval_Separated_Comparison']=point.Structure_ID.map(retention)
            point['Top10_With_Ties']=point.Competition_Rank.le(10)
            point['Top20_With_Ties']=point.Competition_Rank.le(20)
            point['Proposal_Scope']='Preliminary frozen-model prediction on common virtual formula'
            out[code].append(point)
            ledger.append(dict(Scenario_ID=scene,Flux_kW_m2=flux,Objectives=code,
                               Registered=len(library),Any_Successful_Endpoint=len(available),Complete_For_Ranking=len(part),
                               Not_Complete_Or_Eligible=len(library)-len(part),
                               Full_Observed_AD_Support=int(part.Full_Observed_AD_Support.sum()),
                               Full_Width_Support=len(clean),Pareto_Front=int(point.Pareto_Layer.eq(1).sum()),
                               Top10_With_Ties=len(leading(point,10)),Top20_With_Ties=len(leading(point,20))))
            strata[scene,flux,code]=part
            comparison_rows.append(compare(ranking(pess,objective),ranking(opt,objective),code+'_Width_Variants',context,
                                           'Pessimistic vs optimistic endpoints, on complete supported-width subset only.'))
            for endpoint in ('LOI','TS_MPa'):
                if endpoint not in objective:
                    continue
                known=part.dropna(subset=[endpoint+'_Lower',endpoint+'_Upper'])
                one={endpoint:objective[endpoint]}
                comparison_rows.append(compare(ranking(endpoints(known,one,False),objective),
                                               ranking(endpoints(known,one,True),objective),
                                               code+'_'+endpoint+'_Width_Only',context,
                                               'Single-endpoint width sensitivity, other objectives fixed. Zero eligible means width was not supported.'))
            comparison_rows.append(compare(ranking(probability_stress(part,1),objective),ranking(probability_stress(part,-1),objective),
                                           code+'_Probability_Stress',context,'Deterministic +/-0.05 UL94 pressure, not a confidence interval.'))
        for i,j in ((0,1),(0,2),(1,2)):
            c1,c2=ABC[i],ABC[j]
            both=cohorts[c2]
            comparison_rows.append(compare(ranking(both,aims[c1]),ranking(both,aims[c2]),f'{c1}_vs_{c2}',context,
                                           'Objective sensitivity; rank both on common complete roster for the larger set.'))
        every=cohorts['Tradeoff-6']
        comparison_rows.append(compare(ranking(every,aims['Primary-3']),ranking(every,aims['Sensitivity-4']),
                                       'Primary-3_vs_Sensitivity-4_All_Six_Complete',context,'All-six complete roster control.'))
    for scene in sorted(set(numbers.Scenario_ID)):
        for code in ABC:
            a=strata.get((scene,35,code))
            b=strata.get((scene,50,code))
            if a is None or b is None:
                continue
            common=set(a.Structure_ID)&set(b.Structure_ID)
            comparison_rows.append(compare(ranking(a[a.Structure_ID.isin(common)],aims[code]),
                                           ranking(b[b.Structure_ID.isin(common)],aims[code]),
                                           code+'_35_vs_50',scene,'Directional flux sensitivity on same virtual formula and candidate roster.'))
    results={key:pd.concat(blocks,ignore_index=True) if blocks else pd.DataFrame() for key,blocks in out.items()}
    assert len(results['Primary-3']),'No lawful primary comparison cohort'
    for code,table in results.items():
        write(NAMES[code],table)
    write('M09B_Ranking_Cohort_And_Exclusion_Counts.csv',ledger)
    write('M09B_Ranking_Stability.csv',comparison_rows)
    priority=results['Primary-3'].loc[lambda p:p.Top20_With_Ties].copy()
    counts10=priority[priority.Top10_With_Ties].groupby(['Scenario_ID','Structure_ID']).Flux_kW_m2.nunique()
    counts20=priority.groupby(['Scenario_ID','Structure_ID']).Flux_kW_m2.nunique()
    keys=priority.set_index(['Scenario_ID','Structure_ID']).index
    priority['Top10_At_Both_Fluxes']=counts10.reindex(keys,fill_value=0).to_numpy()==2
    priority['Top20_At_Both_Fluxes']=counts20.reindex(keys,fill_value=0).to_numpy()==2
    priority['Full_Interval_Robustness']=np.where(priority.Supported_Empirical_Widths_For_All_Regressions,
                                                  'Endpoint_Sensitivity_Evaluated','Insufficient_Interval_Evidence')
    priority['Final_Scientific_Designation']='Exploratory shortlist; chemistry and data limits remain visible'
    keep=[k for k in ('Structure_ID','Canonical_SMILES','Source_Class','Material_Role','Parent_Structure_ID') if k in library]
    priority=priority.merge(library[keep],on='Structure_ID',validate='many_to_one')
    write('M09B_Priority_Candidate_Registry.csv',priority)
    literature_comparison(library,results)
    print(f'Ranked {len(results["Primary-3"])} primary structure–flux records; 0 fits. {len(comparison_rows)} comparisons.')


def literature_comparison(library,results):
    source=read(LB/'LB06_Experimental_Candidate_Registry.csv').rename(columns={'Canonical_Isomeric_SMILES':'Canonical_SMILES'})
    library_subset=library[['Structure_ID','Canonical_SMILES']].drop_duplicates()
    assert library_subset.Canonical_SMILES.is_unique
    exact=source.merge(library_subset,on='Canonical_SMILES',how='left',suffixes=('_Literature',''),validate='one_to_one')
    assert len(exact)==11 and exact.Structure_ID.ne('').all() and exact.Structure_ID.notna().all()
    eligibility=read(HERE/'M09B_Prediction_Eligibility.csv')
    evidence_columns=[name for name in ('Eligibility_Reason','Admission_Reason','Reason','Disposition','Status')
                      if name in eligibility]
    if evidence_columns:
        mapped=(eligibility.set_index('Structure_ID')[evidence_columns].fillna('').astype(str).agg(' | '.join,axis=1)
                .groupby(level=0).agg(lambda x:' || '.join(sorted(set(x)-{''}))))
        exact['Eligibility_Evidence']=exact.Structure_ID.map(mapped)
    rows=[]
    for code,table in results.items():
        ranks=table[['Structure_ID','Scenario_ID','Flux_kW_m2','Pareto_Layer','Competition_Rank',
                     'Top10_With_Ties','Top20_With_Ties','Overall_Use']] if len(table) else pd.DataFrame(columns=['Structure_ID'])
        joined=exact.merge(ranks,on='Structure_ID',how='left',validate='one_to_many')
        joined['Objectives']=code
        joined['Rank_Disposition']=np.where(joined.get('Competition_Rank',pd.Series(index=joined.index,dtype=float)).notna(),
                                             'Ranked_On_Approved_Common_Condition','No_Complete_Eligible_Objective_Row')
        joined['Comparison_Use']='Common-formula model-only estimates, original tested recipes retained separately in LB01–LB04'
        rows.append(joined)
    write('M09B_Literature_Candidate_Comparison.csv',pd.concat(rows,ignore_index=True))


if __name__=='__main__':
    main()
