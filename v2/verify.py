"""Offline verification. No estimators are loaded or trained."""
from pathlib import Path
import sys,hashlib
import numpy as np,pandas as pd,openpyxl
from sklearn.metrics import f1_score,r2_score
D=Path(sys.argv[1])
def get(s):return pd.read_csv(D/s,low_memory=False)
if (D/'SHA256SUMS.txt').exists():
 for line in (D/'SHA256SUMS.txt').read_text().splitlines():
  h,p=line.split('  ',1);assert hashlib.sha256((D/p).read_bytes()).hexdigest()==h,p
a='Dataset_and_split/'
db=get(a+'data_v6_final_frozen.csv')
assert db.shape==(599,66) and db.Record_ID.nunique()==599 and db.Reference.nunique()==130
assert [r[0] for r in list(openpyxl.load_workbook(D/'Data_Dictionary.xlsx').active.values)[1:]]==db.columns.tolist()
gr=get(a+'Group_B_Final_Membership.csv')
assert len(gr)==599 and gr.Group_B_ID.nunique()==121
el=get(a+'V6_Final_Task_Eligibility.csv').query('Formal_Admission=="Yes"')
f=get(a+'V6_Final_Fold_Membership.csv').query('Analysis_Set=="Primary_Group_B_Final"')
o=get('Research_evaluation/Figure_Research_OOF_Points.csv')
k=['Task','Record_ID','Group_B_ID']
assert len(el)==len(o)==4186 and not o.duplicated(k[:2]).any()
assert len(o.merge(gr,on=k[1:]))==4186
assert len(o.merge(f.query('Split_Role=="outer_test"'),on=k+['Outer_Fold'],validate='1:1'))==4186
e=o.merge(el,on=k,validate='1:1')
assert len(e)==4186 and np.allclose(e.Target,e.Admitted_Value)
for (task,j),b in f.groupby(['Task','Outer_Fold']):
 tr=b.query('Split_Role=="outer_train"');te=b.query('Split_Role=="outer_test"')
 assert not set(tr.Group_B_ID)&set(te.Group_B_ID)
 h=b[b.Split_Role.str.startswith('inner')]
 assert h.Inner_Fold.nunique()==5 and sorted(h.query('Split_Role=="inner_validation"').Record_ID)==sorted(tr.Record_ID)
 for i,v in h.groupby('Inner_Fold'):
  assert sorted(v.Record_ID)==sorted(tr.Record_ID) and v.groupby('Group_B_ID').Split_Role.nunique().max()==1
def score(t,y,p):return f1_score(y,p,average='macro') if t=='UL94_V0' else r2_score(y,p)
ref=dict(zip('LOI PHRR THR UL94_V0 TS_MPa FS_MPa Tg Char_yield Delta_LOI Delta_PHRR Delta_THR Delta_CY'.split(),zip([599,406,397,580,256,228,336,196,468,289,283,148],[121,108,106,120,60,51,82,43,121,106,104,43],[.713775,.605174,.521334,.787470,.564943,.655423,.604586,.206329,.505508,.210162,.312037,.169530])))
summary=get('Figures/Tables/Final_12_Model_Performance.csv').set_index('Task')
assert set(o.Task)==set(ref)
for t,x in o.groupby('Task'):
 s=score(t,x.Target,x.Prediction);print(t,len(x),x.Group_B_ID.nunique(),round(s,7))
 r=summary.loc[t];assert (len(x),x.Group_B_ID.nunique())==ref[t][:2] and abs(s-ref[t][2])<.00000051 and np.isclose(s,r.Historical_Pooled_OOF)
 fold=[score(t,v.Target,v.Prediction) for _,v in x.groupby('Outer_Fold')]
 assert np.isclose(np.mean(fold),r.Historical_Fold_Mean) and any(np.isclose(np.std(fold,ddof=j),r.Historical_Fold_SD) for j in [0,1])
 if t!='UL94_V0':
  err=x.Prediction-x.Target
  assert np.isclose(abs(err).mean(),r.MAE) and np.isclose(np.sqrt((err**2).mean()),r.RMSE)
l=get('Final_literature_scores/R03_Final_Research_External_Predictions.csv')
assert len(l)==328 and l.DOI.nunique()==11 and len(l.drop_duplicates(['DOI','Specimen_ID']))==38 and len(l.drop_duplicates(['DOI','Specimen_ID','Task']))==202
for t,n,m in [('LOI',38,.7924),('PHRR',17,.5332),('THR',17,-.1086),('UL94_V0',37,.6445)]:
 x=l.query("Scenario=='B_Research_No_Measured' and Task==@t")
 assert len(x)==n and round(score(t,x.Observed,x.Prediction),4)==m
b='Design_and_screening/'
lib=get(b+'M09A_Combined_Candidate_Library.csv')
assert lib.Structure_ID.nunique()==463 and get(b+'M09A_New_Candidate_Library.csv').Structure_ID.nunique()==43
u=get('Figures/08_Figure_Source_Data/Figure_7.csv')
assert u.Candidate_ID.tolist()==['CAND_R2_'+i for i in '067 261 086 059 045 263'.split()]
assert len(u.merge(lib,on=['Structure_ID','Candidate_ID','Canonical_SMILES','Candidate_Name']))==6
for v in ['Three','Four','Six']:
 p=get(b+'M09B_Pareto_'+v+'_Objectives.csv')
 assert len(p)==496 and p.groupby('Flux_kW_m2').Structure_ID.nunique().to_dict()=={35:248,50:248}
 if v=='Three':
  for flux,ranks in [(35,[1,2,3,4,5,7]),(50,[1,8,2,4,10,9])]:
   assert p.query('Flux_kW_m2==@flux').set_index('Structure_ID').loc[u.Structure_ID].Competition_Rank.tolist()==ranks
s=get('Figures/Tables/Six_priorities_stress_records.csv')
assert s.Comparison.nunique()==84 and s.query('Objective_Set=="Primary-3"').groupby('Candidate_ID').Stress_Top10.sum().loc[u.Candidate_ID].tolist()==[18,13,15,13,13,11]
assert get('Reliability/M11B_No_Baseline_OOF_Predictions.csv').Prediction_Provenance.value_counts().tolist()==[1433,7]
z=get('Reliability/M11A_YScrambling_Null_Distribution.csv')
assert z.Formal_P_Value.isna().all() and (z[z.Replicate>0].groupby('Task').size()==999).all()
h=get('Reliability/M11D_Multi_Dimensional_AD_Registry.csv')
assert h.Structure_ID.nunique()==248 and not h.Joint_Dimensional_Review.isin(['Supported','In_Domain']).any()
m=get('Exhibit_Map.csv');assert m.Item.nunique()==50 and all((D/p).is_file() for p in m.Data)
with np.load(D/'Model_inputs/V6_Final_Feature_Matrices.npz',allow_pickle=False) as a:
 for k in a.files:assert a[k].size
print('PASS: frozen results, primary memberships, exhibits and diagnostic counts')

