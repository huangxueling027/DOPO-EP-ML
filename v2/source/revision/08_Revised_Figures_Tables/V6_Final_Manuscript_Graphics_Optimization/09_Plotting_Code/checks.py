from prepare import *
import pandas as pd,numpy as np,json
from rdkit import Chem
def g(p):return pd.read_csv(next((D/'Main').glob('Figure_'+p+'*')))
reg=pd.read_csv(D/'Figure_7.csv')
ev=pd.read_csv(D/'Tables/Six_common_Top10_evidence.csv').set_index('Candidate_ID').loc[reg.Candidate_ID].reset_index()
stress=pd.read_csv(D/'Tables/Six_priorities_stress_records.csv')
edit=g('4_All')
rank=g('6_F')
if __name__=='__main__':
 res=R/'revision/05_Revision_Experiments/results'
 add=[next(res.glob('*/'+p)) for p in ['F03_AD_Predeclared_Rules.json','F04_F05_Interpretation_And_Edit_Notes.md','LB08_Additional_Statistical_Evidence/LB08_Methods.md']]
 for x in add:print(x.read_text(encoding='utf-8-sig')[:160])
 pd.DataFrame([dict(Path=x.relative_to(R).as_posix(),SHA256=sha(x)) for x in add]).to_csv(Q/'Methods.csv',index=False)
 assert reg.Candidate_ID.tolist()==['CAND_R2_'+s for s in '067 261 086 059 045 263'.split()]
 assert reg.Candidate_Name.tolist()=='PBD-NH-methyl TDCA-DOPO-3-hydroxy TDCA-DOPO-2-phenyl PBD-nitrile-to-amide PBD-hydroxy TDCA-DOPO-3-carboxamide'.split()
 for k in ['Candidate_Name','Canonical_SMILES','Structure_ID','Rank_3_35','Rank_3_50']:assert reg[k].equals(ev[k])
 t=pd.read_csv(O/'02_Main_Text_Tables/Table_3.csv')
 s=pd.read_csv(D/'Tables/Six_common_Top10_frozen_scores_both_fluxes.csv')
 for flux,n in [(35,21),(50,19)]:
  v=rank.query('Flux_kW_m2==@flux')
  assert len(v)==v.Structure_ID.nunique()==248 and sum(v.Pareto_Layer==1)==n
  for z in (v,t,s):
   a=z.query('Flux_kW_m2==@flux').set_index('Structure_ID').loc[reg.Structure_ID]
   assert np.array_equal(a.Competition_Rank,reg['Rank_3_'+str(flux)])
   for k in ['LOI','PHRR','UL94_V0']:assert np.allclose(a[k],ev['Predicted_'+k+'_'+str(flux)])
 assert stress.groupby('Objective_Set').size().tolist()==[144,168,192]
 assert g('1_Out').Frozen_Material_Role.value_counts(dropna=False).tolist()==[1626,562,34]
 for p,n,m in [('2_UL94_Int',580,[242,83,40,215]),('5_UL94_Met',37,[14,6,7,10])]:
  r=g(p).iloc[0];assert r.N==n and list(r[['TN','FP','FN','TP']])==m
 assert len(edit)==42 and edit.Delta_B_Minus_A.isna().sum()==3
 assert np.allclose(edit.Prediction_B-edit.Prediction_A,edit.Delta_B_Minus_A,equal_nan=True)
 for pair,names in [('E05',['PCANT','PPCANT']),('E06',['PABCA','PPABCA'])]:
  for r in edit.query('Pair_ID==@pair').itertuples():
   assert [r.Training_Structure_A,r.Training_Structure_B]==names
   for j,k in enumerate('AB',1):
    mol=Chem.MolFromSmiles(getattr(r,'Canonical_SMILES_'+k))
    assert len(mol.GetSubstructMatches(Chem.MolFromSmarts('P1(=O)Oc2ccccc2-c2ccccc21')))==j
    block=getattr(r,'Chemistry_'+k+'_JSON')
    if pd.notna(block):assert json.loads(block)['DOPO_Core_Count']==j
 print(ev[['Parent_IDs','Potential_Epoxy_Reactivity']]);print(rank.max(numeric_only=True))
 checkpoint('A','Independent input checks passed. See checks.py, Methods.csv and Before.csv.')

