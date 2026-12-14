from build_tables import *
out=[]
def put(i,heading,frame,notes):
 stem=MAIN/f'Table_{i}'
 old=DATA/f'Previous_Table_{i}.csv'
 if not old.exists():old.write_bytes(stem.with_suffix('.csv').read_bytes())
 frame.to_csv(stem.with_suffix('.csv'),index=False,encoding='utf-8-sig')
 make_docx(stem.with_suffix('.document'),f'Table {i}',heading,notes,[('',frame)])
 out.append(dict(ID=f'Table {i}',Title=heading,Caption=heading+'. '+' '.join(notes)))
h=pd.read_csv(DATA/'Final_12_Model_Performance.csv').set_index('Task').loc[ORDER]
one=[]
for t,r in h.iterrows():
 one.append([DISPLAY[t],int(r.Historical_OOF_N),int(r.Historical_Group_B_N),'F1' if t=='UL94_V0' else 'R²',f'{r.Historical_Fold_Mean:.3f} ± {r.Historical_Fold_SD:.3f}',f'{r.Historical_Pooled_OOF:.4f}',*[f'{x:.2f}' if pd.notna(x) else '–' for x in [r.Historical_MAE,r.Historical_RMSE]],UNITS[t]])
put(1,'Group-held predictive performance across 12 tasks',pd.DataFrame(one,columns=['Target','n','Groups','Score','Fold mean ± SD','Pooled OOF','MAE','RMSE','Unit']),['Groups denote Group-B clusters. The pooled score uses all out-of-fold predictions. SD describes five outer folds. Errors use the stated units.','UL94 uses macro-F1 at 0.50. Accuracy was 0.7879 and Brier score was 0.1539. Five- and ten-bin ECE were 0.0434 and 0.0529. Table S3 reports class-specific results.'])
z=DATA/'Previous_Table_2.csv'
x=pd.read_csv(z if z.exists() else MAIN/'Table_2.csv')
two=[]
for r in x[x.Original_R2.notna()].itertuples():
 a=x[(x.Task==r.Task)&x.PICP_Row.notna()].set_index('Evaluation')
 row=[DISPLAY[r.Task],f'{r.Original_R2:.4f}',f'{r.R2:.4f}']
 for key in ['Same_Outer_Fold_Holdout','Frozen_Literature_Deployment_Transfer']:
  w=a.loc[key];row.extend([f'{w.Covered_N:.0f}/{w.With_Interval_N:.0f}',f'{w.MPIW_Row:.2f}'])
 two.append(row)
put(2,'Matched-record replay and empirical interval performance',pd.DataFrame(two,columns=['Target','Original R²','Masked R²','Internal PICP','Internal MPIW','Literature PICP','Literature MPIW']),['Both R² columns use the same records. Original routes varied in comparator availability. Masked predictions exclude measured baseline inputs.','PICP counts covered cases among those with valid intervals. MPIW is mean width in vol % (LOI), kW/m² (PHRR), MJ/m² (THR), °C (DMA Tg) or MPa (TS).','The nominal 90% intervals describe empirical error. Literature transfer provides no prospective coverage guarantee. See Figures S19 and S20.'])
e=pd.read_csv(DATA/'Six_common_Top10_evidence.csv').sort_values('Rank_3_35')
s=pd.read_csv(DATA/'Six_priorities_stress_records.csv')
assert (s.groupby('Candidate_ID').Stress_Top10.sum()==pd.read_csv(DATA/'Six_priorities_stress_retention.csv').set_index('Candidate_ID').Top10_kept.sort_index()).all()
three=[]
for letter,r in zip('abcdef',e.itertuples()):
 u=s[(s.Candidate_ID==r.Candidate_ID)&(s.Objective_Set=='Primary-3')]
 assert len(u)==24 and u.groupby('Flux_kW_m2').size().eq(12).all()
 three.append([f'({letter}) {r.Candidate_Name}',int(r.Rank_3_35),int(r.Rank_3_50),f'{r.Predicted_LOI_35:.2f}',f'{r.Predicted_PHRR_35:.1f}',f'{r.Predicted_PHRR_50:.1f}',f'{r.Predicted_UL94_V0_35:.3f}',f'{int(u.Stress_Top10.sum())}/24','+' if pd.notna(r.Potential_Epoxy_Reactivity) else '–'])
print(three)
put(3,'Predictions for common top-ten candidates at 3 wt% loading',pd.DataFrame(three,columns=['Candidate','Rank 35','Rank 50','LOI','PHRR 35','PHRR 50','P(V-0)','Kept','Flag']),['35 and 50 denote incident heat flux in kW/m². Predicted LOI is in vol %, PHRR in kW/m² and P(V-0) is calibrated. Labels follow Figures 6 and 7.','Kept counts top-ten appearances in 24 deterministic three-objective stresses (12 per flux). It does not estimate experimental success. + indicates potential epoxy reactivity. A dash means no flag was recorded.','All six have moderate potential synthetic feasibility. None has complete joint applicability support or direct experimental validation for the exact structure.'])
pd.DataFrame(out).to_csv(QC/'Table_Notes.csv',index=False,encoding='utf-8-sig')
