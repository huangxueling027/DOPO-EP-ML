from optimize import *
from build_si import CORE,TASK,UNIT,NO
def si(p):return pd.read_csv(next((D/'SI').glob('Figure_S'+p+'*')))
def line(f,y):f.add_artist(plt.Line2D([.02,.98],[y,y],transform=f.transFigure,c='#b8c9d3',lw=.65))
def s1():
 f=plt.figure(figsize=(WIDTH,3.58))
 items=[('Search','Published DOPO-derived flame retardants in epoxy resins'),('Screen','Remove duplicates and screen titles and abstracts'),('Check eligibility','Review full text and Supporting Information'),('Exclude','Non-epoxy systems, non-DOPO additives or non-extractable data'),('Extract','130 sources  →  599 standardized experimental records'),('Original inventory','138 main structures and 117 scaffold categories')]
 for i,(a,b) in enumerate(items):
  y=.923-i*.143
  f.text(.022,y,f'{i+1:02}',color=blue,weight='bold',fontsize=11);f.text(.09,y,a,color=ink,weight='bold')
  f.text(.327,y,b,fontsize=8.6)
  line(f,y-.054)
 f.text(.022,.049,'Initial search and intermediate exclusion counts were not reported.',color=ink)
 pd.DataFrame(items,columns=['Stage','Description']).to_csv(D/'SI/S1_Workflow.csv',index=False)
 save(f,'S1')
def s2():
 f=plt.figure(figsize=(WIDTH,7.86))
 for i,(t,gp) in enumerate(si('2_Targ').groupby('Task',sort=False)):
  a=f.add_axes([.09+.32*(i%3),.813-.196*(i//3),.241,.137])
  if t=='UL94_V0':a.bar(['Non-V-0','V-0'],[sum(gp.Target==0),sum(gp.Target==1)],color=blue)
  else:
   a.hist(gp.Target,bins=15,color=blue);a.set_xlabel(UNIT[t],labelpad=0);a.xaxis.set_major_locator(MaxNLocator(3))
  a.yaxis.set_major_locator(MaxNLocator(3,integer=True))
  a.set_title(f'({chr(97+i)}) {TASK[t]}   n={len(gp)}',loc='left',weight='bold',fontsize=9.5)
  a.tick_params(pad=1)
 f.text(.014,.988,'Record counts by target bin',color=blue,va='top')
 x=si('2_Comp').set_index('Raw_Field')
 line(f,.156)
 title(f,.133,'Missing fields across 599 records')
 for i,(field,name) in enumerate(zip(['SMILES_co','SMILES_Curing_Agent','Cure_Temp_Max','Cone_Thickness_mm','LOI_Thickness_mm','UL94_Thickness_mm'],['Co-FR structure','Curing agent structure','Cure temperature','Cone thickness','LOI thickness','UL94 thickness'])):
  r=x.loc[field];y=.095-.034*(i%3);left=.024+.5*(i//3)
  f.text(left,y,name);f.text(left+.43,y,f'{1-r.Nonmissing/r.Total_Records:.1%}',ha='right',color=blue)
 save(f,'S2')
def s8():
 f=plt.figure(figsize=(WIDTH,4.68))
 a=f.add_axes([.38,.605,.59,.298])
 t=g('4_UL')
 title(f,.96,'(a)  Four UL94 probe formulations')
 for j,(key,x) in enumerate(t.groupby('Reference_Record_ID')):
  a.scatter(x.Value,np.arange(4)+(j-1.5)*.13,c=[blue,orange,ink,'#568579'][j],marker='os^D'[j],s=19,label=key[-4:])
 a.set_yticks(range(4),['FR structure and recipe','Curing agent','Process and preparation','Test conditions']);a.axvline(0,ls='--',lw=.7,c=ink);a.set_xlabel('Shapley contribution to P(V-0)')
 a.legend(ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(.28,-.36),columnspacing=1,handletextpad=.1)
 title(f,.371,'(b)  PHRR reconstruction for DOPO_EP_0004')
 r=g('4_PHRR_Component')
 assert np.isclose(r.Value[:3].sum(),r.Value.iloc[3])
 for j,row in enumerate(r.itertuples()):
  y=.282-j*.065;f.text(.08,y,row.Term);f.text(.77,y,f'{row.Value:+.4f} kW/m²',ha='right',weight='bold' if j==3 else 'normal',color=ink)
 line(f,.183-.063)
 save(f,'S8')
def s11():
 f=plt.figure(figsize=(WIDTH,4.05));a=f.add_axes([.32,.555,.64,.322])
 x=si('11_Source')
 a.barh(range(4),x.Screened,color=blue,label='Screened');a.barh(range(4),x.Excluded,left=x.Screened,color='#dce2e6',hatch='//',edgecolor='#88949c',label='Excluded')
 a.set_yticks(range(4),['Legacy designs','PubChem','Literature','New V6 designs']);a.set_xlabel('Unique structures');a.legend(frameon=False)
 title(f,.951,'(a)  Registration and screening by source')
 title(f,.36,'(b)  Evidence available at each stage')
 for j,(k,m) in enumerate([('M09','463 registered, 248 screened, 215 excluded.'),('M09','Complete same-route interval support: 0/248.'),('M11','Five regressions have empirical width and coverage estimates.'),('Joint gate','0/248 fully supported. Candidate coverage remains unverified.')]):
  f.text(.03,.274-.074*j,k,color=blue,weight='bold');f.text(.208,.274-.074*j,m)
 save(f,'S11')
def s13():
 f=plt.figure(figsize=(WIDTH,7.85))
 points=si('13_All');metrics=si('13_Bias')
 for i,t in enumerate(['LOI','PHRR','THR','Tg','TS_MPa']):
  q=points.query('Task==@t and Scenario==@NO and Role=="Modified"')
  r=metrics.query('Task==@t and Scenario==@NO and Scope=="Modified"').iloc[0]
  y=.833-.182*i
  for j,field in enumerate(['Observed','BA_Pair_Mean']):
   a=f.add_axes([.145+.438*j,y,.38,.125]);a.scatter(q[field],q.Residual_Prediction_Minus_Observed,color=blue,s=14)
   a.axhline(0,ls=':',color=ink,lw=.8)
   if j:
    for val,ls in [(r.BA_Bias,'-'),(r.BA_Lower_Agreement,'--'),(r.BA_Upper_Agreement,'--')]:
     if np.isfinite(val):a.axhline(val,ls=ls,color=orange,lw=.95)
   else:a.set_ylabel(TASK[t]+'\n'+UNIT[t],labelpad=2)
   a.xaxis.set_major_locator(MaxNLocator(4));a.yaxis.set_major_locator(MaxNLocator(3));a.tick_params(pad=1)
   if not i:a.set_title(['Residual vs. observed','Bland–Altman'][j],fontsize=11,weight='bold')
   if i==4:a.set_xlabel(['Observed value','Pair mean'][j])
  f.text(.147,y-(.078 if i==4 else .047),f'Bias {r.BA_Bias:.2f}     MAE {r.MAE:.2f}     RMSE {r.RMSE:.2f}     Spearman ρ {r.Spearman:.3f}',fontsize=8.5)
 save(f,'S13')
if __name__=='__main__':
 for j in sys.argv[1:]:globals()['s'+j]()
