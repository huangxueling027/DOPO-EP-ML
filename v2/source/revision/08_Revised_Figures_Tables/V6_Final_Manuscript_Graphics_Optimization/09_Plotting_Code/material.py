from supplement import *
from matplotlib.patches import FancyArrowPatch
u=pd.read_csv(D/'Figure_S29.csv')
parent=u.iloc[0].Parent_Canonical_SMILES
prod=u.iloc[0].Canonical_SMILES
assert (rank.Structure_ID==u.iloc[0].Result_Structure_ID).sum()==2
def arrow(f,a,b,dash=False):
 f.add_artist(FancyArrowPatch(a,b,transform=f.transFigure,arrowstyle='-|>',mutation_scale=10,linewidth=1,color=blue,linestyle='--' if dash else '-'))
def s15():
 f=plt.figure(figsize=(WIDTH,6.2))
 steps=[('Curate DOPO/epoxy formulations','130 studies   ·   599 records   ·   121 Group-B clusters'),('Encode molecules and recipes','FR and curing structures, loading, elements and test conditions'),('Model 12 endpoints','Burning, thermal and mechanical properties and four changes'),('Evaluate and interpret','Held groups, 11 literature sources and local probe responses'),('Trace structural changes','D-AZ parent and the P–S design V6M09A-0010'),('Screen at two heat fluxes','463 registered   →   248 screened at 35 and 50 kW/m²'),('Prioritize for experimental work','Six common top-ten structures. Check synthetic feasibility.')]
 for i,(k,m) in enumerate(steps):
  y=.94-.112*i-(.177 if i>4 else 0)
  f.text(.031,y,str(i+1).zfill(2),color=blue,fontsize=12,weight='bold')
  f.text(.126,y,k,weight='bold',fontsize=11)
  f.text(.126,y-.044,m,fontsize=9.2)
  if i<6:arrow(f,(.047,y-.012),(.047,y-.073-(.177 if i==4 else 0)))
 for j,s in enumerate([parent,prod]):render_molecule(f.add_axes([.13+j*.446,.271,.32,.151]),s)
 arrow(f,(.465,.345),(.55,.345),True)
 save(f,'S15')
def toc():
 f=plt.figure(figsize=(3.25,1.75))
 for i,(k,m) in enumerate([('DOPO / epoxy','599 records\n130 studies'),('Modeling','12 property\ntasks'),('Pareto screen','248 designs\nexploratory')]):
  x=.172+.329*i
  f.text(x,.864,k,fontsize=8,weight='bold',ha='center',color=blue)
  f.text(x,.185,m,ha='center',va='center',fontsize=7.7,linespacing=1.22)
 for j,s in enumerate([parent,prod]):
  ax=f.add_axes([.008+j*.657,.368,.327,.4]);render_molecule(ax,s,6.2)
  for l in ax.lines:l.set_linewidth(.48)
 for j,m in enumerate(['Structure','Recipe','Properties']):
  f.text(.5,.717-j*.15,m,ha='center',va='center',fontsize=7,color=ink)
  if j<2:f.text(.5,.642-j*.15,'+' if not j else '↓',ha='center',va='center',fontsize=7)
 arrow(f,(.321,.566),(.38,.566));arrow(f,(.615,.566),(.676,.566))
 save(f,'TOC')
 p=O/'07_TOC_Graphic/TOC_Graphic.png'
 with Image.open(p) as im:
  assert im.size==(1950,1050)
  im.convert('RGB').save(p.with_suffix('.tif'),compression='raw',dpi=(600,600))
 pd.DataFrame([['D-AZ',parent],['V6M09A-0010',prod]],columns=['Example','Canonical_SMILES']).to_csv(D/'TOC_Structure_Key.csv',index=False)
def s28():
 f=plt.figure(figsize=(WIDTH,8.2))
 rows=pd.read_csv(D/'Figure_S28.csv').drop_duplicates('Candidate_ID')
 sources=['O=Cc1ccc(C=O)cc1','O=Cc1ccc(C=O)cc1','Sc1nccs1']
 names=['Terephthalaldehyde','Terephthalaldehyde','Thiazole-2-thiol']
 steps=['Aminoaryl ether arms + DOPO\nImine formation and P–C addition\nDifferentiate arms for N-methylation','DOPO addition to both aldehydes\nDifferentiate the diol sites\nSequential O-phosphorylation','Activated DOPO P(V) derivative\nProposed substitution via sulfur\nCheck P–S versus P–N selectivity']
 for i,r in enumerate(rows.itertuples()):
  y=.96-i*.322
  title(f,y,'('+chr(97+i)+')  '+r.Candidate_ID+'    /    Proposed route')
  sm=Chem.MolToSmiles(Chem.MolFromSmiles(sources[i]))
  render_molecule(f.add_axes([.048,y-.144,.275,.114]),sm)
  f.text(.185,y-.17,names[i],ha='center',weight='bold')
  f.text(.185,y-.201,steps[i],ha='center',va='top',fontsize=8.1,linespacing=1.38)
  arrow(f,(.346,y-.151),(.421,y-.151),True)
  render_molecule(f.add_axes([.435,y-.29,.54,.275]),r.Canonical_SMILES)
  if i<2:line(f,y-.302)
 f.text(.5,.012,'Illustrative inputs only. Precursor availability, selectivity and synthesis remain unverified.',ha='center',fontsize=8.5)
 save(f,'S28')
 pd.DataFrame(dict(Target=rows.Candidate_ID,Named_input=names,Illustrative_SMILES=sources,Source=rows.Identifiable_Potential_Inputs)).to_csv(D/'S28_Precursors.csv',index=False)
 for ext in ['pdf','png']:shutil.copyfile(O/f'03_SI_Figures/Figure_S28.{ext}',O/f'06_Proposed_Synthetic_Routes/Proposed_Routes.{ext}')
def s29():
 f=plt.figure(figsize=(WIDTH,5.65))
 for i,(s,name,note) in enumerate(zip([parent,*u.Canonical_SMILES],['D-AZ parent',*u.Candidate_ID],['Reference structure','P–NH to P–S','Methyl at aromatic C','Fluoro at aromatic C'])):
  x=.017+.5*(i%2);y=.936-.451*(i//2)
  title(f,y,'('+chr(97+i)+')  '+name,x)
  f.text(x,y-.051,note,color=blue)
  render_molecule(f.add_axes([x,y-.408,.454,.322]),s,9)
 f.text(.5,.022,'Design lineage only. No direct synthetic transformation is implied.',ha='center')
 save(f,'S29')
 for ext in ['pdf','png']:shutil.copyfile(O/f'03_SI_Figures/Figure_S29.{ext}',O/f'05_Chemical_Structures/Representative_Design_Edits.{ext}')
if __name__=='__main__':
 for j in sys.argv[1:]:globals()[j]()
