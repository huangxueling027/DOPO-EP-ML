from checks import *
from build_chemistry import render_molecule,plt,WIDTH,Image
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from build_main import LABEL
import sys
blue='#35678d';ink='#182f41';orange='#b36531';red='#ae5149'
plt.rcParams.update({'font.size':9,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9})
def save(fig,n):
 p=O/('03_SI_Figures' if str(n).startswith('S') else '01_Main_Text_Figures')/('Figure_'+str(n))
 if n=='TOC':p=O/'07_TOC_Graphic/TOC_Graphic'
 fig.savefig(p.with_suffix('.pdf'));fig.savefig(p.with_suffix('.png'),dpi=600)
 plt.close(fig)
def title(f,y,t,x=.016):f.text(x,y,t,weight='bold',fontsize=11,color=ink,va='center')
def three():
 f=plt.figure(figsize=(WIDTH,5.52))
 tasks=['LOI','PHRR','THR','Tg','TS_MPa','FS_MPa','UL94_V0']
 i=g('3_Inf');b=g('3_Bas')
 for j,(data,order,pos,t) in enumerate([(i,tasks,[.15,.535,.81,.33],'(a)  Combined minus single-source models'),(b[b.Scenario.str.startswith('Hist')],tasks[:6]+['Char_yield'],[.125,.122,.36,.29],'(b)  Historical match'),(b[b.Scenario.str.startswith('Strict')],tasks[:3],[.625,.122,.35,.29],'(c)  Preknown baseline')]):
  title(f,[.966,.452,.452][j],t,[.018,.018,.54][j])
  ax=f.add_axes(pos);ax.axvline(0,c='#52606a',ls='--',lw=.8)
  for r in data.itertuples():
   alt=not j and r.Arm_A.startswith('Mol')
   y=order.index(r.Task)+(0 if j else .155 if alt else -.155)
   v=r.Delta_R2_B_minus_A if j else r.Delta_Primary
   ax.errorbar(v,y,xerr=[[v-r.Delta_Primary_CI95_Lower],[r.Delta_Primary_CI95_Upper-v]],fmt='s' if alt else 'o',ms=4,c=orange if alt else blue,lw=1.1,capsize=2)
  ax.set_yticks(range(len(order)),[LABEL[k] if k!='UL94_V0' else 'UL94*' for k in order]);ax.set_ylim(len(order)-.5,-.5);ax.xaxis.set_major_locator(MaxNLocator(4));ax.tick_params(axis='y',length=0)
  ax.spines['left'].set_visible(False)
  if j:ax.set_xlabel('Gain in R²')
  else:
   ax.legend([Line2D([],[],marker=m,color=c) for m,c in [('o',blue),('s',orange)]],['vs. conditions only','vs. molecules only'],loc='lower left',bbox_to_anchor=(-.04,1),ncol=2,frameon=False,borderaxespad=.1)
   f.text(.98,.956,'R² or *Macro-F1',ha='right',fontsize=9)
 save(f,3)
def four():
 f=plt.figure(figsize=(WIDTH,8.2))
 title(f,.974,'(a)  Contributions to calibrated V-0 probability')
 h=g('4_UL');p=h.pivot(index='Reference_Record_ID',columns='Feature_Block',values='Value')[h.Feature_Block.unique()]
 v=h.groupby('Reference_Record_ID')[['Reference_Score','Raw_Endpoint_Output']].first()
 assert np.allclose(v.Reference_Score+p.sum(axis=1),v.Raw_Endpoint_Output)
 for j,s in enumerate(['Probe ID','FR + mix','Curing agent','Process','Test','Ref.','Output']):
  x=[.093,.265,.43,.58,.69,.805,.925][j]
  f.text(x,.937,s,ha='center',weight='bold')
  for k,id in enumerate(p.index):
   val=([0]+list(p.loc[id])+list(v.loc[id]))[j]
   f.text(x,.91-k*.026,id if not j else f'{val:+.4f}' if j<5 else f'{val:.4f}',ha='center',fontsize=8.5,color=red if val<0 else blue if val>0 and j<5 else ink)
 title(f,.787,'(b)  Addition across the alkene introduces a second DOPO unit')
 for j,pair in enumerate(['E05','E06']):
  r=edit.query('Pair_ID==@pair').iloc[0];y=.577-j*.218
  for k,side in enumerate('AB'):
   ax=f.add_axes([.018+k*.502,y,.46,.167])
   render_molecule(ax,r['Canonical_SMILES_'+side])
   f.text(.25+k*.50,y+.173,pair+'   '+side+'   '+r['Training_Structure_'+side],ha='center',color=blue,weight='bold')
  f.text(.491,y+.071,'→',ha='center',fontsize=14)
 title(f,.322,'(c)  Predicted response at fixed formulation (B − A)')
 mat=edit.pivot(index='Pair_ID',columns='Task',values='Delta_B_Minus_A')[['LOI','PHRR','THR','UL94_V0','Tg','TS_MPa']]
 scale=mat.mul([1,-1,-1,1,1,1],axis=1)/mat.abs().max()
 ax=f.add_axes([.099,.052,.888,.196])
 cm=LinearSegmentedColormap.from_list('dir',['#e9b2ab','white','#97bed8']);cm.set_bad('#dfdfdf')
 ax.pcolormesh(np.arange(7)-.5,np.arange(8)-.5,scale,cmap=cm,vmin=-1,vmax=1)
 ax.invert_yaxis()
 ax.set_xticks(range(6),['LOI\nvol %','PHRR\nkW/m²','THR\nMJ/m²','V-0\nprobability','DMA Tg\n°C','TS\nMPa']);ax.xaxis.tick_top();ax.set_yticks(range(7),mat.index);ax.tick_params(length=0)
 for s in ax.spines.values():s.set_visible(False)
 for (i,j),x in np.ndenumerate(mat.values):
  ax.text(j,i,'NA' if np.isnan(x) else f'{x:+.4f}' if j==3 else f'{x:+.2f}',ha='center',va='center')
 f.text(.5,.016,'Blue: toward objective     Red: away from objective     Gray: unavailable     Scale per column',ha='center',fontsize=8.5)
 save(f,4)
def six():
 f=plt.figure(figsize=(WIDTH,6.75))
 cm=LinearSegmentedColormap.from_list('v',['#dadde2','#729fc1','#16476f']);norm=Normalize(0,1)
 for j,flux in enumerate([35,50]):
  a=f.add_axes([.139,.605-.421*j,.58,.302]);v=rank.query('Flux_kW_m2==@flux')
  a.scatter(v.PHRR,v.LOI,c=v.UL94_V0,cmap=cm,norm=norm,s=13,linewidths=0)
  h=v[v.Pareto_Layer==1]
  a.scatter(h.PHRR,h.LOI,s=39,facecolors='none',edgecolors=ink,lw=.8)
  h=v.set_index('Structure_ID').loc[reg.Structure_ID]
  a.scatter(h.PHRR,h.LOI,c=h.UL94_V0,s=42,marker='D',cmap=cm,norm=norm,edgecolors='#141414',lw=.8)
  z=a.inset_axes([1.05,.20,.417,.61])
  z.set(xlim=(698+60*j,846+60*j),ylim=(31.34,32.29),xticks=[],yticks=[])
  z.set_title("Common six",fontsize=9)
  a.xaxis.set_major_locator(MaxNLocator(4))
  for sp in z.spines.values():sp.set_visible(True);sp.set_color('#8199a9')
  z.scatter(h.PHRR,h.LOI,c=h.UL94_V0,s=26,marker='D',cmap=cm,norm=norm,edgecolors=ink,lw=.6)
  for i,(r,(x,y)) in enumerate(zip(h.itertuples(),[(730,32.12),(772,32.13),(714,31.72),(746,31.45),(812,31.52),(819,32.12)])):
   z.annotate('('+chr(97+i)+')',(r.PHRR,r.LOI),xytext=(x+60*j,y),arrowprops=dict(arrowstyle='-',lw=.65,color=ink,shrinkB=4),ha='center',va='center',weight='bold',bbox=dict(fc='white',ec='none',pad=.3))
  a.set(xlim=(630,1510),ylim=(27.82,33.62),ylabel='Predicted LOI (vol %)',xlabel='Predicted PHRR (kW/m²)')
  title(f,.932-.421*j,f'({["I","II"][j]})   {flux} kW/m²',.132)
  f.text(.956,.925-.421*j,f'First layer: {sum(v.Pareto_Layer==1)} of 248',ha='right')
 f.legend([Line2D([],[],marker=m,mfc='none',mec=ink,ls='none') for m in ['o','D']],['First Pareto layer','Common top ten (a–f)'],loc='upper center',ncol=2,frameon=False)
 cb=f.colorbar(plt.cm.ScalarMappable(norm,cm),cax=f.add_axes([.145,.085,.81,.017]),orientation='horizontal',label='Predicted UL94 V-0 probability')
 cb.solids.set_rasterized(False)
 save(f,6)
if __name__=='__main__':
 for n in sys.argv[1:]:{'3':three,'4':four,'6':six}[n]()
