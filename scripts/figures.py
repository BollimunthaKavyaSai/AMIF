"""Figures 2-4 of the manuscript, drawn from stored predictions and planner coefficients."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from amifx.evaluate import group_arrays; from amifx import stats as st
from amifx.config import FIGURES, TABLES
O=str(FIGURES)+"/"; T=str(TABLES)+"/"
plt.rcParams.update({"font.family":"Times New Roman","mathtext.fontset":"stix","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#888","axes.linewidth":.7,"xtick.color":"#444","ytick.color":"#444"})
M={"AMIF-X":("#257de0","-","o"),"LightGBM-Collective":("#f47230","--","s"),"Stacking":("#00b894","-.","^"),"LightGBM-AllViews":("#f2a600",":","D"),"LightGBM":("#ee7fac",(0,(5,1,1,1,1,1)),"v")}
fig,ax=plt.subplots(1,2,figsize=(7.2,3.1),sharey=True)
for a,sc,t in zip(ax,("oracle","realistic"),("(a) Oracle feedback","(b) Realistic feedback")):
    for g,(c,l,_) in M.items():
        y,S,D,s=group_arrays("amlsim10k","main",sc,g,seeds=[0]); p,r,_=precision_recall_curve(y,S[0])
        a.plot(r,p,color=c,ls=l,lw=2,label=f"{g} ({st.metrics(y,S[0],.5)['PR-AUC']:.1f})")
    a.set_title(t,fontsize=10,loc="left"); a.set_xlabel("Recall"); a.grid(color="#e8e8e8",lw=.6); a.set_xlim(.6,1.005); a.set_ylim(0,1.03); a.legend(fontsize=8,frameon=False,loc="lower left",title="PR-AUC (%)",title_fontsize=8)
ax[0].set_ylabel("Precision"); fig.tight_layout(); fig.savefig(O+"fig2.png",dpi=300); plt.close()
fig,ax=plt.subplots(2,1,figsize=(7.2,5.2),sharex=True)
for a,sc,t in zip(ax,("oracle","realistic"),("(a) Oracle feedback","(b) Realistic feedback")):
    a.axvspan(42.5,49.4,color="#f0f0f0",zorder=0)
    for g,(c,l,m) in M.items():
        y,S,D,s=group_arrays("elliptic","main",sc,g); u=np.unique(s)
        f=np.mean([[100*st._prf(y[s==k],d[s==k])[2] for k in u] for d in D],0)
        a.plot(u,f,color=c,ls=l,lw=2,marker=m,ms=5,mec="white",mew=.6,label=g)
    a.set_title(t,fontsize=10,loc="left"); a.set_ylabel("Illicit-class F1 (%)"); a.grid(color="#e8e8e8",lw=.6); a.set_ylim(-3,103); a.set_xlim(35.6,49.4)
    a.text(49.3,96,"after dark-market shutdown",ha="right",fontsize=9,color="#555")
ax[1].set_xlabel("Test time step"); ax[1].set_xticks(range(36,50))
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,ncol=5,fontsize=8.5,frameon=False,loc="lower center"); fig.tight_layout(rect=(0,.045,1,1)); fig.savefig(O+"fig4.png",dpi=300); plt.close()
C={"NeighbourRisk":("#257de0","-","o"),"Graph":("#f47230","--","s"),"FullProfile":("#00b894","-.","^"),"CollectiveRisk":("#f2a600",":","D")}
fig,ax=plt.subplots(1,2,figsize=(7.2,3.2),sharey=True)
for a,ds,t,x0 in zip(ax,("elliptic","amlsim10k"),("(a) Elliptic++","(b) AMLSim-10K"),(36,11)):
    W=pd.read_csv(T+f"{ds}_planner_weights.csv",index_col=0); a.axhline(0,color="#777",lw=.7)
    for i,g in enumerate(("Transaction","Neighbourhood","Temporal","Actor","Anomaly")): a.plot(W.index,W[g],color="#b0b0b0",lw=1.2,label="Transaction, Neighbourhood,\nTemporal, Actor, Anomaly" if i==0 else None)
    for g,(c,l,m) in C.items(): a.plot(W.index,W[g],color=c,ls=l,lw=2,marker=m,ms=4.5,mec="white",mew=.5,label=g)
    a.axvline(x0-.5,color="#999",lw=.8,ls=(0,(2,2))); a.text(x0-.3,.66,"test period",fontsize=8,color="#555")
    a.set_title(t,fontsize=10,loc="left"); a.set_xlabel("Refit step"); a.grid(color="#e8e8e8",lw=.6); a.set_ylim(-.02,.72); a.xaxis.get_major_locator().set_params(integer=True)
ax[0].set_ylabel("Planner coefficient (raw log-odds scale)")
h,l=ax[0].get_legend_handles_labels(); fig.legend(h[1:]+h[:1],l[1:]+l[:1],ncol=5,fontsize=8.5,frameon=False,loc="lower center"); fig.tight_layout(rect=(0,.09,1,1)); fig.savefig(O+"fig3.png",dpi=300)
