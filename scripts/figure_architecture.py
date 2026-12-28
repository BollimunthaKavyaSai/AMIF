"""Figure 1 of the manuscript: architecture diagram."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from amifx.config import FIGURES
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"Times New Roman","mathtext.fontset":"stix","font.size":9})
f,a=plt.subplots(figsize=(8.4,6.3)); a.set_xlim(0,100); a.set_ylim(0,75); a.axis("off")
def box(x,y,w,h,t,fc,ec,ls="-",fs=9):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=.9",fc=fc,ec=ec,lw=1.1,ls=ls))
    if t: a.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,linespacing=1.25)
def arr(p,q,c="#333",lw=1.3,ls="-"): a.annotate("",q,p,arrowprops=dict(arrowstyle="-|>",color=c,lw=lw,ls=ls,shrinkA=0,shrinkB=0))
def head(x,t): a.text(x,73,t,ha="center",fontsize=10,fontweight="bold")
head(9.5,"Evidence views (≤ t)"); head(38,"Specialist agents"); head(64.5,"Planner"); head(88,"Decision and feedback")
V=["tx\ntransaction behaviour","nb\ncounterparty\naggregates","tp\ntemporal context","ac\nactor history","gs\ngraph structure"]
for i,t in enumerate(V): box(0.5,63.5-i*8.3,18,6.6,t,"#e8f1fc","#257de0")
G="#00886d"; O="#b87a00"
a.add_patch(FancyBboxPatch((25,50),26,20.6,boxstyle="round,pad=0,rounding_size=1",fc="none",ec=G,lw=1,ls="--")); a.text(26.2,67.7,"Tier 1",fontsize=9,style="italic")
for i,t in enumerate(["FullProfile (tx, nb)","Transaction (tx)","Temporal (tp)"]): box(26.5,61.7-i*5.3,23,4.4,t,"#e3f7f2",G)
a.add_patch(FancyBboxPatch((25,15.6),26,32.4,boxstyle="round,pad=0,rounding_size=1",fc="none",ec=O,lw=1,ls="--")); a.text(26.2,45.1,"Tier 2",fontsize=9,style="italic")
Y=[(40.9,3.4,"Neighbourhood (nb)"),(36.9,3.4,"Actor (ac)"),(31.5,4.8,"Graph (tx, gs)\ntwo-hop propagation"),(27.5,3.4,"Anomaly (tx)"),(22.1,4.8,"NeighbourRisk (tx)\ncounterparty risk"),(16.7,4.8,"CollectiveRisk (all views)\ncounterparty risk")]
for y,h,t in Y: box(26.5,y,23,h,t,"#fff4dd",O)
arr((19,51),(24.6,58)); arr((19,44),(24.6,35))
box(55.2,38,18.6,24,"","#eeeafc","#6a4ce2"); a.text(64.5,58,"Stacked planner",ha="center",fontweight="bold",fontsize=10)
a.text(64.5,52.3,r"$R=\sigma(b+\sum_j\beta_j\ell_j),\ \beta_j\geq 0$",ha="center",va="center",fontsize=8.4)
a.text(64.5,44,"non-negative logistic\nstacking, fitted on\nout-of-sample risks,\nrecent steps weighted\nmore",ha="center",va="center",linespacing=1.3,fontsize=8.6)
arr((51.4,60),(54.9,55)); arr((51.4,32),(54.9,44))
box(77.5,57,20,12,"Decision  $R\\geq\\theta_t$\nhistory-tuned threshold\nalerts ranked by risk","white","#444")
box(77.5,42.5,20,11,"Explanation\n$\\phi_j=\\beta_j(\\ell_j-E_H[\\ell_j])$\nplanner-level Shapley","white","#444")
R="#c9501a"
box(77.5,24,20,14,"Analyst feedback\nbudget $b$ + random audit\ndelay $d$\nerrors $\\varepsilon_{FN},\\varepsilon_{FP}$","#fdebe3",R)
arr((74.1,55),(77.2,62)); arr((74.1,47),(77.2,47.6))
a.plot([97.8,99.6,99.6],[63,63,31],color="#333",lw=1.3); arr((99.6,31),(97.9,31))
a.plot([87.5,87.5,22,22],[23.7,4,4,29],color=R,lw=1.4); arr((22,29),(24.6,29),R); arr((68,4),(68,37.6),R)
a.text(45,1.3,"recorded labels usable from step t + 1 + d: refit agents, planner, threshold",ha="center",fontsize=9,color="#9a3a10")
box(70.5,9,15,10.5,"Optional: CVCL\npseudo-labels,\nnoise filter,\ncommittee review","#f4f4f4","#666",ls="--",fs=8.4)
arr((78,8.8),(78,4.4),"#666",1.1,"--")
f.savefig(FIGURES/"fig1.png",dpi=300,bbox_inches="tight",pad_inches=.04)
