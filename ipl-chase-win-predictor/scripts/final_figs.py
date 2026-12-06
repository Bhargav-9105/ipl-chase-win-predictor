import json,sys,warnings; warnings.filterwarnings("ignore")
import nbformat,numpy as np
nb=nbformat.read("IPL_Advanced_Model.ipynb",4); ns={}
import matplotlib; matplotlib.use("Agg")
def skip(s): return ("sets={" in s) or ("cand={" in s) or ("display(" in s and "res=" not in s and "abl" in s)
for i,c in enumerate(nb.cells):
    if c.cell_type!="code": continue
    s=c.source
    if "cand={" in s: exec("FE = BASE+VEN+TEAM+TOSS+MOM",ns); continue
    if "sets={" in s: continue
    if "Future test" in s or "def prob(df)" in s or "from mpl_toolkits" in s or "sp=ens.spread" in s or "NAMES=" in s: continue
    s=s.replace("display(","print(")
    exec(compile(s,f"cell{i}","exec"),ns)
    if "ens = Ensemble" in s: break
print("trained; acc",ns["res"]["Advanced NN: 5-network ensemble (final)"])
import pickle
ens=ns["ens"]; te=ns["te"]; FE=ns["FE"]; s=ns["s"]
pickle.dump({"models":[ (m.W,m.b) for m in ens.models],"s":(s.m,s.s),"FE":FE},open("../ens_final.pkl","wb"))

# ---------------- figures for the final-model deck ----------------
import matplotlib.pyplot as plt, json
from sklearn.metrics import log_loss, recall_score, precision_score, f1_score, accuracy_score
TEAL,TEAL2,ORG,INK,SUB,GRID="#0b9a85","#2bc3a6","#e8631f","#12202c","#5d6e7e","#e2e8ee"
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":GRID,"xtick.color":SUB,"ytick.color":SUB,"axes.labelcolor":SUB,"figure.dpi":110})
ens,s,FE,te,trn,val,Xt,yt,Xa,ya,Xv,yv=[ns[k] for k in ["ens","s","FE","te","trn","val","Xt","yt","Xa","ya","Xv","yv"]]
O="/home/claude/work/v2/figs_final/"; import os; os.makedirs(O,exist_ok=True); N={}
# loss
m0=ens.models[0]; f,ax=plt.subplots(figsize=(7.2,3.8)); e=np.arange(1,len(m0.history)+1)
ax.plot(e,m0.history,color=TEAL,lw=2.6,label="Training error"); 
if m0.val_history: ax.plot(np.arange(1,len(m0.val_history)+1),m0.val_history,color=ORG,lw=2.6,label="Validation error (unseen matches)")
ax.set_xlabel("Training round (epoch)"); ax.set_ylabel("Error (cross-entropy)"); ax.grid(axis="y",color=GRID); ax.legend(frameon=False)
f.savefig(O+"fig_loss.png",dpi=200,bbox_inches="tight"); plt.close(f); N["loss_first"]=m0.history[0]; N["loss_last"]=m0.history[-1]; N["epochs"]=len(m0.history)
# permutation importance
NAMES={"runs_left":"Runs left","balls_left":"Balls left","wickets_left":"Wickets left","crr":"Current run rate","rrr":"Required run rate","target":"Target","target_minus_par":"Target vs venue par","elo_diff":"Team strength gap","toss_chase":"Chasing team won toss","runs18":"Runs, last 3 overs","wkts18":"Wickets, last 3 overs","mom_rate":"Momentum rate","mom_gap":"Momentum vs required"}
base=log_loss(yt,np.clip(ens._raw(Xt),1e-6,1-1e-6)); rs=np.random.default_rng(0); imp={}
for j,c in enumerate(FE):
    v=[]
    for _ in range(5):
        X2=Xt.copy(); X2[:,j]=rs.permutation(X2[:,j]); v.append(log_loss(yt,np.clip(ens._raw(X2),1e-6,1-1e-6))-base)
    imp[c]=float(np.mean(v))
items=sorted(imp.items(),key=lambda t:t[1]); N["importance"]=dict(items)
f,ax=plt.subplots(figsize=(7.6,4.8)); ax.barh([NAMES[k] for k,_ in items],[v for _,v in items],color=[TEAL2 if v>0.02 else "#b7d9d2" for _,v in items],height=.62)
for i,(k,v) in enumerate(items): ax.text(v+.004,i,f"+{v:.3f}",va="center",fontsize=9,color=INK)
ax.set_xlabel("Error added when this input is scrambled (higher = more important)"); ax.grid(axis="x",color=GRID); ax.set_axisbelow(True)
f.savefig(O+"fig_importance.png",dpi=200,bbox_inches="tight"); plt.close(f)
# calibration
p=ens._raw(Xt); bins=np.clip((p*10).astype(int),0,9); xs=[];ys=[];ns_=[]
for b in range(10):
    mk=bins==b
    if mk.any(): xs.append(p[mk].mean()); ys.append(yt[mk].mean()); ns_.append(mk.sum())
f,ax=plt.subplots(figsize=(5.4,5.2)); ax.plot([0,1],[0,1],color="#9fb0bf",ls="--",lw=1.5,label="Perfectly honest")
ax.scatter(xs,ys,s=np.array(ns_)/np.max(ns_)*500+40,color=TEAL2,edgecolor="white",linewidth=2,zorder=3); ax.plot(xs,ys,color=TEAL,lw=2)
ax.set_xlabel("What the model said (win chance)"); ax.set_ylabel("What actually happened (share won)"); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.grid(color=GRID); ax.legend(frameon=False,loc="upper left")
f.savefig(O+"fig_calib.png",dpi=200,bbox_inches="tight"); plt.close(f)
# SMOTE on comeback subset
from imblearn.over_sampling import SMOTE
def comeback(df): return ((df.rrr>=11)&(df.balls_left<=60)).values
ctr=comeback(trn); cte=comeback(te); N["comeback_train_rows"]=int(ctr.sum()); N["comeback_test_rows"]=int(cte.sum()); N["comeback_test_wins"]=int(yt[cte].sum()); N["comeback_train_wins"]=int(ya[ctr].sum())
Xc,yc=Xa[ctr],ya[ctr]; Xs,ys=SMOTE(random_state=0,k_neighbors=5).fit_resample(Xc,yc); new=Xs[len(Xc):]; N["synthetic"]=int(len(new))
Xa2=np.vstack([Xa,new]); ya2=np.concatenate([ya,np.ones(len(new))])
ens2=ns["Ensemble"](5,hidden=(32,),lr=0.01,l2=1e-4).fit(Xa2,ya2,Xv,yv); ens2.T=1.0
def sub(pp): pr=(pp[cte]>=.5).astype(int); return dict(recall=recall_score(yt[cte],pr),precision=precision_score(yt[cte],pr,zero_division=0),f1=f1_score(yt[cte],pr,zero_division=0),acc=accuracy_score(yt[cte],pr),caught=int(((pr==1)&(yt[cte]==1)).sum()))
N["smote_before"]=sub(ens._raw(Xt)); N["smote_after"]=sub(ens2._raw(Xt)); N["overall_after_acc"]=float(accuracy_score(yt,ens2._raw(Xt)>=.5)); N["overall_before_acc"]=float(accuracy_score(yt,ens._raw(Xt)>=.5))
b,a=N["smote_before"],N["smote_after"]
f,ax=plt.subplots(figsize=(6.6,3.9)); lab=["Recall\n(comebacks found)","Precision","F1"]; x=np.arange(3); w=.36
ax.bar(x-w/2,[b["recall"],b["precision"],b["f1"]],w,color="#b7d9d2",label="Without SMOTE"); ax.bar(x+w/2,[a["recall"],a["precision"],a["f1"]],w,color=TEAL2,label="With SMOTE")
for xi,v in zip(x-w/2,[b["recall"],b["precision"],b["f1"]]): ax.text(xi,v+.02,f"{v:.0%}",ha="center",fontsize=10,color=INK)
for xi,v in zip(x+w/2,[a["recall"],a["precision"],a["f1"]]): ax.text(xi,v+.02,f"{v:.0%}",ha="center",fontsize=10,color=INK)
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0,1.1); ax.grid(axis="y",color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False)
f.savefig(O+"fig_smote.png",dpi=200,bbox_inches="tight"); plt.close(f)
# replay figure from the ensemble probabilities stored for the KKR v Gujarat chase
L=json.load(open("../lab_data.json")); P=L["paths"][0]; xo=np.array(P["legal"])/6; pp=np.array(P["p"]); wk=np.array(P["wb"]).astype(bool)
f,ax=plt.subplots(figsize=(8.4,4.0)); ax.fill_between(xo,pp,color=TEAL2,alpha=.18); ax.plot(xo,pp,color=TEAL,lw=2.8,label="Kolkata (chasing)"); ax.plot(xo,1-pp,color=ORG,lw=2.2,label="Gujarat (defending)")
ax.scatter(xo[wk],pp[wk],color="#e5484d",s=46,zorder=4,edgecolor="white",linewidth=1.5,label="Wicket")
ax.axhline(.5,color="#9fb0bf",ls="--",lw=1); ax.set_ylim(0,1.02); ax.set_xlim(0,20); ax.set_yticks([0,.25,.5,.75,1]); ax.set_yticklabels(["0%","25%","50%","75%","100%"]); ax.set_xlabel("Overs completed"); ax.grid(axis="y",color=GRID); ax.legend(frameon=False,loc="upper left",ncol=3)
mn=pp[(np.array(P["legal"])>=114)&(np.array(P["legal"])<=114)]; N["replay_p_before_last_over"]=float(pp[np.where(np.array(P["legal"])==114)[0][0]]); N["replay_min_last_over"]=float(pp[np.array(P["legal"])>=114].min())
f.savefig(O+"fig_replay.png",dpi=200,bbox_inches="tight"); plt.close(f)
json.dump(N,open("../final_nums.json","w"),indent=1,default=float); print(json.dumps(N,indent=1,default=float)[:1800])
