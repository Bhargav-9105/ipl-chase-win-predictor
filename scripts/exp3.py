import numpy as np, json, warnings, pandas as pd; warnings.filterwarnings("ignore")
from common2 import *; from nn2 import *
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,log_loss,brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier
FE=BASE+VEN+TEAM+TOSS+MOM
d=load(); x=train_rows(d)
def mets(p,y,thr=.5):
    pr=(p>=thr).astype(int); bins=np.clip((p*10).astype(int),0,9); ece=sum(abs(p[bins==b].mean()-y[bins==b].mean())*(bins==b).mean() for b in range(10) if (bins==b).any())
    return dict(acc=accuracy_score(y,pr),prec=precision_score(y,pr),rec=recall_score(y,pr),f1=f1_score(y,pr),auc=roc_auc_score(y,p),logloss=log_loss(y,np.clip(p,1e-6,1-1e-6)),brier=brier_score_loss(y,p),ece=ece)
def prep(tr,te,seed=7):
    vi,ti=split_ids(np.array(sorted(tr.match_id.unique())),seed=seed); trn=tr[tr.match_id.isin(ti)]; val=tr[tr.match_id.isin(vi)]
    s=Scaler().fit(trn[FE].values); return trn,val,s
R={}
# ================= Split 1: random 80/20 by match (same test matches as v1) =================
te_ids,tr_ids=split_ids(v1_order()); te=x[x.match_id.isin(te_ids)]; tr=x[x.match_id.isin(tr_ids)]; trn,val,s=prep(tr,te)
Xa,Xv,Xt=s.tr(trn[FE].values),s.tr(val[FE].values),s.tr(te[FE].values); ya,yv,yt=trn.win.values,val.win.values,te.win.values
res={}
ens=Ensemble(5,hidden=(32,),lr=0.01,l2=1e-4).fit(Xa,ya,Xv,yv); print("fitted T",round(ens.T,3),"epochs used",[len(m.history) for m in ens.models]); p_cal=ens.predict_proba(Xt); res["Advanced NN: ensemble + temperature scaling"]=mets(p_cal,yt)
T_fitted=ens.T; ens.T=1.0; p_ens=ens.predict_proba(Xt); res["Advanced NN: 5-seed ensemble (final)"]=mets(p_ens,yt); R["T_fitted"]=float(T_fitted)
single=MLP(len(FE),(32,),0.01,1e-4,seed=0).fit(Xa,ya,Xv,yv); res["Advanced NN: single model"]=mets(single.predict_proba(Xt),yt)
deep=Ensemble(5,hidden=(32,16),lr=0.01,l2=1e-3).fit(Xa,ya,Xv,yv); res["Advanced NN: 2 hidden layers (32,16)"]=mets(deep.predict_proba(Xt),yt)
# v1 reference (6 inputs, plain SGD, 1 hidden layer): recomputed on identical test matches
import sys; sys.path.insert(0,".."); from nn_scratch import SigmoidNN
s6=Scaler().fit(tr[BASE].values); v1=SigmoidNN(6,16,lr=0.1,epochs=60,seed=0).fit(s6.tr(tr[BASE].values),tr.win.values); res["v1 network (6 inputs, plain SGD)"]=mets(v1.predict_proba(s6.tr(te[BASE].values)),yt)
lr_=LogisticRegression(max_iter=2000).fit(Xa,ya); res["Logistic regression (same inputs)"]=mets(lr_.predict_proba(Xt)[:,1],yt)
hgb=HistGradientBoostingClassifier(max_depth=4,learning_rate=0.05,max_iter=300,l2_regularization=1.0,random_state=0).fit(Xa,ya); res["Gradient boosting (same inputs)"]=mets(hgb.predict_proba(Xt)[:,1],yt)
rf=RandomForestClassifier(300,max_depth=10,min_samples_leaf=30,n_jobs=-1,random_state=0).fit(Xa,ya); res["Random forest (same inputs)"]=mets(rf.predict_proba(Xt)[:,1],yt)
R["random_split"]=res
for k,v in res.items(): print("%-44s"%k,{a:round(b,4) for a,b in v.items()})
# ---- uncertainty: do ensemble members disagree more when the model is less accurate?
sp=ens.spread(Xt); q=pd.qcut(sp,4,labels=False,duplicates="drop"); R["uncertainty"]=[dict(q=int(i),mean_spread=float(sp[q==i].mean()),acc=float(accuracy_score(yt[q==i],p_ens[q==i]>=.5))) for i in sorted(set(q))]; print(R["uncertainty"])
# ---- bias re-check by chasing team (v1 vs advanced)
NAMES={"Delhi Daredevils":"Delhi Capitals","Kings XI Punjab":"Punjab Kings"}
t=te.assign(p2=p_ens,p1=v1.predict_proba(s6.tr(te[BASE].values)),ch=te.chasing.replace(NAMES))
g=t.groupby("ch").agg(n=("match_id","nunique"),actual=("win","mean"),v1=("p1","mean"),v2=("p2","mean")); g["gap_v1"]=(g.actual-g.v1)*100; g["gap_v2"]=(g.actual-g.v2)*100
g=g[g.n>=12].sort_values("gap_v1"); print(g.round(3)); print("mean abs gap v1 %.2f -> v2 %.2f"%(g.gap_v1.abs().mean(),g.gap_v2.abs().mean()))
R["bias"]=g.reset_index().to_dict("records")
# ================= Split 2: train on the past, test on the future =================
d["yr"]=d.season.str[:4].astype(int); mm=x.merge(d[["match_id","yr"]].drop_duplicates(),on="match_id"); tr2=mm[mm.yr<=2019]; te2=mm[mm.yr>=2020]
trn2,val2,s2=prep(tr2,te2); Xa2,Xv2,Xt2=s2.tr(trn2[FE].values),s2.tr(val2[FE].values),s2.tr(te2[FE].values)
e2=Ensemble(5,hidden=(32,),lr=0.01,l2=1e-4).fit(Xa2,trn2.win.values,Xv2,val2.win.values)
sb=Scaler().fit(tr2[BASE].values); b1=SigmoidNN(6,16,lr=0.1,epochs=60,seed=0).fit(sb.tr(tr2[BASE].values),tr2.win.values)
R["time_split"]={"train_matches":int(tr2.match_id.nunique()),"test_matches":int(te2.match_id.nunique()),"v1":mets(b1.predict_proba(sb.tr(te2[BASE].values)),te2.win.values),"advanced":mets(e2.predict_proba(Xt2),te2.win.values)}
print("TIME SPLIT v1",{a:round(b,4) for a,b in R["time_split"]["v1"].items()}); print("TIME SPLIT adv",{a:round(b,4) for a,b in R["time_split"]["advanced"].items()})
# ---- bootstrap CI over test MATCHES for advanced accuracy and v1-vs-adv difference
rng=np.random.default_rng(0); mids=te.match_id.values; um=np.unique(mids); idx={m:np.where(mids==m)[0] for m in um}
c1=(p_ens>=.5)==yt; c0=(v1.predict_proba(s6.tr(te[BASE].values))>=.5)==yt; diffs=[];accs=[]
for _ in range(500):
    pick=rng.choice(um,len(um)); ii=np.concatenate([idx[m] for m in pick]); accs.append(c1[ii].mean()); diffs.append(c1[ii].mean()-c0[ii].mean())
R["bootstrap"]=dict(acc_lo=float(np.percentile(accs,2.5)),acc_hi=float(np.percentile(accs,97.5)),diff_mean=float(np.mean(diffs)),diff_lo=float(np.percentile(diffs,2.5)),diff_hi=float(np.percentile(diffs,97.5)))
print("bootstrap",R["bootstrap"])
# ---- save final ensemble for JS / 3D lab
np.savez("ens_model.npz",mean=s.m,std=s.s,T=ens.T,**{f"W{i}_{l}":w for i,m in enumerate(ens.models) for l,w in enumerate(m.W)},**{f"b{i}_{l}":b for i,m in enumerate(ens.models) for l,b in enumerate(m.b)})
json.dump(dict(features=FE,**R),open("results_v2.json","w"),indent=1,default=float)
te.assign(p_adv=p_ens,p_v1=v1.predict_proba(s6.tr(te[BASE].values)),spread=sp).to_csv("test_pred_v2.csv",index=False)
