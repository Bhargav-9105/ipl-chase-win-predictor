import numpy as np, json, itertools, time, warnings; warnings.filterwarnings("ignore")
from common2 import *; from nn2 import *
from sklearn.metrics import accuracy_score,roc_auc_score,log_loss,brier_score_loss
d=load(); x=train_rows(d); print("rows",len(x),"matches",x.match_id.nunique())
te_ids,tr_ids=split_ids(v1_order()); te=x[x.match_id.isin(te_ids)]; tr=x[x.match_id.isin(tr_ids)]; print("train",tr.match_id.nunique(),"test",te.match_id.nunique(),len(te))
# validation split inside train (match level)
vi,ti=split_ids(np.array(sorted(tr.match_id.unique())),seed=7); trn=tr[tr.match_id.isin(ti)]; val=tr[tr.match_id.isin(vi)]
def ev(p,y): return dict(acc=accuracy_score(y,p>=.5),auc=roc_auc_score(y,p),logloss=log_loss(y,np.clip(p,1e-6,1-1e-6)),brier=brier_score_loss(y,p))
def run(feats,hidden=(16,),lr=0.01,l2=1e-5,seeds=3,ens=False):
    s=Scaler().fit(trn[feats].values); Xa,Xv,Xt=s.tr(trn[feats].values),s.tr(val[feats].values),s.tr(te[feats].values)
    if ens: m=Ensemble(5,hidden=hidden,lr=lr,l2=l2).fit(Xa,trn.win.values,Xv,val.win.values); return ev(m.predict_proba(Xt),te.win.values),m,s
    r=[ev(MLP(len(feats),hidden,lr,l2,seed=sd).fit(Xa,trn.win.values,Xv,val.win.values).predict_proba(Xt),te.win.values) for sd in range(seeds)]
    return {k:float(np.mean([q[k] for q in r])) for k in r[0]}
# ---- 1) feature ablation (same architecture, avg over 3 seeds)
sets={"base (6)":BASE,"+momentum":BASE+MOM,"+team strength (Elo)":BASE+TEAM,"+venue par":BASE+VEN,"+toss":BASE+TOSS,"+players (who is left, bowling)":BASE+PLAY,"ALL":BASE+MOM+TEAM+VEN+TOSS+PLAY}
R={"ablation":{}}
for k,f in sets.items(): t=time.time(); R["ablation"][k]=run(f); print("%-22s"%k,{a:round(b,4) for a,b in R["ablation"][k].items()},round(time.time()-t),"s")
json.dump(R,open("exp1.json","w"),indent=1)
