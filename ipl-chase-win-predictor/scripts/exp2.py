import numpy as np, json, time, itertools, warnings; warnings.filterwarnings("ignore")
from common2 import *; from nn2 import *
from sklearn.metrics import accuracy_score,roc_auc_score,log_loss,brier_score_loss
d=load(); x=train_rows(d)
te_ids,tr_ids=split_ids(v1_order()); te=x[x.match_id.isin(te_ids)]; tr=x[x.match_id.isin(tr_ids)]
vi,ti=split_ids(np.array(sorted(tr.match_id.unique())),seed=7); trn=tr[tr.match_id.isin(ti)]; val=tr[tr.match_id.isin(vi)]
sets={"A: base+venue":BASE+VEN,"B: +Elo":BASE+VEN+TEAM,"C: +toss":BASE+VEN+TEAM+TOSS,"D: +momentum":BASE+VEN+TEAM+TOSS+MOM,"base only":BASE}
grid=[]
for (sn,f),hid,l2 in itertools.product(sets.items(),[(16,),(32,),(32,16)],[1e-5,1e-4,1e-3]):
    s=Scaler().fit(trn[f].values); Xa,Xv=s.tr(trn[f].values),s.tr(val[f].values); vl=[]
    for sd in range(2):
        m=MLP(len(f),hid,0.01,l2,seed=sd).fit(Xa,trn.win.values,Xv,val.win.values); vl.append(log_loss(val.win.values,np.clip(m.predict_proba(Xv),1e-6,1-1e-6)))
    grid.append(dict(set=sn,hidden=str(hid),l2=l2,val_logloss=float(np.mean(vl))))
import pandas as pd; g=pd.DataFrame(grid).sort_values("val_logloss"); print(g.head(8).round(4).to_string()); print(g.groupby("set").val_logloss.min().round(4))
g.to_csv("grid2.csv",index=False)
