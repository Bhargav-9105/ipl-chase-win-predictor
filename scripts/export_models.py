import sys,json,re,numpy as np,pandas as pd,warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,".."); 
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,AdaBoostClassifier,GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
nb=json.load(open("../nbdeliver/IPL_Advanced_Model.ipynb"))
# reuse notebook cells: setup, sigmoid-based SigmoidNN from cell source
src={}
for c in nb["cells"]:
    if c["cell_type"]=="code": src[len(src)]="".join(c["source"])
d=pd.read_csv("../deliveries.csv.gz",dtype={"season":str})
d["runs_left"]=d.target-d.runs; d["balls_left"]=120-d.legal; d["wickets_left"]=10-d.wickets
def add(x):
    x=x.copy(); lg=np.maximum(x.legal,1); x["rrr"]=x.runs_left*6/x.balls_left; x["crr"]=x.runs*6/lg; return x
x=add(d[(d.is_legal==1)&(d.balls_left>0)&(d.runs_left>0)&(d.wickets_left>0)])
BASE=["runs_left","balls_left","wickets_left","crr","rrr","target"]
te_ids=set(int(i) for i in open("../test_match_ids.txt").read().split())
te=x[x.match_id.isin(te_ids)]; tr=x[~x.match_id.isin(te_ids)]
Xtr,ytr,Xte,yte=tr[BASE].values,tr.win.values,te[BASE].values,te.win.values
mu,sd=Xtr.mean(0),Xtr.std(0)+1e-9
out={"mu":mu.tolist(),"sd":sd.tolist()}; acc={}
def acc_of(p): return float(((p>=.5)==yte).mean())
# Part 1 NN (class from notebook cell)
ns={"np":np}; exec("sigmoid=lambda z:1/(1+np.exp(-np.clip(z,-50,50)))",ns)
cls=[s for s in src.values() if "class SigmoidNN" in s][0]; cls=cls[cls.index("class SigmoidNN"):cls.index("s6=Scaler()")]
exec(cls,ns)
nn=ns["SigmoidNN"](6,16,lr=0.1,epochs=60,seed=0).fit((Xtr-mu)/sd,ytr); pn=nn.predict_proba((Xte-mu)/sd)
out["nn1"]={"W1":nn.W1.round(5).tolist(),"b1":nn.b1.round(5).tolist(),"W2":nn.W2.ravel().round(5).tolist(),"b2":float(nn.b2[0])}; acc["nn1"]=acc_of(pn)
# Logistic
lr=LogisticRegression(max_iter=3000).fit((Xtr-mu)/sd,ytr); out["lr"]={"w":lr.coef_[0].round(5).tolist(),"b":float(lr.intercept_[0])}; acc["lr"]=acc_of(lr.predict_proba((Xte-mu)/sd)[:,1])
def tree(t,mode="prob"):
    T=t.tree_; v=T.value[:,0,:]; v=v/v.sum(1,keepdims=True)
    return {"f":T.feature.tolist(),"t":[round(float(a),4) for a in T.threshold],"l":T.children_left.tolist(),"r":T.children_right.tolist(),"v":[round(float(a),4) for a in v[:,1]]}
dt=DecisionTreeClassifier(max_depth=6,min_samples_leaf=200,random_state=0).fit(Xtr,ytr); out["dt"]=tree(dt); acc["dt"]=acc_of(dt.predict_proba(Xte)[:,1])
rf=RandomForestClassifier(30,max_depth=7,min_samples_leaf=60,n_jobs=-1,random_state=0).fit(Xtr,ytr); out["rf"]=[tree(e) for e in rf.estimators_]; acc["rf"]=acc_of(rf.predict_proba(Xte)[:,1])
ada=AdaBoostClassifier(n_estimators=60,random_state=0).fit(Xtr,ytr)
out["ada"]={"t":[tree(e) for e in ada.estimators_],"w":[float(w) for w in ada.estimator_weights_]}; acc["ada"]=acc_of(ada.predict_proba(Xte)[:,1])
gb=GradientBoostingClassifier(n_estimators=60,max_depth=3,learning_rate=.15,subsample=.7,random_state=0).fit(Xtr,ytr)
pri=ytr.mean(); out["gb"]={"init":float(np.log(pri/(1-pri))),"lr":.15,"t":[{"f":e[0].tree_.feature.tolist(),"t":[round(float(a),4) for a in e[0].tree_.threshold],"l":e[0].tree_.children_left.tolist(),"r":e[0].tree_.children_right.tolist(),"v":[round(float(a),5) for a in e[0].tree_.value[:,0,0]]} for e in gb.estimators_]}; acc["gb"]=acc_of(gb.predict_proba(Xte)[:,1])
rs=np.random.default_rng(0); ix=rs.choice(len(Xtr),3500,replace=False)
sv=SVC(C=2,gamma=.15,probability=True,random_state=0).fit((Xtr[ix]-mu)/sd,ytr[ix])
out["svm"]={"sv":sv.support_vectors_.round(4).tolist(),"dc":sv.dual_coef_[0].round(4).tolist(),"b":float(sv.intercept_[0]),"g":.15,"A":float(sv.probA_[0]),"B":float(sv.probB_[0])}
psv=sv.predict_proba((Xte-mu)/sd)[:,1]; acc["svm"]=acc_of(psv); print("SVs",len(sv.support_))
# rule & majority
rule=(te.rrr<te.crr).astype(float).values; acc["rule"]=float((rule==yte).mean()); maj=float(ytr.mean()>=.5); acc["maj"]=float((maj==yte).mean())
# advanced ensemble: from notebook output
acc["adv"]=0.7716
print({k:round(v,4) for k,v in acc.items()})
# parity cases
cases=te.sample(6,random_state=1)[BASE].values
par={"X":cases.tolist(),"lr":lr.predict_proba((cases-mu)/sd)[:,1].tolist(),"dt":dt.predict_proba(cases)[:,1].tolist(),"rf":rf.predict_proba(cases)[:,1].tolist(),"ada":ada.predict_proba(cases)[:,1].tolist(),"gb":gb.predict_proba(cases)[:,1].tolist(),"svm":sv.predict_proba((cases-mu)/sd)[:,1].tolist(),"nn1":nn.predict_proba((cases-mu)/sd).tolist()}
json.dump({"m":out,"acc":acc,"par":par},open("models.json","w"),separators=(",",":"))
import os;print(os.path.getsize("models.json")//1024,"KB")
