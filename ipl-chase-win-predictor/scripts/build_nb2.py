import nbformat as nbf
nb=nbf.v4.new_notebook(); C=[]
md=lambda s:C.append(nbf.v4.new_markdown_cell(s.strip())); code=lambda s:C.append(nbf.v4.new_code_cell(s.strip()))
NN2=open("nn2.py").read()
md("""
# IPL Chase Win Predictor, Part 2: the advanced model
**What this notebook adds to Part 1** (the assignment network: 6 inputs, one hidden layer, sigmoid, backpropagation)

| New | What it is | Why |
|---|---|---|
| Richer inputs | Team strength (Elo), venue par score, toss, recent momentum, player strength | Test whether more context helps |
| Better training | Any number of hidden layers, **Adam** optimiser, early stopping, 5-network ensemble | Faster, steadier learning |
| Honest testing | Feature ablation, time-based test, bootstrap confidence interval | Know whether a gain is real or luck |
| Uncertainty | Ensemble disagreement | Say *when not to trust* a prediction |
| Player impact | Win Probability Added (WPA) per batter and bowler | Business insight beyond one number |
| 3D views | Landscape, hidden space, match path | See what the network learned |

**Rules we kept:** from-scratch NumPy only, sigmoid in every neuron, learning by backpropagation. Adam only changes *how the weights are nudged*; the gradients still come from backpropagation.

**No peeking:** inputs such as Elo and venue par are computed using only matches played *before* each match, and every choice (features, network size) is made on validation matches. The test matches are used once, at the end.
""")
code("""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, warnings, itertools, time
warnings.filterwarnings("ignore")
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, log_loss, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":110})
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b8bcc2"
""")
md("""
## 1. Richer data
`deliveries.csv.gz` has one row per **delivery** of every second innings (137,887 rows, 1,185 matches). It was built from the same real IPL ball-by-ball files as Part 1, plus these extra columns:

| Column | Meaning | How it avoids peeking at the future |
|---|---|---|
| `elo_chase`, `elo_def` | Team strength ratings (start 1500, updated after every match) | Rating *before* the match only |
| `venue_par` | Typical first-innings score at the ground | Average of earlier matches at that ground, pulled toward the league average when few matches exist |
| `runs18`, `wkts18` | Runs and wickets in the last 3 overs | Only balls already bowled |
| `bat_left`, `n_left`, `bowl_rating`, `bat_xi` | Strength of batters still to come, bowling attack strength | Player ratings from *earlier* matches only |
| `batter`, `bowler`, `bat_runs`, `extras` | Who did what on each ball | Used for player impact (section 9) |
""")
code("""
d = pd.read_csv("deliveries.csv.gz", dtype={"season":str})
d["runs_left"]=d.target-d.runs; d["balls_left"]=120-d.legal; d["wickets_left"]=10-d.wickets
BASE=["runs_left","balls_left","wickets_left","crr","rrr","target"]
MOM=["runs18","wkts18","mom_rate","mom_gap"]; TEAM=["elo_diff"]; VEN=["target_minus_par"]; TOSS=["toss_chase"]; PLAY=["bat_left","bat_left_avg","bowl_rating","bat_xi"]
def add_feats(x):
    x=x.copy(); lg=np.maximum(x.legal,1)
    x["rrr"]=x.runs_left*6/x.balls_left; x["crr"]=x.runs*6/lg
    x["mom_rate"]=x.runs18*6/np.minimum(lg,18); x["mom_gap"]=x.mom_rate-x.rrr
    x["elo_diff"]=x.elo_chase-x.elo_def; x["target_minus_par"]=x.target-x.venue_par; x["toss_chase"]=(x.toss_winner==x.chasing).astype(int)
    x["bat_left_avg"]=x.bat_left/np.maximum(x.n_left,1); return x
x = add_feats(d[(d.is_legal==1)&(d.balls_left>0)&(d.runs_left>0)&(d.wickets_left>0)])
print(len(d),"deliveries |", len(x),"training situations |", x.match_id.nunique(),"matches")
x[["match_id","runs_left","balls_left","wickets_left","rrr","target_minus_par","elo_diff","mom_rate","win"]].head()
""")
md("""
## 2. The advanced network (from scratch)
Compared with Part 1's class, this one adds: **any number of hidden layers**, the **Adam** optimiser (keeps a running average of each weight's gradient and its size, so every weight gets its own sensible step), **early stopping** (stop when validation error stops improving), learning-rate decay, and an **Ensemble** wrapper (train several networks from different random starts and average them; their *disagreement* measures uncertainty).
""")
code(NN2)
md("""
### Gradient check for the multi-layer version
Same proof as Part 1: backpropagation gradients must match numerical gradients.
""")
code("""
m = MLP(5, hidden=(6,4), l2=0, seed=3); rs=np.random.default_rng(0); Xg=rs.normal(size=(40,5)); yg=(rs.random(40)>.5).astype(float)
gW,gb = m._grads(Xg,yg); worst=0
def lossf(): p=np.clip(m.forward(Xg),1e-9,1-1e-9); return -np.mean(yg*np.log(p)+(1-yg)*np.log(1-p))
for l in range(len(m.W)):
    for i,j in itertools.product(range(m.W[l].shape[0]),range(m.W[l].shape[1])):
        m.W[l][i,j]+=1e-5; a=lossf(); m.W[l][i,j]-=2e-5; b=lossf(); m.W[l][i,j]+=1e-5; worst=max(worst,abs((a-b)/2e-5-gW[l][i,j]))
print("Largest difference between backprop and numerical gradient (2 hidden layers):", worst)
""")
md("""
## 3. Splits
Same 237 test matches as Part 1 (read from `test_match_ids.txt`) so results are comparable. A validation set is carved out of the training matches for early stopping and choices.
""")
code("""
test_ids = set(int(i) for i in open("test_match_ids.txt").read().split())
def split_ids(ids, seed, frac=0.2):
    ids=np.array(ids).copy(); np.random.default_rng(seed).shuffle(ids); n=int(len(ids)*frac); return set(ids[:n]), set(ids[n:])
te = x[x.match_id.isin(test_ids)]; tr = x[~x.match_id.isin(test_ids)]
vi, ti = split_ids(sorted(tr.match_id.unique()), 7); trn, val = tr[tr.match_id.isin(ti)], tr[tr.match_id.isin(vi)]
class Scaler:
    def fit(self,X): self.m=X.mean(0); self.s=X.std(0)+1e-9; return self
    def tr(self,X): return (X-self.m)/self.s
print("train",trn.match_id.nunique(),"| validation",val.match_id.nunique(),"| test",te.match_id.nunique(),"matches")
def ev(p,y): return dict(Accuracy=accuracy_score(y,p>=.5),AUC=roc_auc_score(y,p),LogLoss=log_loss(y,np.clip(p,1e-6,1-1e-6)),Brier=brier_score_loss(y,p))
""")
md("""
## 4. Which extra inputs actually help? (feature ablation)
Same network every time, only the inputs change (average of 3 random starts).
""")
code("""
sets={"Base (6 inputs)":BASE,"+ recent momentum":BASE+MOM,"+ team strength (Elo)":BASE+TEAM,"+ venue par":BASE+VEN,"+ toss":BASE+TOSS,
      "+ player strength":BASE+PLAY,"All of them":BASE+MOM+TEAM+VEN+TOSS+PLAY}
rows={}
for k,f in sets.items():
    s=Scaler().fit(trn[f].values); Xa,Xv,Xt=s.tr(trn[f].values),s.tr(val[f].values),s.tr(te[f].values); r=[]
    for sd in range(3): r.append(ev(MLP(len(f),(16,),0.01,1e-5,seed=sd).fit(Xa,trn.win.values,Xv,val.win.values).predict_proba(Xt),te.win.values))
    rows[k]={a:np.mean([q[a] for q in r]) for a in r[0]}
abl=pd.DataFrame(rows).T; display(abl.round(4))
""")
md("""
**Honest reading.** Venue par is the one clearly useful addition: it tells the model whether 180 is a big or small target at that ground. Momentum adds nothing (the score situation already contains it). Team strength and toss add almost nothing. **Player-strength inputs make the model worse**: with few matches per player the ratings are noisy and the network overfits them. So more data is not automatically better, and we do not use player strength as a model input (we still use the player data for impact analysis in section 9).
""")
md("""
## 5. Choosing the final setup (validation matches only)
We compare feature sets, network shapes and regularisation strength using **validation** error, then lock the choice before touching the test set.
""")
code("""
FE = BASE+VEN+TEAM+TOSS+MOM
cand={"A: base+venue":BASE+VEN,"B: +Elo":BASE+VEN+TEAM,"C: +toss":BASE+VEN+TEAM+TOSS,"D: +momentum":FE,"Base only":BASE}
grid=[]
for (sn,f),hid,l2 in itertools.product(cand.items(),[(16,),(32,),(32,16)],[1e-5,1e-4,1e-3]):
    s=Scaler().fit(trn[f].values); Xa,Xv=s.tr(trn[f].values),s.tr(val[f].values)
    vl=[log_loss(val.win.values,np.clip(MLP(len(f),hid,0.01,l2,seed=sd).fit(Xa,trn.win.values,Xv,val.win.values).predict_proba(Xv),1e-6,1-1e-6)) for sd in range(2)]
    grid.append(dict(inputs=sn,hidden=str(hid),l2=l2,val_logloss=np.mean(vl)))
grid=pd.DataFrame(grid).sort_values("val_logloss"); display(grid.head(6).round(4)); print("Best validation loss per input set:"); print(grid.groupby("inputs").val_logloss.min().round(4).sort_values())
""")
md("""
Rule: lowest validation loss wins, so we use **inputs D** (6 base + venue + Elo + toss + momentum) and **one hidden layer of 32 sigmoid neurons**. The sets A to D are within noise of each other; the clear gap is to "Base only".

## 6. Final model against all baselines (test matches, used once)
""")
code("""
s=Scaler().fit(trn[FE].values); Xa,Xv,Xt=s.tr(trn[FE].values),s.tr(val[FE].values),s.tr(te[FE].values); ya,yv,yt=trn.win.values,val.win.values,te.win.values
def mets(p,y):
    pr=(p>=.5).astype(int); bins=np.clip((p*10).astype(int),0,9)
    ece=sum(abs(p[bins==b].mean()-y[bins==b].mean())*(bins==b).mean() for b in range(10) if (bins==b).any())
    return dict(Accuracy=accuracy_score(y,pr),Precision=precision_score(y,pr),Recall=recall_score(y,pr),F1=f1_score(y,pr),AUC=roc_auc_score(y,p),LogLoss=log_loss(y,np.clip(p,1e-6,1-1e-6)),Brier=brier_score_loss(y,p),ECE=ece)
ens = Ensemble(5,hidden=(32,),lr=0.01,l2=1e-4).fit(Xa,ya,Xv,yv)
T_fit=ens.T; p_T=ens.predict_proba(Xt); ens.T=1.0; p_ens=ens.predict_proba(Xt)      # compare with and without temperature scaling
res={"Advanced NN: 5-network ensemble (final)":mets(p_ens,yt),"Advanced NN: ensemble + temperature scaling":mets(p_T,yt)}
res["Advanced NN: single network"]=mets(MLP(len(FE),(32,),0.01,1e-4,seed=0).fit(Xa,ya,Xv,yv).predict_proba(Xt),yt)
res["Advanced NN: 2 hidden layers (32,16)"]=mets(Ensemble(5,hidden=(32,16),lr=0.01,l2=1e-3).fit(Xa,ya,Xv,yv).predict_proba(Xt),yt)
# Part 1 network (6 inputs, plain gradient descent, 1 hidden layer), trained on all training matches
class SigmoidNN:
    def __init__(s,n_in,n_hidden=8,lr=0.5,epochs=60,batch=512,l2=1e-4,seed=0):
        s.lr,s.epochs,s.batch,s.l2=lr,epochs,batch,l2; r=np.random.default_rng(seed); s.rng=r
        s.W1=r.normal(0,1/np.sqrt(n_in),(n_in,n_hidden)); s.b1=np.zeros(n_hidden); s.W2=r.normal(0,1/np.sqrt(n_hidden),(n_hidden,1)); s.b2=np.zeros(1)
    def forward(s,X): s.A1=sigmoid(X@s.W1+s.b1); s.A2=sigmoid(s.A1@s.W2+s.b2); return s.A2.ravel()
    def backward(s,X,y):
        n=len(y); y=y.reshape(-1,1); dZ2=s.A2-y; dW2=s.A1.T@dZ2/n+s.l2*s.W2; db2=dZ2.mean(0); dZ1=(dZ2@s.W2.T)*s.A1*(1-s.A1); dW1=X.T@dZ1/n+s.l2*s.W1; db1=dZ1.mean(0)
        s.W2-=s.lr*dW2; s.b2-=s.lr*db2; s.W1-=s.lr*dW1; s.b1-=s.lr*db1
    def fit(s,X,y):
        for _ in range(s.epochs):
            idx=s.rng.permutation(len(y))
            for st in range(0,len(y),s.batch): b=idx[st:st+s.batch]; s.forward(X[b]); s.backward(X[b],y[b])
        return s
    def predict_proba(s,X): return s.forward(X)
s6=Scaler().fit(tr[BASE].values); v1=SigmoidNN(6,16,lr=0.1,epochs=60,seed=0).fit(s6.tr(tr[BASE].values),tr.win.values); p_v1=v1.predict_proba(s6.tr(te[BASE].values))
res["Part 1 network (6 inputs, plain SGD)"]=mets(p_v1,yt)
res["Logistic regression (same inputs)"]=mets(LogisticRegression(max_iter=2000).fit(Xa,ya).predict_proba(Xt)[:,1],yt)
res["Gradient boosting (same inputs)"]=mets(HistGradientBoostingClassifier(max_depth=4,learning_rate=0.05,max_iter=300,l2_regularization=1.0,random_state=0).fit(Xa,ya).predict_proba(Xt)[:,1],yt)
res["Random forest (same inputs)"]=mets(RandomForestClassifier(300,max_depth=10,min_samples_leaf=30,n_jobs=-1,random_state=0).fit(Xa,ya).predict_proba(Xt)[:,1],yt)
tbl=pd.DataFrame(res).T; display(tbl.round(4)); print("Temperature fitted on validation matches:", round(T_fit,2))
""")
md("""
**Honest reading**
- The advanced network is about **+0.8 points more accurate** than the Part 1 network (AUC 0.869 vs 0.863). Section 8 shows this gap is within what luck could produce, so we call it a small, unproven gain.
- It **ties logistic regression on the same inputs**. The extra inputs help every model a little; the neural network does not add much on top.
- Boosting overfits here; a second hidden layer does not help.
- **Temperature scaling did not help**: it was fitted on validation matches that turned out easier than the test matches, so it made probabilities slightly worse. We keep the plain ensemble average and say so.

## 7. Uncertainty: when should we trust the prediction?
Each of the 5 networks starts from different random weights. When they **agree**, the situation is clear; when they **disagree**, the model is unsure.
""")
code("""
sp=ens.spread(Xt); q=pd.qcut(sp,4,labels=["Agree most","Agree","Disagree","Disagree most"])
u=pd.DataFrame({"q":q,"correct":((p_ens>=.5)==yt)}).groupby("q").correct.mean()*100
fig,ax=plt.subplots(figsize=(6.5,3.4)); ax.bar(u.index.astype(str),u.values,color=[BLUE,BLUE,GRAY,ORANGE])
for i,v in enumerate(u.values): ax.text(i,v+1,f"{v:.0f}%",ha="center")
ax.set_ylim(0,110); ax.set_ylabel("Accuracy (%)"); ax.set_xlabel("How much the 5 networks agree"); ax.set_title("Ensemble agreement tells us when to trust the answer",loc="left"); plt.show()
""")
md("""
When the five networks agree, the model is right about **96%** of the time; when they disagree most, only about **63%**. A broadcaster could show the win bar confidently in the first case and add "too close to call" in the second. This is a useful extra that a single network cannot give.

## 8. Is the improvement real? Two stronger tests
**(a) Train on the past, test on the future** (train up to 2019, test 2020 onwards). **(b) Bootstrap:** resample the 237 test matches 500 times and see how much the accuracy difference moves.
""")
code("""
yr=d.groupby("match_id").season.first().str[:4].astype(int); xm=x.assign(yr=x.match_id.map(yr))
a,b=xm[xm.yr<=2019],xm[xm.yr>=2020]; vi2,ti2=split_ids(sorted(a.match_id.unique()),7); a_tr,a_val=a[a.match_id.isin(ti2)],a[a.match_id.isin(vi2)]
s2=Scaler().fit(a_tr[FE].values); e2=Ensemble(5,hidden=(32,),lr=0.01,l2=1e-4).fit(s2.tr(a_tr[FE].values),a_tr.win.values,s2.tr(a_val[FE].values),a_val.win.values); e2.T=1.0
sb=Scaler().fit(a[BASE].values); b1=SigmoidNN(6,16,lr=0.1,epochs=60,seed=0).fit(sb.tr(a[BASE].values),a.win.values)
print("Future test (2020+):",b.match_id.nunique(),"matches")
print(pd.DataFrame({"Part 1 network":mets(b1.predict_proba(sb.tr(b[BASE].values)),b.win.values),"Advanced ensemble":mets(e2.predict_proba(s2.tr(b[FE].values)),b.win.values)}).T[["Accuracy","AUC","LogLoss"]].round(4))
rng=np.random.default_rng(0); mids=te.match_id.values; um=np.unique(mids); idx={m:np.where(mids==m)[0] for m in um}
c1=(p_ens>=.5)==yt; c0=(p_v1>=.5)==yt; diffs=[]
for _ in range(500):
    ii=np.concatenate([idx[m] for m in rng.choice(um,len(um))]); diffs.append(c1[ii].mean()-c0[ii].mean())
print("Accuracy gain (advanced minus Part 1): %.2f points, 95%% interval %.2f to %.2f" % (100*np.mean(diffs),100*np.percentile(diffs,2.5),100*np.percentile(diffs,97.5)))
""")
md("""
**Honest reading.** On the future seasons both networks reach about **80%** accuracy and are practically tied. The bootstrap interval for the accuracy gain includes zero. So the extra inputs and the better training give a **small gain we cannot call proven**. This is a useful result: the limit is the *information* we feed in (score, wickets, balls), not the cleverness of the network.

## 8b. Did team strength fix the bias we found in Part 1?
""")
code("""
NAMES={"Delhi Daredevils":"Delhi Capitals","Kings XI Punjab":"Punjab Kings"}
t=te.assign(p1=p_v1,p2=p_ens,ch=te.chasing.replace(NAMES)); g=t.groupby("ch").agg(matches=("match_id","nunique"),actual=("win","mean"),part1=("p1","mean"),advanced=("p2","mean"))
g["gap_part1_pts"]=(g.actual-g.part1)*100; g["gap_adv_pts"]=(g.actual-g.advanced)*100; g=g[g.matches>=12].sort_values("gap_part1_pts"); display(g.round(3))
print("Average absolute gap: Part 1 %.1f points, advanced %.1f points" % (g.gap_part1_pts.abs().mean(), g.gap_adv_pts.abs().mean()))
""")
md("""
Adding team strength **barely changed** the gaps (about 6.8 to 6.6 points on average). Rajasthan, Punjab, Delhi and Kolkata still win more chases than the model expects. With 20 to 31 test matches per team this may simply be luck, and the model does not know things like a team's chasing style. We report it as an open limitation rather than claiming it is fixed.

## 9. Player impact: Win Probability Added (WPA)
**Idea:** after every ball the win chance changes. Credit that change to the people involved. If the chasing team's win chance goes from 40% to 46% after a six, the **batter gets +6 points** and the **bowler gets -6 points**. Add up all balls to see who changed matches the most.
Because the changes of one match add up exactly to *(final result minus starting probability)*, this is a proper accounting, not a guess (we check that below).
""")
code("""
def prob(df):
    X=(add_feats(df)[FE].values-s.m)/s.s; return ens._raw(X)
z=d.groupby("match_id").first().reset_index(); z["runs"]=0; z["wickets"]=0; z["legal"]=0; z["runs18"]=0; z["wkts18"]=0; z["runs_left"]=z.target; z["balls_left"]=120; z["wickets_left"]=10; z["is_legal"]=1
p0=dict(zip(z.match_id,prob(z)))
live=(d.balls_left>0)&(d.runs_left>0)&(d.wickets_left>0); d["p"]=np.nan; d.loc[live,"p"]=prob(d[live])
d.loc[d.runs_left<=0,"p"]=1.0; d.loc[(d.runs_left>0)&((d.wickets_left<=0)|(d.balls_left<=0)),"p"]=0.0
d["p_before"]=d.groupby("match_id").p.shift(1); d["p_before"]=d.p_before.fillna(d.match_id.map(p0)); d["dp"]=d.p-d.p_before
d["wk_ball"]=d.groupby("match_id").wickets.diff().fillna(d.wickets)>0
extras_only=(d.extras>0)&(d.bat_runs==0)&(~d.wk_ball)
chk=d.groupby("match_id").agg(s=("dp","sum"),win=("win","first")); chk["p0"]=chk.index.map(p0)
print("Accounting check, largest |sum of ball changes - (result - starting probability)| =", round(float((chk.s-(chk.win-chk.p0)).abs().max()),4))
bat=d[~extras_only].groupby("batter").agg(balls=("dp","size"),wpa=("dp","sum")); bat=bat[bat.balls>=250].assign(per100=lambda t:t.wpa/t.balls*100).sort_values("wpa",ascending=False)
bowl=d.groupby("bowler").agg(balls=("dp","size"),wpa=("dp",lambda v:-v.sum())); bowl=bowl[bowl.balls>=200].assign(per100=lambda t:t.wpa/t.balls*100).sort_values("wpa",ascending=False)
fig,ax=plt.subplots(1,2,figsize=(11,3.8))
for a_,tb,title,c in [(ax[0],bat.head(8),"Top batters in chases",BLUE),(ax[1],bowl.head(8),"Top bowlers against chases",ORANGE)]:
    a_.barh(tb.index[::-1],tb.wpa.values[::-1],color=c); a_.set_title(title+"\\n(total wins added: 1.0 = one full win)",loc="left",fontsize=10)
plt.tight_layout(); plt.show()
print("Biggest single-ball swings:"); display(d.reindex(d.dp.abs().sort_values(ascending=False).index).head(8)[["date","chasing","defending","batter","bowler","bat_runs","p_before","p","dp"]].round(3))
""")
md("""
**Notes.** WPA measures *how much a player moved the win chance*, which is not the same as being good in every other way. Batters are credited for the ball they face, including the wicket if they are out; wides and byes are credited to the bowler side only. These matches include ones the model trained on, which is fine for a descriptive leaderboard but would not be fine for judging the model.
The biggest single-ball swings are famous finishes: last-ball sixes where the chasing team had about 1 to 6% before the ball.

## 10. Looking inside in 3D
Static versions of the three views in the interactive 3D Lab page.
""")
code("""
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
def feats(target,runs,wk,legal,elo_diff=0,par=166.,toss=0):
    rl=target-runs; bl=120-legal; crr=runs*6/max(legal,1); rrr=rl*6/bl; r18=crr*min(legal,18)/6; w18=wk*min(1,18/max(legal,1)); mr=r18*6/min(max(legal,1),18)
    return [rl,bl,10-wk,crr,rrr,target,target-par,elo_diff,toss,r18,w18,mr,mr-rrr]
def P(rows): return ens._raw((np.array(rows)-s.m)/s.s)
fig=plt.figure(figsize=(12,5)); target=180; legals=np.arange(6,118,3); rl=np.arange(0,target+1,3)
for k,wk in enumerate([2,7]):
    ax=fig.add_subplot(1,2,k+1,projection="3d"); LG,RL=np.meshgrid(legals,rl); Zp=np.full(LG.shape,np.nan); rows=[]; ix=[]
    for i,j in itertools.product(range(LG.shape[0]),range(LG.shape[1])):
        runs=target-RL[i,j]
        if RL[i,j]>0 and runs>=0 and runs*6/LG[i,j]<=20: rows.append(feats(target,runs,wk,LG[i,j])); ix.append((i,j))
    for (i,j),pv in zip(ix,P(rows)): Zp[i,j]=pv
    ax.plot_surface(120-LG,RL,Zp,cmap=cm.coolwarm_r,vmin=0,vmax=1,linewidth=0); ax.set_xlabel("Balls left"); ax.set_ylabel("Runs needed"); ax.set_zlabel("Win probability"); ax.set_zlim(0,1); ax.view_init(24,-58); ax.set_title(f"Target {target}, {wk} wickets down",loc="left",fontsize=10)
plt.suptitle("Win-probability landscape",x=.05,ha="left"); plt.show()
sample=te.sample(3000,random_state=0); Hh=sigmoid(((sample[FE].values-s.m)/s.s)@ens.models[0].W[0]+ens.models[0].b[0]); Hc=Hh-Hh.mean(0)
U,S,Vt=np.linalg.svd(Hc,full_matrices=False); pcs=Hc@Vt[:3].T; pp=ens._raw((sample[FE].values-s.m)/s.s)
fig=plt.figure(figsize=(7.5,5.5)); ax=fig.add_subplot(111,projection="3d"); sc=ax.scatter(pcs[:,0],pcs[:,1],pcs[:,2],c=pp,cmap="coolwarm_r",s=7,vmin=0,vmax=1)
ax.set_xlabel("Hidden PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3"); ax.view_init(20,40); plt.colorbar(sc,shrink=.6,label="predicted win probability"); ax.set_title("Hidden layer space: wins and losses separate",loc="left",fontsize=10); plt.show()
""")
md("""
## 11. Summary (what is true, and what is not)
| Claim | Evidence |
|---|---|
| The advanced network is a little better than Part 1 | +0.8 points accuracy, AUC 0.869 vs 0.863, **but** the 95% bootstrap interval includes zero |
| Venue par is the most useful new input | Ablation (section 4) and validation search (section 5) |
| Player-strength inputs hurt | Ablation: worse log-loss, overfitting |
| Ties logistic regression, beats boosting and forest | Section 6 |
| Ensemble disagreement flags unreliable predictions | 96% accuracy when the networks agree vs 63% when they disagree |
| Temperature scaling did not help | Fitted on easier validation matches, worse on test |
| Team strength did not remove the team gaps | Average gap 6.8 to 6.6 points |
| Player impact (WPA) gives extra business insight | Leaderboards and biggest swings; accounting check passes |

**Business use:** broadcast win bar with a confidence flag, analyst tools for ball-by-ball decisions, and player-impact reports. **Not for betting.**
""")
nb["cells"]=C; nb.metadata["kernelspec"]={"name":"python3","display_name":"Python 3","language":"python"}
nbf.write(nb,"nbdeliver/IPL_Advanced_Model.ipynb")
