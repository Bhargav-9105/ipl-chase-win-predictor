import numpy as np, pandas as pd, json
from common2 import *; from nn2 import *
FE=BASE+VEN+TEAM+TOSS+MOM
Z=np.load("ens_model.npz"); nm=[k for k in Z.files if k.startswith("W")]; n_models=len({k.split("_")[0] for k in nm})
models=[]
for i in range(n_models):
    m=MLP(len(FE),(32,)); m.W=[Z[f"W{i}_{l}"] for l in range(2)]; m.b=[Z[f"b{i}_{l}"] for l in range(2)]; models.append(m)
def prob(df):
    X=(add_feats(df)[FE].values-Z["mean"])/Z["std"]; return np.mean([m.predict_proba(X) for m in models],axis=0)
d=load()
# state BEFORE the first ball of each match
z=d.groupby("match_id").first().reset_index().copy(); z["runs"]=0; z["wickets"]=0; z["legal"]=0; z["runs18"]=0; z["wkts18"]=0
z["runs_left"]=z.target; z["balls_left"]=120; z["wickets_left"]=10; z["is_legal"]=1
p0=dict(zip(z.match_id,prob(z)))
live=(d.balls_left>0)&(d.runs_left>0)&(d.wickets_left>0)
d["p"]=np.nan; d.loc[live,"p"]=prob(d[live])
d.loc[d.runs_left<=0,"p"]=1.0; d.loc[(d.runs_left>0)&((d.wickets_left<=0)|(d.balls_left<=0)),"p"]=0.0
d["p_before"]=d.groupby("match_id").p.shift(1); d["p_before"]=d.p_before.fillna(d.match_id.map(p0)); d["dp"]=d.p-d.p_before
d["wk_ball"]=d.groupby("match_id").wickets.diff().fillna(d.wickets)>0
extras_only=(d.extras>0)&(d.bat_runs==0)&(~d.wk_ball)
bat=d[~extras_only].groupby("batter").agg(balls=("dp","size"),wpa=("dp","sum"),runs=("bat_runs","sum"),matches=("match_id","nunique"))
bat=bat[bat.balls>=250].assign(wpa_per100=lambda t:t.wpa/t.balls*100).sort_values("wpa",ascending=False)
bowl=d.groupby("bowler").agg(balls=("dp","size"),wpa=("dp",lambda s:-s.sum()),matches=("match_id","nunique")); bowl=bowl[bowl.balls>=200].assign(wpa_per100=lambda t:t.wpa/t.balls*100).sort_values("wpa",ascending=False)
print("TOP BATTERS (total win prob added, chases only)"); print(bat.head(8).round(2)); print("TOP BOWLERS"); print(bowl.head(8).round(2))
top=d.reindex(d.dp.abs().sort_values(ascending=False).index).head(8)[["date","chasing","defending","batter","bowler","bat_runs","wk_ball","p_before","p","dp"]]; print(top.round(3).to_string())
d["swing_abs"]=d.dp.abs(); 
bat.head(15).reset_index().to_csv("wpa_batters.csv",index=False); bowl.head(15).reset_index().to_csv("wpa_bowlers.csv",index=False); top.to_csv("wpa_moments.csv",index=False)
d[["match_id","legal","runs","wickets","target","p_before","p","dp","batter","bowler","bat_runs","wk_ball","date","chasing","defending"]].to_csv("wpa_all.csv.gz",index=False,compression="gzip")
# sanity: average WPA per match from start-prob to end must equal outcome - p0
chk=d.groupby("match_id").agg(s=("dp","sum"),win=("win","first")); chk["p0"]=chk.index.map(p0); print("sanity max |sum dp - (outcome-p0)| =",float((chk.s-(chk.win-chk.p0)).abs().max()))
