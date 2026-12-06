import numpy as np, pandas as pd
BASE=["runs_left","balls_left","wickets_left","crr","rrr","target"]
MOM=["runs18","wkts18","mom_rate","mom_gap"]; TEAM=["elo_diff"]; VEN=["target_minus_par"]; TOSS=["toss_chase"]; PLAY=["bat_left","bat_left_avg","bowl_rating","bat_xi"]
def load():
    d=pd.read_csv("deliveries.csv.gz",dtype={"season":str}); d["runs_left"]=d.target-d.runs; d["balls_left"]=120-d.legal; d["wickets_left"]=10-d.wickets
    return d
def train_rows(d):
    x=d[(d.is_legal==1)&(d.balls_left>0)&(d.runs_left>0)&(d.wickets_left>0)].copy(); return add_feats(x)
def add_feats(x):
    x=x.copy(); lg=np.maximum(x.legal,1)
    x["rrr"]=x.runs_left*6/x.balls_left; x["crr"]=x.runs*6/lg
    x["mom_rate"]=x.runs18*6/np.minimum(lg,18); x["mom_gap"]=x.mom_rate-x.rrr
    x["elo_diff"]=x.elo_chase-x.elo_def; x["target_minus_par"]=x.target-x.venue_par; x["bat_left_avg"]=x.bat_left/np.maximum(x.n_left,1); x["toss_chase"]=(x.toss_winner==x.chasing).astype(int)
    return x
def v1_order():
    return pd.read_csv("../chase_states.csv.gz",usecols=["match_id"]).match_id.unique()
def split_ids(ids,seed=42,frac=0.2):
    ids=ids.copy(); np.random.default_rng(seed).shuffle(ids); n=int(len(ids)*frac); return set(ids[:n]),set(ids[n:])
class Scaler:
    def fit(self,X): self.m=X.mean(0); self.s=X.std(0)+1e-9; return self
    def tr(self,X): return (X-self.m)/self.s
