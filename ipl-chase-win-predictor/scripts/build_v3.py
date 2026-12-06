"""Richer dataset: one row per DELIVERY of every 2nd innings, with leakage-free extra features."""
import json, glob, sys, numpy as np, pandas as pd
SRC="/home/claude/ritesh-ojha/ipl-dataset/json/ipl_match"
NAMES={"Delhi Daredevils":"Delhi Capitals","Kings XI Punjab":"Punjab Kings","Royal Challengers Bengaluru":"Royal Challengers Bangalore","Rising Pune Supergiants":"Rising Pune Supergiant","Deccan Chargers":"Sunrisers Hyderabad","Gujarat Lions":"Gujarat Lions"}
nm=lambda t: NAMES.get(t,t)
matches=[]
for f in sorted(glob.glob(SRC+"/*.json")):
    d=json.load(open(f)); info=d["info"]; reg=[i for i in d["innings"] if not i.get("super_over")]
    if len(reg)<2: continue
    out=info.get("outcome",{}); mid=f.split("/")[-1][:-5]
    first=sum(dl["runs"]["total"] for ov in reg[0]["overs"] for dl in ov["deliveries"])
    matches.append(dict(mid=mid,f=f,info=info,reg=reg,out=out,first=first,date=info["dates"][0],venue=info.get("venue",""),
        t1=nm(reg[0]["team"]),t2=nm(reg[1]["team"]),winner=nm(out["winner"]) if "winner" in out else None))
matches.sort(key=lambda m:(m["date"],m["mid"]))
# ---- leakage-free pre-match Elo and venue par (use only matches BEFORE this one)
elo={}; venue_hist={}; league_hist=[]
for m in matches:
    a,b=m["t1"],m["t2"]; ea,eb=elo.get(a,1500.),elo.get(b,1500.)
    m["elo_chase"]=eb; m["elo_def"]=ea
    vh=venue_hist.get(m["venue"],[]); 
    glob_mean=(np.sum(league_hist[-200:])+10*165.)/(len(league_hist[-200:])+10)
    m["venue_par"]=(np.sum(vh)+5*glob_mean)/(len(vh)+5)           # shrink toward league mean
    if m["winner"] in (a,b):
        sa=1.0 if m["winner"]==a else 0.0; exp=1/(1+10**((eb-ea)/400)); k=20
        elo[a]=ea+k*(sa-exp); elo[b]=eb-k*(sa-exp)
    venue_hist.setdefault(m["venue"],[]).append(m["first"]); league_hist.append(m["first"])
# ---- PASS A: player ratings from PRIOR matches only (leakage-free), shrunk toward league means
bat_r,bat_b,bowl_r,bowl_b={},{},{},{}; LB,LW=1.25,1.35
rate_bat=lambda p:(bat_r.get(p,0)+40*LB)/(bat_b.get(p,0)+40)
rate_bowl=lambda p:(bowl_r.get(p,0)+60*LW)/(bowl_b.get(p,0)+60)
for m in matches:
    info,reg=m["info"],m["reg"]; xi_c=info["players"].get(reg[1]["team"],[]); xi_d=info["players"].get(reg[0]["team"],[])
    m["rb"]={p:rate_bat(p) for p in xi_c}; m["bowl_rating"]=float(np.mean([rate_bowl(p) for p in xi_d])) if xi_d else LW
    for inn in reg:
        for ov in inn["overs"]:
            for dl in ov["deliveries"]:
                ex=dl.get("extras",{}); b=dl["batter"]; bw=dl["bowler"]
                bat_r[b]=bat_r.get(b,0)+dl["runs"]["batter"]
                if "wides" not in ex: bat_b[b]=bat_b.get(b,0)+1
                bowl_r[bw]=bowl_r.get(bw,0)+dl["runs"]["batter"]+ex.get("wides",0)+ex.get("noballs",0)
                if not("wides" in ex or "noballs" in ex): bowl_b[bw]=bowl_b.get(bw,0)+1
# ---- PASS B: one row per delivery of each chase
rows=[]
for m in matches:
    info,reg,out=m["info"],m["reg"],m["out"]; i2=reg[1]; tgt=i2.get("target",{})
    if "winner" not in out or "runs" not in tgt or tgt.get("overs",20)!=20 or info.get("overs",20)!=20: continue
    target=tgt["runs"]; win=1 if m["winner"]==m["t2"] else 0; rb=m["rb"]; bat_xi=sum(rb.values())
    runs=wk=legal=0; hist_r=[]; hist_w=[]; out_set=set()
    for ov in i2["overs"]:
        for dl in ov["deliveries"]:
            ex=dl.get("extras",{}); tot=dl["runs"]["total"]; w=len(dl["wickets"]) if "wickets" in dl else 0
            runs+=tot; wk+=w
            for wd in dl.get("wickets",[]): out_set.add(wd["player_out"])
            is_legal=not("wides" in ex or "noballs" in ex)
            if is_legal: legal+=1; hist_r.append(tot); hist_w.append(w)
            elif hist_r: hist_r[-1]+=tot
            left=[v for p,v in rb.items() if p not in out_set]
            rows.append(dict(match_id=m["mid"],season=str(info.get("season")),date=m["date"],venue=m["venue"],chasing=m["t2"],defending=m["t1"],
                toss_winner=nm(info["toss"]["winner"]),target=target,legal=legal,is_legal=int(is_legal),runs=runs,wickets=wk,
                runs18=sum(hist_r[-18:]),wkts18=sum(hist_w[-18:]),batter=dl["batter"],bowler=dl["bowler"],bat_runs=dl["runs"]["batter"],extras=dl["runs"]["extras"],
                bat_left=sum(left) if rb else LB*(10-wk),n_left=len(left) if rb else 11-wk,bowl_rating=m["bowl_rating"],bat_xi=bat_xi,
                elo_chase=m["elo_chase"],elo_def=m["elo_def"],venue_par=m["venue_par"],win=win))
df=pd.DataFrame(rows); df.to_csv("deliveries.csv.gz",index=False,compression="gzip")
print(df.match_id.nunique(),"matches",len(df),"deliveries")
print(df[["bat_left","n_left","bowl_rating","bat_xi"]].describe().round(2).T[["mean","min","max"]])
