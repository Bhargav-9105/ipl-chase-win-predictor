import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from common2 import *; from nn2 import *
FE=BASE+VEN+TEAM+TOSS+MOM
Z=np.load("ens_model.npz"); models=[]
for i in range(5):
    m=MLP(len(FE),(32,)); m.W=[Z[f"W{i}_{l}"] for l in range(2)]; m.b=[Z[f"b{i}_{l}"] for l in range(2)]; models.append(m)
def feats(target,runs,wk,legal,elo_diff=0,par=166.,toss=0):
    runs_left=target-runs; balls_left=120-legal; crr=runs*6/max(legal,1); rrr=runs_left*6/balls_left
    r18=crr*min(legal,18)/6; w18=wk*min(1,18/max(legal,1)); mr=r18*6/min(max(legal,1),18)
    return [runs_left,balls_left,10-wk,crr,rrr,target,target-par,elo_diff,toss,r18,w18,mr,mr-rrr]
def P(rows): X=(np.array(rows)-Z["mean"])/Z["std"]; return np.mean([m.predict_proba(X) for m in models],axis=0)
INK,SUB="#191919","#666666"; plt.rcParams.update({"font.family":"DejaVu Sans","axes.labelcolor":SUB,"xtick.color":SUB,"ytick.color":SUB})
# ---- 1) win-probability landscape, 2 wicket situations side by side
target=180; legals=np.arange(6,118,3); rl=np.arange(0,target+1,3)
fig=plt.figure(figsize=(12,5.2))
for k,wk in enumerate([2,7]):
    ax=fig.add_subplot(1,2,k+1,projection="3d"); LG,RL=np.meshgrid(legals,rl); Zp=np.full(LG.shape,np.nan)
    rows=[];idx=[]
    for i in range(LG.shape[0]):
        for j in range(LG.shape[1]):
            runs=target-RL[i,j]; lg=LG[i,j]
            if RL[i,j]<=0 or runs<0 or runs*6/lg>20: continue
            rows.append(feats(target,runs,wk,lg)); idx.append((i,j))
    pr=P(rows)
    for (i,j),p in zip(idx,pr): Zp[i,j]=p
    surf=ax.plot_surface(120-LG,RL,Zp,cmap=cm.coolwarm_r,vmin=0,vmax=1,linewidth=0,antialiased=True,alpha=.95)
    ax.set_xlabel("Balls left"); ax.set_ylabel("Runs needed"); ax.set_zlabel("Chasing team win probability"); ax.set_zlim(0,1); ax.view_init(24,-58)
    ax.set_title(f"Target {target}, {wk} wickets down",loc="left",fontsize=11,color=INK)
fig.colorbar(surf,ax=fig.axes,shrink=.6,pad=.06,label="win probability"); fig.suptitle("The win-probability landscape the network learned",x=.06,ha="left",fontsize=13,color=INK)
fig.savefig("figs3d/fig3d_surface.png",dpi=170,bbox_inches="tight"); plt.close(fig)
# ---- 2) 3D match path (KKR chase) coloured by time
w=pd.read_csv("wpa_all.csv.gz"); m=w[(w.match_id==1359487)].reset_index(drop=True)
fig=plt.figure(figsize=(8.5,6)); ax=fig.add_subplot(111,projection="3d"); ov=m.legal/6; rl_=m.target-m.runs
sc=ax.scatter(ov,rl_,m.p,c=np.arange(len(m)),cmap="viridis",s=14); ax.plot(ov,rl_,m.p,color="#8a9099",lw=.8,alpha=.6)
wk=m.wickets.diff().fillna(0)>0; ax.scatter(ov[wk],rl_[wk],m.p[wk],color="#e5484d",s=60,edgecolor="white",label="wicket",zorder=5)
ax.set_xlabel("Overs completed"); ax.set_ylabel("Runs needed"); ax.set_zlabel("Win probability"); ax.set_zlim(0,1); ax.view_init(22,-62); ax.legend(frameon=False,loc="upper left")
ax.set_title("KKR v Gujarat 2023: the chase as a path through the landscape",loc="left",fontsize=11,color=INK); fig.colorbar(sc,shrink=.55,pad=.08,label="ball number")
fig.savefig("figs3d/fig3d_path.png",dpi=170,bbox_inches="tight"); plt.close(fig)
# ---- 3) hidden-layer space (PCA to 3D) for test states
te=pd.read_csv("test_pred_v2.csv").sample(3000,random_state=0); X=(te[FE].values-Z["mean"])/Z["std"]; H=sigmoid(X@models[0].W[0]+models[0].b[0]); Hc=H-H.mean(0)
U,S,Vt=np.linalg.svd(Hc,full_matrices=False); pcs=Hc@Vt[:3].T; ev=(S**2/np.sum(S**2))[:3]
fig=plt.figure(figsize=(8.5,6)); ax=fig.add_subplot(111,projection="3d"); sc=ax.scatter(pcs[:,0],pcs[:,1],pcs[:,2],c=te.p_adv,cmap="coolwarm_r",s=7,vmin=0,vmax=1,alpha=.8)
ax.set_xlabel(f"Hidden PC1 ({ev[0]*100:.0f}%)"); ax.set_ylabel(f"PC2 ({ev[1]*100:.0f}%)"); ax.set_zlabel(f"PC3 ({ev[2]*100:.0f}%)"); ax.view_init(20,40)
ax.set_title("What the hidden layer 'sees': winning and losing situations separate",loc="left",fontsize=11,color=INK); fig.colorbar(sc,shrink=.55,pad=.08,label="predicted win probability")
fig.savefig("figs3d/fig3d_hidden.png",dpi=170,bbox_inches="tight"); plt.close(fig)
print("pc var",ev.round(3)); print("ok")
