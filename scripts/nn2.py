"""Advanced from-scratch neural network (NumPy only). Sigmoid hidden layers + sigmoid output, trained by backpropagation.
Extras over v1: any number of hidden layers, Adam optimiser, L2, learning-rate decay, early stopping, seed ensemble, temperature calibration."""
import numpy as np
def sigmoid(z): return 1.0/(1.0+np.exp(-np.clip(z,-50,50)))
def logit(p): p=np.clip(p,1e-7,1-1e-7); return np.log(p/(1-p))

class MLP:
    def __init__(self, n_in, hidden=(16,), lr=0.01, l2=1e-5, epochs=80, batch=512, patience=8, decay=0.97, seed=0):
        self.sizes=[n_in,*hidden,1]; self.lr,self.l2,self.epochs,self.batch,self.patience,self.decay=lr,l2,epochs,batch,patience,decay
        self.rng=np.random.default_rng(seed)
        self.W=[self.rng.normal(0,1/np.sqrt(a),(a,b)) for a,b in zip(self.sizes[:-1],self.sizes[1:])]
        self.b=[np.zeros(b) for b in self.sizes[1:]]; self.history=[]; self.val_history=[]
    def forward(self,X,keep=False):
        A=[X]
        for W,b in zip(self.W,self.b): A.append(sigmoid(A[-1]@W+b))
        return A if keep else A[-1].ravel()
    def _grads(self,X,y):                                   # ---- BACKPROPAGATION through any number of layers
        A=self.forward(X,keep=True); n=len(y); dZ=A[-1]-y.reshape(-1,1); gW=[None]*len(self.W); gb=[None]*len(self.W)
        for l in range(len(self.W)-1,-1,-1):
            gW[l]=A[l].T@dZ/n+self.l2*self.W[l]; gb[l]=dZ.mean(0)
            if l>0: dZ=(dZ@self.W[l].T)*A[l]*(1-A[l])       # sigmoid derivative s(1-s)
        return gW,gb
    def fit(self,X,y,Xv=None,yv=None):
        m=[np.zeros_like(w) for w in self.W]+[np.zeros_like(b) for b in self.b]; v=[np.zeros_like(a) for a in m]; t=0; best=(1e9,None); bad=0; lr=self.lr
        L=len(self.W)
        for ep in range(self.epochs):
            idx=self.rng.permutation(len(y))
            for s in range(0,len(y),self.batch):
                bi=idx[s:s+self.batch]; gW,gb=self._grads(X[bi],y[bi]); g=gW+gb; t+=1
                for k in range(len(g)):                      # ---- ADAM weight update
                    m[k]=0.9*m[k]+0.1*g[k]; v[k]=0.999*v[k]+0.001*g[k]**2
                    step=lr*(m[k]/(1-0.9**t))/(np.sqrt(v[k]/(1-0.999**t))+1e-8)
                    if k<L: self.W[k]-=step
                    else: self.b[k-L]-=step
            lr*=self.decay
            tl=self._ll(X,y); self.history.append(tl)
            if Xv is not None:
                vl=self._ll(Xv,yv); self.val_history.append(vl)
                if vl<best[0]-1e-5: best=(vl,([w.copy() for w in self.W],[b.copy() for b in self.b])); bad=0
                else:
                    bad+=1
                    if bad>=self.patience: break
        if best[1] is not None: self.W,self.b=best[1]
        return self
    def _ll(self,X,y): p=np.clip(self.forward(X),1e-9,1-1e-9); return float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))
    def predict_proba(self,X): return self.forward(X)

class Ensemble:
    """Average of several networks with different random starts + temperature scaling (calibration)."""
    def __init__(self,n=5,**kw): self.n,self.kw,self.T=n,kw,1.0
    def fit(self,X,y,Xv,yv):
        self.models=[MLP(X.shape[1],seed=s,**self.kw).fit(X,y,Xv,yv) for s in range(self.n)]
        z=logit(self._raw(Xv)); best=(1e9,1.0)
        for T in np.linspace(0.6,1.6,41):
            p=np.clip(sigmoid(z/T),1e-9,1-1e-9); ll=-np.mean(yv*np.log(p)+(1-yv)*np.log(1-p))
            if ll<best[0]: best=(ll,T)
        self.T=best[1]; return self
    def _raw(self,X): return np.mean([m.predict_proba(X) for m in self.models],axis=0)
    def predict_proba(self,X): return sigmoid(logit(self._raw(X))/self.T)
    def spread(self,X): return np.std([m.predict_proba(X) for m in self.models],axis=0)   # disagreement = uncertainty
