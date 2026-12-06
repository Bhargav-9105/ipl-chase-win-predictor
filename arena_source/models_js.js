const MJ=(function(M){
 const sig=z=>1/(1+Math.exp(-Math.max(-50,Math.min(50,z))));
 const z=(x)=>x.map((v,i)=>(v-M.mu[i])/M.sd[i]);
 function walk(t,x){let n=0;while(t.l[n]!==-1)n=x[t.f[n]]<=t.t[n]?t.l[n]:t.r[n];return t.v[n];}
 const f={
  nn1(x){const s=z(x);let o=M.nn1.b2;for(let j=0;j<M.nn1.b1.length;j++){let a=M.nn1.b1[j];for(let i=0;i<6;i++)a+=s[i]*M.nn1.W1[i][j];o+=sig(a)*M.nn1.W2[j];}return sig(o);},
  lr(x){const s=z(x);let o=M.lr.b;for(let i=0;i<6;i++)o+=s[i]*M.lr.w[i];return sig(o);},
  dt(x){return walk(M.dt,x);},
  rf(x){let s=0;for(const t of M.rf)s+=walk(t,x);return s/M.rf.length;},
  ada(x){let s=0,W=0;for(let i=0;i<M.ada.t.length;i++){const w=M.ada.w[i];s+=w*(walk(M.ada.t[i],x)>=.5?1:-1);W+=w;}return sig(ADAK*s/W);},
  gb(x){let o=M.gb.init;for(const t of M.gb.t)o+=M.gb.lr*walk(t,x);return sig(o);},
  svm(x){const s=z(x),S=M.svm;let d=S.b;for(let k=0;k<S.sv.length;k++){let q=0;const v=S.sv[k];for(let i=0;i<6;i++){const e=s[i]-v[i];q+=e*e;}d+=S.dc[k]*Math.exp(-S.g*q);}return 1-1/(1+Math.exp(-d*S.A+S.B));}
 };
 return f;
});
