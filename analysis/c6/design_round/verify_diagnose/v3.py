from vlib import *
rng=np.random.default_rng(3)
modes=[(1,-2),(1,0),(1,2),(2,-1),(2,1)]
s=Sys(modes,HM.Params(mu=0.2,dm21=0.2,dm31=1.0),4)
vs=[]
for k in range(2):
    v=rng.normal(size=(s.n,)*4)+1j*rng.normal(size=(s.n,)*4); v=s.A(v); vs.append(v/np.linalg.norm(v))
A4=even_perms(4)
V4=[(0,1,2,3),(1,0,3,2),(2,3,0,1),(3,2,1,0)]
C4=[(0,1,2,3),(1,2,3,0),(2,3,0,1),(3,0,1,2)]
schemes={'strang x1':[None],'A4 pal':A4+A4[::-1],'V4 pal':V4+V4[::-1],'C4 pal':C4+C4[::-1]}
# irrep check of first-order leak
from collections import Counter
for nm,seq in schemes.items():
    rows=[]
    for dt in [0.2,0.1,0.05,0.025]:
        L=E=0
        for v in vs:
            w=v.copy()
            for g in seq: w=s.strang(w,dt,g)
            ex=s.exact(v,len(seq)*dt)
            L=max(L,s.leak(w)); E=max(E,np.linalg.norm(s.A(w)-ex))
        rows.append((dt,L,E))
    r=np.array(rows); sl_=np.polyfit(np.log(r[-3:,0]),np.log(r[-3:,1]),1)[0]
    print('%-10s'%nm,' '.join('dt=%.3f L=%.2e E=%.2e'%x for x in rows),'| slope L %.2f'%sl_,flush=True)
