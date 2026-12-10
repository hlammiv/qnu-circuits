from vlib import *
import sys
dE=None if sys.argv[1]=='A' else 0.0
modes=grid.modes(3,True); midx={z:i for i,z in enumerate(modes)}; M=len(modes)
P=HM.Params.csy(10.0)
s=Sys(modes,P,3,dE_tol=dE)
init=sys.argv[2]
if init=='eee': orbs=[0*M+midx[(1,0)],0*M+midx[(2,1)],0*M+midx[(1,-1)]]
else: orbs=[0*M+midx[(1,1)],1*M+midx[(2,-1)],0*M+midx[(1,-1)]]   # e,mu,e different modes
v0=s.slater(orbs)
C3=[(0,1,2),(1,2,0),(2,0,1)]; cyc=C3+C3[::-1]
T=19.2; checkpoints=[4.8,9.6,14.4,19.2,20.0]
for dt in [0.4,0.2,0.1]:
    nsteps=int(round(20.0/dt))
    for nm in ['first','strang','strang+C3']:
        v=v0.copy(); ex=v0.copy(); tprev=0; out=[]
        for k in range(1,nsteps+1):
            if nm=='first': v=s.first(v,dt)
            elif nm=='strang': v=s.strang(v,dt)
            else: v=s.strang(v,dt,cyc[(k-1)%6])
            t=k*dt
            if any(abs(t-c)<1e-9 for c in checkpoints):
                ex=s.exact(ex,t-tprev); tprev=t
                out.append('t=%.1f L=%.2e E=%.2e'%(t,s.leak(v),np.linalg.norm(s.A(v)-ex)))
        print(sys.argv[1],init,'dt=%.2f %-10s'%(dt,nm),' '.join(out),flush=True)
