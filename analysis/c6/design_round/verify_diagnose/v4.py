from vlib import *
modes=[(1,-2),(1,0),(1,2),(2,-1),(2,1)]; midx={z:i for i,z in enumerate(modes)}; M=len(modes)
s=Sys(modes,HM.Params.csy(10.0),4)
v0=s.slater([midx[(1,0)],midx[(2,1)],M+midx[(1,-2)],midx[(2,-1)]])
A4=even_perms(4); cyc=A4+A4[::-1]
for dt in [0.4,0.2]:
    n=int(round(19.2/dt)); ex=s.exact(v0,19.2)
    for nm in ['first','strang','strang+A4']:
        v=v0.copy()
        for k in range(n):
            v = s.first(v,dt) if nm=='first' else s.strang(v,dt, None if nm=='strang' else cyc[k%24])
        print('N4 CSY t=19.2 dt=%.1f %-10s L=%.2e E=%.2e'%(dt,nm,s.leak(v),np.linalg.norm(s.A(v)-ex)),flush=True)
