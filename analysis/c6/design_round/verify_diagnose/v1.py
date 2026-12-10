from vlib import *
rng=np.random.default_rng(11)
gm=grid.modes(3,True)
cases=[('N3 M6 PMNS mu=.1 dm31=.6 A', [gm[i] for i in (0,2,4,6,8,10)], HM.Params(mu=0.1), None),
       ('N3 M6 PMNS mu=.3 dm21=.3 dm31=1.5 A', [gm[i] for i in (0,2,4,6,8,10)], HM.Params(mu=0.3,dm21=0.3,dm31=1.5), None),
       ('N3 M6 PMNS mu=.3 B(dE=0)', [gm[i] for i in (0,2,4,6,8,10)], HM.Params(mu=0.3,dm21=0.3,dm31=1.5), 0.0)]
C3=[(0,1,2),(1,2,0),(2,0,1)]
for lab,modes,P,dE in cases:
    s=Sys(modes,P,3,dE_tol=dE)
    vs=[]
    for k in range(4):
        v=rng.normal(size=(s.n,)*3)+1j*rng.normal(size=(s.n,)*3); v=s.A(v); vs.append(v/np.linalg.norm(v))
    # commutator check
    C=lambda v: s.ap2(s.h2,s.ap2(s.h2,v,1,2),0,1)-s.ap2(s.h2,s.ap2(s.h2,v,0,1),1,2)
    cv=C(vs[0]); print(lab,'|[h01,h12]psi|=%.3e  |P_A [.]psi|=%.2e'%(np.linalg.norm(cv),np.linalg.norm(s.A(cv))))
    schemes={
     'first':(1,lambda v,dt: s.first(v,dt)),
     'strang':(1,lambda v,dt: s.strang(v,dt)),
     'C3pal strang':(6,lambda v,dt: [v:=s.strang(v,dt,g) for g in C3+C3[::-1]][-1]),
     'C3 nonpal strang':(3,lambda v,dt: [v:=s.strang(v,dt,g) for g in C3][-1]),
     'C3pal first':(6,lambda v,dt: [v:=s.first(v,dt,g) for g in C3+C3[::-1]][-1]),
     'strang x6 (no twirl)':(6,lambda v,dt: [v:=s.strang(v,dt) for g in range(6)][-1]),
    }
    for nm,(ns,f) in schemes.items():
        rows=[]
        for dt in [0.4,0.2,0.1,0.05]:
            L=E=0
            for v in vs:
                w=f(v.copy(),dt); ex=s.exact(v,ns*dt)
                L=max(L,s.leak(w)); E=max(E,np.linalg.norm(s.A(w)-ex))
            rows.append((dt,L,E))
        r=np.array(rows); sl_=np.polyfit(np.log(r[-3:,0]),np.log(r[-3:,1]),1)[0]; se=np.polyfit(np.log(r[-3:,0]),np.log(r[-3:,2]),1)[0]
        print('  %-22s'%nm,' '.join('dt=%.2f L=%.2e E=%.2e'%x for x in rows),'| slope L %.2f E %.2f'%(sl_,se),flush=True)
