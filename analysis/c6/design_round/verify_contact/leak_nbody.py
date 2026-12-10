import os
# Independent N-body test of the contact-form Trotter step (lifted Weyl model).
# state tensor shape (d,)*N, single-particle basis (x, s, a) in POSITION basis.
import sys, itertools, time, numpy as np, scipy.sparse as sp
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply, LinearOperator
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
from qnu.hamiltonians import Params
N=int(sys.argv[1]); L=int(sys.argv[2]); nf=int(sys.argv[3]); mu=float(sys.argv[4]); T=float(sys.argv[5])
th=np.array([0.5,0.25]); V=L*L; d=V*2*nf; c=8*mu*V
rng=np.random.default_rng(7)
P=Params(mu=mu); Mm=P.mass_matrix()[:nf,:nf]
zs=np.array([(i,j) for i in range(L) for j in range(L)]); zs=np.where(zs>L//2,zs-L,zs)+th
xs=np.array([(i,j) for i in range(L) for j in range(L)])
F=np.exp(2j*np.pi*(xs@zs.T)/L)/L                    # |x><p| unitary
assert np.allclose(F.conj().T@F,np.eye(V))
# one-body h in momentum basis: helicity +|p| with mass term, helicity - : -|p|
h=np.zeros((d,d),complex)
for k,p in enumerate(zs):
    ap=np.linalg.norm(p); ph=np.arctan2(p[1],p[0])
    cp=np.array([np.exp(-1j*ph),1])/np.sqrt(2); cm=np.array([-np.exp(-1j*ph),1])/np.sqrt(2)
    Pp=np.outer(cp,cp.conj()); Pm=np.outer(cm,cm.conj())
    blk=np.kron(Pp,ap*np.eye(nf)+Mm/(2*ap))+np.kron(Pm,-ap*np.eye(nf))
    sl=slice(k*2*nf,(k+1)*2*nf); h[sl,sl]=blk
Fb=np.kron(F,np.eye(2*nf)); hx=Fb@h@Fb.conj().T   # position basis
# pair operator K = sum_x n_x n_x (x) P_S (x) Pi_sym  (and flavor-blind version)
sing=np.array([0,1,-1,0])/np.sqrt(2); PS=np.outer(sing,sing)
SW=np.zeros((nf*nf,nf*nf));
for a in range(nf):
    for b in range(nf): SW[b*nf+a,a*nf+b]=1
Pisym=(np.eye(nf*nf)+SW)/2
def pairop(fl):
    # local (s1 a1 s2 a2) operator at same site
    loc=np.einsum('ABab,CDcd->ACBDacbd',PS.reshape(2,2,2,2),fl.reshape(nf,nf,nf,nf)).reshape(4*nf*nf,4*nf*nf)
    # map (s1,s2,a1,a2) ordering -> (s1,a1,s2,a2)
    pass
    rows=[];cols=[];vals=[]
    D=2*nf; li=np.argwhere(np.abs(loc)>1e-14)
    for x in range(V):
        for (r,cc) in li:
            s1a1,s2a2=divmod(r,D); t1b1,t2b2=divmod(cc,D)
            rows.append((x*D+s1a1)*d+x*D+s2a2); cols.append((x*D+t1b1)*d+x*D+t2b2); vals.append(loc[r,cc])
    return sp.csr_matrix((vals,(rows,cols)),shape=(d*d,d*d))
Kfull=pairop(Pisym); Kblind=pairop(np.eye(nf*nf))
pairs=list(itertools.combinations(range(N),2))
SWd=sp.csr_matrix((np.ones(d*d),(np.array([b*d+a for a in range(d) for b in range(d)]),np.arange(d*d))),shape=(d*d,d*d))
for nm,K in [('Kfull',Kfull),('Kblind',Kblind)]:
    print(nm,'herm',abs(K-K.getH()).max(),'[K,SWAP]',abs(K@SWd-SWd@K).max(),'||K||_F',sp.linalg.norm(K))
def ap1(U,psi,i):
    return np.moveaxis(np.tensordot(U,psi,axes=([1],[i])),0,i)
def ap2(K,psi,i,j):
    t=np.moveaxis(psi,(i,j),(0,1)); sh=t.shape
    t=(K@t.reshape(d*d,-1)).reshape(sh); return np.moveaxis(t,(0,1),(i,j))
def Hmv(psi,K):
    psi=psi.astype(complex)
    out=np.zeros_like(psi)
    for i in range(N): out+=ap1(hx,psi,i)
    for i,j in pairs: out+=c*ap2(K,psi,i,j)
    return out
perms=list(itertools.permutations(range(N)))
def sgn(p): return np.linalg.det(np.eye(N)[list(p)])
def antisym(psi): return sum(sgn(p)*np.transpose(psi,p) for p in perms)/len(perms)
def leak(psi): a=antisym(psi); return np.vdot(psi-a,psi-a).real
psi0=antisym(rng.normal(size=(d,)*N)+1j*rng.normal(size=(d,)*N)); psi0/=np.linalg.norm(psi0)
# helicity-locked antisym initial state as a second test
proj_plus=np.zeros((d,d),complex)
for k,p in enumerate(zs):
    ph=np.arctan2(p[1],p[0]); cp=np.array([np.exp(-1j*ph),1])/np.sqrt(2)
    sl=slice(k*2*nf,(k+1)*2*nf); proj_plus[sl,sl]=np.kron(np.outer(cp,cp.conj()),np.eye(nf))
proj_plus=Fb@proj_plus@Fb.conj().T
psi1=psi0.copy()
for i in range(N): psi1=ap1(proj_plus,psi1,i)
psi1=antisym(psi1); psi1/=np.linalg.norm(psi1)
print(f"N={N} L={L} nf={nf} d={d} dim={d**N} mu={mu} c={c}")
t0=time.time()
dv=Hmv(psi0,Kfull)-Hmv(psi0,Kblind); print("||(H_full-H_blind)psi_antisym|| =",np.linalg.norm(dv), " ||H psi||=",np.linalg.norm(Hmv(psi0,Kfull)))
r=rng.normal(size=(d,)*N)+0j; r/=np.linalg.norm(r)
print("non-antisym state diff:",np.linalg.norm(Hmv(r,Kfull)-Hmv(r,Kblind)))
# exact reference: H_full (with Pi_sym) via expm_multiply
def lanczos_step(v,tau,m=40):
    nv=np.linalg.norm(v); Q=[v/nv]; a=[]; b=[]
    for k in range(m):
        w=Hmv(Q[-1],Kfull)
        al=np.vdot(Q[-1],w).real; w=w-al*Q[-1]-(b[-1]*Q[-2] if k>0 else 0)
        for q in Q: w=w-np.vdot(q,w)*q   # full reorth
        a.append(al); be=np.linalg.norm(w)
        if k==m-1 or be<1e-13: break
        b.append(be); Q.append(w/be)
    Tm=np.diag(a)+np.diag(b[:len(a)-1],1)+np.diag(b[:len(a)-1],-1)
    y=expm(-1j*tau*Tm)[:,0]*nv
    return sum(y[k]*Q[k] for k in range(len(y)))
def exact(psi,nsub=16):
    for _ in range(nsub): psi=lanczos_step(psi,T/nsub)
    return psi
# group factors
sx=np.array([[0,1],[1,0]]);sy=np.array([[0,-1j],[1j,0]]);sz=np.diag([1.,-1])
Wg={}
for g,S in zip('zxy',[sz,sx,sy]):
    w,v=np.linalg.eigh(S); Wg[g]=(np.kron(np.eye(V),np.kron(v.conj().T,np.eye(nf))),w)  # rotate to eigenbasis
xidx=np.repeat(np.arange(V),2*nf); sidx=np.tile(np.repeat([0,1],nf),V)
def Dphase(w,tau):
    ph=np.zeros((d,)*N)
    for i,j in pairs:
        shp=[1]*N; shp[i]=d; xi=xidx.reshape(shp); si=w[sidx].reshape(shp)
        shp=[1]*N; shp[j]=d; xj=xidx.reshape(shp); sj=w[sidx].reshape(shp)
        ph=ph+(xi==xj)*(1/12-si*sj/4)
    return np.exp(-1j*tau*c*ph)
def contact_I(psi,tau,cache):
    for g in 'zxy':
        W,w=Wg[g]
        for i in range(N): psi=ap1(W,psi,i)
        psi=psi*cache[(g,tau)]
        for i in range(N): psi=ap1(W.conj().T,psi,i)
    return psi
def run(psi,dt,order):
    n=int(round(T/dt)); cache={}
    for tau in [dt]:
        for g in 'zxy': cache[(g,tau)]=Dphase(Wg[g][1],tau)
    Uk=expm(-1j*dt*hx); Uk2=expm(-0.5j*dt*hx)
    for _ in range(n):
        if order==1:
            for i in range(N): psi=ap1(Uk,psi,i)
            psi=contact_I(psi,dt,cache)
        else:
            for i in range(N): psi=ap1(Uk2,psi,i)
            psi=contact_I(psi,dt,cache)   # first order inside; S_N symmetric anyway
            for i in range(N): psi=ap1(Uk2,psi,i)
    return psi
def pairwise(psi,dt):
    n=int(round(T/dt)); Kd=(c*Kfull).toarray() if d*d<=3000 else None
    Up=sp.csr_matrix(expm(-1j*dt*(c*Kfull).toarray())) if d*d<=3000 else None
    Uk=expm(-1j*dt*hx)
    for _ in range(n):
        for i in range(N): psi=ap1(Uk,psi,i)
        for i,j in pairs: psi=ap2(Up,psi,i,j)
    return psi
for lab,ps in [("random antisym",psi0),("helicity-locked antisym",psi1)]:
    ex=exact(ps); print(f"[{lab}] exact leak {leak(ex):.1e}, norm {np.linalg.norm(ex):.12f}, ({time.time()-t0:.0f}s)")
    for dt in [0.4,0.2,0.1,0.05]:
        a=run(ps,dt,1); s=run(ps,dt,2)
        line=f"  dt={dt}: contact1 leak {leak(a):.1e} err {np.linalg.norm(a-ex):.3e} | sym-split leak {leak(s):.1e} err {np.linalg.norm(s-ex):.3e}"
        if d*d<=3000:
            pw=pairwise(ps,dt); line+=f" | pairwise leak {leak(pw):.1e} err {np.linalg.norm(pw-ex):.3e}"
        print(line,f"({time.time()-t0:.0f}s)",flush=True)
