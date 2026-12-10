import os
"""N=3 first-quantized numerics on a small grid (with flavor): leak and error of
several Trotter variants vs exact.  State-vector only (tensor (n,n,n), n=3M)."""
import sys, itertools, numpy as np, scipy.sparse.linalg as spla, scipy.linalg as sla
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
from qnu import hamiltonians as HM, nbody as NB, weights as W
sys.path.insert(0, '.'); from s1_contact_identity import G_mom

modes=[(1,-2),(1,-1),(1,0),(1,1),(1,2)] if len(sys.argv)<2 else eval(sys.argv[1])
M=len(modes); n=3*M; N=3
p=HM.Params(mu=0.3, dm21=0.4, dm31=1.0)
T=2.0; dts=[0.4,0.2,0.1,0.05]
h1=HM.h_kin_1(modes,p).toarray(); h2=HM.H_nunu(modes,p).toarray()
G=G_mom(modes)
Pf=np.zeros((9,9))
for a1p,a2p,a1,a2,v in HM._FLAVOR_TERMS: Pf[a1p*3+a2p,a1*3+a2]=v
G4=G.reshape(M,M,M,M)
hc=2*p.mu*np.einsum('ikjl,acbd->aickbjdl',G4,Pf.reshape(3,3,3,3)).reshape(n*n,n*n)
print('M=',M,'check H_nunu==2mu G(x)Pi_sym:',np.abs(h2-hc).max())
h2p=2*p.mu*np.einsum('ikjl,ab,cd->aickbjdl',G4,np.eye(3),np.eye(3)).reshape(n*n,n*n)  # G (x) 1_f

Hs=NB.first_quantized_H(modes,p,N).tocsr()
perms=list(itertools.permutations(range(N)))
def sgn(pm): return np.linalg.det(np.eye(N)[list(pm)])
def PA(t): return sum(sgn(pm)*t.transpose(pm) for pm in perms)/len(perms)
rng=np.random.default_rng(1)
psi0=PA(rng.normal(size=(n,)*N)+1j*rng.normal(size=(n,)*N)); psi0/=np.linalg.norm(psi0)
psiT=spla.expm_multiply(-1j*T*Hs, psi0.ravel()).reshape((n,)*N)

def one(U,t,ax):  # apply n x n U on axis ax
    return np.moveaxis(np.tensordot(U,t,axes=([1],[ax])),0,ax)
def two(U4,t,i,j):  # U4 shape (n,n,n,n) [out_i,out_j,in_i,in_j]
    t2=np.tensordot(U4,t,axes=([2,3],[i,j]))  # out_i,out_j, rest
    rest=[k for k in range(N) if k not in (i,j)]
    return np.transpose(t2, np.argsort([i,j]+rest))
def kin(t,dt):
    U=sla.expm(-1j*dt*h1)
    for a in range(N): t=one(U,t,a)
    return t
pairs=[(0,1),(0,2),(1,2)]
def pairU(h,dt): return sla.expm(-1j*dt*h).reshape(n,n,n,n)
def leak(t): return np.linalg.norm(t-PA(t))**2
def report(name,f):
    out=[]
    for dt in dts:
        ns=int(round(T/dt)); r=f(dt,ns); out.append(r)
    print(f'{name:38s}'+'  '.join(f'dt={dt}: leak={l:.2e} err={e:.2e}'+(f' psucc={s:.6f}' if s is not None else '') for dt,(l,e,s) in zip(dts,out)))
    return out
def finish(t,psucc=None): return leak(t), np.linalg.norm(t-psiT), psucc

def lie(h):
    def f(dt,ns):
        U=pairU(h,dt); t=psi0
        for _ in range(ns):
            t=kin(t,dt)
            for i,j in pairs: t=two(U,t,i,j)
        return finish(t)
    return f
def strang(dt,ns):
    Uh=pairU(h2,dt/2); U=pairU(h2,dt); t=psi0
    for _ in range(ns):
        t=kin(t,dt/2); t=two(Uh,t,0,1); t=two(Uh,t,0,2); t=two(U,t,1,2); t=two(Uh,t,0,2); t=two(Uh,t,0,1); t=kin(t,dt/2)
    return finish(t)
def randord(dt,ns,R=24):
    U=pairU(h2,dt); L=[];E=[]
    for r in range(R):
        t=psi0
        for _ in range(ns):
            t=kin(t,dt)
            for k in rng.permutation(3): t=two(U,t,*pairs[k])
        L.append(leak(t)); E.append(np.linalg.norm(t-psiT)**2)
    return np.mean(L), np.sqrt(np.mean(E)), None
def projected(dt,ns):
    U=pairU(h2,dt); t=psi0; ps=1.0
    for _ in range(ns):
        t=kin(t,dt)
        for i,j in pairs: t=two(U,t,i,j)
        t=PA(t); nn=np.linalg.norm(t); ps*=nn**2; t=t/nn
    return leak(t), np.linalg.norm(t-psiT), ps

# ---- contact factorization groups (momentum part, flavor-blind) ----
P=np.array(modes); S=[(P[:,k][:,None]+P[:,k][None,:]).ravel() for k in range(2)]
L=[int(s.max()-s.min())+1 for s in S]; V=L[0]*L[1]
u=np.exp(-1j*np.arctan2(P[:,1],P[:,0]))
groups=[]  # (Vbasis MxM unitary, D (M x M) symmetric pair function, coef)
for x0 in range(L[0]):
    for x1 in range(L[1]):
        ph=np.exp(-2j*np.pi*(P[:,0]*x0/L[0]+P[:,1]*x1/L[1]))
        a=u.conj()*ph; b=ph
        c=(np.vdot(a,a)*np.vdot(b,b)-abs(np.vdot(a,b))**2).real
        Q,_=np.linalg.qr(np.column_stack([a,b,np.eye(M)[:, :M-2]]))
        e1,e2=Q[:,0],Q[:,1]; rest=Q[:,2:]
        coef=2*p.mu*c/(4*V)
        # Pi0Pi0 - sz sz : D(e1,e2)=D(e2,e1)=2
        for vecs,Dsmall in [((e1,e2),np.array([[0,2],[2,0]])),
                            (((e1+e2)/np.sqrt(2),(e1-e2)/np.sqrt(2)),-np.array([[1,-1],[-1,1]])),
                            (((e1+1j*e2)/np.sqrt(2),(e1-1j*e2)/np.sqrt(2)),-np.array([[1,-1],[-1,1]]))]:
            B=np.column_stack([vecs[0],vecs[1],rest])
            D=np.zeros((M,M)); D[:2,:2]=Dsmall
            groups.append((B,D,coef))
# check: sum of groups reproduces G (pair operator)
Gs=np.zeros((M*M,M*M),complex)
for B,D,coef in groups:
    BB=np.kron(B,B); Gs+=coef*BB@np.diag(D.ravel())@BB.conj().T
print('contact groups:',len(groups),'(V=%d x 3)'%V,' ||sum groups - 2mu G|| =',np.abs(Gs-2*p.mu*G).max())
def apply_group(t,B,D,coef,dt):
    Bf=np.kron(np.eye(3),B)              # register index a*M+m
    for a in range(N): t=one(Bf.conj().T,t,a)
    dv=np.tile(D,(3,3))                  # D on (a1 m1),(a2 m2) independent of flavor
    E=np.zeros((n,)*N)
    for i,j in pairs:
        sh=[1]*N; sh[i]=n; sh[j]=n
        E=E+np.reshape(dv,(n,n)).reshape([n if k in (i,j) else 1 for k in range(N)])
    t=t*np.exp(-1j*coef*dt*E)
    for a in range(N): t=one(Bf,t,a)
    return t
def contact_lie(dt,ns):
    t=psi0
    for _ in range(ns):
        t=kin(t,dt)
        for g in groups: t=apply_group(t,*g,dt)
    return finish(t)
def contact_strang(dt,ns):
    t=psi0
    for _ in range(ns):
        t=kin(t,dt/2)
        for g in groups: t=apply_group(t,*g,dt/2)
        for g in groups[::-1]: t=apply_group(t,*g,dt/2)
        t=kin(t,dt/2)
    return finish(t)
# generic symmetric operator-Schmidt factorization of 2mu G: sum mu_k A_k(x)A_k
Eb=[]
for i in range(M):
    for j in range(M):
        E=np.zeros((M,M),complex)
        if i==j: E[i,i]=1
        elif i<j: E[i,j]=E[j,i]=1/np.sqrt(2)
        else: E[i,j]=-1j/np.sqrt(2); E[j,i]=1j/np.sqrt(2)
        Eb.append(E)
Eb=np.array(Eb)
Cm=np.einsum('kba,ldc,acbd->kl',Eb,Eb,(2*p.mu*G).reshape(M,M,M,M)).real
mu_,O=np.linalg.eigh(Cm); keep=np.abs(mu_)>1e-10
sf=[]
for m in np.flatnonzero(keep):
    A=np.einsum('k,kab->ab',O[:,m],Eb); w,B=np.linalg.eigh(A)
    sf.append((B,np.outer(w,w),mu_[m]))
Gs=sum(mm*np.kron(B,B)@np.diag(D.ravel())@np.kron(B,B).conj().T for B,D,mm in sf)
print('generic SF groups:',len(sf),' ||recon - 2mu G|| =',np.abs(Gs-2*p.mu*G).max())
def sf_lie(dt,ns):
    t=psi0
    for _ in range(ns):
        t=kin(t,dt)
        for g in sf: t=apply_group(t,*g,dt)
    return finish(t)
def exactint(dt,ns):  # kinetic / exact full interaction exponential (S_N symmetric)
    Hi=NB.first_quantized_H(modes,p,N,include_kin=False).tocsr(); t=psi0.ravel()
    for _ in range(ns):
        t=kin(t.reshape((n,)*N),dt).ravel(); t=spla.expm_multiply(-1j*dt*Hi,t)
    return finish(t.reshape((n,)*N))
print('||psi0 - PA psi0||^2 =',leak(psi0), ' leak exact =',leak(psiT))
report('pairwise Lie (h=G x Pi_sym)',lie(h2))
report('pairwise Lie (h\'=G x 1_f, equal on L^2)',lie(h2p))
report('pairwise Strang (palindromic)',strang)
report('random pair order each step (avg 24)',randord)
report('pairwise Lie + P_A projection/step',projected)
report('kin | exact interaction (2 factors)',exactint)
report('contact factorization Lie',contact_lie)
report('contact factorization Strang',contact_strang)
report('generic symmetric SF Lie',sf_lie)
