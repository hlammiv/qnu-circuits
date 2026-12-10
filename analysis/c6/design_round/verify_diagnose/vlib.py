import os
# Independent referee harness (not derived from proposer's lib).
import sys, itertools, math
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
from scipy.sparse.linalg import expm_multiply
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
from qnu import grid, hamiltonians as HM

def sgn(p):
    p=list(p); s=1
    for i in range(len(p)):
        while p[i]!=i:
            j=p[i]; p[i],p[j]=p[j],p[i]; s=-s
    return s

class Sys:
    def __init__(s, modes, P, N, dE_tol=None, kin=True):
        s.N=N; s.M=len(modes); s.n=n=3*s.M
        s.h1=(HM.h_kin_1(modes,P).toarray() if kin else np.zeros((n,n),complex))
        s.h2=HM.H_nunu(modes,P,dE_tol=dE_tol).toarray()
        s.e2,s.V2=np.linalg.eigh(s.h2); s.e1,s.V1=np.linalg.eigh(s.h1)
        s.pairs=list(itertools.combinations(range(N),2))
        s.perms=list(itertools.permutations(range(N))); s.sg=[sgn(p) for p in s.perms]
        s._H=None
    def u2(s,t): return (s.V2*np.exp(-1j*t*s.e2))@s.V2.conj().T
    def u1(s,t): return (s.V1*np.exp(-1j*t*s.e1))@s.V1.conj().T
    def ap2(s,A,v,i,j):
        n=s.n; w=np.moveaxis(v,(i,j),(0,1)); sh=w.shape
        w=(A@w.reshape(n*n,-1)).reshape(sh); return np.moveaxis(w,(0,1),(i,j))
    def ap1(s,A,v,i):
        w=np.moveaxis(v,i,0); sh=w.shape
        w=(A@w.reshape(s.n,-1)).reshape(sh); return np.moveaxis(w,0,i)
    def P(s,v,p):  # permutation of tensor factors
        return np.transpose(v,p)
    def A(s,v):
        o=np.zeros_like(v)
        for p,g in zip(s.perms,s.sg): o+=g*np.transpose(v,p)
        return o/len(s.perms)
    def Hsp(s):
        if s._H is None:
            n,N=s.n,s.N; I=sp.identity(n,format='csr'); H=sp.csr_matrix((n**N,)*2,dtype=complex)
            h1=sp.csr_matrix(s.h1); h2=sp.csr_matrix(s.h2)
            for i in range(N):
                ops=[I]*N; ops[i]=h1; T=ops[0]
                for o in ops[1:]: T=sp.kron(T,o,format='csr')
                H=H+T
            # pair (i,j): build h2 on (0,1) then permute
            for (i,j) in s.pairs:
                T=h2
                for _ in range(N-2): T=sp.kron(T,I,format='csr')
                # permutation matrix moving factors (0,1)->(i,j)
                rest=[k for k in range(N) if k not in (i,j)]
                order=[i,j]+rest   # factor a of T acts on slot order[a]
                idx=np.arange(n**N).reshape((n,)*N)
                # basis state with slots x: T-index = x[order]
                Pm=np.transpose(idx,order).ravel()  # Pm[Tindex]=slot index? verify below
                Q=sp.csr_matrix((np.ones(n**N),(Pm,np.arange(n**N))),shape=(n**N,)*2)
                H=H+Q@T@Q.T
            s._H=H.tocsr()
        return s._H
    def exact(s,v,t): return expm_multiply(-1j*t*s.Hsp(), v.ravel()).reshape(v.shape)
    def Hv(s,v):
        o=np.zeros_like(v)
        for i in range(s.N): o+=s.ap1(s.h1,v,i)
        for (i,j) in s.pairs: o+=s.ap2(s.h2,v,i,j)
        return o
    # schemes
    def first(s,v,dt,g=None,order=None):
        U1=s.u1(dt); U2=s.u2(dt)
        for i in range(s.N): v=s.ap1(U1,v,i)
        ps=s.pairs if order is None else order
        for (i,j) in ps:
            if g is not None: i,j=g[i],g[j]
            v=s.ap2(U2,v,i,j)
        return v
    def strang(s,v,dt,g=None):
        U1=s.u1(dt/2); Uh=s.u2(dt/2); Uf=s.u2(dt)
        ps=[(g[i],g[j]) if g is not None else (i,j) for (i,j) in s.pairs]
        for i in range(s.N): v=s.ap1(U1,v,i)
        for p in ps[:-1]: v=s.ap2(Uh,v,*p)
        v=s.ap2(Uf,v,*ps[-1])
        for p in ps[-2::-1]: v=s.ap2(Uh,v,*p)
        for i in range(s.N): v=s.ap1(U1,v,i)
        return v
    def leak(s,v): return np.linalg.norm(v-s.A(v))
    def slater(s,orbs):
        v=np.zeros((s.n,)*s.N,complex); v[tuple(orbs)]=1; v=s.A(v); return v/np.linalg.norm(v)
def even_perms(N):
    return [p for p in itertools.permutations(range(N)) if sgn(p)==1]
