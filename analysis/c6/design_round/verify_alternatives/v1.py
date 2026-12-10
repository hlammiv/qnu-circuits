import os
import sys, itertools, math, numpy as np, scipy.sparse as sp, scipy.linalg as sla
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
from qnu import hamiltonians as HM, grid, weights as W
from scipy.sparse.linalg import expm_multiply
rng=np.random.default_rng(7)

def contact_pieces(modes):
    """Return list of (coef, e1, e2) momentum vectors (M) such that
       G = sum coef * |Lam2(e1,e2)><Lam2| with Lam2 = (e1e2-e2e1)/sqrt2 normalized, e1,e2 ON."""
    P=np.array(modes); M=len(modes)
    S=P[:,None,:]+P[None,:,:]
    L=[int(S[...,k].max()-S[...,k].min()+1) for k in range(2)]
    phi=np.arctan2(P[:,1],P[:,0]); u=np.exp(-1j*phi)
    out=[]
    for x0 in range(L[0]):
        for x1 in range(L[1]):
            ph=np.exp(-2j*np.pi*(P[:,0]*x0/L[0]+P[:,1]*x1/L[1]))
            a=np.conj(u)*ph; b=ph
            # psi = (a b - b a)/sqrt2 -> norm^2 c
            Q,_=np.linalg.qr(np.stack([a,b],1))
            e1,e2=Q[:,0],Q[:,1]
            # psi = det coefficient * (e1e2-e2e1)
            A=np.conj(Q.T)@np.stack([a,b],1)  # coords
            det=A[0,0]*A[1,1]-A[0,1]*A[1,0]
            c=abs(det)**2  # |psi|^2 where psi=(ab-ba)/sqrt2 = det (e1e2-e2e1)/sqrt2
            out.append((c/(L[0]*L[1]),e1,e2))
    return out,L

def G_mom(modes):
    M=len(modes); G=np.zeros((M*M,M*M),complex)
    for b in W.z_blocks(modes):
        if b.null: continue
        idx=[modes.index(tuple(p))*M+modes.index(tuple(q)) for p,q in b.pairs]
        fv=np.array([W.f(p,q) for p,q in b.pairs])
        G[np.ix_(idx,idx)]+=np.outer(fv.conj(),fv)
    return G

def check_identity(modes):
    M=len(modes); G=G_mom(modes); pcs,L=contact_pieces(modes)
    Gc=np.zeros_like(G)
    for c,e1,e2 in pcs:
        v=(np.kron(e1,e2)-np.kron(e2,e1))/np.sqrt(2); Gc+=c*np.outer(v,v.conj())
    cs=[p[0] for p in pcs]
    return np.abs(G-Gc).max(), np.abs(G).max(), L, min(cs), max(cs)

if __name__=='__main__':
    for name,ms in [('11',grid.modes(3,True)),('28',grid.modes(3)),('35',grid.modes(5,True))]:
        ms=[tuple(m) for m in ms]
        print(name,len(ms),check_identity(ms))
    # also check H_nunu == 2mu G x Pi_sym on 11 modes with repo
    ms=[tuple(m) for m in grid.modes(3,True)]; M=len(ms)
    par=HM.Params(mu=0.3,dm21=0.4,dm31=1.0)
    H=HM.H_nunu(ms,par).toarray()
    G=G_mom(ms)
    # build 2mu G x Pi_sym in index (a1 m1, a2 m2): s=a*M+m
    Pi=np.zeros((9,9));
    for a in range(3):
        for b in range(3):
            Pi[a*3+b,a*3+b]+=.5; Pi[b*3+a,a*3+b]+=.5
    G4=G.reshape(M,M,M,M); Pi4=Pi.reshape(3,3,3,3)
    T=np.einsum('ABab,MNmn->AMBNambn',Pi4,G4).reshape(9*M*M,9*M*M)
    print('||H_nunu - 2mu G x Pi_sym||max', np.abs(H-2*par.mu*T).max())
