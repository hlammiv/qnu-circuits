import os
"""Check: momentum-only G = sum_Z |f_Z><f_Z| equals a contact (position-space) sum
G = (1/V) sum_x |psi_x><psi_x|, psi_x = (|a_x b_x> - |b_x a_x>)/sqrt2,
a_x[p] = conj(u_p) e^{-i p.x}, b_x[p] = e^{-i p.x}, u_p = e^{-i phi_p},
x on a periodic lattice L_x x L_y with L > max |p+q-p'-q'| per component.
Also: H_nunu(full, flavor) == 2 mu G (x) Pi_sym and == 2 mu G (x) 1 on Lambda^2.
Also: operator-Schmidt (realignment) ranks of G, G(x)Pi_sym, and treatment-B G."""
import sys, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
from qnu import grid, hamiltonians as HM, weights as W

def G_mom(modes, dE_tol=None):
    M=len(modes); G=np.zeros((M*M,M*M),complex)
    for m1,m2,u in HM._block_sets(modes,dE_tol,W.EQ_TOL):
        idx=m1*M+m2; G[np.ix_(idx,idx)]+=np.outer(u,u.conj())
    return G

def contact(modes):
    M=len(modes); P=np.array(modes)
    S=[(P[:,k][:,None]+P[:,k][None,:]).ravel() for k in range(2)]
    L=[int(s.max()-s.min())+1 for s in S]
    u=np.exp(-1j*np.arctan2(P[:,1],P[:,0]))
    G=np.zeros((M*M,M*M),complex); grams=[]
    for x0 in range(L[0]):
        for x1 in range(L[1]):
            ph=np.exp(-2j*np.pi*(P[:,0]*x0/L[0]+P[:,1]*x1/L[1]))
            a=u.conj()*ph; b=ph
            psi=(np.kron(a,b)-np.kron(b,a))/np.sqrt(2)
            G+=np.outer(psi,psi.conj()); grams.append(np.vdot(psi,psi).real)
    return G/(L[0]*L[1]), L, grams

def realign_rank(G,d,tol=1e-9):
    R=G.reshape(d,d,d,d).transpose(0,2,1,3).reshape(d*d,d*d)
    s=np.linalg.svd(R,compute_uv=False); return int((s>tol*s[0]).sum())

if __name__=='__main__':
 for zmax,flux,name in [(3,True,'11'),(3,False,'28'),(5,True,'35')]:
     modes=grid.modes(zmax,flux=flux); M=len(modes)
     G=G_mom(modes); Gc,L,gr=contact(modes)
     print(f'[{name} modes] M={M}  lattice L={L} V={L[0]*L[1]}  ||G-Gcontact||max={np.abs(G-Gc).max():.2e}  ||G||max={np.abs(G).max():.2f}  Gram(psi_x) const: {min(gr):.4f}..{max(gr):.4f}')
     if M<=35:
         print('   realignment rank G (momentum only, d=M):', realign_rank(G,M), ' (max M^2 =',M*M,')')
         for tol in [0.0,0.3,1.0]:
             GB=G_mom(modes,dE_tol=tol)
             print(f'   treatment B dE_tol={tol}: rank {realign_rank(GB,M)}  ||G_B||max {np.abs(GB).max():.2f}')
     if M==11:
         p=HM.Params(mu=0.37)
         H=HM.H_nunu(modes,p).toarray(); n=3*M
         # build 2mu G (x) Pi_sym in index s=a*M+m per particle
         Pf=np.zeros((9,9))
         for a1p,a2p,a1,a2,v in HM._FLAVOR_TERMS: Pf[a1p*3+a2p,a1*3+a2]=v
         G4=G.reshape(M,M,M,M); P4=Pf.reshape(3,3,3,3)
         Hc=2*p.mu*np.einsum('ikjl,acbd->aibckjdl',G4,P4).reshape(n*n,n*n)
         print('   ||H_nunu - 2mu G(x)Pi_sym|| =',np.abs(H-Hc).max())
         H1=2*p.mu*np.einsum('ikjl,ab,cd->aickbjdl',G4,np.eye(3),np.eye(3)).reshape(n*n,n*n)
         PA=HM.antisym_projector(n).toarray()
         print('   ||P_A (H_nunu - 2mu G(x)1_f) P_A|| =',np.abs(PA@(H-H1)@PA).max(), ' ||H-H1|| =',np.abs(H-H1).max())
         print('   realignment rank H_nunu (d=33):',realign_rank(H,n),'  G(x)1_f:',realign_rank(H1,n))
