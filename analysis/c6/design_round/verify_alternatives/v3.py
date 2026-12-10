import os
# Treatment B: generic Hermitian symmetric factorization G_B = sum mu_k A_k x A_k, N=3 leak test
import sys, itertools, numpy as np, scipy.linalg as sla
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
from qnu import hamiltonians as HM, grid
from v2 import build_H, PA, apply1, rng
from scipy.sparse.linalg import expm_multiply
ms11=[tuple(m) for m in grid.modes(3,True)]
ms=[ms11[i] for i in (0,2,4,6,9)]; M=len(ms); d=3*M; N=3
par=HM.Params(mu=0.3,dm21=0.4,dm31=1.0)
for dE in (0.0,1.0):
    h1,h2,H,Hint=build_H(ms,par,N,dE_tol=dE)
    # momentum-only G_B: take flavor (e,e)->(e,e) block of h2/(2mu)
    h=h2.toarray().reshape(3,M,3,M,3,M,3,M)
    G=h[0,:,0,:,0,:,0,:].reshape(M*M,M*M)/(2*par.mu)
    # Hermitian basis of MxM
    basis=[]
    for a in range(M):
        E=np.zeros((M,M),complex);E[a,a]=1;basis.append(E)
        for b in range(a+1,M):
            E=np.zeros((M,M),complex);E[a,b]=E[b,a]=1/np.sqrt(2);basis.append(E)
            E=np.zeros((M,M),complex);E[a,b]=-1j/np.sqrt(2);E[b,a]=1j/np.sqrt(2);basis.append(E)
    K=len(basis); C=np.zeros((K,K))
    for i in range(K):
        for j in range(K):
            v=np.trace(np.kron(basis[i],basis[j]).conj().T@G); C[i,j]=v.real
    print('dE',dE,'C imag ok, sym err',np.abs(C-C.T).max())
    w,O=np.linalg.eigh(C); keep=np.abs(w)>1e-12
    A=[sum(O[i,k]*basis[i] for i in range(K)) for k in np.where(keep)[0]]; mus=w[keep]
    rec=sum(m*np.kron(a,a) for m,a in zip(mus,A)); print('  rank',len(mus),'recon err',np.abs(rec-G).max())
    psi0=PA(rng.standard_normal(d**N)+1j*rng.standard_normal(d**N),N,d); psi0/=np.linalg.norm(psi0)
    ex=expm_multiply(-1j*2.0*H,psi0)
    groups=[]
    for m,a in zip(mus,A):
        ev,Q=np.linalg.eigh(a); groups.append((2*par.mu*m,np.kron(np.eye(3),Q),np.tile(ev,3)))
    Uk=sla.expm(-1j*h1.toarray()*0.1)
    psi=psi0.copy()
    for _ in range(20):
        for i in range(N): psi=apply1(psi,Uk,i,N,d)
        for c,B,ev in groups:
            for i in range(N): psi=apply1(psi,B.conj().T,i,N,d)
            E=np.array(np.meshgrid(*[ev]*N,indexing='ij')).reshape(N,-1)
            ph=sum(E[i]*E[j] for i,j in itertools.combinations(range(N),2))
            psi=psi*np.exp(-1j*0.1*c*ph)
            for i in range(N): psi=apply1(psi,B,i,N,d)
    print('  B generic SF Lie dt=0.1: leak',np.linalg.norm(psi-PA(psi,N,d))**2,'err',np.linalg.norm(psi-ex))
