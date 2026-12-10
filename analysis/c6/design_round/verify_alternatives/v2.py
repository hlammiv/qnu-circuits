import os
import sys, itertools, math, time, numpy as np, scipy.sparse as sp
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
from qnu import hamiltonians as HM, grid
from scipy.sparse.linalg import expm_multiply
from v1 import contact_pieces
rng=np.random.default_rng(11)

def perm_sign(p):
    s=1; p=list(p)
    for i in range(len(p)):
        for j in range(i+1,len(p)):
            if p[i]>p[j]: s=-s
    return s
def PA(psi,N,d):
    T=psi.reshape([d]*N); out=np.zeros_like(T)
    for p in itertools.permutations(range(N)):
        out+=perm_sign(p)*np.transpose(T,p)
    return (out/math.factorial(N)).ravel()
def apply1(psi,U,i,N,d):
    T=psi.reshape([d]*N)
    T=np.moveaxis(np.tensordot(U,T,axes=([1],[i])),0,i)
    return T.ravel()
def build_H(ms,par,N,dE_tol=None):
    M=len(ms); d=3*M
    h1=HM.h_kin_1(ms,par).tocsr(); h2=HM.H_nunu(ms,par,dE_tol=dE_tol).tocsr()
    I=lambda k: sp.identity(d**k,format='csr',dtype=complex)
    H=sp.csr_matrix((d**N,d**N),dtype=complex)
    for i in range(N):
        H=H+sp.kron(sp.kron(I(i),h1),I(N-1-i),format='csr')
    Hint=sp.csr_matrix((d**N,d**N),dtype=complex)
    # pair (i,j): permutation matrix approach
    idx=np.arange(d**N).reshape([d]*N)
    for i,j in itertools.combinations(range(N),2):
        # h on registers (0,1) then permute
        h01=sp.kron(h2,I(N-2),format='csr')
        perm=list(range(N)); # map axes so that register i->0, j->1
        rest=[k for k in range(N) if k not in (i,j)]
        order=[i,j]+rest
        Pm=np.transpose(idx,order).ravel()  # new index position -> old index
        Pmat=sp.csr_matrix((np.ones(d**N),(np.arange(d**N),Pm)),shape=(d**N,d**N))
        Hint=Hint+(Pmat.T@h01@Pmat)
    return h1,h2,H+Hint,Hint

def contact_groups(ms,par):
    M=len(ms); pcs,L=contact_pieces(ms); groups=[]
    for c,e1,e2 in pcs:
        coef=2*par.mu*c
        for k in 'zxy':
            if k=='z': wp,wm=e1,e2; D={(1,-1):.5,(-1,1):.5}
            elif k=='x': wp,wm=(e1+e2)/np.sqrt(2),(e1-e2)/np.sqrt(2); D={(1,1):-.25,(-1,-1):-.25,(1,-1):.25,(-1,1):.25}
            else: wp,wm=(e1+1j*e2)/np.sqrt(2),(e1-1j*e2)/np.sqrt(2); D={(1,1):-.25,(-1,-1):-.25,(1,-1):.25,(-1,1):.25}
            # full momentum unitary with first two columns wp,wm
            Z=np.column_stack([wp,wm,rng.standard_normal((M,M-2))+0j])
            Q,R=np.linalg.qr(Z); Q[:,0]*=R[0,0]/abs(R[0,0]); Q[:,1]*=R[1,1]/abs(R[1,1])
            assert np.allclose(Q[:,0],wp) and np.allclose(Q[:,1],wm)
            B=np.kron(np.eye(3),Q)  # register s=a*M+m
            lab=np.tile(np.r_[1,-1,np.zeros(M-2)],3).astype(int)
            groups.append((coef,B,lab,D))
    return groups,L

def apply_group(psi,g,theta,N,d):
    coef,B,lab,D=g
    Bd=B.conj().T
    for i in range(N): psi=apply1(psi,Bd,i,N,d)
    labs=np.array(np.meshgrid(*[lab]*N,indexing='ij')).reshape(N,-1)
    ph=np.zeros(d**N)
    for i,j in itertools.combinations(range(N),2):
        for (s,t),v in D.items():
            ph+=v*((labs[i]==s)&(labs[j]==t))
    psi=psi*np.exp(-1j*theta*coef*ph)
    for i in range(N): psi=apply1(psi,B,i,N,d)
    return psi

def group_generator_apply(psi,g,N,d):
    coef,B,lab,D=g
    Bd=B.conj().T
    for i in range(N): psi=apply1(psi,Bd,i,N,d)
    labs=np.array(np.meshgrid(*[lab]*N,indexing='ij')).reshape(N,-1)
    ph=np.zeros(d**N)
    for i,j in itertools.combinations(range(N),2):
        for (s,t),v in D.items(): ph+=v*((labs[i]==s)&(labs[j]==t))
    psi=psi*coef*ph
    for i in range(N): psi=apply1(psi,B,i,N,d)
    return psi

def run(ms,N,par,T=2.0,dts=(0.4,0.2,0.1,0.05)):
    M=len(ms); d=3*M
    t0=time.time()
    h1,h2,H,Hint=build_H(ms,par,N)
    groups,L=contact_groups(ms,par)
    psi0=PA(rng.standard_normal(d**N)+1j*rng.standard_normal(d**N),N,d); psi0/=np.linalg.norm(psi0)
    # generator check on antisym states
    gen=sum(group_generator_apply(psi0,g,N,d) for g in groups)
    print(f'N={N} M={M} d^N={d**N} L={L} groups={len(groups)}  ||(Hint-sum groups)psiA||={np.linalg.norm(Hint@psi0-gen):.2e}  ||Hint psiA||={np.linalg.norm(Hint@psi0):.3f}')
    # generator on non-antisym random state (difference expected, just info)
    r=rng.standard_normal(d**N)+0j; r/=np.linalg.norm(r)
    print('   on generic state ||(Hint-sumgroups) r|| =',f'{np.linalg.norm(Hint@r-sum(group_generator_apply(r,g,N,d) for g in groups)):.2e}')
    # symmetry of generator: commutes with transposition (0,1)
    def P01(v): return np.transpose(v.reshape([d]*N),[1,0]+list(range(2,N))).ravel()
    gr=sum(group_generator_apply(P01(r),g,N,d) for g in groups); print('   [sumgroups,P01] r norm =',f'{np.linalg.norm(gr-P01(sum(group_generator_apply(r,g,N,d) for g in groups))):.2e}')
    ex=expm_multiply(-1j*T*H,psi0)
    print('   exact leak',f'{np.linalg.norm(ex-PA(ex,N,d))**2:.1e}')
    Ukin=__import__('scipy.linalg').linalg.expm(-1j*h1.toarray()*1.0)
    import scipy.linalg as sla
    hk=h1.toarray()
    # pairwise reference: pair unitary exact
    for scheme in ['contactLie','contactStrang','pairLie']:
        line=f'   {scheme:14s}'
        for dt in dts:
            n=int(round(T/dt)); psi=psi0.copy()
            Uk=sla.expm(-1j*hk*dt); Uk2=sla.expm(-1j*hk*dt/2)
            if scheme=='pairLie':
                Up=sla.expm(-1j*h2.toarray()*dt)
                Ud=Up.reshape(d,d,d,d)
                for _ in range(n):
                    for i in range(N): psi=apply1(psi,Uk,i,N,d)
                    for i,j in itertools.combinations(range(N),2):
                        Tn=psi.reshape([d]*N); Tn=np.moveaxis(Tn,[i,j],[0,1])
                        Tn=np.tensordot(Ud,Tn,axes=([2,3],[0,1])); Tn=np.moveaxis(Tn,[0,1],[i,j]); psi=Tn.ravel()
            elif scheme=='contactLie':
                for _ in range(n):
                    for i in range(N): psi=apply1(psi,Uk,i,N,d)
                    for g in groups: psi=apply_group(psi,g,dt,N,d)
            else:
                for _ in range(n):
                    for i in range(N): psi=apply1(psi,Uk2,i,N,d)
                    for g in groups: psi=apply_group(psi,g,dt/2,N,d)
                    for g in groups[::-1]: psi=apply_group(psi,g,dt/2,N,d)
                    for i in range(N): psi=apply1(psi,Uk2,i,N,d)
            leak=np.linalg.norm(psi-PA(psi,N,d))**2; err=np.linalg.norm(psi-ex)
            line+=f'  dt={dt}: leak={leak:.1e} err={err:.2e}'
        print(line,flush=True)
    print('   time',time.time()-t0)

if __name__=='__main__':
    ms11=[tuple(m) for m in grid.modes(3,True)]
    par=HM.Params(mu=0.3,dm21=0.4,dm31=1.0)
    which=sys.argv[1]
    if which=='a':
        run(ms11[:4],3,par); run([ms11[i] for i in (0,2,4,6,9)],3,par)
        run([ms11[i] for i in (1,3,5,7)],4,par,dts=(0.4,0.1))
    elif which=='b':
        run([ms11[i] for i in (0,2,4,6,9)],4,HM.Params(mu=0.5),dts=(0.2,0.1))
    elif which=='c':
        run(ms11,3,par,T=1.0,dts=(0.2,0.1))
