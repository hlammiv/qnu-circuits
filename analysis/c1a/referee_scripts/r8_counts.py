# Referee: claim 8. Own counting + own dense/batch simulation of arith circuits.
import sys, itertools, numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..', '..'))
from qnu import arith as A
from qnu.qutrit_sim import SUM, SUM_DAG
def classify(C):
    n_sum=n_1q=n_ph=n_other=0; t={}; d2=0
    for op in C.ops:
        w=tuple(op.targets)+tuple(op.controls)
        if len(w)==2 and not op.controls and (np.allclose(op.U,SUM) or np.allclose(op.U,SUM_DAG)):
            n_sum+=1; d=1+max(t.get(q,0) for q in w)
            for q in w: t[q]=d
            d2=max(d2,d)
        elif len(w)==1:
            n_1q+=1
            if np.allclose(op.U,np.diag(np.diag(op.U))) and not np.allclose(op.U,np.eye(3)): n_ph+=1
        else: n_other+=1
    return n_sum,n_1q,n_ph,n_other,d2
def apply(C,k,psi):  # own tensor applier; psi shape (3,)*k + (N,)
    for op in C.ops:
        assert op.kind=='gate' and not op.controls
        t=list(op.targets); m=len(t); U=op.U.reshape((3,)*(2*m))
        psi=np.tensordot(U,psi,axes=(list(range(m,2*m)),t))
        psi=np.moveaxis(psi,list(range(m)),t)
    return psi
def bal_digits(z,n):
    out=[]
    for _ in range(n):
        r=z%3; d=r if r<2 else -1; out.append(d%3); z=(z-d)//3
    assert z==0; return out
def wrap(z,n):
    M=3**n; h=(M-1)//2; return (z+h)%M-h
print('CC-X: (vals,power) -> #SUM, exact?')
res=[]
for v in itertools.product(range(3),repeat=2):
    for s in (1,-1):
        C=A.cc_x(s,[0,1],v,2,3)
        ns,_,_,no,_=classify(C)
        psi=np.eye(27,dtype=complex).reshape((3,)*3+(27,))
        U=apply(C,3,psi).reshape(27,27)
        T=np.zeros((27,27))
        for a,b,c in itertools.product(range(3),repeat=3):
            cc=(c+s)%3 if (a,b)==v else c
            T[9*a+3*b+cc,9*a+3*b+c]=1
        res.append((ns,no,np.abs(U-T).max()<1e-9))
print(' all 18 cases:',set(res))
for name,C in (('half carry fused',A.half_carry(0,1,2,3)),('full carry Tc3',A.multiplexed_shift(A.bt_carry,[0,1,2],3,4))):
    print(name,'(#SUM,#1q,#diag1q,#other,2q-depth)=',classify(C))
print('\nadder counts (n, cell, #SUM, #1q, #diag phases, #other, 2q depth, formula)')
for cell in ('fused','half'):
    for n in range(1,9):
        ad=A.ripple_adder(n,cell=cell); ns,n1,nph,no,d2=classify(ad.circuit)
        f=(28*n-53) if cell=='fused' else (30*n-58)
        print(f' n={n} {cell}: SUM={ns} 1q={n1} ph={nph} other={no} d2={d2} anc={len(ad.anc)} | formula(n>=3)={f} ph16n-28/24n-48={(16*n-28) if cell=="fused" else (24*n-48)} depth25n-48/20n-37={(25*n-48) if cell=="fused" else (20*n-37)}')
print('\nexact-permutation checks (all basis inputs incl. nonzero ancillas -> must be a permutation with phase exactly 1;'
      ' ancilla-0 inputs -> |z1>|wrap(z1+z2)>|0>)')
for (n,na) in ((1,1),(2,1),(2,2),(3,2),(3,3)):
    for cell in ('fused','half'):
        ad=A.ripple_adder(n,na,cell=cell); k=ad.k; D=3**k
        psi=np.eye(D,dtype=complex).reshape((3,)*k+(D,))
        U=apply(ad.circuit,k,psi).reshape(D,D)
        A_=np.abs(U); perm_ok=np.allclose(A_.sum(0),1) and np.allclose(A_.sum(1),1) and np.allclose(U[A_>0.5],1) and np.allclose(A_[(A_>1e-9)],1)
        bad=0
        for z1 in range(-(3**na-1)//2,(3**na-1)//2+1):
            for z2 in range(-(3**n-1)//2,(3**n-1)//2+1):
                lv=bal_digits(z1,na)+bal_digits(z2,n)+[0]*len(ad.anc)
                idx=int(np.ravel_multi_index(lv,(3,)*k)) if k>0 else 0
                lo=bal_digits(z1,na)+bal_digits(wrap(z1+z2,n),n)+[0]*len(ad.anc)
                jdx=int(np.ravel_multi_index(lo,(3,)*k))
                if abs(U[jdx,idx]-1)>1e-9: bad+=1
        print(f' n={n} n_a={na} {cell}: k={k} perm(phase 1)={perm_ok} wrong adds={bad}')
ad=A.ripple_adder(3,2); print('\nphysics case ripple_adder(3,2):',classify(ad.circuit),'ancillas',len(ad.anc))
