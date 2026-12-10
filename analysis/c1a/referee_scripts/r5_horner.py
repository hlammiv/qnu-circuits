# Referee: claim 5. Build Horner-based (Clifford+P9) carries and adders as real circuits; simulate; count P9.
import sys, itertools, numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..', '..'))
sys.path.insert(0,'.')
from qnu import arith as A
from qnu.qutrit_sim import Circuit, SUM, SUM_DAG
from r8_counts import apply, bal_digits, wrap, classify
Q=3**6
def p9_cost(C):
    """count non-Clifford single-qutrit diagonals; assert each is Clifford+T (diag(1,z9^a,z9^b), a+b=0 mod 3)."""
    n=0
    for op in C.ops:
        if len(op.targets)==1 and not op.controls and np.allclose(op.U,np.diag(np.diag(op.U))):
            ph=np.angle(np.diag(op.U))/(2*np.pi); ph=(ph-ph[0])*9
            assert np.allclose(ph,np.round(ph),atol=1e-7),ph
            a,b=int(round(ph[1]))%9,int(round(ph[2]))%9
            assert (a+b)%3==0,(a,b)
            if a%3: n+=1
    return n
def horner(x,y,t,k,inv=False):   # |x,y,t> -> |x,y,t +- xy>
    C=A.multiplexed_shift(lambda u,v:(u*v)%3,[x,y],t,k,label='Horner')
    return C.inverse() if inv else C
H=horner(0,1,2,3); print('Horner via our phase-poly synthesis:',classify(H)[:1],'SUM; P9 =',p9_cost(H))
def tc2(a,b,t,p,k,inv=False):    # t += c2(a,b), scratch p clean
    C=Circuit(k)
    C.extend(horner(a,b,p,k)); C.gate(SUM,[a,b]); C.extend(horner(p,b,t,k,inv=True)); C.gate(SUM_DAG,[a,b]); C.extend(horner(a,b,p,k,inv=True))
    return C.inverse() if inv else C
def tc3_8h(a,b,c,t,p,k):         # LITERATURE.md recipe, 8 Horners
    C=Circuit(k)
    C.extend(horner(a,b,p,k)); C.extend(horner(p,c,t,k)); C.extend(horner(b,c,p,k)); C.extend(horner(c,a,p,k))
    C.gate(SUM,[a,c]).gate(SUM,[b,c]); C.extend(horner(p,c,t,k,inv=True)); C.gate(SUM_DAG,[a,c]).gate(SUM_DAG,[b,c])
    C.extend(horner(c,a,p,k,inv=True)); C.extend(horner(b,c,p,k,inv=True)); C.extend(horner(a,b,p,k,inv=True))
    return C
def tc3_2half(a,b,c,t,p,k):      # referee: c3 = c2(a,b) + c2(a+b,c) -> 6 Horners
    C=Circuit(k)
    C.extend(tc2(a,b,t,p,k)); C.gate(SUM,[a,b]); C.extend(tc2(b,c,t,p,k)); C.gate(SUM_DAG,[a,b]); return C
def check(C,m,f,k):
    D=3**k; ok=True
    for x in itertools.product(range(3),repeat=m):
        for t in range(3):
            lv=list(x)+[t,0]; psi=np.zeros(D,complex); psi[np.ravel_multi_index(lv,(3,)*k)]=1
            out=apply(C,k,psi.reshape((3,)*k+(1,))).reshape(D)
            exp=list(x)+[(t+f(*x))%3,0]
            ok&=abs(out[np.ravel_multi_index(exp,(3,)*k)]-1)<1e-9
    return ok
for name,C,m,f in (('Tc2 (3 Horner)',tc2(0,1,2,3,4),2,A.bt_carry),('Tc3 (8 Horner, LITERATURE)',tc3_8h(0,1,2,3,4,5),3,A.bt_carry),
                   ('Tc3 (2 x Tc2 = 6 Horner)',tc3_2half(0,1,2,3,4,5),3,A.bt_carry)):
    k=4 if m==2 else 5
    print(f'{name}: exact on clean scratch={check(C,m,f,k)}  P9={p9_cost(C)}  SUM={classify(C)[0]}')
# full adders: arith 'fused' / 'half' layouts with Horner carries + 1 scratch
def adder(n,layout):
    a=list(range(n)); b=list(range(n,2*n)); anc=list(range(2*n,2*n+max(n-2,0))); p=2*n+max(n-2,0); k=p+1
    car={i:anc[i-1] for i in range(1,n-1)}; tgt=lambda i: car[i+1] if i+1<=n-2 else b[n-1]
    C=Circuit(k)
    def T3(i,inv=False):
        if i==0: sub=tc2(a[0],b[0],tgt(0),p,k)
        elif layout=='fused8': sub=tc3_8h(a[i],b[i],car[i],tgt(i),p,k)
        else: sub=tc3_2half(a[i],b[i],car[i],tgt(i),p,k)
        C.extend(sub.inverse() if inv else sub)
    for i in range(n-1): T3(i)
    C.gate(SUM,[a[n-1],b[n-1]])
    def fin(i):
        C.gate(SUM,[a[i],b[i]])
        if i>=1: C.gate(SUM,[car[i],b[i]])
    for i in range(n-2,-1,-1):
        if i+1<=n-2: fin(i+1); T3(i,inv=True)
    if n>=2: fin(0)
    return C,k,len(anc)+1
rng=np.random.default_rng(1)
for layout in ('fused8','half6'):
    for n in (2,3,4,5,6):
        C,k,na=adder(n,layout); P=p9_cost(C); S=classify(C)[0]
        form=(64*n-136) if layout=='fused8' else (48*n-96)
        # simulate: exhaustive for n<=3, random 60 inputs for n=4 (k=11); skip n>=5
        if n<=4:
            pairs=[(z1,z2) for z1 in range(-(3**n-1)//2,(3**n-1)//2+1) for z2 in range(-(3**n-1)//2,(3**n-1)//2+1)]
            if n==4: pairs=[pairs[i] for i in rng.choice(len(pairs),40,replace=False)]
            D=3**k; bad=0
            for chunk in range(0,len(pairs),100):
                pc=pairs[chunk:chunk+100]; psi=np.zeros((D,len(pc)),complex)
                for j,(z1,z2) in enumerate(pc):
                    psi[np.ravel_multi_index(bal_digits(z1,n)+bal_digits(z2,n)+[0]*(k-2*n),(3,)*k),j]=1
                out=apply(C,k,psi.reshape((3,)*k+(len(pc),))).reshape(D,len(pc))
                for j,(z1,z2) in enumerate(pc):
                    e=np.ravel_multi_index(bal_digits(z1,n)+bal_digits(wrap(z1+z2,n),n)+[0]*(k-2*n),(3,)*k)
                    bad+=abs(out[e,j]-1)>1e-9
            sim=f'checked {len(pairs)} inputs, wrong={bad}'
        else: sim='(not simulated)'
        print(f'{layout} n={n}: P9={P} formula={form if n>=3 else "-"} SUM={S} qutrits={k} ancillas(incl scratch)={na} {sim}')
