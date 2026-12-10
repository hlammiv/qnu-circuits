import numpy as np, itertools
def perm(f):
    M=np.zeros((9,9))
    for a,b in itertools.product(range(3),repeat=2):
        x,y=f(a,b); M[3*x+y,3*a+b]=1
    return M
cx_10=perm(lambda a,b:((a+(b==2))%3,b))   # control wire1=b (value 2), target wire0=a
cx_01=perm(lambda a,b:(a,(b+(a==2))%3))
for inv in (False,True):
    A=cx_10.T if inv else cx_10; B=cx_01.T if inv else cx_01
    U=perm(lambda a,b:(b,a))@A@B@A@B@A
    S=perm(lambda a,b:{(0,1):(1,0),(1,0):(0,1)}.get((a,b),(a,b)))
    # what does it do?
    moved=[(a,b,divmod(int(np.argmax(U[:,3*a+b])),3)) for a,b in itertools.product(range(3),repeat=2) if np.argmax(U[:,3*a+b])!=3*a+b]
    print('inverse C(X)' if inv else 'C(X)', 'equals S01,10:',np.allclose(U,S),' moved:',moved)
X=np.roll(np.eye(3),1,axis=0); I=np.eye(3)
SUM12=perm(lambda a,b:(a,(a+b)%3)); SUM21=perm(lambda a,b:((a+b)%3,b))
S0110=perm(lambda a,b:{(0,1):(1,0),(1,0):(0,1)}.get((a,b),(a,b)))
S0022=SUM12.T@np.kron(X.T,I)@S0110@np.kron(X,I)@SUM12
print('S00,22 identity:',np.allclose(S0022,perm(lambda a,b:{(0,0):(2,2),(2,2):(0,0)}.get((a,b),(a,b)))))
L0S01=SUM21.T@np.kron(X.T,X.T)@S0022@np.kron(X,X)@SUM21
# Lambda_0(S01) with control on wire 2 (b), target wire 1 (a)  [SUM_{2,1}: control 2 -> target 1]
print('Lambda_0(S01) identity (ctrl b, tgt a):',np.allclose(L0S01,perm(lambda a,b:((1-a) if (b==0 and a<2) else a,b))))
cands={'SUM12':SUM12,'SUM12dag':SUM12.T,'SUM21':SUM21,'SUM21dag':SUM21.T}
tg={'L0S01 ctrl b->tgt a':perm(lambda a,b:((1-a) if (b==0 and a<2) else a,b)),
    'L0S01 ctrl a->tgt b':perm(lambda a,b:(a,(1-b) if (a==0 and b<2) else b))}
for n1,P in cands.items():
    for n2,Q in cands.items():
        U=Q@np.kron(X.T,X.T)@S0022@np.kron(X,X)@P
        for nt,T in tg.items():
            if np.allclose(U,T): print(' Lambda_0(S01) =',n2,'(X^-1 X^-1) S00,22 (X X)',n1,'->',nt)
        if not any(np.allclose(U,T) for T in tg.values()) and n1=='SUM21' and n2=='SUM21dag':
            moved=[(a,b,divmod(int(np.argmax(U[:,3*a+b])),3)) for a,b in itertools.product(range(3),repeat=2) if np.argmax(U[:,3*a+b])!=3*a+b]
            print('  as written (SUM21 ... SUM21^-1) moves:',moved)
