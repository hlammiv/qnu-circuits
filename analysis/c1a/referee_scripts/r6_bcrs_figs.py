# Referee: verify Bocharov et al. Fig (LambdaLambda Z) and Fig (C_2(Z)) as transcribed from the LaTeX picture code.
import numpy as np, itertools
z9=np.exp(2j*np.pi/9); w=z9**3
X=np.roll(np.eye(3),1,axis=0); S12=np.eye(3)[[0,2,1]]; S02=np.eye(3)[[2,1,0]]
def op1(U,q,n): L=[np.eye(3)]*n; L[q]=U; M=L[0]
for_=None
def kron1(U,q,n):
    M=np.array([[1.]])
    for i in range(n): M=np.kron(M,U if i==q else np.eye(3))
    return M
def sumg(c,t,n,dag=False):
    D=3**n; M=np.zeros((D,D))
    for x in itertools.product(range(3),repeat=n):
        y=list(x); y[t]=(y[t]+(-1 if dag else 1)*x[c])%3
        M[np.ravel_multi_index(y,(3,)*n),np.ravel_multi_index(x,(3,)*n)]=1
    return M
def run(seq):
    U=np.eye(seq[0].shape[0],dtype=complex)
    for g in seq: U=g@U
    return U
for conv,P9 in (('diag(z9^-1,1,z9)',np.diag([z9**-1,1,z9])),('diag(1,z9,z9^2)',np.diag([1,z9,z9**2]))):
    i,j,k=0,1,2; n=3; Pd=P9.conj().T
    seq=[kron1(S12,k,n),kron1(X,k,n),sumg(j,k,n),sumg(i,k,n),sumg(k,i,n),sumg(k,j,n),
         kron1(P9,k,n),kron1(Pd,j,n),kron1(Pd,i,n),sumg(k,j,n,True),sumg(j,i,n),kron1(P9,i,n),kron1(X,i,n),kron1(S12,i,n),
         sumg(i,k,n,True),sumg(j,i,n,True),sumg(k,i,n,True),kron1(X.T,i,n)]
    U=run(seq); T=np.diag([w**(a*b*c) for a,b,c in itertools.product(range(3),repeat=3)])
    ov=np.trace(T.conj().T@U)/27
    d=np.diag(U); offdiag=np.abs(U-np.diag(d)).max()
    print('LLZ',conv,'diag?',offdiag<1e-9,'|overlap with w^{ijk}|=',round(abs(ov),6),
          ' #SUM=',sum(1 for g in seq if g.shape==(27,27) and np.allclose(np.abs(g),g) and not np.allclose(g,np.diag(np.diag(g))) and np.count_nonzero(g)==27 and not any(np.allclose(g,kron1(Y,q,3)) for Y in (X,X.T,S12) for q in range(3))))
    # C2(Z): control c (top, wire 0), target t (wire 1)
    n=2; c,t=0,1; Q=np.diag([1,1,w])
    seq=[kron1(Q,c,n),kron1(S02,c,n),kron1(P9,t,n),sumg(c,t,n),kron1(P9,t,n),sumg(c,t,n),kron1(P9,t,n),sumg(c,t,n),kron1(S02,c,n)]
    U=run(seq); d=np.diag(U)
    ratio=d/d[0]
    print('C2Z',conv,'diag?',np.abs(U-np.diag(d)).max()<1e-9,' phases/2pi*3 (rows c, cols t):',np.round(np.angle(ratio.reshape(3,3))/(2*np.pi)*3,4).tolist())
