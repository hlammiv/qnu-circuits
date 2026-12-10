# Di & Wei 2011 Fig. 11, read from the rendered PDF page 5; own implementation.
import numpy as np, itertools
def Ry(j,k,th):  # exp(-i th sigma_y^{(jk)}/2), sigma_y = -i|j><k| + i|k><j|
    U=np.eye(3,dtype=complex); c,s=np.cos(th/2),np.sin(th/2)
    U[j,j]=c;U[k,k]=c;U[j,k]=-s;U[k,j]=s; return U
def Xjk(j,k): U=np.eye(3,dtype=complex); U[[j,k]]=U[[k,j]]; return U
def on_t(U): return np.kron(np.eye(9),U)
def tcx(ctrl,U,val=1):  # wires: c1 (top)=0, c2 (middle)=1, target=2
    M=np.zeros((27,27),dtype=complex)
    for a,b in itertools.product(range(3),repeat=2):
        P=np.zeros((9,9)); P[3*a+b,3*a+b]=1
        M+=np.kron(P,U if (a,b)[ctrl]==val else np.eye(3))
    return M
q=np.pi/4
seq=[on_t(Ry(1,2,-q)),tcx(1,Xjk(1,2)),on_t(Ry(1,2,-q)),tcx(0,Xjk(1,2)),on_t(Ry(1,2,q)),tcx(1,Xjk(1,2)),on_t(Ry(1,2,q)),
     on_t(Ry(0,1,q)),tcx(1,Xjk(0,1)),on_t(Ry(0,1,q)),tcx(0,Xjk(0,1)),on_t(Ry(0,1,-q)),tcx(1,Xjk(0,1)),on_t(Ry(0,1,-q))]
U=np.eye(27,dtype=complex)
for g in seq: U=g@U
Xp=np.roll(np.eye(3),1,axis=0)
def ccx(S,v=(1,1)):
    T=np.zeros((27,27))
    for a,b in itertools.product(range(3),repeat=2):
        P=np.zeros((9,9));P[3*a+b,3*a+b]=1; T+=np.kron(P,S if (a,b)==v else np.eye(3))
    return T
for name,S in (('X+1',Xp),('X-1',Xp.T)):
    T=ccx(S); ov=np.trace(T.conj().T@U)/27
    print(name,'|Tr(T^dag U)|/27 =',round(abs(ov),12),' max|U - phase*T| =',np.abs(U-ov/abs(ov)*T).max() if abs(ov)>1e-9 else None)
print('global phase',np.round(U[0,0],6),' #TCX=',sum(1 for g in seq if not np.allclose(g,np.kron(np.eye(9),g[:3,:3]))),' #1q=',8)
# sensitivity: which direction convention matters? flip sign of Ry
seq2=[g if not np.allclose(g,np.kron(np.eye(9),g[:3,:3])) else np.kron(np.eye(9),g[:3,:3].T) for g in seq]
U2=np.eye(27,dtype=complex)
for g in seq2: U2=g@U2
print('with opposite Ry sign convention: overlap with CCX+1',abs(np.trace(ccx(Xp).T@U2))/27,' with CCX-1',abs(np.trace(ccx(Xp.T).T@U2))/27)
