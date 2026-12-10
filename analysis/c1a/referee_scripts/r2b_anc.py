# diag(1,z9^-1,z9^-1) on x exactly in Clifford+P9 with one clean ancilla: y+=x^2 ; T-type phase on y in {0,1}; y-=x^2
import sys, numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..', '..'))
from qnu import arith as A
from qnu.qutrit_sim import Circuit, circuit_unitary
z9=np.exp(2j*np.pi/9)
C=Circuit(2); sq=A.multiplexed_shift(lambda x:(x*x)%3,[0],1,2)
C.extend(sq); C.gate(np.diag([1,z9**-1,z9]),[1]); C.extend(sq.inverse())
U=circuit_unitary(C,2)
print('ancilla|0> block equals diag(1,z9^-1,z9^-1):',np.allclose(U[0::3,0::3],np.diag([1,z9**-1,z9**-1])),
      ' leak:',round(np.abs(U[1::3,0::3]).max()+np.abs(U[2::3,0::3]).max(),12))
n=0
for op in C.ops:
    if len(op.targets)==1 and np.allclose(op.U,np.diag(np.diag(op.U))):
        ph=(np.angle(np.diag(op.U))-np.angle(op.U[0,0]))/(2*np.pi)*9
        print('  phase gate z9-exponents',np.round(ph,4).tolist())
print('SUMs:',sum(1 for op in C.ops if len(op.targets)==2))
