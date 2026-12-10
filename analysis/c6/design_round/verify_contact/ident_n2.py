# Independent N=2 check: compress the explicit position-space contact operator
# c sum_x n_x n_x (x) P_S (x) Pi_sym, c = 8 mu V, onto helicity-locked grid states and compare to qnu H_nunu.
import sys; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
import numpy as np
from qnu import grid
from qnu.hamiltonians import H_nunu, Params
P = Params(mu=0.05)
def chi(z):
    ph = np.arctan2(z[1], z[0]); return np.array([np.exp(-1j*ph), 1])/np.sqrt(2)
s = np.array([0,1,-1,0])/np.sqrt(2)   # singlet in |00>,|01>,|10>,|11>
for (zmax,flux) in [(3,True),(3,False),(5,False)]:
    modes = grid.modes(zmax,flux=flux); M=len(modes)
    if (zmax,flux)==(5,False): modes=[m for m in modes if m[0]**2+m[1]**2<=25]
    Hq = H_nunu(modes, P).tocsr(); n=3*M
    # flavor (0,0)->(0,0) block: Pi_sym=1 ; (0,1)->(1,0): Pi_sym=1/2
    idx00 = np.array([(0*M+a)*n+(0*M+b) for a in range(M) for b in range(M)])
    idx01 = np.array([(0*M+a)*n+(1*M+b) for a in range(M) for b in range(M)])
    idx10 = np.array([(1*M+a)*n+(0*M+b) for a in range(M) for b in range(M)])
    B00 = Hq[idx00][:,idx00].toarray(); B = Hq[idx10][:,idx01].toarray()
    for L in [9,13,27]:
        V=L*L; c=8*P.mu*V
        xs = np.array([(i,j) for i in range(L) for j in range(L)])
        pw = np.array([np.exp(2j*np.pi*(xs@np.array(z))/L)/L for z in modes])  # M x V
        A = (pw[:,None,:]*pw[None,:,:]).reshape(M*M, V)     # psi1(x)psi2(x)
        Sv = np.array([s@np.kron(chi(z1),chi(z2)) for z1 in modes for z2 in modes])
        Morb = c*(A.conj()@A.T)*np.outer(Sv.conj(), Sv)
        e00 = np.linalg.norm(Morb-B00)/np.linalg.norm(B00); e10=np.linalg.norm(Morb/2-B)/np.linalg.norm(B)
        print(f"M={M} L={L}: rel Frob err flavor00 {e00:.2e}, flavor01->10 {e10:.2e}, ||H||={np.linalg.norm(B00):.3f}")
