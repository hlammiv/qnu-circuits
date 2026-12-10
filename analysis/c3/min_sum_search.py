"""C3a minimality search: can exp(-i theta Pi_sym) be built with fewer than 4
SUM gates plus arbitrary single-qutrit layers?  BFGS on the infidelity
1 - |Tr(W^dag U)|/9 over U = L_n SUM L_{n-1} ... SUM L_0 (every SUM in one
direction: direction and SUM vs SUM^dag are local-equivalent).  nSUM = 4 is the
calibration (must reach ~0).  Run from the repo root:
    bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=. python3 analysis/c3/min_sum_search.py'
Output: analysis/c3/min_sum_search.out
"""
import numpy as np
from qnu.qutrit_sim import SUM, exp_pi_sym
from scipy.optimize import minimize
from scipy.linalg import expm
rng=np.random.default_rng(1)
def u3(p):
    H=np.zeros((3,3),complex); iu=np.triu_indices(3,1)
    H[iu]=p[:3]+1j*p[3:6]; H=H+H.conj().T; H[np.diag_indices(3)]=p[6:9]
    return expm(1j*H)
def circ(p,ns):
    U=np.eye(9,dtype=complex)
    for l in range(ns+1):
        q=p[18*l:18*l+18]
        U=np.kron(u3(q[:9]),u3(q[9:]))@U
        if l<ns: U=SUM@U
    return U
def infid(p,ns,T): return 1-abs(np.trace(T.conj().T@circ(p,ns)))/9
for th in [0.83, 2.1]:
    T=exp_pi_sym(th)
    for ns in [2,3,4]:
        best=1
        for r in range({2: 30, 3: 15, 4: 15}[ns]):
            p0=rng.normal(size=18*(ns+1))
            res=minimize(infid,p0,args=(ns,T),method='BFGS',options={'maxiter':3000,'gtol':1e-10})
            best=min(best,res.fun)
            if best<1e-9: break
        print(f"theta={th} nSUM={ns}: best infidelity {best:.3g}", flush=True)
