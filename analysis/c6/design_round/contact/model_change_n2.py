import os
"""Check C (N=2, dense): cost of dropping the helicity projector.
Weyl-lifted model H_W (both helicities, h_minus = -|p| | +|p| | +50) vs the exact CSY model on the same
full twisted lattice, H_P = (P_h x P_h) H_W (P_h x P_h).  Both on the antisymmetric subspace.
Reports max over t in [0, Tmax] of wrong-helicity population and infidelity, and the
difference in mean electron-flavor number."""
import sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import n3_contact_trotter as C
from qnu import hamiltonians as HM

d1 = C.d1
I1 = np.eye(d1)
SW = np.zeros((d1 * d1,) * 2)
for a in range(d1):
    for b in range(d1):
        SW[b * d1 + a, a * d1 + b] = 1
PA = (np.eye(d1 * d1) - SW) / 2
Ph = C.helicity_proj(); P2 = np.kron(Ph, Ph)
ne1 = np.zeros((d1, d1))
for m in range(C.M):
    for s in range(2):
        ne1[(m * 2 + s) * 3, (m * 2 + s) * 3] = 1
NE = np.kron(ne1, I1) + np.kron(I1, ne1)
rng = np.random.default_rng(3)

for mu in (0.05, 0.01):
    params = HM.Params(mu=mu)
    h2 = C.pair_h(params)
    for hm in ("weyl", "plus", "big"):
        h1 = C.one_body(params, hm)
        HW = np.kron(h1, I1) + np.kron(I1, h1) + h2
        HP = P2 @ HW @ P2
        eW, vW = np.linalg.eigh(HW); eP, vP = np.linalg.eigh(HP)
        # initial: (a) e at p_a, mu-flavor at p_b, positive helicity, antisymmetrized; (b) random physical
        def basis(m, a):
            c, _ = C.chi(C.ps[m]); v = np.zeros(d1, complex)
            for s in range(2):
                v[(m * 2 + s) * 3 + a] = c[s]
            return v
        psiA = PA @ np.kron(basis(1, 0), basis(5, 1)); psiA /= np.linalg.norm(psiA)
        r = rng.normal(size=d1 * d1) + 1j * rng.normal(size=d1 * d1)
        psiB = PA @ P2 @ r; psiB /= np.linalg.norm(psiB)
        for lab, psi in (("e/mu pair", psiA), ("random", psiB)):
            cW = vW.conj().T @ psi; cP = vP.conj().T @ psi
            mx_leak = mx_inf = mx_dne = 0.0
            for t in np.linspace(0, 50, 501):
                a = vW @ (np.exp(-1j * eW * t) * cW); b = vP @ (np.exp(-1j * eP * t) * cP)
                mx_leak = max(mx_leak, 1 - np.linalg.norm(P2 @ a) ** 2)
                mx_inf = max(mx_inf, 1 - abs(np.vdot(b, a)) ** 2)
                mx_dne = max(mx_dne, abs(np.vdot(a, NE @ a).real - np.vdot(b, NE @ b).real))
            print(f"mu={mu:5.3f} h_minus={hm:5s} {lab:10s}: max_t<=50 wrong-helicity pop {mx_leak:.2e}, "
                  f"infidelity {mx_inf:.2e}, |d<N_e>| {mx_dne:.2e}")
