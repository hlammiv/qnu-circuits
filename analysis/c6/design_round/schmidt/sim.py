"""N=3 (and 4) first-quantized Trotter: leak out of the antisymmetric space and error vs exact.
Schemes (first order, one step = kinetic (exact one-body) then interaction factors):
  PAIR   : prod_{i<j} exp(-i dt h_ij), h = 2 mu G (x) Pi_sym          (current plan)
  PAIR1  : same with h' = 2 mu G (x) 1 (flavor dropped)
  SCHMIDT: prod_a exp(-i dt O_a), O_a = sum_{i<j} c_a B_a^i B_a^j      (h' Schmidt groups)
  TWIRL  : prod_{k,g} exp(-i dt O_{k,g}), 3 rank-2 groups per twirl point
"""
import sys, time, itertools, math
from groups import *
import scipy.sparse.linalg as spla
from qnu import nbody

def apply_1body(psi, U, N, n):
    for ax in range(N):
        psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [ax])), 0, ax)
    return psi

def group_step(psi, R, phi, dt, N, M):
    """exp(-i dt sum_{i<j} phi(k_i,k_j)) in basis R (x) 1_flavor; psi shape (3,M)*N flattened as tensor"""
    n = 3 * M
    Rf = np.kron(np.eye(3), R)
    psi = apply_1body(psi, Rf.conj().T, N, n)
    # phase tensor over momentum indices
    ph = np.zeros((M,) * N)
    for i, j in itertools.combinations(range(N), 2):
        sh = [1] * N; sh[i] = M; sh[j] = M
        ph = ph + phi.reshape(sh) if i < j else ph
    ph = np.exp(-1j * dt * ph)
    # broadcast over flavors: index s = a*M + m
    psi = psi.reshape(sum([[3, M] for _ in range(N)], []))
    sh = sum([[1, M] for _ in range(N)], [])
    psi = psi * ph.reshape(sh)
    psi = psi.reshape((n,) * N)
    return apply_1body(psi, Rf, N, n)

def pair_step(psi, Up, dt, N, n):
    """Up: n^2 x n^2 pair unitary; apply to each pair i<j in lexicographic order."""
    for i, j in itertools.combinations(range(N), 2):
        Ut = Up.reshape(n, n, n, n)
        psi = np.tensordot(Ut, psi, axes=([2, 3], [i, j]))
        psi = np.moveaxis(psi, [0, 1], [i, j])
    return psi

def antisymmetrize(psi, N):
    out = np.zeros_like(psi)
    for pm in itertools.permutations(range(N)):
        inv = sum(1 for a in range(N) for b in range(a + 1, N) if pm[a] > pm[b])
        out += (-1) ** inv * np.transpose(psi, pm)
    return out / math.factorial(N)

def leak(psi, N):
    a = antisymmetrize(psi, N)
    return float(np.vdot(psi, psi).real - np.vdot(a, a).real)

def run(zmax, flux, params, N, dts, T, aA, LA, nstates=2, schemes=('PAIR', 'PAIR1', 'SCHMIDT', 'TWIRL'),
        dE_tol=None, ell=None, seed=0):
    modes = grid.modes(zmax, flux=flux); M = len(modes); n = 3 * M
    pref = 2 * params.mu
    G = mom_G(modes, dE_tol)
    # pair operators
    h = HM.H_nunu(modes, params, dE_tol=dE_tol).toarray()
    assert np.allclose(h, h.conj().T)
    # check h = 2mu G (x) Pi_sym in our index order (s1,s2)=(a1 M+m1, a2 M + m2)
    h1 = np.kron(np.eye(3), np.eye(M))
    hp = np.einsum('pqrs,ab,cd->apcqbrds', pref * G.reshape(M, M, M, M), np.eye(3), np.eye(3)).reshape(n * n, n * n)
    PA = HM.antisym_projector(n).toarray()
    print(f"  M={M}: |h P_A - h' P_A| = {abs(h @ PA - hp @ PA).max():.1e}  |h - h'| = {abs(h-hp).max():.2f}")
    from scipy.linalg import expm
    hk = HM.h_kin_1(modes, params).toarray()
    # exact N-body H
    Hs = nbody.first_quantized_H(modes, params, N, dE_tol=dE_tol)
    gS = groups_schmidt(G, M, pref) if 'SCHMIDT' in schemes else None
    if ell is None: ell = ell_A(modes, aA)
    gX, _ = groups_twirl(modes, pref, ell, LA) if 'TWIRL' in schemes else (None, None)
    rng = np.random.default_rng(seed)
    states = []
    for s in range(nstates):
        psi = rng.normal(size=(n,) * N) + 1j * rng.normal(size=(n,) * N)
        psi = antisymmetrize(psi, N); psi /= np.linalg.norm(psi); states.append(psi)
    ref = [spla.expm_multiply(-1j * T * Hs, p.ravel()).reshape((n,) * N) for p in states]
    res = {}
    for dt in dts:
        nst = int(round(T / dt))
        Uk = expm(-1j * dt * hk)
        for sch in schemes:
            t0 = time.time()
            if sch == 'PAIR': Up = expm(-1j * dt * h)
            if sch == 'PAIR1': Up = expm(-1j * dt * hp)
            errs, lks = [], []
            for psi0, pr in zip(states, ref):
                psi = psi0.copy(); lk1 = None
                for st in range(nst):
                    psi = apply_1body(psi, Uk, N, n)
                    if sch in ('PAIR', 'PAIR1'): psi = pair_step(psi, Up, dt, N, n)
                    else:
                        for R, phi in (gS if sch == 'SCHMIDT' else gX):
                            psi = group_step(psi, R, phi, dt, N, M)
                    if st == 0: lk1 = leak(psi, N)
                lks.append((lk1, leak(psi, N))); errs.append(np.linalg.norm(psi - pr))
            res[(sch, dt)] = (np.mean(errs), np.mean([l[0] for l in lks]), np.mean([l[1] for l in lks]))
            print(f"  dt={dt:<6} steps={nst:4d} {sch:8s}: |psi-psi_exact|(T)={np.mean(errs):.3e}  "
                  f"leak^2 after 1 step={np.mean([l[0] for l in lks]):.2e}  leak^2(T)={np.mean([l[1] for l in lks]):.2e}"
                  f"  ({time.time()-t0:.1f}s)", flush=True)
    return res

if __name__ == '__main__':
    case = sys.argv[1]
    if case == 'small':
        for mu in [0.05, 0.3]:
            p = HM.Params(mu=mu)
            print(f"== N=3, 4 modes (zmax=1), mu={mu}, T=1.6")
            run(1, False, p, 3, [0.4, 0.2, 0.1, 0.05], 1.6, (4, 3), 5, nstates=3)
    if case == 'small4':
        p = HM.Params(mu=0.3)
        print("== N=4, 4 modes, mu=0.3, T=0.8")
        run(1, False, p, 4, [0.4, 0.2, 0.1], 0.8, (4, 3), 5, nstates=2)
    if case == 'eleven':
        p = HM.Params(mu=float(sys.argv[2]) if len(sys.argv) > 2 else 0.05)
        print(f"== N=3, 11 modes, mu={p.mu}, T=0.8")
        run(3, True, p, 3, [0.4, 0.2, 0.1], 0.8, (7, 10), 28, nstates=1)
    if case == 'elevenB':
        import importlib.util
        exec(open('additive.py').read().split("rng = np.random")[0].split("from common import *")[1])
        modes = grid.modes(3, flux=True); M = len(modes); S, C = sqfree_coords(modes)
        a = np.array([67, 63, 70, 75, 54]); L = 87
        ell = np.array([a[0]*z[0] + a[1]*z[1] + C[i] @ a[2:] for i, z in enumerate(modes)])
        G0 = mom_G(modes, 0.0)
        gx, _ = groups_twirl(modes, 1.0, ell, L)
        print("B(dE=0) twirl recon err", abs(recon(gx, M) - G0).max(), "groups", len(gx),
              "Schmidt rank groups", len(groups_schmidt(G0, M, 1.0)), flush=True)
        p = HM.Params(mu=float(sys.argv[2]) if len(sys.argv) > 2 else 0.05)
        print(f"== N=3, 11 modes, treatment B dE_tol=0, mu={p.mu}, T=0.8")
        run(3, True, p, 3, [0.4, 0.2, 0.1], 0.8, None, L, nstates=1, dE_tol=0.0, ell=ell)
    if case == 'elevenB03':
        p = HM.Params(mu=0.05)
        print("== N=3, 11 modes, treatment B dE_tol=0.3 (classes NOT additive -> no product twirl), mu=0.05, T=0.8")
        run(3, True, p, 3, [0.4, 0.2, 0.1], 0.8, None, 1, nstates=1, dE_tol=0.3, ell=np.zeros(11),
            schemes=('PAIR', 'SCHMIDT'))
