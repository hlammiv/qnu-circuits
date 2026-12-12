"""One-body density matrix and CSY one-body entropies (qnu.observables).

Checks: gamma Hermitian with trace N and eigenvalues in [0, 1] (Pauli); the
first-quantized route equals the independent Fock-occupation route (fermionic
signs) on random sector states; a Slater determinant has gamma = rank-N
projector, S = log N, and S_AF = 0 for definite-flavor orbitals; a cat of two
disjoint Slater determinants has S = log 2N.
"""
import math

import numpy as np

from qnu import grid
from qnu import evolution as EV
from qnu import hamiltonians as HM
from qnu import nbody as NB
from qnu import observables as OB

TOL = 1e-12
M4 = grid.modes(2, True)            # 4 modes, 12 orbitals
M11 = grid.modes(3, True)


def _slater(orbs, n_sp):
    """Normalised antisymmetrised product of the columns orbs (n_sp, N)."""
    N = orbs.shape[1]
    psi = orbs[:, 0]
    for k in range(1, N):
        psi = np.kron(psi, orbs[:, k])
    return EV.apply_antisymmetrizer(psi, n_sp, N) * math.sqrt(math.factorial(N))


def test_random_sector_state_fq_equals_fock():
    rng = np.random.default_rng(1)
    for N in (2, 3):
        for Z in list(NB.sector_sizes(M4, N))[:6]:
            S = NB.sector_basis(M4, N, Z)
            c = rng.normal(size=S.dim) + 1j * rng.normal(size=S.dim)
            c /= np.linalg.norm(c)
            psi = NB.first_quantized_isometry(S) @ c
            g = OB.one_body_rdm(psi, 3 * len(M4), N)
            gf = OB.one_body_rdm_fock(c, S)
            assert np.abs(g - gf).max() < TOL, (N, Z)
            assert np.abs(g - g.conj().T).max() < TOL
            assert abs(np.trace(g) - N) < TOL
            ev = np.linalg.eigvalsh(g)
            assert ev.min() > -TOL and ev.max() < 1 + TOL
            e = OB.entropies(g, len(M4))
            assert e["offblock"] < TOL           # one momentum sector
            assert math.log(N) - TOL <= e["S"] <= math.log(3 * len(M4)) + TOL
            assert e["S_K"] <= e["S"] + TOL


def test_slater_determinant():
    rng = np.random.default_rng(2)
    n_sp, N = 3 * len(M4), 3
    A = rng.normal(size=(n_sp, n_sp)) + 1j * rng.normal(size=(n_sp, n_sp))
    U, _ = np.linalg.qr(A)
    g = OB.one_body_rdm(_slater(U[:, :N], n_sp), n_sp, N)
    assert np.abs(g @ g - g).max() < 1e-10                 # projector
    assert abs(np.trace(g) - N) < 1e-10
    assert abs(OB.entropies(g, len(M4))["S"] - math.log(N)) < 1e-10


def test_definite_flavor_basis_state_and_batch():
    M = len(M11)
    n_sp, N = 3 * M, 3
    orbs = [1, 3 + M, 7 + 2 * M]                            # distinct modes, e / mu / tau
    E = np.eye(n_sp)
    psi = _slater(E[:, orbs], n_sp)
    e = OB.entropies(OB.one_body_rdm(psi, n_sp, N), M)
    assert abs(e["S"] - math.log(N)) < TOL and abs(e["S_K"] - math.log(N)) < TOL
    assert abs(e["S_AF"]) < TOL
    assert abs(e["S_F"] - math.log(3)) < TOL                # one of each flavor
    # batch interface and a cat of two disjoint Slater determinants: S = log 2N
    psi2 = _slater(E[:, [0, 2, 5]], n_sp)
    cat = (psi + psi2) / math.sqrt(2)
    gb = OB.one_body_rdm(np.stack([psi, cat], axis=1), n_sp, N)
    assert gb.shape == (2, n_sp, n_sp)
    assert np.abs(gb[0] - OB.one_body_rdm(psi, n_sp, N)).max() < TOL
    assert abs(OB.entropies(gb[1], M)["S"] - math.log(2 * N)) < TOL


def test_flavor_rotated_orbitals():
    """(e + mu)/sqrt2 in each of N distinct modes: pure flavor per mode
    (S_AF = 0, Sbar = 0) and pure flavor-traced rho^F (S_F = 0)."""
    M = len(M4)
    n_sp, N = 3 * M, 3
    V = np.zeros((n_sp, N))
    for k, m in enumerate([0, 1, 3]):
        V[m, k] = V[M + m, k] = 1 / math.sqrt(2)
    e = OB.entropies(OB.one_body_rdm(_slater(V, n_sp), n_sp, N), M)
    assert abs(e["S"] - math.log(N)) < TOL and abs(e["S_AF"]) < TOL and abs(e["S_F"]) < TOL
    assert np.nanmax(np.abs(e["Sbar"])) < TOL
    assert np.isnan(e["Sbar"][2])                            # empty mode


def test_exact_evolution_n3_one_sector():
    """Exact evolution of a basis state (N = 3, 11 modes): both routes agree
    and S starts at log 3 and grows."""
    P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
    M = len(M11)
    occ = (1, 2, 3)
    Z = tuple(int(x) for x in np.sum([M11[o] for o in occ], axis=0))
    H, S = NB.sector_H(M11, P, 3, Z)
    c0 = S.basis_state(occ)
    Q = NB.first_quantized_isometry(S)
    from scipy.sparse.linalg import expm_multiply
    vals = []
    for t in (0.0, 1.0):
        c = expm_multiply(-1j * t * H, c0)
        g = OB.one_body_rdm(Q @ c, 3 * M, 3)
        assert np.abs(g - OB.one_body_rdm_fock(c, S)).max() < 1e-12
        vals.append(OB.entropies(g, M)["S"])
    assert abs(vals[0] - math.log(3)) < TOL and vals[1] > vals[0] + 1e-3
