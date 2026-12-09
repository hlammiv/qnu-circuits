"""qnu.evolution: exact unitaries, rank-one pair evolution (notes eq:pair-evolution), Trotter scaling,
expm_multiply vs dense, guard and sparse paths on the 28- and 35-mode grids."""
import numpy as np
import pytest
import scipy.sparse as sp

from qnu import DenseTooLargeError, weights
from qnu import hamiltonians as HM
from qnu import evolution as EV

from conftest import spmax


def _rand_fermion(n_sp, seed):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=n_sp ** 2) + 1j * rng.normal(size=n_sp ** 2)
    psi = HM.antisym_projector(n_sp) @ psi
    return psi / np.linalg.norm(psi)


# ----------------------------------------------------------------------------- exact
def test_exact_U_basic(ops11):
    H = ops11["H_full"]
    U = EV.exact_U(H, 0.8)
    assert np.abs(U @ U.conj().T - np.eye(U.shape[0])).max() < 1e-12
    assert np.abs(EV.exact_U(H, 0.3) @ EV.exact_U(H, 0.5) - U).max() < 1e-12
    with pytest.raises(ValueError):
        EV.exact_U(np.array([[0, 1], [0, 0]]), 1.0)


def test_exact_U_guard(m28, P03):
    H28 = HM.H_full(m28, P03)
    assert H28.shape[0] == 7056
    with pytest.raises(DenseTooLargeError):
        EV.exact_U(H28, 1.0)


@pytest.mark.parametrize("name", ["H_full", "H_eff1_0.3", "H_nunu"])
def test_expm_multiply_vs_dense(name, ops11, m11):
    H = ops11[name]
    psi = _rand_fermion(HM.n_single(m11), 3)
    for t in (0.4, 2.7):
        assert np.abs(EV.evolve(H, psi, t) - EV.exact_U(H, t) @ psi).max() < 1e-10
    times = [0.0, 0.4, 1.1, 2.7]
    S = EV.evolve_times(H, psi, times)
    assert np.abs(S[0] - psi).max() == 0
    for k, t in enumerate(times):
        assert np.abs(S[k] - EV.exact_U(H, t) @ psi).max() < 1e-10
    with pytest.raises(ValueError):
        EV.evolve_times(H, psi, [1.0, 0.5])


def test_blockwise_expm(ops11):
    for name in ("H_kin", "H_nunu", "H_full"):
        H = ops11[name]
        assert spmax(EV.blockwise_expm(H, 0.9) - EV.exact_U(H, 0.9)) < 1e-11


def test_U_kin(ops11, m11, P03):
    Uk1 = EV.U_kin_1(m11, P03, 0.7)
    assert np.abs(Uk1 - EV.exact_U(HM.h_kin_1(m11, P03), 0.7)).max() < 1e-12
    assert np.abs(EV.U_kin(m11, P03, 0.7).toarray() - EV.exact_U(ops11["H_kin"], 0.7)).max() < 1e-11


# ----------------------------------------------------------------------------- rank-one pair unitary
@pytest.mark.parametrize("dE", [None, 0.0, 0.3, 1.0])
def test_U_pair_rank1_equals_expm(dE, m11, P03):
    Hn = HM.H_nunu(m11, P03, dE_tol=dE)
    for t in (0.37, 1.0, 5.3):
        U1 = EV.U_pair_rank1(m11, P03, t, dE_tol=dE)
        assert sp.issparse(U1)
        assert spmax(U1 - EV.U_pair(m11, P03, t, dE_tol=dE)) < 1e-10
        assert np.abs(U1.toarray() - EV.exact_U(Hn, t)).max() < 1e-10
    _, Wm, Dm = EV.U_pair_rank1(m11, P03, 1.0, dE_tol=dE, return_parts=True)
    assert spmax(Wm @ Wm.conj().T - sp.identity(Wm.shape[0])) < 1e-12


def test_householder_W_maps_reference_to_fhat(m11, P03):
    """W|B,0> = |B, fhat_B> exactly (per block, flavor identity)."""
    _, Wm, _ = EV.U_pair_rank1(m11, P03, 1.0, return_parts=True)
    M = len(m11)
    n = 3 * M
    mi = {z: i for i, z in enumerate(m11)}
    for b in weights.z_blocks(m11):
        if b.null:
            continue
        idx = np.array([mi[p] * n + mi[q] for p, q in b.pairs])     # flavor (e, e)
        col = Wm[:, idx[0]].toarray().ravel()
        assert np.abs(col[idx] - b.fhat).max() < 1e-13
        assert abs(np.linalg.norm(col) - 1) < 1e-13
    rng = np.random.default_rng(0)
    for k in (1, 2, 5):
        v = rng.normal(size=k) + 1j * rng.normal(size=k)
        v /= np.linalg.norm(v)
        Wb = EV._householder_to(v)
        assert np.abs(Wb[:, 0] - v).max() < 1e-14
        assert np.abs(Wb @ Wb.conj().T - np.eye(k)).max() < 1e-14


def test_pair_phase_uses_2mu_lambda(m11, P03):
    """Single non-null block: <fhat, ee| U |fhat, ee> = exp(-i 2 mu lambda t) (ee is flavor symmetric)."""
    b = next(b for b in weights.z_blocks(m11) if not b.null)
    M = len(m11)
    n = 3 * M
    mi = {z: i for i, z in enumerate(m11)}
    v = np.zeros(n * n, complex)
    for k, (p, q) in enumerate(b.pairs):
        v[mi[p] * n + mi[q]] = b.fhat[k]
    t = 0.77
    amp = np.vdot(v, EV.U_pair_rank1(m11, P03, t) @ v)
    assert abs(amp - np.exp(-1j * 2 * P03.mu * b.lam * t)) < 1e-12


# ----------------------------------------------------------------------------- single pair-term targets
def _hand_pair_term(modes, mu, t, pairs):
    """Independent dense 1 + (e^{-i 2 mu lam t} - 1) |fhat><fhat| (x) Pi_sym on the ordered product
    basis (a1*M+m1)*3M + (a2*M+m2), f from the 2D convention written out here."""
    M = len(modes)
    mi = {z: i for i, z in enumerate(modes)}
    fv = np.array([(np.exp(-1j * np.arctan2(p[1], p[0])) - np.exp(-1j * np.arctan2(q[1], q[0])))
                   / np.sqrt(2) for p, q in pairs])
    lam = float(np.sum(np.abs(fv) ** 2))
    v = np.zeros((M, M), complex)
    for (p, q), fd in zip(pairs, fv):
        v[mi[p], mi[q]] = np.conj(fd) / np.sqrt(lam)
    Pm = np.einsum("ij,kl->ijkl", v, v.conj())                       # [m1',m2',m1,m2]
    Pi = np.zeros((3, 3, 3, 3))
    for a in range(3):
        for b in range(3):
            Pi[a, b, a, b] += 0.5
            Pi[b, a, a, b] += 0.5
    Proj = np.einsum("ABab,CDcd->ACBDacbd", Pi, Pm).reshape(9 * M * M, 9 * M * M)
    phi = 2 * mu * lam * t
    return np.eye(9 * M * M) + (np.exp(-1j * phi) - 1) * Proj, lam, phi


@pytest.mark.parametrize("dE", [None, 0.3])
def test_pair_term_target_vs_hand_built(dE, m11, P03):
    t = 0.83
    blocks = [b for b in weights.z_blocks(m11) if not b.null]
    if dE is None:
        b = max(blocks, key=lambda bb: bb.size)
        ci, c = None, list(range(b.size))
    else:
        cand = [(bb, ci, c) for bb in blocks
                for ci, c in enumerate(weights.energy_classes(bb.energies, dE))
                if len(c) >= 2 and weights.class_vectors(bb, c)[0] > 1e-6]
        b, ci, c = max(cand, key=lambda x: len(x[2]))
    pairs = [b.pairs[i] for i in c]
    U, info = EV.pair_term_target(m11, P03, t, b.Z, ci, dE_tol=dE)
    Uh, lam, phi = _hand_pair_term(m11, P03.mu, t, pairs)
    assert len(pairs) >= 2 and lam > 0
    assert np.abs(U.toarray() - Uh).max() < 1e-12
    assert info["pairs"] == pairs and abs(info["lam"] - lam) < 1e-12 and abs(info["phi"] - phi) < 1e-12
    mi = {z: i for i, z in enumerate(m11)}
    assert list(info["m1"]) == [mi[p] for p, _ in pairs] and list(info["m2"]) == [mi[q] for _, q in pairs]
    # the generic (non-rank-one) path agrees
    key = b.Z if ci is None else (b.Z, ci)
    assert spmax(U - EV.U_pair(m11, P03, t, dE_tol=dE, blocks=[key])) < 1e-10


@pytest.mark.parametrize("dE", [None, 0.3])
def test_per_block_unitaries_compose_to_U_pair(dE, m11, P03):
    """Different (Z, class) terms act on disjoint subspaces: their product is the full U_pair."""
    t = 1.3
    keys = [(b.Z, ci) for b, ci, _ in HM.selected_classes(m11, dE)]
    Uprod = sp.identity(EV.U_pair(m11, P03, 0.0).shape[0], dtype=complex, format="csr")
    for k in keys:
        Uprod = (EV.U_pair_rank1(m11, P03, t, dE_tol=dE, blocks=[k]) @ Uprod).tocsr()
    assert spmax(Uprod - EV.U_pair_rank1(m11, P03, t, dE_tol=dE)) < 1e-12
    assert spmax(EV.U_pair_rank1(m11, P03, t, blocks=[]) - sp.identity(Uprod.shape[0])) == 0


def test_pair_term_target_errors(m11, P03):
    with pytest.raises(ValueError):
        EV.pair_term_target(m11, P03, 1.0, (2, 0), 0)                # cls needs dE_tol
    with pytest.raises(ValueError):
        EV.pair_term_target(m11, P03, 1.0, (9, 9))                   # not a block
    with pytest.raises(ValueError):
        EV.pair_term_target(m11, P03, 1.0, (2, 0), 99, dE_tol=0.0)   # class out of range
    U, info = EV.pair_term_target(m11, P03, 1.0, (6, 0))             # null block: (3,0)+(3,0) only
    assert info["lam"] == 0.0 and spmax(U - sp.identity(U.shape[0])) == 0


# ----------------------------------------------------------------------------- Trotter
@pytest.mark.parametrize("order", [1, 2])
def test_trotter_scaling(order, ops11):
    terms = [ops11["H_kin"], ops11["H_nunu"]]
    ns = [4, 8, 16, 32]
    errs = [EV.trotter_error(terms, 2.0, n, order) for n in ns]
    slope = np.polyfit(np.log(ns), np.log(errs), 1)[0]
    assert abs(slope + order) < 0.15, (slope, errs)
    assert all(e2 < e1 for e1, e2 in zip(errs, errs[1:]))


@pytest.mark.parametrize("order", [1, 2])
def test_trotter_statevector_matches_dense(order, ops11, m11):
    terms = [ops11["H_kin"], ops11["H_nunu"]]
    psi = _rand_fermion(HM.n_single(m11), 1)
    a = EV.trotter_U(terms, 2.0, 16, order) @ psi
    b = EV.trotter_evolve(terms, psi, 2.0, 16, order)
    assert np.abs(a - b).max() < 1e-11
    e_state = EV.trotter_error(terms, 2.0, 16, order, psi=psi)
    e_op = EV.trotter_error(terms, 2.0, 16, order)
    assert 0 < e_state <= e_op + 1e-12


def test_trotter_conventions():
    """Order 1 applies H_terms[0] first; order 2 is the symmetric Strang product; bad order raises."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4)); A = A + A.T
    B = rng.normal(size=(4, 4)); B = B + B.T
    dt = 0.3
    UA, UB = EV.exact_U(A, dt), EV.exact_U(B, dt)
    assert np.abs(EV.trotter_U([A, B], dt, 1, 1) - UB @ UA).max() < 1e-13
    UA2 = EV.exact_U(A, dt / 2)
    assert np.abs(EV.trotter_U([A, B], dt, 1, 2) - UA2 @ UB @ UA2).max() < 1e-13
    with pytest.raises(ValueError):
        EV.trotter_U([A, B], dt, 1, 3)


# ----------------------------------------------------------------------------- larger grids (sparse)
def test_28_modes_sparse_paths(m28, P03):
    n28 = HM.n_single(m28)
    psi = _rand_fermion(n28, 2)
    a = EV.U_pair_rank1(m28, P03, 1.3) @ psi
    b = EV.evolve(HM.H_nunu(m28, P03), psi, 1.3)
    c = EV.U_pair(m28, P03, 1.3) @ psi
    assert np.abs(a - b).max() < 1e-10 and np.abs(a - c).max() < 1e-10
    d = EV.evolve(HM.H_full(m28, P03), psi, 1.3)
    assert abs(np.linalg.norm(d) - 1) < 1e-10


@pytest.mark.slow
@pytest.mark.parametrize("dE", [0.3, None])
def test_35_modes_rank1_vs_expm_multiply(dE, m35, P03):
    """35-mode two-neutrino space, dim 11025 (statevector / sparse only)."""
    n35 = HM.n_single(m35)
    Hn = HM.H_nunu(m35, P03, dE_tol=dE)
    assert Hn.shape[0] == 11025
    rng = np.random.default_rng(5)
    psi = rng.normal(size=n35 ** 2) + 1j * rng.normal(size=n35 ** 2)
    psi /= np.linalg.norm(psi)
    a = EV.U_pair_rank1(m35, P03, 0.9, dE_tol=dE) @ psi
    b = EV.evolve(Hn, psi, 0.9)
    assert np.abs(a - b).max() < 1e-10


@pytest.mark.slow
def test_35_modes_full_and_trotter_statevector(m35, P03):
    n35 = HM.n_single(m35)
    psi = _rand_fermion(n35, 6)
    Hk, Hn = HM.H_kin(m35, P03), HM.H_nunu(m35, P03)
    with pytest.raises(DenseTooLargeError):
        EV.exact_U(Hk + Hn, 0.1)
    d = EV.evolve(Hk + Hn, psi, 0.5)
    assert abs(np.linalg.norm(d) - 1) < 1e-10
    e1 = EV.trotter_error([Hk, Hn], 0.5, 8, 2, psi=psi)
    e2 = EV.trotter_error([Hk, Hn], 0.5, 16, 2, psi=psi)
    assert 3.0 < e1 / e2 < 5.0
