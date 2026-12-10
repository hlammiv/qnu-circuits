"""Block-diagonal (total-momentum) evolution paths agree with the reference paths.

The reference implementations below are verbatim copies of the pre-optimisation
algorithms (full dense eigh, per-component loop, dense Trotter product), so every
optimised path is checked against the original numerics to <= 1e-10.
"""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from qnu import DenseTooLargeError
from qnu import hamiltonians as HM
from qnu import evolution as EV

from conftest import spmax

TOL = 1e-10


# ----------------------------------------------------------------------------- references
def _ref_eig(H):
    """Full dense eigh (the pre-optimisation exact_U algorithm)."""
    Hd = H.toarray() if sp.issparse(H) else np.asarray(H)
    return np.linalg.eigh(Hd)


def _ref_U(eig, t):
    w, V = eig
    return (V * np.exp(-1j * w * t)) @ V.conj().T


def _ref_exact_U(H, t):
    return _ref_U(_ref_eig(H), t)


def _ref_blockwise_expm(H, t):
    Hs = sp.csr_matrix(H)
    n = Hs.shape[0]
    ncomp, lab = connected_components(abs(Hs) + abs(Hs).T, directed=False)
    U = sp.lil_matrix((n, n), dtype=complex)
    for c in range(ncomp):
        idx = np.flatnonzero(lab == c)
        w, V = np.linalg.eigh(Hs[idx][:, idx].toarray())
        U[np.ix_(idx, idx)] = (V * np.exp(-1j * w * t)) @ V.conj().T
    return U.tocsr()


def _ref_trotter_U(H_terms, t, n_steps, order):
    dt = t / n_steps
    step = None
    for k, frac in EV._step_sequence(len(H_terms), order):
        Uk = _ref_exact_U(H_terms[k], frac * dt)
        step = Uk if step is None else Uk @ step
    return np.linalg.matrix_power(step, n_steps)


def _rand_fermion(n_sp, seed):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=n_sp ** 2) + 1j * rng.normal(size=n_sp ** 2)
    psi = HM.antisym_projector(n_sp) @ psi
    return psi / np.linalg.norm(psi)


# ----------------------------------------------------------------------------- structure
def test_block_structure_is_momentum_conserving(ops11, m11):
    H = ops11["H_full"]
    comps = EV.block_structure(H)
    allidx = np.sort(np.concatenate(comps))
    assert np.array_equal(allidx, np.arange(H.shape[0]))
    Zx, Zy = (np.real(Z.diagonal()) for Z in HM.total_momentum_ops(m11))
    for c in comps:
        assert np.ptp(Zx[c]) == 0 and np.ptp(Zy[c]) == 0      # one Z per block
    assert max(len(c) for c in comps) <= 9 * 10                  # 11-mode grid: <= 10 pairs per Z
    # union structure of several terms is coarser than (or equal to) each
    assert len(EV.block_structure(ops11["H_kin"], ops11["H_nunu"])) == len(comps)


# ----------------------------------------------------------------------------- 11 modes vs references
@pytest.mark.parametrize("name", ["H_full", "H_eff1_0", "H_nunu_notNO"])
def test_block_evolver_matches_dense_eigh_11(name, ops11, m11):
    H = ops11[name]
    psi = _rand_fermion(HM.n_single(m11), 4)
    times = [0.0, 0.4, 2.7, 13.0, 1e3]
    BE = EV.BlockEvolver(H)
    S = BE.evolve_times(psi, times)
    assert np.abs(S[0] - psi).max() == 0
    eig = _ref_eig(H)
    for k, t in enumerate(times):
        Uref = _ref_U(eig, t)
        assert np.abs(S[k] - Uref @ psi).max() < TOL
        assert np.abs(BE.dense_U(t) - Uref).max() < TOL
        assert spmax(BE.U(t) - Uref) < TOL
    # any order / negative times are fine for the class itself
    S2 = BE.evolve_times(psi, [-1.5, 0.4])
    assert np.abs(S2[0] - _ref_U(eig, -1.5) @ psi).max() < TOL
    assert np.abs(S2[1] - S[1]).max() < 1e-13


@pytest.mark.parametrize("name", ["H_nunu", "H_eff1_1"])
def test_exact_U_methods_agree(name, ops11):
    H = ops11[name]
    Uref = EV.exact_U(H, 4.1, method="eigh")            # the old algorithm, verbatim
    assert np.abs(Uref - _ref_exact_U(H, 4.1)).max() < 1e-14
    for method in ("auto", "blocks"):
        assert np.abs(EV.exact_U(H, 4.1, method=method) - Uref).max() < TOL
    with pytest.raises(ValueError):
        EV.exact_U(H, 1.0, method="nope")


def test_blockwise_expm_matches_reference(ops11):
    for name in ("H_kin", "H_nunu", "H_full", "H_eff1_0.3"):
        H = ops11[name]
        U = EV.blockwise_expm(H, 0.9)
        assert U.has_canonical_format
        assert spmax(U - _ref_blockwise_expm(H, 0.9)) < TOL


def test_trotter_error_state_matches_expm_reference(ops11, m11):
    terms = [ops11["H_kin"], ops11["H_nunu"]]
    psi = _rand_fermion(HM.n_single(m11), 12)
    a = EV.trotter_evolve(terms, psi, 2.0, 8, 2)
    ref = float(np.linalg.norm(a - EV.evolve(terms[0] + terms[1], psi, 2.0)))
    assert abs(EV.trotter_error(terms, 2.0, 8, 2, psi=psi) - ref) < TOL


def test_evolve_times_blocks_vs_expm(ops11, m11):
    psi = _rand_fermion(HM.n_single(m11), 7)
    H = ops11["H_full"]
    times = [0.0, 0.0, 0.4, 1.1, 2.7, 9.0]
    a = EV.evolve_times(H, psi, times)
    b = EV.evolve_times(H, psi, times, method="blocks")
    assert np.abs(a - b).max() < TOL
    assert np.abs(b[0] - psi).max() == 0 and np.abs(b[1] - psi).max() == 0
    assert np.abs(EV.evolve(H, psi, 2.7, method="blocks") - EV.evolve(H, psi, 2.7)).max() < TOL
    for m in ("expm", "blocks"):
        with pytest.raises(ValueError):
            EV.evolve_times(H, psi, [1.0, 0.5], method=m)
        with pytest.raises(ValueError):
            EV.evolve_times(H, psi, [-1.0, 0.5], method=m)
    with pytest.raises(ValueError):
        EV.evolve_times(H, psi, [1.0], method="nope")
    with pytest.raises(ValueError):
        EV.evolve(H, psi, 1.0, method="nope")


@pytest.mark.parametrize("order,n", [(1, 16), (2, 5)])
def test_trotter_blocks_match_dense_reference(order, n, ops11):
    terms = [ops11["H_kin"], ops11["H_nunu"]]
    Uref = _ref_trotter_U(terms, 2.0, n, order)
    assert np.abs(EV.trotter_U(terms, 2.0, n, order) - Uref).max() < TOL
    eref = float(np.linalg.norm(Uref - _ref_exact_U(terms[0] + terms[1], 2.0), 2))
    assert abs(EV.trotter_error(terms, 2.0, n, order) - eref) < TOL


def test_trotter_three_terms_mixed_structure(ops11, m11, P03):
    """Terms with different block structures (H_kin per mode, H_nunu per Z): the
    common (union) structure is used."""
    hk1 = HM.h_kin_1(m11, P03)
    I = sp.identity(hk1.shape[0], dtype=complex, format="csr")
    terms = [sp.kron(hk1, I, format="csr"), sp.kron(I, hk1, format="csr"), ops11["H_nunu"]]
    Uref = _ref_trotter_U(terms, 1.3, 4, 2)
    assert np.abs(EV.trotter_U(terms, 1.3, 4, 2) - Uref).max() < TOL


def test_non_hermitian_rejected(ops11):
    H = ops11["H_full"].tolil()
    H[0, 5] += 1e-3
    H = H.tocsr()
    with pytest.raises(ValueError):
        EV.BlockEvolver(H)
    with pytest.raises(ValueError):
        EV.exact_U(H, 1.0)
    with pytest.raises(ValueError):
        EV.trotter_U([H, ops11["H_nunu"]], 1.0, 2)


def test_csy_dense_path_equals_blocks(m11):
    """The CSY regression's hand-written dense eigh path == BlockEvolver at t = 1e4."""
    p = HM.Params.csy(1e3, 1.0)
    psi = _rand_fermion(HM.n_single(m11), 9)
    for H in (HM.H_eff1(m11, p, 0.0), HM.H_full(m11, p)):
        times = 1e3 * np.array([0.4, 4.0, 10.0])
        S = EV.BlockEvolver(H).evolve_times(psi, times)
        eig = _ref_eig(H)
        for k, t in enumerate(times):
            assert np.abs(S[k] - _ref_U(eig, t) @ psi).max() < TOL


# ----------------------------------------------------------------------------- guards, 28 modes
def test_guards_kept_on_28_modes(m28, P03):
    Hk, Hn = HM.H_kin(m28, P03), HM.H_nunu(m28, P03)
    H = (Hk + Hn).tocsr()
    BE = EV.BlockEvolver(H)                                  # blocks are small: allowed
    assert max(BE.block_sizes) <= 9 * 28 and sum(BE.block_sizes) == 7056
    with pytest.raises(DenseTooLargeError):
        BE.dense_U(0.1)
    with pytest.raises(DenseTooLargeError):
        EV.exact_U(H, 0.1, method="blocks")
    with pytest.raises(DenseTooLargeError):
        EV.trotter_U([Hk, Hn], 0.1, 2)
    with pytest.raises(DenseTooLargeError):
        EV.trotter_error([Hk, Hn], 0.1, 2)
    # a single huge block is still refused per block
    big = sp.diags(np.ones(5000 - 1), 1, shape=(5000, 5000), format="csr")
    with pytest.raises(DenseTooLargeError):
        EV.BlockEvolver(big + big.T)


def test_28_modes_blocks_vs_expm(m28, P03):
    psi = _rand_fermion(HM.n_single(m28), 2)
    for H in (HM.H_full(m28, P03), HM.H_eff1(m28, P03, 0.3)):
        times = [0.0, 0.7, 3.0]
        a = EV.evolve_times(H, psi, times)
        b = EV.evolve_times(H, psi, times, method="blocks")
        assert np.abs(a - b).max() < TOL
    Hn = HM.H_nunu(m28, P03)
    a = EV.BlockEvolver(Hn).evolve(psi, 1.3)
    assert np.abs(a - EV.U_pair_rank1(m28, P03, 1.3) @ psi).max() < TOL


def test_28_modes_trotter_error_blockwise_allow_large(m28, P03):
    """allow_large=True on block-diagonal terms only forms the (small) blocks;
    the operator error bounds the state error."""
    Hk, Hn = HM.H_kin(m28, P03), HM.H_nunu(m28, P03)
    psi = _rand_fermion(HM.n_single(m28), 3)
    e_op = EV.trotter_error([Hk, Hn], 0.5, 4, 2, allow_large=True)
    e_st = EV.trotter_error([Hk, Hn], 0.5, 4, 2, psi=psi)
    assert 0 < e_st <= e_op + 1e-12


# ----------------------------------------------------------------------------- 35 modes (slow)
@pytest.mark.slow
def test_35_modes_blocks_vs_expm(m35, P03):
    psi = _rand_fermion(HM.n_single(m35), 8)
    H = HM.H_full(m35, P03)
    times = [0.0, 0.5, 2.0]
    a = EV.evolve_times(H, psi, times)
    b = EV.evolve_times(H, psi, times, method="blocks")
    assert np.abs(a - b).max() < TOL
    Hn = HM.H_nunu(m35, P03, dE_tol=0.3)
    U = EV.blockwise_expm(Hn, 0.9)
    assert np.abs(U @ psi - EV.U_pair_rank1(m35, P03, 0.9, dE_tol=0.3) @ psi).max() < TOL
