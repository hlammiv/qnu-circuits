"""qnu.embedding: isometries, leakage, compare_on_physical (one and two neutrinos; statevector only)."""
import numpy as np
import pytest
import scipy.sparse as sp

from qnu import grid
from qnu import qutrit_sim as qs, embedding as emb

from conftest import GRIDS


@pytest.mark.parametrize("name", list(GRIDS))
def test_isometry_one(name):
    zmax, flux, M = GRIDS[name]
    ml = grid.modes(zmax, flux)
    n = grid.n_trits_needed(ml)
    V1 = emb.isometry_one(ml)
    assert V1.shape == (3 ** (1 + 2 * n), 3 * M)
    assert emb.register_qutrits(V1) == 1 + 2 * n
    assert abs(V1.conj().T @ V1 - sp.identity(3 * M)).max() == 0
    mi = grid.mode_index(ml)
    for j, lab in enumerate(emb.physical_basis(ml)):
        assert grid.register_decode(int(V1[:, j].nonzero()[0][0]), n) == lab
        assert emb.physical_index(*lab, ml, mi) == j
    assert np.array_equal(V1.tocsc().indices, grid.physical_indices(ml, n))   # row of column j
    with pytest.raises(ValueError):
        emb.default_n(ml, n - 1)
    assert emb.default_n(ml, n + 1) == n + 1


def test_isometry_two_11(m11):
    V1 = emb.isometry_one(m11)
    V2 = emb.isometry_two(m11)
    assert V2.shape == (3 ** 10, 33 ** 2)
    assert abs(V2.conj().T @ V2 - sp.identity(V2.shape[1], format="csr")).max() == 0
    assert abs(V2 - emb.isometry(m11, 2)).max() == 0
    # ordered product basis j1 * 3M + j2 with neutrino 1 most significant
    j1, j2 = 4, 30
    e = np.zeros(33 ** 2, complex)
    e[j1 * 33 + j2] = 1
    r = emb.embed_state(e, V2)
    rows = V1.tocsc().indices
    i1, i2 = rows[j1], rows[j2]
    assert r[i1 * 3 ** 5 + i2] == 1
    assert np.allclose(emb.extract_physical(r, V2), e)
    assert emb.leakage_of(r, V2) == 0


@pytest.fixture(scope="module")
def neg28(m28):
    n = grid.n_trits_needed(m28)
    kq = grid.qutrits_per_neutrino(n)
    sl = grid.register_slices(n)
    C = qs.Circuit(kq)
    for q in list(range(kq))[sl["zx"]] + list(range(kq))[sl["zy"]]:
        C.gate(qs.X12, [q], label=f"X12[{q}]")
    return C, n, kq


def test_negation_circuit_on_basis_states_28(m28, neg28):
    C, n, kq = neg28
    V1 = emb.isometry_one(m28)
    M = len(m28)
    mi = grid.mode_index(m28)
    for j, (a, z) in enumerate(emb.physical_basis(m28)):
        e = np.zeros(3 * M, complex)
        e[j] = 1
        out = C.apply(emb.embed_state(e, V1))
        assert emb.leakage_of(out, V1) == 0.0
        ph = emb.extract_physical(out, V1)
        assert abs(ph[emb.physical_index(a, (-z[0], -z[1]), m28, mi)] - 1) < 1e-14
    perm = grid.negation_permutation(n)
    psi = qs.random_state(kq, np.random.default_rng(0))
    assert np.abs(C.apply(psi) - qs.apply_permutation(psi, perm)).max() == 0
    assert np.abs(qs.Circuit(kq).permutation(perm).apply(psi) - C.apply(psi)).max() == 0


def test_negation_compare_and_leakage(m28, m11, neg28):
    C, _, _ = neg28
    V1 = emb.isometry_one(m28)
    M = len(m28)
    mi = grid.mode_index(m28)
    P = sp.lil_matrix((3 * M, 3 * M))
    for j, (a, z) in enumerate(emb.physical_basis(m28)):
        P[emb.physical_index(a, (-z[0], -z[1]), m28, mi), j] = 1
    P = P.tocsr()
    assert emb.compare_on_physical(C, P, V1, n_random_states=10, seed=3) < 1e-13
    assert emb.compare_on_physical(C, P.toarray(), V1, n_random_states=4) < 1e-13      # dense target
    assert emb.compare_on_physical(C.apply, lambda v: P @ v, V1, n_random_states=4) < 1e-13
    assert emb.leakage(C, emb.random_physical_states(3 * M, 5, 7), V1) == 0.0
    # the 11-mode flux grid is not closed under negation: full leakage must be detected
    V11 = emb.isometry_one(m11)
    lk = emb.leakage(C, np.eye(3 * len(m11)), V11, return_all=True)
    assert np.allclose(lk, 1.0)


@pytest.fixture(scope="module")
def two_nu(m11):
    V2 = emb.isometry_two(m11)
    kq1 = grid.qutrits_per_neutrino(grid.n_trits_needed(m11))
    M = len(m11)
    d1 = 3 * M
    idx = np.arange(d1 * d1)
    j1, j2 = idx // d1, idx % d1
    return dict(V2=V2, kq1=kq1, k2=2 * kq1, M=M, d1=d1, idx=idx, j1=j1, j2=j2)


def test_two_nu_flavor_exp_pi_sym(two_nu):
    """exp(-i th Pi_sym) on the two flavor qutrits (0, kq1) == physical flavor-symmetric phase."""
    T = two_nu
    th = 0.37
    C = qs.Circuit(T["k2"]).gate(qs.exp_pi_sym(th), [0, T["kq1"]])
    M, d1, j1, j2, idx = T["M"], T["d1"], T["j1"], T["j2"], T["idx"]
    a1, i1, a2, i2 = j1 // M, j1 % M, j2 // M, j2 % M
    swp = (a2 * M + i1) * d1 + (a1 * M + i2)
    Sf = sp.csr_matrix((np.ones(idx.size), (swp, idx)), shape=(d1 * d1,) * 2)
    I = sp.identity(d1 * d1, format="csr")
    Ut = I + (np.exp(-1j * th) - 1) * 0.5 * (I + Sf)
    assert emb.compare_on_physical(C, Ut, T["V2"], n_random_states=6, seed=11) < 1e-12


def test_two_nu_swap_with_global_phase(two_nu):
    T = two_nu
    k2, kq1, M, d1, j1, j2, idx, V2 = (T[k] for k in ("k2", "kq1", "M", "d1", "j1", "j2", "idx", "V2"))
    C = qs.Circuit(k2)
    for q in range(kq1):
        C.gate(qs.SWAP, [q, q + kq1])
    C.gate(qs.X_PLUS, [0]).gate(qs.X_PLUS, [kq1])
    C.gate(np.exp(0.8j) * np.eye(3), [3])                    # global phase e^{0.8 i}
    Sw = sp.csr_matrix((np.ones(idx.size), (j2 * d1 + j1, idx)), shape=(d1 * d1,) * 2)
    shift = np.array([((a + 1) % 3) * M + i for a in range(3) for i in range(M)])
    Xf = sp.csr_matrix((np.ones(d1), (shift, np.arange(d1))), shape=(d1, d1))
    Ut = sp.kron(Xf, Xf, format="csr") @ Sw
    unaligned = emb.compare_on_physical(C, Ut, V2, n_random_states=6, seed=5)
    res = emb.compare_on_physical(C, Ut, V2, n_random_states=6, seed=5, align_global_phase=True,
                                  include_basis_states=[0, 20, 500], return_details=True)
    assert res["max_err"] < 1e-12 and abs(np.angle(res["phase"]) - 0.8) < 1e-12 and unaligned > 0.5
    assert res["max_leakage"] < 1e-14 and len(res["errors"]) == 9
    bad = emb.compare_on_physical(C, Sw, V2, n_random_states=3, seed=5, align_global_phase=True)
    assert bad > 0.5                                          # a wrong target is flagged


def test_two_nu_leakage(two_nu):
    T = two_nu
    S = emb.random_physical_states(T["d1"] ** 2, 3)
    assert emb.leakage(qs.Circuit(T["k2"]).gate(qs.SUM, [0, T["kq1"]]), S, T["V2"]) < 1e-14
    assert emb.leakage(qs.Circuit(T["k2"]).gate(qs.X_PLUS, [1]), S, T["V2"]) > 0.1


def test_compare_on_physical_guards_dense_target(m11):
    V1 = emb.isometry_one(m11)
    with pytest.raises(ValueError):
        emb.compare_on_physical(lambda r: r, np.broadcast_to(np.zeros(1), (5000, 5000)), V1)  # no memory
    with pytest.raises(ValueError):
        emb.compare_on_physical(lambda r: r, sp.identity(33), V1, n_random_states=0)


# ----------------------------------------------------------------------------- streaming compare_on_physical
def _naive_compare(fn, U, V, S, align):
    """Old (non-streaming) reference: || C V psi - ph V U psi || with all vectors in register space."""
    outs = [fn(emb.embed_state(s, V)) for s in S]
    exps = [emb.embed_state(U @ s, V) for s in S]
    ph = 1.0
    if align:
        ov = sum(np.vdot(e, o) for e, o in zip(exps, outs))
        ph = ov / abs(ov)
    return np.array([np.linalg.norm(o - ph * e) for o, e in zip(outs, exps)]), \
        np.array([emb.leakage_of(o, V) for o in outs])


@pytest.mark.parametrize("align", [False, True])
def test_compare_on_physical_matches_register_space_reference(align, m11):
    """A circuit that both leaks (Givens on a momentum trit) and is compared against a wrong-ish
    target: streamed errors/leakage equal the register-space formula."""
    V1 = emb.isometry_one(m11)
    kq = emb.register_qutrits(V1)
    C = qs.Circuit(kq).gate(qs.givens(0, 1, 0.4, 0.2), [kq - 1]).gate(np.exp(0.3j) * np.eye(3), [0])
    rng = np.random.default_rng(4)
    U = sp.csr_matrix(qs.random_unitary(V1.shape[1], rng))
    res = emb.compare_on_physical(C, U, V1, n_random_states=5, seed=2, include_basis_states=[0, 7],
                                  align_global_phase=align, return_details=True)
    S = list(emb.random_physical_states(V1.shape[1], 5, 2)) + [np.eye(V1.shape[1])[0], np.eye(V1.shape[1])[7]]
    errs, leaks = _naive_compare(C.apply, U, V1, S, align)
    assert leaks.max() > 0.05                                          # really leaks
    assert np.abs(res["errors"] - errs).max() < 1e-12
    assert abs(res["max_leakage"] - leaks.max()) < 1e-12
    # small errors are resolved to machine precision (no norm-difference cancellation)
    C0 = qs.Circuit(kq).gate(np.exp(0.3j) * np.eye(3), [0])
    assert emb.compare_on_physical(C0, sp.identity(V1.shape[1]) * np.exp(0.3j), V1) < 1e-14
    # the caller's array returned by fn is not modified
    buf = emb.embed_state(np.eye(V1.shape[1])[3], V1) + 0.1
    keep = buf.copy()
    emb.compare_on_physical(lambda r: buf, sp.identity(V1.shape[1]), V1, n_random_states=2)
    assert np.array_equal(buf, keep)


def test_compare_on_physical_memory_does_not_grow_with_states(two_nu):
    """Regression (review finding): register-space vectors must not be retained per test state.
    Two-neutrino 11-mode register: 3^10 amplitudes = 0.94 MB per vector.  The old code kept two
    per state (~38 MB extra for 20 more states); streaming keeps the peak flat."""
    import tracemalloc
    V2 = two_nu["V2"]
    vec = V2.shape[0] * 16
    tgt = sp.identity(V2.shape[1], dtype=complex, format="csr")
    fn = lambda r: r * 1.0                                              # fresh output each call
    peaks = []
    for ns in (2, 22):
        tracemalloc.start()
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        emb.compare_on_physical(fn, tgt, V2, n_random_states=ns, seed=1)
        peaks.append(tracemalloc.get_traced_memory()[1] - base)
        tracemalloc.stop()
    # extra memory for 20 more states: physical-space vectors only (3 x 1089 x 16 B each)
    assert peaks[1] - peaks[0] < 3 * vec, (peaks, vec)
    assert peaks[0] < 8 * vec, (peaks, vec)
