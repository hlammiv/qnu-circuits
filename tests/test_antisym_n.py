"""C9d: general-N antisymmetrizer (qnu.antisym.antisymmetrizer_n)."""
import itertools
import math

import numpy as np
import pytest
import scipy.sparse as sp

from qnu import antisym as A
from qnu import evolution as EV
from qnu import grid
from qnu import nbody as NB
from qnu import qutrit_sim as qs
from qnu import resources as R
from qnu.qutrit_sim import circuit_unitary

FLAV = A.RegSpec(0, 0)      # flavor-only registers (3 orbitals)
ONE_TRIT = A.RegSpec(1, 1)  # flavor + 1 trit: 9 codes per register


def _sample(n_sp, N, size, seed=0):
    rng = np.random.default_rng(seed)
    return sorted({tuple(sorted(rng.choice(n_sp, N, replace=False).tolist())) for _ in range(size)})


# ----------------------------------------------------------------------------
# record state
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("j", [2, 3, 4, 5, 6, 7])
@pytest.mark.parametrize("mode", ["composite", "native"])
def test_record_prep_state(j, mode):
    m = A.insertion_record_sizes(j)[j]
    C = A.record_prep(list(range(m)), j, m, mode=mode)
    psi = C.apply(qs.basis_state([0] * m))
    want = np.zeros(3 ** m, dtype=complex)
    for r in range(j):
        t = [min(max(r - 2 * kk, 0), 2) for kk in range(m)]
        idx = 0
        for x in t:
            idx = 3 * idx + x
        want[idx] = (-1) ** r / math.sqrt(j)
    assert np.allclose(psi, want, atol=1e-13)


def test_record_sizes_and_ancillas():
    assert A.insertion_record_sizes(4) == {2: 1, 3: 1, 4: 2}
    assert [A.antisym_n_ancillas(N) for N in (2, 3, 4, 5, 6)] == [2, 2, 3, 3, 4]
    assert [A.antisym_n_ancillas(N, "pipelined") for N in (2, 3, 4)] == [2, 4, 7]


# ----------------------------------------------------------------------------
# small registers: dense check of the full isometry
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("N", [2, 3])
@pytest.mark.parametrize("mode", ["composite", "native", "p9"])
def test_flavor_only_dense(N, mode):
    """Flavor-only registers (3 orbitals): every sorted tuple, dense."""
    An = A.antisymmetrizer_n(FLAV, N, mode=mode)
    k = An.k
    assert 3 ** k <= 4096 or mode == "composite"
    for o in itertools.combinations(range(3), N):
        lv = [0] * k
        for r in range(N):
            lv[An.regs[r][0]] = o[r]
        psi = An.circuit.apply(qs.basis_state(lv)).reshape((3,) * k)
        assert An.ancillas == list(range(N, k))
        sub = psi[(Ellipsis,) + (0,) * len(An.ancillas)]
        want = np.zeros(3 ** N, dtype=complex)
        for idx, a in A.antisym_n_reference(o, 3).items():
            want[idx] = a
        assert np.allclose(sub.reshape(-1), want, atol=1e-12)
        assert abs(np.linalg.norm(sub) - 1) < 1e-12        # ancillas clean


@pytest.mark.parametrize("N", [2, 3, 4])
@pytest.mark.parametrize("layout", ["compact", "pipelined"])
def test_one_trit_all_tuples_composite(N, layout):
    """flavor + 1 trit (all 9 codes, unphysical z = 0 included): every sorted
    N-tuple in key order, sparse simulation."""
    from qnu.stateprep import sim_sparse
    An = A.antisymmetrizer_n(ONE_TRIT, N, layout=layout, mode="composite")
    codes = sorted(itertools.product(range(3), repeat=2),
                   key=lambda c: A.key_value(c, ONE_TRIT))
    anc = An.ancillas
    for o in itertools.combinations(range(9), N):
        row = np.zeros(An.k, dtype=np.int8)
        for r in range(N):
            row[An.regs[r]] = codes[o[r]]
        rows, amps, _ = sim_sparse(An.circuit, row[None], [1.0])
        assert np.all(rows[:, anc] == 0)
        got = {}
        for rr, a in zip(rows, amps):
            idx = 0
            for r in range(N):
                idx = idx * 9 + codes.index(tuple(rr[An.regs[r]]))
            got[idx] = got.get(idx, 0) + a
        want = A.antisym_n_reference(o, 9)
        assert set(got) == set(want)
        assert max(abs(got[x] - want[x]) for x in want) < 1e-12


# ----------------------------------------------------------------------------
# reductions to N = 2, 3
# ----------------------------------------------------------------------------
def test_reduces_to_sign_step_and_antisym3():
    spec = A.RegSpec(1, 2)
    for mode in ("native", "p9"):
        g2 = R.nearterm_counts(A.antisymmetrizer_n(spec, 2, mode=mode).circuit)
        s2 = R.nearterm_counts(A.sign_step(spec, mode=mode).circuit)
        g3 = R.nearterm_counts(A.antisymmetrizer_n(spec, 3, mode=mode).circuit)
        s3 = R.nearterm_counts(A.antisymmetrizer3(spec, mode=mode).circuit)
        assert (g2["n_sum"], g2["depth2"]) == (s2["n_sum"], s2["depth2"])
        assert (g3["n_sum"], g3["depth2"]) == (s3["n_sum"], s3["depth2"])
        f2 = R.ft_counts(A.antisymmetrizer_n(spec, 2, mode="p9").circuit)
        f3 = R.ft_counts(A.antisymmetrizer_n(spec, 3, mode="p9").circuit)
        assert f2 == R.ft_counts(A.sign_step(spec, mode="p9").circuit)
        assert f3 == R.ft_counts(A.antisymmetrizer3(spec, mode="p9").circuit)


# ----------------------------------------------------------------------------
# 11-mode grid
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("N", [2, 3])
def test_11_modes_all_tuples_N23(m11, N):
    r = A.verify_antisym_n(m11, N)
    assert r["n_tuples"] == math.comb(33, N)
    assert r["max_err"] < 1e-14 and r["max_leak"] == 0.0


@pytest.mark.parametrize("mode,layout,size", [("composite", "compact", 3000),
                                              ("composite", "pipelined", 1000),
                                              ("native", "compact", 400),
                                              ("p9", "compact", 60)])
def test_11_modes_N4_sample(m11, mode, layout, size):
    tup = _sample(33, 4, size, seed=1)
    r = A.verify_antisym_n(m11, 4, mode=mode, layout=layout, tuples=tup)
    assert r["max_err"] < 1e-12 and r["max_leak"] < 1e-24
    assert r["mean_terms"] == 24.0


def test_11_modes_N4_all(m11):
    """All C(33, 4) = 40920 sorted quadruples, composite gates (about 10 s)."""
    r = A.verify_antisym_n(m11, 4)
    assert r["n_tuples"] == 40920
    assert r["max_err"] < 1e-14 and r["max_leak"] == 0.0


@pytest.mark.parametrize("N,size", [(5, 150), (6, 30)])
def test_11_modes_N56_sample(m11, N, size):
    r = A.verify_antisym_n(m11, N, tuples=_sample(33, N, size, seed=N))
    assert r["max_err"] < 1e-14 and r["max_leak"] == 0.0
    assert r["mean_terms"] == math.factorial(N)


def test_nbody_sector_N4(m11):
    """The circuit maps the Fock basis of one (N = 4, Z) sector of
    qnu.nbody.sector_basis onto first_quantized_isometry, column by column."""
    sizes = NB.sector_sizes(m11, 4)
    Z = (7, 1)                      # 1626 states
    W, S, leak = A.antisym_n_sector_isometry(m11, 4, Z)
    F = NB.first_quantized_isometry(S)
    assert S.dim == sizes[Z]
    assert leak == 0.0
    D = (W - F).tocoo()
    assert (np.abs(D.data).max() if D.nnz else 0.0) < 1e-14
    # and the isometry is the evolution.antisym_isometry_N column for the same tuple
    Q = EV.antisym_isometry_N(33, 4)
    col = {c: i for i, c in enumerate(itertools.combinations(range(33), 4))}
    for r in range(0, S.dim, max(1, S.dim // 20)):
        c = col[tuple(int(x) for x in S.occ[r])]
        assert spmax(Q[:, c] - F[:, r]) < 1e-14


def spmax(X):
    X = sp.coo_matrix(X)
    return float(np.abs(X.data).max()) if X.nnz else 0.0


# ----------------------------------------------------------------------------
# costs
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("N", [2, 3, 4, 5])
@pytest.mark.parametrize("n", [1, 2])
def test_cost_formula(N, n):
    spec = A.RegSpec(n, 2)
    L = spec.nq
    f = A.antisym_n_formula(N, L)
    nt = R.nearterm_counts(A.antisymmetrizer_n(spec, N, mode="native").circuit)
    ft = R.ft_counts(A.antisymmetrizer_n(spec, N, mode="p9").circuit)
    assert nt["native"] and nt["n_sum"] == f["sum"]
    assert f["sum"] == N * (N - 1) // 2 * (27 * L + 1) + 3 * ((N - 2) ** 2 // 4)
    assert ft["t_count"] == f["t_cells"] == 75 * L * N * (N - 1) // 2
    An = A.antisymmetrizer_n(spec, N)
    assert len(An.ancillas) == f["ancillas_compact"] == (N - 1 + 1) // 2 + 1


def test_N4_L5_numbers():
    spec = A.RegSpec(2, 2)
    nt = R.nearterm_counts(A.antisymmetrizer_n(spec, 4, mode="native").circuit)
    ft = R.ft_counts(A.antisymmetrizer_n(spec, 4, mode="p9").circuit)
    assert (nt["n_sum"], nt["depth2"]) == (819, 351)
    assert (ft["t_count"], ft["n_zeta9"]) == (2250, 1)
