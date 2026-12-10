"""C5: state preparation W (qnu.stateprep).

Building blocks are checked as dense matrices (<= 3 qutrits); the full W on
the 11-mode grid with the batched sparse simulator (every non-null term,
ancillas clean).  The 28/35-mode W are in the slow set."""
import itertools

import numpy as np
import pytest

from qnu import grid, qutrit_sim as qs, resources as rs
from qnu import stateprep as SP


def _rand(rng, d):
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)


# ----------------------------------------------------------------------------
# C5.0 - C5.5
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("v", [None, [1, 0, 0], [0, 1, 0], [0, 0, 1j], [0, 1, -1], [1, 0, -1]])
def test_prep_1q_exact(v):
    rng = np.random.default_rng(1)
    v = _rand(rng, 3) if v is None else np.asarray(v, complex) / np.linalg.norm(v)
    U = qs.circuit_unitary(SP.prep_1q(v, 0, 1), 1)
    assert np.allclose(U[:, 0], v, atol=1e-13)        # global phase included


@pytest.mark.parametrize("nc", [1, 2])
@pytest.mark.parametrize("jk", [(0, 1), (1, 2), (0, 2)])
@pytest.mark.parametrize("phase", ["none", "const", "varying"])
def test_uc_rotation_exact_and_counts(nc, jk, phase):
    rng = np.random.default_rng(7 + nc)
    th = rng.uniform(-6, 6, size=(3,) * nc)
    phis = {"none": None, "const": np.full((3,) * nc, 0.7),
            "varying": rng.uniform(-3, 3, size=(3,) * nc)}[phase]
    C = SP.uc_rotation(*jk, th, list(range(nc)), nc, nc + 1, phis=phis)
    U = qs.circuit_unitary(C, nc + 1)
    assert np.allclose(U, SP.uc_rotation_target(*jk, th, nc, phis), atol=1e-12)
    # 3^c SUM for a fixed phi (target-pivot walk), 3 x 3^c for varying phi
    expect = 3 ** nc * (3 if phase == "varying" else 1)
    assert rs.nearterm_counts(C)["n2"] == expect


def test_prep_2q_and_mux():
    rng = np.random.default_rng(3)
    v9 = _rand(rng, 9)
    C = SP.prep_2q(v9, 0, 1, 2)
    assert np.allclose(qs.circuit_unitary(C, 2)[:, 0], v9, atol=1e-13)
    assert rs.nearterm_counts(C)["n2"] == 9
    vs = [_rand(rng, 9) for _ in range(3)]
    C = SP.prep_2q_mux(vs, [0], 1, 2, 3)
    U = qs.circuit_unitary(C, 3)
    for z in range(3):
        assert np.allclose(U[z * 9:(z + 1) * 9, z * 9], vs[z], atol=1e-13)
        assert np.allclose(U[:z * 9, z * 9], 0) and np.allclose(U[(z + 1) * 9:, z * 9], 0)
    assert rs.nearterm_counts(C)["n2"] == 36


def test_c51_toy_pair_step():
    """C5.1: one-qutrit relative register, exp(-i lam t |f><f| (x) Pi_sym)
    = W [ctrl-U_F on r = 0] W^dag (27 x 27, wires [r, a, b])."""
    from qnu import flavor as fl
    rng = np.random.default_rng(11)
    f = np.array([0.0, 1, -1]) / np.sqrt(2)      # antisymmetric pair on levels 1, 2
    f = f * np.exp(0.4j)
    th = 0.83
    W = SP.prep_1q(f, 0, 3)
    M = fl.controlled_flavor_gate(th, [0], [0], 1, 2, 3, method="direct")
    C = qs.Circuit(3).extend(W.inverse()).extend(M).extend(W)
    U = qs.circuit_unitary(C, 3)
    P = np.outer(f, f.conj())
    T = np.eye(27) + np.kron(P, qs.exp_pi_sym(th) - np.eye(9))
    assert np.allclose(U, T, atol=1e-12)


def test_phase_reflection():
    rng = np.random.default_rng(2)
    for _ in range(20):
        a = _rand(rng, 2)
        w = _rand(rng, 2)
        v, g = SP.phase_reflection(a, w)
        U = np.eye(2) + (np.exp(1j * g) - 1) * np.outer(v, v.conj())
        assert np.allclose(U @ a, w, atol=1e-12)
        assert np.allclose(U.conj().T @ U, np.eye(2))


def test_fit_sparse_fourier_interpolates():
    rng = np.random.default_rng(4)
    m = 5
    pts = rng.choice(3 ** m, size=30, replace=False)
    P = np.array([np.unravel_index(p, (3,) * m) for p in pts])
    vals = rng.normal(size=30)
    th, sup = SP.fit_sparse_fourier(P, vals, m)
    assert np.allclose([th[tuple(p)] for p in P], vals, atol=1e-9)
    assert len(sup) <= 31
    # with free group offsets: theta = vals + alpha_group
    grp = np.arange(30) % 4
    th, sup2 = SP.fit_sparse_fourier(P, vals, m, groups=grp)
    d = np.array([th[tuple(p)] for p in P]) - vals
    for gv in range(4):
        assert np.ptp(d[grp == gv]) < 1e-9
    assert len(sup2) <= len(sup)


def test_diagonal_walk_matches_target():
    rng = np.random.default_rng(5)
    phi = rng.normal(size=(3, 3, 3))
    C = SP.diagonal_walk(phi, [0, 1, 2], 3)
    assert np.allclose(qs.circuit_unitary(C, 3), np.diag(np.exp(1j * phi.ravel())), atol=1e-12)


def test_tsp_walk_visits_all():
    rng = np.random.default_rng(6)
    pts = [tuple(rng.integers(0, 3, 6)) for _ in range(40)]
    path = SP.tsp_walk(pts, 6)
    assert path[0] == path[-1] == (0,) * 6
    assert set(pts) <= set(path)
    assert all(sum(a != b for a, b in zip(p, q)) == 1 for p, q in zip(path, path[1:]))


# ----------------------------------------------------------------------------
# terms
# ----------------------------------------------------------------------------
def test_prep_terms_match_blocks(m11):
    for dE in (None, 0.0):
        terms = SP.prep_terms(m11, dE)
        assert sum(len(t.codes) for t in terms) == 100           # C4: sum support
        assert len(terms) == (27 if dE is None else 48)
        for t in terms:
            assert np.isclose(np.linalg.norm(t.amps), 1.0)
            for i, j in enumerate(t.partner):                    # fhat odd under exchange
                assert np.isclose(t.amps[j], -t.amps[i])
            phys = {SP.z1_code(z, 2) for z in m11}
            assert t.ref not in phys
        refs = {t.ref for t in terms}
        assert refs == {(0, 0, 0, 0)} if dE is None else len(refs) == 4


# ----------------------------------------------------------------------------
# full W on 11 modes
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("dE", [None, 0.0])
@pytest.mark.parametrize("mode", ["nt", "ft"])
@pytest.mark.parametrize("flags", ["shared", pytest.param("joint", marks=pytest.mark.slow)])
def test_W_givens_11(m11, dE, mode, flags):
    terms = SP.prep_terms(m11, dE)
    L = SP.Layout.standalone(2, n_anc=8)
    C, info = SP.build_W_givens(terms, L, mode=mode, flags=flags)
    chk = SP.check_W(C, terms, L)
    assert chk["ok"], chk
    assert info.n_steps == 100 and info.n_transfer == len(terms)
    assert info.n_fixed == 50                              # one per unordered pair
    c = SP.cost_summary(C)
    assert c["native"]
    if mode == "ft":
        # data splits: V, V^dag, one phase; fixed splits and swap transfers: same, data-free
        assert c["n_rot"] == 3 * info.n_data
        assert c["n_fixed"] == 3 * (info.n_fixed + info.extra.get("n_swap_transfer", 0))


def test_W_givens_counts_11(m11):
    """Regression on the measured costs quoted in analysis/c5/RESULTS.md."""
    terms = SP.prep_terms(m11, None)
    L = SP.Layout.standalone(2, n_anc=8)
    nt = SP.cost_summary(SP.build_W_givens(terms, L, mode="nt")[0])
    ft = SP.cost_summary(SP.build_W_givens(terms, L, mode="ft")[0])
    assert nt["sum"] == 1502
    assert (ft["t_count"], ft["n_rot"], ft["n_fixed"]) == (2073, 69, 150)


def test_W_mux_11(m11):
    terms = SP.prep_terms(m11, None)
    L = SP.Layout.standalone(2, n_anc=0)
    C, info = SP.build_W_mux(terms, L)
    chk = SP.check_W(C, terms, L)
    assert chk["ok"], chk
    c = SP.cost_summary(C)
    assert c["sum"] == 346 and c["t_count"] == 0
    assert SP.tree_points(terms, 4, info.extra["order"]) == 437


def test_W_mux_rejects_nonzero_reference(m11):
    terms = SP.prep_terms(m11, 0.0)
    with pytest.raises(ValueError):
        SP.build_W_mux(terms, SP.Layout.standalone(2, n_anc=0))


def test_W_free_on_other_inputs(m11):
    """W need not fix other inputs: the Givens W moves physical states of
    other blocks only within their own Z (Z wires untouched), ancillas clean."""
    terms = SP.prep_terms(m11, None)
    L = SP.Layout.standalone(2, n_anc=8)
    C, _ = SP.build_W_givens(terms, L, mode="nt")
    rows = []
    for b in SP.Wt.z_blocks(m11):
        for z1, _ in b.pairs:
            r = np.zeros(L.k, dtype=np.int8)
            r[L.z1] = SP.z1_code(z1, 2)
            r[L.Z] = SP.Z_code(b.Z)
            rows.append(r)
    rows = np.array(rows)
    out, amps, tags = SP.sim_sparse(C, rows, np.ones(len(rows)), np.arange(len(rows)))
    assert np.all(out[:, L.Z] == rows[tags][:, L.Z])
    assert not np.any(out[:, L.anc])
    assert np.allclose(np.bincount(tags, np.abs(amps) ** 2), 1.0)


@pytest.mark.slow
@pytest.mark.parametrize("grid_name", ["28", "35"])
def test_W_givens_large(grid_name, m28, m35):
    modes = {"28": m28, "35": m35}[grid_name]
    n = grid.n_trits_needed(modes)
    for dE in (None, 0.0):
        terms = SP.prep_terms(modes, dE)
        L = SP.Layout.standalone(n, n_anc=12)
        for mode in ("nt", "ft"):
            C, _ = SP.build_W_givens(terms, L, mode=mode)
            assert SP.check_W(C, terms, L)["ok"]
