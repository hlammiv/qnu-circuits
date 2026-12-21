"""C5k2 additions to qnu.muxw, checked exactly: F_3 polynomial fits and
square decompositions, the polynomial shift circuit, classical tree levels
(``build_tree(classical=True)``) and the FT pair term with
``tree_classical=True`` on all physical columns; the defaults are unchanged."""
import itertools

import numpy as np
import pytest

from qnu import ftmbu as FM
from qnu import grid
from qnu import hamiltonians as HM
from qnu import muxw as MW
from qnu import pairterm as PTm
from qnu import stateprep as SP
from qnu import twirl as TW

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
KW = dict(sym="y", fit="best", flag="support", junction=True, inactive="auto",
          z_label="wrapped", adder="ours_ft", ft_opt="mbu", ft_negate=True, ft_lookup=True)


@pytest.fixture(scope="module")
def m11():
    return grid.modes(3, True)


@pytest.fixture
def fft_engine():
    old = MW.set_omp_engine("fft")
    yield
    MW.set_omp_engine(old)


@pytest.mark.parametrize("seed", range(6))
def test_gf3_squares_and_poly_fit(seed):
    rng = np.random.default_rng(seed)
    m = 4
    B = rng.integers(0, 3, (m, m))
    A = (B + B.T) % 3
    sq = MW.gf3_squares(A)
    X = np.array(list(itertools.product(range(3), repeat=m)))
    q = np.einsum("ni,ij,nj->n", X, A, X) % 3
    q2 = sum(d * (X @ l_) ** 2 for d, l_ in sq) % 3 if sq else np.zeros(len(X), int)
    assert np.array_equal(q, q2)
    assert len(sq) <= m
    pts = X[rng.random(len(X)) < 0.4]
    y = (np.einsum("ni,ij,nj->n", pts, A, pts) + pts @ rng.integers(0, 3, m) + 1) % 3
    c0, b, A2 = MW.gf3_poly2_fit(pts, y, m)
    assert np.array_equal((np.einsum("ni,ij,nj->n", pts, A2, pts) + pts @ b + c0) % 3, y)


@pytest.mark.parametrize("sign", [1, -1])
def test_poly_shift_exact(sign):
    rng = np.random.default_rng(3)
    m = 3
    B = rng.integers(0, 3, (m, m))
    A, b, c0 = (B + B.T) % 3, rng.integers(0, 3, m), 2
    k = m + 1
    C = MW.poly_shift(c0, b, A, list(range(m)), m, k, sign=sign)
    for x in itertools.product(range(3), repeat=m):
        for t0 in range(3):
            row = np.array([list(x) + [t0]], dtype=np.int8)
            rr, aa, _ = SP.sim_sparse(C, row, np.ones(1), np.arange(1))
            sel = np.abs(aa) > 1e-9
            assert sel.sum() == 1
            f = (np.array(x) @ A @ np.array(x) + np.array(x) @ b + c0) % 3
            assert tuple(rr[sel][0]) == tuple(x) + ((t0 + sign * f) % 3,)
    c = TW.census(C)
    assert c["single"] + c["general"] + c["nondiag"] + c["zeta9"] == 0


def test_classical_level_plan():
    pts = [(0, 0), (1, 0), (2, 1)]
    pi = np.pi
    plan = MW.classical_level(pts, [0.0, pi, pi], [(1, 0), (2, 1)], [0.0, pi], 2, n_anc=2)
    assert plan["kind"] == "h" and plan["skip"] == {(0, 1), (1, 2)}
    assert MW.classical_level(pts, [0.3, pi, 1.0], [], [], 2) is None
    plan = MW.classical_level(pts, [0.3, 1.0, 2.0], [(1, 0), (2, 1)], [0.0, pi], 2, n_anc=2)
    assert plan["kind"] == "g" and plan["skip"] == {(1, 2)}
    assert MW.classical_level(pts, [0.3, 1.0, 2.0], [(1, 0), (2, 1)], [0.0, pi], 2, n_anc=1) is None


@pytest.mark.parametrize("dE", [0.3, 0.0])
def test_pair_term_tree_classical_all_columns(m11, fft_engine, dE):
    """FT pair term with classical tree levels: exact on all 1089 columns,
    equal T on both MBU branches, fewer non-diagonal gates."""
    PT = MW.pair_term_mux2(m11, P, 0.37, dE_tol=dE, tree_classical=True, **KW)
    r = PTm.verify_pair_term(PT, m11, P, 0.37, dE_tol=dE)
    assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24
    c = [TW.census(TW.merge_1q(FM.realize(PT.circuit, m))) for m in (1, 2)]
    assert c[0]["T"] == c[1]["T"]
    assert any(n.startswith("L") and "C" in n for ti in PT.info["tree"] for n, *_ in ti.lines)
    c0 = TW.census(TW.merge_1q(FM.realize(MW.pair_term_mux2(m11, P, 0.37, dE_tol=dE, **KW).circuit, 1)))
    assert c[0]["nondiag"] < c0["nondiag"]


def test_tree_classical_leaves(m11):
    """build_tree(classical=True): exact leaf magnitudes (leaf_amplitudes checks)."""
    n = grid.n_trits_needed(m11)
    L = PTm.make_layout(n, 4)
    lay = SP.Layout(list(L.z1), list(L.Z), list(L.pool), L.k)
    zc = PTm.zcode_fn("ours", n)
    terms = SP.prep_terms(m11, 0.3, n=n, zcode=zc)
    seen = set()
    grp = []
    for t in terms:
        if t.Z not in seen:
            seen.add(t.Z)
            t.ref = (0,) * (2 * n)
            grp.append(t)
    T, ti = MW.build_tree(grp, lay, [0, 1, 2, 3], classical=True, anc=list(L.add_anc))
    MW.leaf_amplitudes(T, grp, lay)


def test_defaults_unchanged_without_tree_classical(m11):
    A = MW.pair_term_mux2(m11, P, 0.37, dE_tol=1.0, **KW).circuit
    B = MW.pair_term_mux2(m11, P, 0.37, dE_tol=1.0, tree_classical=False, **KW).circuit
    assert len(A.ops) == len(B.ops)
    assert all(o.label == p.label and np.array_equal(o.U, p.U) for o, p in zip(A.ops, B.ops))


def test_classical_negation_clean_on_all_inputs():
    """The R12 classical step (t -> -t iff g(c)^2 = 1) leaves its ancillas
    clean for every control value, also where g(c) = 2 (off the points)."""
    pts = [(0, 0), (1, 0), (2, 1), (0, 2)]
    plan = MW.classical_level(pts, [0.3, 1.0, 2.0, 0.5], pts, [0.0, np.pi, np.pi, 0.0], 2, n_anc=2)
    assert plan["kind"] == "g"
    k = 5
    C = plan["post"]([0, 1], 2, k, [3, 4])
    for x in itertools.product(range(3), repeat=3):
        row = np.array([list(x) + [0, 0]], dtype=np.int8)
        rr, aa, _ = SP.sim_sparse(C, row, np.ones(1), np.arange(1))
        sel = np.abs(aa) > 1e-9
        assert sel.sum() == 1
        r = rr[sel][0]
        assert not r[3:].any() and tuple(r[:2]) == x[:2] and r[2] in (x[2], (-x[2]) % 3)
