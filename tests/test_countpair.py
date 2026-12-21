"""C6h: count-register pair layer and (B) at dE_tol = 0 collective point (qnu.countpair)."""
import itertools

import numpy as np
import pytest

from qnu import countpair as CP, twirl as TW, twirl_opt as TO, hamiltonians as HM
from qnu import stateprep as SP, ftmbu as FM, assembly as AY, grid

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]


def test_count_width():
    assert [CP.count_width(N) for N in (1, 2, 4, 5, 13, 14, 40, 41)] == [1, 2, 2, 3, 3, 4, 4, 5]


@pytest.mark.parametrize("mode", ["nt", "ft"])
@pytest.mark.parametrize("N", [2, 3, 4, 5])
def test_count_layer_exact(mode, N):
    cw = CP.count_wires(N, N)
    k = N + CP.n_count_wires(N)
    X = np.array(list(itertools.product(range(3), repeat=N)), dtype=np.int8)
    rows0 = np.zeros((len(X), k), dtype=np.int8)
    rows0[:, :N] = X
    for g in range(3):
        C = CP.count_layer(list(range(N)), g, 0.41, k, cw, mode)
        r, a, t = SP.sim_sparse(C, rows0, np.ones(len(X)), np.arange(len(X)))
        assert np.all(r == rows0[t])
        got = np.zeros(len(X), complex)
        np.add.at(got, t, a)
        ref = np.exp(1j * CP.layer_target_phase(X, g, 0.41))
        assert np.abs(got - ref).max() < 1e-11


def test_count_layer_matches_pairwise_unitary():
    N = 3
    cw = CP.count_wires(N, N)
    k = N + CP.n_count_wires(N)
    from qnu.qutrit_sim import circuit_unitary  # noqa: F401  (availability)
    X = np.array(list(itertools.product(range(3), repeat=N)), dtype=np.int8)
    for g in range(3):
        Cp = TW._pair_layer(list(range(N)), g, 0.3, N)
        rows0 = X.copy()
        _, ap, tp = SP.sim_sparse(Cp, rows0, np.ones(len(X)), np.arange(len(X)))
        Cc = CP.count_layer(list(range(N)), g, 0.3, k, cw, "nt")
        r1 = np.zeros((len(X), k), dtype=np.int8)
        r1[:, :N] = X
        _, ac, tc = SP.sim_sparse(Cc, r1, np.ones(len(X)), np.arange(len(X)))
        a1 = np.zeros(len(X), complex)
        a2 = np.zeros(len(X), complex)
        np.add.at(a1, tp, ap)
        np.add.at(a2, tc, ac)
        assert np.abs(a1 - a2).max() < 1e-11


def test_ft_count_layer_realized_exact_clifford_t():
    N = 5
    cw = CP.count_wires(N, N)
    k = N + CP.n_count_wires(N)
    C = CP.count_layer(list(range(N)), 1, 0.2, k, cw, "ft")
    c1 = TW.census(FM.realize(C, 1))
    c2 = TW.census(FM.realize(C, 2))
    assert c1 == c2
    assert c1["nondiag"] == 0


@pytest.mark.parametrize("mode", ["nt", "ft"])
@pytest.mark.parametrize("b0", [False, True])
def test_point_count_4modes(mode, b0):
    tw = TW.build_twirl(M4, 0.0 if b0 else None)
    N = 3
    n = grid.n_trits_needed(M4)
    Wd = TO.preset_W(tw, mode)
    L0 = TW.make_layout(N, n, max(Wd.n_anc, 2 * n - 1))
    L, cw = CP.count_layout(L0, N)
    for pairs in ("pairwise", "count"):
        Lx, cwx = (L, cw) if pairs == "count" else (L0, None)
        pieces, Lx, _ = CP.point_pieces(tw, P, 0.7, N, mode, Wd=Wd, layout=Lx, cw=cwx, pairs=pairs)
        C = AY._cat(pieces)
        inputs = np.array(list(itertools.product(range(12), repeat=N)))[::7]
        rows0 = TW.phys_rows_N(tw, Lx, inputs)
        rows, amps, tags = SP.sim_sparse(C, rows0, np.ones(len(inputs)), np.arange(len(inputs)))
        idx = TW.decode_rows(tw, Lx, rows)
        if cwx is not None:
            idx = np.where(np.any(rows[:, cwx.all], axis=1), -1, idx)
        assert np.sum(np.abs(amps[idx < 0]) ** 2) < 1e-20
        dim = 12 ** N
        got = np.zeros((dim, len(inputs)), complex)
        np.add.at(got, (idx, tags), amps)
        e = np.zeros((dim, len(inputs)), complex)
        flat = inputs[:, 0] * 144 + inputs[:, 1] * 12 + inputs[:, 2]
        e[flat, np.arange(len(inputs))] = 1
        ref = TW.point_target_apply(tw, P, 0.7, N, e)
        assert np.abs(got - ref).max() < 1e-10


def test_defaults_unchanged():
    tw = TW.build_twirl(M4)
    a, L, _ = TW.point_pieces(tw, P, 0.3, 2, "nt")
    b, L2, _ = CP.point_pieces(tw, P, 0.3, 2, "nt")
    assert L.k == L2.k and [n for n, _ in a] == [n for n, _ in b]
    for (_, x), (_, y) in zip(a, b):
        assert len(x.ops) == len(y.ops)
        assert all(np.allclose(o.U, q.U) and o.targets == q.targets for o, q in zip(x.ops, y.ops))
    with pytest.raises(NotImplementedError):
        TW.point_pieces(TW.build_twirl(M4, 0.0), P, 0.3, 2, "nt")
