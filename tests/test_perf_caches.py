"""Speed-ups of the builders, census and searches: the memos hand out copies
and give the uncached answers, the vectorized BFS gives the deque BFS walk,
the step-wise W checks match the dense W, and the process pools give the
serial result."""
import itertools

import numpy as np
import pytest

from qnu import arith as ar
from qnu import muxw as MW
from qnu import qutrit_sim as qs
from qnu import resources as rs
from qnu import stateprep as SP
from qnu import twirl as TW
from qnu import twirl_opt as TO

M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]


def test_classify_1q_memo_returns_copies():
    U = qs.phase([0.0, 0.31, -1.2])
    r1 = rs.classify_1q(U)
    ref = rs._classify_1q(np.asarray(U, dtype=complex))
    assert r1 == ref
    r1["kind"] = "tampered"
    r1["extra"] = 1
    r2 = rs.classify_1q(U)
    assert r2 == ref and r2 is not r1
    # equal values, different bytes (e.g. -0.0) still classify the same
    V = U.copy()
    V[0, 1] = -0.0
    assert rs.classify_1q(V) == ref


def test_two_qutrit_memos_match_uncached():
    for U in (qs.SUM, qs.SUM_DAG, qs.SWAP, qs.random_unitary(9, seed=4), qs.SUM.copy()):
        op = qs.Op("gate", U=U, targets=(0, 1))
        assert rs.is_sum_type(op) == bool(np.allclose(U, qs.SUM) or np.allclose(U, qs.SUM_DAG))
        assert rs.is_swap(op) == bool(np.allclose(U, qs.SWAP))
    ctl = qs.Op("gate", U=qs.SUM, targets=(0, 1), controls=(2,), control_values=(1,))
    assert not rs.is_sum_type(ctl)
    assert rs.is_identity_1q(np.eye(3)) and not rs.is_identity_1q(qs.X_PLUS)


def test_census_unchanged_by_memo():
    """census of a random circuit with a warm and a cleared memo."""
    rng = np.random.default_rng(7)
    C = qs.Circuit(3)
    for _ in range(200):
        r = rng.random()
        if r < 0.4:
            a, b = rng.choice(3, 2, replace=False)
            C.gate(qs.SUM if rng.random() < 0.5 else qs.SUM_DAG, [int(a), int(b)])
        elif r < 0.7:
            C.gate(qs.phase(rng.choice([0.0, 2 * np.pi / 9, 0.37], 3)), [int(rng.integers(3))],
                   label="rot:x")
        else:
            C.gate(qs.random_unitary(3, seed=int(rng.integers(1 << 30))), [int(rng.integers(3))])
    rs.clear_caches()
    a = TW.census(TW.merge_1q(C))
    b = TW.census(TW.merge_1q(C))
    assert a == b


@pytest.mark.parametrize("seed", range(4))
def test_shift_walk_same_as_deque_bfs(seed):
    rng = np.random.default_rng(seed)
    for _ in range(12):
        m = int(rng.integers(1, 5))
        npts = int(rng.integers(1, min(3 ** m, 9) + 1))
        pts = [tuple(int(x) for x in rng.integers(0, 3, m)) for _ in range(npts)]
        mb = len(set(pts))
        assert ar.shift_walk(pts, m, max_bfs=mb) == ar._shift_walk_dict(pts, m, max_bfs=mb)


def test_walk_memos_return_copies():
    pts = [(1, 0, 2), (2, 2, 0), (0, 1, 1)]
    w1 = ar.shift_walk(pts, 3, max_bfs=3)
    w1.append("tampered")
    assert ar.shift_walk(pts, 3, max_bfs=3) == ar._shift_walk_dict(pts, 3, max_bfs=3)
    t1 = SP.tsp_walk(pts, 3)
    t1.clear()
    assert SP.tsp_walk(pts, 3) == ar._shift_walk_dict(pts, 3, max_bfs=3)


def test_fit_lines_memo_returns_copies_and_reraises():
    m = 3
    pts = [tuple(p) for p in itertools.product(range(3), repeat=m)][:14]
    cons = [(i, 1, 0, 0.1 * i) for i in range(len(pts))]
    a = MW.fit_lines(pts, cons, m, method="best")
    ref = {q: v.copy() for q, v in a.items()}
    for v in a.values():
        v[:] = 99.0
    b = MW.fit_lines(pts, cons, m, method="best")
    assert b.keys() == ref.keys() and all(np.array_equal(b[q], ref[q]) for q in ref)
    bad = [(0, 1, 0, 1.0), (0, 1, 0, 2.0)]          # inconsistent: no exact fit
    for _ in range(2):
        with pytest.raises(RuntimeError):
            MW.fit_lines(pts, bad, m)


@pytest.mark.parametrize("mode", ["nt", "ft"])
def test_W_apply_and_support_match_dense(mode):
    tw = TW.build_twirl(M4)
    Wd = TO.build_W_opt(tw, mode)
    nq = 4
    Wm = TO.W_matrix(Wd, nq)
    for c in (Wd.c1, Wd.c2, (0, 0, 0, 0)):
        assert np.array_equal(TO.W_apply(Wd, [TO._basis_vec(c, nq)], nq)[0],
                              Wm[:, TW._code_index(c)])
    ci = [TW._code_index(SP.z1_code(z, 2)) for z in tw.modes]
    allc = list(itertools.product(range(3), repeat=nq))
    dense = [allc[i] for i in np.nonzero(np.abs(Wm.conj().T[:, ci]).sum(axis=1) > 1e-11)[0]]
    assert TO.W_support(tw, Wd) == dense
    assert TO.steps_unitary(Wd)
    assert np.all(np.abs(Wm.conj().T @ Wm - np.eye(81)) < 1e-10)


def test_search_W_pool_same_as_serial():
    tw = TW.build_twirl(M4)
    kw = dict(seeds=[None, 0, 1], max_pairs=4)
    W1, t1 = TO.search_W(tw, "nt", **kw)
    W2, t2 = TO.search_W(tw, "nt", procs=2, **kw)
    assert t1 == t2
    assert [(s.piv, s.lad, s.ctrls, s.V.tobytes(), s.gamma) for s in W1.steps] == \
        [(s.piv, s.lad, s.ctrls, s.V.tobytes(), s.gamma) for s in W2.steps]


def test_register_cost_parts():
    tw = TW.build_twirl(M4)
    Wd = TO.preset_W(tw, "nt")
    a = TO.register_cost(tw, Wd, "nt")
    b = TO.register_cost(tw, Wd, "nt", parts=False)
    assert a["point"] == b["point"] and "W" in a and "W" not in b


def test_flag_tree_search_pool_same_as_serial():
    from qnu import hamiltonians as HM
    P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
    kw = dict(sym="y", flag="support", order="flag", fit="best")
    A = MW.pair_term_mux2(M4, P, 0.37, dE_tol=0.0, **kw)
    old = MW.set_search_procs(2)
    try:
        B = MW.pair_term_mux2(M4, P, 0.37, dE_tol=0.0, **kw)
    finally:
        MW.set_search_procs(old)
    sig = lambda C: [(o.targets, o.controls, o.label, o.U.tobytes()) for o in C.ops]
    assert sig(A.circuit) == sig(B.circuit)
    assert [t.extra["search"] for t in A.info["tree"]] == [t.extra["search"] for t in B.info["tree"]]
