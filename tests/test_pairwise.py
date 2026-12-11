"""qnu.pairwise: pairwise product with the relabeling twirl (L1f)."""
import numpy as np
import pytest

from qnu import hamiltonians as HM, evolution as EV, pairwise as PW

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]


def _antisym_state(pw, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(pw.n,) * pw.N) + 1j * rng.normal(size=(pw.n,) * pw.N)
    v = pw.antisymmetrize(v)
    return pw.to_vector(v / np.linalg.norm(v))


def test_relabel_cycle():
    for N in (3, 4):
        c = PW.relabel_cycle(N)
        assert c == c[::-1]
        assert all(PW.perm_sign(p) == 1 for p in c)
        assert len(set(c)) == (3 if N == 3 else 12)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("dE", [None, 0.3])
def test_matches_sparse_trotter(order, dE):
    """No twirl: identical to EV.trotter_evolve on pairwise_terms_N (same term order)."""
    pw = PW.PairwiseProduct(M4, P, 3, dE_tol=dE)
    psi = _antisym_state(pw)
    a = pw.run(psi, 0.7, 3, order=order, twirl=False)
    b = EV.trotter_evolve(EV.pairwise_terms_N(M4, P, 3, dE_tol=dE), psi, 0.7, 3, order)
    assert np.linalg.norm(a - b) < 1e-12


def test_apply_H_matches_sparse():
    pw = PW.PairwiseProduct(M4, P, 3, dE_tol=0.3)
    psi = _antisym_state(pw, 1)
    H = sum(EV.pairwise_terms_N(M4, P, 3, dE_tol=0.3))
    assert np.linalg.norm(pw.to_vector(pw.apply_H(pw.to_tensor(psi))) - H @ psi) < 1e-12


def test_N2_no_leak():
    pw = PW.PairwiseProduct(M4, P, 2, dE_tol=0.3)
    psi = _antisym_state(pw)
    v = pw.run(psi, 1.0, 4, order=1, twirl=True)
    assert pw.leak(pw.to_tensor(v))[0] < 1e-13


@pytest.mark.parametrize("dE", [None, 0.3])
def test_N3_leaks_and_twirl_reduces(dE):
    pw = PW.PairwiseProduct(M4, P, 3, dE_tol=dE)
    psi = _antisym_state(pw, 2)
    out = {}
    for twirl in (False, True):
        v = pw.run(psi, 3.0, 24, order=2, twirl=twirl)       # 24 = 4 full cycles
        out[twirl] = pw.leak(pw.to_tensor(v))[0]
    assert out[False] > 1e-6
    assert out[True] < out[False]


def test_converges_to_exact():
    pw = PW.PairwiseProduct(M4, P, 3, dE_tol=0.3)
    psi = _antisym_state(pw, 3)
    H = sum(EV.pairwise_terms_N(M4, P, 3, dE_tol=0.3))
    ex = EV.evolve(H, psi, 1.0)
    e = [np.linalg.norm(pw.run(psi, 1.0, n, order=2, twirl=True) - ex) for n in (6, 12)]
    assert e[1] < e[0] / 3


# -- L1h: alternative relabeling schedules (cycle=) ---------------------------

@pytest.mark.parametrize("N", [2, 3, 4, 5, 6])
def test_one_factorization(N):
    lay = PW.one_factorization(N)
    allp = sorted(p for L in lay for p in L)
    assert allp == [(i, j) for i in range(N) for j in range(i + 1, N)]
    assert len(lay) == (N - 1 if N % 2 == 0 else N)
    for L in lay:                                   # each layer: disjoint pairs
        regs = [r for p in L for r in p]
        assert len(regs) == len(set(regs))


def test_cycle_default_equivalences():
    pw = PW.PairwiseProduct(M4, P, 3, dE_tol=0.3)
    psi = _antisym_state(pw, 4)
    for twirl, cyc in ((True, "alt"), (False, "none")):
        a = pw.run(psi, 0.9, 7, order=2, twirl=twirl)
        b = pw.run(psi, 0.9, 7, order=2, cycle=cyc)
        assert np.linalg.norm(a - b) < 1e-13
    # explicit relabelings == "alt"
    a = pw.run(psi, 0.9, 7, order=2, cycle=PW.relabel_cycle(3))
    b = pw.run(psi, 0.9, 7, order=2, cycle="alt")
    assert np.linalg.norm(a - b) < 1e-13


def test_cycle_layers_N3_is_C3():
    alt = {tuple(tuple(sorted(p)) for p in o) for o in PW.pair_order_cycle(3, "alt")}
    lay = {tuple(tuple(sorted(p)) for p in o) for o in PW.pair_order_cycle(3, "layers")}
    assert alt == lay
    c = PW.pair_order_cycle(4, "layers")
    assert len(c) == 6 and c == c[::-1]


def test_cycle_bad_input():
    with pytest.raises(ValueError):
        PW.pair_order_cycle(4, "nope")
    with pytest.raises(ValueError):
        PW.pair_order_cycle(3, [[(0, 1), (0, 2)]])


def test_layers_N4_cancels_dt3_leak():
    """N = 4: the 6-step layered cycle removes the dt^3 leak of one cycle; the
    leak after one cycle drops by >= 16x when dt halves (no twirl: 8x)."""
    pw = PW.PairwiseProduct(M4, P, 4, dE_tol=None)
    psi = _antisym_state(pw, 5)
    lk = {}
    for cyc in ("none", "layers"):
        lk[cyc] = [pw.leak(pw.to_tensor(pw.run(psi, 6 * dt, 6, order=2, cycle=cyc)))[0]
                   for dt in (0.02, 0.01)]
    assert lk["none"][0] / lk["none"][1] < 9
    assert lk["layers"][0] / lk["layers"][1] > 16
    assert lk["layers"][1] < lk["none"][1] / 10


def test_layers_cyclic_N4():
    c = PW.pair_order_cycle(4, "layers-cyclic")
    assert len(c) == 3
    pw = PW.PairwiseProduct(M4, P, 4, dE_tol=0.3)
    psi = _antisym_state(pw, 6)
    lk = {cyc: pw.leak(pw.to_tensor(pw.run(psi, 0.6, 30, order=2, cycle=cyc)))[0]
          for cyc in ("none", "layers-cyclic")}
    assert lk["layers-cyclic"] < lk["none"] / 5


# -- L1i: N = 5 schedule "a4" -----------------------------------------------

def test_a4_cycle_structure():
    c = PW.pair_order_cycle(5, "a4")
    assert len(c) == 12
    allp = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    for o in c:
        assert sorted(tuple(sorted(p)) for p in o) == allp
    seq = PW.N5_A4_SEQ
    assert len(set(seq)) == 12
    assert all(PW.perm_sign(s) == 1 and s[4] == 4 for s in seq)
    cp = PW.pair_order_cycle(5, "a4-pal")
    assert len(cp) == 24 and cp == cp[::-1]
    with pytest.raises(ValueError):
        PW.pair_order_cycle(4, "a4")


def test_a4_N5_cancels_dt3_leak():
    """N = 5: after one cycle the leak scales as dt^3 for plain Strang, dt^4 for
    "a4" (dt^3 term cancelled) and dt^5 for the palindrome "a4-pal"."""
    pw = PW.PairwiseProduct(M4, P, 5, dE_tol=None)
    psi = _antisym_state(pw, 7)
    ratio = {}
    for cyc, K in (("none", 12), ("a4", 12), ("a4-pal", 24)):
        lk = [pw.leak(pw.to_tensor(pw.run(psi, K * dt, K, order=2, cycle=cyc)))[0] for dt in (0.02, 0.01)]
        ratio[cyc] = lk[0] / lk[1]
    assert 7 < ratio["none"] < 9
    assert 14 < ratio["a4"] < 18
    assert ratio["a4-pal"] > 28


def test_psl25_N6_cancels_dt3_leak():
    """N = 6: the 60-step PSL(2,5) cycle; one-cycle leak ~ dt^4 (about 30 s)."""
    c = PW.pair_order_cycle(6, "psl25")
    assert len(c) == 60 and len({tuple(o) for o in c}) == 60
    with pytest.raises(ValueError):
        PW.pair_order_cycle(5, "psl25")
    pw = PW.PairwiseProduct([(1, -1), (1, 0), (1, 1)], P, 6, dE_tol=None)
    psi = _antisym_state(pw, 7)
    lk = [pw.leak(pw.to_tensor(pw.run(psi, 60 * dt, 60, order=2, cycle="psl25")))[0] for dt in (0.01, 0.005)]
    assert 14 < lk[0] / lk[1] < 18
