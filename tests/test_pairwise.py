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
