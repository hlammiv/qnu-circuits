"""Regression against CSY (arXiv 2404.16690) numbers on the 11-mode flux grid, N = 2.

Setup (CSY subsec:2dkec): omegabar = 1, sin2theta = 0.8 (cos2theta = +0.6), p~ = z, initial state the
uniform +1 superposition of the 55 e-e basis states in CSY's orbital order.  Our t = Tbar * tbar.
Reference values are the research agent's reproduction, reported to match CSY Figs. Kec_Nn2_s20 and
Kec_tbar_KL to plotting accuracy (see CONVENTIONS.md, verification status).
Dense evolution on the 1089-dim product space (below MAX_DENSE_DIM).
"""
import math

import numpy as np
import pytest

from qnu import grid
from qnu import hamiltonians as HM
from qnu import evolution as EV


@pytest.fixture(scope="module")
def setup(m11):
    n_sp = HM.n_single(m11)
    mi = grid.mode_index(m11)

    def uniform_ee(mode_order):
        v = np.zeros(n_sp ** 2, complex)
        for i in range(len(mode_order)):
            for j in range(i + 1, len(mode_order)):
                si, sj = mi[mode_order[i]], mi[mode_order[j]]      # flavor e: s = m
                v[si * n_sp + sj] += 1 / math.sqrt(2)
                v[sj * n_sp + si] -= 1 / math.sqrt(2)
        return v / np.linalg.norm(v)

    a, b = mi[(1, -2)], mi[(2, 2)]

    def c20(psi):
        return abs((psi[a * n_sp + b] - psi[b * n_sp + a]) / math.sqrt(2)) ** 2

    csy_modes = sorted(m11, key=lambda z: (z[1], z[0]))
    return dict(n_sp=n_sp, psi_csy=uniform_ee(csy_modes), psi_t6=uniform_ee(m11), c20=c20)


def _evolve(m11, psi0, Tbar, tbars, kec):
    p = HM.Params.csy(Tbar, 1.0)
    H = HM.H_eff1(m11, p, 0.0) if kec else HM.H_full(m11, p)
    Hd = H.toarray()
    w, V = np.linalg.eigh(Hd)
    c = V.conj().T @ psi0
    return [V @ (np.exp(-1j * w * Tbar * tb) * c) for tb in tbars]


def test_K_hamiltonian_c20(m11, setup):
    ref = {0.0: 0.01818, 0.4: 0.02247, 1.0: 0.01899, 2.0: 0.00610, 3.5: 0.00323, 4.0: 0.00313,
           7.6: 0.02311, 8.2: 0.02273, 10.0: 0.00926}
    states = _evolve(m11, setup["psi_csy"], 1e3, list(ref), True)
    got = [setup["c20"](s) for s in states]
    assert np.abs(np.array(got) - np.array(list(ref.values()))).max() < 1e-4
    # the K dynamics is Tbar independent (only the dropped T diagonal depends on it)
    s2 = _evolve(m11, setup["psi_csy"], 37.0, [0.4], True)[0]
    assert abs(setup["c20"](s2) - got[1]) < 1e-8


def test_full_hamiltonian_c20(m11, setup):
    s = _evolve(m11, setup["psi_csy"], 10.0, [0.4], False)[0]
    assert abs(setup["c20"](s) - 0.04002) < 1e-4


@pytest.mark.parametrize("Tbar,ref", [(1.0, 0.518), (10.0, 0.1853), (1e2, 0.01552), (1e3, 3.643e-4)])
def test_KL_kec_vs_full(Tbar, ref, m11, setup):
    Q = HM.antisym_isometry(setup["n_sp"])
    pk = np.abs(Q.conj().T @ _evolve(m11, setup["psi_csy"], Tbar, [10.0], True)[0]) ** 2
    pf = np.abs(Q.conj().T @ _evolve(m11, setup["psi_csy"], Tbar, [10.0], False)[0]) ** 2
    m = pk > 1e-300
    kl = float(np.sum(pk[m] * np.log(pk[m] / pf[m])))
    assert abs(kl / ref - 1) < 0.01


def test_ordering_matters_for_superpositions(m11, setup):
    s = _evolve(m11, setup["psi_t6"], 1e3, [0.4], True)[0]
    assert abs(setup["c20"](s) - 0.0127) < 5e-4
