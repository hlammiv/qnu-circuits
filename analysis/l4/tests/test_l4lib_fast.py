"""l4lib speed path is bit-identical to the former code (pytest, from qnu-circuits:
python3 -m pytest analysis/l4/tests): Obs.gamma (np.bincount) vs the np.add.at sum."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import l4lib as L  # noqa: E402
from qnu import nbody as NB  # noqa: E402


def _setup(N=3):
    zs, Z = L.chain_state(N)
    S = NB.sector_basis(L.MODES, N, Z)
    H, _ = L.build_H("A", N, Z, 0.3, sector=S)
    rng = np.random.default_rng(2)
    c = rng.normal(size=S.dim) + 1j * rng.normal(size=S.dim)
    return S, H, c / np.linalg.norm(c)


def _gamma_addat(ob, c):
    n = L.NF * L.M
    g = np.zeros((n, n), dtype=complex)
    w = np.abs(c) ** 2
    for i in ob.diag:
        np.add.at(g, (i, i), w)
    for src, idx, sg, ii, jj in ob.off:
        np.add.at(g, (ii, jj), np.conj(c[idx]) * c[src] * sg)
    return g



def test_gamma_bincount_bit_identical():
    S, H, c = _setup()
    ob = L.Obs(S)
    assert np.array_equal(ob.gamma(c), _gamma_addat(ob, c))
