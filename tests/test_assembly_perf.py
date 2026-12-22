"""Randomized probe check of the assembled circuit (qnu.assembly.probe_vectors /
probe_stats, used by analysis/nta verify / wverify without --cols): the assembled
circuit passes on product and antisymmetric probes, and a single bad column of a
synthetic map is detected at the eps / sqrt(dim) level."""
import math

import numpy as np

from qnu import assembly as AY
from qnu import evolution as EV
from qnu import hamiltonians as HM
from qnu import twirl as TW

M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)


def test_probe_check_assembled_circuit():
    tw = TW.build_twirl(M4)
    asm = AY.build_assembly(M4, P, 3, 0.3, order=2, mode="nt", tw=tw)
    dim = 12 ** 3
    for anti in (None, (12, 3)):
        g = AY.probe_vectors(dim, 4, seed=1, antisym=anti)
        assert np.allclose(np.linalg.norm(g, axis=0), 1.0)
        if anti is not None:
            assert np.abs(EV.apply_antisymmetrizer(g, 12, 3) - g).max() < 1e-14
        res = AY.run_evolution(asm, 2, psi0=g)
        for j in (1, 2):
            ref = EV.trotter_evolve_collective(M4, P, 3, g, 0.3 * j, j, 2, twirl=tw)
            st = AY.probe_stats(res["states"][j], ref, g, dim if anti is None else math.comb(12, 3))
            assert st["frob_est"] < 1e-10 and st["max_rel"] < 1e-11


def test_probe_stats_detects_one_bad_column():
    dim, k = 400, 8
    g = AY.probe_vectors(dim, k, seed=3)
    E = np.zeros((dim, dim), complex)
    E[:, 17] = 1e-6 / math.sqrt(dim)        # one column of norm 1e-6
    st = AY.probe_stats(g + E @ g, g, g, dim)
    assert 1e-7 < st["frob_est"] < 1e-5     # ||E||_F = 1e-6, within a small factor
    assert st["max_rel"] > 1e-9             # ~ eps / sqrt(dim) = 5e-8 per probe
