"""ANU2b: the count-register nu-nubar layer equals the pairwise phase (small, fast)."""
import itertools

import numpy as np
import pytest

from qnu import countpair_nb as CN
from qnu import stateprep as SP


@pytest.mark.parametrize("nn,nb", [(1, 1), (2, 1), (1, 2), (2, 2)])
@pytest.mark.parametrize("m", [0, 1, 2])
def test_layer_matches_reference(nn, nb, m):
    N = nn + nb
    k0 = 2 * N
    fw, xw = list(range(0, 2 * N, 2)), list(range(1, 2 * N, 2))
    cw = CN.nb_count_wires(nn, nb, k0)
    k = k0 + CN.n_nb_count_wires(nn, nb)
    ang = 0.37
    C = CN.nb_count_layer(fw[:nn], xw[:nn], fw[nn:], xw[nn:], m, ang, k, cw)
    levels = np.array(list(itertools.product(range(3), repeat=2 * N)))
    rows0 = np.zeros((len(levels), k), dtype=np.int8)
    rows0[:, :2 * N] = levels
    rows, amps, tags = SP.sim_sparse(C, rows0, np.ones(len(levels)), np.arange(len(levels)))
    assert len(rows) == len(levels)                       # diagonal: no branching
    assert not np.any(rows[:, k0:])                       # count wires clean
    assert np.array_equal(rows[:, :k0], rows0[tags, :k0])
    ref = CN.nb_layer_target_phase(levels[:, 0::2], levels[:, 1::2], nn, m, ang)
    got = np.zeros(len(levels), dtype=complex)
    np.add.at(got, tags, amps)
    assert np.abs(got - np.exp(1j * ref)).max() < 1e-12
