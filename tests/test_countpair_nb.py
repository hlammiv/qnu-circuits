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


def _ft_layer(nn, nb, m, ang=0.37):
    N = nn + nb
    k0 = 2 * N
    fw, xw = list(range(0, 2 * N, 2)), list(range(1, 2 * N, 2))
    cw = CN.nb_count_wires(nn, nb, k0, mode="ft")
    k = k0 + CN.n_nb_count_wires(nn, nb, mode="ft")
    return CN.nb_count_layer(fw[:nn], xw[:nn], fw[nn:], xw[nn:], m, ang, k, cw, mode="ft"), k0, k


@pytest.mark.parametrize("nn,nb", [(1, 1), (2, 1), (1, 2)])
@pytest.mark.parametrize("m", [0, 1])
def test_ft_layer_matches_reference(nn, nb, m):
    """Deferred-measurement form: exact unitary, ancillas clean, same phase as NT."""
    N = nn + nb
    ang = 0.37
    C, k0, k = _ft_layer(nn, nb, m, ang)
    levels = np.array(list(itertools.product(range(3), repeat=2 * N)))
    rows0 = np.zeros((len(levels), k), dtype=np.int8)
    rows0[:, :2 * N] = levels
    rows, amps, tags = SP.sim_sparse(C, rows0, np.ones(len(levels)), np.arange(len(levels)))
    keep = np.abs(amps) > 1e-12
    rows, amps, tags = rows[keep], amps[keep], tags[keep]
    assert not np.any(rows[:, k0:])
    assert np.array_equal(rows[:, :k0], rows0[tags, :k0])
    ref = CN.nb_layer_target_phase(levels[:, 0::2], levels[:, 1::2], nn, m, ang)
    got = np.zeros(len(levels), dtype=complex)
    np.add.at(got, tags, amps)
    assert np.abs(got - np.exp(1j * ref)).max() < 1e-11


@pytest.mark.parametrize("m", [0, 1])
def test_ft_layer_realized_clifford_t(m):
    """Executed branch: same census for outcomes 1 and 2, only diagonal or
    Clifford+T single-qutrit gates besides the count rotations."""
    from qnu import ftmbu as FM, twirl as TW
    C, _, _ = _ft_layer(2, 2, m)
    c1 = TW.census(FM.realize(C, 1))
    c2 = TW.census(FM.realize(C, 2))
    assert c1 == c2
    assert c1["nondiag"] == 0 and c1["fix"] == 0
