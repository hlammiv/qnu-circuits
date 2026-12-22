"""NTA: NT beam W (qnu.ntbeam).

Default set: the beam elimination gives exact W columns and a unitary W on the
4-mode grid; one point with the beam W against the exact group exponentials
(4 modes, every input); the assembled NT circuit with the beam W on the 4-mode
grid, N = 3, order 2, against the classical collective product on a basis of
the antisymmetric space (220 Slater states), leak 0; the defaults (preset_W)
are unchanged.  The 4-mode preset reproduces its point SUM (22 < 26).
Slow set: the same assembled circuit on every physical product column (1728);
the 11-mode preset reproduces its point SUM and one point on 11 modes, N = 2,
every input."""
import itertools

import numpy as np
import pytest

from qnu import assembly as AY
from qnu import evolution as EV
from qnu import grid
from qnu import hamiltonians as HM
from qnu import ntbeam as NB
from qnu import twirl as TW
from qnu import twirl_opt as TO

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]


def _W4():
    tw = TW.build_twirl(M4)
    return tw, NB.beam_W(tw)


def test_beam_W_columns_4():
    tw, Wd = _W4()
    Wm = TO.W_matrix(Wd, 4)
    assert np.allclose(Wm.conj().T @ Wm, np.eye(81), atol=1e-12)
    assert Wd.info["col_err"] < 1e-12
    assert Wd.info["point_sum"] == TO.register_cost(tw, Wd, "nt")["point"]["sum"]


def test_beam_point_4_all_inputs():
    tw, Wd = _W4()
    for N in (2, 3):
        r = TO.verify_point_opt(tw, P, 0.7, N, "nt", Wd=Wd, all_inputs=True)
        assert r["max_err"] < 1e-12 and r["max_leak"] == 0.0


def _beam_assembly_4(psi0):
    tw, Wd = _W4()
    N, dt = 3, 0.3
    asm = AY.build_assembly(M4, P, N, dt, order=2, mode="nt", tw=tw, Wd=Wd, fuse=True)
    res = AY.run_evolution(asm, 2, psi0=psi0)
    for j in (1, 2):
        ref = EV.trotter_evolve_collective(M4, P, N, psi0, dt * j, j, 2, twirl=tw)
        assert np.abs(res["states"][j] - ref).max() < 1e-11
        assert np.max(res["leak"][j]) == 0.0


def test_beam_assembly_4_antisymmetric_basis():
    """Every Slater state of 3 neutrinos on the 12 single-particle states
    (C(12, 3) = 220 columns: a basis of the physical, antisymmetric space)."""
    n_sp = 3 * len(M4)
    psi0 = np.stack([AY.slater_state(o, n_sp) for o in itertools.combinations(range(n_sp), 3)], 1)
    _beam_assembly_4(psi0)


@pytest.mark.slow
def test_beam_assembly_4_all_columns():
    """Every physical product column (1728)."""
    _beam_assembly_4(np.eye((3 * len(M4)) ** 3, dtype=complex))


def test_beam_preset_4():
    tw = TW.build_twirl(M4)
    Wd = NB.beam_W(tw)
    assert Wd.info["point_sum"] == NB.NT_BEAM_POINT[4] == 22
    assert TO.register_cost(tw, TO.preset_W(tw, "nt"), "nt")["point"]["sum"] == 26


def test_defaults_unchanged():
    tw = TW.build_twirl(grid.modes(3, True))
    assert TO.register_cost(tw, TO.preset_W(tw, "nt"), "nt")["point"]["sum"] == 116


@pytest.mark.slow
def test_beam_preset_11():
    tw = TW.build_twirl(grid.modes(3, True))
    Wd = NB.beam_W(tw)
    assert Wd.info["point_sum"] == NB.NT_BEAM_POINT[11] < 116
    r = TO.verify_point_opt(tw, P, 0.9, 2, "nt", Wd=Wd, all_inputs=True)
    assert r["max_err"] < 1e-12 and r["max_leak"] == 0.0
