"""C10i: the circuit builders on 3D grids (qnu.stateprep / pairterm / muxw /
twirl / twirl_opt / assembly / assembly_b with 3-component modes).

All on the 6-mode 3D z_max = 1 full grid (fast); the 10-mode flux grid is
checked in analysis/c10i.  2D defaults are covered by the rest of the suite."""
import numpy as np
import pytest

from qnu import assembly as AY
from qnu import assembly_b as AB
from qnu import evolution as EV
from qnu import grid
from qnu import hamiltonians as HM
from qnu import muxw as MW
from qnu import pairterm as PTm
from qnu import stateprep as SP
from qnu import twirl as TW
from qnu import twirl_opt as TO

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
M6 = [tuple(z) for z in grid.modes(1, False, d=3)]


def test_codes_3d_and_2d():
    assert SP.z1_code((1, -1), 2) == (1, 0, 2, 0)
    assert SP.z1_code((1, -1, 2), 2) == (1, 0, 2, 0, 2, 1)
    assert SP.Z_code((1, -1, 0), 2) == (1, 0, 2, 0, 0, 0)
    assert len(SP.unphysical_codes(M6, 1)) == 27 - 6


def test_pair_layout_3d():
    L = PTm.make_layout(2, 4, d=3)
    assert L.d == 3 and len(L.z1) == 6 and len(L.Z) == 9 and len(L.add_anc) == 3
    assert L.z2 == L.Zx[:2] + L.Zy[:2] + L.Zz[:2]
    w = [L.a1] + L.z1 + [L.a2] + L.Z + L.add_anc + L.pool
    assert w == list(range(L.k))
    L2 = PTm.make_layout(2, 4)
    assert L2.d == 2 and L2.Zz == [] and L2.k == 1 + 4 + 1 + 6 + 2 + 4


def test_twirl_3d_label_and_reconstruction():
    idx, res = TW.min_lattice_index_3d(M6)
    a, L = TW.find_label_3d(M6)
    assert idx == L == 13 and TW.lattice_invariants(res[0]) == (1, 1, 13)
    tw = TW.build_twirl(M6)
    chk = TW.check_reconstruction(tw, P)
    assert chk["max_err_G"] < 1e-12 and chk["max_err_H_antisym"] < 1e-12


@pytest.mark.parametrize("mode", ["nt", "ft"])
def test_twirl_point_3d(mode):
    tw = TW.build_twirl(M6)
    r = TW.verify_point(tw, P, 0.2, 2, mode, all_inputs=True)
    assert r["max_err"] < 1e-12 and r["max_leak"] == 0.0
    Wd = TO.build_W_opt(tw, mode)
    r = TO.verify_point_opt(tw, P, 0.2, 2, mode, Wd=Wd, all_inputs=True)
    assert r["max_err"] < 1e-12 and r["max_leak"] == 0.0


def test_assembly_A_3d_one_step():
    tw = TW.build_twirl(M6)
    asm = AY.build_assembly(M6, P, 3, 0.1, order=2, tw=tw, Wd=TO.build_W_opt(tw), fuse=True)
    orbs = [(0, 3, 8)]
    res = AY.run_evolution(asm, 1, rows0=AY.sorted_rows(asm, orbs))
    psi0 = AY.slater_state(orbs[0], 18)[:, None]
    ref = EV.trotter_evolve_collective(M6, P, 3, psi0, 0.1, 1, 2, twirl=tw)
    assert np.abs(res["states"][1] - ref).max() < 1e-11 and res["leak"][1].max() < 1e-13


@pytest.mark.parametrize("sym,label", [("", "wrapped"), ("z", "balanced"), ("xyz", "balanced")])
def test_pair_term_mux2_3d(sym, label):
    PT = MW.pair_term_mux2(M6, P, 0.37, dE_tol=0.3, sym=sym, fit="best", flag="support",
                           junction=True, inactive="auto", z_label=label)
    r = PTm.verify_pair_term(PT, M6, P, 0.37, dE_tol=0.3)
    assert r["n_cols"] == 324 and r["max_err"] < 1e-11 and r["max_leak"] < 1e-24


def test_wrapped_label_on_reflected_axis_raises():
    """On this grid the 1-trit wrapped Z_z label aliases Z_z = 2 with -1, so the
    sign flag of S is not a function of the code: refused (not silently wrong)."""
    with pytest.raises(RuntimeError, match="not a function"):
        MW.pair_term_mux2(M6, P, 0.37, dE_tol=0.3, sym="z", z_label="wrapped")


def test_pair_term_mux2_3d_ft():
    PT = MW.pair_term_mux2(M6, P, 0.37, dE_tol=0.3, sym="z", fit="best", flag="support",
                           junction=True, inactive="auto", adder="ours_ft", ft_opt="mbu",
                           ft_negate=True, ft_lookup=True, tree_classical=True)
    r = PTm.verify_pair_term(PT, M6, P, 0.37, dE_tol=0.3)
    assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24


def test_assembly_B_3d_compiled():
    asm = AB.build_assembly_b(M6, P, 3, 0.1, 0.3, mode="nt", pair_design="mux2",
                              pair_opts=dict(sym="z", fit="best"))
    orbs = [(0, 3, 8)]
    r = AB.run_compiled(asm, 2, rows0=AB.sorted_rows_b(asm, orbs))
    cl = AB.classical_states(asm, AY.slater_state(orbs[0], 18)[:, None], 2)
    assert max(np.abs(r["states"][j] - cl[j]).max() for j in range(3)) < 1e-11
    assert r["piece_leak"] < 1e-24
