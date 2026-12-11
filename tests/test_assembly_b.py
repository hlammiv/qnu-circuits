"""L1c: the assembled treatment-(B) circuit (qnu.assembly_b) vs the classical
pairwise product (qnu.pairwise.PairwiseProduct) and the plain sparse
simulator."""
import numpy as np
import pytest

from qnu import assembly as AY
from qnu import assembly_b as AB
from qnu import grid
from qnu import hamiltonians as HM
from qnu import pairwise as PW

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]


def test_step_pair_items():
    lay3 = PW.pair_order_cycle(3, "layers-cyclic")
    assert all(len(AB.step_pair_items(o, 2)) == 5 for o in lay3)
    lay4 = PW.pair_order_cycle(4, "layers-cyclic")
    items = AB.step_pair_items(lay4[0], 2)
    assert len(items) == 10 and sum(f for _, f in items) == 6.0
    assert [f for _, f in items].count(1.0) == 2          # middle layer: both pairs at full dt
    assert len(AB.step_pair_items(lay4[0], 1)) == 6
    lex = PW.pair_order_cycle(4, "none")[0]
    assert len(AB.step_pair_items(lex, 2)) == 11          # 12 and 23 share a register


def _check(modes, N, dE, orbs, n_steps, n_direct, cycle="layers-cyclic", mode="nt", order=2):
    asm = AB.build_assembly_b(modes, P, N, 0.2, dE, order=order, mode=mode, cycle=cycle)
    n_sp = 3 * len(modes)
    rows0 = AB.sorted_rows_b(asm, orbs)
    psi0 = np.stack([AY.slater_state(o, n_sp) for o in orbs], 1)
    r = AB.run_compiled(asm, n_steps, rows0=rows0)
    assert r["piece_leak"] < 1e-24 and r["prep_leak"].max() < 1e-24
    assert np.abs(r["prep_state"] - psi0).max() < 1e-12
    cl = AB.classical_states(asm, psi0, n_steps)
    for j in range(n_steps + 1):
        assert np.abs(r["states"][j] - cl[j]).max() < 1e-11, j
    if n_direct:
        v, lk = AB.run_direct(asm, n_direct, rows0)
        assert np.abs(v - r["states"][n_direct]).max() < 1e-11 and lk.max() < 1e-24
    return asm, r


def test_n4_small_grid_vs_classical_and_plain_sim():
    """N = 4 on a 4-mode grid (layers-cyclic, 10 pair terms per step): 3 steps
    compiled vs classical; 1 step through the plain sparse simulator."""
    asm, _ = _check(M4, 4, 0.3, [(0, 1, 2, 3), (0, 1, 6, 11)], 3, 1)
    assert asm.info["pairs_per_step"] == [10, 10, 10] and asm.k == 4 * 5 + 8


@pytest.mark.parametrize("order", [1, 2])
def test_n3_small_grid_orders(order):
    _check(M4, 3, 0.0, [(0, 1, 2), (0, 5, 10)], 3, 2, cycle="alt", order=order)


def test_n3_11_modes():
    """N = 3 on 11 modes, dE_tol = 0.3 (the L1f sector Z = (4,0)): 3 steps of
    the circuit equal the classical product; the plain simulator agrees on 2."""
    m = grid.modes(3, True)
    zi = {z: i for i, z in enumerate(m)}
    lo = sorted([zi[(1, -1)], zi[(1, 1)], zi[(2, 0)]])
    asm, r = _check(m, 3, 0.3, [tuple(lo), (lo[0], lo[1], 11 + lo[2])], 3, 2)
    assert asm.k == 23
    pw = PW.PairwiseProduct(m, P, 3, dE_tol=0.3)
    assert pw.leak(pw.to_tensor(r["states"][3])).max() > 1e-6     # the pairwise product leaks


@pytest.mark.slow
def test_n3_11_modes_ft():
    m = grid.modes(3, True)
    _check(m, 3, 1.0, [(1, 2, 14)], 2, 2, mode="ft")


@pytest.mark.slow
def test_n4_11_modes_one_step():
    m = grid.modes(3, True)
    zi = {z: i for i, z in enumerate(m)}
    orb = tuple(sorted(zi[z] for z in [(1, -1), (1, 0), (1, 1), (3, 0)]))
    _check(m, 4, 0.3, [orb], 2, 1)


def test_census_per_step_additive():
    asm = AB.build_assembly_b(M4, P, 3, 0.2, 0.3, cycle="layers-cyclic")
    c = AB.census_per_step(asm)
    c3 = AB.count_b(asm, 9)
    assert abs(c["offset"]["sum"] + 9 * c["per_step"]["sum"] - c3["sum"]) < 1e-9


@pytest.mark.parametrize("kd,ko,po", [
    ("flags", {}, {}),
    ("flagsq", {}, dict(ft_opt="exact")),
    ("flagsq", {"mbu": True}, dict(ft_opt="mbu", ft_negate=True)),
])
def test_ft_kinetic_and_pair_options_small_grid(kd, ko, po):
    """L1c2: the kinetic layer on the shared block ('flags', 'flagsq') and the
    FT pair-term options, N = 3 on 4 modes, FT: 3 compiled steps vs the
    classical product, 1 step through the plain simulator; per-step T equal
    on both measurement branches."""
    asm = AB.build_assembly_b(M4, P, 3, 0.2, 0.0, mode="ft", kinetic_design=kd, kinetic_opts=ko,
                              pair_design="mux2", pair_opts=dict(sym="y", **po))
    orbs = [(0, 1, 2), (0, 5, 10)]
    rows0 = AB.sorted_rows_b(asm, orbs)
    psi0 = np.stack([AY.slater_state(o, 12) for o in orbs], 1)
    r = AB.run_compiled(asm, 3, rows0=rows0)
    assert r["piece_leak"] < 1e-24
    cl = AB.classical_states(asm, psi0, 3)
    for j in range(4):
        assert np.abs(r["states"][j] - cl[j]).max() < 1e-11
    v, lk = AB.run_direct(asm, 1, rows0)
    assert np.abs(v - cl[1]).max() < 1e-11 and lk.max() < 1e-24
    assert asm.k == 3 * 5 + 8
    c1, c2 = AB.census_per_step(asm), AB.census_per_step(asm, branch=2)
    assert c1["per_step"]["T"] == c2["per_step"]["T"]
