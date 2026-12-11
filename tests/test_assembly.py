"""L1/L2: N = 3 antisymmetrizer (C9d) and the assembled leak-free Trotter
circuit (qnu.assembly).

Default set: the antisymmetrizer on every sorted orbital triple of the 11-mode
grid (composite gates) and a sample at the native level; the assembled circuit
at orders 1 and 2 on the 4-mode grid against the classical collective product
and against the plain sparse simulator; one 11-mode first-order step.  Slow
set: native/p9 antisymmetrizer on all 5456 triples, FT circuits, order 2 on
11 modes, and the Fock-sector map check on 11 modes."""
import math

import numpy as np
import pytest

from qnu import antisym as AS
from qnu import assembly as AY
from qnu import evolution as EV
from qnu import hamiltonians as HM
from qnu import nbody as NB
from qnu import qutrit_sim as qs
from qnu import resources as R
from qnu import stateprep as SP
from qnu import twirl as TW

M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
_TW = {}


def _tw(modes):
    key = tuple(map(tuple, modes))
    if key not in _TW:
        _TW[key] = TW.build_twirl(modes)
    return _TW[key]


# ----------------------------------------------------------------------------
# N = 3 antisymmetrizer
# ----------------------------------------------------------------------------
def test_antisym3_record_state():
    """F then diag(1,-1,1) prepares (|0> - |1> + |2>)/sqrt3; MINUS_PREP gives |->."""
    v = AS.PHASE_MINUS1 @ qs.HADAMARD @ np.array([1, 0, 0], dtype=complex)
    assert np.allclose(v, AS.INSERT3_SIGNS)
    assert R.classify_1q(AS.PHASE_MINUS1)["kind"] == "zeta9"


def test_antisym3_all_triples_composite(m11):
    r = AS.verify_antisym3(m11, mode="composite")
    assert r["n_triples"] == 5456 and r["max_err"] < 1e-13 and r["max_leak"] == 0.0


def test_antisym3_native_sample(m11):
    import itertools
    tr = list(itertools.combinations(range(33), 3))[::37]
    r = AS.verify_antisym3(m11, mode="native", triples=tr)
    assert r["max_err"] < 1e-12 and r["max_leak"] == 0.0


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["native", "p9"])
def test_antisym3_all_triples_gate_levels(m11, mode):
    r = AS.verify_antisym3(m11, mode=mode)
    assert r["n_triples"] == 5456 and r["max_err"] < 1e-12 and r["max_leak"] == 0.0


def test_antisym3_small_grid_dense_columns():
    """Flavor + one-trit registers: every sorted triple of the 9 codes against
    antisym_isometry_N (columns in combinations order)."""
    import itertools
    spec = AS.RegSpec(1, 1)
    A3 = AS.antisymmetrizer3(spec, mode="native")
    q = spec.nq
    codes = [list(c) for c in itertools.product(range(3), repeat=q)]
    # key order = unsigned digit order: flavor, then trit level +1 mod 3
    order = sorted(range(9), key=lambda i: AS.key_value(codes[i], spec))
    Q = EV.antisym_isometry_N(9, 3).tocsc()
    for col, (a, b, c) in enumerate(itertools.combinations(range(9), 3)):
        lv = codes[order[a]] + codes[order[b]] + codes[order[c]] + [0, 0, 0]
        rows, amps, _ = SP.sim_sparse(A3.circuit, np.array([lv]), np.ones(1))
        assert np.all(rows[:, 3 * q:] == 0)
        pw = 3 ** np.arange(q - 1, -1, -1)
        inv = {order[i]: i for i in range(9)}
        idx = [inv[int(x)] for x in rows[:, :q] @ pw], [inv[int(x)] for x in rows[:, q:2 * q] @ pw], \
            [inv[int(x)] for x in rows[:, 2 * q:3 * q] @ pw]
        got = {(i * 9 + j) * 9 + k: v for i, j, k, v in zip(*idx, amps)}
        want = Q[:, col].tocoo()
        assert set(got) == set(int(x) for x in want.row)
        for r_, v in zip(want.row, want.data):
            assert abs(got[int(r_)] - v) < 1e-13


def test_antisym3_costs():
    spec = AS.RegSpec(2, 2)
    nt = R.nearterm_counts(AS.antisymmetrizer3(spec, mode="native").circuit)
    ft = R.ft_counts(AS.antisymmetrizer3(spec, mode="p9").circuit)
    L = spec.nq
    assert nt["n2"] == 81 * L + 3
    assert ft["t_count"] == 225 * L and ft["n_zeta9"] == 1 and ft["n_other"] == 1


# ----------------------------------------------------------------------------
# assembled circuit
# ----------------------------------------------------------------------------
def _check_small(order, mode, n_steps=3, dt=0.3):
    tw = _tw(M4)
    asm = AY.build_assembly(M4, P, 3, dt, order=order, mode=mode, tw=tw)
    orbs = [(0, 1, 2), (0, 5, 10), (3, 4, 9)]
    rows0 = AY.sorted_rows(asm, orbs)
    res = AY.run_evolution(asm, n_steps, rows0=rows0)
    psi0 = np.stack([AY.slater_state(o, 12) for o in orbs], 1)
    assert np.abs(res["prep_state"] - psi0).max() < 1e-12
    for j in range(n_steps + 1):
        ref = EV.trotter_evolve_collective(M4, P, 3, psi0, dt * j, j, order, twirl=tw) if j else psi0
        out = res["states"][j]
        assert np.abs(out - ref).max() < 1e-11
        assert res["leak"][j].max() < 1e-13
        assert np.abs(out - EV.apply_antisymmetrizer(out, 12, 3)).max() < 1e-12
    return asm, rows0, res


@pytest.mark.parametrize("order", [1, 2])
def test_assembly_small_grid_vs_classical_and_plain_sim(order):
    """4-mode grid, N = 3: the whole circuit (antisymmetrizer, PMNS and D_h
    frames, kinetic, L = 6 points per step, order 1 or 2) equals the classical
    collective product incl. global phase; the fast simulator agrees with the
    plain sparse simulator (gate by gate on the global support) on the full
    circuit (2 steps at order 1, 1 step at order 2)."""
    asm, rows0, res = _check_small(order, "nt")
    n = 2 if order == 1 else 1
    r, a, t = SP.sim_sparse(asm.circuit(n), rows0, np.ones(3), np.arange(3))
    idx = TW.decode_rows(asm.tw, asm.layout, r)
    bad = idx < 0
    v = np.zeros((12 ** 3, 3), dtype=complex)
    np.add.at(v, (idx[~bad], t[~bad]), a[~bad])
    assert np.abs(v - res["states"][n]).max() < 1e-11 and np.sum(np.abs(a[bad]) ** 2) < 1e-13


@pytest.mark.parametrize("order", [1, 2])
def test_assembly_gk_ordering_small_grid(order):
    """The non-default ordering 'gk': circuit == classical gk product, and gk
    and kg really differ (so this tests the ordering)."""
    tw = _tw(M4)
    asm = AY.build_assembly(M4, P, 3, 0.3, order=order, tw=tw, ordering="gk")
    orbs = [(0, 1, 2), (3, 4, 9)]
    res = AY.run_evolution(asm, 2, rows0=AY.sorted_rows(asm, orbs))
    psi0 = np.stack([AY.slater_state(o, 12) for o in orbs], 1)
    kg = EV.trotter_evolve_collective(M4, P, 3, psi0, 0.6, 2, order, twirl=tw, ordering="kg")
    gk = EV.trotter_evolve_collective(M4, P, 3, psi0, 0.6, 2, order, twirl=tw, ordering="gk")
    assert np.abs(res["states"][2] - gk).max() < 1e-11 and res["leak"][2].max() < 1e-13
    assert np.abs(gk - kg).max() > 1e-4


def test_gk_point_count_and_order():
    tw = _tw(M4)
    a1 = AY.build_assembly(M4, P, 3, 0.2, order=1, tw=tw, ordering="gk")
    a2 = AY.build_assembly(M4, P, 3, 0.2, order=2, tw=tw, ordering="gk")
    assert a1.ordering == "gk" and a1.info["points_per_step"] == 3 * tw.L
    assert a2.info["points_per_step"] == 6 * tw.L - 1
    assert sum(op.label == "fix:T" for op in a2.bodies["mid"].ops) == 0
    pos = EV.collective_group_order(tw.L, "gk")
    assert pos[:tw.L] == [3 * k for k in range(tw.L)] and sorted(pos) == list(range(3 * tw.L))
    with pytest.raises(ValueError):
        EV.collective_group_order(tw.L, "xyz")


@pytest.mark.slow
@pytest.mark.parametrize("order", [1, 2])
def test_assembly_small_grid_ft(order):
    _check_small(order, "ft")


def test_second_order_point_count(m11):
    tw = _tw(m11)
    a1 = AY.build_assembly(M4, P, 3, 0.2, order=1, tw=_tw(M4), ordering="kg")
    a2 = AY.build_assembly(M4, P, 3, 0.2, order=2, tw=_tw(M4), ordering="kg")
    assert a1.info["points_per_step"] == a1.tw.L and a2.info["points_per_step"] == 2 * a2.tw.L - 1
    # the merged middle point has no T layer and one D3 layer at the full dt
    labels = [op.label for op in a2.bodies["mid"].ops]
    assert "fix:T" not in labels
    assert tw.L == 28


def test_assembly_11_modes_one_step(m11):
    """One first-order step on the 11-mode grid (24 qutrits) from an
    antisymmetrizer output, vs the classical collective product and the exact
    evolution's antisymmetric space (no leak)."""
    tw = _tw(m11)
    asm = AY.build_assembly(m11, P, 3, 0.1, order=1, tw=tw)
    assert asm.k == 24
    orbs = [(1, 2, 3), (2, 3, 14)]
    res = AY.run_evolution(asm, 1, rows0=AY.sorted_rows(asm, orbs))
    psi0 = np.stack([AY.slater_state(o, 33) for o in orbs], 1)
    ref = EV.trotter_evolve_collective(m11, P, 3, psi0, 0.1, 1, 1, twirl=tw)
    out = res["states"][1]
    assert np.abs(out - ref).max() < 1e-11 and res["leak"][1].max() < 1e-13
    assert np.abs(out - EV.apply_antisymmetrizer(out, 33, 3)).max() < 1e-12


@pytest.mark.slow
def test_assembly_11_modes_order2(m11):
    tw = _tw(m11)
    asm = AY.build_assembly(m11, P, 3, 0.2, order=2, tw=tw)
    orbs = [(1, 2, 3)]
    gate = np.array([[1, -1, 0], [1, 1, 0], [0, 0, math.sqrt(2)]]) / math.sqrt(2)
    asm = AY.build_assembly(m11, P, 3, 0.2, order=2, tw=tw, flavor_gate=gate)
    res = AY.run_evolution(asm, 2, rows0=AY.sorted_rows(asm, orbs))
    psi0 = AY.slater_state(orbs[0], 33, gate, 11)[:, None]
    assert np.abs(res["prep_state"] - psi0).max() < 1e-12
    ref = EV.trotter_evolve_collective(m11, P, 3, psi0, 0.4, 2, 2, twirl=tw)
    assert np.abs(res["states"][2] - ref).max() < 1e-11


def test_cross_run_general_unitary():
    """ProductSupportSim on a toy circuit with a non-diagonal cross run and
    local gates, vs a dense statevector (2 groups of 2 wires)."""
    rng = np.random.default_rng(3)
    C = qs.Circuit(4)
    U1 = qs.random_unitary(3, seed=1)
    C.gate(U1, [0]).gate(qs.SUM, [0, 1])
    C.gate(qs.random_unitary(9, seed=2), [1, 3])         # cross gate on wires 1, 3
    C.gate(qs.random_unitary(3, seed=4), [3])
    C.gate(qs.SUM, [3, 2]).gate(qs.random_unitary(3, seed=5), [0])
    psi = qs.random_state(4, rng)
    dense = C.apply(psi)
    rows = np.array([[int(c) for c in np.base_repr(i, 3).zfill(4)] for i in range(81)])
    sim = AY.ProductSupportSim(4, [[0, 1], [2, 3]], [1, 3])
    sim.load_rows(rows, psi, np.zeros(81, dtype=int), 1).run(C)
    out = np.zeros(81, dtype=complex)
    for i0, r0 in enumerate(sim.rows[0]):
        for i1, r1 in enumerate(sim.rows[1]):
            idx = int("".join(map(str, list(r0) + list(r1))), 3)
            out[idx] += sim.psi[i0, i1, 0]
    assert np.abs(out - dense).max() < 1e-12


@pytest.mark.slow
def test_fock_sector_map(m11):
    """Exact sector evolution mapped by first_quantized_isometry equals the
    first-quantized evolution on the product space (N = 3, 11 modes)."""
    N, t = 3, 0.7
    psi0 = AY.slater_state((1, 2, 3), 33)
    Z = tuple(np.sum([m11[o % 11] for o in (1, 2, 3)], axis=0))
    H, S = NB.sector_H(m11, P, N, Z)
    Q = NB.first_quantized_isometry(S)
    v = Q.conj().T @ psi0
    assert abs(np.linalg.norm(v) - 1) < 1e-12
    a = Q @ EV.BlockEvolver(H).evolve(v, t)
    b = EV.evolve(NB.first_quantized_H(m11, P, N), psi0, t)
    assert np.abs(a - b).max() < 1e-10


def test_counts_small_grid():
    """Census parts are consistent: a full n-step circuit's SUM count is
    prep + frames + n x step (single-qutrit merges do not change SUM)."""
    asm = AY.build_assembly(M4, P, 3, 0.3, order=2, tw=_tw(M4))
    parts = AY.census_parts(asm)
    tot = {n: AY.count_assembly(asm, n)["sum"] for n in (1, 2)}
    base = parts["prep"]["sum"] + parts["frame_in"]["sum"] + parts["frame_out"]["sum"]
    assert tot[2] - tot[1] == parts["step"]["sum"]
    # order 2: n K(dt)-equivalents (two halves at the ends) -> K count n + 1 layers
    assert tot[1] == base + parts["step"]["sum"] + parts["kinetic"]["sum"]
