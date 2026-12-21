"""C6c: cheaper per-register basis change W (qnu.twirl_opt).

Default set: the SUM fusion is exact (dense unitaries); the C6c W has the right
columns on the 11 / 28 / 35-mode grids (28 modes: general reflection, no
longer the generic synthesis); the pruned flags; one twirl point with the C6c
W and fusion against the exact group exponentials (11 modes, sampled; 28
modes, sampled); the assembled circuit on the 4-mode grid (orders 1, 2)
against the classical collective product; the defaults of qnu.twirl and
qnu.assembly are unchanged (C6 / M1 counts); the C6c census.  Slow set: all
inputs of one point on 11 modes, the FT assembly on the 4-mode grid and the
11-mode N = 3 order-2 circuit (analysis/c6c/verify.py runs the same)."""
import copy
import math

import numpy as np
import pytest

from qnu import assembly as AY
from qnu import evolution as EV
from qnu import grid
from qnu import hamiltonians as HM
from qnu import qutrit_sim as qs
from qnu import stateprep as SP
from qnu import twirl as TW
from qnu import twirl_opt as TO

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]
_TW: dict = {}


def _tw(modes):
    key = tuple(map(tuple, modes))
    if key not in _TW:
        _TW[key] = TW.build_twirl(modes)
    return _TW[key]


def test_fuse_sums_exact_random():
    """Random circuits of SUM / SUM^dag (shared controls and targets), diagonal
    and non-diagonal single-qutrit gates and a two-qutrit gate: the fused
    circuit has the same unitary and never more SUMs."""
    rng = np.random.default_rng(5)
    for trial in range(30):
        C = qs.Circuit(4)
        for _ in range(40):
            r = rng.random()
            if r < 0.6:
                a, b = rng.choice(4, 2, replace=False)
                C.gate(qs.SUM if rng.random() < 0.5 else qs.SUM_DAG, [int(a), int(b)])
            elif r < 0.8:
                C.gate(qs.phase(rng.normal(size=3)), [int(rng.integers(4))])
            elif r < 0.95:
                C.gate(qs.random_unitary(3, seed=int(rng.integers(1 << 30))), [int(rng.integers(4))])
            else:
                a, b = rng.choice(4, 2, replace=False)
                C.gate(qs.random_unitary(9, seed=int(rng.integers(1 << 30))), [int(a), int(b)])
        F = TO.fuse_sums(C)
        assert np.abs(qs.circuit_unitary(C, 4) - qs.circuit_unitary(F, 4)).max() < 1e-12
        assert TW.census(F)["sum"] <= TW.census(C)["sum"]


def test_fuse_sums_ladder_pattern():
    """lad^-1 then lad' on the same pivot: one gate per changed coefficient."""
    C = qs.Circuit(4)
    for t in (1, 2, 3):
        C.gate(qs.SUM_DAG, [0, t])             # inverse ladder, coefficients 1, 1, 1
    for t, s in ((1, qs.SUM), (2, qs.SUM_DAG)):
        C.gate(s, [0, t])                      # next ladder, coefficients 1, 2
    F = TO.fuse_sums(C)
    assert TW.census(F)["sum"] == 2
    assert np.abs(qs.circuit_unitary(C, 4) - qs.circuit_unitary(F, 4)).max() < 1e-13


@pytest.mark.parametrize("which", ["11", "28", "35"])
@pytest.mark.parametrize("mode", ["nt", "ft"])
def test_W_opt_columns(which, mode, m11, m28, m35):
    """Gate level: W|c1> = e^{i a1} chat, W|c2> = e^{i a2} shat, ancillas clean;
    the 28-mode grid now uses the reflection split too."""
    modes = {"11": m11, "28": m28, "35": m35}[which]
    tw = _tw(modes)
    Wd = TO.preset_W(tw, mode)
    assert Wd.info["reflect"] == "general" and Wd.info["n_Y"] > 0
    n = grid.n_trits_needed(modes)
    nq = 2 * n
    k = nq + Wd.n_anc
    C = TW.W_circuit(Wd, list(range(nq)), list(range(nq, k)), k, mode)
    rows = np.zeros((2, k), dtype=np.int8)
    rows[0, :nq], rows[1, :nq] = Wd.c1, Wd.c2
    r, a, tg = SP.sim_sparse(C, rows, np.ones(2), np.arange(2))
    lut = {SP.z1_code(z, n): i for i, z in enumerate(modes)}
    for j, tv in enumerate((tw.chat, tw.shat)):
        got = np.zeros(len(modes), dtype=complex)
        for rr, aa in zip(r[tg == j], a[tg == j]):
            assert not rr[nq:].any() and tuple(rr[:nq]) in lut
            got[lut[tuple(rr[:nq])]] += aa
        assert np.abs(got - np.exp(1j * Wd.alpha[j]) * tv).max() < 1e-12


def test_flag_controls_separate(m11):
    """The pruned flag controls separate c1, c2 from every code of the W support
    with a special pivot level, and are fewer than the 3 non-pivot trits."""
    tw = _tw(m11)
    Wd = TW.build_W(tw, "nt")
    ch = TO.flag_controls(tw, Wd)
    assert len(ch) < 3
    D = TO.W_support(tw, Wd)
    p = Wd.piv
    for d in D:
        if d in (Wd.c1, Wd.c2) or d[p] not in (Wd.c1[p], Wd.c2[p]):
            continue
        assert any(d[q] != Wd.c1[q] for q in ch)


@pytest.mark.parametrize("mode", ["nt", "ft"])
def test_point_opt_sampled_11(m11, mode):
    r = TO.verify_point_opt(_tw(m11), P, 0.9, 2, mode, n_inputs=40, seed=3)
    assert r["max_err"] < 1e-12 and r["max_leak"] < 1e-14


def test_point_opt_pruned_flags_C6_W(m11):
    """C6 W with only the pruned flags (no fusion): still exact."""
    tw = _tw(m11)
    Wd = copy.deepcopy(TW.build_W(tw, "nt"))
    Wd.info["flag_ctrls"] = TO.flag_controls(tw, Wd)
    r = TO.verify_point_opt(tw, P, 1.3, 2, "nt", Wd=Wd, fuse=False, n_inputs=60, seed=4)
    assert r["max_err"] < 1e-12 and r["max_leak"] < 1e-14


def test_point_opt_sampled_28(m28):
    r = TO.verify_point_opt(_tw(m28), P, 0.9, 2, "nt", n_inputs=30, seed=2)
    assert r["max_err"] < 1e-12 and r["max_leak"] < 1e-14


@pytest.mark.parametrize("order", [1, 2])
def test_assembly_opt_small_grid(order):
    """Whole circuit (antisymmetrizer, frames, kinetic, steps) with the C6c W
    and fusion vs the classical collective product, 3 steps, N = 3."""
    tw = _tw(M4)
    asm = AY.build_assembly(M4, P, 3, 0.3, order=order, tw=tw, Wd=TO.preset_W(tw, "nt"),
                            fuse=True)
    orbs = [(0, 1, 2), (0, 5, 10), (3, 4, 9)]
    res = AY.run_evolution(asm, 3, rows0=AY.sorted_rows(asm, orbs))
    psi0 = np.stack([AY.slater_state(o, 12) for o in orbs], 1)
    for j in (1, 2, 3):
        ref = EV.trotter_evolve_collective(M4, P, 3, psi0, 0.3 * j, j, order, twirl=tw)
        assert np.abs(res["states"][j] - ref).max() < 1e-11 and res["leak"][j].max() < 1e-13
    old = AY.census_parts(AY.build_assembly(M4, P, 3, 0.3, order=order, tw=tw))["step"]["sum"]
    assert AY.census_parts(asm)["step"]["sum"] < old


def test_defaults_unchanged(m11):
    """C6 / M1 counts with the defaults (no flag pruning, no fusion)."""
    tw = _tw(m11)
    Wd = TW.build_W(tw, "nt")
    assert "flag_ctrls" not in Wd.info
    s = TW.count_point(tw, P, 0.37, 3, "nt", with_step=False)["point"]["sum"]
    assert s == 170 * 3 + 9 * 3
    asm = AY.build_assembly(m11, P, 3, 0.1, order=1, tw=tw)
    assert asm.info["fuse"] is False


def test_register_cost_c6c(m11):
    """Per-register point cost (W^dag, flags, flags^dag, W, T^dag): C6 170 SUM /
    318 T; the C6c presets 116 SUM (NT) and 234 T (FT) (analysis/c6c/RESULTS.md)."""
    tw = _tw(m11)
    assert TO.register_cost(tw, TW.build_W(tw, "nt"), "nt", fuse=False)["point"]["sum"] == 170
    assert TO.register_cost(tw, TO.preset_W(tw, "nt"), "nt")["point"]["sum"] == 116
    assert TO.register_cost(tw, TW.build_W(tw, "ft"), "ft", fuse=False)["point"]["T"] == 318
    assert TO.register_cost(tw, TO.preset_W(tw, "ft"), "ft")["point"]["T"] == 234


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["nt", "ft"])
def test_point_opt_all_inputs_11(m11, mode):
    r = TO.verify_point_opt(_tw(m11), P, 2.1, 2, mode, all_inputs=True)
    assert r["n_inputs"] == 1089 and r["max_err"] < 1e-12 and r["max_leak"] < 1e-14


@pytest.mark.slow
@pytest.mark.parametrize("order", [1, 2])
def test_assembly_opt_small_grid_ft(order):
    tw = _tw(M4)
    asm = AY.build_assembly(M4, P, 3, 0.3, order=order, mode="ft", tw=tw,
                            Wd=TO.preset_W(tw, "ft"), fuse=True)
    orbs = [(0, 1, 2), (3, 4, 9)]
    res = AY.run_evolution(asm, 2, rows0=AY.sorted_rows(asm, orbs))
    psi0 = np.stack([AY.slater_state(o, 12) for o in orbs], 1)
    ref = EV.trotter_evolve_collective(M4, P, 3, psi0, 0.6, 2, order, twirl=tw)
    assert np.abs(res["states"][2] - ref).max() < 1e-11 and res["leak"][2].max() < 1e-13


@pytest.mark.slow
def test_assembly_opt_11_modes_order2(m11):
    tw = _tw(m11)
    gate = np.array([[1, -1, 0], [1, 1, 0], [0, 0, math.sqrt(2)]]) / math.sqrt(2)
    asm = AY.build_assembly(m11, P, 3, 0.2, order=2, tw=tw, Wd=TO.preset_W(tw, "nt"),
                            fuse=True, flavor_gate=gate)
    res = AY.run_evolution(asm, 2, rows0=AY.sorted_rows(asm, [(1, 2, 3)]))
    psi0 = AY.slater_state((1, 2, 3), 33, gate, 11)[:, None]
    ref = EV.trotter_evolve_collective(m11, P, 3, psi0, 0.4, 2, 2, twirl=tw)
    assert np.abs(res["states"][2] - ref).max() < 1e-11 and res["leak"][2].max() < 1e-13


def test_confine_keeps_physical_support(m11):
    """L3i (opt-in ``confine``): a W confined to the 11 physical codes maps the
    physical span onto itself, and a two-row junction (elimination of
    W^dag T_1 (chat, shat) to the special codes) keeps it there."""
    import itertools
    tw = _tw(m11)
    n = grid.n_trits_needed(tw.modes)
    nq = 2 * n
    pc = [tuple(SP.z1_code(z, n)) for z in tw.modes]
    code = dict(zip(map(tuple, tw.modes), pc))
    c1, c2 = code[(1, 1)], code[(1, -1)]
    ci = [TW._code_index(c) for c in pc]
    E = np.stack([tw.chat, tw.shat], 1).astype(complex)
    cols = []
    for j in range(2):
        v = np.zeros(3 ** nq, complex)
        v[ci] = E[:, j]
        cols.append(v)
    steps, alpha = TO.synth_isometry_fused([(c1, cols[0]), (c2, cols[1])], nq, "ft", keep=pc,
                                           confine=pc)
    piv = [q for q in range(nq) if c1[q] != c2[q]][0]
    Wd = TW.WData(steps, c1, c2, piv, tuple(alpha), 3, {})
    Wm = TO.W_matrix(Wd, nq)
    for j, c in enumerate((c1, c2)):
        assert np.abs(Wm[:, TW._code_index(c)] * np.exp(-1j * alpha[j]) - cols[j]).max() < 1e-12
    allc = list(itertools.product(range(3), repeat=nq))
    assert sorted(TO.W_support(tw, Wd)) == sorted(pc)
    Phi = Wm.conj().T[:, ci]
    v = Phi @ (tw.T(1)[:, None] * E)
    wst, _ = TO.synth_isometry_fused([(c1, v[:, 0]), (c2, v[:, 1])], nq, "ft", keep=pc, confine=pc)
    G = [st.inverse() for st in reversed(wst)]
    out = [Phi[:, j].copy() for j in range(Phi.shape[1])]
    for st in G:
        out = TW._track(out, st, nq)
    Phi1 = np.stack(out, 1)
    sup = {allc[i] for i in np.nonzero(np.abs(Phi1).sum(1) > 1e-11)[0]}
    assert sup <= set(pc)
    w = Phi1 @ (tw.T(1)[:, None] * E)
    for j, c in enumerate((c1, c2)):
        assert abs(abs(w[TW._code_index(c), j]) - 1) < 1e-12
