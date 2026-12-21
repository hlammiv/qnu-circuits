"""C2d (qnu.kinetic.search_walk: walks spanning only D's phase space) and
C2e (qnu.kinmerge: kinetic diagonals merged into the (B) pair terms' boundary
phases), checked exactly: D against exp(i kinetic_phases) on every physical
code (global phase included), merged (B) steps against PairwiseProduct with
gate-level compiled simulation and zero leakage."""
import numpy as np
import pytest

from qnu import assembly as AY
from qnu import assembly_b as AB
from qnu import grid
from qnu import hamiltonians as HM
from qnu import kinetic as KN
from qnu import kinmerge as KM
from qnu import qutrit_sim as qs
from qnu.qutrit_sim import Circuit, SUM, SUM_DAG

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
PARAMS = [P, HM.Params(), HM.Params(dm21=0.13, dm31=-0.4, m2_shift=0.07)]
M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]
FAST = dict(iters=1500, reps=2)


def _diag_on_physical(C, modes, n):
    W = 1 + 2 * n
    U = qs.circuit_unitary(C, W)
    X = KN.physical_levels(modes, n)
    idx = [int(np.ravel_multi_index(tuple(x), (3,) * W)) for x in X]
    assert np.allclose(np.abs(np.diag(U)), 1, atol=1e-12)
    assert np.allclose(U - np.diag(np.diag(U)), 0, atol=1e-12)
    return np.diag(U)[idx]


def test_span_targets_hold_the_phases():
    ms = grid.modes(3, True)
    for sp_ in ("V4",):
        V = KN.span_targets(ms, sp_)
        for p in PARAMS:
            b = KN.kinetic_phases(ms, p, 0.7).reshape(-1)
            x, *_ = np.linalg.lstsq(V, b, rcond=None)
            assert np.abs(V @ x - b).max() < 1e-12
    V3 = KN.span_targets(ms, "V3")
    b = KN.kinetic_phases(ms, P, 0.7).reshape(-1)
    assert np.abs(V3 @ np.linalg.lstsq(V3, b, rcond=None)[0] - b).max() < 1e-12


@pytest.mark.parametrize("zmax,flux", [(3, True), (2, False)])
def test_search_walk_exact_and_not_longer(zmax, flux):
    ms = grid.modes(zmax, flux)
    n = grid.n_trits_needed(ms)
    w = KN.search_walk(ms, n, span="V4", **FAST)
    assert w.n_sum <= KN.find_walk(ms, n).n_sum
    assert w.free == ()
    for p in PARAMS:
        for t in (0.3, 1.7):
            d = _diag_on_physical(KN.diag_walk(ms, p, t, n, walk=w), ms, n)
            assert np.abs(d - np.exp(1j * KN.kinetic_phases(ms, p, t).reshape(-1))).max() < 1e-12


def test_search_walk_params_span():
    ms = grid.modes(3, True)
    n = grid.n_trits_needed(ms)
    w = KN.search_walk(ms, n, span="params", params=P, **FAST)
    d = _diag_on_physical(KN.diag_walk(ms, P, 0.9, n, walk=w), ms, n)
    assert np.abs(d - np.exp(1j * KN.kinetic_phases(ms, P, 0.9).reshape(-1))).max() < 1e-12


def test_walk_with_free_forms_needs_kinmerge():
    ms = grid.modes(3, True)
    n = grid.n_trits_needed(ms)
    w = KN.search_walk(ms, n, span="V4", free=((0, 1, 1, 0, 0),), **FAST)
    with pytest.raises(ValueError):
        KN.diag_walk(ms, P, 0.3, n, walk=w)
    s, l, f = KN.walk_angles_free(ms, P, 0.3, w)
    assert f.shape == (1, 3) and s.shape == (5, 3)


def test_track_and_free_forms():
    C = Circuit(4)
    C.gate(SUM, [2, 0])            # wire 0 (Z) <- Z + z1a
    C.gate(SUM, [3, 2])            # wire 2 (z1a) <- z1a + z1b
    C.gate(qs.phase([0, 0.1, 0.2]), [2])
    C.gate(SUM_DAG, [3, 2])
    C.gate(SUM_DAG, [2, 0])
    tr = KM.track_forms(C, [0, 1, 2, 3])
    assert (0, 0, (1, 0, 1, 0), False) not in tr
    assert (1, 0, (1, 0, 1, 0), False) in tr and (2, 2, (0, 0, 1, 1), True) in tr
    ff = KM.free_forms(C, [0, 1], [2, 3])
    assert list(ff) == [(0, 1, 1)] and ff[(0, 1, 1)][3]
    bad = Circuit(4).gate(SUM, [2, 0])
    with pytest.raises(ValueError):
        KM.track_forms(bad, [0, 1, 2, 3])


def _run(modes, N, dE, orbs, n_steps, mode="nt", span="V4"):
    asm = AB.build_assembly_b(modes, P, N, 0.2, dE, mode=mode, pair_design="mux2")
    mb = KM.build_merged_b(asm, span=span, search=FAST)
    n_sp = 3 * len(modes)
    psi0 = np.stack([AY.slater_state(o, n_sp) for o in orbs], 1)
    cl = AB.classical_states(asm, psi0, n_steps)
    for ns in range(1, n_steps + 1):
        st, lk = KM.run_merged(mb, ns, psi0)
        assert lk < 1e-24
        assert np.abs(st - cl[ns]).max() < 1e-11, ns
    return asm, mb


@pytest.mark.parametrize("N", [2, 3, 4])
def test_merged_step_small_grid_vs_classical(N):
    orbs = {2: [(0, 1), (2, 7)], 3: [(0, 1, 2), (0, 5, 11)], 4: [(0, 1, 2, 3), (0, 1, 6, 11)]}[N]
    asm, mb = _run(M4, N, 0.3, orbs, 3)
    ev = mb.events(6)
    n_pairs = sum(1 for e in ev if e[0] == "P")
    assert n_pairs == sum(len(asm.step_items(j)) for j in range(1, 7))
    # bulk kinetic layers are absorbed; only part of the first and last stays
    assert sum(1 for e in ev if e[0] == "K") <= N + 1


def test_merged_step_ft_small_grid():
    _run(M4, 3, 0.3, [(0, 1, 2)], 2, mode="ft")


def test_merged_step_11_modes():
    ms = [tuple(z) for z in grid.modes(3, True)]
    zi = {z: i for i, z in enumerate(ms)}
    orb = tuple(sorted(zi[z] for z in [(1, -1), (1, 1), (2, 0)]))
    asm, mb = _run(ms, 3, 0.3, [orb], 2)
    cb = AB.census_per_step(asm)["per_step"]
    cm = KM.census_merged(mb)["per_step"]
    assert cm["sum"] <= cb["sum"] and cm["units_ii"] < cb["units_ii"]


def test_defaults_unchanged():
    ms = [tuple(z) for z in grid.modes(3, True)]
    asm = AB.build_assembly_b(M4, P, 3, 0.2, 0.3)
    w = KN.find_walk(M4, 2)
    ref = KN.kinetic_step(M4, P, 0.2, 2, design="walk", wires=list(range(5)), k=5,
                          mass_basis=True, walk=w)
    assert len(asm.kin_local[1.0].ops) == len(ref.ops)
    assert all(np.array_equal(a.U, b.U) and a.targets == b.targets
               for a, b in zip(asm.kin_local[1.0].ops, ref.ops))
    assert KN.find_walk(ms, 2).n_sum == 13
