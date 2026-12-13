"""L3h: the collective (A) step with Clifford + diagonal frames (opt-in).

Default set:
- the words of qnu.phasegrad (df_gate, df_column) are exact, use the stated
  number of diagonals, and contain no non-diagonal rotation;
- qnu.twirl.sink_diagonals is exact (dense unitaries of random circuits) and,
  followed by merge_1q, never increases the rotation count;
- W with frames='pg' is the C6c W operator (dense on the code space, ancillas
  clean) with no non-diagonal rotation, and has the right columns;
- the defaults are unchanged (frames='nondiag', sink off: C6c counts);
- one twirl point (11 modes, N = 2, sampled inputs) and the assembled 4-mode
  N = 3 order-2 FT step against the exact targets, leak 0.
Slow set: the L3h W (rot_weight) and every input of an 11-mode point
(analysis/l3h/verify.py runs the full set)."""
import numpy as np
import pytest

from qnu import assembly as AY
from qnu import evolution as EV
from qnu import grid
from qnu import hamiltonians as HM
from qnu import phasegrad as PG
from qnu import qutrit_sim as qs
from qnu import stateprep as SP
from qnu import twirl as TW
from qnu import twirl_opt as TO

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]
_C: dict = {}


def _tw11():
    if "tw" not in _C:
        _C["tw"] = TW.build_twirl(grid.modes(3, True))
        _C["Wd"] = TO.preset_W(_C["tw"], "ft")
    return _C["tw"], _C["Wd"]


def _kinds(C):
    c = TW.census(C)
    return c["nondiag"], c["single"] + c["general"]


def test_df_gate_exact_and_counts():
    """Haar-random gates: <= 3 interior diagonals; two-level gates (real
    rotation, the Hadamard of the U_g frames): exactly 3 interior, exact
    including the global phase; a monomial gate needs one diagonal."""
    rng = np.random.default_rng(3)
    r = np.sqrt(0.5)
    gates = [qs.random_unitary(3, seed=int(s)) for s in rng.integers(1 << 30, size=3)]
    c, s = np.cos(0.4), np.sin(0.4)
    gates += [np.array([[1, 0, 0], [0, r, r], [0, r, -r]], dtype=complex),
              np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=complex) * np.exp(0.3j)]
    for i, U in enumerate(gates):
        w = PG.df_gate(U)
        assert np.abs(PG.word_matrix(w) - U).max() < 1e-12
        cnt = PG.word_counts(w)
        assert cnt["interior"] <= 3 and cnt["diag"] <= 5
        if i >= 3:
            assert cnt["interior"] == 3
        Cw = PG.word_emit(qs.Circuit(1), w, 0)
        assert np.abs(qs.circuit_unitary(Cw, 1) - U).max() < 1e-12
        assert _kinds(Cw)[0] == 0
    Pm = qs.X_PLUS @ qs.phase([0.1, 0.7, -0.2])
    w = PG.df_gate(Pm)
    assert PG.word_counts(w)["diag"] == 1 and np.abs(PG.word_matrix(w) - Pm).max() < 1e-13


def test_df_column_exact():
    """A|0> ~ v for two-level real, three-level real and complex v (at most
    2 interior diagonals plus one boundary diagonal); basis states and
    equal-modulus vectors are free or one diagonal."""
    rng = np.random.default_rng(4)
    vs = [np.array([np.cos(t), np.sin(t), 0]) for t in rng.uniform(0.1, 3, 3)]
    vs += [rng.normal(size=3), rng.normal(size=3) + 1j * rng.normal(size=3)]
    for v in vs:
        v = v / np.linalg.norm(v)
        w = PG.df_column(v)
        x = PG.word_matrix(w)[:, 0]
        assert abs(abs(np.vdot(v, x)) - 1) < 1e-12
        cnt = PG.word_counts(w)
        assert cnt["interior"] <= 2 and cnt["diag"] <= 3
    w = PG.df_column(np.array([0, 0, 1.0]))
    assert PG.word_counts(w)["diag"] == 0
    w = PG.df_column(np.exp(1j * np.array([0.1, 0.5, 2.0])) / np.sqrt(3))
    assert PG.word_counts(w)["diag"] == 1


def test_sink_diagonals_exact_random():
    """Random 4-qutrit circuits (SUMs, diagonal rotations, exact diagonals,
    permutations with phases, F, random non-diagonal gates, two-qutrit
    diagonals and dense two-qutrit gates, controlled gates): the sunk circuit
    has the same unitary (global phase included), the same SUMs and, after
    merge_1q, never more rotations than merge_1q alone."""
    rng = np.random.default_rng(7)
    for trial in range(25):
        C = qs.Circuit(4)
        for _ in range(45):
            r = rng.random()
            q = int(rng.integers(4))
            a, b = (int(x) for x in rng.choice(4, 2, replace=False))
            if r < 0.3:
                C.gate(qs.SUM if rng.random() < 0.5 else qs.SUM_DAG, [a, b])
            elif r < 0.55:
                C.gate(qs.phase(rng.normal(size=3)), [q], label="rot:x" if rng.random() < .5 else "")
            elif r < 0.62:
                C.gate(qs.phase([0, 2 * np.pi / 9, -2 * np.pi / 9]), [q])
            elif r < 0.7:
                C.gate(qs.X_PLUS @ qs.phase(rng.normal(size=3)), [q])
            elif r < 0.78:
                C.gate(qs.HADAMARD, [q])
            elif r < 0.84:
                C.gate(qs.random_unitary(3, seed=int(rng.integers(1 << 30))), [q])
            elif r < 0.9:
                C.gate(np.diag(np.exp(1j * rng.normal(size=9))), [a, b])
            elif r < 0.95:
                C.gate(qs.random_unitary(9, seed=int(rng.integers(1 << 30))), [a, b])
            else:
                C.controlled(qs.random_unitary(3, seed=int(rng.integers(1 << 30))), [a], [1], [b])
        S = TW.sink_diagonals(C)
        assert np.abs(qs.circuit_unitary(C, 4) - qs.circuit_unitary(S, 4)).max() < 1e-11
        c0, c1 = TW.census(TW.merge_1q(C)), TW.census(TW.merge_1q(S))
        assert c1["sum"] == c0["sum"]
        assert c1["single"] + c1["general"] + c1["nondiag"] <= \
            c0["single"] + c0["general"] + c0["nondiag"]


def _W_dense(Wd, frames):
    nq = 4
    k = nq + Wd.n_anc
    C = TW.W_circuit(Wd, list(range(nq)), list(range(nq, k)), k, "ft", frames=frames)
    rows = np.zeros((81, k), dtype=np.int8)
    rows[:, :nq] = np.array(np.unravel_index(np.arange(81), (3,) * nq)).T
    rr, aa, tg = SP.sim_sparse(C, rows, np.ones(81), np.arange(81))
    M = np.zeros((81, 81), dtype=complex)
    dirty = 0.0
    for r_, a, t in zip(rr, aa, tg):
        if r_[nq:].any():
            dirty += abs(a) ** 2
            continue
        M[int(np.ravel_multi_index(tuple(r_[:nq]), (3,) * nq)), t] += a
    return M, dirty, C


def test_W_pg_is_the_C6c_W():
    """frames='pg' changes the gates, not the operator: the 81 x 81 action of
    W on the code space equals the C6c FT W, the ancillas end clean, and the
    W circuit has no non-diagonal rotation (and fewer rotations in all)."""
    tw, Wd = _tw11()
    Mn, dn, Cn = _W_dense(Wd, "nondiag")
    Mp, dp, Cp = _W_dense(Wd, "pg")
    assert dn < 1e-24 and dp < 1e-24
    assert np.abs(Mn - Mp).max() < 1e-12
    nd, rot = _kinds(TW.sink_diagonals(Cp))
    nd0, rot0 = _kinds(TW.merge_1q(Cn))
    assert nd == 0 and nd0 > 0
    assert rot < 5 * nd0 + rot0
    i1 = TW._code_index(Wd.c1)
    lut = [TW._code_index(SP.z1_code(z, 2)) for z in tw.modes]
    assert np.abs(Mp[lut, i1] * np.exp(-1j * Wd.alpha[0]) - tw.chat).max() < 1e-12


def test_defaults_unchanged():
    """No option: C6c FT counts of one register-point and of W."""
    tw, Wd = _tw11()
    c = TO.register_cost(tw, Wd, "ft")
    assert (c["W"]["sum"], c["W"]["T"], c["W"]["nondiag"]) == (119, 96, 22)
    ref = TO.register_cost(tw, Wd, "ft", frames="nondiag", sink=False)
    assert c["point"] == ref["point"]
    p1, _, _ = TW.point_pieces(tw, P, 0.1, 2, "ft", Wd=Wd)
    p2, _, _ = TW.point_pieces(tw, P, 0.1, 2, "ft", Wd=Wd, frames="nondiag")
    for (n1, a), (n2, b) in zip(p1, p2):
        assert n1 == n2 and len(a.ops) == len(b.ops)
        assert all(np.array_equal(x.U, y.U) and x.targets == y.targets
                   for x, y in zip(a.ops, b.ops))


def test_point_pg_against_exact():
    """One 11-mode point, N = 2, frames='pg' + sink: exact group
    exponentials (global phase included) on 150 random inputs, leak 0, no
    non-diagonal rotation."""
    tw, Wd = _tw11()
    rng = np.random.default_rng(2)
    inp = rng.integers(0, 33, size=(150, 2))
    o = TO.verify_point_opt(tw, P, 2.1, 2, "ft", Wd=Wd, inputs=inp, frames="pg", sink=True)
    assert o["max_err"] < 1e-11 and o["max_leak"] < 1e-20
    C, _, _ = TO.point_circuit_opt(tw, P, 2.1, 2, "ft", Wd=Wd, frames="pg", sink=True)
    assert TW.census(C)["nondiag"] == 0


@pytest.mark.parametrize("order", [2])
def test_small_assembly_pg(order):
    """Whole 4-mode N = 3 FT circuit with frames='pg' and sink against the
    classical collective product (3 steps), register leak 0."""
    tw = TW.build_twirl(M4)
    dt, n_steps = 0.3, 3
    asm = AY.build_assembly(M4, P, 3, dt, order=order, mode="ft", tw=tw,
                            Wd=TO.preset_W(tw, "ft"), fuse=True, frames="pg", sink=True)
    orbs = [(0, 1, 2), (0, 5, 10), (3, 4, 9)]
    out = AY.run_evolution(asm, n_steps, rows0=AY.sorted_rows(asm, orbs))
    psi0 = np.stack([AY.slater_state(o, 12) for o in orbs], 1)
    for j in range(1, n_steps + 1):
        ref = EV.trotter_evolve_collective(M4, P, 3, psi0, dt * j, j, order, twirl=tw)
        assert np.abs(out["states"][j] - ref).max() < 1e-11
        assert out["leak"][j].max() < 1e-20
    assert TW.census(asm.body())["nondiag"] == 0


def _axis11():
    if "Wa" not in _C:
        tw, _ = _tw11()
        _C["Wa"] = TO.build_W_opt(tw, "ft", c1=(1, 0, 1, 0), c2=(1, 0, 1, 2), col_order=[1, 0],
                                  seed=None, noise=0.0, steps="axis")
    return _C["Wa"]


def test_axis_W_columns_and_no_nondiag():
    """W from Clifford-axis steps: the two special columns are chat and the
    second group column, ancillas clean, no non-diagonal rotation, and fewer
    rotations than the pg emission of the C6c W."""
    tw, Wd = _tw11()
    Wa = _axis11()
    assert Wa.info["steps"] == "axis"
    M, dirty, C = _W_dense(Wa, "pg")
    assert dirty < 1e-24
    assert np.allclose(M.conj().T @ M, np.eye(81), atol=1e-11)
    i1 = TW._code_index(Wa.c1)
    lut = [TW._code_index(SP.z1_code(z, 2)) for z in tw.modes]
    assert np.abs(M[lut, i1] * np.exp(-1j * Wa.alpha[0]) - tw.chat).max() < 1e-12
    nd, rot = _kinds(TW.sink_diagonals(C))
    _, _, Cp = _W_dense(Wd, "pg")
    assert nd == 0 and rot < _kinds(TW.sink_diagonals(Cp))[1]


def test_axis_point_against_exact():
    """One 11-mode point, N = 2, axis W + frames='pg' + sink: exact group
    exponentials on 150 random inputs, leak 0."""
    tw, _ = _tw11()
    rng = np.random.default_rng(5)
    inp = rng.integers(0, 33, size=(150, 2))
    o = TO.verify_point_opt(tw, P, 2.1, 2, "ft", Wd=_axis11(), inputs=inp, frames="pg", sink=True)
    assert o["max_err"] < 1e-11 and o["max_leak"] < 1e-20


def test_axis_requires_pg_ft():
    """Axis steps have no 'nondiag' / NT emission: asking for one raises."""
    Wa = _axis11()
    with pytest.raises(NotImplementedError):
        TW.W_circuit(Wa, [0, 1, 2, 3], list(range(4, 4 + Wa.n_anc)), 4 + Wa.n_anc, "ft",
                     frames="nondiag")
