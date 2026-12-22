"""C5w: the cheaper mux-tree W and pair term (qnu.muxw), checked exactly:
line fits and walks against dense targets, W against check_W, the pair term
column by column against evolution.U_pair_rank1 (global phase included, zero
leak), and the assembled (B) step against the classical pairwise product."""
import itertools

import numpy as np
import pytest

from qnu import assembly as AY
from qnu import assembly_b as AB
from qnu import grid
from qnu import hamiltonians as HM
from qnu import muxw as MW
from qnu import pairterm as PTm
from qnu import qutrit_sim as qs
from qnu import resources as rs
from qnu import stateprep as SP

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]
_CACHE: dict = {}
_PT: dict = {}


def _pt(modes, params, t, **kw):
    """MW.pair_term_mux2, memoized over the module (many tests build the same
    pair term; the result is only read).  W_cache is a pure tree memo and is
    not part of the key; the OMP engine is."""
    key = (tuple(map(tuple, modes)), repr(params), float(t), MW.OMP_ENGINE,
           repr(sorted((k, v) for k, v in kw.items() if k != "W_cache")))
    if key not in _PT:
        _PT[key] = MW.pair_term_mux2(modes, params, t, **kw)
    return _PT[key]


def _cols(n=120, seed=1):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(1089, size=n, replace=False))


def _dense_diag(C, k):
    U = qs.circuit_unitary(C, k)
    assert np.allclose(U, np.diag(np.diag(U)), atol=1e-12)
    return np.angle(np.diag(U))


@pytest.mark.parametrize("method,gate", [("rank", "general"), ("omp", "general"),
                                         ("best", "general"), ("rank", "single"),
                                         ("omp", "single")])
def test_fit_lines_and_walk_exact(method, gate):
    """F(c,1) - F(c,0) = theta on random points (structured values), and the
    SUM walk realises F exactly (dense check, 4 qutrits)."""
    rng = np.random.default_rng(3)
    m = 3
    pts = [tuple(p) for p in itertools.product(range(3), repeat=m) if rng.random() < 0.6]
    vals = rng.choice([0.0, 0.7, 1.9], size=len(pts))
    cons = [(i, 1, 0, float(v)) for i, v in enumerate(vals)]
    L = MW.fit_lines(pts, cons, m, line_gate=gate, method=method)
    if gate == "single":
        assert all(np.count_nonzero(np.abs(v) > 1e-14) == 1 for v in L.values())
    F = MW._lines_to_F(L, m)
    for c, v in zip(pts, vals):
        assert abs(F[c + (1,)] - F[c + (0,)] - v) < 1e-10
    for r in (1, 3):
        C = MW.line_walk(L, [0, 1, 2], 3, 4 + (r - 1), n_pivots=r, anc=[4, 5][:r - 1])
        ph = _dense_diag(C, 4 + (r - 1)).reshape((3,) * (4 + r - 1))
        ph = ph[(Ellipsis,) + (0,) * (r - 1)]           # copies start and end in |0>
        d = ph - F
        assert np.max(np.abs(np.angle(np.exp(1j * (d - d.flat[0]))))) < 1e-10


def test_shift_lookup_and_ctrl_negate():
    tab = {(a, b): int((a, b) != (0, 0)) for a in range(3) for b in range(3)}
    C = MW.shift_lookup([0, 1], tab, 2, 3)
    U = qs.circuit_unitary(C, 3)
    for (a, b), g in tab.items():
        col = U[:, (a * 3 + b) * 3]
        assert abs(abs(col[(a * 3 + b) * 3 + g]) - 1) < 1e-12
    N = qs.circuit_unitary(MW.ctrl_negate(0, 1, 2), 2)
    for f in (0, 1):
        for t in range(3):
            assert abs(abs(N[f * 3 + ((-t) % 3 if f else t), f * 3 + t]) - 1) < 1e-12
    # the f-only phases: identical on every t
    for f in (0, 1):
        ph = [N[f * 3 + ((-t) % 3 if f else t), f * 3 + t] for t in range(3)]
        assert np.allclose(ph, ph[0], atol=1e-12)


@pytest.mark.parametrize("kw", [dict(), dict(fit="best"), dict(line_gate="single"),
                                dict(n_pivots=3)])
def test_W_mux2_A_11(m11, kw):
    lay = SP.Layout.standalone(2)
    terms = SP.prep_terms(m11, None, n=2)
    if "n_pivots" in kw:
        kw = dict(kw, anc=lay.anc[:2])
    W, info = MW.build_W_mux2(terms, lay, **kw)
    r = SP.check_W(W, terms, lay)
    assert r["max_err"] < 1e-12 and r["max_leak"] < 1e-24
    if not kw:
        assert rs.nearterm_counts(W)["n2"] < 346               # old mux W: 346 SUM


def test_W_mux2_free_on_other_inputs_still_clean(m11):
    """Ancillas (depth copies) return to |0> on every input, not only on |Z,0>."""
    lay = SP.Layout.standalone(2)
    terms = SP.prep_terms(m11, None, n=2)
    T, _ = MW.build_tree(terms, lay, n_pivots=3, anc=lay.anc[:2])
    rng = np.random.default_rng(0)
    rows = np.zeros((40, lay.k), dtype=np.int8)
    rows[:, lay.z1] = rng.integers(0, 3, (40, len(lay.z1)))
    rows[:, lay.Z] = rng.integers(0, 3, (40, len(lay.Z)))
    r, a, t = SP.sim_sparse(T, rows, np.ones(40), np.arange(40))
    assert not np.any(r[:, lay.anc[:2]][np.abs(a) > 1e-12])


@pytest.mark.parametrize("dE,kw", [
    (0.0, dict()),
    (0.0, dict(lines="full", phase="layer", flavor_share=False, label_offsets=False)),
    (0.3, dict(phase="layer")),
    (1.0, dict(sym="y")),
    (0.0, dict(sym="y", fit="best")),
    (0.3, dict(sym="y", n_pivots=3)),
    (None, dict(sym="y", line_gate="single")),
    (0.0, dict(sym="y", fit="best", line_gate="single")),
])
def test_pair_term_mux2_sampled(m11, dE, kw):
    t = 0.37
    PT = _pt(m11, P, t, dE_tol=dE, W_cache=_CACHE, **kw)
    r = PTm.verify_pair_term(PT, m11, P, t, dE_tol=dE, cols=_cols())
    assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24


def test_pair_term_mux2_reproduces_old_counts(m11):
    """All options off = the committed C5 mux-layered pair term (1424 SUM)."""
    PT = _pt(m11, P, 0.37, dE_tol=0.0, lines="full", phase="layer",
                           flavor_share=False, label_offsets=False, W_cache=_CACHE)
    assert rs.nearterm_counts(PT.circuit)["n2"] == 1424


@pytest.mark.slow
@pytest.mark.parametrize("dE", [0.0, 0.3, 1.0])
def test_pair_term_mux2_all_columns(m11, dE):
    for t in (0.37, 2.1):
        PT = _pt(m11, P, t, dE_tol=dE, sym="y", fit="best", order="search",
                               W_cache=_CACHE)
        r = PTm.verify_pair_term(PT, m11, P, t, dE_tol=dE)
        assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24


def _check_asm(modes, N, dE, orbs, n_steps, n_direct, opts, order=2, mode="nt"):
    asm = AB.build_assembly_b(modes, P, N, 0.2, dE, order=order, mode=mode,
                              pair_design="mux2", pair_opts=opts)
    n_sp = 3 * len(modes)
    rows0 = AB.sorted_rows_b(asm, orbs)
    psi0 = np.stack([AY.slater_state(o, n_sp) for o in orbs], 1)
    r = AB.run_compiled(asm, n_steps, rows0=rows0)
    assert r["piece_leak"] < 1e-24
    cl = AB.classical_states(asm, psi0, n_steps)
    for j in range(n_steps + 1):
        assert np.abs(r["states"][j] - cl[j]).max() < 1e-11, j
    if n_direct:
        v, lk = AB.run_direct(asm, n_direct, rows0)
        assert np.abs(v - r["states"][n_direct]).max() < 1e-11 and lk.max() < 1e-24
    return asm


def test_assembly_b_mux2_small_grid():
    _check_asm(M4, 3, 0.0, [(0, 1, 2), (0, 5, 10)], 3, 1, dict(sym="y", fit="best"))
    asm = _check_asm(M4, 4, 0.3, [(0, 1, 2, 3)], 2, 1, dict(sym="y"))
    assert asm.k == 4 * 5 + 8


def test_assembly_b_mux2_11_modes():
    m = grid.modes(3, True)
    zi = {z: i for i, z in enumerate(m)}
    lo = sorted([zi[(1, -1)], zi[(1, 1)], zi[(2, 0)]])
    asm = _check_asm(m, 3, 0.3, [tuple(lo), (lo[0], lo[1], 11 + lo[2])], 2, 1,
                     dict(sym="y", fit="best"))
    assert asm.k == 23


# ---------------------------------------------------------------------------
# L1c2 fault-tolerant options
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("opts", [dict(ft_opt="exact"), dict(ft_opt="mbu"),
                                  dict(ft_opt="mbu", ft_negate=True),
                                  dict(ft_opt="exact", ft_negate=True),
                                  dict(ft_opt="mbu", line_gate="single")])
@pytest.mark.parametrize("dE", [0.0, 1.0])
def test_pair_term_mux2_ft_options(m11, dE, opts):
    from qnu import ftmbu as FM
    from qnu import twirl as TW
    PT = _pt(m11, P, 0.37, dE_tol=dE, adder="ours_ft", sym="y", W_cache=_CACHE,
                           **opts)
    r = PTm.verify_pair_term(PT, m11, P, 0.37, dE_tol=dE, cols=_cols(150))
    assert r["max_err"] < 1e-12 and r["max_leak"] < 1e-24
    T = [TW.census(FM.realize(PT.circuit, m))["T"] for m in (1, 2)]
    assert T[0] == T[1]
    ref = {0.0: 462, 1.0: 378}[dE]               # C5w, same tree options
    if opts == dict(ft_opt="mbu"):    # single-level lines: Phi may land a few T-type phases
        assert T[0] == {0.0: 192, 1.0: 144}[dE]
    if opts == dict(ft_opt="exact"):
        assert T[0] == ref - 96


def test_ft_opt_needs_ft_adder():
    with pytest.raises(ValueError):
        _pt(M4, P, 0.3, dE_tol=0.0, ft_opt="mbu")


# ---------------------------------------------------------------------------
# C5h: support-restricted zero flag, junction merges
# ---------------------------------------------------------------------------
def test_flag_forms_and_support_flag():
    """The chosen forms vanish together only at c = 0 on the given codes, the
    pivots satisfy the in-place condition, and the flag circuit computes
    exactly [all forms = 0] on every z1 input with clean ancillas (exact
    uncompute) on all 81 codes x random flavour-free rows."""
    rng = np.random.default_rng(5)
    allc = [c for c in itertools.product(range(3), repeat=4) if any(c)]
    for trial in range(6):
        nz = [allc[i] for i in rng.choice(len(allc), size=12, replace=False)]
        pf, cost = MW.flag_forms(nz, 4)
        assert cost <= 18
        assert cost == sum(sum(1 for v in f if v) - 1 for _, f in pf) + 6 * (len(pf) - 1)
        for c in nz:
            assert any(np.dot(f, c) % 3 for _, f in pf)
        for i, (p, f) in enumerate(pf):
            assert f[p] == 1
            assert all(g[p] == 0 for j, (_, g) in enumerate(pf) if j != i)
        z1, anc, k = [0, 1, 2, 3], [4, 5, 6], 7
        comp, (yw, yv), un = MW.support_flag(pf, z1, anc, k)
        rows = np.zeros((81, k), dtype=np.int8)
        rows[:, :4] = np.array(list(itertools.product(range(3), repeat=4)))
        r, a, t = SP.sim_sparse(comp, rows, np.ones(81), np.arange(81))
        for rr, tt in zip(r, t):
            c = rows[tt, :4]
            zero = all(np.dot(f, c) % 3 == 0 for _, f in pf)
            assert (rr[yw] == yv) == zero
        r2, a2, t2 = SP.sim_sparse(qs.Circuit(k).extend(comp).extend(un), rows, np.ones(81),
                                   np.arange(81))
        assert np.array_equal(r2[np.argsort(t2)], rows)
        assert np.allclose(a2, 1.0)


@pytest.mark.parametrize("dE,kw", [
    (0.0, dict(sym="y", flag="support")),
    (0.0, dict(sym="y", junction=True)),
    (0.0, dict(sym="y", flag="support", junction=True)),
    (1.0, dict(sym="y", flag="support", junction=True)),
    (0.3, dict(sym="y", fit="best", flag="support", junction=True)),
    (0.0, dict(flag="support", junction=True)),
    (None, dict(sym="y", flag="support", junction=True, line_gate="single")),
])
def test_pair_term_c5h_sampled(m11, dE, kw):
    t = 0.37
    PT = _pt(m11, P, t, dE_tol=dE, W_cache=_CACHE, **kw)
    r = PTm.verify_pair_term(PT, m11, P, t, dE_tol=dE, cols=_cols())
    assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24
    if kw.get("flag") == "support" and dE is not None:
        base = {k_: v for k_, v in kw.items() if k_ not in ("flag", "junction")}
        PT0 = _pt(m11, P, t, dE_tol=dE, W_cache=_CACHE, **base)
        assert rs.nearterm_counts(PT.circuit)["n2"] < rs.nearterm_counts(PT0.circuit)["n2"]


def test_c5h_defaults_unchanged(m11):
    """flag='tree', junction=False is the C5w circuit, op for op (805 SUM for
    sym='y' rank fits at dE_tol = 0)."""
    A = _pt(m11, P, 0.37, dE_tol=0.0, sym="y", W_cache=_CACHE)
    B = _pt(m11, P, 0.37, dE_tol=0.0, sym="y", W_cache=_CACHE, flag="tree",
                          junction=False)
    assert len(A.circuit.ops) == len(B.circuit.ops)
    for o1, o2 in zip(A.circuit.ops, B.circuit.ops):
        assert o1.targets == o2.targets and o1.controls == o2.controls and o1.label == o2.label
        assert np.array_equal(o1.U, o2.U)
    assert rs.nearterm_counts(A.circuit)["n2"] == 805


@pytest.mark.parametrize("dE", [0.0, 1.0])
def test_pair_term_c5h_ft_mbu(m11, dE):
    from qnu import ftmbu as FM
    from qnu import twirl as TW
    kw = dict(adder="ours_ft", sym="y", ft_opt="mbu", W_cache=_CACHE)
    PT = _pt(m11, P, 0.37, dE_tol=dE, flag="support", junction=True, **kw)
    r = PTm.verify_pair_term(PT, m11, P, 0.37, dE_tol=dE, cols=_cols(150))
    assert r["max_err"] < 1e-12 and r["max_leak"] < 1e-24
    T = [TW.census(FM.realize(PT.circuit, m))["T"] for m in (1, 2)]
    assert T[0] == T[1]
    assert T[0] < {0.0: 192, 1.0: 144}[dE]          # L1c2 MBU, same trees


@pytest.mark.slow
@pytest.mark.parametrize("dE", [0.0, 0.3, 1.0])
def test_pair_term_c5h_all_columns(m11, dE):
    for t in (0.37, 2.1):
        PT = _pt(m11, P, t, dE_tol=dE, sym="y", fit="best", order="search",
                               flag="support", junction=True, W_cache=_CACHE)
        r = PTm.verify_pair_term(PT, m11, P, t, dE_tol=dE)
        assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24


def test_assembly_b_c5h_small_grid():
    _check_asm(M4, 3, 0.0, [(0, 1, 2), (0, 5, 10)], 3, 1,
               dict(sym="y", fit="best", flag="support", junction=True))


@pytest.mark.slow
def test_assembly_b_c5h_11_modes():
    m = grid.modes(3, True)
    zi = {z: i for i, z in enumerate(m)}
    lo = sorted([zi[(1, -1)], zi[(1, 1)], zi[(2, 0)]])
    orbs = [tuple(lo), (lo[0], lo[1], 11 + lo[2])]
    opts = dict(sym="y", fit="best", flag="support", junction=True)
    _check_asm(m, 3, 0.0, orbs, 2, 1, opts)
    _check_asm(m, 3, 0.3, orbs, 2, 0, dict(opts, ft_opt="mbu"), mode="ft")


# ---------------------------------------------------------------------------
# C5j: free inactive labels, flag-aware tree choice, a global z1 frame
# ---------------------------------------------------------------------------
def test_frame_map_and_circuit():
    """frame_circuit realises frame_map on all 81 z1 codes (and its inverse
    undoes it); framed_terms moves codes and keeps amplitudes."""
    ops = [(2, 3, 1), (0, 3, 2), (1, 0, 1)]
    k = 4
    C = MW.frame_circuit(ops, [0, 1, 2, 3], k)
    rows = np.array(list(itertools.product(range(3), repeat=4)), dtype=np.int8)
    r, a, t = SP.sim_sparse(C, rows, np.ones(81), np.arange(81))
    for rr, tt in zip(r, t):
        assert tuple(int(x) for x in rr) == MW.frame_map(ops, rows[tt])
    r2, _, t2 = SP.sim_sparse(qs.Circuit(k).extend(C).extend(C.inverse()), rows, np.ones(81),
                              np.arange(81))
    assert np.array_equal(r2[np.argsort(t2)], rows)
    with pytest.raises(ValueError):
        MW.frame_circuit([(1, 1, 1)], [0, 1, 2, 3], k)


def test_prune_label_free():
    labels = {(0, 0): 0.5, (0, 1): 0.5, (1, 0): 0.2, (1, 1): 0.0, (2, 2): 0.7}
    # only (0, 0) and (1, 0) must stay apart: the first trit suffices
    assert MW.prune_label_free([10, 11], labels, {(0, 0), (1, 0)}) == [0]
    assert MW.prune_label_free([10, 11], labels, set()) == []


@pytest.mark.parametrize("dE,kw", [
    (0.0, dict(inactive="auto")),
    (1.0, dict(inactive="auto", junction=True)),
    (0.3, dict(inactive="free")),
    (0.0, dict(z1_frame=[(2, 3, 1), (0, 3, 2)])),
    (1.0, dict(tree_spec=[((2, 1, 0, 3), "best"), ((2, 0, 1, 3), "best")], inactive="auto")),
])
def test_pair_term_c5j_sampled(m11, dE, kw):
    t = 0.37
    base = dict(sym="y", flag="support", fit="best")
    PT = _pt(m11, P, t, dE_tol=dE, W_cache=_CACHE, **base, **kw)
    r = PTm.verify_pair_term(PT, m11, P, t, dE_tol=dE, cols=_cols())
    assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24
    if kw.get("inactive") == "auto" and "tree_spec" not in kw:
        # the same trees and flags, a cheaper label diagonal
        PT0 = _pt(m11, P, t, dE_tol=dE, W_cache=_CACHE, **base,
                                **{k_: v for k_, v in kw.items() if k_ != "inactive"})
        assert rs.nearterm_counts(PT.circuit)["n2"] < rs.nearterm_counts(PT0.circuit)["n2"]
        assert sum(f["lines"] for f in PT.info["flavor"]) < \
            sum(f["lines"] for f in PT0.info["flavor"])


def test_pair_term_c5j_ft_mbu(m11):
    """inactive='auto' with the Clifford+T adder and MBU: exact, equal T on
    both branches, no more T than C5h (the flags are unchanged)."""
    from qnu import ftmbu as FM
    from qnu import twirl as TW
    kw = dict(adder="ours_ft", sym="y", ft_opt="mbu", flag="support", W_cache=_CACHE)
    PT = _pt(m11, P, 0.37, dE_tol=0.0, inactive="auto", **kw)
    r = PTm.verify_pair_term(PT, m11, P, 0.37, dE_tol=0.0, cols=_cols(150))
    assert r["max_err"] < 1e-12 and r["max_leak"] < 1e-24
    T = [TW.census(FM.realize(PT.circuit, m))["T"] for m in (1, 2)]
    assert T[0] == T[1]
    PT0 = _pt(m11, P, 0.37, dE_tol=0.0, **kw)
    assert T[0] == TW.census(FM.realize(PT0.circuit, 1))["T"]


@pytest.mark.slow
def test_order_flag_small_grid():
    """order='flag' (flag-aware search over every order x fit) on 4 modes:
    exact on every column, and its objective is minimal over the table."""
    PT = _pt(M4, P, 0.37, dE_tol=0.0, sym="y", flag="support", order="flag",
                           inactive="auto")
    r = PTm.verify_pair_term(PT, M4, P, 0.37, dE_tol=0.0)
    assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24
    for ti in PT.info["tree"]:
        tab = ti.extra["search"]
        o, f = ti.extra["spec"]
        chosen = [x for x in tab if x["order"] == list(o) and x["fit"] == f][0]
        assert chosen["obj"] == min(x["obj"] for x in tab)


def test_c5j_bad_options(m11):
    with pytest.raises(ValueError):
        _pt(M4, P, 0.3, dE_tol=0.0, inactive="maybe")
    with pytest.raises(ValueError):
        _pt(M4, P, 0.3, dE_tol=0.0, order="flag")
    with pytest.raises(ValueError):
        _pt(M4, P, 0.3, dE_tol=0.0, inactive="auto", label_offsets=False)


def test_assembly_b_c5j_small_grid():
    _check_asm(M4, 3, 0.0, [(0, 1, 2), (0, 5, 10)], 3, 1,
               dict(sym="y", fit="best", flag="support", junction=True, inactive="auto",
                    z1_frame=[(0, 1, 1)]))


# the C5j configuration per window (analysis/c5j: searched trees, frame)
C5J = {
    0.0: dict(tree_spec=[((1, 2, 0, 3), "best"), ((2, 0, 1, 3), "best"), ((0, 3, 1, 2), "best"),
                         ((0, 1, 2, 3), "best")], z1_frame=[(0, 1, 2)]),
    0.3: dict(tree_spec=[((0, 2, 1, 3), "best"), ((0, 3, 2, 1), "best")], z1_frame=[(3, 2, 1)]),
    1.0: dict(tree_spec=[((2, 0, 1, 3), "best"), ((2, 0, 1, 3), "best")], z1_frame=[(0, 1, 1)]),
}


@pytest.mark.slow
@pytest.mark.parametrize("dE", sorted(C5J))
def test_pair_term_c5j_all_columns(m11, dE):
    """The C5j pair term (NT at two times, FT MBU) on all 1089 columns, with
    fewer SUM than C5h; FT T equal on both branches and within 2 of C5h's
    (at dE_tol = 0.3 the frame lets Phi land 2 more T-type phases)."""
    from qnu import ftmbu as FM
    from qnu import twirl as TW
    base = dict(sym="y", fit="best", order="search", flag="support", junction=True)
    kw = dict(base, inactive="auto", **C5J[dE])
    for t in (0.37, 2.1):
        PT = _pt(m11, P, t, dE_tol=dE, W_cache=_CACHE, **kw)
        r = PTm.verify_pair_term(PT, m11, P, t, dE_tol=dE)
        assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24
    PT0 = _pt(m11, P, 0.37, dE_tol=dE, W_cache=_CACHE, **base)
    PT = _pt(m11, P, 0.37, dE_tol=dE, W_cache=_CACHE, **kw)
    assert rs.nearterm_counts(PT.circuit)["n2"] < rs.nearterm_counts(PT0.circuit)["n2"]
    ft = dict(adder="ours_ft", ft_opt="mbu")
    F = _pt(m11, P, 0.37, dE_tol=dE, W_cache=_CACHE, **kw, **ft)
    r = PTm.verify_pair_term(F, m11, P, 0.37, dE_tol=dE)
    assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24
    T = [TW.census(FM.realize(F.circuit, m))["T"] for m in (1, 2)]
    F0 = _pt(m11, P, 0.37, dE_tol=dE, W_cache=_CACHE, **base, **ft)
    assert T[0] == T[1] <= TW.census(FM.realize(F0.circuit, 1))["T"] + 2


# ---------------------------------------------------------------------------
# C10g: wrapped Z label (z_label='wrapped')
# ---------------------------------------------------------------------------
def test_wrapped_z_trits_and_code():
    """Alias-free wrapped Z trits per grid; the adder on a wrapped layout
    leaves exactly zcode_fn(nZ=...) on every pair of modes."""
    from qnu import truncation as tr
    assert PTm.wrapped_z_trits(grid.modes(3, True)) == (2, 2)
    assert PTm.wrapped_z_trits(grid.modes(4, True)) == (2, 3)
    assert PTm.wrapped_z_trits(grid.modes(3, False)) == (3, 3)
    m = grid.modes(4, True)
    nZ = PTm.wrapped_z_trits(m)
    assert tr.aliased_blocks(m, nZ) == []
    L = PTm.make_layout(2, 4, nZ=nZ)
    assert (len(L.Zx), len(L.Zy), L.k) == (2, 3, PTm.make_layout(2, 4).k - 1)
    zc = PTm.zcode_fn("ours", 2, nZ=nZ)
    for kind in ("ours", "ours_ft"):
        A = PTm.adder_circuit(L, kind)
        rows = PTm.phys_rows(m, L)[::9]                   # every (m1, m2), flavors 0
        rr, aa, tg = SP.sim_sparse(A, rows, np.ones(len(rows)), np.arange(len(rows)))
        assert np.allclose(np.abs(aa), 1) and len(rr) == len(rows)
        for r_, t_ in zip(rr, tg):
            z1 = m[[SP.z1_code(z, 2) for z in m].index(tuple(rows[t_][L.z1]))]
            z2 = m[[SP.z1_code(z, 2) for z in m].index(tuple(rows[t_][L.z2]))]
            Z = (z1[0] + z2[0], z1[1] + z2[1])
            assert tuple(r_[L.Z]) == zc(Z)
            assert not r_[L.add_anc + L.pool].any()
    with pytest.raises(ValueError):
        PTm.zcode_fn("bcrs", 2, nZ=nZ)
    with pytest.raises(ValueError):
        _pt(M4, P, 0.3, dE_tol=0.0, z_label="mod9")


@pytest.mark.parametrize("dE,kw", [
    (0.0, dict(C5J[0.0])),
    (0.3, dict(C5J[0.3])),
    (1.0, dict(C5J[1.0])),
])
def test_pair_term_wrapped_11_all_columns(m11, dE, kw):
    """z_label='wrapped' on 11 modes (Z in 2 + 2 trits, adder 18 instead of
    60 SUM): exact on all 1089 columns (NT), at least 2 x 42 = 84 SUM per pair
    term cheaper than the balanced label with the same trees (C5J; the
    lookups on the new codes refit within a few SUM) and 2 fewer qutrits."""
    base = dict(sym="y", fit="best", flag="support", junction=True, inactive="auto")
    base.update(kw)
    PT = _pt(m11, P, 0.37, dE_tol=dE, W_cache=_CACHE, z_label="wrapped", **base)
    r = PTm.verify_pair_term(PT, m11, P, 0.37, dE_tol=dE)
    assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24 and r["n_cols"] == 1089
    assert PT.info["z_label"] == ("wrapped", (2, 2))
    PT0 = _pt(m11, P, 0.37, dE_tol=dE, W_cache=_CACHE, **base)
    assert PT.layout.k == PT0.layout.k - 2
    assert rs.nearterm_counts(PT.pieces["adder"])["n2"] == 18
    assert rs.nearterm_counts(PT0.circuit)["n2"] - rs.nearterm_counts(PT.circuit)["n2"] >= 84


def test_pair_term_wrapped_11_ft_mbu(m11):
    """FT (Clifford+T adder, MBU) with the wrapped label: exact on all 1089
    columns, equal T on both branches, fewer T than the balanced label."""
    from qnu import ftmbu as FM
    from qnu import twirl as TW
    kw = dict(sym="y", fit="best", flag="support", junction=True, inactive="auto",
              adder="ours_ft", ft_opt="mbu", W_cache=_CACHE, **C5J[0.3])
    PT = _pt(m11, P, 0.37, dE_tol=0.3, z_label="wrapped", **kw)
    r = PTm.verify_pair_term(PT, m11, P, 0.37, dE_tol=0.3)
    assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24
    T = [TW.census(FM.realize(PT.circuit, m))["T"] for m in (1, 2)]
    assert T[0] == T[1]
    PT0 = _pt(m11, P, 0.37, dE_tol=0.3, **kw)
    assert T[0] < TW.census(FM.realize(PT0.circuit, 1))["T"]


def test_pair_term_wrapped_20_sampled():
    """20 modes (Zx wraps mod 9, Zy keeps 3 trits): 300 random columns, NT."""
    m = grid.modes(4, True)
    PT = _pt(m, P, 0.37, dE_tol=0.3, sym="y", fit="rank", flag="support",
                           inactive="auto", z_label="wrapped")
    cols = np.sort(np.random.default_rng(3).choice(9 * len(m) ** 2, size=300, replace=False))
    r = PTm.verify_pair_term(PT, m, P, 0.37, dE_tol=0.3, cols=cols)
    assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24
    assert PT.info["z_label"] == ("wrapped", (2, 3))


def test_z_label_28_is_balanced():
    """28 modes: the alias-free wrap needs 3 + 3 trits, so z_label='wrapped'
    gives the balanced circuit op for op."""
    m = grid.modes(3, False)
    kw = dict(sym="xy", fit="rank", flag="support", inactive="auto")
    A = _pt(m, P, 0.37, dE_tol=1.0, z_label="wrapped", **kw).circuit
    B = _pt(m, P, 0.37, dE_tol=1.0, **kw).circuit
    assert A.k == B.k and len(A.ops) == len(B.ops)
    for o, p in zip(A.ops, B.ops):
        assert (o.kind, o.targets, o.controls, o.control_values, o.label) == \
            (p.kind, p.targets, p.controls, p.control_values, p.label)
        assert np.array_equal(o.U, p.U)


def test_assembly_b_wrapped_11_modes():
    """Assembled N = 3 step with the wrapped label against PairwiseProduct
    (3 compiled steps, piece leak 0)."""
    m = grid.modes(3, True)
    zi = {z: i for i, z in enumerate(m)}
    lo = sorted([zi[(1, -1)], zi[(1, 1)], zi[(2, 0)]])
    asm = _check_asm(m, 3, 0.3, [tuple(lo), (lo[0], lo[1], 11 + lo[2])], 3, 0,
                     dict(sym="y", fit="best", flag="support", junction=True, inactive="auto",
                          z_label="wrapped", **C5J[0.3]))
    assert asm.k == 21
