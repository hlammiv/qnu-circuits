"""C5k / C5i additions to qnu.muxw, checked exactly: the FFT OMP engine picks
the same lines as the dense one; best_rot fits are exact; the Clifford+T sign
lookup is exact on every code (deferred MBU form) with no synthesized
rotation; the FT pair term with ft_negate + ft_lookup is exact on all
physical columns; the defaults are unchanged."""
import itertools

import numpy as np
import pytest

from qnu import assembly_b as AB
from qnu import ftmbu as FM
from qnu import grid
from qnu import hamiltonians as HM
from qnu import muxw as MW
from qnu import pairterm as PTm
from qnu import stateprep as SP
from qnu import twirl as TW

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]


@pytest.fixture
def fft_engine():
    old = MW.set_omp_engine("fft")
    yield
    MW.set_omp_engine(old)


def test_default_engine_is_dense():
    assert MW.OMP_ENGINE == "dense"
    with pytest.raises(ValueError):
        MW.set_omp_engine("nope")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fft_omp_same_as_dense(seed):
    """Line fits (2 constraints per point, as shift_lookup, and 1, as the trees)
    and Phi-type Fourier fits: the same support and values for both engines."""
    rng = np.random.default_rng(seed)
    m = 4
    pts = [tuple(p) for p in itertools.product(range(3), repeat=m) if rng.random() < 0.5]
    vals = rng.choice([0.0, 0.4, 1.3, 2.2], size=len(pts))
    cons1 = [(i, 1, 0, float(v)) for i, v in enumerate(vals)]
    cons2 = cons1 + [(i, 2, 0, float(-v)) for i, v in enumerate(vals) if i % 2]
    grp = rng.integers(0, 3, size=len(pts))
    for w in (1, 2, None):
        out = {}
        for eng in ("dense", "fft"):
            old = MW.set_omp_engine(eng)
            try:
                out[eng] = []
                for c in (cons1, cons2):
                    try:      # low weight caps may have no exact fit (both engines raise)
                        out[eng].append(MW.fit_lines(pts, c, m, method="omp", max_weight=w))
                    except RuntimeError:
                        out[eng].append(None)
                try:
                    out[eng].append(MW.fit_fourier_omp(pts, vals, m, groups=grp, max_weight=w)[1])
                except RuntimeError:
                    out[eng].append(None)
            finally:
                MW.set_omp_engine(old)
        for a, b in zip(out["dense"][:2], out["fft"][:2]):
            assert (a is None) == (b is None)
            if a is None:
                continue
            assert sorted(a) == sorted(b)
            assert all(np.allclose(a[q], b[q], atol=1e-9) for q in a)
        assert out["dense"][2] == out["fft"][2]
    assert any(x is not None for x in out["fft"])


def test_fft_pair_term_identical(m11):
    kw = dict(sym="y", fit="best", flag="support", junction=True, inactive="auto",
              z_label="wrapped")
    ops = {}
    for eng in ("dense", "fft"):
        old = MW.set_omp_engine(eng)
        try:
            ops[eng] = MW.pair_term_mux2(m11, P, 0.37, dE_tol=0.3, **kw).circuit.ops
        finally:
            MW.set_omp_engine(old)
    assert len(ops["dense"]) == len(ops["fft"])
    for o, p in zip(ops["dense"], ops["fft"]):
        assert (o.targets, o.controls, o.label) == (p.targets, p.controls, p.label)
        assert np.allclose(o.U, p.U, atol=1e-9)


def test_best_rot_fit_exact_and_fewest_lines():
    rng = np.random.default_rng(5)
    m = 3
    pts = [tuple(p) for p in itertools.product(range(3), repeat=m) if rng.random() < 0.7]
    vals = rng.choice([0.0, 0.9, 2.0], size=len(pts))
    cons = [(i, 1, 0, float(v)) for i, v in enumerate(vals)]
    Lr = MW.fit_lines(pts, cons, m, method="best_rot")
    Lb = MW.fit_lines(pts, cons, m, method="best")
    F = MW._lines_to_F(Lr, m)
    for c, v in zip(pts, vals):
        assert abs(F[c + (1,)] - F[c + (0,)] - v) < 1e-10
    assert len(Lr) <= len(Lb)


def _check_lookup(table, m, mbu, sign):
    k = m + 4
    ctrl, f = list(range(m)), m
    C = MW.lookup_ft(ctrl, table, f, k, [m + 1, m + 2], sign=sign, mbu=mbu)
    for code, v in table.items():
        for f0 in range(3):
            row = np.zeros((1, k), dtype=np.int8)
            row[0, :m] = code
            row[0, f] = f0
            rr, aa, _ = SP.sim_sparse(C, row, np.ones(1), np.arange(1))   # deferred MBU form
            sel = np.abs(aa) > 1e-9
            assert sel.sum() == 1
            r = rr[sel][0]
            assert r[f] == (f0 + sign * v) % 3 and not r[m + 1:].any() and tuple(r[:m]) == tuple(code)
    c = TW.census(FM.realize(C, 1))
    assert c["single"] + c["general"] + c["nondiag"] == 0 and c["zeta9"] == 0
    return c


@pytest.mark.parametrize("mbu", [False, True])
def test_lookup_ft_random_2trit(mbu):
    rng = np.random.default_rng(7)
    for _ in range(6):
        tab = {c: int(rng.integers(0, 3)) for c in itertools.product(range(3), repeat=2)}
        for sign in (1, -1):
            _check_lookup(tab, 2, mbu, sign)


@pytest.mark.parametrize("zmax,flux,wrapped", [(3, True, True), (4, True, True), (3, False, False)])
def test_lookup_ft_sign_tables(zmax, flux, wrapped):
    """The sign tables of S on 11 / 20 / 28 modes (2 or 3 varying trits)."""
    M = grid.modes(zmax, flux)
    n = grid.n_trits_needed(M)
    nZ = PTm.wrapped_z_trits(M) if wrapped else None
    zc = PTm.zcode_fn("ours", n, nZ=nZ)
    L = PTm.make_layout(n, 4, nZ=nZ)
    for Zw, off, comp in ((L.Zy, len(L.Zx), 1), (L.Zx, 0, 0)):
        codes = {tuple(zc(b.Z))[off:off + len(Zw)]: int(b.Z[comp] < 0) for b in SP.Wt.z_blocks(M)}
        vary = [i for i in range(len(Zw)) if len({c[i] for c in codes}) > 1]
        tab = {tuple(c[i] for i in vary): v for c, v in codes.items()}
        for mbu in (False, True):
            _check_lookup(tab, len(vary), mbu, 1)
            _check_lookup(tab, len(vary), mbu, -1)


def test_ft_lookup_needs_ft_adder():
    with pytest.raises(ValueError):
        MW.pair_term_mux2(M4, P, 0.3, dE_tol=0.0, sym="y", ft_lookup=True)


@pytest.mark.parametrize("dE", [0.3, None])
def test_pair_term_ft_lookup_all_columns(m11, fft_engine, dE):
    """FT (MBU) pair term with Clifford+T negations and sign lookup: exact on
    all 1089 columns, equal T on both branches, S without synthesized gates."""
    kw = dict(sym="y", fit="best", flag="support", junction=True, inactive="auto",
              z_label="wrapped", adder="ours_ft", ft_opt="mbu")
    PT = MW.pair_term_mux2(m11, P, 0.37, dE_tol=dE, ft_negate=True, ft_lookup=True, **kw)
    r = PTm.verify_pair_term(PT, m11, P, 0.37, dE_tol=dE)
    assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24
    c = [TW.census(FM.realize(PT.circuit, m)) for m in (1, 2)]
    assert c[0]["T"] == c[1]["T"]
    for key in ("S", "S^dag"):
        s = TW.census(FM.realize(PT.pieces[key], 1))
        assert s["single"] + s["general"] + s["nondiag"] == 0
    PT0 = MW.pair_term_mux2(m11, P, 0.37, dE_tol=dE, **kw)
    c0 = TW.census(FM.realize(PT0.circuit, 1))
    assert c[0]["general"] + c[0]["nondiag"] < c0["general"] + c0["nondiag"]


def test_defaults_unchanged_without_ft_lookup(m11):
    kw = dict(sym="y", fit="best", adder="ours_ft", ft_opt="mbu", ft_negate=True)
    A = MW.pair_term_mux2(m11, P, 0.37, dE_tol=1.0, **kw).circuit
    B = MW.pair_term_mux2(m11, P, 0.37, dE_tol=1.0, ft_lookup=False, **kw).circuit
    assert len(A.ops) == len(B.ops)
    assert all(o.label == p.label and np.array_equal(o.U, p.U) for o, p in zip(A.ops, B.ops))


def test_assembly_b_ft_lookup_small_grid():
    """Assembled FT step (4-mode grid, N = 3) with ft_negate + ft_lookup
    against the classical pairwise product, 2 compiled steps."""
    from qnu import assembly as AY
    po = dict(sym="y", fit="best", flag="support", junction=True, inactive="auto",
              ft_opt="mbu", ft_negate=True, ft_lookup=True)
    asm = AB.build_assembly_b(M4, P, 3, 0.1, 0.3, mode="ft", pair_design="mux2", pair_opts=po)
    orbs = [(0, 1, 2), (0, 5, 10)]
    psi0 = np.stack([AY.slater_state(o, 3 * len(M4)) for o in orbs], 1)
    r = AB.run_compiled(asm, 2, rows0=AB.sorted_rows_b(asm, orbs))
    cl = AB.classical_states(asm, psi0, 2)
    assert max(np.abs(r["states"][j] - cl[j]).max() for j in range(3)) < 1e-11
    assert r["piece_leak"] < 1e-24
