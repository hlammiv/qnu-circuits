"""Tests for qnu.kinetic (task C2: one-neutrino kinetic step).

Every check is exact (global phase included, never fitted) against
evolution.U_kin_1 on the physical subspace; leakage is checked explicitly.
Default tests: 11-mode grid in full, 35-mode grid for the ancilla-free
designs (7-qutrit dense register).  @slow: the ancilla 'flags' design on all
inputs and on 35 modes (14 qutrits, sparse simulation).
"""
import itertools
import math

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

from qnu import embedding as EM
from qnu import evolution as EV
from qnu import grid
from qnu import hamiltonians as HM
from qnu import kinetic as KN
from qnu import qutrit_sim as qs
from qnu import resources as R

TIMES = (0.3, 1.7, 25.0)
PARAMS = {"pdg": HM.Params(), "csy": HM.Params.csy(10.0),
          "rand": HM.Params(dm21=0.13, dm31=-0.4, angles=(0.4, 1.1, 2.3), deltaCP=4.0,
                            m2_shift=0.07)}


def _grid(zmax, flux):
    ms = grid.modes(zmax, flux)
    return ms, grid.n_trits_needed(ms)


# ---------------------------------------------------------------------------
# C2.0 / C2.1
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(PARAMS))
def test_pmns_from_givens_exact(name):
    p = PARAMS[name]
    U = np.eye(3, dtype=complex)
    for (j, k), th, ph in KN.pmns_factors(p):
        U = U @ qs.givens(j, k, th, ph)
    assert np.allclose(U, p.U, atol=1e-14)
    assert np.allclose(qs.circuit_unitary(KN.pmns_circuit(p), 1), p.U, atol=1e-14)
    assert np.allclose(qs.circuit_unitary(KN.pmns_circuit(p, dagger=True), 1),
                       p.U.conj().T, atol=1e-14)


def test_pmns_factor_order_and_phases():
    """R^{(02)} carries delta_CP: entry [0, 2] = s13 e^{-i delta}."""
    p = PARAMS["pdg"]
    (l12, _, _), (l02, th, ph), (l01, _, _) = KN.pmns_factors(p)
    assert (l12, l02, l01) == ((1, 2), (0, 2), (0, 1))
    R02 = qs.givens(0, 2, th, ph)
    th13, d = p.angles[1], p.deltaCP
    assert np.isclose(R02[0, 2], math.sin(th13) * np.exp(-1j * d))
    assert np.isclose(R02[2, 0], -math.sin(th13) * np.exp(1j * d))


@pytest.mark.parametrize("name", list(PARAMS))
@pytest.mark.parametrize("z", [(1, 0), (2, -1), (3, 0)])
def test_vacuum_step_fixed_z(name, z):
    """C2.1: U diag(e^{-i t m_i^2/2|z|}) U^dag = expm(-i t U Mt2 U^dag / 2|z|)."""
    p, t = PARAMS[name], 1.3
    e = math.hypot(*z)
    C = KN.pmns_circuit(p, dagger=True)
    C.gate(np.diag(np.exp(-1j * t * KN.mass_spectrum(p) / (2 * e))), [0])
    C.extend(KN.pmns_circuit(p))
    ref = sla.expm(-1j * t * p.mass_matrix() / (2 * e))
    assert np.allclose(qs.circuit_unitary(C, 1), ref, atol=1e-13)


def test_mass_basis_commutes_with_pair_term():
    """(U (x) U) commutes with H_nunu (and the one-body piece): the whole
    simulation can run in the mass basis, PMNS only at the ends."""
    ms, _ = _grid(3, True)
    p = PARAMS["pdg"]
    M = len(ms)
    U1 = sp.kron(sp.csr_matrix(p.U), sp.identity(M), format="csr")
    U2 = sp.kron(U1, U1, format="csr")
    for H in (HM.H_nunu(ms, p), HM.H_nunu(ms, p, normal_ordered=False)):
        D = U2 @ H - H @ U2
        assert abs(D).max() < 1e-12


# ---------------------------------------------------------------------------
# phase table and classes
# ---------------------------------------------------------------------------
def test_kinetic_phases_and_classes():
    ms, n = _grid(3, True)
    p = PARAMS["pdg"]
    ph = KN.kinetic_phases(ms, p, 2.0)
    h = HM.h_kin_1(ms, p).toarray()
    Ub = np.kron(p.U, np.eye(len(ms)))
    d = np.diag(Ub.conj().T @ h @ Ub)
    assert np.allclose(-2.0 * d.real, ph.reshape(-1))
    assert [len(c[1]) for c in KN.energy_classes(ms)] == [1, 2, 1, 4, 2, 1]
    assert len(KN.energy_classes(_grid(5, True)[0])) == 13
    assert KN.distinct_phase_count(ms, p) == 18
    assert KN.distinct_phase_count(ms, PARAMS["csy"]) == 12  # e and tau degenerate


# ---------------------------------------------------------------------------
# full step, ancilla-free designs, dense register
# ---------------------------------------------------------------------------
def _check_dense(ms, n, design, p, t):
    C = KN.kinetic_step(ms, p, t, n, design=design)
    V = EM.isometry_one(ms, n)
    det = EM.compare_on_physical(C, EV.U_kin_1(ms, p, t), V, n_random_states=4,
                                 include_basis_states=range(0, 3 * len(ms), 5),
                                 return_details=True)
    assert det["max_err"] < 1e-10, det
    assert det["max_leakage"] < 1e-12
    assert abs(det["phase"] - 1) < 1e-14     # not fitted
    return C


@pytest.mark.parametrize("design", ["identity", "walk"])
@pytest.mark.parametrize("name", list(PARAMS))
def test_step_11_modes(design, name):
    ms, n = _grid(3, True)
    for t in TIMES:
        C = _check_dense(ms, n, design, PARAMS[name], t)
    # exact unitary on the whole 5-qutrit register: z register untouched
    Ufull = qs.circuit_unitary(C, 1 + 2 * n)
    zcode = np.arange(3 ** (1 + 2 * n)) % 3 ** (2 * n)
    assert np.abs(Ufull[zcode[:, None] != zcode[None, :]]).max() < 1e-13
    # on physical codes the step equals U_kin_1 (all columns)
    phys = grid.physical_indices(ms, n)
    assert np.allclose(Ufull[np.ix_(phys, phys)], EV.U_kin_1(ms, PARAMS[name], TIMES[-1]),
                       atol=1e-11)
    if design == "identity":       # identity on unphysical codes
        un = np.setdiff1d(np.arange(3 ** (2 * n)),
                          [grid.levels_to_index(grid.register_levels(0, z, n)[1:]) for z in ms])
        rows = np.concatenate([a * 3 ** (2 * n) + un for a in range(3)])
        assert np.allclose(Ufull[np.ix_(rows, rows)], np.eye(len(rows)), atol=1e-12)


@pytest.mark.parametrize("design", ["identity", "walk"])
@pytest.mark.parametrize("name", ["pdg"])
def test_step_35_modes(design, name):
    ms, n = _grid(5, True)
    for t in (0.7, 25.0):
        _check_dense(ms, n, design, PARAMS[name], t)


def test_mass_basis_diagonal():
    """mass_basis=True returns D alone, diagonal with the kinetic phases."""
    ms, n = _grid(3, True)
    p = PARAMS["pdg"]
    D = qs.circuit_unitary(KN.kinetic_step(ms, p, 1.1, n, mass_basis=True), 1 + 2 * n)
    assert np.allclose(D, np.diag(np.diag(D)), atol=1e-13)
    phys = grid.physical_indices(ms, n)
    assert np.allclose(np.diag(D)[phys], np.exp(1j * KN.kinetic_phases(ms, p, 1.1).reshape(-1)))


# ---------------------------------------------------------------------------
# counts
# ---------------------------------------------------------------------------
def test_walk_counts_and_lower_bound():
    for (zm, fl), (sums, lb) in {(3, True): (13, 12), (3, False): (38, 38),
                                 (5, True): (50, 46)}.items():
        ms, n = _grid(zm, fl)
        w = KN.find_walk(ms, n)
        assert KN.walk_lower_bound(len(ms), n) == lb
        assert w.n_sum == sums >= lb
        D = KN.kinetic_diag(ms, PARAMS["pdg"], 1.0, n, design="walk")
        nt, ft = R.nearterm_counts(D), R.ft_counts(D)
        assert nt["n2"] == sums and nt["native"]
        assert ft["t_count"] == 0 and ft["n_other"] == 0
        assert ft["n_approx"] == 1 + 2 * n + w.n_lines
        # lines + single wires span exactly the 3M physical rows
        assert 3 * (1 + 2 * n + w.n_lines) - (2 * n) >= 3 * len(ms)


def test_identity_counts():
    ms, n = _grid(3, True)
    D = KN.kinetic_diag(ms, PARAMS["pdg"], 1.0, n, design="identity")
    assert R.nearterm_counts(D)["n2"] == (3 ** (2 * n + 1) - 3) // 2


def test_walk_structure_independent_of_t_and_params():
    ms, n = _grid(3, True)
    ops = [[(o.targets, o.label) for o in KN.kinetic_diag(ms, p, t, n).ops]
           for p in PARAMS.values() for t in TIMES]
    assert all(o == ops[0] for o in ops)


def test_walk_angles_linear_in_t():
    ms, n = _grid(3, True)
    w = KN.find_walk(ms, n)
    a1 = np.concatenate(KN.walk_angles(ms, PARAMS["pdg"], 1.0, w))
    a3 = np.concatenate(KN.walk_angles(ms, PARAMS["pdg"], 3.0, w))
    assert np.allclose(a3, 3 * a1)


# ---------------------------------------------------------------------------
# 'flags' design (ancillas; sparse simulation)
# ---------------------------------------------------------------------------
def _flags_k(n):
    return 1 + 2 * n + KN.flags_ancillas(n)


@pytest.mark.parametrize("name", ["pdg"])
def test_flags_11_modes_subset(name):
    ms, n = _grid(3, True)
    k, p, t = _flags_k(n), PARAMS[name], 1.7
    C = KN.kinetic_step(ms, p, t, n, design="flags", k=k)
    r = KN.verify_sparse(C, ms, EV.U_kin_1(ms, p, t), n, k, inputs=range(0, 33, 7))
    assert r["max_err"] < 1e-10 and r["leak"] < 1e-20


def test_flags_unphysical_codes_identity():
    """On unphysical codes (z = 0, z_x <= 0, |z| > 3) D_flags = 1, ancillas clean."""
    ms, n = _grid(3, True)
    k = _flags_k(n)
    D = KN.kinetic_diag(ms, PARAMS["pdg"], 1.7, n, design="flags", k=k)
    from qnu import flavor as FL
    for z, a in [((0, 0), 0), ((-1, 0), 2), ((4, 4), 1), ((3, 1), 0)]:
        if True:
            lv = grid.register_levels(a, z, n) + [0] * KN.flags_ancillas(n)
            rows, amps = FL.apply_sparse(D, lv)
            assert len(rows) == 1 and list(rows[0]) == lv and abs(amps[0] - 1) < 1e-12


def test_flags_counts_11():
    ms, n = _grid(3, True)
    k = _flags_k(n)
    for name, (T, rot) in {"pdg": (1002, 18), "csy": (930, 12)}.items():
        D = KN.kinetic_diag(ms, PARAMS[name], 1.7, n, design="flags", k=k)
        ft = R.ft_counts(D)
        assert ft["t_count"] == T and ft["n_approx"] == rot == KN.distinct_phase_count(
            ms, PARAMS[name])
        assert ft["n_zeta9"] == 0 and ft["n_other"] == 0
        assert R.nearterm_counts(D)["n2"] == T     # every SUM sits in a C'(X)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["pdg", "csy"])
def test_flags_11_modes_all(name):
    ms, n = _grid(3, True)
    k, p = _flags_k(n), PARAMS[name]
    for t in (0.3, 25.0):
        C = KN.kinetic_step(ms, p, t, n, design="flags", k=k)
        r = KN.verify_sparse(C, ms, EV.U_kin_1(ms, p, t), n, k)
        assert r["max_err"] < 1e-10 and r["leak"] < 1e-20 and r["n_inputs"] == 33


@pytest.mark.slow
def test_flags_35_modes():
    ms, n = _grid(5, True)
    k, p, t = _flags_k(n), PARAMS["pdg"], 1.7
    C = KN.kinetic_step(ms, p, t, n, design="flags", k=k)
    r = KN.verify_sparse(C, ms, EV.U_kin_1(ms, p, t), n, k)
    assert r["max_err"] < 1e-10 and r["leak"] < 1e-20 and r["n_inputs"] == 105


# ---------------------------------------------------------------------------
# 'flagsq' design (L1c2: quadratic class indicators, optional MBU)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(PARAMS))
@pytest.mark.parametrize("mbu", [False, True])
def test_flagsq_11_modes_all(name, mbu):
    from qnu import ftmbu as FM
    ms, n = _grid(3, True)
    k, p = 1 + 2 * n + KN.flagsq_ancillas(n), PARAMS[name]
    for t in (0.3, 1.7):
        C = KN.kinetic_step(ms, p, t, n, design="flagsq", k=k, mbu=mbu)
        r = KN.verify_sparse(C, ms, EV.U_kin_1(ms, p, t), n, k)
        assert r["max_err"] < 1e-12 and r["leak"] < 1e-24
    D = KN.kinetic_diag(ms, p, 1.7, n, design="flagsq", k=k, mbu=mbu)
    ft = [R.ft_counts(FM.realize(D, m)) for m in (1, 2)]
    assert ft[0]["t_count"] == ft[1]["t_count"]
    assert ft[0]["n_approx"] == KN.distinct_phase_count(ms, p)
    if name == "pdg":
        assert ft[0]["t_count"] == (36 if mbu else 72)          # flags: 1002


def test_class_indicators_11():
    ms, n = _grid(3, True)
    X = KN.physical_levels(ms, n)[:len(ms), 1:]
    for (e, idx), (kind, s, q, lin, c) in zip(KN.energy_classes(ms), KN.class_indicators(ms, n)):
        v = (s * (X @ np.array(q if q is not None else [0] * 4)) ** 2 + X @ np.array(lin) + c) % 3
        inside = np.isin(np.arange(len(ms)), idx)
        assert np.all((v == 0) == inside)
        if kind.startswith("bin"):
            assert np.all(v[~inside] == 1)


# ---------------------------------------------------------------------------
# 'flagsq' with shared square features (K20: 20-mode flux, 28-mode full)
# ---------------------------------------------------------------------------
def test_flagsq_11_modes_auto_is_rank1():
    """'auto' keeps the L1c2 indicators on 11 modes (no features, 5 ancillas)."""
    ms, n = _grid(3, True)
    feats, inds = KN.flagsq_plan(ms, n)
    assert feats == () and inds == KN.class_indicators(ms, n)
    assert KN.flagsq_ancillas(n, ms) == 5


@pytest.mark.parametrize("zmax,flux,M", [(4, True, 20), (3, False, 28)])
def test_flagsq_features_production_grids(zmax, flux, M):
    from qnu import ftmbu as FM
    ms, n = _grid(zmax, flux)
    assert len(ms) == M
    with pytest.raises(RuntimeError):
        KN.class_indicators(ms, n)
    feats, inds = KN.flagsq_plan(ms, n)
    assert feats
    # indicators: affine in (z, f), 0 exactly on the class, binary for 'bin0'
    Z = KN.physical_levels(ms, n)[:M, 1:]
    V = np.concatenate([Z] + [(((Z @ np.array(q)) % 3) ** 2 % 3)[:, None] for q in feats], 1)
    for (e, idx), (kind, s, q, lin, c) in zip(KN.energy_classes(ms), inds):
        assert kind in ("bin0", "u0") and s == 0
        v = (V @ np.array(lin) + c) % 3
        inside = np.isin(np.arange(M), idx)
        assert np.all((v == 0) == inside)
        if kind == "bin0":
            assert np.all(v[~inside] == 1)
    na = KN.flagsq_ancillas(n, ms)
    assert na == 5 + len(feats)
    k, p = 1 + 2 * n + na, HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
    for mbu in (False, True):
        for t in (0.37, 1.7):          # full step (PMNS included) vs U_kin_1, ancillas clean
            C = KN.kinetic_step(ms, p, t, n, design="flagsq", k=k, mbu=mbu)
            r = KN.verify_sparse(C, ms, EV.U_kin_1(ms, p, t), n, k)
            assert r["max_err"] < 1e-12 and r["leak"] < 1e-24 and r["n_inputs"] == 3 * M
        D = KN.kinetic_diag(ms, p, 0.37, n, design="flagsq", k=k, mbu=mbu)
        tgt = np.diag(np.exp(1j * KN.kinetic_phases(ms, p, 0.37).reshape(-1)))
        r = KN.verify_sparse(D, ms, tgt, n, k)
        assert r["max_err"] < 1e-12 and r["leak"] < 1e-24
        ft = [R.ft_counts(FM.realize(D, m)) for m in (1, 2)]
        assert ft[0]["t_count"] == ft[1]["t_count"]
        assert ft[0]["n_approx"] == KN.distinct_phase_count(ms, p)
        cost = 3 * len(feats) + 3 * sum(i[0] == "u0" for i in inds) + 6
        assert ft[0]["t_count"] == (cost if mbu else 2 * cost)
