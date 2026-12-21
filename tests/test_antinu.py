"""qnu.antinu: antineutrino sector (CSY App. sect:app_nubar).  Field-level and
CSY-literal second-quantized cross-checks, block rank/inertia, symmetries,
forward and mean-field limits, the spectral (circuit-target) evolution."""
import math

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

from qnu import grid, weights
from qnu import hamiltonians as HM
from qnu import antinu as AN

NF = 3


@pytest.fixture(scope="module")
def m4():
    m = grid.modes(2, True)
    assert len(m) == 4
    return m


@pytest.fixture(scope="module")
def m11():
    return grid.modes(3, True)


@pytest.fixture(scope="module")
def m3d():
    return grid.modes(1, False, d=3)        # 6 modes, genuine 3D spinors


def _dense(A):
    return A.toarray() if sp.issparse(A) else np.asarray(A)


# ----------------------------------------------------------------------------- spinors
def test_current_contraction_is_g(m4, m3d):
    """sum_mu [ubar(p') g^mu P_L u(p)][ubar(q') g_mu P_L u(q)] = g(p',p,q',q) (CSY eq:g)."""
    for modes in (m4, m3d):
        u = {z: AN.dirac_u_minus(z) for z in modes}
        for pp in modes:
            for p in modes:
                for qp in modes:
                    for q in modes[:3]:
                        c = AN.contract(AN.current(u[pp], u[p]), AN.current(u[qp], u[q]))
                        assert abs(c - weights.g(pp, p, qp, q)) < 1e-13


def test_massless_v_plus_equals_u_minus(m3d):
    for z in m3d:
        assert np.abs(AN.dirac_v_plus(z) - AN.dirac_u_minus(z)).max() < 1e-15
        assert abs(np.linalg.norm(AN.dirac_v_plus(z, m=0.3)) - 1) < 1e-14


# ----------------------------------------------------------------------------- second quantized
@pytest.mark.parametrize("which", ["2d", "3d"])
def test_field_level_equals_csy_appB_and_firstq(which, m4, m3d):
    """Normal-ordered two-body parts agree: explicit current-current product (direct
    flavor currents, s-channel included, no Fierz) = CSY eq:H2primev2 = this module."""
    modes = m4 if which == "2d" else m3d
    P = HM.Params(mu=0.37)
    fl = AN.field_level_terms(modes, P.mu)
    csy = AN.csy_appB_terms(modes, P.mu, nf=NF)
    fq = AN.firstq_terms(modes, P)
    assert len(fl) > 0
    assert AN.diff_terms(fl, csy) < 1e-12
    assert AN.diff_terms(csy, fq) < 1e-12


def test_number_changing_terms_are_off_shell(m3d):
    """(The flux grids have none at all: z_x > 0 forbids 1 -> 3 and 0 -> 4.)"""
    for modes in (grid.modes(2, False), m3d):
        nc = AN.field_level_terms(modes, 1.0, number_conserving=False)
        rep = AN.onshell_report(nc, modes)
        assert rep["n_terms"] > 0
        assert rep["max_onshell_coef"] < 1e-12
        assert rep["min_mismatch"] > 0.5


# ----------------------------------------------------------------------------- blocks
@pytest.mark.parametrize("zmax,flux", [(3, True), (3, False)])
def test_block_rank_at_most_4_inertia_31(zmax, flux):
    modes = grid.modes(zmax, flux)
    bl = AN.nubar_blocks(modes)
    assert max(b.rank for b in bl) <= 4
    assert max(b.inertia[0] for b in bl) <= 3
    assert max(b.inertia[1] for b in bl) <= 1
    assert any(b.rank == 4 for b in bl)
    for b in bl:
        assert np.abs(b.K - b.K.conj().T).max() < 1e-13
        R = (b.evecs * b.evals) @ b.evecs.conj().T
        assert np.abs(R - b.K).max() < 1e-12


def test_forward_entries(m11):
    """<z w|K|z w> = 1 - zhat.what (CSY eq:gforward) and -4 mu F on the flavors."""
    for b in AN.nubar_blocks(m11):
        for i, (z, w) in enumerate(b.pairs):
            assert abs(b.K[i, i] - (1 - weights.cos_angle(z, w))) < 1e-13


# ----------------------------------------------------------------------------- symmetries
def _ops11(modes, P, **kw):
    return AN.H_one_one(modes, P, **kw)


def test_total_momentum_and_flavor_symmetries(m11):
    P = HM.Params(mu=0.3)
    M = len(m11)
    n = NF * M
    H = _ops11(m11, P)
    for c in range(2):
        z = np.tile(np.array([q[c] for q in m11], float), NF)
        Pc = sp.kron(sp.diags(z), sp.identity(n)) + sp.kron(sp.identity(n), sp.diags(z))
        assert abs(H @ Pc - Pc @ H).max() < 1e-12
    Hi = _dense(_ops11(m11, P, include_kin=False))
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    Uf, _ = np.linalg.qr(X)
    I = np.eye(M)
    R = np.kron(np.kron(Uf, I), np.kron(Uf.conj(), I))     # U on nu, U* on nubar
    assert np.abs(R @ Hi @ R.conj().T - Hi).max() < 1e-12
    # flavor lepton numbers L_a = n_a(nu) - n_a(nubar) (mixing off); N_a(nu) alone is not
    for a in range(NF):
        da = np.kron(np.eye(NF)[a], np.ones(M))
        L = np.diag(np.add.outer(da, -da).ravel())
        assert np.abs(Hi @ L - L @ Hi).max() < 1e-12
        Na = np.diag(np.add.outer(da, 0 * da).ravel())
        assert np.abs(Hi @ Na - Na @ Hi).max() > 1e-3


def test_CP_mirror_symmetry(m11):
    """C (swap nu <-> nubar registers) x R_y (z_y -> -z_y) commutes with the
    interaction, and with the kinetic term iff delta_CP = 0."""
    M = len(m11)
    n = NF * M
    midx = {z: i for i, z in enumerate(m11)}
    ry = np.array([midx[(z[0], -z[1])] for z in m11])
    perm = np.empty(n * n, dtype=int)
    for s1 in range(n):
        for s2 in range(n):
            a1, i1 = divmod(s1, M)
            a2, i2 = divmod(s2, M)
            t1, t2 = a2 * M + ry[i2], a1 * M + ry[i1]
            perm[s1 * n + s2] = t1 * n + t2
    S = sp.csr_matrix((np.ones(n * n), (perm, np.arange(n * n))), shape=(n * n, n * n))
    for dcp, sym in ((0.0, True), (1.2, False)):
        P = HM.Params(mu=0.3, deltaCP=dcp)
        H = _ops11(m11, P)
        d = abs(S @ H @ S.T - H).max()
        assert (d < 1e-12) == sym
    Hi = _ops11(m11, HM.Params(mu=0.3, deltaCP=1.2), include_kin=False)
    assert abs(S @ Hi @ S.T - Hi).max() < 1e-12


def test_nubarnubar_is_mirror_of_nunu(m11):
    P = HM.Params(mu=0.3)
    M = len(m11)
    n = NF * M
    midx = {z: i for i, z in enumerate(m11)}
    ry = np.array([midx[(z[0], -z[1])] for z in m11])
    p1 = np.array([a * M + ry[i] for a in range(NF) for i in range(M)])
    perm = (p1[:, None] * n + p1[None, :]).ravel()
    S = sp.csr_matrix((np.ones(n * n), (perm, np.arange(n * n))), shape=(n * n, n * n))
    Hn = HM.H_nunu(m11, P)
    assert abs(S @ Hn @ S.T - AN.H_nubarnubar(m11, P)).max() < 1e-12


# ----------------------------------------------------------------------------- limits
def test_mean_field_rho_minus_rhobar_conj(m11):
    """Forward Hartree-Fock: a nu at z in a nubar of flavor b at w != z feels
    -2 mu (1 - cos) (1 + |b*><b*|); a nu background gives +2 mu (1-cos)(1 + rho)."""
    P = HM.Params(mu=0.3)
    M = len(m11)
    n = NF * M
    Hi = AN.H_nunubar(m11, P).tocsr()
    rng = np.random.default_rng(3)
    b = rng.normal(size=3) + 1j * rng.normal(size=3)
    b /= np.linalg.norm(b)
    iz, iw = 2, 7
    z, w = m11[iz], m11[iw]
    V = np.zeros((3, 3), complex)
    for ao in range(3):
        for ai in range(3):
            acc = 0
            for bo in range(3):
                for bi in range(3):
                    acc += np.conj(b[bo]) * b[bi] * Hi[(ao * M + iz) * n + bo * M + iw,
                                                       (ai * M + iz) * n + bi * M + iw]
            V[ao, ai] = acc
    c = 1 - weights.cos_angle(z, w)
    ref = -2 * P.mu * c * (np.eye(3) + np.outer(b.conj(), b))
    assert np.abs(V - ref).max() < 1e-13


def test_two_flavor_forward_is_J_dot_Jtilde():
    """nf_active = 2 on (e, mu): F = 3/4 - J.Jtilde, Jtilde = -sigma*/2 on nubar,
    so H_fwd = 4 mu (1-cos) J.Jtilde + const, the same coefficient as nu-nu."""
    F = AN.flavor_F(2)
    idx = [a * 3 + b for a in range(2) for b in range(2)]
    F2 = F[np.ix_(idx, idx)]
    s = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]
    JJ = sum(np.kron(x / 2, -x.conj() / 2) for x in s)
    assert np.abs(F2 - (0.75 * np.eye(4) - JJ)).max() < 1e-14
    # tau is closed off for nf_active = 2 but fed by annihilation for nf_active = 3
    ee, tt = 0, 2 * 3 + 2
    assert AN.flavor_F(2)[tt, ee] == 0 and AN.flavor_F(3)[tt, ee] == 0.5


# ----------------------------------------------------------------------------- evolution
@pytest.mark.parametrize("dE_tol", [None, 0.0])
def test_spectral_evolution_exact(m4, m11, dE_tol):
    P = HM.Params(mu=0.3)
    for modes in (m4, m11):
        H = _dense(AN.H_nunubar(modes, P, dE_tol=dE_tol))
        for t in (0.7, 3.1):
            U = _dense(AN.U_nunubar_spectral(modes, P, t, dE_tol=dE_tol))
            assert np.abs(U - sla.expm(-1j * t * H)).max() < 1e-11


def test_cost_census_matches_notes_nunu(m11):
    c = AN.cost_census(m11)
    assert c["nn_blocks"] == 27 and c["nn_W_angles"] == 23      # notes tab:c4, 11 (A)
    assert c["nb_max_rank"] <= 4
