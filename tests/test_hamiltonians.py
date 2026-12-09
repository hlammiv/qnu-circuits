"""qnu.hamiltonians: symmetries, normalisation of H_nunu (F = Pi_sym, rank one), two-flavor limit
of the kinetic term, H_eff1 limits, and the independent Fock-space cross-check (11-mode grid)."""
import math

import numpy as np
import pytest
import scipy.sparse as sp

from qnu import grid, weights
from qnu import hamiltonians as HM

from conftest import spmax

DEG = math.pi / 180


# ----------------------------------------------------------------------------- PMNS, Params
def test_pmns_unitary_and_two_flavor_reduction():
    U = HM.pmns(33.4 * DEG, 8.6 * DEG, 49 * DEG, 195 * DEG)
    assert np.abs(U @ U.conj().T - np.eye(3)).max() < 1e-14
    th = 0.3
    U2 = HM.pmns(th, 0.0, 0.0, 1.234)          # deltaCP irrelevant when theta13 = 0
    ref = np.array([[math.cos(th), math.sin(th), 0], [-math.sin(th), math.cos(th), 0], [0, 0, 1]])
    assert np.abs(U2 - ref).max() < 1e-15
    # standard parametrisation entries
    s13, d = math.sin(8.6 * DEG), 195 * DEG
    assert abs(U[0, 2] - s13 * np.exp(-1j * d)) < 1e-15
    assert abs(U[0, 1] - math.sin(33.4 * DEG) * math.cos(8.6 * DEG)) < 1e-15


def test_params_defaults_and_csy_mapping():
    P = HM.Params()
    assert np.allclose(P.angles, (33.4 * DEG, 8.6 * DEG, 49 * DEG))
    assert abs(P.deltaCP - 195 * DEG) < 1e-15 and P.m2_shift == 0.0
    Mm = P.mass_matrix()
    assert np.abs(Mm - Mm.conj().T).max() < 1e-15
    assert np.allclose(np.linalg.eigvalsh(Mm), [0, P.dm21, P.dm31])
    C = HM.Params.csy(Tbar=10.0, omegabar=2.0)
    assert C.mu == 0.1 and abs(C.dm21 - 0.8) < 1e-15 and C.m2_shift == C.dm21 / 2
    assert abs(math.cos(2 * C.angles[0]) - 0.6) < 1e-15 and abs(math.sin(2 * C.angles[0]) - 0.8) < 1e-15
    assert C.angles[1] == C.angles[2] == 0.0


# ----------------------------------------------------------------------------- kinetic term
def test_two_flavor_limit_matches_notes_eq_Hkin_2flavor(m11):
    """theta13 = theta23 = 0: the e-mu block of h_kin_1 is notes eq:Hkin-2flavor and tau decouples.
    Arbitrary m1^2 is reproduced through m2_shift = -m1^2 (Mt2 = diag(0, dm21, dm31) - m2_shift)."""
    m1sq, m2sq, m3sq, th = 0.13, 0.41, 0.9, 0.37
    dm = m2sq - m1sq
    P = HM.Params(mu=0.2, dm21=dm, dm31=m3sq - m1sq, angles=(th, 0.0, 0.0), deltaCP=0.7,
                  m2_shift=-m1sq)
    h = HM.h_kin_1(m11, P).toarray()
    M = len(m11)
    c2, s2 = math.cos(2 * th), math.sin(2 * th)
    for m, z in enumerate(m11):
        p = math.hypot(*z)
        e, mu_, tau = m, M + m, 2 * M + m
        assert abs(h[e, e] - (p + (m1sq + m2sq - c2 * dm) / (4 * p))) < 1e-14
        assert abs(h[mu_, mu_] - (p + (m1sq + m2sq + c2 * dm) / (4 * p))) < 1e-14
        assert abs(h[e, mu_] - s2 * dm / (4 * p)) < 1e-14
        assert abs(h[mu_, e] - s2 * dm / (4 * p)) < 1e-14
        assert abs(h[tau, tau] - (p + m3sq / (2 * p))) < 1e-14
        assert abs(h[e, tau]) < 1e-15 and abs(h[mu_, tau]) < 1e-15
    # momentum diagonal: no entries between different modes
    rows, cols = np.nonzero(h)
    assert np.all(rows % M == cols % M)


def test_csy_traceless_kinetic(m11):
    """Params.csy: e-mu diagonal is Tbar-free +-cos2theta*dm21/(4|z|), as in CSY eq:Htoy / Tbar."""
    C = HM.Params.csy(Tbar=7.0)
    h = HM.h_kin_1(m11, C).toarray()
    M = len(m11)
    for m, z in enumerate(m11):
        p = math.hypot(*z)
        assert abs(h[m, m] - (p - 0.6 * C.dm21 / (4 * p))) < 1e-14
        assert abs(h[M + m, M + m] - (p + 0.6 * C.dm21 / (4 * p))) < 1e-14
        assert abs(h[m, M + m] - 0.8 * C.dm21 / (4 * p)) < 1e-14


def test_two_body_from_one(m11, P03):
    h1 = HM.h_kin_1(m11, P03)
    n = h1.shape[0]
    H = HM.H_kin(m11, P03)
    ref = np.kron(h1.toarray(), np.eye(n)) + np.kron(np.eye(n), h1.toarray())
    assert spmax(H - ref) < 1e-14


# ----------------------------------------------------------------------------- symmetries
OPS = ["H_kin", "H_nunu", "H_nunu_notNO", "H_full", "H_eff1_0", "H_eff1_0.3", "H_eff1_1", "H_eff1_1e+09"]


@pytest.mark.parametrize("name", OPS)
def test_hermitian_momentum_swap(name, ops11, m11):
    H = ops11[name]
    n_sp = HM.n_single(m11)
    assert H.shape == (n_sp ** 2,) * 2 and sp.issparse(H)
    assert spmax(H - H.conj().T) < 1e-13
    Zx, Zy = HM.total_momentum_ops(m11)
    assert spmax(H @ Zx - Zx @ H) < 1e-12 and spmax(H @ Zy - Zy @ H) < 1e-12
    SW = HM.swap_operator(n_sp)
    assert spmax(H @ SW - SW @ H) < 1e-13


def test_index_helpers(m11):
    M = len(m11)
    assert HM.n_single(m11) == 33
    for s in range(3 * M):
        a, m = HM.sp_decode(s, M)
        assert HM.sp_index(a, m, M) == s
    assert HM.pair_index(2, 5, 33) == 2 * 33 + 5
    SW = HM.swap_operator(4)
    assert SW[HM.pair_index(1, 3, 4), HM.pair_index(3, 1, 4)] == 1
    PA = HM.antisym_projector(4)
    assert spmax(PA @ PA - PA) < 1e-15


# ----------------------------------------------------------------------------- H_nunu normalisation
def _scalar_g_build(modes, mu, kec=False):
    """2 mu sum F(alpha) g(z3,z1,z4,z2) delta_{Z} |a3 a4, z3 z4><a1 a2, z1 z2| (notes eq:Hnunu-cart-bare,
    times the CSY prefactor 2 mu), from scalar weights.g and explicit Kronecker deltas."""
    M = len(modes)
    n = 3 * M
    E = [math.hypot(*z) for z in modes]
    rows, cols, vals = [], [], []
    for m1, z1 in enumerate(modes):
        for m2, z2 in enumerate(modes):
            for m3, z3 in enumerate(modes):
                for m4, z4 in enumerate(modes):
                    if z1[0] + z2[0] != z3[0] + z4[0] or z1[1] + z2[1] != z3[1] + z4[1]:
                        continue
                    if kec and abs(E[m1] + E[m2] - E[m3] - E[m4]) > 1e-9:
                        continue
                    gv = weights.g(z3, z1, z4, z2)
                    if abs(gv) < 1e-15:
                        continue
                    for a1 in range(3):
                        for a2 in range(3):
                            for a3 in range(3):
                                for a4 in range(3):
                                    F = 0.5 * ((a3 == a1) * (a4 == a2) + (a3 == a2) * (a4 == a1))
                                    if F:
                                        rows.append((a3 * M + m3) * n + a4 * M + m4)
                                        cols.append((a1 * M + m1) * n + a2 * M + m2)
                                        vals.append(2 * mu * F * gv)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n * n, n * n))


def test_H_nunu_equals_scalar_g_build(ops11, m11, P03):
    assert spmax(ops11["H_nunu"] - _scalar_g_build(m11, P03.mu)) < 1e-14


def test_H_nunu_exact_shell_equals_kec_scalar_build(ops11, m11, P03):
    Hn0 = ops11["H_eff1_0"] - ops11["H_kin"]
    assert spmax(Hn0 - _scalar_g_build(m11, P03.mu, kec=True)) < 1e-14
    # wrapper consistency only (H_eff1 = H_kin + H_nunu by construction); the physics check
    # is the scalar-g build above and test_fock_cross_check_11[kec-*]
    assert spmax(HM.H_nunu(m11, P03, dE_tol=0.0) - Hn0) < 1e-15


def test_flavor_factor_is_Pi_sym():
    F = np.zeros((9, 9))
    for a1p, a2p, a1, a2, v in HM._FLAVOR_TERMS:
        F[a1p * 3 + a2p, a1 * 3 + a2] += v
    SW = np.zeros((9, 9))
    for a in range(3):
        for b in range(3):
            SW[b * 3 + a, a * 3 + b] = 1
    Pi = 0.5 * (np.eye(9) + SW)
    assert np.abs(F - Pi).max() == 0
    assert np.abs(Pi @ Pi - Pi).max() < 1e-15 and round(np.trace(Pi)) == 6
    # eq:H2's F(a',a,b',b) is the same projector
    F2 = np.zeros((9, 9))
    for ap, a, bp, b, v in HM._FLAVOR_TERMS_H2:
        F2[ap * 3 + bp, a * 3 + b] += v
    assert np.abs(F2 - Pi).max() == 0


def test_H_nunu_is_G_tensor_Pi_sym_on_fermions(ops11, m11, P03):
    """H_nunu = 2 mu (G (x) 1_flav) P_A, vanishes on the symmetric subspace, is PSD."""
    Hn = ops11["H_nunu"]
    M = len(m11)
    n_sp = 3 * M
    mi = grid.mode_index(m11)
    rows, cols, vals = [], [], []
    for b in weights.z_blocks(m11):
        if b.null:
            continue
        for i, (pp, qp) in enumerate(b.pairs):
            for j, (p, q) in enumerate(b.pairs):
                gv = np.conj(b.fvals[i]) * b.fvals[j]
                for a1 in range(3):
                    for a2 in range(3):
                        rows.append((a1 * M + mi[pp]) * n_sp + a2 * M + mi[qp])
                        cols.append((a1 * M + mi[p]) * n_sp + a2 * M + mi[q])
                        vals.append(2 * P03.mu * gv)
    G1 = sp.csr_matrix((vals, (rows, cols)), shape=Hn.shape)
    PA = HM.antisym_projector(n_sp)
    PS = sp.identity(n_sp ** 2, format="csr") - PA
    assert spmax(Hn - G1 @ PA) < 1e-14
    assert spmax(Hn @ PS) < 1e-14


def test_H_nunu_spectrum_rank_one_blocks(ops11, m11, P03):
    """spec(H_nunu) = {2 mu lambda_Z, each x6 = dim Sym^2(C^3)} plus zeros (dense 1089, guarded size)."""
    lams = sorted(2 * P03.mu * b.lam for b in weights.z_blocks(m11) if not b.null)
    ev = np.linalg.eigvalsh(ops11["H_nunu"].toarray())
    nz = np.sort(ev[np.abs(ev) > 1e-9])
    expect = np.sort(np.repeat(lams, 6))
    assert len(nz) == len(expect) == 162
    assert np.abs(nz - expect).max() < 1e-12
    assert ev.min() > -1e-12


def test_forward_block(ops11, m11, P03):
    """Two neutrinos in modes p != q: 2 mu (1 - cos) Pi_sym = (sqrt2 G_F/V)(1-cos)(1+SWAP)/2."""
    Hn = ops11["H_nunu"]
    M = len(m11)
    n_sp = 3 * M
    Pi = 0.5 * (np.eye(9) + np.eye(9)[[b * 3 + a for a in range(3) for b in range(3)]])
    for mp, mq in [(0, 5), (2, 9), (4, 7)]:
        blk = np.array([[Hn[(a1 * M + mp) * n_sp + a2 * M + mq, (b1 * M + mp) * n_sp + b2 * M + mq]
                         for b1 in range(3) for b2 in range(3)] for a1 in range(3) for a2 in range(3)])
        fwd = 2 * P03.mu * (1 - weights.cos_angle(m11[mp], m11[mq])) * Pi
        assert np.abs(blk - fwd).max() < 1e-14


# ----------------------------------------------------------------------------- H_eff1
def test_H_eff1_conserves_free_kinetic_energy(ops11, m11):
    K = HM.total_kinetic_op(m11)
    assert spmax(ops11["H_eff1_0"] @ K - K @ ops11["H_eff1_0"]) < 1e-12
    assert spmax(ops11["H_full"] @ K - K @ ops11["H_full"]) > 0.1   # the bare H does not
    # kinetic part (including vacuum mixing) commutes with sum|z| on its own
    assert spmax(ops11["H_kin"] @ K - K @ ops11["H_kin"]) < 1e-12


def test_H_eff1_limits(ops11):
    assert spmax(ops11["H_eff1_1e+09"] - ops11["H_full"]) < 1e-14
    assert spmax(ops11["H_eff1_0"] - ops11["H_full"]) > 0.1


@pytest.mark.parametrize("tol", [0.3, 1.0])
def test_H_eff1_class_structure(tol, ops11, m11, P03):
    """For dE_tol > 0 every kept hop stays inside one (Z, class): its kinetic-energy change is
    bounded by the max class width, and kept entries equal the bare ones."""
    Hb = ops11["H_nunu"].tocoo()
    Ht = (ops11[f"H_eff1_{tol:g}"] - ops11["H_kin"]).tocsr()
    Kd = HM.total_kinetic_op(m11).diagonal()
    width = weights.class_census(m11, tol)["max_width"]
    T = Ht.tocoo()
    dE = np.abs(Kd[T.row] - Kd[T.col])
    assert dE.max() <= width + 1e-12
    Hbc = Hb.tocsr()
    assert np.abs(np.asarray(Hbc[T.row, T.col]).ravel() - T.data).max() < 1e-14
    # nested: the tol-truncated interaction contains the exact-shell one
    H0 = (ops11["H_eff1_0"] - ops11["H_kin"]).tocoo()
    assert np.abs(np.asarray(Ht[H0.row, H0.col]).ravel() - H0.data).max() < 1e-14
    assert Ht.nnz < Hb.nnz


# ----------------------------------------------------------------------------- one-body piece
def test_one_body_piece(m11, m28, P03):
    d28 = HM.h_one_body_no(m28, P03).diagonal().real
    assert np.abs(d28 + P03.mu * (1 + 3) / 2 * len(m28)).max() < 1e-12   # constant on symmetric grid
    d11 = HM.h_one_body_no(m11, P03).diagonal().real
    assert d11.max() - d11.min() > 1.0                                    # direction dependent on flux grid
    assert abs(d11.min() + 4.32) < 0.01 and abs(d11.max() + 1.49) < 0.01
    # Independent value of the one-body piece: on |a1 q; a2 p'> it is diagonal with
    # -mu (1+n_f)/2 [sum_p (1 - phat.qhat) + sum_p (1 - phat.p'hat)], n_f = 3, computed here
    # from unit vectors of the grid (not via h_one_body_no / weights.cos_angle).  The
    # (1+n_f)/2 coefficient and sign are verified against CSY eq:H2 built literally in Fock
    # space by test_fock_cross_check_11[H2-*].
    Hdiff = (HM.H_nunu(m11, P03, normal_ordered=False) - HM.H_nunu(m11, P03)).tocsr()
    Hdiff.eliminate_zeros()
    assert spmax(Hdiff - sp.diags(Hdiff.diagonal())) == 0                   # diagonal only
    zs = np.array(m11, dtype=float)
    uh = zs / np.linalg.norm(zs, axis=1, keepdims=True)
    one = -P03.mu * 2.0 * (1.0 - uh @ uh.T).sum(axis=0)                     # per mode q
    one_sp = np.tile(one, 3)                                                # s = a*M + m
    assert np.abs(Hdiff.diagonal() - (one_sp[:, None] + one_sp[None, :]).ravel()).max() < 1e-13
    # spot check one basis state |e q; e p'> by an explicit loop
    M, n = len(m11), 3 * len(m11)
    qi, ppi = 2, 7
    hand = 0.0
    for z in (m11[qi], m11[ppi]):
        for p in m11:
            hand += 1.0 - (p[0] * z[0] + p[1] * z[1]) / (math.hypot(*p) * math.hypot(*z))
    hand *= -P03.mu * (1 + 3) / 2
    assert abs(Hdiff[qi * n + ppi, qi * n + ppi] - hand) < 1e-13


# ----------------------------------------------------------------------------- antisymmetric isometry
@pytest.mark.parametrize("order_kind", ["s", "csy"])
def test_antisym_isometry(order_kind, m11):
    n_sp = HM.n_single(m11)
    order = None if order_kind == "s" else HM.csy_orbital_order(m11)
    Q = HM.antisym_isometry(n_sp, order)
    assert Q.shape == (n_sp ** 2, n_sp * (n_sp - 1) // 2)
    assert spmax(Q.conj().T @ Q - sp.identity(Q.shape[1])) < 1e-14
    assert spmax(Q @ Q.conj().T - HM.antisym_projector(n_sp)) < 1e-14
    with pytest.raises(ValueError):
        HM.antisym_isometry(3, [0, 0, 1])


def test_csy_orbital_order_labels(m11):
    """CSY eq:initp: modes sorted by (z_y, z_x); combinations order gives state #20 =
    e at (1,-2) plus e at (2,2) (1-indexed)."""
    o = HM.csy_orbital_order(m11)
    M = len(m11)
    labels = [(s // M, m11[s % M]) for s in o]
    assert [z for a, z in labels[::3]] == sorted(m11, key=lambda z: (z[1], z[0]))
    assert [a for a, z in labels[:3]] == [0, 1, 2]
    # CSY's numbering is over the TWO-flavor list [(1,e),(1,mu),(2,e),...]; dropping tau keeps the order
    lab2 = [l for l in labels if l[0] < 2]
    occ = HM.fock_sector_basis(len(lab2), 2)[19]
    assert [lab2[k] for k in occ] == [(0, (1, -2)), (0, (2, 2))]


# ----------------------------------------------------------------------------- Fock cross-check
def test_fock_annihilators_anticommute():
    n = 5
    a2 = HM.fock_annihilators(n, 2)
    a1 = HM.fock_annihilators(n, 1)
    assert len(HM.fock_sector_basis(n, 2)) == 10
    for x in range(n):
        for y in range(n):
            # {a_x, a_y} = 0 from sector 2 to 0
            assert spmax(a1[x] @ a2[y] + a1[y] @ a2[x]) < 1e-15
            # {a_x, a+_y} = delta on sector 1: a_x a+_y (via sector 2) + a+_y a_x
            lhs = a2[x] @ a2[y].conj().T + a1[y].conj().T @ a1[x]
            assert spmax(lhs - (x == y) * sp.identity(n)) < 1e-15


@pytest.mark.parametrize("order_kind", ["s", "csy"])
@pytest.mark.parametrize("case", ["Hfull1", "H2", "kec", "nunu_only"])
def test_fock_cross_check_11(case, order_kind, ops11, m11, P03):
    """Q^dag H_first-quantized Q == explicit Fock construction (CSY eq:Hfull1 / eq:H2)."""
    n_sp = HM.n_single(m11)
    order = None if order_kind == "s" else HM.csy_orbital_order(m11)
    Q = HM.antisym_isometry(n_sp, order)
    kw, Hfq = {
        "Hfull1": (dict(form="Hfull1"), ops11["H_full"]),
        "H2": (dict(form="H2"), ops11["H_kin"] + ops11["H_nunu_notNO"]),
        "kec": (dict(form="Hfull1", kec=True), ops11["H_eff1_0"]),
        "nunu_only": (dict(form="Hfull1", include_kin=False), ops11["H_nunu"]),
    }[case]
    F = HM.fock_H(m11, P03, order=order, **kw)
    HA = HM.restrict(Hfq, Q)
    assert spmax(HA - F) < 1e-12
    assert spmax(Hfq @ Q - Q @ HA) < 1e-12          # no leakage out of the fermionic space


def test_fock_one_body_difference_nonzero(m11, P03):
    F_no = HM.fock_H(m11, P03, form="Hfull1", include_kin=False)
    F_h2 = HM.fock_H(m11, P03, form="H2", include_kin=False)
    assert spmax(F_h2 - F_no) > 1.0
    with pytest.raises(ValueError):
        HM.fock_H(m11, P03, form="nope", include_kin=False)


@pytest.mark.slow
@pytest.mark.parametrize("zmax,flux", [(3, False), (5, True)])
def test_fock_cross_check_large_grids_sparse(zmax, flux, P03):
    """28- and 35-mode grids (antisymmetric dims 3486 and 5460): sparse-only comparison,
    CSY orbital order, normal-ordered full H and the K-restricted H."""
    ml = grid.modes(zmax, flux)
    n_sp = HM.n_single(ml)
    Q = HM.antisym_isometry(n_sp, HM.csy_orbital_order(ml))
    for kw, H in ((dict(form="Hfull1"), HM.H_full(ml, P03)),
                  (dict(form="Hfull1", kec=True), HM.H_eff1(ml, P03, 0.0))):
        F = HM.fock_H(ml, P03, order=HM.csy_orbital_order(ml), **kw)
        HA = HM.restrict(H, Q)
        assert sp.issparse(HA)
        assert spmax(HA - F) < 1e-12
        assert spmax(H @ Q - Q @ HA) < 1e-12


# ----------------------------------------------------------------------------- input validation
def test_zero_mode_and_duplicates_rejected():
    """z = 0 has no 1/|z| kinetic term and no azimuth: every builder must raise, not emit inf/nan."""
    bad = [(0, 0), (1, 0), (0, 1)]
    P = HM.Params()
    for fn in (HM.h_kin_1, HM.H_kin, HM.H_full, HM.H_nunu, HM.h_one_body_no,
               lambda m, p: HM.H_eff1(m, p, 0.0), lambda m, p: HM.fock_H(m, p, include_nunu=False)):
        with pytest.raises(ValueError):
            fn(bad, P)
    with pytest.raises(ValueError):
        HM.h_kin_1([(1, 0), (0, 1), (1, 0)], P)                     # duplicate mode
    assert np.isfinite(HM.h_kin_1([(1, 0), (0, 1)], P).data).all()
    assert grid.check_modes(grid.modes(3, True)) == grid.mode_index(grid.modes(3, True))


# ----------------------------------------------------------------------------- block selector
@pytest.mark.parametrize("dE", [None, 0.0, 0.3])
def test_H_nunu_block_selector_partitions(dE, m11, P03):
    """Selected per-(Z, class) terms are disjoint and sum to the full H_nunu; each is
    2 mu lambda_B |fhat_B><fhat_B| (x) Pi_sym, so (H_B/(2 mu lambda_B)) is a projector."""
    full = HM.H_nunu(m11, P03, dE_tol=dE)
    keys = [(b.Z, ci) for b, ci, _ in HM.selected_classes(m11, dE)]
    assert len(keys) > 5
    acc = sp.csr_matrix(full.shape, dtype=complex)
    nnz = 0
    for (Z, ci) in keys:
        Hb = HM.H_nunu(m11, P03, dE_tol=dE, blocks=[(Z, ci)])
        acc = acc + Hb
        nnz += Hb.nnz
        b = next(bb for bb in weights.z_blocks(m11) if bb.Z == Z)
        c = list(range(b.size)) if dE is None else weights.energy_classes(b.energies, dE)[ci]
        lam = float(np.sum(np.abs(b.fvals[c]) ** 2))
        if lam > 1e-12:
            Pb = Hb / (2 * P03.mu * lam)
            assert spmax(Pb @ Pb - Pb) < 1e-12
            assert abs(Pb.diagonal().sum().real - 6) < 1e-12        # rank 1 x rank 6 (Pi_sym)
    assert spmax(acc - full) < 1e-14
    assert nnz == full.nnz                                          # no overlap between terms
    # selecting whole Z keys gives the same as listing all their classes
    Zs = sorted({Z for Z, _ in keys})[:4]
    sel_Z = HM.H_nunu(m11, P03, dE_tol=dE, blocks=Zs)
    sel_c = HM.H_nunu(m11, P03, dE_tol=dE, blocks=[k for k in keys if k[0] in Zs])
    assert spmax(sel_Z - sel_c) < 1e-15 and sel_Z.nnz > 0
    assert HM.H_nunu(m11, P03, dE_tol=dE, blocks=[]).nnz == 0


def test_block_selector_errors(m11, P03):
    with pytest.raises(ValueError):
        HM.H_nunu(m11, P03, blocks=[(99, 99)])                      # not a block of the grid
    with pytest.raises(ValueError):
        HM.H_nunu(m11, P03, blocks=[((2, 0), 1)])                   # dE_tol=None: only class 0
    with pytest.raises(ValueError):
        HM.H_nunu(m11, P03, dE_tol=0.0, blocks=[((2, 0), 50)])
    with pytest.raises(ValueError):
        HM.H_nunu(m11, P03, normal_ordered=False, blocks=[(2, 0)])
