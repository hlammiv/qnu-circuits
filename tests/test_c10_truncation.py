"""C10: 3+1d grid and f table, register sizing, cutoff and momentum conservation."""
import itertools
import math

import numpy as np
import pytest
import scipy.sparse as sp

from conftest import spmax
from qnu import grid, arith, nbody
from qnu import weights as W
from qnu import hamiltonians as HM
from qnu import truncation as T

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)


@pytest.fixture(scope="module")
def g3():
    """Small 3D grids: zmax=1 full (6), zmax=2 flux (10), zmax=2 full (32)."""
    return {"1f": grid.modes(1, False, d=3), "2x": grid.modes(2, True, d=3),
            "2f": grid.modes(2, False, d=3)}


# ----------------------------------------------------------------------------- grid
@pytest.mark.parametrize("zmax,flux,d,cutoff,count", [
    (3, True, 2, "ball", 11), (3, False, 2, "ball", 28), (5, True, 2, "ball", 35),
    (1, False, 3, "ball", 6), (2, True, 3, "ball", 10), (2, False, 3, "ball", 32),
    (3, True, 3, "ball", 47), (3, False, 3, "ball", 122), (5, True, 3, "ball", 217),
    (3, True, 2, "box", 21), (3, False, 2, "box", 48), (2, False, 3, "box", 124)])
def test_mode_counts(zmax, flux, d, cutoff, count):
    ml = grid.modes(zmax, flux, d=d, cutoff=cutoff)
    assert len(ml) == count == len(set(ml))
    assert ml == sorted(ml)
    for z in ml:
        assert any(z) and len(z) == d
        assert (z[0] > 0) or not flux
        if cutoff == "ball":
            assert sum(c * c for c in z) <= zmax ** 2
        else:
            assert max(abs(c) for c in z) <= zmax


@pytest.mark.parametrize("zmax,flux", [(3, True), (3, False), (5, True)])
def test_3d_slice_is_2d_grid(zmax, flux):
    m2 = grid.modes(zmax, flux)
    m3 = grid.modes(zmax, flux, d=3)
    assert [z[:2] for z in m3 if z[2] == 0] == m2


def test_default_2d_unchanged():
    assert grid.modes(3, True) == grid.modes(3, True, d=2, cutoff="ball")
    with pytest.raises(NotImplementedError):
        grid.modes(2, d=4)
    with pytest.raises(ValueError):
        grid.modes(2, cutoff="sphere")


def test_register_3d_round_trip_and_negation():
    n, d = 2, 3
    assert grid.qutrits_per_neutrino(n, d) == 7
    sl = grid.register_slices(n, d)
    assert sl["zz"] == slice(5, 7)
    ml = grid.modes(3, False, d=3)
    perm = grid.negation_permutation(n, d)
    for a in range(3):
        for z in ml:
            i = grid.register_index(a, z, n)
            assert grid.register_decode(i, n, d) == (a, z)
            assert grid.register_decode(int(perm[i]), n, d) == (a, tuple(-c for c in z))


# ----------------------------------------------------------------------------- f in 3D
def test_spinor_and_f_identities(g3):
    ml = g3["2f"]
    for z in ml:
        chi = W.spinor(z)
        assert abs(np.vdot(chi, chi) - 1) < 1e-14
    for p in ml:
        for q in ml:
            fpq = W.f(p, q)
            assert abs(abs(fpq) ** 2 - (1 - W.cos_angle(p, q))) < 1e-13
            assert abs(W.f(q, p) + fpq) < 1e-14
    rng = np.random.default_rng(0)
    for _ in range(200):
        pp, p, qp, q = (ml[i] for i in rng.integers(len(ml), size=4))
        g = W.g(pp, p, qp, q)
        assert abs(g - W.g(qp, q, pp, p)) < 1e-14
        assert abs(g + W.g(pp, q, qp, p)) < 1e-14


def test_f_is_notes_eq_f():
    """sqrt2 (e^{-i phi_p} sin(th_p/2) cos(th_q/2) - e^{-i phi_q} cos(th_p/2) sin(th_q/2))."""
    ml = grid.modes(2, False, d=3)
    for p in ml:
        for q in ml:
            th = [math.acos(v[2] / math.sqrt(sum(c * c for c in v))) for v in (p, q)]
            ph = [W.azimuth(v) for v in (p, q)]
            ref = math.sqrt(2) * (np.exp(-1j * ph[0]) * math.sin(th[0] / 2) * math.cos(th[1] / 2)
                                  - np.exp(-1j * ph[1]) * math.cos(th[0] / 2) * math.sin(th[1] / 2))
            assert abs(W.f(p, q) - ref) < 1e-13


def test_f_3d_in_plane_equals_2d_exactly():
    m2 = grid.modes(3, False)
    for p in m2:
        for q in m2:
            assert W.f(p + (0,), q + (0,)) == W.f(p, q)
            # the general spinor formula agrees to round-off
            a, b = W.spinor(p + (0,)), W.spinor(q + (0,))
            assert abs(math.sqrt(2) * (a[0] * b[1] - a[1] * b[0]) - W.f(p, q)) < 1e-14


# ----------------------------------------------------------------------------- blocks, H
@pytest.mark.parametrize("key", ["1f", "2x", "2f"])
def test_rank_one_partition_odd(g3, key):
    ml = g3[key]
    bl = W.z_blocks(ml)
    assert sum(b.size for b in bl) == len(ml) ** 2
    for b in bl:
        G = W.block_g_matrix(b)
        if b.null:
            assert spmax(G) < 1e-12
            continue
        assert np.max(np.abs(G - b.lam * np.outer(b.fhat, b.fhat.conj()))) < 1e-12
        sv = np.linalg.svd(G, compute_uv=False)
        assert len(sv) == 1 or sv[1] < 1e-10
        pos = {pr: i for i, pr in enumerate(b.pairs)}
        for i, (p, q) in enumerate(b.pairs):          # fhat odd under z1 <-> z2
            assert abs(b.fhat[pos[(q, p)]] + b.fhat[i]) < 1e-13


@pytest.mark.parametrize("key,nsym", [("1f", 48), ("2x", 8), ("2f", 48)])
def test_symmetries_preserve_lambda_and_abs_fhat(g3, key, nsym):
    ml = g3[key]
    syms = T.grid_symmetries(ml)
    assert len(syms) == nsym
    bl = {b.Z: b for b in W.z_blocks(ml)}
    for R in syms:
        for Z, b in bl.items():
            RZ = tuple(int(x) for x in R @ np.array(Z))
            rb = bl[RZ]
            assert abs(rb.lam - b.lam) < 1e-12 and rb.null == b.null
            rpos = {pr: i for i, pr in enumerate(rb.pairs)}
            for i, (p, q) in enumerate(b.pairs):
                Rp = tuple(int(x) for x in R @ np.array(p))
                Rq = tuple(int(x) for x in R @ np.array(q))
                assert abs(abs(rb.fhat[rpos[(Rp, Rq)]]) - abs(b.fhat[i])) < 1e-12


def test_2d_symmetry_counts():
    assert len(T.grid_symmetries(grid.modes(3, True))) == 2
    assert len(T.grid_symmetries(grid.modes(3, False))) == 8


@pytest.mark.parametrize("key", ["1f", "2x"])
def test_H_3d_hermitian_conserving_exchange(g3, key):
    ml = g3[key]
    H = HM.H_full(ml, P)
    assert spmax(H - H.conj().T) < 1e-13
    ops = HM.total_momentum_ops(ml)
    assert len(ops) == 3
    for O in ops + (HM.total_kinetic_op(ml) * 0,):
        assert spmax(O @ HM.H_nunu(ml, P) - HM.H_nunu(ml, P) @ O) < 1e-12
    assert T.check_momentum_conservation(ml, HM.H_nunu(ml, P))["violations"] == 0
    S = HM.swap_operator(3 * len(ml))
    assert spmax(S @ H @ S - H) < 1e-13


def test_3d_restricted_to_plane_reproduces_2d_bitwise():
    m2 = grid.modes(3, True)
    m3p = [z + (0,) for z in m2]
    for a, b in [(HM.H_nunu(m2, P), HM.H_nunu(m3p, P)), (HM.H_kin(m2, P), HM.H_kin(m3p, P)),
                 (HM.H_nunu(m2, P, dE_tol=0.3), HM.H_nunu(m3p, P, dE_tol=0.3))]:
        a, b = a.tocsr(), b.tocsr()
        a.sort_indices(); b.sort_indices()
        assert np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)
        assert np.array_equal(a.data, b.data)
    for b2, b3 in zip(W.z_blocks(m2), W.z_blocks(m3p)):
        assert b3.Z == b2.Z + (0,) and b3.lam == b2.lam and np.array_equal(b3.fhat, b2.fhat)


def test_3d_fock_cross_check():
    """Independent second-quantized build (Jordan-Wigner) vs first-quantized H on
    the antisymmetric N=2 space, 6-mode 3D grid."""
    ml = grid.modes(1, False, d=3)
    F = HM.fock_H(ml, P).toarray()
    A = HM.restrict_antisym(HM.H_full(ml, P))[0].toarray()
    assert np.max(np.abs(F - A)) < 1e-12


def test_3d_nbody_sector_matches_first_quantized():
    ml = grid.modes(1, False, d=3)
    N = 3
    Hfq = nbody.first_quantized_H(ml, P, N)
    sizes = nbody.sector_sizes(ml, N)
    assert sum(sizes.values()) == math.comb(3 * len(ml), N)
    for Z in list(sizes)[:6]:
        H, S = nbody.sector_H(ml, P, N, Z)
        Q = nbody.first_quantized_isometry(S)
        assert spmax(Q.conj().T @ Hfq @ Q - H) < 1e-12


# ----------------------------------------------------------------------------- cutoff
def test_truncation_is_projection():
    """H_nunu on a subgrid is the restriction of H_nunu on a larger grid to the
    subgrid pair states: hops whose partner leaves the grid are dropped, and
    nothing is renormalized or wrapped."""
    for small, big in [(grid.modes(3, True), grid.modes(5, True)),
                       (grid.modes(1, False, d=3), grid.modes(2, False, d=3))]:
        Mb, Ms = len(big), len(small)
        ib = {z: i for i, z in enumerate(big)}
        sel = np.array([a * Mb + ib[z] for a in range(3) for z in small])
        nb = 3 * Mb
        idx = (sel[:, None] * nb + sel[None, :]).ravel()
        Hb = HM.H_nunu(big, P).tocsr()
        Hs = HM.H_nunu(small, P)
        assert spmax(Hb[idx][:, idx] - Hs) < 1e-13


def test_cutoff_census_and_wrap_alias():
    c = T.cutoff_census(grid.modes(3, True))
    assert (c["kept"], c["dropped"], c["wrap_alias"]) == (627, 704, 0)
    c28 = T.cutoff_census(grid.modes(3, False))
    assert c28["wrap_alias"] == 544       # a mod-9 partner would invent 544 hops


# ----------------------------------------------------------------------------- registers
def test_register_plan_known_grids():
    p11 = T.register_plan(grid.modes(3, True))
    assert p11["n"]["balanced"] == (2, 2) and p11["nZ"]["balanced"] == (3, 2)
    assert p11["nZ"]["balanced_wrapZ"] == (2, 2)
    assert p11["adder"]["balanced_wrapZ"] == (18, 0)
    p35 = T.register_plan(grid.modes(5, True))
    assert p35["q_nu"]["balanced"] == 7 and p35["nZ"]["balanced"] == (3, 3)
    assert p35["n"]["label"] == (2, 3) and p35["q_nu"]["label"] == 6
    p3 = T.register_plan(grid.modes(3, True, d=3))
    assert p3["q_nu"]["balanced"] == 7


def test_wrapped_Z_label_alias_free_on_11_modes():
    """The 2-trit (mod 9) adder output, used as the block label, separates all
    non-null blocks of the 11-mode grid; 1 trit does not."""
    ml = grid.modes(3, True)
    assert T.aliased_blocks(ml, (2, 2)) == []
    assert T.aliased_blocks(ml, (1, 2)) != []
    # simulate the 2-trit adder per component on every ordered pair
    A = arith.ripple_adder(2, 2, native=False)
    lab_of = {}
    for z1, z2 in itertools.product(ml, ml):
        lab = []
        for c in range(2):
            lv = np.array([grid.encode_levels(z1[c], 2) + grid.encode_levels(z2[c], 2)])
            out = arith.classical_apply(A.circuit, lv)[0]
            assert list(out[:2]) == grid.encode_levels(z1[c], 2)      # z1 kept
            lab.append(grid.decode_levels(out[2:4]))
            assert (lab[-1] - z1[c] - z2[c]) % 9 == 0
        lab_of[(z1, z2)] = tuple(lab)
    for b in W.z_blocks(ml):
        if b.null:
            continue
        labs = {lab_of[pr] for pr in b.pairs}
        assert len(labs) == 1
        others = [pr for pr, l in lab_of.items() if l in labs and pr not in b.pairs]
        # pairs of other blocks sharing the label are only null-block pairs
        nullZ = {bb.Z for bb in W.z_blocks(ml) if bb.null}
        assert all(tuple(a + c for a, c in zip(*pr)) in nullZ for pr in others)


def test_tree_points_2d_matches_c5():
    assert T.tree_point_count(grid.modes(3, True), order="best") == 437
