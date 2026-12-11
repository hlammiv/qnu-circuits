"""qnu.grid and qnu._guard: mode counts and ordering, balanced ternary, register layout, negation."""
import numpy as np
import pytest

from qnu import grid, check_dense, MAX_DENSE_DIM, DenseTooLargeError

from conftest import GRIDS


# ----------------------------------------------------------------------------- modes
@pytest.mark.parametrize("name", list(GRIDS))
def test_mode_counts(name):
    zmax, flux, count = GRIDS[name]
    ml = grid.modes(zmax, flux)
    assert len(ml) == count
    assert len(set(ml)) == count
    for z in ml:
        assert 0 < z[0] ** 2 + z[1] ** 2 <= zmax ** 2
        assert (z[0] > 0) or not flux


@pytest.mark.parametrize("name", list(GRIDS))
def test_mode_order_matches_t6(name, legacy_t6):
    zmax, flux, _ = GRIDS[name]
    ml = grid.modes(zmax, flux)
    assert ml == legacy_t6["cart_modes"](zmax, flux)
    assert ml == sorted(ml)  # z_x outer, z_y inner, both ascending


def test_mode_index_and_energies(m28):
    idx = grid.mode_index(m28)
    assert all(m28[idx[m]] == m for m in m28)
    with pytest.raises(ValueError):
        grid.mode_index([(1, 0), (1, 0)])
    E = grid.kinetic_energies(m28)
    assert np.allclose(E, [np.hypot(*z) for z in m28])
    assert grid.kinetic_energy((3, 4)) == 5.0


def test_unsupported_d_not_implemented():
    # d = 3 is implemented since C10d (tests/test_c10_truncation.py)
    with pytest.raises(NotImplementedError):
        grid.modes(2, d=4)
    with pytest.raises(NotImplementedError):
        grid.qutrits_per_neutrino(2, d=4)


# ----------------------------------------------------------------------------- balanced ternary
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_ternary_round_trip_and_negation(n):
    R = grid.bt_range(n)
    assert R == (3 ** n - 1) // 2
    vals = range(-R, R + 1)
    for v in vals:
        tr = grid.bt_encode(v, n)
        assert len(tr) == n and set(tr) <= {-1, 0, 1}
        assert grid.bt_decode(tr) == v
        lv = grid.encode_levels(v, n)
        assert set(lv) <= {0, 1, 2}
        assert grid.decode_levels(lv) == v
        assert grid.decode_levels(grid.negate_levels(lv)) == -v
    # bijection onto all 3^n level strings
    assert len({tuple(grid.encode_levels(v, n)) for v in vals}) == 3 ** n


def test_ternary_examples_lsb_first():
    assert grid.encode_levels(1, 2) == [1, 0]
    assert grid.encode_levels(-1, 2) == [2, 0]
    assert grid.encode_levels(2, 2) == [2, 1]       # 2 = -1 + 3
    assert grid.encode_levels(-4, 2) == [2, 2]
    assert grid.bt_encode(3, 2) == [0, 1]
    assert [grid.trit_to_level(t) for t in (0, 1, -1)] == [0, 1, 2]
    assert [grid.level_to_trit(l) for l in (0, 1, 2)] == [0, 1, -1]
    assert grid.negate_levels([0, 1, 2]) == [0, 2, 1]


def test_ternary_errors():
    with pytest.raises(ValueError):
        grid.bt_encode(5, 2)
    with pytest.raises(ValueError):
        grid.trit_to_level(2)
    with pytest.raises(ValueError):
        grid.level_to_trit(3)


@pytest.mark.parametrize("name,n_expected", [("11", 2), ("28", 2), ("35", 3)])
def test_n_trits_needed_minimal(name, n_expected):
    zmax, flux, _ = GRIDS[name]
    ml = grid.modes(zmax, flux)
    n = grid.n_trits_needed(ml)
    assert n == n_expected
    m = max(abs(c) for z in ml for c in z)
    assert grid.bt_range(n) >= m > grid.bt_range(n - 1)


# ----------------------------------------------------------------------------- register
def test_register_layout():
    assert grid.qutrits_per_neutrino(2) == 5
    assert grid.register_dim(2) == 3 ** 5
    sl = grid.register_slices(2)
    assert (sl["flavor"], sl["zx"], sl["zy"]) == (slice(0, 1), slice(1, 3), slice(3, 5))
    # flavor qutrit is most significant
    assert grid.register_levels(2, (1, -1), 2) == [2, 1, 0, 2, 0]
    assert grid.register_index(2, (1, -1), 2) == grid.levels_to_index([2, 1, 0, 2, 0])
    assert grid.levels_to_index([1, 0, 0]) == 9
    assert grid.index_to_levels(9, 3) == [1, 0, 0]
    with pytest.raises(ValueError):
        grid.index_to_levels(27, 3)


@pytest.mark.parametrize("name", list(GRIDS))
def test_register_round_trip_and_negation_perm(name):
    zmax, flux, count = GRIDS[name]
    ml = grid.modes(zmax, flux)
    n = grid.n_trits_needed(ml)
    nq = grid.qutrits_per_neutrino(n)
    perm = grid.negation_permutation(n)
    assert perm.dtype.kind == "i" and perm.shape == (3 ** nq,)
    assert np.array_equal(np.sort(perm), np.arange(3 ** nq))
    assert np.array_equal(perm[perm], np.arange(3 ** nq))     # involution
    for a in range(grid.N_FLAVORS):
        for z in ml:
            i = grid.register_index(a, z, n)
            assert grid.register_decode(i, n) == (a, z)
            assert grid.register_decode(int(perm[i]), n) == (a, (-z[0], -z[1]))
    phys = grid.physical_indices(ml, n)
    assert len(phys) == 3 * count and len(set(phys.tolist())) == 3 * count
    # alpha outer, mode inner
    assert phys[count + 3] == grid.register_index(1, ml[3], n)


def test_negation_perm_equals_kron_X12():
    """n = 1: perm == 1 (x) X12 (x) X12, the only dense check (27 x 27)."""
    n = 1
    nq = grid.qutrits_per_neutrino(n)
    X12 = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
    U = np.eye(3)
    for _ in range(nq - 1):
        U = np.kron(U, X12)
    check_dense(U.shape[0])
    perm = grid.negation_permutation(n)
    P = np.zeros_like(U)
    P[perm, np.arange(3 ** nq)] = 1
    assert np.array_equal(P, U)


def test_flavor_constants():
    assert grid.N_FLAVORS == 3 and grid.FLAVOR_LABELS == ("e", "mu", "tau")


# ----------------------------------------------------------------------------- guard
def test_guard():
    assert MAX_DENSE_DIM == 4096
    assert check_dense(MAX_DENSE_DIM) == MAX_DENSE_DIM
    with pytest.raises(DenseTooLargeError):
        check_dense(MAX_DENSE_DIM + 1)
    assert issubclass(DenseTooLargeError, ValueError)
    assert check_dense(MAX_DENSE_DIM + 1, allow_large=True) == MAX_DENSE_DIM + 1
    with pytest.raises(ValueError):
        check_dense(-1)
