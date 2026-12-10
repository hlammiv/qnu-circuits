"""N-body sector Hamiltonians (qnu.nbody) against independent first-quantized builds.

Reference: H_fq = sum_a h1_a + sum_{a<b} h2_{ab} on the (3M)^N product space, built
with Kronecker products and particle permutations (no fermion operators), then
restricted with the antisymmetrising isometry Q of each sector.  Agreement of
Q^dag H_fq Q with the Fock-space sector_H checks matrix elements AND the fermionic
signs.  Every sector of the grid is checked, so the sector decomposition is complete.
"""
import math

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from qnu import grid
from qnu import hamiltonians as HM
from qnu import nbody as NB

from conftest import spmax

TOL = 1e-12
P = HM.Params()
M11 = grid.modes(3, True)          # 11 modes
M4 = grid.modes(2, True)           # 4 modes, 12 orbitals: room for N=4,5 product spaces


def _check_all_sectors(modes, params, N, **kw):
    Hfq = NB.first_quantized_H(modes, params, N, **kw)
    sizes = NB.sector_sizes(modes, N)
    assert sum(sizes.values()) == math.comb(3 * len(modes), N)
    for Z, dim in sizes.items():
        H, S = NB.sector_H(modes, params, N, Z, **kw)
        assert S.dim == dim
        Q = NB.first_quantized_isometry(S)
        assert spmax(Q.conj().T @ Q - sp.identity(dim)) < TOL
        assert spmax(Q.conj().T @ Hfq @ Q - H) < TOL, (N, Z)
        assert spmax(H - H.conj().T) < TOL


@pytest.mark.parametrize("N", [1, 2, 3])
def test_full_H_11_modes(N):
    _check_all_sectors(M11, P, N)


@pytest.mark.parametrize("N", [4, 5])
def test_full_H_small_grid_higher_N(N):
    _check_all_sectors(M4, P, N)


@pytest.mark.parametrize("kw", [dict(dE_tol=0.3), dict(dE_tol=0.0), dict(normal_ordered=False),
                                dict(include_kin=False), dict(include_nunu=False)])
def test_variants_N3(kw):
    _check_all_sectors(M4, P, 3, **kw)


def test_csy_params_N3():
    _check_all_sectors(M4, HM.Params.csy(Tbar=10.0), 3)


def test_N2_matches_existing_antisym_restriction():
    """Spectrum of the N=2 sectors = spectrum of the existing first-quantized
    H_full restricted to the antisymmetric subspace."""
    Hr, _ = HM.restrict_antisym(HM.H_full(M11, P))
    ev_ref = np.sort(np.linalg.eigvalsh(Hr.toarray()))
    ev = []
    for Z in NB.sector_sizes(M11, 2):
        H, _ = NB.sector_H(M11, P, 2, Z)
        ev.append(np.linalg.eigvalsh(H.toarray()))
    assert np.allclose(np.sort(np.concatenate(ev)), ev_ref, atol=1e-11)


def test_sector_sizes_match_enumeration():
    for modes, N in [(M11, 4), (grid.modes(3, False), 3)]:
        sizes = NB.sector_sizes(modes, N)
        for Z in list(sizes)[:: max(1, len(sizes) // 6)]:
            S = NB.sector_basis(modes, N, Z)
            assert S.dim == sizes[Z]
            assert np.all(np.diff(S.occ.astype(int), axis=1) > 0)   # sorted, no repeats
            z = np.array(modes)[S.occ.astype(int) % len(modes)]
            assert np.all(z.sum(axis=1) == np.array(Z))


def test_known_dimensions():
    assert sum(NB.sector_sizes(M11, 6).values()) == 1_107_568
    assert NB.largest_sector(M11, 6)[1] == 36_783
    assert NB.largest_sector(grid.modes(3, False), 4)[1] == 30_189


def test_basis_state_and_index():
    S = NB.sector_basis(M11, 3, NB.largest_sector(M11, 3)[0])
    for r in [0, S.dim // 2, S.dim - 1]:
        assert S.index(S.occ[r]) == r
        assert S.basis_state(S.occ[r])[r] == 1


def test_memory_guard():
    with pytest.raises(MemoryError):
        NB.sector_H(M11, P, 6, NB.largest_sector(M11, 6)[0], max_bytes=1_000_000)


def test_empty_sector_raises():
    with pytest.raises(ValueError):
        NB.sector_basis(M11, 2, (100, 0))


def test_dynamics_N3_matches_first_quantized():
    """Evolve one sector state with sector_H and with the product-space H."""
    Z = NB.largest_sector(M4, 3)[0]
    H, S = NB.sector_H(M4, P, 3, Z)
    Q = NB.first_quantized_isometry(S)
    Hfq = NB.first_quantized_H(M4, P, 3)
    psi = np.zeros(S.dim, complex); psi[0] = 1; psi[-1] = 1j; psi /= np.linalg.norm(psi)
    t = 3.7
    a = Q @ expm_multiply(-1j * t * H, psi)
    b = expm_multiply(-1j * t * Hfq, Q @ psi)
    assert np.allclose(a, b, atol=1e-10)
    assert abs(np.linalg.norm(a) - 1) < 1e-10


def test_energy_conserved_N4_11_modes():
    Z = NB.largest_sector(M11, 4)[0]
    H, S = NB.sector_H(M11, P, 4, Z)
    rng = np.random.default_rng(0)
    psi = rng.normal(size=S.dim) + 1j * rng.normal(size=S.dim); psi /= np.linalg.norm(psi)
    E0 = np.vdot(psi, H @ psi).real
    phi = expm_multiply(-1j * 2.0 * H, psi)
    assert abs(np.linalg.norm(phi) - 1) < 1e-10
    assert abs(np.vdot(phi, H @ phi).real - E0) < 1e-9


def test_chunking_does_not_change_H():
    Z = NB.largest_sector(M11, 4)[0]
    H1, _ = NB.sector_H(M11, P, 4, Z)
    H2, _ = NB.sector_H(M11, P, 4, Z, chunk_events=500)
    assert spmax(H1 - H2) < 1e-14
