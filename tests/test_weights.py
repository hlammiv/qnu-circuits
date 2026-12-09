"""qnu.weights: f/g convention, rank-one Z blocks, gap-based energy classes, legacy partner counts."""
import cmath
import math
from collections import defaultdict

import numpy as np
import pytest

from qnu import grid, weights

from conftest import GRIDS


# ----------------------------------------------------------------------------- f, g
def test_f_convention_and_symmetries(m28):
    rng = np.random.default_rng(0)
    for _ in range(200):
        p, q, pp, qp = (m28[i] for i in rng.integers(len(m28), size=4))
        fv = weights.f(p, q)
        ref = (cmath.exp(-1j * math.atan2(p[1], p[0])) - cmath.exp(-1j * math.atan2(q[1], q[0]))) / math.sqrt(2)
        assert abs(fv - ref) < 1e-15
        assert abs(weights.f(q, p) + fv) < 1e-15                       # antisymmetric
        assert abs(abs(fv) ** 2 - (1 - weights.cos_angle(p, q))) < 1e-13  # eq:gforward
        g = weights.g(pp, p, qp, q)
        assert abs(g - weights.f(pp, qp).conjugate() * fv) < 1e-15
        assert abs(g - weights.g(qp, q, pp, p)) < 1e-14               # CSY symmetries
        assert abs(g + weights.g(pp, q, qp, p)) < 1e-14
    with pytest.raises(ValueError):
        weights.azimuth((0, 0))


def test_f_matches_legacy(m11, legacy_t6):
    for p in m11:
        for q in m11:
            assert abs(weights.f(p, q) - legacy_t6["ffun"](p, q)) < 1e-14


# ----------------------------------------------------------------------------- blocks, rank one
def test_blocks_by_Z_structure(m11, legacy_t6):
    B = weights.blocks_by_Z(m11)
    assert list(B) == sorted(B)
    assert sum(len(v) for v in B.values()) == len(m11) ** 2
    for Z, prs in B.items():
        assert all(tuple(a + b for a, b in zip(p, q)) == Z for p, q in prs)
        assert prs == sorted(prs, key=lambda pq: (m11.index(pq[0]), m11.index(pq[1])))
    legacy = legacy_t6["blocks_byZ"](m11)
    assert {Z: sorted(v) for Z, v in B.items()} == {Z: sorted(v) for Z, v in legacy.items()}


@pytest.mark.parametrize("name", list(GRIDS))
def test_rank_one(name, legacy_t6):
    zmax, flux, _ = GRIDS[name]
    ml = grid.modes(zmax, flux)
    gwt = legacy_t6["gwt"]
    n_null = 0
    for b in weights.z_blocks(ml):
        G = weights.block_g_matrix(b)
        # entries agree with the legacy t6 weight
        for i, (pp, qp) in enumerate(b.pairs):
            for j, (p, q) in enumerate(b.pairs):
                assert abs(G[i, j] - gwt(pp, p, qp, q)) < 1e-12
        assert np.abs(G - b.lam * np.outer(b.fhat, b.fhat.conj())).max() < 1e-12
        ev = np.linalg.eigvalsh(G)
        assert np.sum(np.abs(ev) > 1e-9) <= 1
        assert abs(b.lam - float(np.sum(np.abs(b.fvals) ** 2))) < 1e-12 or b.null
        if b.null:
            n_null += 1
            assert b.lam == 0.0 and np.all(b.fhat == 0) and np.abs(G).max() < 1e-12
        else:
            assert abs(ev[-1] - b.lam) < 1e-9
            assert abs(np.linalg.norm(b.fhat) - 1) < 1e-12
    assert n_null > 0            # e.g. Z = 2z with only (z, z)


def test_block_g_matrix_guard():
    pairs = [((1, 0), (0, 1))] * 4097
    b = weights.ZBlock(Z=(1, 1), pairs=pairs, energies=np.ones(4097),
                       fvals=np.zeros(4097, complex), lam=0.0, fhat=np.zeros(4097, complex), null=True)
    with pytest.raises(ValueError):
        weights.block_g_matrix(b)


# ----------------------------------------------------------------------------- energy classes
def _exact_E(p, q):
    """|p| + |q| as an exact canonical form {squarefree s: integer coefficient}."""
    def sqfree(n):
        k, s, f = 1, n, 2
        while f * f <= s:
            while s % (f * f) == 0:
                s //= f * f
                k *= f
            f += 1
        return s, k
    d = defaultdict(int)
    for z in (p, q):
        s, k = sqfree(z[0] ** 2 + z[1] ** 2)
        d[s] += k
    return frozenset(d.items())


def test_energy_classes_gap_rule():
    E = np.array([1.0, 0.0, 0.2, 0.4, 1.0 + 1e-12, 2.0])
    # chaining: 0 -> 0.2 -> 0.4 (gaps 0.2 < 0.3), then a gap of 0.6 >= 0.3
    assert weights.energy_classes(E, 0.3) == [[1, 2, 3], [0, 4], [5]]
    # dE_tol=0: only exact (eq_tol) degeneracy merges
    assert weights.energy_classes(E, 0.0) == [[1], [2], [3], [0, 4], [5]]
    # a gap equal to dE_tol starts a new class
    assert weights.energy_classes([0.0, 0.5], 0.5) == [[0], [1]]
    assert weights.energy_classes(E, 1e9) == [[1, 2, 3, 0, 4, 5]]
    assert weights.energy_classes([], 0.3) == []
    with pytest.raises(ValueError):
        weights.energy_classes(E, -0.1)
    assert abs(weights.class_width(E, [1, 2, 3]) - 0.4) < 1e-15


@pytest.mark.parametrize("name", list(GRIDS))
def test_energy_classes_limits(name):
    zmax, flux, _ = GRIDS[name]
    ml = grid.modes(zmax, flux)
    for b in weights.z_blocks(ml):
        # tol -> 0 : exact kinetic-energy shells
        shells = defaultdict(list)
        for i, (p, q) in enumerate(b.pairs):
            shells[_exact_E(p, q)].append(i)
        cl0 = weights.energy_classes(b, 0.0)
        assert sorted(map(sorted, cl0)) == sorted(map(sorted, shells.values()))
        # tol -> inf : one class per Z block
        clinf = weights.energy_classes(b, 1e9)
        assert len(clinf) == 1 and sorted(clinf[0]) == list(range(b.size))
        # every class list is a partition of the block, ascending in energy
        for tol in (0.1, 0.3, 1.0):
            cl = weights.energy_classes(b, tol)
            assert sorted(i for c in cl for i in c) == list(range(b.size))
            lo = [b.energies[c].min() for c in cl]
            hi = [b.energies[c].max() for c in cl]
            assert all(hi[k] + tol <= lo[k + 1] + 1e-12 for k in range(len(cl) - 1))
    c0 = weights.class_census(ml, 0.0)
    cinf = weights.class_census(ml, 1e9)
    assert c0["max_width"] < 1e-9
    assert cinf["n_classes"] == cinf["n_blocks"] == c0["n_blocks"]
    assert c0["n_pairs"] == cinf["n_pairs"] == len(ml) ** 2
    # number of classes is monotone non-increasing in dE_tol
    counts = [weights.class_census(ml, t)["n_classes"] for t in (0.0, 0.1, 0.3, 1.0, 1e9)]
    assert counts == sorted(counts, reverse=True)


def test_class_census_11_values(m11):
    """Values quoted in the hamiltonians check notes (11-mode flux grid)."""
    c3 = weights.class_census(m11, 0.3)
    c1 = weights.class_census(m11, 1.0)
    assert c3["n_classes"] == 53 and abs(c3["max_width"] - 0.229) < 1e-3
    assert c1["n_classes"] == 38 and abs(c1["max_width"] - 1.236) < 1e-3


def test_class_vectors(m11):
    for b in weights.z_blocks(m11):
        for c in weights.energy_classes(b, 0.3):
            lam, fh = weights.class_vectors(b, c)
            assert abs(lam - float(np.sum(np.abs(b.fvals[c]) ** 2))) < 1e-14
            if lam > 0:
                assert abs(np.linalg.norm(fh) - 1) < 1e-12
                assert np.allclose(lam * np.outer(fh, fh.conj()),
                                   np.outer(b.fvals[c].conj(), b.fvals[c]))
            else:
                assert np.all(fh == 0)
        # whole block as one class reproduces the block data
        lam, fh = weights.class_vectors(b, list(range(b.size)))
        assert abs(lam - b.lam) < 1e-12 and np.allclose(fh, b.fhat)


# ----------------------------------------------------------------------------- legacy partner counts
@pytest.mark.parametrize("zmax,flux", [(3, True), (3, False), (5, True), (2, False)])
def test_partner_stats_match_legacy(zmax, flux, legacy_t6):
    ml = grid.modes(zmax, flux)
    for tr, dE in [("bare", 0), ("window", 0.1), ("window", 0.3), ("shell", 0)]:
        assert weights.partner_stats(ml, tr, dE) == legacy_t6["partner_stats"](ml, tr, dE)


def test_partner_count_11_bare_is_3p3(m11):
    s = weights.partner_stats(m11, "bare")
    assert round(s["avg"], 1) == 3.3
    with pytest.raises(ValueError):
        weights.partner_stats(m11, "nonsense")
