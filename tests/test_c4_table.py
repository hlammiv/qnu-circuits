"""C4 block table (analysis/c4/block_table.py) vs independent computations."""
import importlib.util
import math
import os

import numpy as np
import pytest

from conftest import ROOT
from qnu import hamiltonians as HM

_spec = importlib.util.spec_from_file_location(
    "c4_block_table", os.path.join(ROOT, "analysis", "c4", "block_table.py"))
BT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BT)


@pytest.fixture(scope="module")
def table11():
    modes, n, ops, rows, amps = BT.build_table(11)
    return modes, rows


def _pi_sym():
    P = np.zeros((9, 9))
    for a in range(3):
        for b in range(3):
            P[a * 3 + b, a * 3 + b] += 0.5
            P[b * 3 + a, a * 3 + b] += 0.5
    return P


def _H_from_table(modes, rows, treatment):
    """sum_B lambda_B |fhat_B><fhat_B| (x) Pi_sym on the (3M)^2 ordered product basis."""
    M = len(modes)
    midx = {tuple(z): i for i, z in enumerate(modes)}
    G = np.zeros((M * M, M * M), dtype=complex)
    for r in rows:
        if r["treatment"] != treatment or r["null"]:
            continue
        idx = [midx[p[0]] * M + midx[p[1]] for p in r["_pairs"]]
        G[np.ix_(idx, idx)] += r["lam"] * np.outer(r["_fhat"], r["_fhat"].conj())
    T = np.einsum("ACab,ikjl->AiCkajbl", _pi_sym().reshape(3, 3, 3, 3),
                  G.reshape(M, M, M, M))
    return T.reshape((3 * M) ** 2, (3 * M) ** 2)


@pytest.mark.parametrize("treatment,dE", [("A", None), ("B0", 0.0), ("B0.3", 0.3), ("B1", 1.0)])
def test_table_reproduces_H_nunu(table11, treatment, dE):
    modes, rows = table11
    mu = 0.3
    H = HM.H_nunu(modes, HM.Params(mu=mu), dE_tol=dE).toarray() / (2 * mu)
    assert np.max(np.abs(_H_from_table(modes, rows, treatment) - H)) < 1e-12


def test_block_counts_and_partition(table11):
    modes, rows = table11
    M = len(modes)
    expect = {"A": (33, 27), "B0": (63, 48), "B0.3": (53, 40), "B1": (38, 32)}  # analysis/c7a
    for t, (nb, nn) in expect.items():
        tr = [r for r in rows if r["treatment"] == t]
        assert len(tr) == nb and sum(not r["null"] for r in tr) == nn
        assert sum(r["k"] for r in tr) == M * M
        # the blocks partition the ordered pairs
        pairs = [p for r in tr for p in r["_pairs"]]
        assert len(set(pairs)) == M * M
        # support = non-parallel ordered pairs, independent of the partition
        assert sum(r["support"] for r in tr) == sum(
            1 for p in modes for q in modes if abs(BT.W.cos_angle(p, q) - 1) > 1e-12)
        # fhat odd under z1 <-> z2 and normalised
        for r in tr:
            a = {p: x for p, x in zip(r["_pairs"], r["_fhat"])}
            for (z1, z2), x in a.items():
                assert abs(a[(z2, z1)] + x) < 1e-12
            if not r["null"]:
                assert abs(np.linalg.norm(r["_fhat"]) - 1) < 1e-12


def test_rank_one_and_symmetry(table11):
    modes, rows = table11
    assert BT.check_rank_one(rows, modes) == len(rows)
    assert BT.check_symmetry(rows, BT.symmetry_ops(modes)) == 2 * len(rows)


def test_distinct_lambda_stable(table11):
    _, rows = table11
    for t in ("A", "B0", "B0.3", "B1"):
        lam = [r["lam"] for r in rows if r["treatment"] == t and not r["null"]]
        counts = {len(BT.fuse_abs(lam, tol)) for tol in (1e-11, 1e-9, 1e-7)}
        counts |= {len(BT.fuse_rel(lam, tol)) for tol in (1e-8, 1e-6)}
        assert len(counts) == 1
    s = {r["treatment"]: r["n_lambda_abs"] for r in BT.summarize(11, 2, rows)}
    assert s == {"A": 13, "B0": 12, "B0.3": 15, "B1": 15}       # analysis/c7a


def test_out_of_grid_reference_no_leakage(table11):
    """W on span{z1 in block} + |ref>, W|ref> = |fhat>: W D W^dag restricted to the
    physical block equals 1 + (e^{-i phi} - 1)|fhat><fhat| and leaves it invariant."""
    _, rows = table11
    phi = 0.73
    for r in rows:
        if r["null"]:
            continue
        k = r["k"]
        v = np.concatenate([[0.0], r["_fhat"]])          # index 0 = reference z1 = 0
        e0 = np.zeros(k + 1); e0[0] = 1.0
        w = e0 - v
        Wm = np.eye(k + 1) - 2 * np.outer(w, w.conj()) / np.vdot(w, w)   # Householder
        assert np.allclose(Wm @ e0, v)
        D = np.eye(k + 1, dtype=complex); D[0, 0] = np.exp(-1j * phi)
        U = Wm @ D @ Wm.conj().T
        fh = r["_fhat"]
        target = np.eye(k) + (np.exp(-1j * phi) - 1) * np.outer(fh, fh.conj())
        assert np.max(np.abs(U[1:, 1:] - target)) < 1e-12
        assert np.max(np.abs(U[0, 1:])) < 1e-12 and np.max(np.abs(U[1:, 0])) < 1e-12


def test_reference_code_is_unused():
    """z1 = (0, 0) is all-|0> on the 2n momentum trits and no grid mode has that code."""
    for M in (11, 28, 35):
        modes = BT.grid_modes(M)
        n = BT.GR.n_trits_needed(modes)
        ref = BT.reg_code(BT.Z1_REF, n)
        assert ref == "0" * (2 * n)
        assert ref not in {BT.reg_code(z, n) for z in modes}
