"""C5c: one full pair term A^dag W M W^dag A on the 11-mode grid (qnu.pairterm),
checked column by column against evolution.U_pair_rank1 (exact, global phase
included) with zero leakage.  The default set checks a fixed sample of
physical columns; the full 1089-column checks are in the slow set (they are
also run by analysis/c5/pair_term.py)."""
import numpy as np
import pytest

from qnu import hamiltonians as HM
from qnu import pairterm as PTm
from qnu import stateprep as SP

P = HM.Params(mu=0.3)
_CACHE: dict = {}


def _cols(n=90, seed=0):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(1089, size=n, replace=False))


@pytest.mark.parametrize("design,mode,adder,flavor", [
    ("mux", "nt", "ours", "fit"),
    ("givens", "ft", "ours_ft", "c3_ft"),
    ("givens", "nt", "bcrs", "c3_native"),
])
def test_pair_term_A_sampled(m11, design, mode, adder, flavor):
    t = 0.9
    PT = PTm.pair_term_circuit(m11, P, t, design=design, mode=mode, adder=adder,
                               flavor=flavor, W_cache=_CACHE)
    r = PTm.verify_pair_term(PT, m11, P, t, cols=_cols())
    assert r["ok"], r


def test_pair_term_B0_sampled(m11):
    t = 1.3
    PT = PTm.pair_term_circuit(m11, P, t, dE_tol=0.0, design="givens", mode="nt",
                               adder="ours", flavor="c3_native", W_cache=_CACHE)
    assert PT.info["n_terms"] == 48 and PT.info["n_groups"] == 1
    r = PTm.verify_pair_term(PT, m11, P, t, dE_tol=0.0, cols=_cols(seed=1))
    assert r["ok"], r


@pytest.mark.parametrize("dE", [None, 0.0])
def test_pair_term_interleaved_sampled(m11, dE):
    """FT interleaved assembly: one V^dag B12 .. B12 V frame, per-Z flag shared
    by S_Z^dag, D_Z, S_Z (the flag must separate Z from null Z too)."""
    t = 0.9
    PT = PTm.pair_term_circuit(m11, P, t, dE_tol=dE, design="givens", mode="ft",
                               adder="ours_ft", flavor="c3_ft", assembly="interleaved")
    r = PTm.verify_pair_term(PT, m11, P, t, dE_tol=dE, cols=_cols(n=45, seed=2))
    assert r["ok"], r


def test_label_pruning(m11):
    """The flavor label is pruned to the Z trits that keep physical Z with
    different angles apart (4 of 6 on the 11-mode grid)."""
    PT = PTm.pair_term_circuit(m11, P, 0.9, design="givens", mode="nt", W_cache=_CACHE)
    f = PT.info["flavor"][0]
    assert (f["label_wires"], f["label_pruned"]) == (6, 4)


def test_adder_layout(m11):
    """After A the Z wires hold Z_code(z1 + z2); BCRS: unsigned Z + 8."""
    L = PTm.make_layout(2)
    rows = PTm.phys_rows(m11, L)[::37]
    for kind in ("ours", "bcrs"):
        out, amps, tags = SP.sim_sparse(PTm.adder_circuit(L, kind), rows, np.ones(len(rows)),
                                        np.arange(len(rows)))
        zc = PTm.zcode_fn(kind, 2)
        code = {SP.z1_code(z, 2): z for z in m11}
        for r_in, r_out in zip(rows[tags], out):
            z1, z2 = code[tuple(r_in[L.z1])], code[tuple(r_in[L.z2])]
            assert tuple(r_out[L.Z]) == zc((z1[0] + z2[0], z1[1] + z2[1]))
            assert tuple(r_out[L.z1]) == tuple(r_in[L.z1]) and not np.any(r_out[L.add_anc])


@pytest.mark.slow
@pytest.mark.parametrize("dE", [None, 0.0])
def test_pair_term_all_columns(m11, dE):
    for t in (0.37, 2.1):
        PT = PTm.pair_term_circuit(m11, P, t, dE_tol=dE, design="givens", mode="ft",
                                   adder="ours_ft", flavor="c3_ft", W_cache=_CACHE)
        r = PTm.verify_pair_term(PT, m11, P, t, dE_tol=dE)
        assert r["ok"] and r["n_cols"] == 1089, r
