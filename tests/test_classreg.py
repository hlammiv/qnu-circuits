"""C7b: class register for the first-order (B) pair term (qnu.classreg)."""
import numpy as np
import pytest

from qnu import classreg as CR
from qnu import evolution as EV
from qnu import grid
from qnu import pairterm as PTm
from qnu import stateprep as SP
from qnu import weights as Wt

M8 = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if (x, y) != (0, 0)]   # 1 trit/component


def _func(modes, dE, labels=None, on="z1z2"):
    n = grid.n_trits_needed(modes)
    rows = CR.class_table(modes, dE, labels=labels)
    zc = PTm.zcode_fn("ours", n)
    if on == "z1z2":
        f = CR.care_function(rows, lambda r: SP.z1_code(r.z1, n) + SP.z1_code(r.z2, n))
    else:
        f = CR.care_function(rows, lambda r: SP.z1_code(r.z1, n) + tuple(zc(r.Z)))
    return rows, f


@pytest.mark.parametrize("dE", [0.0, 0.3, 1.0])
def test_class_table_matches_weights(m11, dE):
    rows = CR.class_table(m11, dE)
    assert len(rows) == len(m11) ** 2
    labels = CR.assign_labels(m11, dE)
    # distinct labels for the non-null classes of each Z; lambda sums to lambda_Z
    byZ = {}
    for (Z, ci), l in labels.items():
        byZ.setdefault(Z, []).append(l)
    assert all(len(set(v)) == len(v) for v in byZ.values())
    for b in Wt.z_blocks(m11):
        lam = {r.cls: r.lam for r in rows if r.Z == b.Z}
        assert abs(sum(lam.values()) - b.lam) < 1e-10
    # care points: f != 0 in a non-null class, Sum_s = 100 on 11 modes
    assert sum(r.care for r in rows) == 100


@pytest.mark.parametrize("dE", [0.0, 0.3, 1.0])
def test_lookup_1trit_all_inputs(dE):
    """C7b.2: 4 input trits (z1, z2) + label; truth-table permutation on every
    input and every initial label value, ancillas clean."""
    rows, f = _func(M8, dE)
    r = max(CR.n_label_trits(CR.assign_labels(M8, dE)), 1)
    k = 4 + r + 4
    for mode in ("nt", "ft"):
        C, info = CR.lookup_circuit(f, [0, 1, 2, 3], list(range(4, 4 + r)), k,
                                    list(range(4 + r, k)), mode=mode)
        chk = CR.check_lookup(C, f, info["covers"], [0, 1, 2, 3], list(range(4, 4 + r)), k)
        assert chk["ok"], chk


def test_lookup_2trit_care_points(m11):
    """C7b.3 (n = 2, dE_tol = 0.3) on the care points; cost model = built circuit."""
    rows, f = _func(m11, 0.3)
    k = 8 + 1 + 8
    C, info = CR.lookup_circuit(f, list(range(8)), [8], k, list(range(9, k)))
    chk = CR.check_lookup(C, f, info["covers"], list(range(8)), [8], k, all_inputs=False)
    assert chk["ok"], chk
    assert SP.cost_summary(C)["sum"] == CR.cover_cost(f, 1, "nt")


def test_cube_cover_exact():
    rng = np.random.default_rng(1)
    pts = {}
    while len(pts) < 40:
        pts[tuple(int(v) for v in rng.integers(0, 3, 6))] = int(rng.integers(0, 3))
    cov = CR.cube_cover(pts, 6)
    for x, v in pts.items():
        assert sum(s for lits, s in cov if all(x[q] == l for q, l in lits)) % 3 == v


@pytest.mark.parametrize("dE", [0.3, 1.0])
def test_pair_term_classreg_nt(m11, P03, dE):
    """C7b.4/5: all 1089 physical columns vs exp(-i t H_nunu(dE_tol)), zero leakage
    (label register and every ancilla back to |0>)."""
    t = 0.9
    PT = CR.classreg_pair_term(m11, P03, t, dE, lookup_on="z1z2")
    U = EV.U_pair(m11, P03, t, dE_tol=dE)
    r = CR.verify_columns(PT.circuit, PT.layout, m11, U)
    assert r["max_err"] < 1e-9 and r["max_leak"] < 1e-12, r
    assert SP.cost_summary(PT.circuit)["native"]


@pytest.mark.slow
@pytest.mark.parametrize("dE", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("kw", [dict(mode="nt", adder="ours", flavor="fit", lookup_on="z1Z"),
                                dict(mode="ft", adder="ours_ft", flavor="fit", lookup_on="z1z2"),
                                dict(design="givens", mode="ft", adder="ours_ft", flavor="c3_ft",
                                     n_pool=16)])
def test_pair_term_classreg_variants(m11, P03, dE, kw):
    for t in (0.37, 2.1):
        PT = CR.classreg_pair_term(m11, P03, t, dE, **kw)
        r = CR.verify_columns(PT.circuit, PT.layout, m11, EV.U_pair(m11, P03, t, dE_tol=dE))
        assert r["max_err"] < 1e-9 and r["max_leak"] < 1e-12, (kw, t, r)


@pytest.mark.slow
def test_pairwise_step_N3(m11, P03):
    """One Strang step, N = 3, (B) at dE_tol = 0.3, Z = (4, 0) sector, vs PairwiseProduct."""
    from qnu import assembly as ASM
    from qnu import pairwise as PW
    dt, dE = 0.9, 0.3
    M = len(m11)
    S = CR.pairwise_step(m11, P03, dt, dE, N=3)
    pw = PW.PairwiseProduct(m11, P03, 3, dE_tol=dE)
    seq = PW.step_sequence(pw.pairs, 2, True)
    idx = {z: i for i, z in enumerate(m11)}
    om = [idx[(1, -1)], idx[(1, 1)], idx[(2, 0)]]
    psi = ASM.slater_state(sorted(a * M + m for a, m in zip((0, 1, 2), om)), 3 * M)
    ref = pw.to_vector(pw.apply_seq(seq, dt, pw.to_tensor(psi)))
    rows, amps = CR.nreg_rows(psi, m11, S.regs, S.k)
    r2, a2, _ = SP.sim_sparse(S.circuit, rows, amps)
    out, leak = CR.nreg_vector(r2, a2, m11, S.regs, S.k)
    assert np.abs(out - ref).max() < 1e-9 and leak < 1e-12
