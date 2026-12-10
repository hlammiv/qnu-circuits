"""C9: two-neutrino antisymmetric state preparation (qnu.antisym)."""
import itertools
import math

import numpy as np
import pytest

from qnu import antisym as A
from qnu import arith as ar
from qnu import grid
from qnu import hamiltonians as HM
from qnu import qutrit_sim as qs
from qnu import resources as R
from qnu.flavor import apply_sparse
from qnu.qutrit_sim import circuit_unitary

FLAV = A.RegSpec(0, 0)      # 1 qutrit per register (9-dim pair space)
ONE_TRIT = A.RegSpec(1, 1)  # flavor + 1 trit (81-dim)
N1_2D = A.RegSpec(1, 2)     # flavor + (zx, zy), one trit each (729-dim)


def all_codes(spec):
    return [list(c) for c in itertools.product(range(3), repeat=spec.nq)]


def sign_step_output(ss, lv1, lv2):
    """Sparse output of the sign step on |lv1>|lv2>|0>|0>: dict over
    (reg1 index, reg2 index) of amplitudes, plus the norm with an ancilla != 0."""
    rows, amps = apply_sparse(ss.circuit, list(lv1) + list(lv2) + [0, 0])
    ok = (rows[:, ss.sign_anc] == 0) & (rows[:, ss.scratch] == 0)
    q = ss.spec.nq
    pw = 3 ** np.arange(q - 1, -1, -1)
    i1, i2 = rows[:, :q] @ pw, rows[:, q:2 * q] @ pw
    out = {(int(a), int(b)): amp for a, b, amp, g in zip(i1, i2, amps, ok) if g}
    return out, float(np.sum(np.abs(amps[~ok]) ** 2))


def check_pair(ss, lv1, lv2, eps=1):
    out, leak = sign_step_output(ss, lv1, lv2)
    a, b = grid.levels_to_index(lv1), grid.levels_to_index(lv2)
    assert leak < 1e-20
    assert set(out) == {(a, b), (b, a)}
    assert abs(out[(a, b)] - eps / math.sqrt(2)) < 1e-12
    assert abs(out[(b, a)] + eps / math.sqrt(2)) < 1e-12


# ----------------------------------------------------------------------------
# building blocks
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["native", "p9"])
def test_two_qutrit_blocks(mode):
    assert np.allclose(circuit_unitary(A.c1_x12(0, 1, 2, mode=mode), 2), A.C1_X12)
    assert np.allclose(circuit_unitary(A.s1120(0, 1, 2, mode=mode), 2), A.S1120)


def test_minus_prep():
    psi = A.MINUS_PREP @ np.array([1, 0, 0])
    assert np.allclose(psi, [1 / math.sqrt(2), -1 / math.sqrt(2), 0])
    assert np.allclose(A.MINUS_PREP @ A.MINUS_PREP.conj().T, np.eye(3))
    # not Clifford and not a diagonal: needs approximate synthesis
    assert R.classify_1q(A.MINUS_PREP)["kind"] == "other"


@pytest.mark.parametrize("mode", ["composite", "native", "p9"])
def test_C9a1_flavor_comparator_truth_table(mode):
    U = circuit_unitary(A.flavor_comparator(mode=mode), 4)
    for a, b, t in itertools.product(range(3), repeat=3):
        out = U @ qs.basis_state([a, b, 0, t])
        assert np.allclose(out, qs.basis_state([a, b, 0, (t + (a > b)) % 3]))


@pytest.mark.parametrize("spec", [ONE_TRIT, N1_2D, A.RegSpec(2, 2)])
@pytest.mark.parametrize("key", ["s", "csy"])
def test_C9a2_register_comparator_exhaustive(spec, key):
    """All 3^(2q) register pairs (incl. z = 0 and off-grid codes), composite
    gates: target = [key(reg1) > key(reg2)], with key the lexicographic order on
    (flavor, z_x, z_y) as signed integers ('s') or (z_y, z_x, flavor) ('csy')."""
    q = spec.nq
    k = 2 * q + 2
    kw = A.key_wires(spec, key)
    C = A.register_comparator(kw, [q + w for w in kw], [w == 0 for w in kw], 2 * q, 2 * q + 1,
                              k, mode="composite")
    codes = np.array(all_codes(spec))
    L = np.array([np.concatenate([c1, c2, [0, 0]]) for c1 in codes for c2 in codes])
    out = ar.classical_apply(C, L)
    assert np.array_equal(out[:, :2 * q + 1], L[:, :2 * q + 1])

    def tup(lv):
        al, z = spec.decode(lv)
        return (al,) + z if key == "s" else tuple(reversed(z)) + (al,)
    want = np.array([int(tup(r[:q]) > tup(r[q:2 * q])) for r in L])
    assert np.array_equal(out[:, -1], want)


@pytest.mark.parametrize("mode", ["native", pytest.param("p9", marks=pytest.mark.slow)])
def test_C9a2_comparator_gate_levels_n1(mode):
    """Native and Clifford+P9 comparators equal the composite one (dense, 8 qutrits
    as a batch of all 729 register pairs)."""
    spec = N1_2D
    q, k = spec.nq, 2 * spec.nq + 2
    kw = A.key_wires(spec, "s")
    args = (kw, [q + w for w in kw], [w == 0 for w in kw], 2 * q, 2 * q + 1, k)
    Cc = A.register_comparator(*args, mode="composite")
    Cm = A.register_comparator(*args, mode=mode)
    codes = np.array(all_codes(spec))
    L = np.array([np.concatenate([c1, c2, [0, 0]]) for c1 in codes for c2 in codes])[::7]
    want = ar.classical_apply(Cc, L)
    got = ar.apply_to_basis_batch(Cm, k, L)
    idx = want @ (3 ** np.arange(k - 1, -1, -1))
    assert np.allclose(np.abs(got[np.arange(len(L)), idx]), 1.0)


@pytest.mark.parametrize("mode", ["composite", "native", "p9"])
def test_C9a3_controlled_swap(mode):
    """Two 2-qutrit registers + control (5 qutrits, dense)."""
    C = A.controlled_swap([0, 1], [2, 3], 4, 5, mode=mode)
    U = circuit_unitary(C, 5)
    for lv in itertools.product(range(3), repeat=5):
        a, b, c = lv[:2], lv[2:4], lv[4]
        want = list(b) + list(a) + [c] if c == 1 else list(lv)
        assert np.allclose(U @ qs.basis_state(lv), qs.basis_state(want))


# ----------------------------------------------------------------------------
# C9.0 warm-up
# ----------------------------------------------------------------------------
def test_C9_0_flavor_warmup():
    """V^dag(|s> |-_12>) is SWAP-odd; it is +-(column of antisym_isometry(3))."""
    Q = HM.antisym_isometry(3).toarray()
    signs = []
    for s in range(3):
        psi = A.flavor_warmup(s).apply(qs.basis_state([0, 0]))
        assert np.allclose(qs.SWAP @ psi, -psi)
        ov = Q.conj().T @ psi
        j = int(np.argmax(np.abs(ov)))
        assert abs(abs(ov[j]) - 1) < 1e-12
        signs.append((j, int(np.round(ov[j].real))))
    # s -> (column, sign): columns (0,1),(0,2),(1,2) = 0,1,2
    assert sorted(signs) == [(0, -1), (1, 1), (2, -1)]


# ----------------------------------------------------------------------------
# C9a.4 / C9a.5 sign step on small registers (exhaustive)
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("spec", [FLAV, ONE_TRIT])
@pytest.mark.parametrize("mode", ["composite", "native", pytest.param("p9", marks=pytest.mark.slow)])
@pytest.mark.parametrize("key", ["s", "csy"])
def test_C9a5_sign_step_vs_antisym_isometry(spec, mode, key):
    """Every sorted pair: output (|ab> - |ba>)/sqrt2 = antisym_isometry column
    with order = codes sorted by key, ancillas back to |0>, odd under exchange."""
    if spec is FLAV and key == "csy":
        pytest.skip("same as 's' for flavor only")
    ss = A.sign_step(spec, key=key, mode=mode)
    q, nsp = spec.nq, 3 ** spec.nq
    codes = all_codes(spec)
    order = sorted(range(nsp), key=lambda i: A.key_value(codes[i], spec, key))
    Q = HM.antisym_isometry(nsp, order).tocsc()
    for col, (i, j) in enumerate(itertools.combinations(range(nsp), 2)):
        lv1, lv2 = codes[order[i]], codes[order[j]]
        out, leak = sign_step_output(ss, lv1, lv2)
        assert leak < 1e-20
        v = np.zeros(nsp * nsp, complex)
        for (a, b), amp in out.items():
            v[a * nsp + b] = amp
        assert np.allclose(v, Q[:, col].toarray().ravel(), atol=1e-12)
        assert np.allclose(v.reshape(nsp, nsp).T.ravel(), -v)


@pytest.mark.parametrize("mode,stride", [("composite", 3), ("native", 11),
                                         pytest.param("composite", 1, marks=pytest.mark.slow),
                                         pytest.param("native", 1, marks=pytest.mark.slow),
                                         pytest.param("p9", 1, marks=pytest.mark.slow)])
def test_C9a5_sign_step_n1_2d(mode, stride):
    """n = 1 2D registers (729-dim pair space): all 351 sorted pairs
    (native: every 11th by default, all in the slow run)."""
    spec = N1_2D
    ss = A.sign_step(spec, mode=mode)
    codes = sorted(all_codes(spec), key=lambda c: A.key_value(c, spec))
    for lv1, lv2 in list(itertools.combinations(codes, 2))[::stride]:
        check_pair(ss, lv1, lv2)


@pytest.mark.parametrize("spec", [FLAV, ONE_TRIT, pytest.param(N1_2D, marks=pytest.mark.slow)])
def test_C9a4_diff_design(spec):
    """design='diff': output eps * (|ab> - |ba>)/sqrt2 for the s-sorted pair,
    eps = +1 iff the diff orientation agrees with the s order."""
    ss = A.sign_step(spec, design="diff", mode="composite")
    codes = sorted(all_codes(spec), key=lambda c: A.key_value(c, spec))
    for lv1, lv2 in itertools.combinations(codes, 2):
        x, y = A.orient(lv1, lv2, spec, design="diff")
        eps = 1 if x == lv1 else -1
        assert eps == (1 if A.diff_sign(lv1, lv2, spec) == 0 else -1)
        out, _ = sign_step_output(ss, x, y)
        a, b = grid.levels_to_index(lv1), grid.levels_to_index(lv2)
        assert abs(out[(a, b)] - eps / math.sqrt(2)) < 1e-12
        check_pair(ss, x, y)


def test_C9a4_sign_step_p9_one_trit_sample():
    """Clifford+P9 sign step, one-trit registers, every 9th sorted pair."""
    ss = A.sign_step(ONE_TRIT, mode="p9")
    codes = sorted(all_codes(ONE_TRIT), key=lambda c: A.key_value(c, ONE_TRIT))
    for lv1, lv2 in list(itertools.combinations(codes, 2))[::9]:
        check_pair(ss, lv1, lv2)


@pytest.mark.parametrize("mode", ["native", "p9"])
def test_C9a4_diff_design_gate_levels(mode):
    ss = A.sign_step(ONE_TRIT, design="diff", mode=mode)
    codes = all_codes(ONE_TRIT)
    for lv1, lv2 in itertools.combinations(codes, 2):
        x, y = A.orient(lv1, lv2, ONE_TRIT, design="diff")
        check_pair(ss, x, y)


def test_C9a4_promise_violations():
    """a = b: input returned, sign ancilla left in |->.  a > b: ancilla not reset."""
    spec = ONE_TRIT
    ss = A.sign_step(spec, mode="composite")
    a, b = [0, 1], [2, 0]
    assert A.is_promise(a, b, spec)
    rows, amps = apply_sparse(ss.circuit, a + a + [0, 0])
    got = {tuple(r): v for r, v in zip(rows.tolist(), amps)}
    assert set(got) == {tuple(a + a + [0, 0]), tuple(a + a + [1, 0])}
    rows, amps = apply_sparse(ss.circuit, b + a + [0, 0])
    got = {tuple(r): v for r, v in zip(rows.tolist(), amps)}
    assert set(got) == {tuple(b + a + [2, 0]), tuple(a + b + [1, 0])}


# ----------------------------------------------------------------------------
# real grids
# ----------------------------------------------------------------------------
def _check_grid(mode_list, key, mode, design="lex", stride=1):
    from qnu.flavor import apply_sparse as aps
    n = grid.n_trits_needed(mode_list)
    spec = A.RegSpec(n, 2)
    M = len(mode_list)
    o = list(range(3 * M)) if key == "s" else HM.csy_orbital_order(mode_list)
    Q = HM.antisym_isometry(3 * M, o).tocsc()
    phys = {int(r): s for s, r in enumerate(grid.physical_indices(mode_list, n))}
    lv = [spec.levels(s // M, mode_list[s % M]) for s in range(3 * M)]
    ss = A.sign_step(spec, key=key, mode=mode, design=design)
    eps = A.order_sign_map(mode_list, n, key=key) if design == "diff" else None
    q = spec.nq
    pw = 3 ** np.arange(q - 1, -1, -1)
    pairs = list(itertools.combinations(range(3 * M), 2))
    for col in range(0, len(pairs), stride):
        i, j = pairs[col]
        x, y = lv[o[i]], lv[o[j]]
        if design == "diff":
            x, y = A.orient(x, y, spec, key=key, design="diff")
        rows, amps = aps(ss.circuit, x + y + [0, 0])
        assert np.all(rows[:, 2 * q:] == 0)                   # ancillas returned
        s1 = [phys.get(int(r)) for r in rows[:, :q] @ pw]
        s2 = [phys.get(int(r)) for r in rows[:, q:2 * q] @ pw]
        assert None not in s1 and None not in s2               # zero leakage
        v = {a * 3 * M + b: amp for a, b, amp in zip(s1, s2, amps)}
        qc = Q[:, col].tocoo()
        e = 1 if eps is None else eps[col]
        want = {int(r): e * val for r, val in zip(qc.row, qc.data)}
        assert set(v) == set(want)
        assert all(abs(v[r] - want[r]) < 1e-12 for r in want)


@pytest.mark.parametrize("key", ["s", "csy"])
def test_key_matches_codebase_orders(m11, m28, m35, key):
    for ml in (m11, m28, m35):
        assert A.key_matches_order(ml, grid.n_trits_needed(ml), key)
    # a shuffled mode list does not match the 's' key
    assert not A.key_matches_order(m11[::-1], 2, "s")


@pytest.mark.parametrize("key,stride", [("s", 2), ("csy", 5),
                                        pytest.param("s", 1, marks=pytest.mark.slow),
                                        pytest.param("csy", 1, marks=pytest.mark.slow)])
def test_C9a5_11_modes_all_pairs(m11, key, stride):
    """11 modes, n = 2 (5 qutrits per register, 12 with ancillas): all 528
    sorted physical pairs equal the antisym_isometry columns (s order or CSY
    order), ancillas reset, no leakage."""
    _check_grid(m11, key, "composite", stride=stride)


def test_C9a5_11_modes_native_sample(m11):
    _check_grid(m11, "s", "native", stride=7)


def test_C9a5_11_modes_diff(m11):
    _check_grid(m11, "s", "composite", design="diff", stride=4)


def test_order_sign_map_11(m11):
    eps = A.order_sign_map(m11, 2)
    assert eps.shape == (528,)
    assert set(np.unique(eps)) == {-1, 1}


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["native", "p9"])
def test_C9a5_11_modes_gate_levels_all(m11, mode):
    _check_grid(m11, "s", mode)
    _check_grid(m11, "csy", mode, stride=5)
    _check_grid(m11, "s", mode, design="diff", stride=5)


@pytest.mark.slow
def test_C9a5_28_35_modes(m28, m35):
    _check_grid(m28, "s", "composite")
    _check_grid(m28, "csy", "composite", stride=3)
    _check_grid(m35, "s", "composite", stride=2)
    _check_grid(m35, "csy", "composite", stride=5)


@pytest.mark.slow
def test_C9a2_comparator_n3_sampled():
    spec = A.RegSpec(3, 2)
    q = spec.nq
    k = 2 * q + 2
    kw = A.key_wires(spec, "s")
    C = A.register_comparator(kw, [q + w for w in kw], [w == 0 for w in kw], 2 * q, 2 * q + 1,
                              k, mode="composite")
    rng = np.random.default_rng(1)
    L = np.zeros((200000, k), dtype=np.int64)
    L[:, :2 * q] = rng.integers(0, 3, size=(200000, 2 * q))
    # many near-equal pairs: copy a random prefix of reg1 into reg2
    cut = rng.integers(0, q + 1, size=200000)
    for c in range(q + 1):
        m = cut == c
        kk = kw[:c]
        L[np.ix_(m, [q + w for w in kk])] = L[np.ix_(m, kk)]
    out = ar.classical_apply(C, L)

    def tup(lv):
        al, z = spec.decode(lv)
        return (al,) + z
    want = np.array([int(tup(r[:q]) > tup(r[q:2 * q])) for r in L])
    assert np.array_equal(out[:, -1], want)


# ----------------------------------------------------------------------------
# C9b: CSY initial states
# ----------------------------------------------------------------------------
def _csy_reference(m11, csy_order=True):
    """The vector of tests/test_csy_regression.py (uniform e-e state)."""
    n_sp = HM.n_single(m11)
    mi = grid.mode_index(m11)
    order = sorted(m11, key=lambda z: (z[1], z[0])) if csy_order else list(m11)
    v = np.zeros(n_sp ** 2, complex)
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            si, sj = mi[order[i]], mi[order[j]]
            v[si * n_sp + sj] += 1 / math.sqrt(2)
            v[sj * n_sp + si] -= 1 / math.sqrt(2)
    return v / np.linalg.norm(v)


@pytest.mark.parametrize("key", ["csy", "s"])
def test_C9b_csy_uniform_state(m11, key):
    """Product uniform -> phase oracle -> postselect reg1 != reg2 gives CSY's
    initial state exactly (key 'csy'); key 's' gives the t6-order variant."""
    cs = A.csy_uniform_circuit(m11, key=key, mode="composite")
    k = cs.k
    rows, amps = apply_sparse(cs.circuit, [0] * k)
    anc = [cs.anc, cs.carry] + cs.tree
    assert np.all(rows[:, anc] == 0)
    keep = rows[:, cs.flag] == 0
    p = float(np.sum(np.abs(amps[keep]) ** 2))
    assert abs(p - 10 / 11) < 1e-12
    q = cs.spec.nq
    pw = 3 ** np.arange(q - 1, -1, -1)
    phys = {int(r): s for s, r in enumerate(grid.physical_indices(m11, 2))}
    n_sp = 33
    v = np.zeros(n_sp ** 2, complex)
    for r, a in zip(rows[keep], amps[keep]):
        s1, s2 = phys[int(r[:q] @ pw)], phys[int(r[q:2 * q] @ pw)]
        v[s1 * n_sp + s2] += a
    v /= math.sqrt(p)
    ref = _csy_reference(m11, csy_order=(key == "csy"))
    assert np.allclose(v, ref, atol=1e-12)


def test_C9b_csy_basis_state_20(m11):
    """CSY basis state #20, e(1,-2) + e(2,2): one sorted product + sign step."""
    spec = A.RegSpec(2, 2)
    x, y = spec.levels(0, (1, -2)), spec.levels(0, (2, 2))
    assert A.is_promise(x, y, spec, key="csy")
    ss = A.sign_step(spec, key="csy", mode="native")
    rows, amps = apply_sparse(ss.circuit, x + y + [0, 0])
    n_sp = 33
    phys = {int(r): s for s, r in enumerate(grid.physical_indices(m11, 2))}
    pw = 3 ** np.arange(4, -1, -1)
    v = np.zeros(n_sp ** 2, complex)
    for r, a in zip(rows, amps):
        assert r[10] == 0 and r[11] == 0
        v[phys[int(r[:5] @ pw)] * n_sp + phys[int(r[5:10] @ pw)]] += a
    # CSY numbering: itertools.combinations over the two-flavor CSY list (1-indexed)
    order = HM.csy_orbital_order(m11)
    two_flavor = [s for s in order if s // 11 < 2]
    ii, jj = list(itertools.combinations(range(len(two_flavor)), 2))[19]   # 1-indexed #20
    want = np.zeros(n_sp ** 2, complex)
    a, b = two_flavor[ii], two_flavor[jj]
    want[a * n_sp + b], want[b * n_sp + a] = 1 / math.sqrt(2), -1 / math.sqrt(2)
    assert np.allclose(v, want)


# ----------------------------------------------------------------------------
# resource counts (both metrics)
# ----------------------------------------------------------------------------
def test_costs_native_and_ft():
    rows = {r["n"]: r for r in A.sign_step_costs([0, 1, 2], design="lex")}
    for n, r in rows.items():
        L = 1 + 2 * n
        assert r["native"]["native"] and r["ft"]["exact_except_prep"]
        assert r["native"]["n2"] == 27 * L + 1
        assert r["ft"]["t_count"] == 75 * L
    d = {r["n"]: r for r in A.sign_step_costs([1, 2], design="diff")}
    for n, r in d.items():
        L = 1 + 2 * n
        assert r["native"]["n2"] == 17 * L - 3
        assert r["ft"]["t_count"] == 45 * L - 24
