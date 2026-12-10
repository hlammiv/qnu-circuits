"""C3: flavor pair gate U_F = exp(-i theta Pi_sym), controlled and multiplexed
versions (qnu.flavor).  Every circuit is checked exactly against its target,
global phase included: dense up to 7 qutrits, beyond that column by column with
the sparse basis-state simulator (ancillas must return to |0>)."""
import itertools

import numpy as np
import pytest

from qnu import flavor as fl
from qnu import qutrit_sim as qs
from qnu import resources as rs
from qnu import weights
from qnu import evolution as EV
from qnu import hamiltonians as HM
from qnu.qutrit_sim import circuit_unitary

THETAS = [0.0, 0.83, np.pi / 2, np.pi, 2.4, -1.1]


def _matrix(C, k, data, inputs=None):
    """Data-register matrix of C (other wires start and must end in |0>)."""
    d = len(data)
    if inputs is None:
        inputs = list(itertools.product(range(3), repeat=d))
    cols, leak = fl.restricted_columns(C, k, data, inputs)
    M = np.zeros((3 ** d, len(inputs)), dtype=complex)
    for j, c in enumerate(cols):
        for i, a in c.items():
            M[i, j] = a
    return M, leak


def _idx(levels):
    i = 0
    for v in levels:
        i = 3 * i + int(v)
    return i


# ----------------------------------------------------------------------------
# C3.0 / C3a
# ----------------------------------------------------------------------------
def test_relmap():
    V = circuit_unitary(fl.relmap(0, 1, 2), 2)
    for x, y in itertools.product(range(3), repeat=2):
        assert V[_idx([(x + y) % 3, (x - y) % 3]), _idx([x, y])] == 1
    assert np.allclose(V @ qs.SWAP @ V.conj().T, np.kron(np.eye(3), qs.X12))


@pytest.mark.parametrize("th", THETAS)
@pytest.mark.parametrize("split", [False, True])
def test_pair_flavor_gate_exact(th, split):
    C = fl.pair_flavor_gate(th, split=split)
    assert np.allclose(circuit_unitary(C, 2), qs.exp_pi_sym(th), atol=1e-12)  # global phase too
    nt = rs.nearterm_counts(C)
    assert (nt["n2"], nt["n_sum"], nt["depth2"], nt["n1"]) == (4, 4, 4, 2 if split else 1)


@pytest.mark.parametrize("th", THETAS)
def test_g_eigen_form(th):
    G = fl.g_gate(th)
    assert np.allclose(G, qs.phase([-th, -th / 2, -th / 2]) @ qs.givens(1, 2, th))
    D = np.diag([np.exp(-1j * th), np.exp(-1j * th), 1.0])
    assert np.allclose(fl.B12 @ D @ fl.B12.conj().T, G)
    assert np.allclose(fl.B12, fl.B12.conj().T) and np.allclose(fl.B12 @ fl.B12, np.eye(3))
    assert np.allclose(fl.g_tilde(th), np.cos(th / 2) * np.eye(3) - 1j * np.sin(th / 2) * qs.X12)


def test_clifford_t_status():
    # G(theta) on the 2 pi/18 grid: Clifford only at theta = 0, pi; never another
    # Clifford+T class (non-diagonal, non-Clifford -> 'other')
    for j in range(18):
        th = 2 * np.pi * j / 18
        r = rs.classify_1q(fl.g_gate(th))
        assert (r["kind"] == "clifford") == (j in (0, 9)), j
        if j not in (0, 9):
            assert r["kind"] == "other"
    assert rs.classify_1q(fl.B12)["kind"] == "other"
    # number theory: (1 + u)/2 in Z[1/3, zeta_9] only for u = +-1
    assert [j for j in range(18) if fl.uf_exact_clifford_t(j)] == [0, 9]
    # at theta = pi the gate is -SWAP (Clifford)
    assert np.allclose(qs.exp_pi_sym(np.pi), -qs.SWAP)
    # C3a FT census: one non-exact single-qutrit gate, no T
    ft = rs.ft_counts(fl.pair_flavor_gate(0.83))
    assert (ft["t_count"], ft["n_other"], ft["n_approx"]) == (0, 1, 0)


# ----------------------------------------------------------------------------
# Turro et al. arXiv:2407.13914 Fig. 2
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("Jt", [0.3, 0.71, 1.9])
def test_turro_gate(Jt):
    T = fl.turro_target(Jt)
    assert np.allclose(T, np.exp(8j * Jt / 3) * qs.exp_pi_sym(4 * Jt))  # theta = 4 J t

    def eq_up_to_phase(A, B):
        i = np.argmax(np.abs(B))
        ph = A.flat[i] / B.flat[i]
        return abs(abs(ph) - 1) < 1e-9 and np.allclose(A, ph * B)

    ok = {(r, x): eq_up_to_phase(circuit_unitary(fl.turro_gate(Jt, reading=r, x12=x), 2), T)
          for r in ("operator", "diagram") for x in ("fixed", "printed", "label")}
    assert ok == {(r, x): (r, x) == ("operator", "fixed")
                  for r in ("operator", "diagram") for x in ("fixed", "printed", "label")}
    U = circuit_unitary(fl.turro_gate(Jt), 2)
    assert np.allclose(U, np.exp(-2j * Jt / 3) * T)  # the global phase it misses
    assert rs.nearterm_counts(fl.turro_gate(Jt))["n_sum"] == 4


# ----------------------------------------------------------------------------
# general diagonal
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_diagonal_nq(n):
    rng = np.random.default_rng(n)
    phi = rng.normal(size=(3,) * n)
    C = fl.diagonal_nq(phi, list(range(n)), n)
    assert np.allclose(circuit_unitary(C, n), np.diag(np.exp(1j * phi.ravel())))
    assert rs.nearterm_counts(C)["n2"] == (3 ** n - 3) // 2


# ----------------------------------------------------------------------------
# C3b.1 controlled
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("v", [0, 1, 2])
@pytest.mark.parametrize("method", ["direct", "phase_on_control", "anc_native", "anc_ft"])
def test_controlled_one(v, method):
    th = 0.83
    T = fl.controlled_flavor_target(th, 1, [v])
    if method == "anc_ft":
        C = fl.controlled_flavor_gate(th, [0], [v], 1, 2, 4, method=method, ancillas=[3])
        M, leak = _matrix(C, 4, [0, 1, 2])
        assert leak < 1e-24
    else:
        C = fl.controlled_flavor_gate(th, [0], [v], 1, 2, 3, method=method)
        M = circuit_unitary(C, 3)
    assert np.allclose(M, T)
    nt, ft = rs.nearterm_counts(C), rs.ft_counts(C)
    exp = {"direct": (7, 0, 4), "phase_on_control": (7, 0, 5), "anc_native": (7, 0, 4),
           "anc_ft": (16, 12, 1)}[method]
    assert (nt["n2"], ft["t_count"], ft["n_approx"]) == exp
    # the {1,2}-Hadamards (2) are the only other non-Clifford gates
    assert ft["n_other"] == 2


def _ctrl_circuit(kc, method, th=0.83, values=None):
    values = [0] * kc if values is None else values
    na = {"direct": 0, "anc_native": max(kc - 2, 0), "anc_ft": kc}[method]
    k = kc + 2 + na
    C = fl.controlled_flavor_gate(th, list(range(kc)), values, kc, kc + 1, k, method=method,
                                  ancillas=list(range(kc + 2, k)))
    return C, k, na


#: (near-term SUM count, T-count, arbitrary-angle diagonals) for k controls
def _expected(kc, method):
    if method == "direct":
        return ((3 ** (kc + 1) - 3) // 2 + 4, 0, (3 ** (kc + 1) - 1) // 2)
    if method == "anc_native":
        return (12 * kc - 8 if kc >= 2 else 7, 12 * max(kc - 2, 0), 13 if kc >= 2 else 4)
    return (12 * kc + 4, 12 * kc, 1)


@pytest.mark.parametrize("kc", [2, 3, 4])
@pytest.mark.parametrize("method", ["direct", "anc_native", "anc_ft"])
def test_controlled_k(kc, method):
    th = 1.37
    values = [(2 * i + 1) % 3 for i in range(kc)] if kc == 3 else [0] * kc
    C, k, na = _ctrl_circuit(kc, method, th, values)
    T = fl.controlled_flavor_target(th, kc, values)
    if k <= 5:
        U = circuit_unitary(C, k)
        U = U.reshape((3,) * (2 * k))
        sl = (slice(None),) * (kc + 2) + (0,) * na
        M = U[sl + sl].reshape(3 ** (kc + 2), 3 ** (kc + 2))
        leak = 0.0
    else:
        M, leak = _matrix(C, k, list(range(kc + 2)))
    assert leak < 1e-24
    assert np.allclose(M, T)
    nt, ft = rs.nearterm_counts(C), rs.ft_counts(C)
    assert (nt["n2"], ft["t_count"], ft["n_approx"]) == _expected(kc, method)
    assert nt["native"]


@pytest.mark.parametrize("method", ["anc_native", "anc_ft"])
def test_controlled_k6_sampled(method):
    """n = 3 trits per component: 6 momentum-trit controls, reference 0...0.
    14 / 12 qutrits: columns sampled (reference pattern, all one-trit deviations,
    random patterns) with every flavor input."""
    kc, th = 6, 2.2
    C, k, na = _ctrl_circuit(kc, method, th)
    rng = np.random.default_rng(6)
    pats = [(0,) * kc]
    for i in range(kc):
        for v in (1, 2):
            p = [0] * kc
            p[i] = v
            pats.append(tuple(p))
    pats += [tuple(rng.integers(0, 3, kc)) for _ in range(6)]
    UF = qs.exp_pi_sym(th)
    for p in pats:
        inputs = [p + (a, b) for a in range(3) for b in range(3)]
        cols, leak = fl.restricted_columns(C, k, list(range(kc + 2)), inputs)
        assert leak < 1e-24
        base = _idx(p) * 9
        for j, c in enumerate(cols):
            col = UF[:, j] if p == (0,) * kc else np.eye(9)[:, j]
            assert set(c) <= set(range(base, base + 9))
            got = np.array([c.get(base + i, 0) for i in range(9)])
            assert np.allclose(got, col), (p, j)
    nt, ft = rs.nearterm_counts(C), rs.ft_counts(C)
    assert (nt["n2"], ft["t_count"], ft["n_approx"]) == _expected(kc, method)


def test_controlled_k6_direct_count():
    C = fl.controlled_flavor_gate(0.5, list(range(6)), [0] * 6, 6, 7, 8, method="direct")
    assert rs.nearterm_counts(C)["n2"] == _expected(6, "direct")[0] == 1096


# ----------------------------------------------------------------------------
# C3b.2 multiplexed
# ----------------------------------------------------------------------------
def _mux(th, L, kc, method):
    data = L + kc + 2
    na = {"direct": 0, "anc_native": max(kc - 1, 0),
          "anc_ft": max(kc - 1, 0) + max(L - 1, 0) + 3}[method]
    k = data + na
    C = fl.multiplexed_flavor_gate(th, list(range(L)), L + kc, L + kc + 1, k,
                                   controls=list(range(L, L + kc)), values=[0] * kc,
                                   method=method, ancillas=list(range(data, k)))
    return C, k, data


_MUX_CASES = [(L, kc, m) for L, kc in [(1, 0), (1, 1), (2, 0), (2, 1), (1, 2)]
              for m in ("direct", "anc_native", "anc_ft")]


@pytest.mark.parametrize("L,kc,method", [
    pytest.param(*c, marks=pytest.mark.slow) if c == (2, 1, "anc_ft") else c for c in _MUX_CASES])
def test_multiplexed(L, kc, method):
    rng = np.random.default_rng(10 * L + kc)
    labs = list(itertools.product(range(3), repeat=L))
    m = min(3, len(labs))
    vals = rng.uniform(0.2, 3.0, size=m)
    th = {z: vals[int(rng.integers(m))] for z in labs}
    th[labs[0]] = vals[0]
    C, k, data = _mux(th, L, kc, method)
    M, leak = _matrix(C, k, list(range(data)))
    assert leak < 1e-24
    assert np.allclose(M, fl.multiplexed_flavor_target(th, L, kc, [0] * kc))
    ft = rs.ft_counts(C)
    if method == "anc_ft":
        assert ft["n_approx"] == len(fl._fuse(th))  # one rotation per distinct angle
        assert ft["n_zeta9"] == 0 and ft["n_other"] == 2


def test_multiplexed_m1_collapses():
    """All labels at one angle: the multiplexer is just the (controlled) gate."""
    th = {z: 0.9 for z in itertools.product(range(3), repeat=2)}
    for kc, want in ((0, 4), (1, 7)):
        C, k, data = _mux(th, 2, kc, "direct")
        assert rs.nearterm_counts(C)["n2"] == want


def test_against_pair_term_target(m11):
    """The multiplexed, reference-controlled gate reproduces the flavor sector
    of evolution.pair_term_target: on the reference state |Z, fhat_Z> (which W
    maps from |Z, 0>) the target acts as exp(-i phi_Z Pi_sym), phi_Z = 2 mu
    lambda_Z t, and as 1 on fhat_Z-orthogonal states.  Nine non-null 11-mode
    blocks on a 2-qutrit label, reference control on one qutrit."""
    P, t = HM.Params(mu=0.3), 0.77
    M = len(m11)
    n = 3 * M
    blocks = [b for b in weights.z_blocks(m11) if not b.null and b.size >= 2][:9]
    labs = list(itertools.product(range(3), repeat=2))
    th, infos = {}, {}
    for z, b in zip(labs, blocks):
        U, info = EV.pair_term_target(m11, P, t, b.Z)
        th[z] = info["phi"]
        # flavor block of U on fhat and on a vector orthogonal to fhat
        fh = info["fhat"]
        v = np.random.default_rng(1).normal(size=len(fh)) + 0j
        v -= np.vdot(fh, v) * fh
        v /= np.linalg.norm(v)
        def emb(vec, a1, a2):
            out = np.zeros(n * n, dtype=complex)
            out[(a1 * M + info["m1"]) * n + (a2 * M + info["m2"])] = vec
            return out
        Uc = U.tocsr()
        Fb = np.zeros((9, 9), dtype=complex)
        Fo = np.zeros((9, 9), dtype=complex)
        for j, (b1, b2) in enumerate(itertools.product(range(3), repeat=2)):
            cf, co = Uc @ emb(fh, b1, b2), Uc @ emb(v, b1, b2)
            for i, (a1, a2) in enumerate(itertools.product(range(3), repeat=2)):
                Fb[i, j] = np.vdot(emb(fh, a1, a2), cf)
                Fo[i, j] = np.vdot(emb(v, a1, a2), co)
        assert np.allclose(Fb, qs.exp_pi_sym(info["phi"]))
        assert np.allclose(Fo, np.eye(9))
        infos[z] = info
    C, k, data = _mux(th, 2, 1, "direct")   # wires [label(2), ref r, a, b]
    U = circuit_unitary(C, k).reshape((3,) * 10)
    for z in labs:
        on = U[z + (0,) + (slice(None),) * 2 + z + (0,) + (slice(None),) * 2].reshape(9, 9)
        off = U[z + (1,) + (slice(None),) * 2 + z + (1,) + (slice(None),) * 2].reshape(9, 9)
        assert np.allclose(on, qs.exp_pi_sym(infos[z]["phi"]))
        assert np.allclose(off, np.eye(9))
    assert np.allclose(circuit_unitary(C, k), fl.multiplexed_flavor_target(th, 2, 1, [0]))


def test_apply_sparse_matches_dense():
    rng = np.random.default_rng(5)
    C = fl.controlled_flavor_gate(0.6, [0, 1], [1, 2], 2, 3, 4, method="direct")
    U = circuit_unitary(C, 4)
    for _ in range(5):
        lv = tuple(rng.integers(0, 3, 4))
        rows, amps = fl.apply_sparse(C, lv)
        psi = np.zeros(81, dtype=complex)
        psi[[_idx(r) for r in rows]] = amps
        assert np.allclose(psi, U[:, _idx(lv)])
