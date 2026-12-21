"""C6: collective-twirl step (qnu.twirl, qnu.evolution collective functions).

Default set: twirl length and its optimality, exact reconstruction of G and of
H_nunu on the antisymmetric space ((A) on 11/28 modes, (B) dE_tol = 0 on 11),
zero leak and Trotter orders of the collective product, the basis change W,
one twirl point vs the exact group exponentials (sampled inputs), and the
full first-order step circuit on a 4-mode grid.  The slow set runs every
physical input of one point on 11 modes (N = 2: 1089; N = 3: all 1331
momentum triples) in both cost modes (analysis/c6/verify.py does the same)."""
import numpy as np
import pytest

from qnu import grid
from qnu import hamiltonians as HM
from qnu import evolution as EV
from qnu import twirl as TW
from qnu import stateprep as SP

P = HM.Params(mu=0.3)
M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]      # small zy-symmetric grid (L = 6)
_TW: dict = {}


def _tw(modes, dE=None):
    key = (tuple(map(tuple, modes)), dE)
    if key not in _TW:
        _TW[key] = TW.build_twirl(modes, dE)
    return _TW[key]


def test_twirl_length_is_lattice_optimal(m11):
    """L = 28 on 11 modes: the exhaustive label search and the smallest
    sublattice index (Hermite normal forms) agree; 27 non-null Z."""
    idx, lat = TW.min_lattice_index(m11)
    a, L = TW.find_label(m11)
    assert (idx, L) == (28, 28)
    assert _tw(m11).n_labels == 27
    with pytest.raises(RuntimeError):
        TW.find_label(m11, L=27)


def test_power_of_3_label(m11):
    """L = 81 (a power of 3) also works on 11 modes; 27 does not."""
    a, L = TW.find_label(m11, Ls=[27, 81])
    assert L == 81


@pytest.mark.parametrize("which", ["11", "28"])
def test_reconstruction_A(which, m11, m28):
    modes = m11 if which == "11" else m28
    tw = _tw(modes)
    r = TW.check_reconstruction(tw, P)
    assert r["max_err_G"] < 1e-12
    if which == "11":
        assert r["max_err_H_antisym"] < 1e-12
        assert r["max_diff_H_full"] > 1e-2       # differs off the antisymmetric space
    assert tw.n_groups == 3 * tw.L


def test_reconstruction_B0(m11):
    tw = TW.build_twirl(m11, 0.0, seed=0)
    r = TW.check_reconstruction(tw, P)
    assert r["max_err_G"] < 1e-12 and r["max_err_H_antisym"] < 1e-12
    assert tw.L >= tw.n_labels == 48


def test_gap_clustered_classes_have_no_twirl(m11):
    with pytest.raises(ValueError):
        TW.build_twirl(m11, 0.3)


def test_half_angle_basis(m11):
    """D_h (chat, shat) spans span(1, u), orthonormal and real."""
    tw = _tw(m11)
    B = np.stack([tw.Dh() * tw.chat, tw.Dh() * tw.shat], axis=1)
    assert np.allclose(B.conj().T @ B, np.eye(2), atol=1e-13)
    u = np.exp(2j * tw.half)
    for v in (np.ones(len(m11)), u):
        assert np.linalg.norm(v - B @ (B.conj().T @ v)) < 1e-12


def test_collective_leak_free_and_orders():
    """N = 3 on 4 modes: leak ~ 0 at any dt; in-space error O(dt) / O(dt^2)."""
    errs = {}
    for order in (1, 2):
        for ns in (2, 4):
            r = EV.collective_leak_error(M4, P, 3, 0.8, ns, order, twirl=_tw(M4))
            assert r["leak"] < 1e-12
            errs[(order, ns)] = r["err"]
    assert 1.8 < errs[(1, 2)] / errs[(1, 4)] < 2.2
    assert 3.6 < errs[(2, 2)] / errs[(2, 4)] < 4.4


def test_pairwise_product_leaks():
    """The pairwise product on the same space does leak (reference)."""
    terms = EV.pairwise_terms_N(M4, P, 3)
    n_sp = 12
    Q = EV.antisym_isometry_N(n_sp, 3)
    psi = Q[:, 7].toarray().ravel()
    out = EV.trotter_evolve(terms, psi, 0.8, 2, 1)
    assert np.linalg.norm(out - EV.apply_antisymmetrizer(out, n_sp, 3)) > 1e-4


def test_collective_statevector_matches_dense():
    tw = _tw(M4)
    U = EV.trotter_U_collective(M4, P, 2, 0.5, 2, 2, twirl=tw)
    rng = np.random.default_rng(0)
    v = rng.normal(size=144) + 1j * rng.normal(size=144)
    w = EV.trotter_evolve_collective(M4, P, 2, v, 0.5, 2, 2, twirl=tw)
    assert np.abs(U @ v - w).max() < 1e-12


def test_antisym_isometry_N_matches_N2():
    Q2 = EV.antisym_isometry_N(9, 2).toarray()
    Q2ref = HM.antisym_isometry(9).toarray()
    assert np.allclose(Q2, Q2ref)
    Q3 = EV.antisym_isometry_N(5, 3).toarray()
    assert np.allclose(Q3.conj().T @ Q3, np.eye(10))
    assert np.allclose(EV.apply_antisymmetrizer(Q3, 5, 3), Q3)


@pytest.mark.parametrize("mode", ["nt", "ft"])
@pytest.mark.parametrize("which", ["11", "35"])
def test_W_columns(which, mode, m11, m35):
    """W|c1> = e^{i a1} chat, W|c2> = e^{i a2} shat, ancillas clean."""
    modes = m11 if which == "11" else m35
    tw = _tw(modes)
    Wd = TW.build_W(tw, mode)
    n = grid.n_trits_needed(modes)
    nq = 2 * n
    k = nq + Wd.n_anc
    C = TW.W_circuit(Wd, list(range(nq)), list(range(nq, k)), k, mode)
    rows = np.zeros((2, k), dtype=np.int8)
    rows[0, :nq], rows[1, :nq] = Wd.c1, Wd.c2
    r, a, tg = SP.sim_sparse(C, rows, np.ones(2), np.arange(2))
    lut = {SP.z1_code(z, n): i for i, z in enumerate(modes)}
    for j, tv in enumerate((tw.chat, tw.shat)):
        got = np.zeros(len(modes), dtype=complex)
        for rr, aa in zip(r[tg == j], a[tg == j]):
            assert not rr[nq:].any() and tuple(rr[:nq]) in lut
            got[lut[tuple(rr[:nq])]] += aa
        assert np.abs(got - np.exp(1j * Wd.alpha[j]) * tv).max() < 1e-12
    assert Wd.info["reflect"]


@pytest.mark.parametrize("mode", ["nt", "ft"])
def test_point_N2_sampled(m11, mode):
    r = TW.verify_point(_tw(m11), P, 0.9, 2, mode, n_inputs=40, seed=3)
    assert r["max_err"] < 1e-12 and r["max_leak"] < 1e-14


@pytest.mark.parametrize("mode", ["nt", "ft"])
def test_point_N3_small_grid(mode):
    """N = 3, 4-mode grid, every momentum triple with random flavors."""
    r = TW.verify_point(_tw(M4), P, 0.7, 3, mode)
    assert r["n_inputs"] == 64
    assert r["max_err"] < 1e-12 and r["max_leak"] < 1e-14


def test_full_step_circuit_small_grid():
    """Whole first-order step (mass-basis kinetic diagonal, D_h frame, L = 6
    points) on N = 3 antisymmetric inputs vs the classical collective product;
    the output stays antisymmetric."""
    tw = _tw(M4)
    N, dt, n_sp = 3, 0.4, 12
    Q = EV.antisym_isometry_N(n_sp, N)
    psi = Q[:, [0, 33, 101, 219]].toarray()
    C, L, _ = TW.collective_step_circuit(tw, P, dt, N, "nt", kinetic=True, mass_basis=True)
    out, leak = TW.simulate_states(C, tw, L, psi)
    U1 = np.kron(P.U, np.eye(len(M4)))

    def conj(x, U):
        return EV._one_body(x.reshape((n_sp,) * N + (x.shape[1],)), U, N).reshape(x.shape)

    ref = conj(EV.trotter_evolve_collective(M4, P, N, conj(psi, U1), dt, 1, 1, twirl=tw,
                                            ordering="kg"),   # collective_step_circuit is kg
               U1.conj().T)
    assert np.abs(out - ref).max() < 1e-12 and leak.max() < 1e-14
    assert np.abs(out - EV.apply_antisymmetrizer(out, n_sp, N)).max() < 1e-12


def test_cost_structure(m11):
    """Per point: N x (W^dag, flags, W, T) + C(N,2) x pair diagonals, so the
    NT count is exactly a N + b C(N,2) (11 modes: a = 170, b = 9; see
    analysis/c6/RESULTS.md)."""
    tw = _tw(m11)
    s = {N: TW.count_point(tw, P, 0.37, N, "nt", with_step=False)["point"]["sum"]
         for N in (2, 3, 4)}
    assert s == {N: 170 * N + 9 * N * (N - 1) // 2 for N in (2, 3, 4)}


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["nt", "ft"])
def test_point_N2_all_inputs(m11, mode):
    r = TW.verify_point(_tw(m11), P, 2.1, 2, mode, all_inputs=True)
    assert r["n_inputs"] == 1089 and r["max_err"] < 1e-12 and r["max_leak"] < 1e-14


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["nt", "ft"])
def test_point_N3_all_momenta(m11, mode):
    r = TW.verify_point(_tw(m11), P, 0.9, 3, mode)
    assert r["n_inputs"] == 1331 and r["max_err"] < 1e-12 and r["max_leak"] < 1e-14


# ----------------------------------------------------------------------------
# C6d: product twirls Z_L1 x Z_L2 (opt-in, build_twirl(product=...))
# ----------------------------------------------------------------------------
def test_product_twirl_reconstruction(m11):
    """Z_9 x Z_9 on 11 modes (81 points): exact reconstruction of G and of
    H_nunu on A; the default twirl is unchanged."""
    tw = TW.build_twirl(m11, product=(9, 9))
    assert (tw.L, tw.L_inner, tw.L_outer, tw.n_groups) == (81, 9, 9, 243)
    r = TW.check_reconstruction(tw, P)
    assert r["max_err_G"] < 1e-12 and r["max_err_H_antisym"] < 1e-12
    d = _tw(m11)
    assert (d.L, d.L_inner, d.L_outer, d.a_out) == (28, 28, 1, None)
    assert np.allclose(d.T(5), np.exp(2j * np.pi * 5 * d.ell / 28))


def test_product_twirl_T_layers_exact(m11):
    """Every T phase of the Z_9 x Z_9 twirl is Clifford or a single T gate."""
    from qnu import resources as R
    tw = TW.build_twirl(m11, product=(9, 9))
    L = TW.make_layout(2, 2, 3)
    for C in (TW._T_layer(tw, L, -1), TW.T_layer_outer(tw, L, -1), TW.T_layer_outer(tw, L, +1)):
        kinds = {R.classify_1q(op.U)["kind"] for op in C.ops}
        assert kinds <= {"clifford", "T"}
    cyc = {R.classify_1q(op.U)["kind"] for op in TW._T_layer(_tw(m11), L, -1).ops}
    assert "approx" in cyc


@pytest.mark.parametrize("order", [1, 2])
def test_product_twirl_step_small_grid(order):
    """Z_3 x Z_3 on the 4-mode grid (9 points, all T phases Clifford): the
    first-order step circuit and the assembled circuit (orders 1, 2) equal the
    classical collective product of the same twirl; no leak."""
    from qnu import assembly as AY
    tw = TW.build_twirl(M4, product=(3, 3))
    assert tw.L == 9
    r = TW.check_reconstruction(tw, P)
    assert r["max_err_G"] < 1e-12
    N, dt, n_sp = 3, 0.3, 12
    if order == 1:
        Q = EV.antisym_isometry_N(n_sp, N)
        psi = Q[:, [0, 33, 101]].toarray()
        C, L, _ = TW.collective_step_circuit(tw, P, dt, N, "nt", kinetic=True, mass_basis=True)
        out, leak = TW.simulate_states(C, tw, L, psi)
        U1 = np.kron(P.U, np.eye(len(M4)))

        def conj(x, U):
            return EV._one_body(x.reshape((n_sp,) * N + (x.shape[1],)), U, N).reshape(x.shape)

        ref = conj(EV.trotter_evolve_collective(M4, P, N, conj(psi, U1), dt, 1, 1, twirl=tw),
                   U1.conj().T)
        assert np.abs(out - ref).max() < 1e-12 and leak.max() < 1e-14
    P3 = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
    asm = AY.build_assembly(M4, P3, N, dt, order=order, mode="nt", tw=tw)
    orbs = [(0, 1, 2), (0, 5, 10), (3, 4, 9)]
    res = AY.run_evolution(asm, 2, rows0=AY.sorted_rows(asm, orbs))
    psi0 = np.stack([AY.slater_state(o, n_sp) for o in orbs], 1)
    for j in (1, 2):
        ref = EV.trotter_evolve_collective(M4, P3, N, psi0, dt * j, j, order, twirl=tw)
        assert np.abs(res["states"][j] - ref).max() < 1e-11 and res["leak"][j].max() < 1e-13
    with pytest.raises(NotImplementedError):
        AY.build_assembly(M4, P3, N, dt, order=order, tw=tw, ordering="gk")


def test_product_twirl_point_11_sampled(m11):
    """One point of the Z_9 x Z_9 twirl on 11 modes (T_1 = inner generator)
    vs the exact group exponentials, FT gates."""
    tw = TW.build_twirl(m11, product=(9, 9))
    r = TW.verify_point(tw, P, 0.9, 2, "ft", n_inputs=30, seed=5)
    assert r["max_err"] < 1e-12 and r["max_leak"] < 1e-14
