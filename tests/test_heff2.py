"""Second-order effective Hamiltonian (qnu.heff2, task C7c)."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.linalg import expm

from qnu import grid
from qnu import hamiltonians as HM
from qnu import heff2 as HE
from qnu import qutrit_sim as qs

M11 = grid.modes(3, True)
P = HM.Params(mu=0.01, dm21=0.3, dm31=1.0)


@pytest.mark.parametrize("dE", [0.0, 0.3])
def test_linked_cluster_n3(dE):
    """(1/2)[S, V_2] on the Fock sector = same-pair + shared-neutrino pieces."""
    d = HE.connected_parts(M11, P, 3, (4, 0), dE)
    assert np.abs(d["H2"] - d["two"] - d["three"]).max() < 1e-15
    assert np.abs(d["three"]).max() > 1e-4          # genuinely three-body
    assert np.abs(d["disc"]).max() == 0.0


@pytest.mark.parametrize("dE", [0.0, 0.3, 1.0])
def test_two_body_closed_form(dE):
    h2 = HE.two_body_fq(M11, P, dE).tocoo()
    lab = HE.pair_class_labels_fq(M11, dE)
    keep = lab[h2.row] == lab[h2.col]
    sec = sp.csr_matrix((h2.data[keep], (h2.row[keep], h2.col[keep])), shape=h2.shape)
    cf = HE.two_body_closed_form(M11, P, dE)
    assert abs(sec - cf).max() < 1e-15
    assert abs(cf).max() > 1e-4


def test_n2_pair_equals_total():
    for dE in (0.0, 0.3):
        a = HE.heff_sector(M11, P, 2, (3, -1), dE, scheme="pair")
        b = HE.heff_sector(M11, P, 2, (3, -1), dE, scheme="total")
        assert np.abs(a.H1 - b.H1).max() < 1e-15
        assert np.abs(a.H2 - b.H2).max() < 1e-15


def test_model_spaces_n3():
    """pair-kept hops are a subset of total-kept hops; equal at dE_tol = 0."""
    for dE, equal in ((0.0, True), (1.0, False)):
        parts = HE.sector_parts(M11, P, 3, (4, 0), dE)
        kp = np.abs(HE.split(parts, "pair")[0]) > 1e-14
        kt = np.abs(HE.split(parts, "total")[0]) > 1e-14
        assert np.all(kp <= kt)
        assert np.array_equal(kp, kt) == equal


def test_generators_and_mass_term():
    parts = HE.sector_parts(M11, P, 3, (4, 0), 0.3)
    _, V2 = HE.split(parts, "pair")
    H0 = np.diag(parts.E)
    S = HE.generator(V2, parts.E)
    assert np.abs(S + S.conj().T).max() < 1e-15
    assert np.abs(S @ H0 - H0 @ S + V2).max() < 1e-13
    Sd, dmin = HE.generator_dressed(V2, parts)
    assert dmin > 0.1
    assert np.abs(Sd @ parts.Hkin - parts.Hkin @ Sd + V2).max() < 1e-12
    # the mass term commutes with H_0 and never changes the momentum configuration
    Hm = parts.Hkin - H0
    assert np.abs(Hm @ H0 - H0 @ Hm).max() < 1e-12
    cfg = HE.momentum_config(parts.S)
    assert np.all(np.abs(Hm[cfg[:, None] != cfg[None, :]]) < 1e-15)


def _err(mu, which):
    p1 = HM.Params(mu=1.0, dm21=0.3, dm31=1.0)
    base = HE.sector_parts(M11, p1, 2, (3, -1), 0.3)
    parts = HE.SectorParts(S=base.S, E=base.E, Hkin=base.Hkin, V=mu * base.V,
                           Vin=mu * base.Vin, dE_tol=0.3)
    he = HE.heff_sector(M11, None, 2, (3, -1), 0.3, denominators="dressed", parts=parts)
    psi0 = np.zeros(base.S.dim, dtype=complex)
    psi0[0] = 1.0
    lab = he.labels == he.labels[0]
    t = 3.0 / mu
    ex = expm(-1j * parts.H * t) @ psi0
    H = he.H1 if which == 1 else he.H
    return np.linalg.norm(lab * (ex - expm(-1j * H * t) @ psi0))


def test_error_scaling_n2():
    """At fixed mu t, first order errs ~ mu, dressed second order ~ mu^2."""
    r1 = _err(0.002, 1) / _err(0.001, 1)
    r2 = _err(0.002, 2) / _err(0.001, 2)
    assert 1.6 < r1 < 2.4
    assert 3.2 < r2 < 4.8


def test_three_body_flavor_circuit():
    a, b, th = 0.7, -0.4, 0.9
    phis = th * HE.cyclic_phases(a, b)
    C3 = HE.CYCLE
    target = expm(-1j * th * (a * (C3 + C3.T) + b * 1j * (C3 - C3.T)))
    assert np.abs(HE.three_body_flavor_target(phis) - target).max() < 1e-13
    U = qs.circuit_unitary(HE.three_body_flavor_circuit(phis), 4).reshape(27, 3, 27, 3)
    assert np.abs(U[:, 0, :, 0] - target).max() < 1e-13
    assert np.abs(U[:, 1:, :, 0]).max() < 1e-13      # ancilla returns to |0>
    B = HE.s3_basis()
    assert np.allclose(C3, B["P01"] @ B["P12"])


# ----------------------------------------------------------------------------
# C7c.6-7: dressed classes (qnu.heff2_dressed)
# ----------------------------------------------------------------------------
from qnu import heff2_dressed as HD          # noqa: E402
from qnu import nbody as NB                  # noqa: E402
from qnu import resources as RS              # noqa: E402


def test_mass_basis_sector():
    """T unitary; H_kin diagonal (dressed energies); H_nunu basis independent."""
    ms = HD.mass_sector(M11, P, 3, (4, 0))
    T = ms.T
    assert np.abs(T.conj().T @ T - np.eye(ms.S.dim)).max() < 1e-13
    Hk = NB.sector_H(M11, P, 3, (4, 0), include_nunu=False, sector=ms.S)[0].toarray()
    assert np.abs(T.conj().T @ Hk @ T - np.diag(ms.Ed)).max() < 1e-12
    assert np.abs(T.conj().T @ ms.V @ T - ms.V).max() < 1e-12


@pytest.mark.parametrize("dE", [0.0, 0.3])
def test_free_classes_reproduce_heff2(dE):
    """classes='free' masks V exactly like nbody's dE_tol and gives heff2's
    dressed-denominator H_eff (up to the basis change)."""
    ms = HD.mass_sector(M11, P, 3, (4, 0))
    parts = HE.sector_parts(M11, P, 3, (4, 0), dE, sector=ms.S)
    lab = HD.pair_class_table(M11, P, dE, classes="free")
    assert np.abs(HD.classed_interaction(parts.V, ms.S, lab) - parts.Vin).max() < 1e-15
    old = HE.heff_sector(M11, P, 3, (4, 0), dE, denominators="dressed", parts=parts)
    new = HD.heff_dressed(ms, P.mu, dE, classes="free", lab=lab)
    assert np.abs(ms.T @ new.H @ ms.T.conj().T - old.H).max() < 1e-13


@pytest.mark.parametrize("dE", [0.0, 0.3])
def test_dressed_classes_rank_one(dE):
    """Every (Z, {i,j}, dressed class) term is rank one; min OUT denominator >= dE_tol
    (and the dE_tol = 0 near resonance 0.0014 is gone at dE_tol = 0.01)."""
    rec = HD.dressed_class_terms(M11, P, dE)
    assert all(r["rank"] == 1 and r["rank_phys"] == 1 for r in rec)
    assert any(r["schmidt"] == 2 for r in rec)          # momentum-mass entangled terms exist
    if dE > 0:
        assert HD.min_out_denominator(M11, P, dE) >= dE
    assert HD.min_out_denominator(M11, P, 0.0) < 2e-3
    assert HD.min_out_denominator(M11, P, 0.01) > 0.01


def test_dressed_generator_in_shell_span():
    """s and v_out of every dressed (Z, {i,j}) block live in the span of its
    dressed shell vectors (the W pattern of C5 with an n_shell-level inner unitary)."""
    ss = HD.shell_structure(M11, P, 0.3, classes="dressed")
    assert max(s["resid"] for s in ss) < 1e-12
    assert all(s["rank_s"] <= s["n_shells"] for s in ss)


def test_group_commutator_n2():
    """e^{dS} e^{-i d V2} e^{-dS} e^{i d V2} = exp(-i 2 d^2 H2) + O(d^3) (dressed, N=2)."""
    ms = HD.mass_sector(M11, P, 2, (3, -1))
    he = HD.heff_dressed(ms, 0.05, 0.3, params=P, modes=M11, secular="none")
    errs = []
    for d in (0.2, 0.1):
        U = HD.group_commutator(he.Sgen, he.V2, d)
        errs.append(np.linalg.norm(U - expm(-2j * d * d * he.H2), 2))
    assert 6.0 < errs[0] / errs[1] < 10.0               # ~ d^3


def test_cswap_lin_and_cycle_circuit():
    """L-frame controlled SWAP (7 SUM) and the 3-cycle circuit (38 SUM; FT: 90 T)."""
    for vals in (1, {1, 2}):
        U = qs.circuit_unitary(HD.cswap_lin(0, vals, 1, 2, 3), 3)
        V = set([vals]) if np.isscalar(vals) else vals
        for c, a, b in np.ndindex(3, 3, 3):
            out = (c, b, a) if c in V else (c, a, b)
            assert abs(U[(out[0] * 3 + out[1]) * 3 + out[2], (c * 3 + a) * 3 + b] - 1) < 1e-12
        assert RS.nearterm_counts(HD.cswap_lin(0, vals, 1, 2, 3))["n_sum"] == 7
    a, b, th = 0.7, -0.4, 0.9
    phis = th * HE.cyclic_phases(a, b)
    target = HE.three_body_flavor_target(phis)
    for ft in (False, True):
        C = HD.three_body_flavor_circuit_lin(phis, ft=ft)
        U = qs.circuit_unitary(C, 4).reshape(27, 3, 27, 3)
        assert np.abs(U[:, 0, :, 0] - target).max() < 1e-12
        assert np.abs(U[:, 1:, :, 0]).max() < 1e-12
    assert RS.nearterm_counts(HD.three_body_flavor_circuit_lin(phis), peephole=True)["n_sum"] == 38
    f = RS.ft_counts(HD.three_body_flavor_circuit_lin(phis, ft=True))
    assert f["t_count"] == 90 and f["n_approx"] == 1 and f["n_zeta9"] == 0 and f["n_other"] == 0
