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
