"""L5b: qnu.noise trajectory emulator against a dense density-matrix reference."""
import itertools
import math

import numpy as np

from qnu import noise as NZ
from qnu import qutrit_sim as qs
from qnu import stateprep as SP

W = np.exp(2j * np.pi / 3)
X1 = qs.X_PLUS
Z1 = qs.Z_CLOCK


def _weyl(a, b):
    return np.linalg.matrix_power(X1, a) @ np.linalg.matrix_power(Z1, b)


def _embed(U, wires, k):
    """Dense 3^k matrix of U on wires (first wire most significant)."""
    D = 3 ** k
    out = np.zeros((D, D), dtype=complex)
    m = len(wires)
    for col in range(D):
        lv = [(col // 3 ** (k - 1 - q)) % 3 for q in range(k)]
        c = 0
        for w in wires:
            c = 3 * c + lv[w]
        for r in range(3 ** m):
            if abs(U[r, c]) < 1e-15:
                continue
            nl = list(lv)
            for j, w in enumerate(wires):
                nl[w] = (r // 3 ** (m - 1 - j)) % 3
            row = sum(l * 3 ** (k - 1 - q) for q, l in enumerate(nl))
            out[row, col] += U[r, c]
    return out


def _dm_reference(C, k, model, rho):
    """Dense density-matrix evolution with the same schedule as TrajectorySim."""
    clock = np.zeros(k)

    def damp(rho, q, tau):
        if tau <= 0:
            return rho
        g1 = -math.expm1(-tau / model.T1_10)
        g2 = -math.expm1(-tau / model.T1_21)
        K = [np.diag([1, math.sqrt(1 - g1), math.sqrt(1 - g2)]).astype(complex),
             math.sqrt(g1) * np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]], complex),
             math.sqrt(g2) * np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]], complex)]
        Ks = [_embed(Kj, (q,), k) for Kj in K]
        return sum(Kq @ rho @ Kq.conj().T for Kq in Ks)

    for op in C.ops:
        wires = tuple(op.targets)
        m = len(wires)
        virtual = m == 1 and np.allclose(op.U, np.diag(np.diag(op.U)))
        dur = 0.0 if virtual else (model.t1g if m == 1 else model.t2g)
        start = clock[list(wires)].max()
        for q in wires:
            rho = damp(rho, q, start - clock[q])
        U = _embed(op.U, wires, k)
        rho = U @ rho @ U.conj().T
        if not virtual:
            p = model.p1 if m == 1 else model.p2
            acc = (1 - p) * rho
            labs = list(itertools.product(range(3), repeat=2 * m))[1:]
            for lab in labs:
                P = np.eye(1)
                for j in range(m):
                    P = np.kron(P, _weyl(lab[j], lab[m + j]))
                E = _embed(P, wires, k)
                acc = acc + p / len(labs) * (E @ rho @ E.conj().T)
            rho = acc
        for q in wires:
            rho = damp(rho, q, dur)
            clock[q] = start + dur
    T = clock.max()
    for q in range(k):
        rho = damp(rho, q, T - clock[q])
    return rho


def test_noiseless_matches_sim_sparse():
    rng = np.random.default_rng(1)
    C = qs.Circuit(3)
    for _ in range(12):
        if rng.random() < 0.5:
            C.gate(qs.random_unitary(3, rng), [int(rng.integers(3))])
        else:
            a, b = rng.choice(3, 2, replace=False)
            C.gate(qs.SUM, [int(a), int(b)])
    row0 = np.zeros((1, 3), np.int8)
    r, a, _ = SP.sim_sparse(C, row0, np.ones(1))
    S = NZ.TrajectorySim(3, NZ.NoiseModel(), 4, row0).run(C).finish()
    for t in range(4):
        sel = S.tags == t
        d1 = {tuple(x): v for x, v in zip(r, a)}
        d2 = {tuple(x): v for x, v in zip(S.rows[sel], S.amps[sel])}
        assert set(d1) == set(d2)
        assert max(abs(d1[x] - d2[x]) for x in d1) < 1e-12


def test_trajectories_match_density_matrix():
    rng = np.random.default_rng(7)
    k = 2
    C = qs.Circuit(k)
    C.gate(qs.HADAMARD, [0]).gate(qs.SUM, [0, 1]).gate(qs.random_unitary(3, rng), [1])
    C.gate(np.diag([1, W, 1]), [0]).gate(qs.SUM, [1, 0]).gate(qs.HADAMARD, [1])
    model = NZ.NoiseModel(p1=0.05, p2=0.15, t1g=0.05, t2g=0.4, T1_10=2.0, T1_21=1.0)
    rho0 = np.zeros((9, 9), complex)
    rho0[0, 0] = 1
    ref = np.real(np.diag(_dm_reference(C, k, model, rho0)))
    S = NZ.TrajectorySim(k, model, 40000, np.zeros((1, k), np.int8),
                         rng=np.random.default_rng(3)).run(C).finish()
    rows, p, tags = S.probabilities()
    idx = rows[:, 0].astype(int) * 3 + rows[:, 1]
    est = np.bincount(idx, p, minlength=9) / S.B
    assert np.abs(est - ref).max() < 0.012, (est, ref)
    # sampled shots with readout confusion: marginal of qutrit 0
    A = np.array([[0.97, 0.03, 0.01], [0.02, 0.95, 0.06], [0.01, 0.02, 0.93]])
    S2 = NZ.TrajectorySim(k, NZ.NoiseModel(readout=tuple(map(tuple, A))), 1,
                          np.array([[2, 0]], np.int8), rng=np.random.default_rng(5))
    sh = S2.sample(60000)
    frac = np.bincount(sh[:, 0], minlength=3) / len(sh)
    assert np.abs(frac - A[:, 2]).max() < 0.006
    assert np.all(sh[:, 1] <= 2)


def test_depolarizing_and_damping_rates():
    # one 1q identity-like non-diagonal gate with p1 = 1 on |0>: P(0) = 1 - 6/8
    C = qs.Circuit(1).gate(qs.X_PLUS @ qs.X_MINUS @ qs.HADAMARD @ qs.HADAMARD.conj().T, [0])
    m = NZ.NoiseModel(p1=1.0, virtual_diag=False)
    S = NZ.TrajectorySim(1, m, 30000, np.zeros((1, 1), np.int8), rng=np.random.default_rng(0)).run(C)
    rows, p, _ = S.probabilities()
    assert abs(np.sum(p[rows[:, 0] == 0]) / S.B - 0.25) < 0.01
    # |2> idle for tau under T1_21 only
    m = NZ.NoiseModel(t2g=1.0, T1_21=2.0)
    C = qs.Circuit(3).gate(qs.SUM, [1, 2])
    S = NZ.TrajectorySim(3, m, 30000, np.array([[2, 0, 0]], np.int8),
                         rng=np.random.default_rng(2)).run(C).finish()
    rows, p, _ = S.probabilities()
    assert abs(np.sum(p[rows[:, 0] == 2]) / S.B - math.exp(-0.5)) < 0.01


def test_mitigation_helpers():
    assert abs(NZ.richardson([1, 2, 3], [3.0, 5.0, 7.0]) - 1.0) < 1e-12
    assert abs(NZ.richardson([1, 2], [0.8, 0.6]) - 1.0) < 1e-12
    d = 1 / 3
    # global depolarizing with survival f: P_noisy - d = f (P_ex - d) is undone exactly
    f, pex, pid = 0.4, 0.7, 1.0
    out = NZ.decoherence_renorm(d + f * (pex - d), d + f * (pid - d), pid, d)
    assert abs(out - pex) < 1e-12
