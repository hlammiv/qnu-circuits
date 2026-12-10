import os
"""Check B/C (N=3): contact-form Trotter on a full periodic L x L lattice (twisted BC).

Single particle: momentum p = z + theta (z in Z_L^2, balanced), spin qubit s, flavor a.
  index = (m*2 + s)*3 + a, dim d1 = 6 L^2.
Weyl-lifted model (enlarged space):
  h1 = sum_p |p><p| (x) [ h_CSY(p) (x) |chi_p><chi_p|  +  h_minus(p) 1_fl (x) |chi_p^perp><chi_p^perp| ]
  H_I = 8 mu V sum_{i<j} delta(x_i, x_j) (x) P_S^{ij} (x) Pi_sym^{ij}      (lifted CSY pair term)
On the antisymmetric subspace P_S (x) Pi_sym -> P_S = (1 - sx sx - sy sy - sz sz)/4 (flavor blind),
so H_I = sum_{g in z,x,y} H_g, each H_g a sum over ALL pairs of commuting diagonal terms in the
basis (position, sigma_g eigenbasis).  Each factor exp(-i dt H_g) is S_3 invariant.
"""
import sys, math, itertools, time
import numpy as np
from scipy.linalg import expm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
from qnu import hamiltonians as HM

L = 3
THETA = (0.5, 0.25)          # twist: removes the zero mode
NF = 3
zs = [(zx, zy) for zx in range(-(L // 2), L // 2 + 1) for zy in range(-(L // 2), L // 2 + 1)]
ps = [(z[0] + THETA[0], z[1] + THETA[1]) for z in zs]
V = L * L
M = len(zs)
d1 = 2 * NF * M
xs = [(x, y) for x in range(L) for y in range(L)]


def chi(p):
    u = np.exp(-1j * math.atan2(p[1], p[0]))
    return np.array([u, 1.0]) / math.sqrt(2), np.array([u, -1.0]) / math.sqrt(2)


def one_body(params, hminus="weyl"):
    Mm = params.mass_matrix()
    h = np.zeros((d1, d1), complex)
    for m, p in enumerate(ps):
        e = math.hypot(*p)
        c, cp = chi(p)
        hp = e * np.eye(NF) + Mm / (2 * e)
        hm = {"weyl": -e, "plus": e, "big": 50.0}[hminus] * np.eye(NF)
        blk = np.kron(np.outer(c, c.conj()), hp) + np.kron(np.outer(cp, cp.conj()), hm)
        sl = slice(m * 2 * NF, (m + 1) * 2 * NF)
        h[sl, sl] = blk
    return h


def helicity_proj():
    P = np.zeros((d1, d1), complex)
    for m, p in enumerate(ps):
        c, _ = chi(p)
        sl = slice(m * 2 * NF, (m + 1) * 2 * NF)
        P[sl, sl] = np.kron(np.outer(c, c.conj()), np.eye(NF))
    return P


# Fourier: momentum index m -> position index x; F[x, m] = e^{i 2pi p.x/L}/sqrt V
F = np.array([[np.exp(2j * math.pi * (p[0] * x[0] + p[1] * x[1]) / L) for p in ps] for x in xs]) / math.sqrt(V)
sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1.0, -1.0]).astype(complex)
Hd = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
Ry = np.array([[1, -1j], [1, 1j]]) / math.sqrt(2)  # rows = <+y|,<-y| ... check below
# spin eigenbasis maps: R_g s.t. R_g sigma_g R_g^dag = sz
R = {"z": np.eye(2, dtype=complex)}
for g, s in (("x", sx), ("y", sy)):
    w, v = np.linalg.eigh(s)
    v = v[:, ::-1]           # +1 first
    R[g] = v.conj().T
    assert np.allclose(R[g] @ s @ R[g].conj().T, sz)
W = {g: np.kron(np.kron(F, R[g]), np.eye(NF)) for g in R}   # momentum basis -> (x, spin_g, a)
xlab = np.repeat(np.arange(V), 2 * NF)
slab = np.tile(np.repeat([1, -1], NF), V)


def apply1(U, psi, k):
    return np.moveaxis(np.tensordot(U, psi, axes=([1], [k])), 0, k)


def apply_all1(U, psi):
    for k in range(3):
        psi = apply1(U, psi, k)
    return psi


def diag_group(g, coef):
    """Diagonal (in W_g basis) of H_g = coef_g sum_{i<j} delta(x_i,x_j) * f_g(s_i,s_j)."""
    X = [xlab[:, None, None], xlab[None, :, None], xlab[None, None, :]]
    S = [slab[:, None, None], slab[None, :, None], slab[None, None, :]]
    D = np.zeros((d1,) * 3)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        eq = (X[i] == X[j])
        if g == "z":
            D = D + coef * eq * (1 - S[i] * S[j]) / 4
        else:
            D = D - coef * eq * (S[i] * S[j]) / 4
    return D


class Model:
    def __init__(self, params, hminus="weyl"):
        self.h1 = one_body(params, hminus)
        self.coef = 8 * params.mu * V
        self.D = {g: diag_group(g, self.coef) for g in "zxy"}
        self.mu = params.mu

    def H_I_apply(self, psi):
        out = np.zeros_like(psi)
        for g in "zxy":
            t = apply_all1(W[g], psi)
            out += apply_all1(W[g].conj().T, self.D[g] * t)
        return out

    def H_apply(self, psi):
        out = self.H_I_apply(psi)
        for k in range(3):
            out += apply1(self.h1, psi, k)
        return out

    def U_group(self, g, dt, psi):
        t = apply_all1(W[g], psi)
        return apply_all1(W[g].conj().T, np.exp(-1j * dt * self.D[g]) * t)


def krylov_expm(Happ, psi, t, nsub=None, m=30):
    if nsub is None:
        nsub = max(1, int(math.ceil(abs(t) / 0.05)))
    dt = t / nsub
    v = psi.copy()
    for _ in range(nsub):
        nrm = np.linalg.norm(v)
        Q = [v / nrm]; Hk = np.zeros((m + 1, m), complex)
        for j in range(m):
            w = Happ(Q[j])
            for i in range(j + 1):
                Hk[i, j] = np.vdot(Q[i], w); w = w - Hk[i, j] * Q[i]
            Hk[j + 1, j] = np.linalg.norm(w)
            if Hk[j + 1, j] < 1e-14:
                break
            Q.append(w / Hk[j + 1, j])
        k = len(Q) if len(Q) <= m else m
        E = expm(-1j * dt * Hk[:k, :k])
        v = nrm * sum(E[i, 0] * Q[i] for i in range(k))
    return v


def antisym(psi):
    out = np.zeros_like(psi)
    for perm in itertools.permutations(range(3)):
        sgn = np.linalg.det(np.eye(3)[list(perm)])
        out += sgn * np.transpose(psi, perm)
    return out / 6


def pair_h(params):
    """Lifted CSY pair op on two particles, momentum basis, d1^2 x d1^2:
    8 mu delta_mod(Z) P_S (x) Pi_sym (FULL form, valid on the whole space)."""
    sing = np.array([0, 1, -1, 0]) / math.sqrt(2)
    PS = np.outer(sing, sing)
    SW = np.zeros((9, 9))
    for a in range(3):
        for b in range(3):
            SW[b * 3 + a, a * 3 + b] = 1
    Pi = (np.eye(9) + SW) / 2
    H = np.zeros((d1 * d1,) * 2, complex)
    idx = lambda m, s, a: (m * 2 + s) * NF + a
    for m1, m2, m3 in itertools.product(range(M), repeat=3):
        z1, z2, z3 = zs[m1], zs[m2], zs[m3]
        z4 = tuple(((z1[k] + z2[k] - z3[k] + L // 2) % L) - L // 2 for k in range(2))
        m4 = zs.index(z4)
        for s1, s2, s3, s4 in itertools.product(range(2), repeat=4):
            ps_ = PS[s3 * 2 + s4, s1 * 2 + s2]
            if ps_ == 0:
                continue
            for a1, a2, a3, a4 in itertools.product(range(3), repeat=4):
                fv = Pi[a3 * 3 + a4, a1 * 3 + a2]
                if fv == 0:
                    continue
                H[idx(m3, s3, a3) * d1 + idx(m4, s4, a4), idx(m1, s1, a1) * d1 + idx(m2, s2, a2)] += 8 * params.mu * ps_ * fv
    return H


def apply_pair(U2, psi, i, j):
    k = 3 - i - j
    perm = (i, j, k)
    p = np.transpose(psi, perm).reshape(d1 * d1, d1)
    p = (U2 @ p).reshape(d1, d1, d1)
    return np.transpose(p, np.argsort(perm))


if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(1)
    params = HM.Params(mu=0.05)
    mod = Model(params, "weyl")
    Ph = helicity_proj()
    # physical random antisymmetric, helicity-locked initial state
    psi0 = rng.normal(size=(d1,) * 3) + 1j * rng.normal(size=(d1,) * 3)
    psi0 = apply_all1(Ph, psi0); psi0 = antisym(psi0); psi0 /= np.linalg.norm(psi0)
    print(f"L={L} theta={THETA} d1={d1} dim={d1**3}  |p| range {min(math.hypot(*p) for p in ps):.3f}..{max(math.hypot(*p) for p in ps):.3f}")

    # (1) flavor-blind form == full lifted form on antisymmetric states
    h2 = pair_h(params)
    full = sum(apply_pair(h2, psi0, i, j) for i, j in ((0, 1), (0, 2), (1, 2)))
    fb = mod.H_I_apply(psi0)
    print("||H_I(full P_S x Pi_sym) psi - H_I(flavor-blind 3 groups) psi|| =", np.linalg.norm(full - fb),
          " (||H_I psi|| =", np.linalg.norm(full), ")")
    rnd = rng.normal(size=(d1,) * 3) + 0j; rnd /= np.linalg.norm(rnd)
    print("same on a NON-antisymmetric random state (expected nonzero):",
          np.linalg.norm(sum(apply_pair(h2, rnd, i, j) for i, j in ((0, 1), (0, 2), (1, 2))) - mod.H_I_apply(rnd)))
    # group commutation check (one group terms commute by construction since diagonal); groups mutually:
    a = mod.U_group("z", 0.3, mod.U_group("x", 0.3, psi0)); b = mod.U_group("x", 0.3, mod.U_group("z", 0.3, psi0))
    print("[G_z, G_x] != 0 check: ||UzUx psi - UxUz psi|| =", np.linalg.norm(a - b))

    T = 0.8
    ex = krylov_expm(mod.H_apply, psi0, T)
    print(f"exact evolved to T={T}: norm {np.linalg.norm(ex):.12f}, antisym leak {np.linalg.norm(ex-antisym(ex))**2:.2e}")
    Kexp = lambda dt: expm(-1j * dt * mod.h1)
    print("\n dt    | contact 1st order: leak, err | contact Strang: leak, err | pairwise 1st: leak, err")
    for dt in (0.4, 0.2, 0.1, 0.05):
        n = int(round(T / dt)); K = Kexp(dt); K2 = Kexp(dt / 2)
        U2 = expm(-1j * dt * h2)
        a = psi0.copy(); b = psi0.copy(); c = psi0.copy()
        for _ in range(n):
            a = apply_all1(K, a)
            for g in "zxy":
                a = mod.U_group(g, dt, a)
            b = apply_all1(K2, b)
            b = mod.U_group("z", dt / 2, b); b = mod.U_group("x", dt / 2, b)
            b = mod.U_group("y", dt, b)
            b = mod.U_group("x", dt / 2, b); b = mod.U_group("z", dt / 2, b)
            b = apply_all1(K2, b)
            c = apply_all1(K, c)
            for i, j in ((0, 1), (0, 2), (1, 2)):
                c = apply_pair(U2, c, i, j)
        out = []
        for s in (a, b, c):
            out += [np.linalg.norm(s - antisym(s)) ** 2, np.linalg.norm(s - ex)]
        print(f" {dt:5.3f} | {out[0]:.1e}  {out[1]:.2e}      | {out[2]:.1e}  {out[3]:.2e}   | {out[4]:.1e}  {out[5]:.2e}")
    print(f"elapsed {time.time()-t0:.1f}s")
