"""ANU4: annihilation nu_alpha nubar_alpha -> nu_beta nubar_beta in a mixed gas, exact evolution.

Two initial states on the grid, both product Slater determinants of electron flavor:
  * ``eln``: nu_e in the modes with p_y > 0, nubar_e in their mirror images p_y < 0, so the
    electron lepton number n(nu_e) - n(nubar_e) changes sign with direction (an ELN crossing);
  * ``bip``: nu_e and nubar_e in the same modes (bipolar control).
Hamiltonian: kinetic (nu and nubar) + nu-nu + nubar-nubar + nu-nubar (CSY App. B,
:mod:`qnu.antinu`), three-flavor annihilation.  Control ``--noann``: F_nunubar -> 1/2 (the
annihilation projector dropped; forward-like flavor exchange only).
Observables against t: flavor numbers of each species (pair production n(nu_x) + n(nubar_x),
x = mu, tau), the ELN per mode, the one-body entropies.

Basis: two-species Fock states (bitmask of occupied orbitals s = alpha M + m per species), one
total-momentum sector (nu + nubar), built directly; species commute.  Matrix elements from the
first-quantized one- and two-body operators as in :mod:`qnu.nbody`:
  same species  sum_{i<j,k<l} (h2[(ij),(kl)] - h2[(ij),(lk)]) b+_i b+_j b_l b_k,
  cross         sum h_nb[(i j),(k l)] a+_i c+_j c_l a_k.

Parts (run from the qnu-circuits root):
  python3 analysis/anu4/anu4.py check                 # spectra against first quantization, 4 modes
  python3 analysis/anu4/anu4.py run G NNU NNB STATE MU [--noann] [--tmax T] [--nt K]
Writes analysis/anu4/parts/<tag>.json.
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from qnu import grid  # noqa: E402
from qnu import hamiltonians as HM  # noqa: E402
from qnu import antinu as AN  # noqa: E402

GRIDS = {"4": (2, True), "11": (3, True), "20": (4, True)}
T0 = time.time()
os.makedirs(os.path.join(HERE, "parts"), exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------ operators
def ops(modes, P, noann=False):
    h1 = HM.h_kin_1(modes, P).tocsr()
    hb1 = AN.hbar_kin_1(modes, P).tocsr()
    h2 = HM.H_nunu(modes, P).tocsc()
    hb2 = AN.H_nubarnubar(modes, P).tocsc()
    if noann:
        keep = AN.flavor_F
        AN.flavor_F = lambda nf_active=3: 0.5 * np.eye(9)
        try:
            hx = AN.H_nunubar(modes, P).tocsc()
        finally:
            AN.flavor_F = keep
    else:
        hx = AN.H_nunubar(modes, P, nf_active=3).tocsc()
    return h1, hb1, h2, hb2, hx


def _col(Hc, c):
    a, b = Hc.indptr[c], Hc.indptr[c + 1]
    return Hc.indices[a:b], Hc.data[a:b]


def _pair_table(h2c, n):
    """(k, l) with k < l -> list of (i, j, A) with i < j."""
    tab = {}
    for k in range(n):
        for l in range(k + 1, n):
            acc = {}
            for c, s in ((k * n + l, 1.0), (l * n + k, -1.0)):
                rows, vals = _col(h2c, c)
                for r, v in zip(rows, vals):
                    i, j = divmod(int(r), n)
                    if i < j:
                        acc[(i, j)] = acc.get((i, j), 0) + s * v
            lst = [(i, j, v) for (i, j), v in acc.items() if abs(v) > 1e-14]
            if lst:
                tab[(k, l)] = lst
    return tab


def _cross_table(hxc, n):
    """(k, l) (nu k, nubar l) -> list of (i, j, v)."""
    tab = {}
    for k in range(n):
        for l in range(n):
            rows, vals = _col(hxc, k * n + l)
            lst = [(int(r) // n, int(r) % n, v) for r, v in zip(rows, vals) if abs(v) > 1e-14]
            if lst:
                tab[(k, l)] = lst
    return tab


def _pc(x):
    return bin(x).count("1")


def _ann(m, k):
    if not (m >> k) & 1:
        return None, 0
    return m & ~(1 << k), (-1) ** _pc(m & ((1 << k) - 1))


def _cre(m, i):
    if (m >> i) & 1:
        return None, 0
    return m | (1 << i), (-1) ** _pc(m & ((1 << i) - 1))


def _bits(m, n):
    return [b for b in range(n) if (m >> b) & 1]


def sector(modes, n_nu, n_nb, Z):
    """Two-species Fock basis with total momentum Z (nu + nubar)."""
    M = len(modes)
    n = 3 * M
    zs = np.array([modes[s % M] for s in range(n)])
    out = []
    for occ in itertools.combinations(range(n), n_nu):
        zn = zs[list(occ)].sum(0) if n_nu else np.zeros(2, int)
        need = tuple(int(x) for x in (np.asarray(Z) - zn))
        for ob in itertools.combinations(range(n), n_nb):
            zb = zs[list(ob)].sum(0) if n_nb else np.zeros(2, int)
            if tuple(int(x) for x in zb) == need:
                out.append((sum(1 << b for b in occ), sum(1 << b for b in ob)))
    return out


def build_H(modes, P, n_nu, n_nb, basis, noann=False):
    M = len(modes)
    n = 3 * M
    h1, hb1, h2, hb2, hx = ops(modes, P, noann)
    tn, tb, tx = _pair_table(h2, n), _pair_table(hb2, n), _cross_table(hx, n)
    index = {s: r for r, s in enumerate(basis)}
    rows, cols, vals = [], [], []

    def add(r, st, v):
        c = index.get(st)
        if c is not None:
            rows.append(c); cols.append(r); vals.append(v)

    h1c, hb1c = h1.tocsc(), hb1.tocsc()
    for r, (mn, mb) in enumerate(basis):
        bn, bb = _bits(mn, n), _bits(mb, n)
        for m, bits, hc, which in ((mn, bn, h1c, 0), (mb, bb, hb1c, 1)):
            for k in bits:
                m1, s1 = _ann(m, k)
                rr, vv = _col(hc, k)
                for i, v in zip(rr, vv):
                    m2, s2 = _cre(m1, int(i))
                    if m2 is not None:
                        add(r, (m2, mb) if which == 0 else (mn, m2), s1 * s2 * v)
        for m, bits, tab, which in ((mn, bn, tn, 0), (mb, bb, tb, 1)):
            for k, l in itertools.combinations(bits, 2):
                lst = tab.get((k, l))
                if not lst:
                    continue
                m1, s1 = _ann(m, k)
                m1, s2 = _ann(m1, l)
                for i, j, v in lst:
                    m2, s3 = _cre(m1, j)
                    if m2 is None:
                        continue
                    m3, s4 = _cre(m2, i)
                    if m3 is None:
                        continue
                    add(r, (m3, mb) if which == 0 else (mn, m3), s1 * s2 * s3 * s4 * v)
        for k in bn:
            for l in bb:
                lst = tx.get((k, l))
                if not lst:
                    continue
                mn1, s1 = _ann(mn, k)
                mb1, s2 = _ann(mb, l)
                for i, j, v in lst:
                    mb2, s3 = _cre(mb1, j)
                    mn2, s4 = _cre(mn1, i)
                    if mb2 is None or mn2 is None:
                        continue
                    add(r, (mn2, mb2), s1 * s2 * s3 * s4 * v)
    D = len(basis)
    return sp.csr_matrix((np.array(vals, dtype=complex), (rows, cols)), shape=(D, D))


# ------------------------------------------------------------------ check
if len(sys.argv) > 1 and sys.argv[1] == "check":
    P = HM.Params(mu=0.3)
    modes = grid.modes(*GRIDS["4"])
    M = len(modes)
    n = 3 * M
    out = {}
    zs = [np.array(modes[s % M]) for s in range(n)]

    def allZ(nn, nb):
        out = set()
        for a in itertools.combinations(range(n), nn):
            za = sum((zs[s] for s in a), np.zeros(2, int))
            for b in itertools.combinations(range(n), nb):
                out.add(tuple(int(x) for x in za + sum((zs[s] for s in b), np.zeros(2, int))))
        return sorted(out)

    def fock_spec(nn, nb, noann=False):
        ev = []
        for Z in allZ(nn, nb):
            B = sector(modes, nn, nb, Z)
            if B:
                H = build_H(modes, P, nn, nb, B, noann).toarray()
                assert np.abs(H - H.conj().T).max() < 1e-12, "not hermitian"
                ev += list(np.linalg.eigvalsh(H))
        return np.sort(ev)

    Q = HM.antisym_isometry(n).toarray()
    h1 = HM.h_kin_1(modes, P).toarray()
    hb1 = AN.hbar_kin_1(modes, P).toarray()
    I = np.eye(n)
    ref = {
        (2, 0): Q.conj().T @ HM.H_full(modes, P).toarray() @ Q,
        (0, 2): Q.conj().T @ AN.H_two(modes, P, (0, 2)).toarray() @ Q,
        (1, 1): AN.H_one_one(modes, P).toarray(),
    }
    for sec_, Hr in ref.items():
        e1 = np.sort(np.linalg.eigvalsh(Hr))
        e2 = fock_spec(*sec_)
        out[str(sec_)] = {"dim": len(e1), "max_eig_diff": float(np.abs(e1 - e2).max()) if len(e1) == len(e2) else None}
        log("check", sec_, out[str(sec_)])
    # (2, 1): first quantized nu-antisym x nubar, against Fock
    H21 = np.kron(HM.H_full(modes, P).toarray(), I) + np.kron(np.eye(n * n), hb1)
    # nu-nubar on (0,2) and (1,2) of three registers
    Hx = AN.H_nunubar(modes, P, nf_active=3).toarray()
    T = np.zeros((n,) * 6, dtype=complex)
    X = Hx.reshape(n, n, n, n)                      # (i, j_bar, k, l_bar)
    for a in range(n):                               # nu register 1 spectator
        T[a, :, :, a, :, :] += X
    for b in range(n):                               # nu register 0 spectator
        T[:, b, :, :, b, :] += X
    H21 = H21 + T.reshape(n ** 3, n ** 3)
    Q21 = np.kron(Q, I)
    e1 = np.sort(np.linalg.eigvalsh(Q21.conj().T @ H21 @ Q21))
    e2 = fock_spec(2, 1)
    out["(2, 1)"] = {"dim": len(e1), "max_eig_diff": float(np.abs(e1 - e2).max()) if len(e1) == len(e2) else None}
    log("check", (2, 1), out["(2, 1)"])
    json.dump(out, open(os.path.join(HERE, "parts", "check.json"), "w"), indent=1)
    log("done")
    sys.exit(0)


# ------------------------------------------------------------------ run
def initial(modes, n_nu, n_nb, state):
    M = len(modes)
    up = sorted([m for m, z in enumerate(modes) if z[1] > 0], key=lambda m: (abs(np.hypot(*modes[m])), modes[m]))
    if len(up) < max(n_nu, n_nb):
        raise ValueError("not enough p_y > 0 modes")
    nu_modes = up[:n_nu]
    mirror = {m: modes.index((modes[m][0], -modes[m][1])) for m in up}
    if state == "eln":
        nb_modes = [mirror[m] for m in up[:n_nb]]
    elif state == "bip":
        nb_modes = up[:n_nb]
    else:
        raise ValueError(state)
    mn = sum(1 << (0 * M + m) for m in nu_modes)          # flavor e = 0
    mb = sum(1 << (0 * M + m) for m in nb_modes)
    Z = tuple(int(x) for x in (sum(np.array(modes[m]) for m in nu_modes) + sum(np.array(modes[m]) for m in nb_modes)))
    return (mn, mb), Z, nu_modes, nb_modes


def observables(modes, basis, psi_t):
    M = len(modes)
    n = 3 * M
    occn = np.array([[(mn >> s) & 1 for s in range(n)] for mn, _ in basis], float)
    occb = np.array([[(mb >> s) & 1 for s in range(n)] for _, mb in basis], float)
    p = np.abs(psi_t) ** 2                                  # (D, nt)
    rn, rb = occn.T @ p, occb.T @ p                         # (n, nt) orbital occupations
    fl = lambda r: r.reshape(3, M, -1)
    out = {"n_nu_flavor": fl(rn).sum(1).T.tolist(), "n_nb_flavor": fl(rb).sum(1).T.tolist(),
           "eln_mode": (fl(rn)[0] - fl(rb)[0]).T.tolist(), "n_nu_mode": fl(rn).sum(0).T.tolist(),
           "n_nb_mode": fl(rb).sum(0).T.tolist()}
    out["pair_x"] = (fl(rn)[1:].sum((0, 1)) + fl(rb)[1:].sum((0, 1))).tolist()
    return out


if len(sys.argv) > 1 and sys.argv[1] == "run":
    g, n_nu, n_nb, state, mu = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], float(sys.argv[6])
    noann = "--noann" in sys.argv
    tmax = float(sys.argv[sys.argv.index("--tmax") + 1]) if "--tmax" in sys.argv else 60.0
    nt = int(sys.argv[sys.argv.index("--nt") + 1]) if "--nt" in sys.argv else 241
    P = HM.Params(mu=mu)
    modes = [tuple(z) for z in grid.modes(*GRIDS[g])]
    s0, Z, nu_modes, nb_modes = initial(modes, n_nu, n_nb, state)
    basis = sector(modes, n_nu, n_nb, Z)
    log("sector", g, n_nu, n_nb, state, "Z", Z, "dim", len(basis))
    H = build_H(modes, P, n_nu, n_nb, basis, noann)
    log("H built nnz", H.nnz, "herm err", float(abs(H - H.conj().T).max()))
    psi0 = np.zeros(len(basis), dtype=complex)
    psi0[basis.index(s0)] = 1.0
    ts = np.linspace(0, tmax, nt)
    psi_t = spla.expm_multiply(-1j * H, psi0, start=0, stop=tmax, num=nt, endpoint=True).T
    log("evolved", psi_t.shape, "norm drift", float(abs(np.linalg.norm(psi_t, axis=0) - 1).max()))
    res = {"grid": g, "n_nu": n_nu, "n_nb": n_nb, "state": state, "mu": mu, "noann": noann, "Z": Z,
           "dim": len(basis), "nu_modes": [modes[m] for m in nu_modes], "nb_modes": [modes[m] for m in nb_modes],
           "modes": modes, "t": ts.tolist(), **observables(modes, basis, psi_t)}
    tag = f"{g}_{n_nu}{n_nb}_{state}_mu{mu}{'_noann' if noann else ''}"
    json.dump(res, open(os.path.join(HERE, "parts", f"{tag}.json"), "w"), indent=1)
    log("wrote", tag, "pair_x(t_end)", res["pair_x"][-1])
