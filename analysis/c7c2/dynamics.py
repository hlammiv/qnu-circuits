"""C7c.6 / C7c.8: (A) vs first- and second-order H_eff with FREE vs DRESSED pair classes.

  python3 analysis/c7c2/dynamics.py [N2] [N3] [N3b] [N4]      (no argument = all)

Everything is computed in the mass-orbital Fock basis (qnu.heff2_dressed), where
H_kin is diagonal and the pair interaction has the same matrix as in the flavor
basis.  11-mode grid, Params(mu, dm21=0.3, dm31=1.0), other angles default.

Schemes (all with H_kin-eigenvalue denominators, the C7c recommendation):
  B1f  first order, free classes (|z1|+|z2| per Z)   = the notes' (B)
  B2f  B1f + secular second order (free total classes)  = C7c "2nd dressed"
  B1d  first order, dressed classes (H_kin eigenvalues per (Z, {i,j}))
  B2d  B1d + secular second order (dressed total classes)
Metrics (max over the window and the initial flavor states):
  err   ||psi_A - psi_eff||
  errS  ||psi_A - e^{-S} e^{-i H_eff t} e^{S} psi_0||  (SW frame of the scheme)
  dN    max_alpha |N_alpha^A - N_alpha^eff|  (flavor numbers)
Windows: 'scaled' mu t in [0, 3]; 'fixed' t in [0, 6].
Writes dynamics_<case>.json (one file per case).
"""
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, heff2_dressed as HD  # noqa: E402

MODES = grid.modes(3, True)
M = len(MODES)
MIDX = {z: i for i, z in enumerate(MODES)}
PAR = HM.Params(mu=1.0, dm21=0.3, dm31=1.0)
E_, MU_ = 0, 1
S2 = 2 ** -0.5
NT = 121
MUS3 = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3]
MUS4 = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]

CASES = {
    "N2": dict(N=2, Z=(3, -1), dEs=[0.0, 0.01, 0.3, 1.0], mus=MUS3, states={
        "ee": [{(E_, (1, 0)): 1}, {(E_, (2, -1)): 1}],
        "emu": [{(E_, (1, 0)): 1}, {(MU_, (2, -1)): 1}]}),
    "N3": dict(N=3, Z=(4, 0), dEs=[0.0, 0.01, 0.3, 1.0], mus=MUS3, states={
        "eee": [{(E_, (1, -1)): 1}, {(E_, (1, 1)): 1}, {(E_, (2, 0)): 1}],
        "eemu": [{(E_, (1, -1)): 1}, {(E_, (1, 1)): 1}, {(MU_, (2, 0)): 1}],
        "mixed": [{(E_, (1, -1)): 1}, {(MU_, (1, 1)): 1}, {(E_, (2, 0)): S2, (MU_, (2, 0)): S2}]}),
    "N3b": dict(N=3, Z=(4, -1), dEs=[0.0, 0.01, 0.3], mus=MUS3, states={
        "eee": [{(E_, (1, -1)): 1}, {(E_, (1, 1)): 1}, {(E_, (2, -1)): 1}],
        "eemu": [{(E_, (1, -1)): 1}, {(E_, (1, 1)): 1}, {(MU_, (2, -1)): 1}]}),
    "N4": dict(N=4, Z=(6, 0), dEs=[0.3], mus=MUS4, states={
        "eeee": [{(E_, (1, -1)): 1}, {(E_, (1, 0)): 1}, {(E_, (1, 1)): 1}, {(E_, (3, 0)): 1}],
        "eeemu": [{(E_, (1, -1)): 1}, {(E_, (1, 0)): 1}, {(E_, (1, 1)): 1}, {(MU_, (3, 0)): 1}],
        "emuemu": [{(E_, (1, -1)): 1}, {(MU_, (1, 0)): 1}, {(E_, (1, 1)): 1}, {(MU_, (3, 0)): 1}]}),
}
SCHEMES = [("B1f", "free", 1), ("B2f", "free", 2), ("B1d", "dressed", 1), ("B2d", "dressed", 2)]


def slater(S, orbs):
    """b+_{phi_1} ... b+_{phi_N}|0> (flavor basis) with phi_j = sum amp b+_{(alpha, z)}."""
    psi = np.zeros(S.dim, dtype=complex)
    for choice in itertools.product(*[list(o.items()) for o in orbs]):
        s = [a * M + MIDX[z] for (a, z), _ in choice]
        if len(set(s)) < len(s):
            continue
        amp = np.prod([c for _, c in choice])
        perm = np.argsort(s)
        inv = sum(1 for i in range(len(s)) for j in range(i + 1, len(s)) if perm[i] > perm[j])
        psi[S.index(sorted(s))] += (-1) ** inv * amp
    return psi / np.linalg.norm(psi)


class Evo:
    def __init__(self, H):
        self.w, self.V = np.linalg.eigh(0.5 * (H + H.conj().T))

    def __call__(self, psi, ts):
        c = self.V.conj().T @ psi
        return (self.V @ (np.exp(-1j * np.outer(self.w, ts)) * c[:, None])).T   # (nt, dim)


def expS(Sg):
    """(e^{S}, e^{-S}) for anti-Hermitian S."""
    w, v = np.linalg.eigh(0.5j * (Sg - Sg.conj().T))      # i S Hermitian
    e = np.exp(-1j * w)
    return (v * e) @ v.conj().T, (v * e.conj()) @ v.conj().T


def run_case(name, cfg):
    N, Z = cfg["N"], cfg["Z"]
    t0 = time.time()
    ms = HD.mass_sector(MODES, PAR, N, Z)
    S, T = ms.S, ms.T
    occ = S.occ.astype(np.int64)
    Nop = np.stack([(occ // M == a).sum(axis=1) for a in range(3)], axis=1)   # flavor basis
    psis = {k: T.conj().T @ slater(S, o) for k, o in cfg["states"].items()}  # mass basis
    out = dict(N=N, Z=Z, dim=S.dim, dEs=cfg["dEs"], mus=cfg["mus"], res={}, info={})
    labs = {(dE, cl): HD.pair_class_table(MODES, PAR, dE, classes=cl)
            for dE in cfg["dEs"] for cl in ("free", "dressed")}
    for mu in cfg["mus"]:
        exact = Evo(np.diag(ms.Ed) + mu * ms.V)
        ex_cache = {}
        for dE in cfg["dEs"]:
            for tag, cl, order in SCHEMES:
                key = f"{tag}|{dE}"
                try:
                    he = HD.heff_dressed(ms, mu, dE, classes=cl, lab=labs[(dE, cl)])
                except ValueError as e:
                    out["res"].setdefault(key, {})[str(mu)] = dict(error=str(e))
                    continue
                out["info"].setdefault(key, {})[str(mu)] = he.info
                approx = Evo(he.H1 if order == 1 else he.H)
                eS, emS = expS(he.Sgen)
                row = {}
                for win in ("scaled", "fixed"):
                    ts = np.linspace(0, 3.0 / mu if win == "scaled" else 6.0, NT)
                    acc = {}
                    for k, psi0 in psis.items():
                        if (win, k) not in ex_cache:
                            ex_cache[(win, k)] = exact(psi0, ts)
                        ex = ex_cache[(win, k)]
                        ap = approx(psi0, ts)
                        fr = (emS @ approx(eS @ psi0, ts).T).T
                        pe = np.abs(ex @ T.T) ** 2          # flavor-basis probabilities
                        pa = np.abs(ap @ T.T) ** 2
                        m = dict(err=np.linalg.norm(ex - ap, axis=1).max(),
                                 errS=np.linalg.norm(ex - fr, axis=1).max(),
                                 dN=np.abs((pe - pa) @ Nop).max())
                        for kk, v in m.items():
                            acc[kk] = max(acc.get(kk, 0.0), float(v))
                    row[win] = acc
                out["res"].setdefault(key, {})[str(mu)] = row
        print(name, "mu", mu, f"{time.time() - t0:.0f}s", flush=True)
    return out


def slopes(res, mus, metric="errS", win="scaled", lo=0.001, hi=0.01):
    xs, ys = [], []
    for mu in mus:
        r = res.get(str(mu), {})
        if lo <= mu <= hi and win in r and r[win][metric] > 0:
            xs.append(np.log(mu)); ys.append(np.log(r[win][metric]))
    return float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 else None


if __name__ == "__main__":
    names = sys.argv[1:] or list(CASES)
    for name in names:
        R = run_case(name, CASES[name])
        R["slopes"] = {key: {m: slopes(v, R["mus"], m) for m in ("errS", "err", "dN")}
                       for key, v in R["res"].items()}
        with open(os.path.join(HERE, f"dynamics_{name}.json"), "w") as fh:
            json.dump(R, fh, indent=1)
        print("wrote", name, flush=True)
