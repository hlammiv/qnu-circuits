"""C7c.4: exact (A) vs first-order (B) vs second-order H_eff, as a function of mu.

  python3 analysis/c7c/dynamics.py

Sectors (11-mode grid, Params(mu, dm21=0.3, dm31=1.0)):
  N=2, Z=(3,-1): pair energies 3.236, 3.414, 4.243, 4.472 -> 4 / 2 / 1 classes at
        dE_tol = 0 / 0.3 / 1.  States on modes (1,0), (2,-1): e e, e mu.
  N=3, Z=(4,0) (dim 243): modes (1,-1), (1,1), (2,0) as in L1f: e e e, e e mu,
        and e, mu, (e+mu)/sqrt2.
Hamiltonians: A = H_kin + H_nunu; B1 = first order (pair classes = the notes' (B));
  B2 = B1 + secular second order, free denominators; B2d = dressed denominators;
  T1 / T2 / T2d = the same with the total-energy model space (N=3 only; = pair at N=2).
  N3b: Z=(4,-1) (dim 234), modes (1,-1), (1,1), (2,-1): one of the 12 N=3
        sectors where the two model spaces differ at dE_tol = 0.3.
Windows: 'fixed' t in [0, 6]; 'scaled' mu t in [0, 3].
Metrics (max over the window and the states):
  err    ||psi_A - psi_eff||
  errP   ||P (psi_A - psi_eff)||, P = total-energy class of the initial state
  errS   ||psi_A - e^{-S} e^{-i H_eff t} e^{S} psi_0||  (SW frame of the scheme)
  dN     max_alpha |N_alpha^A - N_alpha^eff|
  dL     |L_A - L_eff|,  L = |<psi_0|psi(t)>|^2
Writes dynamics.json.
"""
import itertools
import json
import os
import sys
import time

import numpy as np
from scipy.linalg import expm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, heff2 as HE  # noqa: E402

MODES = grid.modes(3, True)
M = len(MODES)
MIDX = {z: i for i, z in enumerate(MODES)}
MUS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
DES = [0.0, 0.3, 1.0]
NT = 121
E_, MU_ = 0, 1
S2 = 2 ** -0.5

CASES = {
    "N2": dict(N=2, Z=(3, -1), states={
        "ee": [{(E_, (1, 0)): 1}, {(E_, (2, -1)): 1}],
        "emu": [{(E_, (1, 0)): 1}, {(MU_, (2, -1)): 1}]}),
    "N3": dict(N=3, Z=(4, 0), states={
        "eee": [{(E_, (1, -1)): 1}, {(E_, (1, 1)): 1}, {(E_, (2, 0)): 1}],
        "eemu": [{(E_, (1, -1)): 1}, {(E_, (1, 1)): 1}, {(MU_, (2, 0)): 1}],
        "mixed": [{(E_, (1, -1)): 1}, {(MU_, (1, 1)): 1}, {(E_, (2, 0)): S2, (MU_, (2, 0)): S2}]}),
    # a sector where the pair and total-energy model spaces differ at dE_tol = 0.3
    "N3b": dict(N=3, Z=(4, -1), states={
        "eee": [{(E_, (1, -1)): 1}, {(E_, (1, 1)): 1}, {(E_, (2, -1)): 1}],
        "eemu": [{(E_, (1, -1)): 1}, {(E_, (1, 1)): 1}, {(MU_, (2, -1)): 1}]}),
}
SERIES = dict(case="N3", dE=0.3, mu=0.02, state="eee")   # time series for the figure


def slater(S, orbs):
    """b+_{phi_1} ... b+_{phi_N}|0> with phi_j = sum amp b+_{(alpha, z)}."""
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


def flavor_counts(S):
    occ = S.occ.astype(np.int64)
    return np.stack([(occ // M == a).sum(axis=1) for a in range(3)], axis=1)   # (dim, 3)


def metrics(ex, ap, psi0, P, Nop, ex_frame=None):
    d = ex - ap
    out = dict(err=np.linalg.norm(d, axis=1).max(),
               errP=np.linalg.norm(d * P[None, :], axis=1).max(),
               dN=np.abs((np.abs(ex) ** 2 - np.abs(ap) ** 2) @ Nop).max(),
               dL=np.abs(np.abs(ex @ psi0.conj()) ** 2 - np.abs(ap @ psi0.conj()) ** 2).max())
    if ex_frame is not None:
        out["errS"] = np.linalg.norm(ex - ex_frame, axis=1).max()
    return out


def run_case(name, cfg):
    N, Z = cfg["N"], cfg["Z"]
    P1 = HM.Params(mu=1.0, dm21=0.3, dm31=1.0)
    out = {}
    for dE in DES:
        base = HE.sector_parts(MODES, P1, N, Z, dE)
        S = base.S
        Nop = flavor_counts(S)
        lab = HE.gap_labels(base.E, dE)
        psis = {k: slater(S, o) for k, o in cfg["states"].items()}
        schemes = [("B1", "pair", "free", 1), ("B2", "pair", "free", 2), ("B2d", "pair", "dressed", 2)]
        if N > 2:
            schemes += [("T1", "total", "free", 1), ("T2", "total", "free", 2),
                        ("T2d", "total", "dressed", 2)]
        res = {sch[0]: {} for sch in schemes}
        info = {}
        for mu in MUS:
            parts = HE.SectorParts(S=S, E=base.E, Hkin=base.Hkin, V=mu * base.V,
                                   Vin=mu * base.Vin, dE_tol=dE)
            exact = Evo(parts.H)
            for tag, scheme, den, order in schemes:
                try:
                    he = HE.heff_sector(MODES, None, N, Z, dE, scheme=scheme, denominators=den,
                                        parts=parts)
                except ValueError as e:
                    res[tag][str(mu)] = dict(error=str(e))
                    continue
                Heff = he.H1 if order == 1 else he.H
                approx = Evo(Heff)
                eS, emS = expm(he.S), expm(-he.S)
                info.setdefault(tag, {})[str(mu)] = {k: float(v) for k, v in he.info.items()}
                row = {}
                for win in ("fixed", "scaled"):
                    ts = np.linspace(0, 6.0 if win == "fixed" else 3.0 / mu, NT)
                    acc = {}
                    for k, psi0 in psis.items():
                        P = (lab == lab[np.argmax(np.abs(psi0))]).astype(float)
                        assert np.allclose(np.abs(psi0) * (1 - P), 0)
                        ex = exact(psi0, ts)
                        ap = approx(psi0, ts)
                        fr = (emS @ approx(eS @ psi0, ts).T).T
                        m = metrics(ex, ap, psi0, P, Nop, fr)
                        for kk, v in m.items():
                            acc[kk] = max(acc.get(kk, 0.0), float(v))
                    row[win] = acc
                res[tag][str(mu)] = row
                if (name, dE, mu) == (SERIES["case"], SERIES["dE"], SERIES["mu"]):
                    ts = np.linspace(0, 3.0 / mu, 301)
                    psi0 = psis[SERIES["state"]]
                    ser = out.setdefault("series", dict(t=ts.tolist(), **SERIES))
                    ser["A"] = (np.abs(exact(psi0, ts)) ** 2 @ Nop).T.tolist()
                    ser[tag] = (np.abs(approx(psi0, ts)) ** 2 @ Nop).T.tolist()
        out[str(dE)] = dict(res=res, info=info, dim=S.dim,
                            n_total_classes=int(lab.max() + 1))
        print(name, dE, "done", flush=True)
    return out


if __name__ == "__main__":
    t0 = time.time()
    R = {name: run_case(name, cfg) for name, cfg in CASES.items()}
    R["meta"] = dict(mus=MUS, dEs=DES, nt=NT, params=dict(dm21=0.3, dm31=1.0),
                     windows=dict(fixed="t in [0,6]", scaled="mu t in [0,3]"))
    with open(os.path.join(HERE, "dynamics.json"), "w") as fh:
        json.dump(R, fh, indent=1)
    print(f"wrote dynamics.json in {time.time() - t0:.1f}s")
