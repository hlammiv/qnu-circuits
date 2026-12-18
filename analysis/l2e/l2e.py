"""L2e: when does (B) approximate (A)?  Exact sector evolution of (A) (bare
H_nunu), (B) at dE_tol = 0.3 (B03) and dE_tol = 0 (B0 = CSY H^(K)), and the
free Hamiltonian (mu = 0, the 'no interaction' reference), vs mu.

Grids: z3-flux (11 modes) and z4-flux (20 modes).  States: the l2d 'l1c' and
'mid' sets, N = 3, 4 (all e, mixed e/mu, coherent (e+mu)/sqrt2).
Params(mu, dm21=0.3, dm31=1.0), PDG-like default angles, as l2d.

Observables per time: electron fraction n_e = N_e/N, one-body entropy S,
Loschmidt echo L = |<psi0|psi(t)>|^2, and the state fidelity |<psi_A|psi_X>|^2.
Two horizons: t <= 6 (the L2 window) and mu t <= 3 (fixed interaction
phase; t up to 300 at mu = 0.01).

Usage (from the qnu-circuits root):
  python3 analysis/l2e/l2e.py run <grid> <N> <set> <mu>   -> parts/<grid>_N<N>_<set>_mu<mu>.json
  python3 analysis/l2e/l2e.py merge                        -> l2e.json, prints the table
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "l4"))
from qnu import grid, hamiltonians as HM, nbody as NB, observables as OB  # noqa: E402
from l4lib import Cheb  # noqa: E402

PARTS = os.path.join(HERE, "parts")
GRIDS = {"z3-flux": (3, True), "z4-flux": (4, True)}
R2 = 1 / math.sqrt(2)
VG = np.array([[R2, -R2, 0], [R2, R2, 0], [0, 0, 1]], dtype=complex)
SETS = {
    "l1c": {3: ([(1, -1), (1, 1), (2, 0)], {"e": (0, 0, 0), "mix": (0, 0, 1), "coh": (0, 0, 0)}),
            4: ([(1, -1), (1, 0), (1, 1), (3, 0)], {"e": (0, 0, 0, 0), "mix": (0, 1, 0, 1), "coh": (0, 0, 0, 0)})},
    "mid": {3: ([(1, 0), (2, -1), (2, 1)], {"e": (0, 0, 0), "mix": (0, 0, 1), "coh": (0, 0, 0)}),
            4: ([(1, -1), (1, 1), (2, -1), (2, 1)], {"e": (0, 0, 0, 0), "mix": (0, 1, 0, 1), "coh": (0, 0, 0, 0)})},
}
HAMS = {"A": dict(dE_tol=None), "B03": dict(dE_tol=0.3), "B0": dict(dE_tol=0.0),
        "free": dict(include_nunu=False)}
DT = 0.05


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def slater(S, M, orbitals):
    """Fock amplitudes det(phi_k(o_l)) of the Slater determinant of the
    single-particle orbitals (rows of ``orbitals``, length 3M)."""
    occ = S.occ.astype(np.int64)
    A = np.asarray(orbitals)[:, occ]
    v = np.linalg.det(np.transpose(A, (1, 0, 2)))
    return v / np.linalg.norm(v)


def init_states(S, M, zs, flv):
    zi = {z: i for i, z in enumerate(M)}
    n = 3 * len(M)
    out = {}
    for nm, fl in flv.items():
        phis = np.zeros((len(zs), n), complex)
        for k, (z, f) in enumerate(zip(zs, fl)):
            e = np.zeros(3, complex)
            e[f] = 1
            if nm == "coh":
                e = VG @ e
            phis[k, np.arange(3) * len(M) + zi[z]] = e
        out[nm] = slater(S, M, phis)
    return out


def run(g, N, sset, mu):
    t0 = time.time()
    M = [tuple(z) for z in grid.modes(*GRIDS[g])]
    zs, flv = SETS[sset][N]
    Z = tuple(np.sum(zs, axis=0).tolist())
    S = NB.sector_basis(M, N, Z)
    prm = HM.Params(mu=mu, dm21=0.3, dm31=1.0)
    psi0 = init_states(S, M, zs, flv)
    names = list(psi0)
    V0 = np.stack([psi0[k] for k in names], axis=1)
    T = max(6.0, 3.0 / mu)
    nt = int(round(T / DT))
    ts = DT * np.arange(nt + 1)
    # record every step up to t = 6, then every k-th so that ~600 late points remain
    keep = (ts <= 6 + 1e-9) | (np.arange(nt + 1) % max(1, (nt - 120) // 600) == 0)
    traj = {}
    for h, kw in HAMS.items():
        H, _ = NB.sector_H(M, prm, N, Z, sector=S, **kw)
        ch = Cheb(H, DT)
        V = V0.copy()
        st = []
        for it in range(nt + 1):
            if it:
                V = ch.step(V)
            if keep[it]:
                st.append(V.copy())
        traj[h] = np.stack(st)                       # (nkeep, dim, nstates)
        log(g, N, sset, mu, h, "dim", S.dim, "nnz", H.nnz, f"{time.time()-t0:.0f}s")
    tk = ts[keep]
    res = {}
    for i, k in enumerate(names):
        r = {}
        for h in HAMS:
            ne, Sv, ec = [], [], []
            for p in traj[h][:, :, i]:
                gm = OB.one_body_rdm_fock(p, S)
                ne.append(float(np.real(np.trace(gm[:len(M), :len(M)]))) / N)
                Sv.append(OB.entropies(gm, len(M))["S"])
                ec.append(float(abs(np.vdot(psi0[k], p)) ** 2))
            r[h] = dict(n_e=ne, S=Sv, echo=ec)
            r[h]["fid_A"] = (np.abs(np.einsum("td,td->t", traj["A"][:, :, i].conj(), traj[h][:, :, i])) ** 2).tolist()
            r[h]["norm_dev"] = float(np.abs(np.linalg.norm(traj[h][:, :, i], axis=1) - 1).max())
        res[k] = r
    out = dict(grid=g, N=N, set=sset, mu=mu, Z=list(Z), zs=zs, dim=S.dim, t=tk.tolist(),
               omega_nunu=2 * N * mu, states=res, wall=time.time() - t0)
    os.makedirs(PARTS, exist_ok=True)
    json.dump(out, open(os.path.join(PARTS, f"{g}_N{N}_{sset}_mu{mu}.json"), "w"), separators=(",", ":"))
    log("done", f"{time.time()-t0:.0f}s")


def metrics(d):
    t = np.array(d["t"])
    rows = []
    for k, r in d["states"].items():
        for hz, sel in (("t6", t <= 6 + 1e-9), ("mut3", t * d["mu"] <= 3 + 1e-9)):
            A, F = r["A"], r["free"]
            row = dict(grid=d["grid"], N=d["N"], set=d["set"], mu=d["mu"], state=k, horizon=hz,
                       dim=d["dim"], omega=d["omega_nunu"])
            for obs in ("n_e", "S", "echo"):
                a = np.array(A[obs])[sel]
                row[f"sig_{obs}"] = float(np.abs(a - np.array(F[obs])[sel]).max())
                for h in ("B03", "B0"):
                    row[f"d_{h}_{obs}"] = float(np.abs(np.array(r[h][obs])[sel] - a).max())
            for h in ("B03", "B0", "free"):
                row[f"infid_{h}"] = float(1 - np.array(r[h]["fid_A"])[sel].min())
            rows.append(row)
    return rows


def merge():
    rows = []
    for fn in sorted(glob.glob(os.path.join(PARTS, "*.json"))):
        rows += metrics(json.load(open(fn)))
    summ = []
    for hz in ("t6", "mut3"):
        for mu in sorted({r["mu"] for r in rows}):
            rs = [r for r in rows if r["mu"] == mu and r["horizon"] == hz]
            s = dict(horizon=hz, mu=mu, n=len(rs))
            for h in ("B03", "B0"):
                for obs in ("n_e", "S", "echo"):
                    v = np.array([r[f"d_{h}_{obs}"] / r[f"sig_{obs}"] for r in rs])
                    s[f"rel_{h}_{obs}"] = [float(np.median(v)), float(v.min()), float(v.max())]
                    s[f"abs_{h}_{obs}"] = float(np.median([r[f"d_{h}_{obs}"] for r in rs]))
            for h in ("B03", "B0", "free"):
                v = np.array([r[f"infid_{h}"] for r in rs])
                s[f"infid_{h}"] = [float(np.median(v)), float(v.min()), float(v.max())]
            summ.append(s)
    # two example trajectories for the figure (parts/ is not committed)
    ex = {}
    for mu in (0.02, 0.3):
        fn = os.path.join(PARTS, f"z4-flux_N4_mid_mu{mu}.json")
        if os.path.exists(fn):
            d = json.load(open(fn))
            ex[str(mu)] = dict(t=d["t"], **{h: d["states"]["mix"][h]["S"] for h in HAMS})
    json.dump(dict(rows=rows, summary=summ, example=ex), open(os.path.join(HERE, "l2e.json"), "w"), indent=1)
    for s in summ:
        print(s["horizon"], s["mu"], s["n"], " ".join(f"{k}={v[0]:.3g}" if isinstance(v, list) else "" for k, v in s.items()))
    keys = ["grid", "N", "set", "mu", "state", "horizon", "sig_n_e", "d_B03_n_e", "d_B0_n_e",
            "sig_S", "d_B03_S", "d_B0_S", "sig_echo", "d_B03_echo", "infid_B03", "infid_B0", "infid_free"]
    print(" ".join(f"{k[:9]:>9}" for k in keys))
    for r in rows:
        print(" ".join(f"{r[k]:>9.2e}" if isinstance(r[k], float) else f"{str(r[k]):>9}" for k in keys))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        run(a[1], int(a[2]), a[3], float(a[4]))
    elif a[0] == "merge":
        merge()
