"""L4 (exploratory): does the full non-forward Hamiltonian build more
entanglement than the forward truncation, and how fast does kinetic
(momentum) randomization happen compared with flavor equilibration?

Exact evolution only, 11-mode flux grid, dm21 = 0.3, dm31 = 1.0, PDG-like
angles (as l3e).  Hamiltonians A / B0 / B03 / F: see l4lib.py.  States: the
CHAIN Slater determinants (all e, alternating e/mu, (e+mu)/sqrt2 orbitals).

Usage (from the qnu-circuits root):
  python3 analysis/l4/l4.py check [N]          checks (forward = spin model, conservation laws,
                                               gamma vs qnu.observables, Chebyshev vs expm_multiply,
                                               mode entropy vs spin-model bipartition) -> parts/check_N<N>.json
  python3 analysis/l4/l4.py run H N mu tmax nt [every]
                                               all three states, nt+1 times in [0, tmax];
                                               mode entropy every <every>-th time -> parts/<H>_N<N>_mu<mu>.json
  python3 analysis/l4/l4.py trajcheck H N mu state
                                               stored S(t) vs fresh expm_multiply -> parts/trajcheck_*.json
  python3 analysis/l4/l4.py spin               two-beam forward spin model, half-system entropy vs N
                                               -> parts/spin.json
  python3 analysis/l4/l4.py merge              parts -> l4.json (plateaus, growth times), prints tables
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l4lib as L  # noqa: E402
from qnu import nbody as NB, observables as OB  # noqa: E402

PARTS = os.path.join(HERE, "parts")
STATES = ("ee", "emu", "coh")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _rd(x):
    """round floats to 6 significant digits (keeps parts/ small)"""
    if isinstance(x, (float, np.floating)):
        return float("%.6g" % x)
    if isinstance(x, (list, tuple)):
        return [_rd(v) for v in x]
    if isinstance(x, dict):
        return {k: _rd(v) for k, v in x.items()}
    return x


def dump(name, obj):
    os.makedirs(PARTS, exist_ok=True)
    with open(os.path.join(PARTS, name), "w") as f:
        json.dump(_rd(obj), f, separators=(",", ":"))


# ----------------------------------------------------------------------------
def check(N=4):
    out = {}
    zs, Z = L.chain_state(N)
    S = NB.sector_basis(L.MODES, N, Z)
    mu = 0.3
    prm = L.params(mu)
    H = {w: L.build_H(w, N, Z, mu, sector=S)[0] for w in ("A", "B0", "B03", "F")}
    occ = S.occ.astype(np.int64)
    # mode-occupation pattern (counts per mode) and total kinetic energy per basis state
    pat = np.zeros((S.dim, L.M), dtype=np.int64)
    for t in range(N):
        np.add.at(pat, (np.arange(S.dim), occ[:, t] % L.M), 1)
    patkey = pat @ (4 ** np.arange(L.M))
    ekin = pat @ L.EKIN
    for w, Hw in H.items():
        C = Hw.tocoo()
        out[f"{w}_max_dpattern_hop"] = float(np.abs(C.data[patkey[C.row] != patkey[C.col]]).max(initial=0))
        out[f"{w}_max_dEkin_hop"] = float(np.abs(ekin[C.row] - ekin[C.col])[np.abs(C.data) > 1e-14].max(initial=0))
        out[f"{w}_herm"] = float(abs(Hw - Hw.conj().T).max())
        out[f"{w}_nnz"] = int(Hw.nnz)
    # forward pair terms are a subset of B0 entries with identical values
    D = (H["B0"] - H["F"]).tocoo()
    mask = patkey[D.row] == patkey[D.col]
    out["B0_minus_F_on_same_pattern"] = float(np.abs(D.data[mask]).max(initial=0))
    # forward truncation == distinguishable spin model on the occupied modes
    ms = [L.ZI[z] for z in zs]
    dirs = [np.array(z) / math.hypot(*z) for z in zs]
    Hs = L.spin_H(dirs, [math.hypot(*z) for z in zs], mu, prm)
    Wm = L.spin_to_fock(S, ms)
    out["F_vs_spin_WdHW"] = float(abs(Wm.conj().T @ H["F"] @ Wm - Hs).max())
    out["F_leaves_spin_space"] = float(np.linalg.norm((H["F"] @ Wm - Wm @ (Wm.conj().T @ H["F"] @ Wm)).toarray()))
    # gamma: precomputed maps vs qnu.observables (A-evolved state at t = 1.3)
    ob = L.Obs(S)
    psi0 = L.initial_state(S, "coh")
    psi = spla.expm_multiply(-1j * 1.3 * H["A"], psi0)
    out["gamma_vs_qnu"] = float(abs(ob.gamma(psi) - OB.one_body_rdm_fock(psi, S)).max())
    # Chebyshev vs expm_multiply
    ch = L.Cheb(H["A"], 0.65)
    out["cheb_vs_expm"] = float(np.linalg.norm(ch.step(ch.step(psi0)) - psi))
    # mode entropy vs spin-model bipartition (forward, one neutrino per mode)
    phi0 = np.zeros(3 ** N, dtype=complex)
    v = np.ones(1)
    for k in range(N):
        v = np.kron(v, np.array([1, 1, 0]) / math.sqrt(2))
    phi0 = v.astype(complex)
    phi = spla.expm_multiply(-1j * 2.0 * Hs, phi0)
    f = Wm @ phi
    out["F_evol_vs_spin"] = float(np.linalg.norm(spla.expm_multiply(-1j * 2.0 * H["F"], Wm @ phi0) - f))
    rng = np.random.default_rng(0)            # a generic (entangled) spin state for the sign check
    phi = rng.normal(size=3 ** N) + 1j * rng.normal(size=3 ** N)
    phi /= np.linalg.norm(phi)
    f = Wm @ phi
    inA = [k for k, m in enumerate(ms) if m in L.PART_A]
    inB = [k for k in range(N) if k not in inA]
    T = phi.reshape((3,) * N).transpose(inA + inB).reshape(3 ** len(inA), -1)
    out["mode_entropy_vs_spin"] = abs(ob.mode_entropy(f) - L.bipartite_entropy(T.ravel(), *T.shape))
    out["mode_entropy_spin"] = L.bipartite_entropy(T.ravel(), *T.shape)
    # one-body S of initial states = log N
    out["S0"] = {k: L.one_body(ob.gamma(L.initial_state(S, k)))["S"] for k in STATES}
    out["logN"] = math.log(N)
    for k, v in out.items():
        log(k, v)
    dump(f"check_N{N}.json", out)


# ----------------------------------------------------------------------------
def run(which, N, mu, tmax, nt, every=1):
    t0 = time.time()
    zs, Z = L.chain_state(N)
    S = NB.sector_basis(L.MODES, N, Z)
    H, _ = L.build_H(which, N, Z, mu, sector=S)
    log(f"{which} N={N} mu={mu} dim={S.dim} nnz={H.nnz} build {time.time()-t0:.1f}s")
    ob = L.Obs(S)
    log(f"obs maps {time.time()-t0:.1f}s, {len(ob.blocks)} bipartition blocks")
    # two-stage time grid: fine early stage (n1 steps to t1 = 0.6/mu), then nt steps to tmax
    t1 = min(0.6 / mu, tmax / 4)
    n1 = 100
    dt1, dt = t1 / n1, (tmax - t1) / nt
    ts = np.concatenate([dt1 * np.arange(n1), t1 + dt * np.arange(nt + 1)])
    chs = {"early": L.Cheb(H, dt1), "late": L.Cheb(H, dt)}
    ch = chs["late"]
    log(f"cheb r={ch.r:.2f} c={ch.c:.2f} terms/step={chs['early'].nmv}/{ch.nmv}")
    V = np.stack([L.initial_state(S, k) for k in STATES], axis=1)
    every_at = set(range(0, n1, 2)) | set(range(n1, n1 + nt + 1, every))
    late0 = n1 + nt // 2                      # second half of the late stage
    res = {k: dict(S=[], S_K=[], S_F=[], N_alpha=[], S_shell=[], Ekin=[], shell=[], S_mode=[], t_mode=[])
           for k in STATES}
    E0 = [float(np.real(np.vdot(V[:, i], H @ V[:, i]))) for i in range(len(STATES))]
    gam_sum = {k: 0 for k in STATES}
    for it, t in enumerate(ts):
        if it:
            V = chs["early" if it <= n1 else "late"].step(V)   # step it-1 -> it
        for i, k in enumerate(STATES):
            g = ob.gamma(V[:, i])
            o = L.one_body(g)
            for key in ("S", "S_K", "S_F", "N_alpha", "S_shell", "Ekin", "shell"):
                res[k][key].append(o[key])
            if it >= late0:
                gam_sum[k] = gam_sum[k] + g
            if it in every_at:
                res[k]["S_mode"].append(ob.mode_entropy(V[:, i]))
                res[k]["t_mode"].append(float(t))
        if (it - n1) % max(1, nt // 10) == 0 and it >= n1:
            log(f"t={t:.2f} S={[round(res[k]['S'][-1], 3) for k in STATES]} "
                f"norm={np.linalg.norm(V, axis=0).round(12).tolist()} {time.time()-t0:.0f}s")
    # time-averaged rho1 over the second half (diagonal-ensemble estimate)
    for k in STATES:
        res[k]["late_avg"] = L.one_body(gam_sum[k] / (len(ts) - late0))
        res[k]["E0"] = E0[STATES.index(k)]
    # reference values: infinite-T sector, Haar-random sector states, Haar in the
    # forward-reachable (fixed mode occupation) space
    rng = np.random.default_rng(1)
    ref = dict(infT=L.infinite_T(S), logN=math.log(N), log33=math.log(33))
    pr = []
    for _ in range(2):
        r = rng.normal(size=S.dim) + 1j * rng.normal(size=S.dim)
        r /= np.linalg.norm(r)
        pr.append((L.one_body(ob.gamma(r))["S"], ob.mode_entropy(r)))
    ref["haar_sector_S"], ref["haar_sector_Smode"] = np.mean(pr, axis=0).tolist()
    if N <= 8:
        Wm = L.spin_to_fock(S, [L.ZI[z] for z in zs])
        pr = []
        for _ in range(2):
            r = rng.normal(size=3 ** N) + 1j * rng.normal(size=3 ** N)
            r = Wm @ (r / np.linalg.norm(r))
            pr.append((L.one_body(ob.gamma(r))["S"], ob.mode_entropy(r)))
        ref["haar_fwd_S"], ref["haar_fwd_Smode"] = np.mean(pr, axis=0).tolist()
    out = dict(which=which, N=N, mu=mu, Z=list(Z), modes=zs, dim=S.dim, nnz=int(H.nnz),
               dt=dt, dt_early=dt1, t_early=t1, n_early=n1, late0=late0, t=ts.tolist(), states=res, ref=ref, part_A=[L.MODES[m] for m in L.PART_A],
               cheb=dict(r=ch.r, c=ch.c, terms=[chs["early"].nmv, ch.nmv]), wall=time.time() - t0,
               params=dict(mu=mu, dm21=0.3, dm31=1.0, angles="PDG-like default", dE_tol=L.DE[which]))
    dump(f"{which}_N{N}_mu{mu}.json", out)
    log(f"done {time.time()-t0:.0f}s")


def trajcheck(which="A", N=5, mu=0.3, state="emu"):
    """Stored S(t) of parts/<which>_N<N>_mu<mu>.json vs a fresh expm_multiply
    evolution at a few times across the early/late stage boundary."""
    d = json.load(open(os.path.join(PARTS, f"{which}_N{N}_mu{mu}.json")))
    t, Sst = np.array(d["t"]), np.array(d["states"][state]["S"])
    zs, Z = L.chain_state(N)
    S = NB.sector_basis(L.MODES, N, Z)
    H, _ = L.build_H(which, N, Z, mu, sector=S)
    ob = L.Obs(S)
    p0 = L.initial_state(S, state)
    ks = [d["n_early"] - 1, d["n_early"], d["n_early"] + 1, d["n_early"] + 100, len(t) - 1]
    dev = []
    for k in ks:
        p = spla.expm_multiply(-1j * t[k] * H, p0)
        dev.append(abs(L.one_body(ob.gamma(p))["S"] - Sst[k]))
    out = dict(which=which, N=N, mu=mu, state=state, times=[float(t[k]) for k in ks], max_dev_S=max(dev))
    log(out)
    dump(f"trajcheck_{which}_N{N}_mu{mu}.json", out)


# ----------------------------------------------------------------------------
def spin():
    """Two-beam forward model (flavor qutrits, one neutrino per site, two
    directions 90 deg apart, |z| = 1 and 2; beam 1 all e, beam 2 all mu): half-system (beam vs beam and
    half of each beam) entropy vs N; coupling mu = 1/N (fixed collective scale)."""
    out = []
    prm = L.params(0.3)
    for N in range(2, 11, 2):
        h = N // 2
        dirs = [np.array([1.0, 0.0])] * h + [np.array([0.0, 1.0])] * h
        en = [1.0] * h + [2.0] * h
        mu = 1.0 / N
        Hs = L.spin_H(dirs, en, mu, prm)
        phi0 = np.zeros(3 ** N, dtype=complex)
        phi0[(3 ** h - 1) // 2] = 1.0          # beam 1 all e, beam 2 all mu
        ts = np.linspace(0, 60, 121)
        phis = spla.expm_multiply(-1j * Hs, phi0, start=0, stop=60, num=121, endpoint=True)
        Sb, Sh = [], []
        for p in phis:
            Sb.append(L.bipartite_entropy(p, 3 ** h, 3 ** h))
            T = p.reshape((3,) * N)
            a = list(range(h // 2)) + list(range(h, h + h // 2))
            b = [k for k in range(N) if k not in a]
            T = T.transpose(a + b).reshape(3 ** len(a), -1)
            Sh.append(L.bipartite_entropy(T.ravel(), *T.shape))
        out.append(dict(N=N, t=ts.tolist(), S_beam=Sb, S_halfbeam=Sh,
                        bound_beam=math.log(math.comb(h + 2, 2))))
        log(N, "max S beam|beam", max(Sb), "bound", math.log(math.comb(h + 2, 2)),
            "max S half", max(Sh), "logN", math.log(N))
    dump("spin.json", out)


# ----------------------------------------------------------------------------
def _rise(t, y, frac):
    """first time y - y0 reaches frac of (plateau - y0); plateau = mean over
    t >= tmax / 2.  None if the change is < 0.02."""
    t, y = np.asarray(t), np.asarray(y)
    y0, yp = y[0], y[t >= t[-1] / 2].mean()
    if abs(yp - y0) < 0.02:
        return None
    k = np.flatnonzero((y - y0) / (yp - y0) >= frac)
    return float(t[k[0]]) if k.size else None


def merge():
    rows = []
    for fn in sorted(glob.glob(os.path.join(PARTS, "*_N*_mu*.json"))):
        if os.path.basename(fn).startswith(("check", "trajcheck")):
            continue
        d = json.load(open(fn))
        t = np.array(d["t"])
        late = t >= t[-1] / 2
        for k, r in d["states"].items():
            S, SK, SFm = np.array(r["S"]), np.array(r["S_K"]), np.array(r["S_F"])
            SAF = S - SK
            Ne = np.array(r["N_alpha"])[:, 0] / d["N"]
            tm, Sm = np.array(r["t_mode"]), np.array(r["S_mode"])
            rows.append(dict(
                H=d["which"], N=d["N"], mu=d["mu"], state=k, dim=d["dim"], tmax=float(t[-1]),
                S0=float(S[0]), S_plateau=float(S[late].mean()), S_max=float(S.max()),
                S_late_std=float(S[late].std()),
                SK_plateau=float(SK[late].mean()), SAF_plateau=float(SAF[late].mean()),
                SF_plateau=float(SFm[late].mean()),
                Smode0=float(Sm[0]), Smode_plateau=float(Sm[tm >= t[-1] / 2].mean()),
                Smode_max=float(Sm.max()),
                Ne_plateau=float(Ne[late].mean()), Ne_std_late=float(Ne[late].std()),
                t50_S=_rise(t, S, 0.5), t50_SK=_rise(t, SK, 0.5), t50_SAF=_rise(t, SAF, 0.5),
                t50_SF=_rise(t, SFm, 0.5), t50_Ne=_rise(t, Ne, 0.5),
                t90_SK=_rise(t, SK, 0.9), t90_SF=_rise(t, SFm, 0.9), t90_S=_rise(t, S, 0.9),
                t50_Smode=_rise(tm, Sm, 0.5), t90_Smode=_rise(tm, Sm, 0.9),
                S_infT=d["ref"]["infT"]["S"], S_haar=d["ref"]["haar_sector_S"],
                Smode_haar=d["ref"]["haar_sector_Smode"],
                S_haar_fwd=d["ref"].get("haar_fwd_S"), Smode_haar_fwd=d["ref"].get("haar_fwd_Smode"),
                S_drift=float(S[late].mean() - S[(t >= t[-1] / 4) & ~late].mean()),
                Smode_drift=float(Sm[tm >= t[-1] / 2].mean() - Sm[(tm >= t[-1] / 4) & (tm < t[-1] / 2)].mean()),
                late_avg_S=r["late_avg"]["S"], dEkin=float(np.ptp(r["Ekin"])),
                wall=d["wall"]))
    json.dump(dict(rows=rows), open(os.path.join(HERE, "l4.json"), "w"), indent=1)
    keys = ["H", "N", "mu", "state", "S_plateau", "SK_plateau", "SAF_plateau", "SF_plateau",
            "Smode_plateau", "S_haar", "Smode_haar", "t50_SK", "t50_SF", "t50_Ne", "t50_Smode", "Ne_plateau"]
    print(" ".join(f"{k[:9]:>9}" for k in keys))
    for r in sorted(rows, key=lambda r: (r["mu"], r["N"], r["state"], r["H"])):
        print(" ".join(f"{r[k]:>9.3f}" if isinstance(r[k], float) else f"{str(r[k]):>9}" for k in keys))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "check":
        check(int(a[1]) if len(a) > 1 else 4)
    elif a[0] == "run":
        run(a[1], int(a[2]), float(a[3]), float(a[4]), int(a[5]), int(a[6]) if len(a) > 6 else 1)
    elif a[0] == "trajcheck":
        trajcheck(a[1], int(a[2]), float(a[3]), a[4])
    elif a[0] == "spin":
        spin()
    elif a[0] == "merge":
        merge()
