"""L4x: production runs for the L4 entanglement study (L4a-L4d of the notes).

  L4a  cut dependence: every run evaluates the mode-bipartition entropy for
       several balanced cuts (l4xlib.cuts_of); --save writes state vectors and
       the `cuts` section scans random balanced cuts on them.
  L4b  long runs (t to 1000, log-spaced output) and an energy-shell reference
       (--shell: Gaussian-filtered random states at the state's energy, width
       sigma_E of the initial state and a narrow width 0.1).
  L4c  20-mode flux grid (g20), and the e/mu/tau chain state ('emt').
  L4d  random mixed-flavor Slater states (kind rand:<seed>:<sector>), and
       multi-angle forward spin models (`spin`).

Usage (from the qnu-circuits root):
  python3 analysis/l4x/l4x.py run <grid> <H> <N> <mu> <tmax> <kind> [--save] [--shell] [--tag=x]
        grid g11 | g20; H A | B03 | B0 | F; kind chain (ee, emu, coh, emt) or
        chain:ee,emu (a subset), or
        rand:<seed>:<k> (k-th sector of the random set for this N)
        -> parts/<grid>_<H>_N<N>_mu<mu>_t<tmax>_<kind>.json
  python3 analysis/l4x/l4x.py cuts <grid> <H> <N> <mu> <tmax> <kind> [n_random]
        saved states -> parts/cuts_<...>.json
  python3 analysis/l4x/l4x.py spin            -> parts/spin_multi.json
  python3 analysis/l4x/l4x.py spinlong        -> parts/spin_long.json (jittered two beams to t = 2000)
  python3 analysis/l4x/l4x.py merge           -> l4x.json, prints tables

State vectors (--save) go to $L4X_STATES (default analysis/l4x/states/, git-ignored).
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l4xlib as X  # noqa: E402
from l4xlib import L4, NB  # noqa: E402

PARTS = os.path.join(HERE, "parts")
STATES_DIR = os.environ.get("L4X_STATES", os.path.join(HERE, "states"))
CHAIN_KINDS = ("ee", "emu", "coh", "emt")
N_RAND, N_SECT = 12, 3


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _rd(x):
    if isinstance(x, (float, np.floating)):
        return float("%.6g" % x)
    if isinstance(x, (list, tuple)):
        return [_rd(v) for v in x]
    if isinstance(x, dict):
        return {k: _rd(v) for k, v in x.items()}
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def dump(name, obj):
    os.makedirs(PARTS, exist_ok=True)
    with open(os.path.join(PARTS, name), "w") as f:
        json.dump(_rd(obj), f, separators=(",", ":"))


def tag_of(g, H, N, mu, tmax, kind):
    return f"{g}_{H}_N{N}_mu{mu}_t{int(tmax)}_" + kind.replace(':', '-').replace(',', '-')


def setup_states(g, N, kind):
    """-> modes, Z, list of (name, zs, flvecs)"""
    modes = X.modes_of(g)
    if kind.startswith("chain"):
        ks = kind.split(":")[1].split(",") if ":" in kind else CHAIN_KINDS
        zs = X.CHAIN[:N]
        Z = tuple(int(x) for x in np.sum(zs, axis=0))
        return modes, Z, [(k, zs, X.chain_flavors(k, N)) for k in ks]
    _, seed, k = kind.split(":")
    specs = X.random_slater_specs(modes, N, N_RAND, int(seed), N_SECT)
    Z, sts = specs[int(k)]
    return modes, Z, [(f"r{int(k)}_{i}", zs, fl) for i, (zs, fl) in enumerate(sts)]


def build_H(which, modes, N, Z, mu, S):
    prm = L4.params(mu)
    if which == "F":
        with L4.forward_only():
            return NB.sector_H(modes, prm, N, Z, sector=S, max_bytes=16 * 2**30)[0]
    return NB.sector_H(modes, prm, N, Z, dE_tol=X.DE[which], sector=S, max_bytes=16 * 2**30)[0]


def time_grid(mu, tmax):
    """early: 100 steps to t1 = 0.6/mu; late: Chebyshev steps of 0.5 to t = 20,
    2 to t = 100 and 5 beyond (fewer, longer steps cost fewer matvecs).
    Returns times, step sizes, n_early, t1, one-body and mode-entropy record sets."""
    t1 = min(0.6 / mu, tmax / 4)
    n1 = 100
    ts = list(t1 / n1 * np.arange(n1 + 1))
    for t_end, h in ((20.0, 0.5), (100.0, 2.0), (tmax, 5.0)):
        while ts[-1] < min(t_end, tmax) - 1e-9:
            ts.append(min(ts[-1] + h, min(t_end, tmax)))
    ts = np.array(ts)
    dts = np.round(np.diff(ts), 9)
    rec1 = set(range(0, n1, 2)) | set(range(n1, len(ts)))
    recm = set(range(0, n1, 4)) | set(range(n1, len(ts)))
    return ts, dts, n1, t1, rec1, recm


def run(g, which, N, mu, tmax, kind, save=False, shell=False):
    t0 = time.time()
    modes, Z, sts = setup_states(g, N, kind)
    S = NB.sector_basis(modes, N, Z)
    H = build_H(which, modes, N, Z, mu, S)
    log(f"{g} {which} N={N} mu={mu} Z={Z} dim={S.dim} nnz={H.nnz} build {time.time()-t0:.0f}s")
    cuts = X.cuts_of(g)
    ob = X.Obs(S, cuts)
    log(f"obs maps {time.time()-t0:.0f}s")
    ts, dts, n1, t1, rec1, recm = time_grid(mu, tmax)
    chs, bounds = X.make_chebs(H, sorted(set(dts)))
    ch0 = chs[max(chs)]
    log(f"cheb r={ch0.r:.2f} terms/step {[(h, c.nmv) for h, c in chs.items()]}; {len(ts)} steps")
    V = np.stack([X.slater(S, X.orbitals(modes, zs, fl)) for _, zs, fl in sts], axis=1)
    V0 = V.copy()
    names = [s[0] for s in sts]
    HV = H @ V
    E0 = np.real(np.einsum("ds,ds->s", V.conj(), HV))
    sigE = np.sqrt(np.maximum(np.real(np.einsum("ds,ds->s", HV.conj(), HV)) - E0 ** 2, 0))
    res = {k: dict(t=[], S=[], S_K=[], S_F=[], N_alpha=[], Ekin=[], t_mode=[],
                   S_mode={c: [] for c in cuts}) for k in names}
    save_t = sorted({min(10.0, tmax), min(100.0, tmax), min(200.0, tmax), tmax})
    save_at = {int(np.argmin(np.abs(ts - s))) for s in save_t}
    if save:
        sdir = os.path.join(STATES_DIR, tag_of(g, which, N, mu, tmax, kind))
        os.makedirs(sdir, exist_ok=True)
    for it, t in enumerate(ts):
        if it:
            V = chs[dts[it - 1]].step(V)
        if it in rec1:
            for i, k in enumerate(names):
                o = X.one_body(ob.gamma(V[:, i]), modes)
                res[k]["t"].append(float(t))
                for key in ("S", "S_K", "S_F", "N_alpha", "Ekin"):
                    res[k][key].append(o[key])
        if it in recm:
            for i, k in enumerate(names):
                res[k]["t_mode"].append(float(t))
                for c, v in ob.all_cuts(V[:, i]).items():
                    res[k]["S_mode"][c].append(v)
        if save and it in save_at:
            np.save(os.path.join(sdir, f"t{t:.1f}.npy"), V)
        if it >= n1 and (it - n1) % max(1, (len(ts) - n1) // 12) == 0:
            log(f"t={t:.1f} S={[round(res[k]['S'][-1], 3) for k in names]} "
                f"norm-1={np.abs(np.linalg.norm(V, axis=0) - 1).max():.1e} {time.time()-t0:.0f}s")
    norm_dev = float(np.abs(np.linalg.norm(V, axis=0) - 1).max())
    # references
    rng = np.random.default_rng(7)
    ref = dict(logN=math.log(N), log3M=math.log(3 * len(modes)))
    pr = []
    for _ in range(2):
        r = rng.normal(size=S.dim) + 1j * rng.normal(size=S.dim)
        r /= np.linalg.norm(r)
        o = X.one_body(ob.gamma(r), modes)
        pr.append(dict(S=o["S"], S_K=o["S_K"], **{f"mode_{c}": v for c, v in ob.all_cuts(r).items()}))
    ref["haar_sector"] = {k: float(np.mean([p[k] for p in pr])) for k in pr[0]}
    for i, (k, zs, fl) in enumerate(sts):
        W = X.fwd_isometry(S, modes, zs)
        pr = []
        for _ in range(2):
            r = rng.normal(size=3 ** N) + 1j * rng.normal(size=3 ** N)
            r = W @ (r / np.linalg.norm(r))
            o = X.one_body(ob.gamma(r), modes)
            pr.append(dict(S=o["S"], **{f"mode_{c}": v for c, v in ob.all_cuts(r).items()}))
        res[k]["haar_fwd"] = {kk: float(np.mean([p[kk] for p in pr])) for kk in pr[0]}
        res[k]["E0"], res[k]["sigE"] = float(E0[i]), float(sigE[i])
        res[k]["zs"], res[k]["flv"] = zs, [[complex(x).real for x in f] + [complex(x).imag for x in f] for f in fl]
        res[k]["mode_split"] = {c: sum(z in v for z in zs) for c, v in cuts.items()}
    if shell:
        for i, (k, zs, fl) in enumerate(sts):
            W = X.fwd_isometry(S, modes, zs) if which == "F" else None
            sh = {}
            for lab, sig in (("sigE", float(sigE[i])), ("narrow", 0.1)):
                R = rng.normal(size=(S.dim if W is None else 3 ** N, 2)) + 1j * rng.normal(size=(S.dim if W is None else 3 ** N, 2))
                if W is not None:
                    R = W @ R
                Fv, deg = X.gauss_filter(H, R, float(E0[i]), sig, bounds)
                pr = []
                for j in range(Fv.shape[1]):
                    v = Fv[:, j]
                    o = X.one_body(ob.gamma(v), modes)
                    Ev = float(np.real(np.vdot(v, H @ v)))
                    pr.append(dict(S=o["S"], S_K=o["S_K"], S_F=o["S_F"], E=Ev,
                                   **{f"mode_{c}": x for c, x in ob.all_cuts(v).items()}))
                sh[lab] = {kk: float(np.mean([p[kk] for p in pr])) for kk in pr[0]}
                sh[lab]["sigma"], sh[lab]["deg"] = sig, deg
            res[k]["shell"] = sh
            log(f"shell {k}: {sh}")
        ref["bounds"] = list(map(float, bounds))
    out = dict(grid=g, which=which, N=N, mu=mu, tmax=tmax, kind=kind, Z=list(Z), dim=S.dim, nnz=int(H.nnz),
               t_early=t1, states=res, ref=ref, norm_dev=norm_dev, cuts={c: v for c, v in cuts.items()},
               cheb=dict(r=ch0.r, terms={str(h): c.nmv for h, c in chs.items()}), wall=time.time() - t0)
    dump(tag_of(g, which, N, mu, tmax, kind) + ".json", out)
    log(f"done {time.time()-t0:.0f}s")


def random_cuts(g, n, seed=3):
    modes = X.modes_of(g)
    rng = np.random.default_rng(seed)
    h = len(modes) // 2
    out, seen = {}, set()
    while len(out) < n:
        A = tuple(sorted(rng.choice(len(modes), size=h, replace=False)))
        Bc = tuple(sorted(set(range(len(modes))) - set(A)))
        if A in seen or Bc in seen:
            continue
        seen.add(A)
        out[f"rand{len(out)}"] = [modes[i] for i in A]
    return out


def cuts(g, which, N, mu, tmax, kind, n_random=20):
    """Saved states -> mode entropy for the named cuts and n_random random
    balanced cuts (L4a)."""
    modes, Z, sts = setup_states(g, N, kind)
    S = NB.sector_basis(modes, N, Z)
    cs = dict(X.cuts_of(g), **random_cuts(g, n_random))
    ob = X.Obs(S, cs)
    sdir = os.path.join(STATES_DIR, tag_of(g, which, N, mu, tmax, kind))
    rng = np.random.default_rng(11)
    r = rng.normal(size=S.dim) + 1j * rng.normal(size=S.dim)
    r /= np.linalg.norm(r)
    out = dict(grid=g, which=which, N=N, mu=mu, kind=kind, cuts=cs, haar=ob.all_cuts(r), times={})
    W = X.fwd_isometry(S, modes, sts[0][1])
    rf = rng.normal(size=3 ** N) + 1j * rng.normal(size=3 ** N)
    out["haar_fwd"] = ob.all_cuts(W @ (rf / np.linalg.norm(rf)))
    out["split"] = {c: sum(z in v for z in sts[0][1]) for c, v in cs.items()}
    for fn in sorted(glob.glob(os.path.join(sdir, "t*.npy"))):
        V = np.load(fn)
        t = os.path.basename(fn)[1:-4]
        out["times"][t] = {s[0]: ob.all_cuts(V[:, i]) for i, s in enumerate(sts)}
        log(fn, {k: round(np.mean(list(v.values())), 3) for k, v in out["times"][t].items()})
    dump("cuts_" + tag_of(g, which, N, mu, tmax, kind) + ".json", out)


# ----------------------------------------------------------------------------
def spin():
    """Forward spin models, flavor qutrits, one neutrino per direction, coupling
    mu = 1/N, energies 1 and 2 alternating between the two halves; half 1
    starts all e, half 2 all mu.  Bipartition: half 1 | half 2.
      beams-b : the N neutrinos split into b beams (b = 2 is the two-beam model;
                b = N is fully multi-angle), directions evenly spread over
                [0, pi/2] ... the halves are interleaved over beams
      spread-d: two beams 90 deg apart, each neutrino's direction jittered
                uniformly by +- d (rad), d = 0 two-beam
    Also the chain-mode geometry (directions and |z| of CHAIN[:N]) = the grid
    forward model (F) as a spin model."""
    prm = L4.params(0.3)
    out = []
    ts = np.linspace(0, 200, 401)
    for N in range(2, 11, 2):
        h = N // 2
        mu = 1.0 / N
        phi0 = np.zeros(3 ** N, dtype=complex)
        phi0[(3 ** h - 1) // 2] = 1.0     # first h sites e (0), last h sites mu (1)
        en = [1.0] * h + [2.0] * h
        models = {}
        for b in sorted({2, 3, 4, N} if N >= 4 else {2}):
            ang = np.linspace(0, np.pi / 2, b)
            # half 1 (sites 0..h-1) and half 2 interleaved over beams
            th = [ang[(2 * i) % b] if b > 2 else 0.0 for i in range(h)] + \
                 [ang[(2 * i + 1) % b] if b > 2 else np.pi / 2 for i in range(h)]
            models[f"beams{b}"] = th
        rng = np.random.default_rng(5)
        jit = rng.uniform(-1, 1, N)
        for d in (0.05, 0.2, 0.5):
            models[f"spread{d}"] = [0.0 + d * jit[i] for i in range(h)] + [np.pi / 2 + d * jit[i] for i in range(h, N)]
        for name, th in models.items():
            dirs = [np.array([math.cos(a), math.sin(a)]) for a in th]
            Hs = X.spin_H_fast(dirs, en, mu, prm)
            phis = spla.expm_multiply(-1j * Hs, phi0, start=0, stop=ts[-1], num=len(ts), endpoint=True)
            Sb = [L4.bipartite_entropy(p, 3 ** h, 3 ** h) for p in phis]
            rnd = rng.normal(size=3 ** N) + 1j * rng.normal(size=3 ** N)
            out.append(dict(N=N, model=name, theta=list(map(float, th)), t=ts.tolist(), S=Sb,
                            S_max=max(Sb), S_late=float(np.mean(Sb[len(ts) // 2:])),
                            haar=L4.bipartite_entropy(rnd / np.linalg.norm(rnd), 3 ** h, 3 ** h)))
            log(N, name, "max", round(max(Sb), 3), "late", round(out[-1]["S_late"], 3), "logN", round(math.log(N), 3))
        # chain geometry (grid forward model) with the same mu = 1/N, e/mu halves
        if N > len(X.CHAIN):
            continue
        zs = X.CHAIN[:N]
        dirs = [np.array(z) / math.hypot(*z) for z in zs]
        Hs = X.spin_H_fast(dirs, [math.hypot(*z) for z in zs], mu, prm)
        phis = spla.expm_multiply(-1j * Hs, phi0, start=0, stop=ts[-1], num=len(ts), endpoint=True)
        Sb = [L4.bipartite_entropy(p, 3 ** h, 3 ** h) for p in phis]
        out.append(dict(N=N, model="chain", t=ts.tolist(), S=Sb, S_max=max(Sb),
                        S_late=float(np.mean(Sb[len(ts) // 2:])), haar=out[-1]["haar"]))
        log(N, "chain", "max", round(max(Sb), 3), "late", round(out[-1]["S_late"], 3))
    dump("spin_multi.json", out)


def spinlong():
    """Jittered two-beam models (as in `spin`) to t = 2000: does a small
    angular spread eventually lift the two-beam ceiling?  N = 6, 8."""
    prm = L4.params(0.3)
    out = []
    ts = np.linspace(0, 2000, 801)
    for N in (6, 8):
        h = N // 2
        mu = 1.0 / N
        phi0 = np.zeros(3 ** N, dtype=complex)
        phi0[(3 ** h - 1) // 2] = 1.0
        en = [1.0] * h + [2.0] * h
        jit = np.random.default_rng(5).uniform(-1, 1, N)
        for d in (0.0, 0.05, 0.2, 0.5):
            th = [d * jit[i] for i in range(h)] + [np.pi / 2 + d * jit[i] for i in range(h, N)]
            dirs = [np.array([math.cos(a), math.sin(a)]) for a in th]
            Hs = X.spin_H_fast(dirs, en, mu, prm)
            phis = spla.expm_multiply(-1j * Hs, phi0, start=0, stop=ts[-1], num=len(ts), endpoint=True)
            Sb = np.array([L4.bipartite_entropy(p, 3 ** h, 3 ** h) for p in phis])
            win = {f"{a}-{b}": float(Sb[(ts >= a) & (ts <= b)].mean()) for a, b in ((100, 200), (500, 1000), (1500, 2000))}
            out.append(dict(N=N, spread=d, windows=win))
            log(N, d, win)
    dump("spin_long.json", out)


# ----------------------------------------------------------------------------
def summarize(d):
    rows = []
    for k, r in d["states"].items():
        t = np.array(r["t"])
        tm = np.array(r["t_mode"])
        T = d["tmax"]
        row = dict(grid=d["grid"], H=d["which"], N=d["N"], mu=d["mu"], tmax=T, kind=d["kind"], state=k,
                   dim=d["dim"], E0=r["E0"], sigE=r["sigE"], split=r["mode_split"])
        for lab, (a, b) in dict(w100=(100, 200), wlate=(T / 2, T), w500=(500, 1000)).items():
            if b > T + 1e-9:
                continue
            m = (t >= a) & (t <= b)
            mm = (tm >= a) & (tm <= b)
            row[f"S_{lab}"] = float(np.mean(np.array(r["S"])[m]))
            row[f"SK_{lab}"] = float(np.mean(np.array(r["S_K"])[m]))
            row[f"SF_{lab}"] = float(np.mean(np.array(r["S_F"])[m]))
            row[f"Ne_{lab}"] = float(np.mean(np.array(r["N_alpha"])[m, 0])) / d["N"]
            row[f"mode_{lab}"] = {c: float(np.mean(np.array(v)[mm])) for c, v in r["S_mode"].items()}
        row["haar"] = d["ref"]["haar_sector"]
        row["haar_fwd"] = r["haar_fwd"]
        if "shell" in r:
            row["shell"] = r["shell"]
        rows.append(row)
    return rows


def merge():
    rows, cutsd = [], []
    for fn in sorted(glob.glob(os.path.join(PARTS, "g*.json"))):
        rows += summarize(json.load(open(fn)))
    for fn in sorted(glob.glob(os.path.join(PARTS, "cuts_*.json"))):
        d = json.load(open(fn))
        ref = d["haar"] if d["which"] != "F" else d["haar_fwd"]
        # cuts that put all occupied modes on one side are trivial for F
        ok = [c for c in d["cuts"] if 0 < d["split"][c] < d["N"]]
        for t, sts in d["times"].items():
            for st, v in sts.items():
                fr = {c: v[c] / ref[c] for c in ok}
                rn = [fr[c] for c in ok if c.startswith("rand")]
                nm = [fr[c] for c in ok if not c.startswith("rand")]
                cutsd.append(dict(grid=d["grid"], H=d["which"], N=d["N"], mu=d["mu"], t=float(t), state=st,
                                  named=[min(nm), max(nm)], rand=[min(rn), float(np.median(rn)), max(rn)],
                                  n_rand=len(rn), raw_rand=[min(v[c] for c in ok if c.startswith("rand")),
                                                            max(v[c] for c in ok if c.startswith("rand"))]))
    sp_ = json.load(open(os.path.join(PARTS, "spin_multi.json"))) if os.path.exists(
        os.path.join(PARTS, "spin_multi.json")) else []
    spin_rows = [{k: v for k, v in s.items() if k not in ("t", "S")} for s in sp_]
    fn = os.path.join(PARTS, "spin_long.json")
    spin_long = json.load(open(fn)) if os.path.exists(fn) else []
    json.dump(dict(rows=rows, cuts=cutsd, spin=spin_rows, spin_long=spin_long), open(os.path.join(HERE, "l4x.json"), "w"), indent=1)
    for r in rows:
        w = "wlate"
        print(r["grid"], r["H"], r["N"], r["mu"], r["tmax"], r["state"], f"S={r[f'S_{w}']:.3f}",
              f"SK={r[f'SK_{w}']:.3f}", "mode", {c: round(v, 2) for c, v in r[f"mode_{w}"].items()},
              "haar_x1", round(r["haar"]["mode_x1"], 2))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    opts = {x[2:] for x in sys.argv[1:] if x.startswith("--")}
    if a[0] == "run":
        run(a[1], a[2], int(a[3]), float(a[4]), float(a[5]), a[6], save="save" in opts, shell="shell" in opts)
    elif a[0] == "cuts":
        cuts(a[1], a[2], int(a[3]), float(a[4]), float(a[5]), a[6], int(a[7]) if len(a) > 7 else 20)
    elif a[0] == "spin":
        spin()
    elif a[0] == "spinlong":
        spinlong()
    elif a[0] == "merge":
        merge()
