"""L4f: (1) random mixed-flavor states to t = 1000 at mu = 0.05, 0.1, 0.3, 1.0;
(2) treatment (B) at N = 8 (dE_tol 0 and 0.3) for the L4 observables;
(3) the flavor | momentum bipartition entropy S_FK for (A), (B), forward vs N, t.

Every run records the l4x observables (one-body S, S_K, S_F, N_alpha, the
fermionic mode-bipartition entropy for the l4x cuts) on the l4x time grid, and
S_FK (l4flib) on a coarser subset of times.  Optional energy-shell reference
(--shell) as in l4x, now also for S_FK.

Usage (from the qnu-circuits root):
  python3 analysis/l4f/l4f.py run <H> <N> <mu> <tmax> <kind> [--shell]
        H A | B03 | B0 | F; kind chain (ee, emu, coh, emt), chain:ee,emu, or
        rand:1:<k> (k-th sector of the l4x random set for this N)
        -> parts/g11_<H>_N<N>_mu<mu>_t<tmax>_<kind>.json
  python3 analysis/l4f/l4f.py merge   -> l4f.json, prints tables
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "l4x"))
import l4flib as FK  # noqa: E402
import l4xlib as X  # noqa: E402
import l4x  # noqa: E402
from l4xlib import NB  # noqa: E402

PARTS = os.path.join(HERE, "parts")
G = "g11"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dump(name, obj):
    os.makedirs(PARTS, exist_ok=True)
    with open(os.path.join(PARTS, name), "w") as f:
        json.dump(l4x._rd(obj), f, separators=(",", ":"))


def fk_times(ts, n1):
    """indices for S_FK: every 10th early step, then t = 0.5 .. 20 every 2,
    20 .. 100 every 10, beyond every 10."""
    out = set(range(0, n1 + 1, 10))
    for i in range(n1, len(ts)):
        t = ts[i]
        step = 2.0 if t <= 20 + 1e-9 else 10.0
        if abs(t / step - round(t / step)) < 1e-6 or i == len(ts) - 1:
            out.add(i)
    return out


def fk_short(d):
    return dict(S=d["S"], H=d["H_lambda"], stat=d["S_stat"], inn=d["S_in"])


def run(which, N, mu, tmax, kind, shell=False):
    t0 = time.time()
    modes, Z, sts = l4x.setup_states(G, N, kind)
    S = NB.sector_basis(modes, N, Z)
    H = l4x.build_H(which, modes, N, Z, mu, S)
    log(f"{which} N={N} mu={mu} Z={Z} dim={S.dim} nnz={H.nnz} build {time.time()-t0:.0f}s")
    cuts = X.cuts_of(G)
    ob = X.Obs(S, cuts)
    sch = FK.Schur(N)
    fk = FK.FKMap(S)
    log(f"obs maps, schur (orth {sch.orth_err:.1e}), fk map (ncol {fk.ncol}) {time.time()-t0:.0f}s")
    ts, dts, n1, t1, rec1, recm = l4x.time_grid(mu, tmax)
    recf = fk_times(ts, n1)
    chs, bounds = X.make_chebs(H, sorted(set(dts)))
    ch0 = chs[max(chs)]
    log(f"cheb r={ch0.r:.2f} terms/step {[(h, c.nmv) for h, c in chs.items()]}; {len(ts)} steps, {len(recf)} S_FK points")
    V = np.stack([X.slater(S, X.orbitals(modes, zs, fl)) for _, zs, fl in sts], axis=1)
    names = [s[0] for s in sts]
    HV = H @ V
    E0 = np.real(np.einsum("ds,ds->s", V.conj(), HV))
    sigE = np.sqrt(np.maximum(np.real(np.einsum("ds,ds->s", HV.conj(), HV)) - E0 ** 2, 0))
    res = {k: dict(t=[], S=[], S_K=[], S_F=[], N_alpha=[], Ekin=[], t_mode=[],
                   S_mode={c: [] for c in cuts}, t_fk=[], fk=[], fk_p=[]) for k in names}
    tfk = 0.0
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
        if it in recf:
            ta = time.time()
            for i, k in enumerate(names):
                d = FK.fk_entropy(fk, sch, V[:, i])
                res[k]["t_fk"].append(float(t))
                res[k]["fk"].append(fk_short(d))
                if it == 0 or it == len(ts) - 1:
                    res[k]["fk_p"].append(dict(t=float(t), p=d["p"]))
            tfk += time.time() - ta
        if it >= n1 and (it - n1) % max(1, (len(ts) - n1) // 12) == 0:
            log(f"t={t:.1f} S={[round(res[k]['S'][-1], 3) for k in names]} "
                f"S_FK={[round(res[k]['fk'][-1]['S'], 3) for k in names]} "
                f"norm-1={np.abs(np.linalg.norm(V, axis=0) - 1).max():.1e} {time.time()-t0:.0f}s (fk {tfk:.0f}s)")
    norm_dev = float(np.abs(np.linalg.norm(V, axis=0) - 1).max())
    # references (Haar in sector / forward space), as l4x plus S_FK
    rng = np.random.default_rng(7)
    ref = dict(logN=math.log(N), log3M=math.log(3 * len(modes)), Nlog3=N * math.log(3),
               lam=[b["lam"] for b in sch.blocks], d_lam=[b["d"] for b in sch.blocks],
               D_lam=[b["D"] for b in sch.blocks])
    pr = []
    for _ in range(2):
        r = rng.normal(size=S.dim) + 1j * rng.normal(size=S.dim)
        r /= np.linalg.norm(r)
        o = X.one_body(ob.gamma(r), modes)
        pr.append(dict(S=o["S"], S_K=o["S_K"], **{f"mode_{c}": v for c, v in ob.all_cuts(r).items()},
                       **{f"fk_{k}": v for k, v in fk_short(FK.fk_entropy(fk, sch, r)).items()}))
    ref["haar_sector"] = {k: float(np.mean([p[k] for p in pr])) for k in pr[0]}
    for i, (k, zs, fl) in enumerate(sts):
        W = X.fwd_isometry(S, modes, zs)
        pr = []
        for _ in range(2):
            r = rng.normal(size=3 ** N) + 1j * rng.normal(size=3 ** N)
            r = W @ (r / np.linalg.norm(r))
            o = X.one_body(ob.gamma(r), modes)
            pr.append(dict(S=o["S"], **{f"mode_{c}": v for c, v in ob.all_cuts(r).items()},
                           **{f"fk_{kk}": v for kk, v in fk_short(FK.fk_entropy(fk, sch, r)).items()}))
        res[k]["haar_fwd"] = {kk: float(np.mean([p[kk] for p in pr])) for kk in pr[0]}
        res[k]["E0"], res[k]["sigE"] = float(E0[i]), float(sigE[i])
        res[k]["zs"] = zs
        res[k]["flv"] = [[complex(x).real for x in f] + [complex(x).imag for x in f] for f in fl]
        res[k]["mode_split"] = {c: sum(z in v for z in zs) for c, v in cuts.items()}
    if shell:
        for i, (k, zs, fl) in enumerate(sts):
            W = X.fwd_isometry(S, modes, zs) if which == "F" else None
            dimr = S.dim if W is None else 3 ** N
            R = rng.normal(size=(dimr, 2)) + 1j * rng.normal(size=(dimr, 2))
            if W is not None:
                R = W @ R
            Fv, deg = X.gauss_filter(H, R, float(E0[i]), 0.1, bounds)
            pr = []
            for j in range(Fv.shape[1]):
                v = Fv[:, j]
                o = X.one_body(ob.gamma(v), modes)
                Ev = float(np.real(np.vdot(v, H @ v)))
                pr.append(dict(S=o["S"], S_K=o["S_K"], S_F=o["S_F"], E=Ev,
                               **{f"mode_{c}": x for c, x in ob.all_cuts(v).items()},
                               **{f"fk_{kk}": x for kk, x in fk_short(FK.fk_entropy(fk, sch, v)).items()}))
            sh = {kk: float(np.mean([p[kk] for p in pr])) for kk in pr[0]}
            sh["sigma"], sh["deg"] = 0.1, deg
            res[k]["shell"] = {"narrow": sh}
            log(f"shell {k}: mode_x1 {sh['mode_x1']:.3f} fk {sh['fk_S']:.3f} deg {deg}")
        ref["bounds"] = list(map(float, bounds))
    out = dict(grid=G, which=which, N=N, mu=mu, tmax=tmax, kind=kind, Z=list(Z), dim=S.dim, nnz=int(H.nnz),
               t_early=t1, states=res, ref=ref, norm_dev=norm_dev, cuts=cuts, fk_ncol=fk.ncol,
               schur_orth=sch.orth_err, cheb=dict(r=ch0.r, terms={str(h): c.nmv for h, c in chs.items()}),
               wall=time.time() - t0, wall_fk=tfk)
    dump(l4x.tag_of(G, which, N, mu, tmax, kind) + ".json", out)
    log(f"done {time.time()-t0:.0f}s")


# ----------------------------------------------------------------------------
def summarize(d):
    rows = []
    T = d["tmax"]
    for k, r in d["states"].items():
        t, tm, tf = np.array(r["t"]), np.array(r["t_mode"]), np.array(r["t_fk"])
        fk = {q: np.array([x[q] for x in r["fk"]]) for q in ("S", "H", "stat", "inn")}
        row = dict(H=d["which"], N=d["N"], mu=d["mu"], tmax=T, kind=d["kind"], state=k, dim=d["dim"],
                   E0=r["E0"], sigE=r["sigE"], fk0={q: float(v[0]) for q, v in fk.items()})
        for lab, (a, b) in dict(w100=(100, 200), w250=(250, 500), wlate=(T / 2, T)).items():
            if b > T + 1e-9:
                continue
            m = (t >= a) & (t <= b)
            mm = (tm >= a) & (tm <= b)
            mf = (tf >= a) & (tf <= b)
            row[f"S_{lab}"] = float(np.mean(np.array(r["S"])[m]))
            row[f"SK_{lab}"] = float(np.mean(np.array(r["S_K"])[m]))
            row[f"Ne_{lab}"] = float(np.mean(np.array(r["N_alpha"])[m, 0])) / d["N"]
            row[f"mode_{lab}"] = {c: float(np.mean(np.array(v)[mm])) for c, v in r["S_mode"].items()}
            row[f"fk_{lab}"] = {q: float(np.mean(v[mf])) for q, v in fk.items()}
        # half-rise of S_FK (first recorded time reaching half of the late rise)
        rise = row["fk_wlate"]["S"] - fk["S"][0]
        row["fk_rise"] = float(rise)
        row["t50_fk"] = float(tf[np.argmax(fk["S"] - fk["S"][0] >= 0.5 * rise)]) if rise > 0.02 else None
        row["haar"] = d["ref"]["haar_sector"]
        row["haar_fwd"] = r["haar_fwd"]
        if "shell" in r:
            row["shell"] = r["shell"]["narrow"]
        rows.append(row)
    return rows


def merge():
    rows, series = [], []
    for fn in sorted(glob.glob(os.path.join(PARTS, "g11_*.json"))):
        d = json.load(open(fn))
        rows += summarize(d)
        for k, r in d["states"].items():
            series.append(dict(H=d["which"], N=d["N"], mu=d["mu"], tmax=d["tmax"], kind=d["kind"], state=k,
                               t_fk=r["t_fk"], fk=r["fk"], t=r["t"][::2], S=r["S"][::2],
                               t_mode=r["t_mode"][::2], mode_x1=r["S_mode"]["x1"][::2]))
        print(os.path.basename(fn), f"wall {d['wall']:.0f}s fk {d['wall_fk']:.0f}s norm {d['norm_dev']:.1e}")
    json.dump(dict(rows=rows, series=series), open(os.path.join(HERE, "l4f.json"), "w"))
    for r in rows:
        sh = r.get("shell", {})
        print(r["H"], r["N"], r["mu"], r["tmax"], r["state"],
              "S_FK0 %.3f late %.3f (H %.2f stat %.2f in %.2f)" % (r["fk0"]["S"], r["fk_wlate"]["S"],
                                                                 r["fk_wlate"]["H"], r["fk_wlate"]["stat"],
                                                                 r["fk_wlate"]["inn"]),
              "haar %.3f" % r["haar"]["fk_S"], "shell %s" % (round(sh["fk_S"], 3) if sh else "-"),
              "mode %.3f/%.3f/%s" % (r["mode_wlate"]["x1"], r["haar"]["mode_x1"],
                                     round(sh["mode_x1"], 3) if sh else "-"),
              "S %.3f" % r["S_wlate"], "t50fk", r["t50_fk"])


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    opts = {x[2:] for x in sys.argv[1:] if x.startswith("--")}
    if a[0] == "run":
        run(a[1], int(a[2]), float(a[3]), float(a[4]), a[5], shell="shell" in opts)
    elif a[0] == "merge":
        merge()
