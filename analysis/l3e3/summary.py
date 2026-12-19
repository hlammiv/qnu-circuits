"""L3e3 summary: parts/lo_B_11_N*.jsonl + measured (B) (analysis/l3e6, l3e5) -> l3e3.json,
l3e3.png / .pdf (LO / measured ratio vs N; K_LO vs measured)."""
import json
import math
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l3e3 as L  # noqa: E402

PARTS = os.path.join(HERE, "parts")


def lo_records():
    out = {}
    for N in range(2, 12):
        fn = os.path.join(PARTS, f"lo_B_11_N{N}.jsonl")
        if not os.path.exists(fn):
            continue
        for line in open(fn):
            r = json.loads(line)
            out[(N, r["state"])] = r
    return out


def kinf(r, k):
    return r.get(k + "_inf", r[k])


def main():
    lo = lo_records()
    meas = L.measured()
    Ns = sorted({N for N, _ in lo})
    res = dict(table={}, compare={}, ratios=[], mirror={})
    for N in Ns:
        recs = {s: r for (n, s), r in lo.items() if n == N}
        n_all = len(L.all_states(N))
        n_orb = len(L.orbits(L.all_states(N)))
        cover = ("all" if len(recs) == n_all else
                 "all orbits" if len({tuple(min(tuple(L.parse(s)), tuple(L.mirror(L.parse(s))))) for s in recs}) == n_orb
                 and len(recs) >= n_orb else f"{len(recs)} of {n_all}")
        best_raw = max(recs, key=lambda s: kinf(recs[s], "K"))
        best_pf = max(recs, key=lambda s: kinf(recs[s], "K_phasefixed"))
        ovr = max(abs(d["ov_re"]) / max(1e-300, math.hypot(d["ov_re"], d["ov_im"]))
                  for r in recs.values() for d in r["by_dt"].values())
        res["table"][N] = dict(max_re_over_abs_overlap=ovr, states=cover, n=len(recs), K_raw=kinf(recs[best_raw], "K"), raw_state=best_raw,
                               K_pf=kinf(recs[best_pf], "K_phasefixed"), pf_state=best_pf)
        # mirror pairs present in the LO set
        dm = []
        for s, r in recs.items():
            m = L.fmt(L.mirror(L.parse(s)))
            if m != s and m in recs and s < m:
                dm.append(max(abs(kinf(r, k) - kinf(recs[m], k)) / max(1e-12, kinf(r, k)) for k in ("K", "K_phasefixed")))
        if dm:
            res["mirror"][N] = dict(pairs=len(dm), max_rel_diff=float(max(dm)))
        # comparison with measured
        cmp = {}
        for dt in (0.2, 0.1, 0.05):
            common = [s for s in recs if dt in meas.get((N, s), {})]
            if not common:
                continue
            lr = np.array([kinf(recs[s], "K") for s in common])
            lp = np.array([kinf(recs[s], "K_phasefixed") for s in common])
            mr = np.array([meas[(N, s)][dt][0] for s in common])
            mp = np.array([meas[(N, s)][dt][1] for s in common])
            sig = mr > 0.5                              # ratios of tiny K are noise-dominated
            sigp = mp > 0.5
            c = dict(n=len(common),
                     raw_ratio=[float(np.min(lr[sig] / mr[sig])), float(np.median(lr[sig] / mr[sig])),
                                float(np.max(lr[sig] / mr[sig]))] if sig.any() else None,
                     pf_ratio=[float(np.min(lp[sigp] / mp[sigp])), float(np.median(lp[sigp] / mp[sigp])),
                               float(np.max(lp[sigp] / mp[sigp]))] if sigp.any() else None)
            if len(common) >= 10:
                c["spearman_raw"] = float(spearmanr(lr, mr)[0])
                c["spearman_pf"] = float(spearmanr(lp, mp)[0])
                orb = lambda s: min(tuple(L.parse(s)), tuple(L.mirror(L.parse(s))))  # noqa: E731
                c["same_max_raw"] = orb(common[int(np.argmax(lr))]) == orb(common[int(np.argmax(mr))])
                c["same_max_pf"] = orb(common[int(np.argmax(lp))]) == orb(common[int(np.argmax(mp))])
                c["meas_argmax"] = [common[int(np.argmax(mr))], common[int(np.argmax(mp))]]
                c["meas_max_raw"], c["meas_max_pf"] = float(mr.max()), float(mp.max())
                c["lo_of_meas_argmax"] = [float(lr[np.argmax(mr)]), float(lp[np.argmax(mp)])]
            cmp[dt] = c
            for s, a, b_, x, y in zip(common, lr, lp, mr, mp):
                res["ratios"].append(dict(N=N, dt=dt, state=s, lo_raw=float(a), lo_pf=float(b_),
                                          meas_raw=float(x), meas_pf=float(y)))
        res["compare"][N] = cmp
    json.dump(res, open(os.path.join(HERE, "l3e3.json"), "w"), indent=1)
    for N in Ns:
        t = res["table"][N]
        print(f"N={N} [{t['states']}] K_LO raw {t['K_raw']:.3f} ({t['raw_state']})  pf {t['K_pf']:.3f} ({t['pf_state']})")
        for dt, c in res["compare"][N].items():
            print(f"   vs meas dt={dt}: {c}")
        if N in res["mirror"]:
            print("   mirror", res["mirror"][N])
    plot(res)


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = {0.2: "#257de0", 0.1: "#f47230", 0.05: "#00b894"}
    MK = {0.2: "o", 0.1: "s", 0.05: "D"}
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.2))
    ax = ax.ravel()
    rows = res["ratios"]
    rng = np.random.default_rng(0)
    for j, (key, lab, ylim) in enumerate((("raw", "raw", (0.84, 1.16)), ("pf", "phase-fixed", (0.6, 1.4)))):
        a = ax[j]
        clipped = 0
        for dt in (0.2, 0.1, 0.05):
            rr = [r for r in rows if r["dt"] == dt and r["meas_" + key] > 0.5]
            if not rr:
                continue
            x = np.array([r["N"] for r in rr]) + {0.2: -0.15, 0.1: 0.05, 0.05: 0.2}[dt]
            x = x + (rng.uniform(-0.06, 0.06, len(x)) if dt == 0.2 else 0)
            y = np.array([r["lo_" + key] / r["meas_" + key] for r in rr])
            clipped += int(np.sum((y < ylim[0]) | (y > ylim[1])))
            a.scatter(x, np.clip(y, *ylim), s=12 if dt == 0.2 else 50, marker=MK[dt], color=C[dt],
                      alpha=0.45 if dt == 0.2 else 1, edgecolor="white", linewidth=0.6,
                      label=f"vs measured δt = {dt}", zorder=3 if dt == 0.2 else 4)
        a.axhline(1, color="#666666", lw=1)
        a.set_ylim(ylim)
        a.set_xlabel("N")
        a.set_ylabel(f"K_LO / K_measured ({lab})")
        a.set_title(f"({'ab'[j]}) LO / measured, {lab}; K_meas > 0.5"
                    + (f"; {clipped} clipped to the frame" if clipped else ""), fontsize=10)
        a.grid(alpha=0.25)
        a.legend(fontsize=8, frameon=False, loc="lower left")
    # (c) the finite-dt excess as a dt^2 coefficient: K_meas / K_LO - 1 = c dt^2
    a = ax[2]
    by = {}
    for r in rows:
        by.setdefault((r["N"], r["state"]), {})[r["dt"]] = r
    for dt in (0.1, 0.05):
        for key, filled in (("raw", True), ("pf", False)):
            rr = [r for r in rows if r["dt"] == dt and r["meas_" + key] > 0.5]
            if not rr:
                continue
            x = np.array([r["N"] for r in rr]) + (0.08 if dt == 0.05 else -0.08) + (0.03 if key == "pf" else -0.03)
            y = np.array([(r["meas_" + key] / r["lo_" + key] - 1) / dt ** 2 for r in rr])
            a.scatter(x, y, s=50, marker=MK[dt], facecolor=C[dt] if filled else "white", edgecolor=C[dt],
                      linewidth=1.5, zorder=3, label=f"δt = {dt}, {'raw' if filled else 'phase-fixed'}")
    a.set_yscale("log")
    a.set_xlabel("N")
    a.set_ylabel("(K_measured / K_LO − 1) / δt²")
    a.set_xticks(sorted({r["N"] for r in rows}))
    a.set_title("(c) finite-δt excess over LO, per δt² (K_meas > 0.5)", fontsize=10)
    a.grid(alpha=0.25, which="both")
    a.legend(fontsize=8, frameon=False, loc="upper left")
    a = ax[3]
    for key, mk, col, lab in (("raw", "o", "#257de0", "raw"), ("pf", "^", "#f47230", "phase-fixed")):
        rr = [r for r in rows if r["dt"] == min(by[(r["N"], r["state"])])]
        a.scatter([r["meas_" + key] for r in rr], [r["lo_" + key] for r in rr], s=12, marker=mk, color=col,
                  alpha=0.6, edgecolor="white", linewidth=0.4, label=lab, zorder=3)
    lim = [1e-3, 40]
    a.plot(lim, lim, color="#666666", lw=1)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel("K measured (finest δt run of the state)")
    a.set_ylabel("K_LO (δt → 0)")
    a.set_title(f"(d) K_LO vs measured, every measured state, N = 3–{max(r['N'] for r in rows)}", fontsize=10)
    a.grid(alpha=0.25, which="both")
    a.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "l3e3.png"), dpi=130)
    fig.savefig(os.path.join(HERE, "l3e3.pdf"))

main()
