"""L3e4 figure: l3e4.png / .pdf from l3e4.json and parts/zproj_*.jsonl.

  python3 analysis/l3e4/plot.py
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "l3e7"))
import l3e7 as L  # noqa: E402

J = json.load(open(os.path.join(HERE, "l3e4.json")))
CA, CB, CC = "#257de0", "#f47230", "#00b894"
TXT2 = "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2})

fig, ax = plt.subplots(2, 2, figsize=(10, 7.6))

# (a) K vs N on 11 modes: max, mean, Haar
a = ax[0, 0]
for tr, src, c, lab in (("A", "dt0.2", CA, "(A)"), ("B", "LO", CB, "(B)")):
    ks = sorted((int(k.split()[2]), v) for k, v in J["stats"].items()
                if k.split()[0] == tr and k.split()[1] == "11" and k.split()[3] == src)
    N = [n for n, _ in ks]
    for key, ls, mk, nm in (("max_pf", "-", "o", "max"), ("haar_pf", ":", "s", "Haar in Z"), ("mean_pf", "--", "^", "mean")):
        a.plot(N, [v[key] for _, v in ks], ls=ls, marker=mk, color=c, lw=2, ms=6, label=f"{lab} {nm}")
a.set_xlabel("N")
a.set_ylabel("phase-fixed K")
a.set_yscale("log")
a.set_title("(a) K over all-e states, 11 modes", loc="left")
a.legend(fontsize=7, ncol=2, frameon=False)

# (b) distribution of K_pf / max at N = 4
b = ax[0, 1]
runs = L.records()
for (tr, g, N, dt), c, lab in ((("A", "11", 4, 0.2)), CA, "(A) 11, N = 4"), ((("B", "11", 4, 0.2)), CB, "(B) 11, N = 4"), \
                                ((("B", "20", 4, 0.2)), CC, "(B) 20, N = 4"):
    d = runs[(tr, g, N, dt)]
    w, seen = [], set()
    for s, r in d.items():
        if tr == "B":   # one record per symmetry orbit, weighted by the orbit size
            orb = {tuple(sorted(op(z) for z in L.X.parse(s))) for op in L.group(g)}
            if L.canon(g, L.X.parse(s)) in seen:
                continue
            seen.add(L.canon(g, L.X.parse(s)))
            size = len(orb)
        else:
            size = 1
        w += [r["K_phasefixed"]] * size
    w = np.sort(np.array(w))[::-1]
    w = w / w[0]
    b.plot(np.arange(1, len(w) + 1) / len(w), w, color=c, lw=2, label=f"{lab} ({len(w)} states)")
b.set_xlabel("fraction of states (ranked)")
b.set_ylabel("K_pf / max K_pf")
b.set_yscale("log")
b.set_ylim(1e-3, 1.2)
b.set_title("(b) per-state K, dt = 0.2", loc="left")
b.legend(fontsize=7, frameon=False)

# (c) Z-measured (A): per state
c_ = ax[1, 0]
ref = {}
for (tr, g, N, dt), d in runs.items():
    if tr == "A" and g == "11" and dt == 0.2:
        for s, r in d.items():
            ref[(N, s)] = r
for fn, mk in zip(sorted(glob.glob(os.path.join(HERE, "parts", "zproj_A_11_N*_dt0.2.jsonl"))), ("o", "s", "^", "D", "v")):
    N = int(os.path.basename(fn).split("_N")[1].split("_")[0])
    recs = [json.loads(line) for line in open(fn)]
    x = [ref[(N, r["state"])]["K_phasefixed"] for r in recs if (N, r["state"]) in ref]
    y = [r["K_step"] for r in recs if (N, r["state"]) in ref]
    c_.scatter(x, y, s=12, color=CA, marker=mk, alpha=0.6, label=f"per-step Z projection, N = {N}")
xs = np.array([r["K_phasefixed"] for r in ref.values()])
dt = 0.2
yz = []
for r in ref.values():
    e = r["K_phasefixed"] * dt ** 2
    yz.append(np.sqrt(max(0.0, 2 - 2 * (1 - e ** 2 / 2) / np.sqrt(1 - r["out_of_Z"] ** 2))) / dt ** 2)
c_.scatter(xs, yz, s=8, color=CB, marker="x", alpha=0.5, label="Z measured at t = 6 (from records)")
lim = [1e-3, 5]
c_.plot(lim, lim, color=TXT2, lw=1)
c_.set_xscale("log")
c_.set_yscale("log")
c_.set_xlim(*lim)
c_.set_ylim(*lim)
c_.set_xlabel("K_pf, no Z measurement")
c_.set_ylabel("K_pf with Z measured")
c_.set_title("(c) (A) 11 modes, N = 3-7, dt = 0.2", loc="left")
c_.legend(fontsize=7, frameon=False)

# (d) totals vs N
d_ = ax[1, 1]
rows = [r for r in J["reprice_rows"] if r["eps"] == 1e-3]
for case, c in (("(A) 11", CA), ("(B) 11 walk", CB)):
    rs = sorted([r for r in rows if r["case"] == case], key=lambda r: r["N"])
    N = [r["N"] for r in rs]
    d_.plot(N, [r["Teq_CD_meas_max"] for r in rs], "-", color=c, lw=2, label=f"{case} max")
    for kind, ls in (("haar", ":"), ("mean", "--")):
        d_.plot(N, [r[f"Teq_CD_meas_{kind}"] for r in rs], ls, color=c, lw=2, label=f"{case} {kind}")
        for r in rs:
            meas = r[f"ratio_{kind}_measured"]
            d_.plot(r["N"], r[f"Teq_CD_meas_{kind}"], "o", ms=5, color=c, mfc=c if meas else "white")
d_.set_xscale("log", base=2)
d_.set_yscale("log")
d_.set_xlabel("N")
d_.set_ylabel("T-eq to t = 6 (Clifford+D meas., eps = 1e-3)")
d_.set_title("(d) totals; filled = ratio measured at that N", loc="left")
d_.legend(fontsize=7, frameon=False, ncol=1)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l3e4.{ext}"), dpi=150)
print("l3e4.png / .pdf")
