"""C6e2: merge results/*.json into c6e2.json, print the tables, and draw
c6e2.png / .pdf.

  python3 analysis/c6e2/plot.py
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- merge
R = {}
for fn in sorted(glob.glob(os.path.join(HERE, "results", "*.json"))):
    d = json.load(open(fn))
    sec = R.setdefault(d["section"], {k: d[k] for k in ("N", "M", "sector", "sector_dim", "dE_tol", "t")})
    if "L" in d:
        sec["L"] = d["L"]
    sec.setdefault("runs", {}).setdefault(d["product"], {}).update(d["runs"])
with open(os.path.join(HERE, "c6e2.json"), "w") as fh:
    json.dump(R, fh, indent=1)
C6E = json.load(open(os.path.join(HERE, "..", "c6e", "order2.json")))


def err(sec, prod, dt):
    r = R.get(sec, {}).get("runs", {}).get(prod, {}).get(str(dt))
    return None if r is None else r["errA_T"]


# ---------------------------------------------------------------- tables
def table(sec, prods, dts):
    print(f"\n### {sec}: N={R[sec]['N']} Z={R[sec]['sector']} dim={R[sec]['sector_dim']} dE={R[sec]['dE_tol']}")
    print("| product | " + " | ".join(f"dt={d}" for d in dts) + f" | err/dt^2 ({dts[-1]}) | leak ({' / '.join(map(str, dts))}) |")
    print("|---" * (len(dts) + 3) + "|")
    for p in prods:
        runs = R[sec]["runs"].get(p)
        if not runs:
            continue
        e = [runs.get(str(d), {}).get("errA_T") for d in dts]
        lk = [runs.get(str(d), {}).get("leak_T") for d in dts]
        last = next((x / d ** 2 for x, d in zip(e[::-1], dts[::-1]) if x is not None), None)
        print(f"| {p} | " + " | ".join("—" if x is None else f"{x:.3e}" for x in e)
              + f" | {last:.3f} | " + " / ".join("—" if x is None else f"{x:.1e}" for x in lk) + " |")


COLL = ["fcoll-kg", "fcoll-gk", "fcoll-stride", "fcoll-random"]
PWS = ["spw-none", "spw-layers-cyclic", "spw-alt"]
for sec, dts in (("a4", [0.4, 0.2, 0.1, 0.05]), ("a5", [0.4, 0.2, 0.1, 0.05]),
                 ("b3", [0.2, 0.1, 0.05]), ("b4", [0.2, 0.1, 0.05]), ("z5", [0.2, 0.1, 0.05]),
                 ("b5", [0.2, 0.1, 0.05])):
    if sec in R:
        table(sec, COLL + PWS, dts)

print("\n### ratio collective / pairwise err_A at dt = 0.1")
for sec in ("a4", "a5", "b3", "b4", "z5"):
    if sec not in R:
        continue
    for den in ("spw-none", "spw-layers-cyclic"):
        line = []
        for c in COLL:
            a, b = err(sec, c, 0.1), err(sec, den, 0.1)
            line.append("—" if a is None or b is None else f"{a / b:.2f}")
        print(f"| {sec} / {den} | " + " | ".join(line) + " |")

# ---------------------------------------------------------------- figure
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"fcoll-kg": ("#257de0", "collective kg", "-"),
       "fcoll-gk": ("#9dc8f7", "collective gk", "--"),
       "fcoll-stride": ("#1b7f3b", "collective stride", "-."),
       "fcoll-random": ("#7fbf7f", "collective random", ":"),
       "spw-none": ("#a8460f", r"pairwise lex., err in $A$", "-"),
       "spw-layers-cyclic": ("#f69a6b", r"pairwise layers-cyclic, err in $A$", "--"),
       "spw-alt": ("#c9a227", r"pairwise $A_N$ relabel, err in $A$", ":")}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def dtaxis(ax):
    ax.set_xticks([0.05, 0.1, 0.2, 0.4])
    ax.set_xticklabels(["0.05", "0.1", "0.2", "0.4"])
    ax.minorticks_off()
    ax.set_xlabel(r"$\delta t$")


fig, axs = plt.subplots(1, 4, figsize=(17, 4.4))
for ax, sec, title in ((axs[0], "a4", "(a) (A), N=4, Z=(6,0)"), (axs[1], "a5", "(b) (A), N=5, Z=(8,0)")):
    if sec not in R:
        continue
    for p, (c, lb, ls) in COL.items():
        runs = R[sec]["runs"].get(p)
        if not runs:
            continue
        d = sorted(float(x) for x in runs)
        ax.loglog(d, [runs[str(x)]["errA_T"] for x in d], ls, color=c, marker="o", ms=3.5, lw=1.5, label=lb)
        if p.startswith("spw"):
            ax.loglog(d, [runs[str(x)]["leak_T"] for x in d], ls, color=c, marker="x", ms=4, lw=0.8, alpha=0.7)
    dtaxis(ax)
    ax.set_title(title + "; x = pairwise leak", loc="left", fontsize=10)
axs[0].set_ylabel(r"error at $t=6$  /  leak $\|(1-P_A)\psi(6)\|$")
axs[0].legend(fontsize=7, frameon=False)
h, l = axs[1].get_legend_handles_labels()
axs[1].legend([h[i] for i in range(len(l)) if "relabel" in l[i]], [x for x in l if "relabel" in x],
              fontsize=7, frameon=False, loc="lower right")

# (c) treatment (B)
ax = axs[2]
NC = {"b3": ("#9a9a9a", "N=3, dE=0"), "b4": ("#257de0", "N=4, dE=0"), "z5": ("#1f1f1f", "N=5, dE=0"),
      "b5": ("#a8460f", "N=5, dE=0.3")}
for sec, (c, lb) in NC.items():
    if sec not in R:
        continue
    for p, ls, mk, suffix in (("fcoll-gk", "-", "o", "collective gk"), ("spw-none", ":", "^", "pw lex."),
                              ("spw-layers-cyclic", "--", "s", "pw layers-cyclic")):
        runs = R[sec]["runs"].get(p)
        if not runs:
            continue
        d = sorted(float(x) for x in runs)
        ax.loglog(d, [runs[str(x)]["errA_T"] for x in d], ls, color=c, marker=mk, ms=3.5, lw=1.4,
                  label=f"{lb}, {suffix}")
dtaxis(ax)
ax.set_title("(c) treatment (B): error in A at t=6", loc="left", fontsize=10)
ax.set_xlim(0.04, 0.25)
ax.legend(fontsize=7, frameon=False)

# (d) ratio vs N at dt = 0.1
ax = axs[3]
ratA_lex = {2: None, 3: None}
for N, key in ((2, "n2"), (3, "n3")):
    ratA_lex[N] = C6E[key]["runs"]["collective/gk"]["0.1"]["err_T"] / C6E[key]["runs"]["pairwise"]["0.1"]["errA_T"]
for N, sec in ((4, "a4"), (5, "a5")):
    a, b = err(sec, "fcoll-gk", 0.1), err(sec, "spw-none", 0.1)
    ratA_lex[N] = None if a is None or b is None else a / b
xs = [N for N in ratA_lex if ratA_lex[N] is not None]
ax.plot(xs, [ratA_lex[N] for N in xs], "-", color="#257de0", marker="o", ms=5, lw=1.5,
        label="(A) collective gk / pairwise lex.")
lay = {N: (err(s, "fcoll-gk", 0.1) / err(s, "spw-layers-cyclic", 0.1)) for N, s in ((4, "a4"), (5, "a5"))
       if err(s, "fcoll-gk", 0.1) and err(s, "spw-layers-cyclic", 0.1)}
ax.plot(list(lay), list(lay.values()), "--", color="#9dc8f7", marker="o", ms=5, lw=1.5,
        label="(A) collective gk / pairwise layers-cyclic")
bz = {N: (err(s, "fcoll-gk", 0.1) / err(s, "spw-layers-cyclic", 0.1)) for N, s in ((3, "b3"), (4, "b4"), (5, "z5"))
      if err(s, "fcoll-gk", 0.1) and err(s, "spw-layers-cyclic", 0.1)}
ax.plot(list(bz), list(bz.values()), "-", color="#1f1f1f", marker="s", ms=5, lw=1.5,
        label="(B) dE=0: collective gk / pairwise layers-cyclic")
bzl = {N: (err(s, "fcoll-gk", 0.1) / err(s, "spw-none", 0.1)) for N, s in ((3, "b3"), (4, "b4"), (5, "z5"))
       if err(s, "fcoll-gk", 0.1) and err(s, "spw-none", 0.1)}
ax.plot(list(bzl), list(bzl.values()), ":", color="#1f1f1f", marker="^", ms=5, lw=1.5,
        label="(B) dE=0: collective gk / pairwise lex.")
ax.axhline(1.0, color="#a8460f", lw=1.0)
ax.set_yscale("log")
ax.set_yticks([0.125, 0.25, 0.5, 1, 2])
ax.set_yticklabels(["0.125", "0.25", "0.5", "1", "2"])
ax.minorticks_off()
ax.set_xticks([2, 3, 4, 5])
ax.set_xlabel("N (11 modes; one state per N, N=2,3 from C6e)", fontsize=8)
ax.set_ylabel("error ratio", fontsize=9)
ax.set_title(r"(d) collective / pairwise at $\delta t=0.1$", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False)
for ax in axs:
    style(ax)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c6e2.{ext}"), dpi=150)
print("\nwrote c6e2.png/.pdf, c6e2.json")
