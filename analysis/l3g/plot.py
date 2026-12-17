"""Plot L3g: (a) NT two-qutrit depth per step, (b) FT T-depth to t = 6, serial vs.
fully parallel layers, (c) the depth/width trade-off over the number of ancilla
blocks B.  Reads l3g.json."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "l3g.json")))["model"]
rows = R["rows"]
COL = {"11": "#257de0", "20": "#f47230"}
EPS = "eps1e-03"

fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4.2))


def sel(gl, par):
    rr = [r for r in rows if r["grid"] == gl and (r["full_parallel"] if par else r["B"] == 1)]
    return sorted(rr, key=lambda r: r["N"])


for gl in ("11", "20"):
    if not any(r["grid"] == gl for r in rows):
        continue
    for par, ls, mk in ((False, "-", "o"), (True, "--", "s")):
        rr = sel(gl, par)
        lab = f"{gl} modes, {'parallel layers' if par else 'serial (as built)'}"
        N = [r["N"] for r in rr]
        a.plot(N, [r["depth2_nt"] for r in rr], ls, marker=mk, ms=5, lw=2, color=COL[gl], label=lab)
        b.plot(N, [r[EPS]["tdepth_total"] for r in rr], ls, marker=mk, ms=5, lw=2, color=COL[gl], label=lab)

for ax, yl, tt in ((a, "two-qutrit depth per step", "(a) near term: depth$_2$ per step"),
                   (b, r"T-depth to $t=6$ (synthesized rotations)",
                    r"(b) fault tolerant: T-depth to $t=6$, $\varepsilon=10^{-3}$")):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([2, 4, 8, 16, 32]); ax.set_xticklabels(["2", "4", "8", "16", "32"])
    ax.set_xlabel("N"); ax.set_ylabel(yl)
    ax.set_title(tt, loc="left", fontsize=10)
    ax.grid(alpha=0.25)
a.legend(fontsize=7.5, frameon=False)

# (c) trade-off: T-depth to t = 6 vs FT width, B = 1 .. N/2, 11 modes
for gl in ("11",):
    for N in (4, 8, 16, 32):
        rr = sorted([r for r in rows if r["grid"] == gl and r["N"] == N], key=lambda r: r["B"])
        x = [r[EPS]["width_ft"] for r in rr]
        y = [r[EPS]["tdepth_total"] for r in rr]
        c.plot(x, y, "-o", ms=5, lw=2, color=COL[gl])
        c.annotate(f"N={N}", (x[0], y[0]), textcoords="offset points", xytext=(-4, 6), ha="right", fontsize=8)
        c.annotate(f"B={rr[-1]['B']}", (x[-1], y[-1]), textcoords="offset points", xytext=(4, -10),
                   fontsize=7, color="0.35")
c.set_xscale("log"); c.set_yscale("log")
c.set_xticks([20, 50, 100, 200, 400]); c.set_xticklabels(["20", "50", "100", "200", "400"])
c.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
c.set_xlabel("qutrits (data + B blocks + synthesis ancillas)")
c.set_ylabel(r"T-depth to $t=6$")
c.set_title(r"(c) 11 modes: trade-off over B = 1, 2, 4, ..., N/2", loc="left", fontsize=10)
c.grid(alpha=0.25)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l3g.{ext}"), dpi=150)
