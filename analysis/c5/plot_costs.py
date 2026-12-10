"""Figure: cost of one full pair term by piece (adder, W + W^dag, flavor stage)
on the 11/28/35-mode grids (treatment A), near-term (SUM count, best NT
variant) and fault-tolerant (T-count and arbitrary-angle gates, best FT
variants: flag/Givens W "G" or multiplexed-tree W "M", with the C3 or the
fitted-diagonal flavor stage).  Reads
pair_costs.csv; writes c5_costs.png / .pdf.

  python3 analysis/c5/plot_costs.py
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NT = "NT: mux W + fit flavor"
FT = "FT: givens W + C3 flavor"
FTM = "FT: mux W + C3 flavor"
FTF = "FT: mux W + fit flavor"
SHORT = {FT: "G/C3", FTM: "M/C3", FTF: "M/fit"}
PIECES = [("adder", "adder (A, A$^\\dagger$)"), ("W", "W, W$^\\dagger$"), ("flavor", "flavor stage")]
COLORS = {"adder": "#257de0", "W": "#f47230", "flavor": "#00b894"}   # reference palette slots 1-3


def load():
    out = {}
    with open(os.path.join(HERE, "pair_costs.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["treatment"] != "A":
                continue
            out[(r["grid"], r["variant"], r["piece"])] = r
    return out


def main():
    d = load()
    grids = ["11", "28", "35"]
    panels = [([NT], "sum", "near-term: SUM gates"),
              ([FT, FTM, FTF], "t_count", "fault tolerant: T gates"),
              ([FT, FTM, FTF], "nonexact", "fault tolerant: non-Clifford+T 1q gates")]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "xtick.color": "#444444",
                         "ytick.color": "#444444"})
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.2))

    def val(g, var, p, key):
        r = d.get((g, var, p))
        if r is None:
            return 0.0
        if key == "nonexact":
            return float(r["n_rot"]) + float(r["n_fixed"])
        return float(r[key])

    for ax, (vars_, key, title) in zip(axes, panels):
        nv = len(vars_)
        w = 0.6 if nv == 1 else 0.27
        top = 0.0
        ticks, labs = [], []
        for gi, g in enumerate(grids):
            for vi, var in enumerate(vars_):
                x = gi + (vi - (nv - 1) / 2) * (w + 0.04)
                b = 0.0
                for p, lab in PIECES:
                    v = val(g, var, p, key)
                    ax.bar(x, v, bottom=b, width=w, color=COLORS[p],
                           label=lab if (gi == 0 and vi == 0) else None,
                           edgecolor="white", linewidth=1.0)
                    b += v
                ax.text(x, b, f"{b / 1000:.1f}k" if b >= 1000 else f"{b:.0f}", ha="center",
                        va="bottom", fontsize=6 if nv > 1 else 7, color="#191919")
                if nv > 1:
                    ax.text(x, -0.02, SHORT[var], ha="center", va="top",
                            fontsize=6, color="#444444", transform=ax.get_xaxis_transform())
                top = max(top, b)
            ticks.append(gi)
            labs.append(f"{g} modes")
        ax.set_xticks(ticks)
        ax.set_xticklabels(labs)
        if nv > 1:
            ax.tick_params(axis="x", pad=11)
        ax.set_title(title, fontsize=9, loc="left", color="#191919")
        ax.grid(True, axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(0, top * 1.15)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("One pair term, treatment (A), cost by piece.  "
                 "G = flag/Givens W, M = multiplexed-tree W; C3 or fitted flavor stage "
                 "(NT panel: M/fit)", fontsize=9, x=0.01, ha="left", color="#191919")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"c5_costs.{ext}"), dpi=200)


if __name__ == "__main__":
    main()
