"""Figure for C5j: flag-aware trees, free inactive labels, global z1 frames.
Reads c5j.json and search_frames_*.json; writes c5j.png / .pdf.

  python3 analysis/c5j/plot.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "c5j.json")))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
PIECE = {"adder": "#bdbdbd", "Phi, S, frame": "#7a7a7a", "trees": "#9dc8f7",
         "flag + h": "#f69a6b", "label diag D": "#b5361d"}
GROUP = {"adder": "adder", "adder^dag": "adder", "Phi": "Phi, S, frame",
         "Phi^dag": "Phi, S, frame", "S": "Phi, S, frame", "S^dag": "Phi, S, frame",
         "frame": "Phi, S, frame", "frame^dag": "Phi, S, frame", "T": "trees", "T^dag": "trees",
         "flavor": "flag + h", "flavor_head": "flag + h", "flavor_tail": "flag + h"}
OLD, NEW = "#a8460f", "#2f6db5"
WIN = ("0.0", "0.3", "1.0")
VARS = (("c5h", "C5h"), ("order", "order"), ("auto", "auto"), ("auto+order", "both"),
        ("c5j", "C5j"))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def window_labels(ax, per):
    for j, dE in enumerate(WIN):
        ax.text(j * (per + 0.6) + (per - 1) / 2, -0.15, rf"$\Delta E_{{\rm tol}}={dE}$",
                transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color=INK)


def stacked(ax, mode, key, ylab, title):
    pr = R.get("pair", {})
    xi, xs, labs = 0, [], []
    for dE in WIN:
        for v, lab in VARS:
            rec = pr.get(f"{dE}/{mode}/{v}")
            if rec is None:
                continue
            vals = {g: 0 for g in PIECE}
            for nm, p in rec["pieces"].items():
                g = GROUP.get(nm)
                if g:
                    vals[g] += p[key]
            if key == "sum":   # split the flavor stage: D = one SUM per walk step
                dsum = rec.get("label_sum")
                if dsum is not None:
                    vals["flag + h"] -= dsum
                    vals["label diag D"] += dsum
            bottom = 0
            for g, col in PIECE.items():
                ax.bar(xi, vals[g], 0.8, bottom=bottom, color=col, edgecolor="white", lw=1.5,
                       label=g if xi == 0 else None)
                bottom += vals[g]
            ax.text(xi, bottom * 1.01, f"{int(round(bottom))}", ha="center", va="bottom",
                    fontsize=7, color=INK)
            xs.append(xi)
            labs.append(lab)
            xi += 1
        xi += 0.6
    ax.set_xticks(xs)
    ax.set_xticklabels(labs, fontsize=7, rotation=45)
    window_labels(ax, len(VARS))
    ax.set_ylabel(ylab)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper right")
    style(ax)


def frames(ax):
    for j, dE in enumerate(WIN):
        for inact, mk, col in (("auto_best", "D", NEW),):
            fn = os.path.join(HERE, f"search_frames_{dE}_{inact}.json")
            if not os.path.exists(fn):
                continue
            F = json.load(open(fn))
            ident = F.get("[]", {}).get("sum")
            xs = [j + (0.18 if inact == "auto" else -0.18)] * len(F)
            ys = [r["sum"] for r in F.values()]
            ax.scatter(xs, ys, s=12, marker=mk, color=col, alpha=0.6,
                       label=f"inactive={inact.split('_')[0]}" if j == 0 else None)
            if ident is not None:
                ax.plot([xs[0] - 0.12, xs[0] + 0.12], [ident, ident], color=OLD, lw=2,
                        label="no frame" if j == 0 else None)
    ax.set_xticks(range(len(WIN)))
    ax.set_xticklabels([rf"$\Delta E_{{\rm tol}}={d}$" for d in WIN], fontsize=8)
    ax.set_ylabel("pair-term SUM (no junction)")
    ax.set_title("(c) one global z1 frame (every frame tried)", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    style(ax)


def per_step(ax, old, new, key, ylab, title):
    st = R.get("step", {})
    cases = [(N, dE) for N in (3, 4) for dE in WIN if f"N{N}/{dE}/{old}" in st]
    for i, (N, dE) in enumerate(cases):
        o = st[f"N{N}/{dE}/{old}"]["per_step"][key]
        n_ = st.get(f"N{N}/{dE}/{new}", {}).get("per_step", {}).get(key)
        ax.bar(i - 0.2, o, 0.38, color=OLD, label="C5h" if i == 0 else None)
        if n_ is not None:
            ax.bar(i + 0.2, n_, 0.38, color=NEW, label="C5j" if i == 0 else None)
            ax.text(i + 0.2, n_ * 1.01, f"{n_ / o:.2f}x", ha="center", va="bottom", fontsize=7,
                    color=INK)
    ax.set_xticks(range(len(cases)))
    ax.set_xticklabels([f"N={N}\n{dE}" for N, dE in cases], fontsize=8)
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    style(ax)


def label_lines(ax):
    pr = R.get("pair", {})
    xi, xs, labs = 0, [], []
    for dE in WIN:
        a = pr.get(f"{dE}/nt/c5h")
        b = pr.get(f"{dE}/nt/c5j")
        if a is None or b is None:
            continue
        for j, (la, lb) in enumerate(zip(a["label_lines"], b["label_lines"])):
            ax.bar(xi - 0.2, la, 0.38, color=OLD, label="C5h" if xi == 0 else None)
            ax.bar(xi + 0.2, lb, 0.38, color=NEW, label="C5j" if xi == 0 else None)
            xs.append(xi)
            labs.append(f"{dE}\nlayer {j}")
            xi += 1
        xi += 0.5
    ax.set_xticks(xs)
    ax.set_xticklabels(labs, fontsize=7)
    ax.set_ylabel("lines of D_j")
    ax.set_title("(f) label diagonal per layer", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    style(ax)


fig, axs = plt.subplots(2, 3, figsize=(15, 8.6))
stacked(axs[0, 0], "nt", "sum", "two-qutrit gates (SUM)", "(a) one pair term, near-term")
stacked(axs[0, 1], "ft", "T", "T count (MBU branch)", "(b) one pair term, FT (MBU)")
frames(axs[0, 2])
per_step(axs[1, 0], "c5h nt", "c5j nt", "sum", "SUM per step", "(d) per Trotter step, near-term")
per_step(axs[1, 1], "c5h mbu", "c5j mbu", "T", "T per step", "(e) per Trotter step, FT (MBU)")
label_lines(axs[1, 2])
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c5j.{ext}"), dpi=150)
print("wrote c5j.png/.pdf")
