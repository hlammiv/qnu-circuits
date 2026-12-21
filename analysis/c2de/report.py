"""Collect analysis/c2de results into c2de.json, print the RESULTS tables and
draw c2de.png / c2de.pdf.

  python3 analysis/c2de/report.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GR = [("z3-flux", "11"), ("z4-flux", "20"), ("z3-full", "28")]
BOUND = {"11": 12, "20": 26, "28": 38}       # all-function bound, rows_lower_bound(3M, 5)
C = {"ink": "#191919", "ink2": "#666666", "s1": "#257de0", "s2": "#f47230", "s3": "#00b894",
     "s4": "#f2a600"}


def load(fn):
    return json.load(open(fn)) if os.path.exists(fn) else {}


def main():
    c2d = load(os.path.join(HERE, "c2d.json"))
    parts = {os.path.basename(f)[:-5]: load(f) for f in glob.glob(os.path.join(HERE, "parts", "*.json"))}
    out = {"c2d": c2d, "parts": parts}
    # ---- C2d: SUM per D (monotone over nested spans: V1prod <= V3 <= V4 <= ALL)
    print("\n## C2d: SUM of one D(t) (closed pivot walks, no ancillas)\n")
    print("| modes | C2 walk (all functions) | bound (all functions) | annealed, all functions | V4 (all t, Params) | V3 (m2_shift = 0) | one Params set | k_min forms (exhaustive) |")
    print("|---|---|---|---|---|---|---|---|")
    tab = {}
    for g, m in GR:
        w = c2d.get("walk", {}).get(m, {})
        if not w:
            continue
        a = w["ALL"]["sum"]
        v4 = min(w["V4"]["sum"], a)
        v3 = min(w["V3"]["sum"], v4)
        v1 = min(w["V1prod"]["sum"], v3)
        ex = c2d.get("exhaust", {}).get(m, {})
        km = ex.get("V1prod", {}).get("k_min", "-")
        tab[m] = dict(c2=w["ALL"]["c2_walk"], all=a, V4=v4, V3=v3, V1=v1, bound=BOUND[m])
        print(f"| {m} | {w['ALL']['c2_walk']} | {BOUND[m]} | {a} | **{v4}** | {v3} | {v1} | {km} |")
    out["c2d_table"] = tab
    # ---- C2e boundary
    print("\n## C2e: one merged boundary (Phi^dag or Phi with D, dE_tol = 0.3, NT census)\n")
    print("| modes | side | separate SUM / units | merged all / V4 (no free) | merged all / V4 (free forms) | free forms | extra walk SUM (V4, free) |")
    print("|---|---|---|---|---|---|---|")
    bnd = {}
    for g, m in GR:
        b = parts.get(f"boundary_{g}", {}).get("0.3")
        if not b:
            continue
        for side in ("Phi^dag", "Phi"):
            sep = (b[side]["sum"] + b["D_c2"]["sum"], b[side]["units_ii"] + b["D_c2"]["units_ii"])
            f = lambda k: f"{b[k]['sum']} / {b[k]['units_ii']}"
            r = b[f"{side}/V4/free"]
            bnd[f"{m}/{side}"] = dict(separate=sep, merged=(r["sum"], r["units_ii"]),
                                     walk_sum=r["walk_sum"])
            print(f"| {m} | {side} | {sep[0]} / {sep[1]} | {f(side + '/all/nofree')} ; {f(side + '/V4/nofree')} | "
                  f"{f(side + '/all/free')} ; **{f(side + '/V4/free')}** | {r['n_free']} | {r['walk_sum']} |")
    out["boundary_table"] = bnd
    # ---- steps
    print("\n## Per-step census (order 2, layers-cyclic, dt = 0.1)\n")
    print("| modes | N | dE_tol | mode | base SUM / T / units | c2d | c2e | c2e-p | saving c2e | verified (max err) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    steps = []
    for g, m in GR:
        for fn in sorted(k for k in parts if k.startswith(f"step_{g}_")):
            N = int(fn.split("_N")[1].split("_")[0])
            dE = float(fn.rsplit("_", 1)[1])
            p = parts[fn]
            for mode in ("nt", "ft"):
                if f"{mode}/base" not in p:
                    continue
                cell = lambda v: (f"{p[f'{mode}/{v}']['per_step']['sum']:g} / {p[f'{mode}/{v}']['per_step']['T']:g} / "
                                  f"{p[f'{mode}/{v}']['per_step']['units_ii']:g}") if f"{mode}/{v}" in p else "-"
                b = p[f"{mode}/base"]["per_step"]
                e = p.get(f"{mode}/c2e", {}).get("per_step")
                errs = [p[k]["err"] for k in p if k.startswith(mode) and "err" in p[k]]
                sv = "-"
                if e:
                    sv = (f"{b['sum'] - e['sum']:g} SUM ({100 * (b['sum'] - e['sum']) / b['sum']:.1f}%), "
                          f"{b['units_ii'] - e['units_ii']:g} units ({100 * (b['units_ii'] - e['units_ii']) / b['units_ii']:.1f}%)")
                    steps.append(dict(m=m, N=N, dE=dE, mode=mode, base=b, c2e=e,
                                      c2d=p.get(f"{mode}/c2d", {}).get("per_step")))
                print(f"| {m} | {N} | {dE:g} | {mode.upper()} | {cell('base')} | {cell('c2d')} | {cell('c2e')} | "
                      f"{cell('c2e-p')} | {sv} | {max(errs):.1e} |" if errs else
                      f"| {m} | {N} | {dE:g} | {mode.upper()} | {cell('base')} | {cell('c2d')} | {cell('c2e')} | "
                      f"{cell('c2e-p')} | {sv} | census only |")
    out["steps"] = steps
    json.dump(out, open(os.path.join(HERE, "c2de.json"), "w"), indent=1, default=float)
    plot(tab, steps)


def plot(tab, steps):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": C["ink2"], "axes.labelcolor": C["ink"],
                         "xtick.color": C["ink2"], "ytick.color": C["ink2"]})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.3]})
    ms = [m for _, m in GR if m in tab]
    ser = [("c2", "C2 walk (all functions)", C["s1"]), ("V4", "C2d walk, span V4", C["s2"]),
           ("V1", "C2d walk, one Params set", C["s3"])]
    w = 0.26
    for i, (k, lab, col) in enumerate(ser):
        xs = [j + (i - 1) * w for j in range(len(ms))]
        ys = [tab[m][k] for m in ms]
        a1.bar(xs, ys, w - 0.03, color=col, label=lab)
        for x, y in zip(xs, ys):
            a1.text(x, y + 0.5, f"{y}", ha="center", va="bottom", fontsize=7, color=C["ink"])
    for j, m in enumerate(ms):
        a1.plot([j - 1.5 * w, j + 1.5 * w], [tab[m]["bound"]] * 2, color=C["ink"], lw=1, ls="--")
    a1.plot([], [], color=C["ink"], lw=1, ls="--", label="bound for all-function walks")
    a1.set_xticks(range(len(ms)), [f"{m} modes" for m in ms])
    a1.set_ylabel("SUM gates per D(t)")
    a1.set_title("(a) C2d: kinetic diagonal, one register", loc="left", fontsize=9)
    a1.legend(frameon=False, fontsize=7, loc="upper left")
    a1.spines[["top", "right"]].set_visible(False)
    a1.set_ylim(0, 48)
    sel = [s for s in steps if s["dE"] == 0.3]
    sel.sort(key=lambda s: (int(s["m"]), s["N"], s["mode"]))
    labels = sorted({(int(s["m"]), s["N"]) for s in sel})
    for i, (mode, key, lab, col) in enumerate((("nt", "sum", "NT: SUM", C["s1"]),
                                               ("ft", "units_ii", "FT: rotation units", C["s2"]))):
        xs, ys = [], []
        for j, (m, N) in enumerate(labels):
            s = next((s for s in sel if int(s["m"]) == m and s["N"] == N and s["mode"] == mode), None)
            if s is None:
                continue
            xs.append(j + (i - 0.5) * 0.38)
            ys.append(100 * (s["base"][key] - s["c2e"][key]) / s["base"][key])
        a2.bar(xs, ys, 0.35, color=col, label=lab)
        for x, y in zip(xs, ys):
            a2.text(x, y + 0.03, f"{y:.1f}", ha="center", va="bottom", fontsize=7, color=C["ink"])
    a2.set_xticks(range(len(labels)), [f"{m} modes\nN = {N}" for m, N in labels])
    a2.set_ylabel("saving per Trotter step (%)")
    a2.set_ylim(0, 1.2)
    a2.set_title("(b) C2e: kinetic merged into the pair terms, (B), dE_tol = 0.3", loc="left", fontsize=9)
    a2.legend(frameon=False, fontsize=7, loc="upper left")
    a2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"c2de.{ext}"), dpi=160)


if __name__ == "__main__":
    main()
