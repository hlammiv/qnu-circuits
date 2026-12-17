"""L3e5 summary: parts/*.json -> l3e5.json (tables, max-over-states K, fits) and l3e5.png / .pdf.

  python3 analysis/l3e5/summary.py
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "parts")
CHAIN = [(1, -1), (1, 0), (1, 1), (3, 0), (2, 0), (2, 1), (2, -1), (1, 2)]
ALT = {5: [(1, -1), (1, 0), (1, 1), (2, -1), (2, 1)],
       6: [(1, -1), (1, 0), (1, 1), (3, 0), (2, -1), (2, 1)],
       7: [(1, -2), (1, -1), (1, 0), (1, 1), (1, 2), (2, 0), (3, 0)]}


def label(N, modes):
    m = sorted(tuple(x) for x in modes)
    if m == sorted(CHAIN[:N]):
        return "chain"
    if N in ALT and m == sorted(ALT[N]):
        return "second"
    return ""


def load(pat):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(PARTS, pat)))]


prod = load("prod_*.json")
base = [d for d in prod if not d.get("dropped_pair_blocks") and d["cycle"] == "layers-cyclic"]
survey = {}
for d in base:
    if d["dt"] == 0.2:
        survey.setdefault(d["N"], []).append(d)
res = dict(conventions=dict(mu=0.3, dm21=0.3, dm31=1.0, t=6, order=2, cycle="layers-cyclic", dE_tol=0.3,
                            K="err_A(6)/dt^2 at dt = 0.2 (survey)",
                            K_phasefixed="min over a global phase of ||e^{i phi} P_A psi(6) - psi_exact(6)|| / dt^2"))
stats = {}
for N, ds in sorted(survey.items()):
    K = np.array([d["K"] for d in ds])
    Kp = np.array([d["K_phasefixed"] for d in ds])
    imax, ipmax = int(K.argmax()), int(Kp.argmax())
    stats[N] = dict(n_states=len(ds), K_max=float(K.max()), K_median=float(np.median(K)), K_min=float(K.min()),
                    K_max_modes=ds[imax]["modes"], Kpf_max=float(Kp.max()), Kpf_median=float(np.median(Kp)),
                    Kpf_max_modes=ds[ipmax]["modes"],
                    l3e_states={label(N, d["modes"]): dict(K=d["K"], K_phasefixed=d["K_phasefixed"],
                                                           rank_from_top=int((K > d["K"]).sum()) + 1)
                                for d in ds if label(N, d["modes"])})
res["survey_stats"] = {str(N): s for N, s in stats.items()}
res["runs"] = [dict(N=d["N"], modes=d["modes"], Z=d["Z"], dt=d["dt"], cycle=d["cycle"], K=d["K"],
                    K_phasefixed=d["K_phasefixed"], leak=d["leak"], phase_rate=d["curve"][-1]["phase"] / d["dt"] ** 2 / 6,
                    dropped=d.get("dropped_pair_blocks", []), label=label(d["N"], d["modes"]))
               for d in prod if d["N"] >= 6 or d.get("dropped_pair_blocks") or d["dt"] != 0.2
               or label(d["N"], d["modes"]) or d["K"] > 5]
res["coll_A"] = [dict(N=d["N"], modes=d["modes"], K=d["K"], K_phasefixed=d["K_phasefixed"]) for d in load("collA_*.json")]
res["kv"] = [dict(N=d["N"], state=d["state"], K_KV=d["K_KV"]) for d in load("kv_*.json")]
# K = b N on the max over states (N = 5..7)
fits = {}
for key in ("K_max", "Kpf_max"):
    Ns = np.array(sorted(stats), float)
    Ks = np.array([stats[int(N)][key] for N in Ns])
    b = float((Ks * Ns).sum() / (Ns * Ns).sum())
    fits[key] = dict(N=Ns.astype(int).tolist(), K=Ks.tolist(), b=b,
                     max_rel_resid=float(np.abs(b * Ns / Ks - 1).max()), K16=16 * b, K32=32 * b)
res["fits_K_bN"] = fits
with open(os.path.join(HERE, "l3e5.json"), "w") as fh:
    json.dump(res, fh, indent=1)
for N, s in stats.items():
    print(N, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
print(json.dumps(fits, indent=0))

# ------------------------------------------------------------------ figure
INK, MUTED, GRIDC = "#191919", "#666666", "#e6e6e6"
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 9})


def style(ax):
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)


fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
rng = np.random.default_rng(0)
for ax, key, title in ((axs[0], "K", "(a) err_A as defined (incl. global phase)"),
                       (axs[1], "K_phasefixed", "(b) best global phase removed")):
    for N, ds in sorted(survey.items()):
        y = np.array([d[key] for d in ds])
        x = N + rng.uniform(-0.18, 0.18, len(y))
        ax.scatter(x, y, s=12, color=C1, alpha=0.55, lw=0, label="all-e Slater states" if N == 5 else None)
        for d in ds:
            lab = label(N, d["modes"])
            if lab:
                ax.scatter(N, d[key], s=42, marker="o" if lab == "chain" else "D", facecolor="white",
                           edgecolor=C2, lw=1.6, zorder=3,
                           label=("l3e chain state" if lab == "chain" else "l3e second state") if N == 5 else None)
    Ns = np.array(sorted(survey))
    ax.plot(Ns, [stats[N]["K_max" if key == "K" else "Kpf_max"] for N in Ns], color=INK, lw=1.2,
            label="max over states run")
    if key == "K":
        ax.plot([5, 7], [0.134 * 5, 0.134 * 7], color=MUTED, ls=":", lw=1.2, label="current L3 fit 0.134 N")
    ax.set_yscale("log")
    ax.set_xticks(Ns)
    ax.set_xlabel("N")
    ax.set_ylabel("K = err / δt²  (δt = 0.2)")
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    style(ax)
axs[0].legend(frameon=False, fontsize=7, loc="lower right")
# (c) err(t) for N = 7 runs
ax = axs[2]
cols = [C1, C2, C3, "#f2a600", "#ee7fac", "#008a17"]
k = 0
for d in prod:
    if d["N"] != 7 or d.get("dropped_pair_blocks") or d["cycle"] != "layers-cyclic" or d["dt"] != 0.2:
        continue
    t = [0] + [c["t"] for c in d["curve"]]
    col1 = [(1, -2), (1, -1), (1, 0), (1, 1), (1, 2)]
    ms = [tuple(x) for x in d["modes"]]
    lab = " ".join(f"({a},{b})" for a, b in ms if (a, b) not in col1)
    miss = [z for z in col1 if z not in ms]
    lab += (" [" + " ".join(f"({a},{b})" for a, b in miss) + "]") if miss else ""
    lab = ("second: " if label(7, d["modes"]) == "second" else "") + lab
    ax.plot(t, [0] + [c["errA"] / d["dt"] ** 2 for c in d["curve"]], color=cols[k], lw=2, label=f"{lab}")
    ax.plot(t, [0] + [c["errA_phasefixed"] / d["dt"] ** 2 for c in d["curve"]], color=cols[k], lw=1.2, ls="--")
    k += 1
ax.set_xlabel("t")
ax.set_ylabel("err(t) / δt²")
ax.set_title("(c) N = 7: err(t); dashed: phase removed", fontsize=9, color=INK, loc="left")
ax.legend(frameon=False, fontsize=7, title="modes besides column z_x = 1\n(missing column-1 modes in [ ])", title_fontsize=6)
style(ax)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l3e5.{ext}"), dpi=150)
