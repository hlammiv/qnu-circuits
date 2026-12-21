"""ANU: antineutrino sector checks and census (see RESULTS.md).

Run from the repo root:  python3 analysis/anu/anu_checks.py
Writes analysis/anu/{summary.json, census.csv, anu_fig.pdf, anu_fig.png}.
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from qnu import grid, weights  # noqa: E402
from qnu import hamiltonians as HM  # noqa: E402
from qnu import antinu as AN  # noqa: E402

out = {}
t0 = time.time()

# --------------------------------------------------------------- 1. second-quantized checks
GR = {"2d_4_flux": grid.modes(2, True), "2d_12_full": grid.modes(2, False), "2d_11_flux": grid.modes(3, True),
      "3d_6_full": grid.modes(1, False, d=3), "3d_10_flux": grid.modes(2, True, d=3)}
P = HM.Params(mu=0.37)
sq = {}
for name, modes in GR.items():
    fl = AN.field_level_terms(modes, P.mu)
    csy = AN.csy_appB_terms(modes, P.mu, nf=3)
    fq = AN.firstq_terms(modes, P)
    nc = AN.field_level_terms(modes, 1.0, number_conserving=False)
    rep = AN.onshell_report(nc, modes)
    nb = {k: v for k, v in fl.items() if any(o[1] == 1 for o in k) and any(o[1] == 0 for o in k)}
    sq[name] = {"modes": len(modes), "n_terms": len(fl), "n_nunubar_terms": len(nb),
                "field_vs_csy": AN.diff_terms(fl, csy), "csy_vs_firstq": AN.diff_terms(csy, fq),
                "number_changing": rep}
    print(name, sq[name], flush=True)
out["second_quantized"] = sq

# --------------------------------------------------------------- 2. census
CEN = {"11 flux": grid.modes(3, True), "20 flux": grid.modes(4, True),
       "28 full": grid.modes(3, False), "35 flux": grid.modes(5, True),
       "3d 10 flux": grid.modes(2, True, d=3), "3d 32 full": grid.modes(2, False, d=3)}
rows = []
spectra = {}
for name, modes in CEN.items():
    for tol in (None, 0.0, 0.3):
        c = AN.cost_census(modes, dE_tol=tol)
        c.update(grid=name, dE_tol="A" if tol is None else tol)
        rows.append(c)
        print(name, tol, c, flush=True)
    bl = AN.nubar_blocks(modes)
    spectra[name] = [(b.size, b.rank, [float(x) for x in b.evals]) for b in bl]
keys = ["grid", "dE_tol", "nn_blocks", "nn_W_angles", "nn_middle", "nb_blocks", "nb_terms",
        "nb_max_rank", "nb_max_pos", "nb_max_neg", "nb_max_block", "nb_W_angles", "nb_middle",
        "nb_rank_hist"]
with open(os.path.join(HERE, "census.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(keys)
    for r in rows:
        w.writerow([r[k] for k in keys])
out["census"] = rows

# --------------------------------------------------------------- 3. eigenvalue scale vs nu-nu
m11 = CEN["11 flux"]
lam_nn = [b.lam for b in weights.z_blocks(m11) if not b.null]
ev_nb = [x for _, _, e in spectra["11 flux"] for x in e]
out["scale_11"] = {"nn_lambda_max": max(lam_nn), "nn_lambda_sum": sum(lam_nn),
                   "nb_eval_max": max(ev_nb), "nb_eval_min": min(ev_nb),
                   "nb_trace": sum(ev_nb),
                   "nb_frobenius2": sum(x * x for x in ev_nb),
                   "nn_frobenius2": sum(x * x for x in lam_nn)}
print(out["scale_11"], flush=True)

# --------------------------------------------------------------- 4. dynamics illustration
# one nu_e + one nubar_e (mixing on, CSY-like couplings), nf_active = 3 vs 2
Pd = HM.Params.csy(Tbar=10.0)              # mu = 0.1, two-flavor vacuum term, tau decoupled
M = len(m11)
n = 3 * M
iz = m11.index((1, -2))
iw = m11.index((2, 2))
psi0 = np.zeros(n * n, complex)
psi0[(0 * M + iz) * n + 0 * M + iw] = 1.0
ts = np.linspace(0, 40, 161)
dyn = {}
for nfa in (3, 2):
    H = AN.H_one_one(m11, Pd, nf_active=nfa).tocsc()
    S = spla.expm_multiply(-1j * H, psi0, start=0, stop=ts[-1], num=len(ts), endpoint=True)
    pr = np.abs(S) ** 2
    pr = pr.reshape(len(ts), 3, M, 3, M)
    dyn[nfa] = {"P_nu_e": pr[:, 0].sum(axis=(1, 2, 3)).tolist(),
                "P_nu_tau": pr[:, 2].sum(axis=(1, 2, 3)).tolist(),
                "P_kin_moved": (1 - pr[:, :, iz, :, iw].sum(axis=(1, 2))).tolist()}
# nu-nu comparison: nu_e(1,-2) nu_e(2,2), antisymmetrised
Hn = HM.H_full(m11, Pd).tocsc()
a, b = 0 * M + iz, 0 * M + iw
psin = np.zeros(n * n, complex)
psin[a * n + b] = 1 / math.sqrt(2)
psin[b * n + a] = -1 / math.sqrt(2)
Sn = spla.expm_multiply(-1j * Hn, psin, start=0, stop=ts[-1], num=len(ts), endpoint=True)
prn = (np.abs(Sn) ** 2).reshape(len(ts), 3, M, 3, M)
dyn["nunu"] = {"P_nu_e": (0.5 * (prn[:, 0].sum(axis=(1, 2, 3)) + prn[:, :, :, 0].sum(axis=(1, 2, 3)))).tolist(),
               "P_kin_moved": (1 - prn[:, :, iz, :, iw].sum(axis=(1, 2)) - prn[:, :, iw, :, iz].sum(axis=(1, 2))).tolist()}
out["dynamics"] = {"t": ts.tolist(), "params": "Params.csy(Tbar=10)", "init": "nu_e(1,-2) + nubar_e(2,2)",
                   **{str(k): v for k, v in dyn.items()}}
out["elapsed_s"] = time.time() - t0
with open(os.path.join(HERE, "summary.json"), "w") as fh:
    json.dump(out, fh, indent=1, default=str)

# --------------------------------------------------------------- figure
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C_NN, C_NB, C_3 = "#257de0", "#f47230", "#00b894"
INK2 = "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": "#191919",
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))

# (a) block rank vs block size (11, 28)
for name, mk in (("11 flux", "o"), ("28 full", "s")):
    sz = np.array([s for s, r, _ in spectra[name] if r > 0])
    rk = np.array([r for s, r, _ in spectra[name] if r > 0])
    jit = (np.random.default_rng(0).random(len(rk)) - 0.5) * 0.25
    ax[0].scatter(sz, rk + jit, s=16, marker=mk, facecolor="none", edgecolor=C_NB, lw=1.2,
                  label=f"$\\nu\\bar\\nu$, {name}")
ax[0].axhline(1, color=C_NN, lw=2, label="$\\nu\\nu$ (every block)")
ax[0].set_xlabel("ordered pairs in $\\mathbf{Z}$ block")
ax[0].set_ylabel("rank of block")
ax[0].set_yticks([1, 2, 3, 4])
ax[0].set_title("(a) rank per total-momentum block", loc="left")
ax[0].legend(frameon=False, fontsize=8)

# (b) signed eigenvalues on 11 modes
xs, ys = [], []
for k, (_, _, e) in enumerate(spectra["11 flux"]):
    for x in e:
        xs.append(k); ys.append(x)
ys = np.array(ys)
ax[1].scatter(np.array(xs)[ys > 0], ys[ys > 0], s=14, color=C_NB, label="$\\nu\\bar\\nu$ eigenvalue > 0")
ax[1].scatter(np.array(xs)[ys < 0], ys[ys < 0], s=14, facecolor="none", edgecolor=C_NB, lw=1.2,
              label="$\\nu\\bar\\nu$ eigenvalue < 0")
blz = [b.Z for b in AN.nubar_blocks(m11)]
lz = {b.Z: b.lam for b in weights.z_blocks(m11)}
ax[1].scatter(range(len(blz)), [lz[Z] if lz[Z] > 0 else np.nan for Z in blz], s=10, marker="_",
              color=C_NN, label="$\\nu\\nu$ $\\lambda_{\\mathbf{Z}}$")
ax[1].axhline(0, color=INK2, lw=0.6)
ax[1].set_xlabel("$\\mathbf{Z}$ block (11 modes, sorted)")
ax[1].set_ylabel("eigenvalue of $K_{\\mathbf{Z}}$ / $G_{\\mathbf{Z}}$")
ax[1].set_title("(b) spectra, 11-mode grid", loc="left")
ax[1].legend(frameon=False, fontsize=8)

# (c) cost proxies: W angles relative to nu-nu
names = ["11 flux", "20 flux", "28 full", "35 flux"]
xa = np.arange(len(names))
for j, (tol, lab) in enumerate(((None, "(A)"), (0.3, "(B) 0.3"))):
    rr = [next(r for r in rows if r["grid"] == g and r["dE_tol"] == ("A" if tol is None else tol))
          for g in names]
    ratio_W = [r["nb_W_angles"] / max(r["nn_W_angles"], 1) for r in rr]
    ratio_M = [r["nb_middle"] / r["nn_middle"] for r in rr]
    ax[2].bar(xa + (j - 0.5) * 0.38, ratio_W, width=0.36, color=[C_NB, C_3][j],
              label=f"W angles {lab}")
    ax[2].plot(xa + (j - 0.5) * 0.38, ratio_M, "_", color="#191919", ms=14, mew=2,
               label="middle phases" if j == 1 else None)
ax[2].set_xticks(xa)
ax[2].set_xticklabels(names)
ax[2].set_ylim(0, 11)
ax[2].set_ylabel("$\\nu\\bar\\nu$ / $\\nu\\nu$ per pair term")
ax[2].set_title("(c) cost proxies per pair term", loc="left")
ax[2].legend(frameon=False, fontsize=8)

# (d) dynamics
ax[3].plot(ts, dyn[3]["P_nu_tau"], color=C_NB, lw=2, label="$P(\\nu_\\tau)$, 3-flavor annihilation")
ax[3].plot(ts, dyn[2]["P_nu_tau"], color=C_NB, lw=2, ls=":", label="$P(\\nu_\\tau)$, CSY 2-flavor")
ax[3].plot(ts, dyn[3]["P_kin_moved"], color=C_3, lw=2, label="$\\nu\\bar\\nu$ left initial modes")
ax[3].plot(ts, dyn["nunu"]["P_kin_moved"], color=C_NN, lw=2, label="$\\nu\\nu$ left initial modes")
ax[3].set_xlabel("$t$ [$L/2\\pi$]  (Params.csy, $\\bar T=10$)")
ax[3].set_ylabel("probability")
ax[3].set_title("(d) $\\nu_e(1,-2)+\\bar\\nu_e(2,2)$, 11 modes", loc="left")
ax[3].set_ylim(0, 1.45)
ax[3].legend(frameon=False, fontsize=7, loc="upper center", ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "anu_fig.pdf"))
fig.savefig(os.path.join(HERE, "anu_fig.png"), dpi=150)
print("done", time.time() - t0)
