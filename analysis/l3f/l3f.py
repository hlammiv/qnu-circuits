"""L3f: the qutrit phase-gradient (PG) rotation synthesis assumed by L3, built
(qnu/phasegrad.py), verified and counted; then L3's FT totals re-evaluated.

Sections (default: all), from the qnu-circuits root:

  build   build every PG rotation for b = 2..8, verify b = 2..7 by exact sparse
          simulation (deferred-measurement form) on |x>|Phi_b>, x = 0, 1, 2:
          implemented phases exact, Phi unchanged, ancillas clean; T and
          T-depth on the executed branch (both outcomes).  Single-level
          phases: mean T over random angles (zero digits are dropped).
          Non-diagonal: D F D F ... decomposition success on Haar-random U.
  model   T per rotation and per L3 unit vs delta; L3's LB / PG / MP models.
  totals  L3's totals (l3.json: per-step census, step counts, prep) re-run
          with the built PG models.

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 1800 \\
      python3 -W ignore analysis/l3f/l3f.py > analysis/l3f/l3f.out'

Writes l3f.json.  No change to analysis/l3.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "l3f.json")

from qnu import phasegrad as PG  # noqa: E402
from qnu import ftmbu as FM  # noqa: E402
from qnu import twirl as TW  # noqa: E402
from qnu import stateprep as SP  # noqa: E402

LOG3 = math.log(3)
C_Z9 = 39
N_ND = 5          # PG rotations per non-diagonal gate (worst case; 4 for ~87% of Haar U)


def verify(C, L, b, phases):
    gr, ga = PG.gradient_vector(b)
    rows, amps, tags = [], [], []
    for x in range(3):
        for r_, a_ in zip(gr, ga):
            row = np.zeros(L.k, dtype=np.int64)
            row[L.x] = x
            row[L.phi] = r_
            rows.append(row)
            amps.append(a_)
            tags.append(x)
    rows = np.array(rows)
    R, A, Tg = SP.sim_sparse(C, rows, np.array(amps), np.array(tags))
    err = 0.0
    for x in range(3):
        d = {}
        for row, a in zip(map(tuple, R[Tg == x]), A[Tg == x]):
            d[row] = d.get(row, 0) + a
        ref = {tuple(r): a * np.exp(1j * phases[x]) for r, a, t in zip(rows, amps, tags) if t == x}
        for k in set(d) | set(ref):
            err = max(err, abs(d.get(k, 0) - ref.get(k, 0)))
    return err


def census(C):
    c1, c2 = TW.census(FM.realize(C, 1)), TW.census(FM.realize(C, 2))
    assert c1["T"] == c2["T"]
    return c1


def section_build(R):
    rng = np.random.default_rng(2026)
    rows = []
    for b in range(2, 9):
        L = PG.layout(b)
        for mbu in (True, False):
            Ts, Td, errs, dr = set(), 0, [], []
            for _ in range(3):
                ph = rng.uniform(0, 2 * np.pi, 3)
                C, info = PG.pg_rotation(ph, L, mbu=mbu, skip_zero=False)
                c = census(C)
                assert c["T"] == PG.t_count_formula(b, mbu=mbu, need_s=info["need_s"])
                Ts.add(PG.t_count_formula(b, mbu=mbu))      # need_s = False (rare) is 3/6 T less
                Td = max(Td, c["t_depth"])
                dr.append(info["delta"] / PG.delta_bound(b))
                if b <= 7:
                    errs.append(verify(C, L, b, info["phases_impl"]))
            assert len(Ts) == 1
            T = Ts.pop()
            assert T == PG.t_count_formula(b, mbu=mbu), (b, mbu, T)
            r = {"b": b, "mbu": mbu, "T": T, "T_formula": PG.t_count_formula(b, mbu=mbu),
                 "t_depth": Td, "qutrits_incl_target": L.k, "max_sim_err": max(errs) if errs else None,
                 "delta_over_bound_max": max(dr), "delta_bound": PG.delta_bound(b)}
            rows.append(r)
            print(f"build b={b} mbu={mbu}: T {T} (formula {r['T_formula']}), T-depth {Td}, "
                  f"qutrits {L.k}, sim err {r['max_sim_err']}, delta/bound {max(dr):.3f}", flush=True)
    # single-level phases (zero addend digits dropped)
    single = []
    for b in range(3, 11):
        L = PG.layout(b)
        Ts, dr, errs = [], [], []
        for i in range(40):
            ph = np.zeros(3)
            ph[i % 3] = rng.uniform(0, 2 * np.pi)
            C, info = PG.pg_rotation(ph, L)
            Ts.append(census(C)["T"])
            dr.append(info["delta"] / PG.delta_bound(b, "single"))
            if b <= 5 and i < 6:
                errs.append(verify(C, L, b, info["phases_impl"]))
        single.append({"b": b, "T_mean": float(np.mean(Ts)), "T_min": min(Ts), "T_max": max(Ts),
                       "T_worst_formula": PG.t_count_formula(b), "delta_over_bound_max": max(dr),
                       "max_sim_err": max(errs) if errs else None})
        print(f"single b={b}: T mean {np.mean(Ts):.1f} min {min(Ts)} max {max(Ts)} "
              f"(worst {PG.t_count_formula(b)}), delta/bound {max(dr):.3f}", flush=True)
    bb = np.array([s["b"] for s in single], float)
    fit = np.polyfit(bb, [s["T_mean"] for s in single], 1)
    # prep
    prep = [{"b": b, **PG.prep_counts(b)} for b in (3, 10, 22, 30)]
    # non-diagonal: D F D ... F D decompositions of Haar-random U
    from scipy.stats import unitary_group
    nd = {}
    for n_diag in (4, 5):
        ok = 0
        g = np.random.default_rng(7)
        ntr = 40
        for t in range(ntr):
            U = unitary_group.rvs(3, random_state=g)
            ok += PG.df_decompose(U, n_diag, restarts=60, seed=t) is not None
        nd[str(n_diag)] = {"success": ok, "trials": ntr}
        print(f"nondiag: D(FD)^{n_diag - 1}: exact for {ok}/{ntr} Haar-random U", flush=True)
    R["build"] = {"rows": rows, "single": single, "single_mean_fit": list(map(float, fit)),
                  "prep": prep, "nondiag_decomp": nd,
                  "adders_forward_T": {"C1 exact (72n-144)": "72n-144", "ftmbu exact": "48n-96",
                                       "ftmbu MBU": "24n-42", "PG exact": "48b-108", "PG MBU": "24b-54"}}


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
def c_L3(model, delta):
    L3 = math.log(1 / delta) / LOG3
    if model == "LB":
        return 8 * math.log(1 / delta) / math.log(6)
    if model == "PG":
        return 72 * math.ceil(L3) - 144
    if model == "MP":
        return 624 * L3
    raise ValueError(model)


def T_rot(delta, kind="general"):
    return PG.t_per_rotation(delta, kind)


def section_model(R):
    rows = []
    for lg in np.arange(0.5, 16.01, 0.25):
        d = 10.0 ** -lg
        bg, bs = PG.b_for_delta(d), PG.b_for_delta(d, "single")
        rows.append({"log10_inv_delta": float(lg), "delta": d, "b_general": bg, "b_single": bs,
                     "T_general": T_rot(d), "T_single": T_rot(d, "single"),
                     "per_unit_single": T_rot(d, "single"), "per_unit_general": T_rot(d) / 2,
                     "per_unit_nondiag": N_ND * T_rot(d) / 2,
                     **{f"L3_{m}": c_L3(m, d) for m in ("LB", "PG", "MP")}})
    R["model"] = rows
    print("\n log10(1/d)  b_g b_s  T_gen T_sing | per unit: single general nondiag | L3 LB PG MP")
    for r in rows:
        if float(r["log10_inv_delta"]).is_integer():
            print(f" {r['log10_inv_delta']:5.0f} {r['b_general']:7d} {r['b_single']:3d} {r['T_general']:6d} "
                  f"{r['T_single']:6d} | {r['per_unit_single']:6d} {r['per_unit_general']:7.1f} "
                  f"{r['per_unit_nondiag']:7.1f} | {r['L3_LB']:6.0f} {r['L3_PG']:6.0f} {r['L3_MP']:7.0f}")


# ---------------------------------------------------------------------------
# L3 totals re-run
# ---------------------------------------------------------------------------
KEYMAP = {"(A) 11": "A11", "(A) 20": "A20", "(B) 11 walk": "B11", "(B) 11 flagsq": "B11q",
          "(B) 20": "B20", "(B) 28": "B28"}


def teq_built(ft, n, prepT, eps, n_nd=N_ND, per_unit=False):
    """T-equivalents with the built PG rotations.  per_unit: L3's units_ii, each
    unit priced as one general PG rotation (drop-in for c(delta)).  Otherwise
    per kind: single -> 1 single-level rotation, general -> 1 general,
    nondiag -> n_nd general.  delta = eps / (total rotations), as L3.
    The one-time Phi_b preparation (b - 2 special-form rotations) is added at
    L3's MP price (conservative) and its error is counted in the budget."""
    if per_unit:
        Rg, Rs = ft["units_ii"], 0
    else:
        Rg, Rs = ft["general"] + n_nd * ft["nondiag"], ft["single"]
    tot_rot = n * (Rg + Rs)
    delta = eps / (tot_rot + 40)          # + Phi prep rotations (b - 2 <= 40)
    Tg, Ts = T_rot(delta), T_rot(delta, "single")
    b = PG.b_for_delta(delta)
    phi = (b - 2) * c_L3("MP", delta) + 1
    tot = n * (ft["T"] + C_Z9 * ft["zeta9"] + Rg * Tg + Rs * Ts) + prepT + phi
    return tot, delta, b, Tg, Ts, phi


def section_totals(R):
    L3 = json.load(open(os.path.join(HERE, "..", "l3", "l3.json")))["tables"]
    ext = {r["N"]: r for r in L3["L3b"]["rows"]}
    # (A) 20 is extrapolated without a kind split: use the split (by units)
    # of its measured N = 3 step
    a20 = [r for r in L3["L3a"] if r["case"].startswith("(A) 20") and r["N"] == 3][0]
    split = {k: a20[f"ft_{k}"] / a20["ft_units_ii"] for k in ("single", "general", "nondiag")}
    out = []
    maxdev = 0.0
    for t in L3["totals"]:
        e = ext[t["N"]]
        ft = dict(e[KEYMAP[t["case"]] + "_ft"])
        if "single" not in ft:
            ft.update({k: ft["units_ii"] * v for k, v in split.items()})
        prepT = e["antisym"]["T"]
        n, eps = t["n_steps"], t["eps"]
        # reproduce L3's PG total from the same inputs
        U = n * ft["units_ii"]
        d = eps / U
        rep = n * (ft["T"] + C_Z9 * ft["zeta9"] + c_L3("PG", d) * ft["units_ii"]) + prepT
        maxdev = max(maxdev, abs(rep - t["Teq_PG"]) / t["Teq_PG"])
        row = {"case": t["case"], "N": t["N"], "eps": eps, "n_steps": n,
               "Teq_LB": t["Teq_LB"], "Teq_PG_L3": t["Teq_PG"], "Teq_MP": t["Teq_MP"],
               "units_ii": ft["units_ii"], "single": ft["single"], "general": ft["general"],
               "nondiag": ft["nondiag"]}
        for name, kw in (("PGb_unit", {"per_unit": True}), ("PGb_kind5", {}), ("PGb_kind4", {"n_nd": 4})):
            tot, delta, b, Tg, Ts, phi = teq_built(ft, n, prepT, eps, **kw)
            row[f"Teq_{name}"] = tot
            row[f"delta_{name}"] = delta
            row[f"b_{name}"] = b
            row[f"Tgen_{name}"] = Tg
            row[f"Tsingle_{name}"] = Ts
            row[f"phi_prep_{name}"] = phi
        out.append(row)
    R["totals"] = {"rows": out, "reproduce_L3_PG_max_rel_dev": maxdev, "A20_kind_split_from_N3": split}
    print(f"\nL3 PG totals reproduced from l3.json inputs: max rel. dev {maxdev:.1e}")
    print("\ncase            N  eps    n   | LB      PG(L3)  PGb/unit PGb/kind5 PGb/kind4 MP      | b  T_gen T_single")
    for r in out:
        if r["N"] in (4, 16) and r["eps"] == 1e-3 or (r["N"] == 4 and r["eps"] == 1e-2):
            print(f"{r['case']:15s} {r['N']:2d} {r['eps']:.0e} {r['n_steps']:4d} | {r['Teq_LB']:.2e} "
                  f"{r['Teq_PG_L3']:.2e} {r['Teq_PGb_unit']:.2e} {r['Teq_PGb_kind5']:.2e} "
                  f"{r['Teq_PGb_kind4']:.2e} {r['Teq_MP']:.2e} | {r['b_PGb_kind5']} "
                  f"{r['Tgen_PGb_kind5']} {r['Tsingle_PGb_kind5']}")
    # (A) vs (B) at N = 4, eps 1e-3
    pick = {(r["case"], r["N"], r["eps"]): r for r in out}
    ratio = {}
    for m in ("Teq_LB", "Teq_PG_L3", "Teq_PGb_unit", "Teq_PGb_kind5", "Teq_PGb_kind4", "Teq_MP"):
        ratio[m] = pick[("(A) 11", 4, 1e-3)][m] / pick[("(B) 11 walk", 4, 1e-3)][m]
    R["totals"]["A_over_B11walk_N4_eps1e-3"] = ratio
    print("\n(A) 11 / (B) 11 walk at N = 4, eps = 1e-3:", {k: round(v, 1) for k, v in ratio.items()})


def main(argv):
    secs = argv[1:] or ["build", "model", "totals"]
    R = json.load(open(OUT)) if os.path.exists(OUT) else {}
    t0 = time.time()
    for s in secs:
        {"build": section_build, "model": section_model, "totals": section_totals}[s](R)
        with open(OUT, "w") as f:
            json.dump(R, f, indent=1, sort_keys=True)
    print(f"\n# done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv)
