"""Trace values: numbers derived from committed analysis outputs that no output stores
directly, plus a few small recomputations with the existing analysis code.

Each key of values.json holds
  desc    what the value is (neutral description),
  value   the recomputed value(s),
  source  the files / keys (paths relative to analysis/) or code used,
  check   (optional) the value it is compared with, and ok = whether they agree.
values.out has one line per key (with FLAG where a check fails).

Run from the repo root (seconds to a few minutes, < 2 GB):
    python3 analysis/trace/values.py

Inputs: committed json / out / csv under analysis/ (and analysis/l3i/parts, which
l3cd reads).  Recomputed with repo code (no stored output had them):
  c1a adder table rows (qnu.arith, qnu.arith_bcrs, qnu.resources),
  c3 multiplexed FT gate with 2n reference controls (qnu.flavor),
  c9 |-> preparation by measurement (numpy; qnu.antisym, qnu.resources),
  c6h / l3cd pre-fix (A) 20 totals and the C6c-W per-step ratios (analysis/l3cd/l3cd.py,
  analysis/l3cd/derived.py, imported), l3e product-space sector size (qnu.grid).
"""
import ast
import csv
import importlib.util
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.dirname(HERE)
ROOT = os.path.dirname(AN)
sys.path.insert(0, ROOT)

OUT = {}


def J(rel):
    with open(os.path.join(AN, rel)) as f:
        return json.load(f)


def txt(rel):
    with open(os.path.join(AN, rel)) as f:
        return f.read()


def put(key, desc, value, source, check=None, note=None):
    rec = dict(desc=desc, value=value, source=source)
    if check is not None:
        rec["check"] = check
    if note:
        rec["note"] = note
    OUT[key] = rec


def chk(expected, ok, comment=None):
    d = dict(expected=expected, ok=bool(ok))
    if comment:
        d["comment"] = comment
    return d


def rng_(xs):
    xs = [float(x) for x in xs]
    return [min(xs), max(xs)]


def in_rng(x, lo, hi, tol=0.0):
    return lo - tol <= x <= hi + tol


def log_cross(Ns, ratios):
    """Log-log interpolated N where ratio first crosses 1 (either direction)."""
    for (n0, r0), (n1, r1) in zip(zip(Ns, ratios), zip(Ns[1:], ratios[1:])):
        if (r0 >= 1 > r1) or (r0 < 1 <= r1):
            return math.exp(math.log(n0) + (math.log(n1) - math.log(n0)) * math.log(r0)
                            / (math.log(r0) - math.log(r1)))
    return None


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(AN, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================ c7c
def c7c():
    S = J("c7c/structure.json")["cross"]
    nm = {}
    for r in S:
        nm.setdefault(r["N"], r["norm_mass"])
    with open(os.path.join(AN, "c7a", "plateaus_11.csv")) as f:
        pl = list(csv.DictReader(f))
    gaps = [float(r["hi"]) for r in pl if float(r["hi"]) <= 0.41]
    put("c7c.mass_norm_vs_class_gaps",
        "c7c: ||H_mass|| in the N = 2 / 3 test sectors against the first class gaps (plateau upper "
        "edges <= 0.41) of the 11-mode grid",
        dict(norm_H_mass={str(k): v for k, v in sorted(nm.items())}, class_gaps_11=gaps),
        ["c7c/structure.json cross[*].norm_mass", "c7a/plateaus_11.csv hi"],
        chk("0.72 / 1.08 vs 0.18-0.41",
            abs(nm[2] - 0.72) < 0.005 and abs(nm[3] - 1.08) < 0.005 and abs(gaps[0] - 0.18) < 0.005
            and abs(gaps[-1] - 0.41) < 0.005))


# ============================================================ c10, c10f, c10i
def c10():
    E = J("c10f/c10f.json")["combine"]["errors"]
    fam = defaultdict(list)
    per_case = {}
    for case, v in E.items():
        zs = sorted(v["err"], key=lambda z: int(z[1:]))
        r = [v["err"][a] / v["err"][b] for a, b in zip(zs, zs[1:])]
        per_case[case] = dict(zip([f"{a}/{b}" for a, b in zip(zs, zs[1:])], r))
        fam["-".join(case.split("-")[2:])].extend(r)
    famv = {k: dict(min=min(x), max=max(x), geomean=float(np.exp(np.mean(np.log(x)))), n=len(x))
            for k, x in sorted(fam.items())}
    f2 = famv["2D-flux"]
    put("c10f.err_ratio_per_unit_zmax",
        "c10f: truncation error of <n_e> (to the family's largest grid) divided by the error at "
        "z_max + 1, consecutive z_max, N = 2, 3, mu = 0.05, 0.3, per grid family",
        dict(families=famv, per_case=per_case),
        ["c10f/c10f.json combine/errors/<case>/err/z*"],
        chk("2D flux ~2x (1.3-3.1x); 2D full 2-5.5x; 3D faster",
            in_rng(f2["min"], 1.25, 1.35) and in_rng(f2["max"], 3.05, 3.15)
            and in_rng(famv["2D-full"]["min"], 1.95, 2.25) and in_rng(famv["2D-full"]["max"], 5.4, 5.6)
            and famv["3D-full"]["min"] > famv["2D-full"]["min"]))
    g = {mu: E[f"N3-mu{mu}-2D-flux"]["err"]["z3"] / E[f"N3-mu{mu}-2D-flux"]["err"]["z4"]
         for mu in ("0.05", "0.3")}
    put("c10f.zmax3_to_4_flux_N3",
        "c10f: N = 3 truncation error, 2D flux z_max = 3 (11 modes) over z_max = 4 (20 modes)",
        {f"mu={k}": v for k, v in g.items()},
        ["c10f/c10f.json combine/errors/N3-mu{0.05,0.3}-2D-flux/err/{z3,z4}"],
        chk("1.8-3x", abs(g["0.05"] - 1.8) < 0.05 and abs(g["0.3"] - 3.0) < 0.1))

    W = J("c10/c10.json")["wbuild"]
    per = {k: v["sum"] / v["M"] ** 2 for k, v in W.items()}
    r2 = [x for k, x in per.items() if k.startswith("2D")]
    r3 = [x for k, x in per.items() if k.startswith("3D")]
    Wi = J("c10i/c10i.json")["summary"]["W"]

    def ftm(p):
        return p["point"]["T"] + 2 * p["point"]["units_ii"]
    full = dict(W_only_nt=Wi["3d-z2-full"]["nt"]["W"]["sum"] / Wi["2d-z3-full"]["nt"]["W"]["sum"],
                point_nt=Wi["3d-z2-full"]["nt"]["point"]["sum"] / Wi["2d-z3-full"]["nt"]["point"]["sum"],
                point_ft_T_plus_2units=ftm(Wi["3d-z2-full"]["ft"]) / ftm(Wi["2d-z3-full"]["ft"]),
                point_nt_per_M2=(Wi["3d-z2-full"]["nt"]["point"]["sum"] / 32 ** 2)
                / (Wi["2d-z3-full"]["nt"]["point"]["sum"] / 28 ** 2))
    put("c10.W_sum_per_M2",
        "c10 wbuild: W SUM / M^2 per grid (2D and 3D); c10i: (A) twirl W, 3D z2 full (32 modes) over "
        "2D z3 full (28 modes)",
        dict(per_grid=per, range_2D=rng_(r2), range_3D=rng_(r3), c10i_full_3D_over_2D=full),
        ["c10/c10.json wbuild/<grid>/{sum,M}", "c10i/c10i.json summary/W/{3d-z2-full,2d-z3-full}/{nt,ft}"],
        chk("2.3-3.3 SUM per M^2 in 2D and 3D; 3D full twirl W 2x",
            min(r2 + r3) >= 2.25 and max(r2 + r3) <= 3.35 and 1.85 < full["W_only_nt"] < 2.15),
        note="twirl W ratio is per point (per register); per mode pair (/ M^2) the NT point ratio is "
             "the point_nt_per_M2 entry")


# ============================================================ c1a (recomputed)
def c1a():
    from qnu import arith as ar, arith_bcrs as B, resources as R

    def census(C, anc):
        nt0, nt1 = R.nearterm_counts(C), R.nearterm_counts(C, peephole=True)
        ft = R.ft_counts(C)
        return dict(sum=nt0["n2"], sum_pp=nt1["n2"], depth2=nt0["depth2"], depth2_pp=nt1["depth2"],
                    T=ft["t_count"], T_depth=ft["t_depth"], exact_ft=ft["exact"], ancillas=anc)
    a = ar.ripple_adder(3, n_a=2)
    e = B.ours_ripple_adder_exact_ft(3, 2)
    bn = B.balanced_bcrs_adder(2, mode="native")
    bp = B.balanced_bcrs_adder(2, mode="p9")
    rows = {"ours native": census(a.circuit, len(a.anc)),
            "ours exact Clifford+T": census(e.circuit, len(e.anc)),
            "BCRS native": census(bn.circuit, len(bn.anc)),
            "BCRS Clifford+P9": census(bp.circuit, len(bp.anc))}
    exp = {"ours native": (30, 27, None, None), "ours exact Clifford+T": (75, 53, 72, 44),
           "BCRS native": (38, 33, None, None), "BCRS Clifford+P9": (160, 141, 120, 105)}
    ok = True
    for k, (s, d, t, td) in exp.items():
        r = rows[k]
        ok &= r["sum_pp"] == s and r["depth2_pp"] == d and r["ancillas"] == 1
        if t is not None:
            ok &= r["T"] == t and r["T_depth"] == td
    put("c1a.adder_physics_case",
        "c1a: adder for the z_max = 3 physics case (z1, z2 on 2 trits, Z on 3): SUM-type count and "
        "2q depth (raw and after the SUM peephole), T and T-depth, ancillas",
        rows,
        ["recomputed: qnu.arith.ripple_adder(3, n_a=2), qnu.arith_bcrs.ours_ripple_adder_exact_ft(3, 2), "
         "balanced_bcrs_adder(2, mode=native / p9); qnu.resources.nearterm_counts / ft_counts"],
        chk("SUM/depth (pp) 30/27, 75/53, 38/33, 160/141; T/Td 72/44, 120/105; 1 ancilla", ok))


# ============================================================ c9d, c9
def c9():
    C9 = txt("c9/c9_costs.out").split("# 4. ESTIMATE")[1]
    est = []
    for line in C9.splitlines():
        m = re.match(r"\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+\|\s+(\d+)\s+\|\s+(\d+)\s+(\d+)\s+(\d+)\s*$", line)
        if m:
            N, S, dep, mm, L, su, t, anc = map(int, m.groups())
            est.append(dict(N=N, L=L, sum=su, T=t))

    def ins(N, L):
        c2 = N * (N - 1) // 2
        return c2 * (27 * L + 1) + 3 * ((N - 2) ** 2 // 4), 75 * L * c2
    built = J("c9d/antisym_n.json")["costs"]
    dev = max(max(abs(ins(r["N"], r["L"])[0] - r["sum"]), abs(ins(r["N"], r["L"])[1] - r["t_count"]))
              for r in built)
    out = {}
    for L in (5, 7):
        e = [r for r in est if r["L"] == L]
        Ns = [r["N"] for r in e]
        out[f"L={L}"] = dict(
            N=Ns, insertion_sum=[ins(N, L)[0] for N in Ns], mergesort_sum=[r["sum"] for r in e],
            insertion_T=[ins(N, L)[1] for N in Ns], mergesort_T=[r["T"] for r in e],
            crossing_sum=log_cross(Ns, [ins(r["N"], L)[0] / r["sum"] for r in e]),
            crossing_T=log_cross(Ns, [ins(r["N"], L)[1] / r["T"] for r in e]))
    c5 = out["L=5"]
    put("c9d.insertion_vs_mergesort",
        "c9d / c9: built insertion antisymmetriser law (SUM C(N,2)(27L+1)+3 floor((N-2)^2/4), "
        "T 75 L C(N,2)) against the odd-even mergesort seed-route estimate (N = 2^p); crossing N by "
        "log-log interpolation between the estimate's grid points",
        dict(out, law_max_dev_vs_built=dev),
        ["c9d/antisym_n.json costs (law check)", "c9/c9_costs.out section 4 (estimate table)"],
        chk("crossing N ~ 30 (L = 5)",
            dev == 0 and 25 <= c5["crossing_sum"] <= 32 and 25 <= c5["crossing_T"] <= 32))

    from qnu import antisym as AS, resources as R
    w = np.exp(2j * np.pi / 3)
    F = np.array([[w ** (j * k) for k in range(3)] for j in range(3)]) / np.sqrt(3)
    psi = F[:, 0]
    p_keep = float(1 - abs(psi[2]) ** 2)
    post = np.array([psi[0], psi[1], 0]) / np.sqrt(p_keep)
    minus = np.diag([1, -1, 1]) @ post
    target = np.array([1, -1, 0]) / np.sqrt(2)
    ov = float(abs(np.vdot(target, minus)))
    ord2 = next(k for k in range(1, 9) if pow(2, k, 9) == 1)
    cls = R.classify_1q(AS.MINUS_PREP)
    put("c9.minus_state",
        "c9: |-> by F|0>, measure 'level 2 or not', keep 'not', then diag(1,-1,1): success "
        "probability and overlap with |->; inertness of 2 in Z[zeta_9] (order of 2 mod 9 vs "
        "phi(9) = 6); class of the unitary |-> prep gate in qnu.resources",
        dict(success=p_keep, overlap_with_minus=ov, order_2_mod_9=ord2, phi_9=6,
             MINUS_PREP_class=cls.get("kind")),
        ["recomputed: numpy; qnu.antisym.MINUS_PREP; qnu.resources.classify_1q"],
        chk("success 2/3; unitary prep class other",
            abs(p_keep - 2 / 3) < 1e-12 and abs(ov - 1) < 1e-12 and ord2 == 6
            and cls.get("kind") == "other"))


# ============================================================ c4
def c4():
    with open(os.path.join(AN, "c4", "summary.csv")) as f:
        S = list(csv.DictReader(f))
    stored = {f"{r['grid']}/{r['treatment']}": (int(r["n_lambda_abs"]), int(r["n_lambda_rel"])) for r in S}
    BT = _load("c4_block_table", "c4/block_table.py")
    lam = defaultdict(list)
    for M in (11, 28, 35):
        with open(os.path.join(AN, "c4", f"blocks_{M}.csv")) as f:
            for r in csv.DictReader(f):
                if r["null"] == "0":
                    lam[f"{M}/{r['treatment']}"].append(float(r["lam"]))
    re_ = {}
    for k, v in lam.items():
        re_[k] = {
            "abs 1e-11": len(BT.fuse_abs(v, 1e-11)), "abs 1e-9": len(BT.fuse_abs(v, 1e-9)),
            "abs 1e-7": len(BT.fuse_abs(v, 1e-7)), "rel 1e-8": len(BT.fuse_rel(v, 1e-8)),
            "rel 1e-6": len(BT.fuse_rel(v, 1e-6))}
    ok = all(a == b for a, b in stored.values()) and all(len(set(d.values())) == 1 for d in re_.values()) \
        and all(re_[k]["abs 1e-9"] == stored[k][0] for k in stored)
    put("c4.distinct_lambda_stable",
        "c4: number of distinct non-null lambda per grid / treatment, absolute fusion at 1e-9 vs "
        "relative at 1e-6 (stored), and refused at 1e-11 / 1e-9 / 1e-7 abs and 1e-8 / 1e-6 rel from "
        "the block csv (12 significant digits)",
        dict(stored_abs_rel={k: list(v) for k, v in stored.items()}, refused=re_),
        ["c4/summary.csv n_lambda_abs, n_lambda_rel", "c4/blocks_{11,28,35}.csv lam (null = 0)",
         "c4/block_table.py fuse_abs / fuse_rel"],
        chk("same count at 1e-9 abs and 1e-6 rel", ok))


# ============================================================ c3
def c3():
    lines = [l for l in txt("c3/c3_counts.out").splitlines() if l.startswith("| L=")]
    tab = {}
    for l in lines:
        c = [x.strip() for x in l.strip("|").split("|")]
        tab[c[0]] = dict(anc=int(c[4]), T=int(c[5]), rot=int(c[7]))
    rng = np.random.default_rng(0)
    rows, ok = [], True
    import itertools
    for L in (1, 2):
        labs = list(itertools.product(range(3), repeat=L))
        for m in range(1, len(labs) + 1):
            rng.uniform(0.2, 3.0, size=m)
            assign = [i % m for i in range(len(labs))]
            rng.shuffle(assign)
            cj = [min(assign.count(j), 3 ** L - assign.count(j)) for j in range(m)]
            T = sum(12 if c == 0 else 2 * c * (12 * L - 9) + 24 for c in cj)
            s = tab[f"L={L}, m={m}, anc_ft"]
            rows.append(dict(L=L, m=m, c_j=cj, T_formula=T, T_out=s["T"], rot=s["rot"], anc=s["anc"]))
            ok &= T == s["T"] and s["rot"] == m and s["anc"] == L + 2
    from qnu import flavor as fl, resources as R
    built = []
    for L in (1, 2):
        n = 2
        kc = 2 * n
        labs = list(itertools.product(range(3), repeat=L))
        thz = {z: (0.7 if i % 2 else 1.9) for i, z in enumerate(labs)}
        data = L + kc + 2
        na = (L - 1) + (kc - 1) + 3
        k = data + na
        C = fl.multiplexed_flavor_gate(thz, list(range(L)), L + kc, L + kc + 1, k,
                                       controls=list(range(L, L + kc)), values=[0] * kc,
                                       method="anc_ft", ancillas=list(range(data, k)))
        ft = R.ft_counts(C)
        built.append(dict(L=L, n=n, ref_controls=kc, m=2, ancillas=na, L_plus_2n_plus_1=L + 2 * n + 1,
                          arb_rotations=ft["n_approx"] + ft["n_zeta9"], T=ft["t_count"],
                          other_nonexact_1q=ft["n_other"]))
        ok &= na == L + 2 * n + 1 and ft["n_approx"] + ft["n_zeta9"] == 2
    put("c3.multiplexed_ft",
        "c3: FT multiplexed flavor gate (anc_ft). Stored rows (one reference control): T = "
        "sum_j [2 c_j (12L - 9) + 24] (12 if c_j = 0) with c_j = min(|S_j|, 3^L - |S_j|) from the "
        "script's seeded assignment, m arbitrary rotations, L + 2 ancillas; built with 2n = 4 "
        "reference controls: ancillas and rotations",
        dict(stored_rows=rows, built_2n_controls=built),
        ["c3/c3_counts.out (multiplexed table); assignment replayed from c3/c3_counts.py (seed 0)",
         "recomputed: qnu.flavor.multiplexed_flavor_gate(method='anc_ft'), qnu.resources.ft_counts"],
        chk("ancillas L+2n+1; T linear in L sum_j c_j; m arbitrary angles", ok),
        note="other_nonexact_1q counts the two fixed B12 reflections (excluded from the FT entries)")


# ============================================================ c6d, c6h, l3cd (pre-fix split)
def c6():
    cen = J("c6d/c6d.json")["census"]["cyc ft"]
    pts = {N: v["points"] for N, v in cen.items()}
    Ls = {N: v["L"] for N, v in cen.items()}
    put("c6d.groups_per_order2_step",
        "c6d: (A) cyclic twirl on 11 modes: points per order-2 step (2L - 1) and groups per step "
        "(3 per point)",
        dict(L=Ls, points=pts, groups={N: 3 * p for N, p in pts.items()}),
        ["c6d/c6d.json census/cyc ft/<N>/{L,points}"],
        chk("L = 28, 165 groups", all(v == 55 for v in pts.values()) and all(v == 28 for v in Ls.values())))

    rows = J("c6h/c6h.json")["B0"]["per_step"]["11"]
    Ns = [r["N"] for r in rows]
    rat = [r["coll_ft_shared_count"] / r["pair_ft"] for r in rows]
    first = next((r["N"] for r in rows if r["coll_ft_shared_count"] < r["pair_ft"]), None)
    put("c6h.B0_collective_count_vs_pairwise",
        "c6h: (B) at dE_tol = 0 on 11 modes, FT T-eq per step: collective step (shared W, count "
        "layers) over the pairwise product, vs N; first grid N below 1 and log-log crossing",
        dict(N=Ns, ratio=rat, first_grid_N_below=first, log_interp_crossing=log_cross(Ns, rat)),
        ["c6h/c6h.json B0/per_step/11[*].{coll_ft_shared_count,pair_ft}"],
        chk("crossing N ~ 20", first is not None and 16 < (log_cross(Ns, rat) or 0) < 24))

    sys.path.insert(0, os.path.join(AN, "l3cd"))
    import l3cd as CD
    L3CD = J("l3cd/l3cd.json")
    ext = {r["N"]: r for r in J("l3/l3.json")["tables"]["L3b"]["rows"]}
    split = L3CD["A20_census_fix"]["legacy_split_used_by_frozen_blocks"]
    corr = L3CD["census_corr"]["(A) 20"]
    res = []
    for r in L3CD["rows"]:
        if r["case"] != "(A) 20" or r["eps"] != 1e-3:
            continue
        N = r["N"]
        ft = dict(ext[N]["A20_ft"])
        new = dict(ft, **CD.step2_law("20", "default", N)) if "single" not in ft else ft
        old = dict(ft, **{k: ft["units_ii"] * v for k, v in split.items()}) if "single" not in ft else ft
        prepT = ext[N]["antisym"]["T"]
        n2 = r["n_steps_Kmax"]
        t_new = CD.price(CD.ft_shared(new, "20", N), n2, prepT, 1e-3, "CD", "meas", corr)["total"]
        t_old = CD.price(CD.ft_shared(old, "20", N), n2, prepT, 1e-3, "CD", "meas", corr)["total"]
        ref = r["A_FT_pairwise_L3i2"]["Teq_CD_meas_Kmax"]
        assert abs(t_new / ref - 1) < 1e-9, (N, t_new, ref)
        res.append(dict(N=N, old=t_old, new=t_new, new_over_old=t_new / t_old))
    g = {x["N"]: x for x in res}
    put("l3cd.A20_census_split_fix",
        "l3cd: (A) 20 FT total (pairwise layers, shared W L3i2, Clifford+D measured, max-state K, "
        "eps = 1e-3) with the per-kind census law over the same total with the earlier N = 3 kind "
        "split of units_ii",
        dict(new_over_old={x["N"]: x["new_over_old"] for x in res}, rows=res),
        ["recomputed: l3cd.price / ft_shared / step2_law; l3/l3.json tables/L3b/rows A20_ft; "
         "l3cd/l3cd.json A20_census_fix/legacy_split_used_by_frozen_blocks, census_corr, rows "
         "(new totals asserted equal to rows[*].A_FT_pairwise_L3i2.Teq_CD_meas_Kmax)"],
        chk("+7% at N = 4, 2.3x at N = 32 (old totals 2.63e9 / 1.11e11)",
            abs(g[4]["new_over_old"] - 1.07) < 0.006 and abs(g[32]["new_over_old"] - 2.32) < 0.01
            and abs(g[4]["old"] / 2.63e9 - 1) < 0.005 and abs(g[32]["old"] / 1.11e11 - 1) < 0.005))
    return CD


# ============================================================ l2a, c6e2, c6e3
def accuracy():
    L2 = J("l2a/l2a.json")["classical"]
    L1 = J("l1f/leak_bound.json")["n4"]["A"]["runs"]["o2"]
    r = {}
    for dt in ("0.2", "0.1", "0.05"):
        kg = L2[dt]["series"][-1]["err_A"][0]
        pw = L1[dt]["errA_T"]
        r[dt] = dict(kg=kg, pairwise_relabeled=pw, ratio=pw / kg)
    C = J("c6e2/c6e2.json")["a4"]["runs"]
    lc = {dt: C["spw-layers-cyclic"][dt]["errA_T"] / C["fcoll-kg"][dt]["errA_T"] for dt in C["fcoll-kg"]}
    lex = {dt: C["spw-none"][dt]["errA_T"] / C["fcoll-kg"][dt]["errA_T"] for dt in C["fcoll-kg"]}
    put("l2a.kg_vs_pairwise_N4",
        "l2a / l1f / c6e2: (A) N = 4, 11 modes, err_A(6) of the pairwise product over that of the "
        "collective kg step at equal dt (order 2; eeee): l1f relabeled pairwise, c6e2 "
        "layers-cyclic and lexicographic pairwise",
        dict(l1f_relabeled=r, c6e2_layers_cyclic=lc, c6e2_lex=lex),
        ["l2a/l2a.json classical/<dt>/series[-1]/err_A[0]", "l1f/leak_bound.json n4/A/runs/o2/<dt>/errA_T",
         "c6e2/c6e2.json a4/runs/{fcoll-kg,spw-layers-cyclic,spw-none}/<dt>/errA_T"],
        chk("1.5x (l1f relabeled); 1.3x (layers-cyclic)",
            all(abs(v["ratio"] - 1.5) < 0.06 for v in r.values()) and abs(lc["0.1"] - 1.3) < 0.03))

    R = J("c6e3/c6e3.json")["runs"]
    res = {}
    for model in ("angle", "unitary"):
        sel = [x for x in R if x["N"] == 2 and x["order"] == 2 and x["dt"] == 0.1 and x["model"] == model
               and x["sharing"] == "det" and x["comps"] == "all" and x["eps"] == 1e-5]
        dev = math.sqrt(np.mean([x["dev"][-1] ** 2 for x in sel])) / 1e-5
        tro = sel[0]["trotter"][-1]
        res[model] = dict(seeds=len(sel), dev_over_eps=dev, trotter_err=tro, eps_star=tro / dev)
    put("c6e3.eps_star_det_N2_dt0.1",
        "c6e3: synthesis error per gate at which the synthesis deviation equals the Trotter error "
        "at t = 6, deterministic (shared) compilation, N = 2, order 2, dt = 0.1, 11 modes",
        res, ["c6e3/c6e3.json runs (N=2, order=2, dt=0.1, sharing=det, comps=all, eps=1e-5): "
              "trotter[-1] / rms_seeds(dev[-1] / eps)"],
        chk("eps <~ 5e-5", all(4e-5 < v["eps_star"] < 6e-5 for v in res.values())))


# ============================================================ l1i3
def l1i3():
    rows = [json.loads(l) for l in txt("l1i3/results.jsonl").splitlines() if l.strip()]
    t = {(r["K"], r["form"]): r["time"] for r in rows if r.get("nfix") == 0 and "K" in r}
    out = {}
    for form in ("tour", "lex"):
        g = t[(6, form)] / t[(3, form)]
        out[form] = dict(t3=t[(3, form)], t6=t[(6, form)], growth_3_to_6=g,
                         t9_if_growth_squares=t[(6, form)] * g ** 2, t9_if_growth_constant=t[(6, form)] * g,
                         spent_K9=t.get((9, form)))
    lo = min(v["t9_if_growth_squares"] for v in out.values())
    hi = max(v["t9_if_growth_squares"] for v in out.values())
    put("l1i3.K9_time_extrapolation",
        "l1i3: CP-SAT time for the K = 9 cancelling-cycle search extrapolated from the K = 3 and 6 "
        "solves (two points per form); 'squares': the K 6 -> 9 growth factor is the square of the "
        "3 -> 6 one; 'constant': same factor",
        dict(per_form=out, range_growth_squares=[lo, hi]),
        ["l1i3/results.jsonl (nfix = 0 rows)"],
        chk("1e6-1e7 s", 1e6 <= lo and hi <= 4e7,
            "with a constant growth factor the estimate is 2e4-1e5 s, of the order of the 1.6e4 / 3e4 s "
            "already spent; the 1e6-1e7 s figure assumes the factor itself grows (squares)"))


# ============================================================ l3, c10h, l2d
def l3():
    L3a = J("l3/l3.json")["tables"]["L3a"]

    def T(case_sub, N):
        return next(r["ft_T"] for r in L3a if case_sub in r["case"] and r["case"].startswith("(B) 11")
                    and r["N"] == N)
    d = {N: T("flagsq", N) - T("walk", N) for N in (3, 4)}
    put("l3.flagsq_minus_walk_T",
        "l3: (B) 11-mode FT T per step, flagsq kinetic step minus walk kinetic step",
        dict(diff=d, per_N={N: v / N for N, v in d.items()}),
        ["l3/l3.json tables/L3a (B) 11 ... walk / flagsq ft_T, N = 3, 4"],
        chk("36N", all(v == 36 * N for N, v in d.items())))

    H = J("c10h/c10h.json")["summary"]
    L2 = J("l2d/l2d.json")["summary"]["cost"]["z3-full"]["0.3"]
    P = {3: 5, 4: 10}
    sh = {}
    for g, name in (("11", "z3-flux"), ("20", "z4-flux")):
        p = H["pair"][f"{name}/0.3/nt"]["after"]["sum"]
        for N in (3, 4):
            s = H["step"][f"{name}/N{N}/0.3/nt"]["after"]["sum"]
            sh[f"{g}/N{N}"] = dict(pair=p, step=s, share=P[N] * p / s)
    p28 = L2["pair_nt"]["sum"]
    for N in (3, 4):
        s = L2[f"N{N}_nt"]["sum"]
        sh[f"28/N{N}"] = dict(pair=p28, step=s, share=P[N] * p28 / s)
    lo = min(v["share"] for v in sh.values())
    put("l3.pair_term_share_of_SUM",
        "(B) NT step at dE_tol = 0.3: share of the SUM in pair terms (2C(N,2) - floor(N/2) pair "
        "terms per order-2 step), 11 / 20 modes (C10h) and 28 modes (L2d)",
        dict(rows=sh, min=lo, max=max(v["share"] for v in sh.values())),
        ["c10h/c10h.json summary/pair/<grid>/0.3/nt/after/sum, summary/step/<grid>/N<N>/0.3/nt/after/sum",
         "l2d/l2d.json summary/cost/z3-full/0.3/{pair_nt,N3_nt,N4_nt}/sum"],
        chk(">98%", lo > 0.98))

    B = [r for r in J("l3/l3.json")["tables"]["L3c"]["bound"] if r["N"] == 3]
    ratios = {r["case"]: dict(exact=r["ratio_exact_over_emp"], count=r["ratio_count_over_emp"]) for r in B}
    allr = [v for d in ratios.values() for v in d.values()]
    put("l3.commutator_bound_over_empirical",
        "l3: second-order commutator bound alpha over the empirical Trotter constant at N = 3 "
        "(exact partial sums and triangle count), (A) pairwise 11, (B) 0.3 on 11 and 20 modes",
        dict(per_case=ratios, range=rng_(allr)),
        ["l3/l3.json tables/L3c/bound (N = 3) ratio_exact_over_emp, ratio_count_over_emp"],
        chk("40-560x", 40 <= min(allr) and max(allr) <= 560))

    from qnu import grid
    src = txt("l3e/l3e.py")
    chain = None
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "CHAIN":
            chain = ast.literal_eval(node.value)
    modes = [tuple(z) for z in grid.modes(3, True)]
    dims = {}
    for N in (7, 8):
        Z = (sum(z[0] for z in chain[:N]), sum(z[1] for z in chain[:N]))
        cnt = {(0, 0): 1}
        for _ in range(N):
            nxt = defaultdict(int)
            for (x, y), c in cnt.items():
                for (a, b) in modes:
                    nxt[(x + a, y + b)] += c
            cnt = nxt
        dims[N] = dict(Z=list(Z), mode_tuples=cnt[Z], amplitudes=cnt[Z] * 3 ** N)
    st7 = J("l3e2/l3e2.json")["fits"]["N7_chain_complex128"]["state_dim"]
    assert dims[7]["amplitudes"] == st7, (dims[7], st7)
    put("l3e.product_space_sector_N8",
        "l3e2: (B) product-space momentum sector (ordered mode tuples of the 11-mode grid with the "
        "chain state's total momentum, times 3^N flavors) at N = 7 (checked against l3e2) and N = 8",
        dims, ["recomputed: qnu.grid.modes(3, True), CHAIN of l3e/l3e.py; check l3e2/l3e2.json "
               "fits/N7_chain_complex128/state_dim"],
        chk("3e10 amplitudes at N = 8", 2.5e10 < dims[8]["amplitudes"] < 3.5e10))


# ============================================================ l2c
def l2c():
    L = J("l2c/l2c.json")
    s = L["summary"]
    e2 = J("l2a/l2a.json")["classical"]["0.1"]["series"][-1]["err_A"]
    ser = L["runs"]["circuit 0.1"]["series"]
    oos = [max(abs(p["out_of_sector"][i]) for p in ser) for i in range(3)]
    amp = [math.sqrt(o) / e for o, e in zip(oos, e2)]
    w1, w2 = s["circuit 0.1"]["max_out_of_sector"], s["circuit 0.2"]["max_out_of_sector"]
    put("l2c.Z_nonconservation",
        "l2c / l2a: (A) circuit, N = 4, dt = 0.1: max weight outside the total-momentum sector, its "
        "square root over err_A(6) per state (eeee, eemumu, coh); weight ratio dt 0.2 / 0.1 and its "
        "log2 slope",
        {"max_weight_dt0.1": w1, "max_weight_dt0.2": w2, "slope_weight": math.log2(w2 / w1),
             "per_state_sqrt_weight_over_errA": amp},
        ["l2c/l2c.json summary/circuit {0.1,0.2}/max_out_of_sector, runs/circuit 0.1/series[*]/out_of_sector",
         "l2a/l2a.json classical/0.1/series[-1]/err_A"],
        chk("weight slope ~4 (amplitude dt^2); ~25% of err_A",
            abs(amp[0] - 0.25) < 0.03 and 3.5 < math.log2(w2 / w1) < 4.5))
    S = {st: s[f"exact {st}"]["S_max"] for st in ("eeee", "eemumu", "coh")}
    d = s["circuit 0.2"]["max_abs_dS"]
    rel = {st: d[i] / S[st] for i, st in enumerate(S)}
    put("l2c.S_rel_err_dt0.2",
        "l2c: (A) circuit, N = 4, dt = 0.2: max_t |S_circuit - S_exact| over the exact max S, per state",
        rel, ["l2c/l2c.json summary/circuit 0.2/max_abs_dS, summary/exact <state>/S_max"],
        chk("0.4%", abs(max(rel.values()) - 0.004) < 0.0005))


# ============================================================ l5
def l5():
    L = J("l5/l5.json")
    by_dt = defaultdict(list)
    for sec in ("a2", "a4a", "a4b"):
        for r in L[sec]:
            if r["dE"] not in (None, "None"):
                continue
            for st, v in r["states"].items():
                if "max_err_occ_circ" in v:
                    by_dt[str(r["dt"])].append(dict(sec=sec, N=r["N"], circuit=r["circuit"], state=st,
                                                     err=v["max_err_occ_circ"]))
    mx = {dt: max(x["err"] for x in v) for dt, v in by_dt.items()}
    put("l5.trotter_error_mode_occupation",
        "l5a: noiseless circuit vs exact, max_t |Delta N_m| (mode occupations), N = 2 and 4, (A) and "
        "(B) with dE_tol = None, max over states, per dt",
        dict(max_by_dt=mx, rows=by_dt),
        ["l5/l5.json {a2,a4a,a4b}[*]/states/<state>/max_err_occ_circ"],
        chk("<= 0.12 at dt 0.4, 0.03 at 0.2", abs(mx["0.4"] - 0.12) < 0.005 and abs(mx["0.2"] - 0.03) < 0.003))

    B = L["l5b"]
    ps = {}
    for key, v in B.items():
        if not key.startswith("all/"):
            continue
        st = v["steps"]
        ps[key] = dict(s=float(v["scale"]), n_steps=len(st),
                       oerr_raw=rng_([x["oerr_raw"] for x in st]),
                       oerr_ps_max=max(x["oerr_ps"] for x in st),
                       oerr_ps_max_first7=max(x["oerr_ps"] for x in st[:7]),
                       eerr_dr_max=max((x["eerr_dr"] for x in st if x.get("eerr_dr") is not None), default=None),
                       F_last=st[-1]["F"],
                       accept_over_F=rng_([x["accept"] / x["F"] for x in st if x["F"] > 0]))
    ok = all(ps[k]["oerr_ps_max"] <= 0.06 for k in ("all/0.0001", "all/0.0003")) \
        and ps["all/0.001"]["oerr_ps_max"] <= 0.1
    put("l5.post_selection",
        "l5b: N = 2, all noise channels, per scale s: raw and post-selected mode-occupation error "
        "over the run, echo error after DR, F at the last step, acceptance / F",
        ps, ["l5/l5.json l5b/all/<s>/steps[*].{oerr_raw,oerr_ps,eerr_dr,F,accept}"],
        chk("raw 0.1-0.6; PS <= 0.06 through 15 steps at s <= 3e-4, <= 0.1 at 1e-3; acceptance ~ F/2", ok,
            "acceptance / F is listed; it is ~0.5 only while F is close to 1"))

    C = L["counts"]
    b11, b4 = C["11-mode/B/None"], C["4-mode/B/None"]
    base = L["setup"]["base_noise"]
    g11 = b11["per_step"]["sum"] + b11["offset"]["sum"]
    t11 = b11["duration_us_per_step"] + b11["duration_us_offset"]
    t4 = b4["duration_us_per_step"] + b4["duration_us_offset"]
    g4 = b4["per_step"]["sum"] + b4["offset"]["sum"]
    hw = dict(qutrits=b11["qutrits"], gates_prep_plus_step=g11, duration_us=t11,
              gate_errors=g11 * base["p2"], gain_4mode_duration=t11 / t4, gain_4mode_gates=g11 / g4)
    put("l5.hardware_estimate",
        "l5c: N = 2, 11 modes, (B) dE_tol = None: prep + 1 step two-qutrit gates, duration, expected "
        "two-qutrit gate errors at p2 (s = 1); 4-mode grid gain",
        hw, ["l5/l5.json counts/{11-mode,4-mode}/B/None, setup/base_noise/p2"],
        chk("18 qutrits, ~1100 gates, ~520 us, ~30 errors, 4-mode 3x",
            hw["qutrits"] == 18 and abs(g11 - 1100) < 20 and abs(t11 - 520) < 5
            and abs(hw["gate_errors"] - 30) < 1 and abs(hw["gain_4mode_duration"] - 3) < 0.3))

    D = J("l5/decay_fit.json")["rows"]
    rmax = max(r["rate_over_s"] for r in D if r["fam"] == "all")
    thr = {}
    for lab, s in (("s=1e-3", 1e-3), ("s=3e-4", 3e-4)):
        thr[lab] = dict(p2=base["p2"] * s, T1_10_over_t2q=base["T1_10"] / s / base["t2g"])
    req = dict(at_s=thr, rate_over_s_max=rmax,
               s_for_F_half_after_5=math.log(2) / (rmax * 5), s_for_F_half_after_15=math.log(2) / (rmax * 15),
               post_selection=dict((k, ps[k]["oerr_ps_max"]) for k in sorted(ps)),
               echo_dr=dict((k, ps[k]["eerr_dr_max"]) for k in sorted(ps)))
    put("l5.hardware_requirements",
        "l5b: p2 and T1/t2q at s = 1e-3 and 3e-4; s at which F(n steps) = 1/2 from the fitted decay "
        "rate (max over s, all channels); PS mode-occupation and DR echo errors per s",
        req, ["l5/l5.json setup/base_noise, l5b/all/<s>/steps", "l5/decay_fit.json rows (fam = all)"],
        chk("p2 <~ 3e-5, T1/t2q >~ 1e5 (momentum); 1e-5, 3e5 (echo)",
            abs(thr["s=1e-3"]["p2"] - 2.7e-5) < 1e-7 and 0.9e5 < thr["s=1e-3"]["T1_10_over_t2q"] < 1.1e5
            and 3e5 < thr["s=3e-4"]["T1_10_over_t2q"] < 3.6e5))


# ============================================================ l3cd, l3f
def l3cd(CD):
    sys.path.insert(0, os.path.join(AN, "l3cd"))
    import derived as DV
    Ns = [3, 4, 5, 6, 8, 12, 16, 24, 32]
    rows = []
    for N in Ns + [20, 21, 22, 23]:
        a = DV.step_ft(CD.step2_law("11", "default", N, DV.FTK), "(A) 11")
        b = DV.step_ft({k: DV.B_LAW["11"][k][0] * DV.P(N) + DV.B_LAW["11"][k][1] * N for k in DV.FTK},
                       "(B) 11 walk")
        rows.append(dict(N=N, A=a, B=b, A_over_B=a / b))
    rows.sort(key=lambda r: r["N"])
    first = DV.first_below(
        lambda N: DV.step_ft(CD.step2_law("11", "default", N, DV.FTK), "(A) 11"),
        lambda N: DV.step_ft({k: DV.B_LAW["11"][k][0] * DV.P(N) + DV.B_LAW["11"][k][1] * N for k in DV.FTK},
                             "(B) 11 walk"))
    lc = log_cross([r["N"] for r in rows if r["N"] in Ns], [r["A_over_B"] for r in rows if r["N"] in Ns])
    old = [4.9, 3.6, 2.7, 2.3, 1.8, 1.35, 1.15, 0.97, 0.88]
    cur = [r["A_over_B"] for r in rows if r["N"] in Ns]
    put("l3cd.per_step_crossing_C6cW_preC5k",
        "l3cd: FT per step at delta = 1e-10 (Clifford+D measured, compiled census) on 11 modes, (A) "
        "C6c W with pairwise layers over (B) pre-C5k pair term, vs N; first N with (A) < (B)",
        dict(rows=rows, first_N_A_below_B=first, log_interp_crossing=lc, stored_ratio_list=old),
        ["recomputed: l3cd.step2_law('11', 'default'), derived.step_ft / B_LAW (L3 census law), "
         "l3cd/l3cd.json census_corr"],
        chk("N ~ 22 (ratio list 4.9 ... 0.88 at N = 3 ... 32)",
            first is not None and 20 <= first <= 24 and all(abs(c / o - 1) < 0.03 for c, o in zip(cur, old))),
        note="the earlier ratio list is the one the l3cd write-up gives for this comparison")

    L = J("l3cd/l3cd.json")
    b28 = {(r["N"], r["eps"]): r["n_steps_Kmax"] for r in L["rows"] if r["case"] == "(B) 28"}
    rr = []
    for r in L["A28"]["rows"]:
        k = (r["N"], r["eps"])
        if k in b28:
            rr.append(dict(N=r["N"], eps=r["eps"], A28=r["n_steps_Kmax"], B28=b28[k],
                           ratio=r["n_steps_Kmax"] / b28[k]))
    put("l3cd.A28_over_B28_steps",
        "l3cd: Trotter steps (max-state K) of (A) on 28 modes over (B) on 28 modes, same N and eps",
        dict(by_N={x["N"]: x["ratio"] for x in rr if x["eps"] == 1e-3}, range=rng_([x["ratio"] for x in rr]),
             range_N4to6_and_N_ge_12=rng_([x["ratio"] for x in rr if 4 <= x["N"] <= 6 or x["N"] >= 12]), rows=rr),
        ["l3cd/l3cd.json A28/rows[*].n_steps_Kmax, rows[case = (B) 28].n_steps_Kmax"],
        chk("3.3-4x", in_rng(min(x["ratio"] for x in rr), 3.25, 3.35)
            and in_rng(max(x["ratio"] for x in rr), 3.9, 4.05),
            "holds at N = 4-6 and N >= 12; N = 2, 3 (K taken at N = 3) give 5.8 and N = 8 gives 4.8"))

    F = J("l3f/l3f.json")["build"]["rows"]
    law_ok = all(r["T"] == 24 * r["b"] - 51 for r in F if r["mbu"] and r["b"] >= 3)
    delta = 1e-10
    b = next(b for b in range(2, 60) if 2 * math.pi / 3 ** (b + 1) <= delta)
    Td = 24 * b - 51
    pg = L["per_gate_at_1e10"]["CD_meas"]
    put("l3f.phase_gradient_vs_cliffordD",
        "l3f / l3cd: built phase-gradient adder, T per diagonal (24b - 51, b = smallest with "
        "2 pi / 3^(b+1) <= delta) and per non-diagonal gate (5 diagonals) at delta = 1e-10, over "
        "Clifford+D measured (2 R_Z per diagonal, 3 reflections per non-diagonal)",
        dict(law_24b_minus_51_holds_b3_to_8=law_ok, b=b, T_diag=Td, T_nondiag=5 * Td,
             CD_diag=pg["diagonal_2RZ"], CD_nondiag=pg["arbitrary_3refl"],
             ratio_diag=Td / pg["diagonal_2RZ"], ratio_nondiag=5 * Td / pg["arbitrary_3refl"]),
        ["l3f/l3f.json build/rows (mbu)", "l3cd/l3cd.json per_gate_at_1e10/CD_meas"],
        chk("24b - 51; 1.7x / 5.2x", law_ok and Td == 477
            and abs(Td / pg["diagonal_2RZ"] - 1.7) < 0.03 and abs(5 * Td / pg["arbitrary_3refl"] - 5.2) < 0.05))


# ============================================================ l3j (committed json only)
def l3j():
    X = J("l3j/l3j.json")
    C = X["compiled"]
    lv = {k: v["levels_used"] for k, v in C.items()}
    ratio = {k: v["meas"]["ratio_actual_fit"] for k, v in C.items() if not k.startswith("refl_multi")}
    by_delta = defaultdict(dict)
    for k, v in ratio.items():
        s, d = k.split()
        by_delta[d][s] = v
    rr = {}
    for d in ("0.0001", "1e-06", "1e-08"):
        rr[d] = C[f"refl_A {d}"]["meas"]["actual"]["mean"] / C[f"rz_A {d}"]["meas"]["actual"]["mean"]
    rr["6e-10"] = C["refl_pilot 6e-10"]["meas"]["actual"]["mean"] / C["rz_pilot 6e-10"]["meas"]["actual"]["mean"]
    tot = [dict(case=r["case"], eps=r["eps"], step_model_over_fit=r["Teq_compiled_newcensus_meas"]
                / r["Teq_fit_newcensus_meas"]) for r in X["totals_N4"]]
    M = X["multi_reflection"]["refl_multi 0.0001"]
    gates = {k: dict(k=v["k"], n_levels=len(v["levels"]), T_meas=v["T_meas"], model_meas=v["model_meas"],
                     ratio=v["T_meas"] / v["model_meas"]) for k, v in M["gates"].items()}
    levels_all = sorted({int(l) for v in lv.values() for l in v})
    put("l3j.compiled_levels",
        "l3j: search levels used per target set and delta",
        dict(levels_used=lv, all_levels=levels_all),
        ["l3j/l3j.json compiled/<set delta>/levels_used"],
        chk("levels 8-14", min(levels_all) >= 8 and max(levels_all) <= 14,
            "level 6 also supplied hits at delta = 1e-4 (1 / 35 R_Z (A), 2 / 14 reflections (A), "
            "27 / 34 multi-reflection factors)"))
    small = [v for d in ("1e-08", "6e-10") for s, v in by_delta[d].items() if s != "refl_B"]
    put("l3j.compiled_over_fit",
        "l3j: mean compiled T (Clifford+D measured) over the fit used in the totals, per target set "
        "and delta",
        {"by_delta": by_delta, "range_from_1e-8_excl_refl_B": rng_(small)},
        ["l3j/l3j.json compiled/<set delta>/meas/ratio_actual_fit"],
        chk("+28% at 1e-4, 0-4% from 1e-8",
            abs(by_delta["0.0001"]["rz_A"] - 1.28) < 0.01 and all(1.0 <= v <= 1.045 for v in small),
            "from 1e-8 the ratios run from below to above 1 (range listed); refl_B at 1e-8 "
            "(one target) is +22%"))
    put("l3j.step_model_over_fit_totals",
        "l3j: N = 4 totals with the compiler's step model over the fit (new census, measured)",
        tot, ["l3j/l3j.json totals_N4[*].Teq_compiled_newcensus_meas / Teq_fit_newcensus_meas"],
        chk("3% (B) to 15% (A) at the totals' delta",
            all(1.0 < t["step_model_over_fit"] < 1.18 for t in tot)
            and abs([t for t in tot if t["case"].startswith("(A)") and t["eps"] == 1e-3][0]
                    ["step_model_over_fit"] - 1.15) < 0.01))
    put("l3j.reflection_over_RZ",
        "l3j: mean compiled T of one-reflection (A) gates over (A) R_Z, per delta (6e-10: pilot "
        "targets); overall measured mean",
        dict(by_delta=rr, overall=X["refl_over_rz_measured"]),
        ["l3j/l3j.json compiled/{refl_A,rz_A,refl_pilot,rz_pilot}/meas/actual/mean, refl_over_rz_measured"],
        chk("1.02-1.15x", min(rr.values()) >= 1.015 and max(rr.values()) <= 1.155))
    put("l3j.multi_reflection_gates",
        "l3j: 2- and 3-reflection gates at delta = 1e-4: reflections compiled (k), compiled T over "
        "k x the reflection model",
        dict(gates=gates, ratio_to_model=M["ratio_to_model"]),
        ["l3j/l3j.json multi_reflection/refl_multi 0.0001/{gates,ratio_to_model}"],
        chk("k reflections per k-reflection gate", all(g["k"] == g["n_levels"] and g["ratio"] < 1.2 for g in gates.values())))


# ============================================================ l4, l4x
def l4():
    R = J("l4/l4.json")["rows"]

    def sel(**kw):
        return [r for r in R if all(r[k] == v for k, v in kw.items())]
    fa = {r["N"]: r["Smode_plateau"] / r["Smode_haar"] for r in sel(H="A", state="emu", mu=0.3)}
    ff = {r["N"]: r["Smode_plateau"] / r["Smode_haar_fwd"] for r in sel(H="F", state="emu", mu=0.3)}
    a4 = [v for N, v in fa.items() if N >= 4]
    f4 = [v for N, v in ff.items() if N >= 4]
    put("l4.mode_entropy_over_haar",
        "l4: alternating e/mu, mu = 0.3, 11 modes: mode-bipartition entropy plateau over the sector "
        "Haar value (A), and forward model over its fixed-occupation Haar value (F), per N",
        dict(A=fa, F=ff, A_range_N_ge_4=rng_(a4), F_range_N_ge_4=rng_(f4)),
        ["l4/l4.json rows (state emu, mu 0.3) Smode_plateau / Smode_haar, Smode_haar_fwd"],
        chk("(A) 86-92%, forward 87-92% (N >= 4)",
            in_rng(min(a4), 0.855, 0.865) and in_rng(max(a4), 0.915, 0.925)
            and in_rng(min(f4), 0.865, 0.875) and in_rng(max(f4), 0.915, 0.925),
            "forward minimum is 0.8648 (N = 8), i.e. 86%"))
    fl = {r["N"]: dict(Smode=r["Smode_plateau"], logN=math.log(r["N"])) for r in sel(H="F", state="emu", mu=0.3)}
    first = next(N for N in sorted(fl) if all(fl[M]["Smode"] > fl[M]["logN"] for M in fl if M >= N))
    put("l4.forward_above_logN",
        "l4: forward model, e/mu, mu = 0.3: mode entropy plateau against log N; first N from which "
        "it stays above",
        dict(rows=fl, first_N_above=first), ["l4/l4.json rows (H F, state emu, mu 0.3) Smode_plateau"],
        chk("from N = 4", first == 4))

    mean = defaultdict(dict)
    for H in ("A", "F"):
        for N in range(2, 9):
            v = [r["S_plateau"] for r in sel(H=H, mu=0.3, N=N)]
            mean[H][N] = float(np.mean(v))
    ex = {N: mean["A"][N] - mean["F"][N] for N in range(2, 9)}
    sat = [mean["A"][N] for N in range(4, 9)]
    put("l4.one_body_S_saturation",
        "l4: one-body S plateau (mean of three states, mu = 0.3) under (A) for N >= 4, and its excess "
        "over the forward model, N = 2-8",
        dict(S_A_mean=mean["A"], S_F_mean=mean["F"], A_range_N_ge_4=rng_(sat), excess=ex,
             excess_range=rng_(ex.values())),
        ["l4/l4.json rows (mu 0.3) S_plateau"],
        chk("2.8-2.9; excess 0.3-1.0 nats",
            in_rng(min(sat), 2.75, 2.85) and in_rng(max(sat), 2.85, 2.95)
            and in_rng(min(ex.values()), 0.25, 0.35) and in_rng(max(ex.values()), 0.95, 1.05)))

    t = {}
    for mu in (0.05, 0.3, 1.0):
        for N in range(3, 9):
            A = {r["state"]: r["t50_SAF"] for r in sel(H="A", mu=mu, N=N) if r["t50_SAF"] is not None}
            F = {r["state"]: r["t50_SAF"] for r in sel(H="F", mu=mu, N=N) if r["t50_SAF"] is not None}
            if not A or not F:
                continue
            t[f"mu={mu}/N={N}"] = dict(per_state={s: F[s] / A[s] for s in A if s in F and A[s]},
                                       median_ratio=float(np.median(list(F.values())) / np.median(list(A.values()))),
                                       states_without_t50=3 - min(len(A), len(F)))
    m03 = [v["median_ratio"] for k, v in t.items() if k.startswith("mu=0.3/") and int(k.split("N=")[1]) <= 7]
    ps03 = [x for k, v in t.items() if k.startswith("mu=0.3/") and int(k.split("N=")[1]) <= 7
            for x in v["per_state"].values()]
    allm = [v["median_ratio"] for v in t.values()]
    put("l4.flavor_part_speedup",
        "l4: half-rise time of S - S_K, forward over (A) (median over the three states, and per "
        "state), per mu and N",
        {"rows": t, "median_range_mu0.3_N3to7": rng_(m03), "per_state_range_mu0.3_N3to7": rng_(ps03),
             "median_range_all": rng_(allm)},
        ["l4/l4.json rows t50_SAF (H A, F)"],
        chk("1.1-3x", in_rng(min(ps03 + m03), 1.0, 1.2) and in_rng(max(ps03 + m03), 2.9, 3.1),
            "1.12-2.98 is the ratio of state medians at mu = 0.3, N = 3-7; per state it is 0.60-2.98 (forward "
            "faster for one state), and over all mu the median ratio is 0.67-3.66"))

    X = J("l4x/l4x.json")
    XR = X["rows"]
    cuts = ("x1", "lower", "checker", "mixA", "mixB")
    sh = defaultdict(dict)
    for r in XR:
        if r["grid"] == "g11" and r["H"] == "A" and r["mu"] == 0.3 and r["kind"].startswith("chain") \
                and r["state"] in ("emu", "emt") and r["tmax"] == 1000.0:
            for shell in ("narrow", "sigE"):
                s = r["shell"].get(shell)
                if s:
                    sh[shell][f"{r['state']}/N={r['N']}"] = {c: r["mode_wlate"][c] / s[f"mode_{c}"] for c in cuts}
    x1 = [v["x1"] for v in sh["narrow"].values()]
    a5 = [x for v in sh["narrow"].values() for x in v.values()]
    rc = {}
    for c in X["cuts"]:
        if c["H"] == "A" and c["state"] == "emu" and c["grid"] == "g11" and c["mu"] == 0.3:
            if c["N"] not in rc or c["t"] > rc[c["N"]]["t"]:
                rc[c["N"]] = dict(t=c["t"], min_med_max=c["rand"], n_rand=c["n_rand"], named=c["named"])
    meds = [v["min_med_max"][1] for v in rc.values()]
    put("l4x.shell_and_cut_fractions",
        "l4x: (A), mu = 0.3, 11 modes, mixed-flavor chain states (e/mu, e/mu/tau) to t = 1000: late "
        "mode entropy (t in [500, 1000]) over the energy-shell value, l4 cut (x1) and all 5 named cuts "
        "(shells 'narrow' and 'sigE'); e/mu random balanced cuts over Haar (min / median / max, last t)",
        dict(over_shell=sh, x1_range_narrow=rng_(x1), five_cuts_range_narrow=rng_(a5),
             x1_range_sigE=rng_([v["x1"] for v in sh["sigE"].values()]),
             five_cuts_range_sigE=rng_([x for v in sh["sigE"].values() for x in v.values()]),
             random_cuts=rc, random_cut_median_range=rng_(meds),
             n_random_cuts={N: v["n_rand"] for N, v in rc.items()}),
        ["l4x/l4x.json rows (g11, H A, mu 0.3, chain, emu / emt) mode_wlate / shell/<shell>/mode_<cut>",
         "l4x/l4x.json cuts (H A, emu) rand, n_rand"],
        chk("95-100% (x1); 90-102% over 5 cuts; 20 random cuts, medians 85-97%",
            in_rng(min(x1), 0.945, 0.955) and in_rng(max(x1), 1.0, 1.015) and in_rng(min(a5), 0.895, 0.905)
            and in_rng(max(a5), 1.015, 1.025) and in_rng(min(meds), 0.845, 0.855)
            and in_rng(max(meds), 0.965, 0.975) and all(v["n_rand"] == 20 for v in rc.values()),
            "random-cut count per N is listed (n_random_cuts)"))

    rs = defaultdict(list)
    for r in XR:
        if r["grid"] == "g11" and r["H"] == "A" and r["mu"] == 0.3 and r["kind"].startswith("rand"):
            rs[r["N"]].append(r["mode_wlate"]["x1"] / r["haar"]["mode_x1"])
    med = {N: float(np.median(v)) for N, v in sorted(rs.items())}
    put("l4x.random_states",
        "l4x: (A), mu = 0.3, 11 modes, random mixed-flavor Slater states: late mode entropy (x1 cut) "
        "over the sector Haar value, median and range per N",
        dict(median=med, range={N: rng_(v) for N, v in sorted(rs.items())}, n={N: len(v) for N, v in rs.items()}),
        ["l4x/l4x.json rows (kind rand:*, H A, mu 0.3) mode_wlate/x1 / haar/mode_x1"],
        chk("12 states per N, median 91-95%",
            all(len(v) == 12 for v in rs.values()) and in_rng(min(med.values()), 0.905, 0.915)
            and in_rng(max(med.values()), 0.945, 0.955)))

    gap = []
    idx = {(r["H"], r["N"], r["state"]): r for r in XR
           if r["grid"] == "g11" and r["mu"] == 0.05 and r["kind"] == "chain"}
    for (H, N, st), r in idx.items():
        if H != "B03" or ("A", N, st) not in idx:
            continue
        a = idx[("A", N, st)]
        for w in ("mode_w100", "mode_w500", "mode_wlate"):
            gap.append(dict(N=N, state=st, window=w, d_x1=abs(r[w]["x1"] - a[w]["x1"]),
                            d_allcuts=max(abs(r[w][c] - a[w][c]) for c in cuts)))
        for w in ("S_w100", "S_w500", "S_wlate"):
            gap.append(dict(N=N, state=st, window=w, d_S=abs(r[w] - a[w])))
    mx1 = max(g["d_x1"] for g in gap if "d_x1" in g)
    mxa = max(g["d_allcuts"] for g in gap if "d_allcuts" in g)
    mxS = max(g["d_S"] for g in gap if "d_S" in g)
    put("l4x.B03_vs_A_mu0.05",
        "l4x: 11 modes, mu = 0.05, chain states to t = 1000: |(B, dE_tol 0.3) - (A)| in mode entropy "
        "(x1 cut and max over 5 cuts) and in one-body S, windows [100,200], [500,1000] (two keys)",
        dict(max_mode_x1_by_window={w: max(g["d_x1"] for g in gap if g["window"] == w)
                                    for w in ("mode_w100", "mode_w500", "mode_wlate")},
             max_mode_allcuts_by_window={w: max(g["d_allcuts"] for g in gap if g["window"] == w)
                                         for w in ("mode_w100", "mode_w500", "mode_wlate")},
             max_mode_x1=mx1, max_mode_allcuts=mxa, max_S=mxS, Ns=sorted({g["N"] for g in gap}), rows=gap),
        ["l4x/l4x.json rows (g11, mu 0.05, chain, H A / B03) mode_w*, S_w*"],
        chk("<= 0.35 nats, t <= 1000", mx1 <= 0.35,
            "0.34 holds for the l4 cut (x1) in t in [500, 1000] only; t in [100, 200] reaches 0.67 (all e, N = 6) "
            "and the other cuts 0.56 late; runs exist for N = 4-6 only; one-body S stays within 0.17"))

    g20 = {}
    for r in XR:
        if r["grid"] == "g20" and r["H"] == "A" and r["state"] == "emu" and r["mu"] == 0.3:
            g20[r["N"]] = dict(over_haar=r["mode_w100"]["x1"] / r["haar"]["mode_x1"],
                               over_shell_narrow=r["mode_w100"]["x1"] / r["shell"]["narrow"]["mode_x1"]
                               if r["shell"].get("narrow") else None,
                               over_shell_sigE=r["mode_w100"]["x1"] / r["shell"]["sigE"]["mode_x1"]
                               if r["shell"].get("sigE") else None)
    hr = [v["over_haar"] for v in g20.values()]
    put("l4x.g20_emu",
        "l4x: 20 modes, (A), e/mu, mu = 0.3, t in [100, 200]: mode entropy (x1) over sector Haar and "
        "over the energy shell, N = 4-6",
        g20, ["l4x/l4x.json rows (g20, H A, emu) mode_w100/x1, haar/mode_x1, shell/<shell>/mode_x1"],
        chk("0.73-0.86 of Haar, 0.93 of shell at N = 6",
            in_rng(min(hr), 0.725, 0.735) and in_rng(max(hr), 0.855, 0.865)
            and any(abs((g20[6][k] or 0) - 0.93) < 0.006 for k in ("over_shell_narrow", "over_shell_sigE"))))


# ============================================================ main
def main():
    c7c()
    c10()
    c1a()
    c9()
    c4()
    c3()
    CD = c6()
    accuracy()
    l1i3()
    l3()
    l2c()
    l5()
    l3cd(CD)
    l3j()
    l4()
    with open(os.path.join(HERE, "values.json"), "w") as f:
        json.dump(OUT, f, indent=1, default=float)

    def short(v, depth=0):
        if isinstance(v, float):
            return f"{v:.4g}"
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(short(x, depth + 1) for x in v[:12]) + (", ..." if len(v) > 12 else "") + "]"
        if isinstance(v, dict):
            if depth >= 2:
                return "{...}"
            return "{" + ", ".join(f"{k}: {short(x, depth + 1)}" for k, x in list(v.items())[:12]) \
                + (", ..." if len(v) > 12 else "") + "}"
        return str(v)
    lines = []
    for k, r in OUT.items():
        c = r.get("check")
        flag = "" if c is None else ("ok  " if c["ok"] else "FLAG")
        val = {kk: vv for kk, vv in r["value"].items() if kk not in ("rows", "per_case")} \
            if isinstance(r["value"], dict) else r["value"]
        lines.append(f"{flag} {k}: {short(val)}")
        if c is not None:
            lines.append(f"       compared with: {c['expected']}" + (f" ({c['comment']})" if c.get("comment") else ""))
    with open(os.path.join(HERE, "values.out"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
