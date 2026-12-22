"""C6g: permutation-symmetric block encoding (LCU / qubitization + QSP) vs our Trotter circuits.

  python3 analysis/c6g/c6g.py data      # lambda tables, h1 range, exact spectral ranges (minutes)
  python3 analysis/c6g/c6g.py tables    # query counts, cost tables vs Trotter (seconds)

Construction (see RESULTS.md):
  H = sum_i h1(i) + sum_{i<j} H_ij,  H_ij = 2 mu sum_B lam_B |fhat_B><fhat_B| (x) Pi_sym,
  B = Z ((A)) or (Z, energy class) ((B), dE_tol = 0.3).
  Shifted: H - c = sum_i (h1(i) - c1) + sum_{i<j} (H_ij - mu lam_max),
  ||h1 - c1|| = a_k = (E_max - E_min)/2,  ||H_ij - mu lam_max|| = mu lam_max  (exact).
  LCU over terms (uniform over particles / unordered pairs):
      alpha = N a_k + C(N,2) mu lam_max.
  Each pair term is block-encoded by the C5 pair-term circuit A^dag W [R_anc] W^dag A with the
  phase layer M replaced by a (Z, class)-multiplexed ancilla rotation (same rotation count).
Query count: R = smallest degree with 2 sum_{k>R} |J_k(alpha t)| <= eps (Jacobi-Anger), Q = 2R
uses of the walk (one SELECT + PREP + PREP^dag + reflection each).

Inputs (read only): analysis/l3/l3.json (per-pair-term census law), analysis/l3cd/l3cd.json
(Trotter totals, compiled-census corrections, pricing), constants of analysis/c5w/RESULTS.md
for the (A) pair term.  Writes c6g.json (data and tables) and prints c6g.out text.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "l3cd"))
OUT = os.path.join(HERE, "c6g.json")

MU, DM21, DM31 = 0.3, 0.3, 1.0
DE_TOL = 0.3
T_FINAL = 6.0
EPS = (1e-2, 1e-3)
NS = (2, 3, 4, 5, 6, 8, 12, 16, 24, 32)


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(R):
    json.dump(R, open(OUT, "w"), indent=1)


# ----------------------------------------------------------------------------------------------
# data: lambda tables, h1 range, exact spectral ranges on the fermionic sector
# ----------------------------------------------------------------------------------------------
def grid(name):
    from qnu import grid as G
    return G.modes(3, flux=True) if name == "11" else G.modes(3, flux=False)


def lam_table(modes, dE_tol):
    from qnu import hamiltonians as HM
    lams = []
    for b, ci, c in HM.selected_classes(modes, dE_tol):
        lam = float(np.sum(np.abs(b.fvals[c]) ** 2))
        if lam > 1e-12:
            lams.append(dict(Z=list(b.Z), cls=ci, size=len(c), lam=lam))
    return lams


def h1_range(modes, P):
    from qnu import hamiltonians as HM
    ev = np.linalg.eigvalsh(HM.h_kin_1(modes, P).toarray())
    return float(ev.min()), float(ev.max())


def spec_range(modes, P, N, dE_tol, part):
    """(E_min, E_max) of H (part = full / int / kin) over all fermionic sectors."""
    from qnu import nbody as NB
    from scipy.sparse.linalg import eigsh
    kin = part in ("full", "kin")
    nunu = part in ("full", "int")
    lo, hi, dmax = np.inf, -np.inf, 0
    for Z, d in NB.sector_sizes(modes, N).items():
        if d == 0:
            continue
        H, _ = NB.sector_H(modes, P, N, Z, include_kin=kin, include_nunu=nunu, dE_tol=dE_tol)
        dmax = max(dmax, d)
        if d <= 2000:
            ev = np.linalg.eigvalsh(H.toarray())
            a, b = ev[0], ev[-1]
        else:
            a = eigsh(H, k=1, which="SA", return_eigenvectors=False, tol=1e-9)[0]
            b = eigsh(H, k=1, which="LA", return_eigenvectors=False, tol=1e-9)[0]
        lo, hi = min(lo, float(a)), max(hi, float(b))
    return lo, hi, dmax


def cmd_data():
    from qnu import hamiltonians as HM
    P = HM.Params(mu=MU, dm21=DM21, dm31=DM31)
    R = load()
    D = {}
    for g in ("11", "28"):
        m = grid(g)
        e0, e1 = h1_range(m, P)
        row = dict(modes=len(m), h1_min=e0, h1_max=e1, a_k=(e1 - e0) / 2)
        for tr, dt in (("A", None), ("B", DE_TOL)):
            L = lam_table(m, dt)
            lam = np.array([x["lam"] for x in L])
            row[tr] = dict(n_blocks=len(L), lam_max=float(lam.max()), lam_sum=float(lam.sum()),
                           lam_mean=float(lam.mean()), argmax=L[int(lam.argmax())],
                           a_p=MU * float(lam.max()),
                           a_p_unshifted=2 * MU * float(lam.max()),
                           a_p_lcu_sum=2 * MU * float(lam.sum()))
        D[g] = row
        print(g, json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "argmax"})
                             for k, v in row.items()}), flush=True)
    R["data"] = D
    save(R)

    # exact spectral ranges: ||H - c|| = (E_max - E_min)/2 against alpha
    S = []
    jobs = [("11", N) for N in (2, 3, 4)] + [("28", 2)]   # 28 modes N = 3: > 15 min per part on 1 core, not run
    for g, N in jobs:
        m = grid(g)
        for tr, dt in (("A", None), ("B", DE_TOL)):
            row = dict(grid=g, N=N, treatment=tr)
            for part in ("full", "int", "kin"):
                if part == "kin" and tr == "B":
                    row["kin"] = next(r["kin"] for r in S if (r["grid"], r["N"], r["treatment"]) == (g, N, "A"))
                    continue
                t0 = time.time()
                lo, hi, dmax = spec_range(m, P, N, dt, part)
                row[part] = dict(Emin=lo, Emax=hi, half_range=(hi - lo) / 2, dim_max=dmax,
                                 sec=round(time.time() - t0, 1))
            a_k, a_p = D[g]["a_k"], D[g][tr]["a_p"]
            row["alpha"] = N * a_k + math.comb(N, 2) * a_p
            row["alpha_int"] = math.comb(N, 2) * a_p
            row["alpha_kin"] = N * a_k
            row["alpha_over_norm"] = row["alpha"] / row["full"]["half_range"]
            row["alpha_int_over_norm"] = row["alpha_int"] / row["int"]["half_range"]
            S.append(row)
            print(g, N, tr, "alpha", round(row["alpha"], 3), "half-range", round(row["full"]["half_range"], 3),
                  "ratio", round(row["alpha_over_norm"], 2), "int ratio", round(row["alpha_int_over_norm"], 2),
                  row["full"]["dim_max"], row["full"]["sec"], "s", flush=True)
            R["spectra"] = S
            save(R)


# ----------------------------------------------------------------------------------------------
# tables: query counts and costs
# ----------------------------------------------------------------------------------------------
def bessel_degree(tau, eps):
    """Smallest R with 2 sum_{k>R} |J_k(tau)| <= eps (Jacobi-Anger truncation of e^{-i tau x})."""
    from scipy.special import jv
    kmax = int(tau + 40 * max(1.0, tau) ** (1 / 3) + 60)
    k = np.arange(kmax + 1)
    J = np.abs(jv(k, tau))
    tail = 2 * np.cumsum(J[::-1])[::-1]          # tail[R] = 2 sum_{k>=R} |J_k|
    tail = np.append(tail, 0.0)
    return int(np.argmax(tail[1:] <= eps))       # first R with 2 sum_{k>R} <= eps


# per-pair-term census (FT kinds) and NT SUM.  (B): L3 per-pair law (C5j / L2d, dE_tol 0.3);
# (A) 11: C5w (A) pair term (new mux, FT census of C5w.5); (A) 28: C5w.7 "pair sym xy"
# (1985 SUM, 3129 units), kind split of the (B) 28 law scaled to 3129 units, T scaled as (B).
def pair_census(T3):
    law = T3["tables"]["L3b"]["lawB_per_pair_per_register"]
    out = {}
    for g in ("11", "28"):
        ft, nt = law[f"{g} 0.3"]["ft"], law[f"{g} 0.3"]["nt"]
        out[("B", g)] = dict(T=ft["T"][0], zeta9=ft["zeta9"][0], single=ft["single"][0],
                             general=ft["general"][0], nondiag=ft["nondiag"][0], sum=nt["sum"][0],
                             src=f"L3 per-pair law '{g} 0.3' (C5j/C10g on 11, L2d on 28)")
    out[("A", "11")] = dict(T=336, zeta9=20, single=17, general=223, nondiag=50, sum=479,
                            src="C5w (A) pair term, new mux (C5w.5 FT census, C5w.2 SUM)")
    b28 = out[("B", "28")]
    u28 = b28["single"] + 2 * b28["general"] + 2 * b28["nondiag"]
    s = 3129 / u28
    out[("A", "28")] = dict(T=round(336 * b28["T"] / out[("B", "11")]["T"]), zeta9=round(b28["zeta9"] * s),
                            single=round(b28["single"] * s), general=round(b28["general"] * s),
                            nondiag=round(b28["nondiag"] * s), sum=1985,
                            src="C5w.7 pair sym xy (1985 SUM, 3129 units); kind split of (B) 28 law; T scaled (assumption)")
    return out


# kinetic BE per selected register: PMNS frame U, U^dag (2 non-diagonal) and a 33-value
# (11 modes) / 84-value (28 modes) multiplexed ancilla rotation loading h1's mass-basis spectrum.
def kin_census(g):
    nv = 33 if g == "11" else 84
    return dict(T=4 * nv, zeta9=0, single=nv, general=0, nondiag=2, sum=2 * nv)


QPR = 5           # qutrits per register on 11 and 28 modes (flavor + 2x2 balanced trits)
T_CSWAP = 8       # qutrit controlled swap: 2 controlled-SUM-class gates at 4 T (BRS17 Horner); assumption
SUM_CSWAP = 11    # NT: ~9 SUM-type per controlled-SUM (Bocharov et al. Horner) + 2 SUM; assumption


def select_overhead(N):
    """Swap-in / swap-out of registers i and j into two work slots by unary iteration (4 sweeps of
    N controlled register swaps) plus PREP / PREP^dag / reflection on the index registers."""
    nidx = 2 * max(1, math.ceil(math.log(N, 3)))
    T = 4 * N * QPR * T_CSWAP + 4 * 4 * N + 2 * 20 * nidx + 4 * (nidx + 4)
    return dict(T=T, zeta9=0, single=0, general=6, nondiag=0, sum=4 * N * QPR * SUM_CSWAP + 40 * nidx,
                idx_qutrits=nidx)


def add(*cs):
    keys = ("T", "zeta9", "single", "general", "nondiag", "sum")
    return {k: sum(c[k] for c in cs) for k in keys}


def cmd_tables():
    from l3cd import price, per_factor  # noqa: F401
    R = load()
    D = R["data"]
    T3 = json.load(open(os.path.join(ROOT, "analysis", "l3", "l3.json")))
    C = json.load(open(os.path.join(ROOT, "analysis", "l3cd", "l3cd.json")))
    corr = C["census_corr"]
    rowsT = {(r["case"], r["N"], r["eps"]): r for r in C["rows"]}
    rowsT.update({(r["case"], r["N"], r["eps"]): r for r in C["A28"]["rows"]})
    ext = {r["N"]: r for r in T3["tables"]["L3b"]["rows"]}
    PC = pair_census(T3)
    CASES = [("A", "11", "(A) 11", "(B) 11 walk"), ("B", "11", "(B) 11 walk", "(B) 11 walk"),
             ("A", "28", "(A) 28", "(B) 28"), ("B", "28", "(B) 28", "(B) 28")]
    tab = []
    for tr, g, tcase, ccase in CASES:
        a_k, a_p = D[g]["a_k"], D[g][tr]["a_p"]
        cr = corr[ccase]      # compiled-census ratios of the mux pair-term family ((B) 11 / (B) 20)
        for N in NS:
            alpha = N * a_k + math.comb(N, 2) * a_p
            sel = select_overhead(N)
            q = add(PC[(tr, g)], kin_census(g), sel)
            prepT = ext[N]["antisym"]["T"]
            prepS = ext[N]["antisym"]["sum"]
            for eps in EPS:
                Rdeg = bessel_degree(alpha * T_FINAL, eps)
                Q = 2 * Rdeg
                p = price(q, Q, prepT, eps, "CD", "meas", cr)
                pu = price(q, Q, prepT, eps, "CD", "unit", cr)
                tr_row = rowsT.get((tcase, N, eps))
                trot = tr_row["Teq_CD_meas_Kmax"] if tr_row else None
                trot_u = tr_row["Teq_CD_unit_Kmax"] if tr_row else None
                trot_nt = tr_row.get("A_NT_C6cW", tr_row)["nt_sum_Kmax"] if tr_row else None   # C6c-W NT (as committed)
                nsteps = tr_row["n_steps_Kmax"] if tr_row else None
                be_nt = Q * q["sum"] + prepS
                width_be = QPR * N + 2 * QPR + 6 + sel["idx_qutrits"] + 3
                tab.append(dict(treatment=tr, grid=g, N=N, eps=eps, alpha=alpha, alpha_t=alpha * T_FINAL,
                                R=Rdeg, Q=Q, per_query=q, delta=p["delta"],
                                be_Teq_CD_meas=p["total"], be_Teq_CD_unit=pu["total"],
                                be_step_Teq=p["step"], be_nt_sum=be_nt,
                                trotter_case=tcase, trotter_steps=nsteps, trotter_Teq_CD_meas=trot,
                                trotter_Teq_CD_unit=trot_u, trotter_nt_sum=trot_nt,
                                ratio_be_over_trotter=(p["total"] / trot) if trot else None,
                                ratio_nt=(be_nt / trot_nt) if trot_nt else None,
                                pair_applications_be=Q,
                                pair_applications_trotter=(nsteps * (2 * math.comb(N, 2) - N // 2)
                                                           if (nsteps and tr == "B") else None),
                                width_be=width_be,
                                width_trotter=(8 * N if tr == "A" else 5 * N + max(6, math.ceil((N - 1) / 2) + 1))))
    R["pair_census"] = {f"{k[0]} {k[1]}": v for k, v in PC.items()}
    R["kin_census"] = {g: kin_census(g) for g in ("11", "28")}
    R["assumptions"] = dict(T_cswap=T_CSWAP, sum_cswap=SUM_CSWAP, qutrits_per_register=QPR,
                            query_rule="Q = 2R, R = Jacobi-Anger degree at eps (poly); synthesis budget eps (total <= 2 eps, as L3)",
                            pricing="l3cd.price, Clifford+D measured / unitary, compiled-census ratios of the mux pair-term family")
    R["tables"] = tab
    save(R)

    print("alpha laws: alpha = N a_k + C(N,2) mu lam_max")
    for g in ("11", "28"):
        print(f"  {g} modes: a_k = {D[g]['a_k']:.4f};  (A) mu lam_max = {D[g]['A']['a_p']:.4f} "
              f"(lam_max {D[g]['A']['lam_max']:.4f}, {D[g]['A']['n_blocks']} blocks);  "
              f"(B) mu lam_max = {D[g]['B']['a_p']:.4f} (lam_max {D[g]['B']['lam_max']:.4f}, {D[g]['B']['n_blocks']} blocks)")
    if "spectra" in R:
        print("\nexact half-range of H on the fermionic sector vs alpha")
        for s in R["spectra"]:
            print(f"  {s['grid']:>2s} N={s['N']} ({s['treatment']}): alpha {s['alpha']:8.3f}  ||H-c|| {s['full']['half_range']:7.3f}"
                  f"  alpha/||H-c|| {s['alpha_over_norm']:5.2f}   int: {s['alpha_int']:7.3f} / {s['int']['half_range']:6.3f}"
                  f" = {s['alpha_int_over_norm']:5.2f}")
    print("\nT-equivalents to t = 6 (Clifford+D measured; Trotter = l3cd phase-fixed Kmax, compiled census)")
    print(f"{'case':10s} {'N':>3s} {'eps':>6s} {'alpha':>8s} {'Q':>7s} {'Trot n':>7s} {'BE Teq':>9s} {'Trot Teq':>9s}"
          f" {'BE/Trot':>8s} {'BE SUM':>9s} {'Trot SUM':>9s} {'NT ratio':>8s} {'width':>9s}")
    for r in tab:
        def f(x, fmt="9.2e"):
            return format(x, fmt) if x is not None else "-".rjust(9)
        print(f"({r['treatment']}) {r['grid']:5s} {r['N']:3d} {r['eps']:6.0e} {r['alpha']:8.2f} {r['Q']:7d} "
              f"{str(r['trotter_steps']):>7s} {r['be_Teq_CD_meas']:9.2e} {f(r['trotter_Teq_CD_meas'])} "
              f"{f(r['ratio_be_over_trotter'], '8.3f')} {r['be_nt_sum']:9.2e} {f(r['trotter_nt_sum'])} "
              f"{f(r['ratio_nt'], '8.3f')} {r['width_be']:4d}/{r['width_trotter']:<4d}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tables"
    {"data": cmd_data, "tables": cmd_tables}[cmd]()
