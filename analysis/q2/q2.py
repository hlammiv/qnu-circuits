"""Q2a: census estimate of qubit resources for the headline designs.

No new circuits.  Each qutrit is embedded in two qubits (|11> unused), and the
per-gate qubit costs of analysis/q1 are applied to the stored qutrit censuses:

  near term   SUM -> 13 CNOT; the other gates of the Q1 step add 2.5% (Q1 split),
              so we quote 13 x SUM (bound from SUM alone) and the Q1-calibrated ratio.
  fault tol.  qubit rotations per step = 2 T_exact + zeta9 + single + 2 general
              + r_nd x nondiag, with r_nd = 2 for the full step (real Givens
              rotations: a controlled RY in the embedding) and the Q1 average
              (non-monomial rotations / count) for near-shell;
              exact qubit T per step = 12 x SUM_ft.  The FT censuses (analysis/l3cd)
              do not store SUM or qutrit-Clifford counts, so we give
                lower: SUM_ft = 0 (rotations only),
                proxy: SUM_ft = the near-term SUM per step (Q1: FT 2199 vs NT 2089).
              Qutrit Cliffords (F, S) that become qubit rotations are not counted.
  pricing     delta = eps / (n x rotations per step) per rotation (operator norm, as Q1);
              Ross-Selinger 3 log2(1/delta), RUS 9.2 + 3.82 log10(1/delta) T per rotation.
  prep        antisymmetrizer, l = 5: C(N,2)(27l+1) + 3 floor((N-2)^2/4) SUM and
              75 l C(N,2) qutrit T (Eq. antisym-cost) -> 13 CNOT / 12 T per SUM, 2 rot. per T.
  width       2 x qutrits (analysis/l3cd/derived.json widths; near-shell 20 / 28 from
              5N + max(pair block 7 / 8, antisymmetrizer ancillas)).

Inputs: ../l3cd/l3cd.json, ../l3cd/derived.json, ../q1/q1.json.  Output: q2.json, q2.out.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.dirname(HERE)
L3 = json.load(open(os.path.join(AN, "l3cd", "l3cd.json")))
DER = json.load(open(os.path.join(AN, "l3cd", "derived.json")))
Q1 = json.load(open(os.path.join(AN, "q1", "q1.json")))

NS = (3, 4, 5, 6, 8, 12, 16, 32)
EPS = (1e-3, 1e-2)
ELL = 5

sp = Q1["split"]["ft"]
R_ND_SHELL = sp["1q non-monomial"]["rot"] / sp["1q non-monomial"]["n"]
spn = Q1["split"]["nt"]
NT_CAL = sum(v["cnot"] for v in spn.values()) / spn["SUM-type"]["n"]


def C2(N):
    return N * (N - 1) // 2


def t_rs(d):
    return 3 * math.log2(1 / d)


def t_rus(d):
    return 9.2 + 3.82 * math.log10(1 / d)


def prep(N):
    s = C2(N) * (27 * ELL + 1) + 3 * ((N - 2) ** 2 // 4)
    t = 75 * ELL * C2(N)
    return {"cnot": 13 * s, "T": 12 * s, "rot": 2 * t}


def width(tr, grid, N):
    rows = {r["N"]: r for r in DER["widths"]["rows"]}
    anc = math.ceil((N - 1) / 2) + 1
    if tr == "full":
        r = rows.get(N)
        return (8 * N, r["A_ft"] if r else None)
    block = {"11": 6, "20": 7, "28": 8}[grid]
    w = 5 * N + max(block, anc)
    return (w, w)


def nt_sum(tr, grid, N):
    for r in DER["per_step_NT"][grid]["rows"]:
        if r["N"] == N:
            return r["A" if tr == "full" else "B"]
    return None


def ft_rows():
    """(treatment, grid, N, eps) -> FT census row with n_steps_Kmax and qutrit totals."""
    out = {}
    case = {"(A) 11": ("full", "11"), "(A) 20": ("full", "20"), "(B) 11 walk": ("near-shell", "11"),
            "(B) 20": ("near-shell", "20"), "(B) 28": ("near-shell", "28")}
    for r in L3["rows"]:
        if r["case"] in case:
            out[case[r["case"]] + (r["N"], r["eps"])] = r
    for r in L3["A28"]["rows"]:
        out[("full", "28", r["N"], r["eps"])] = r
    return out


def main():
    rows = ft_rows()
    res = []
    for (tr, grid, N, eps), r in sorted(rows.items()):
        if N not in NS or not any(abs(eps - e) < 1e-15 for e in EPS):
            continue
        n = r.get("n_steps_Kmax")
        cen = {k: r.get(k) for k in ("T_exact", "zeta9", "single", "general", "nondiag")}
        if n is None or any(v is None for v in cen.values()):
            continue
        r_nd = 2.0 if tr == "full" else R_ND_SHELL
        rot = (2 * cen["T_exact"] + cen["zeta9"] + cen["single"] + 2 * cen["general"]
               + r_nd * cen["nondiag"])
        s_nt = nt_sum(tr, grid, N)
        p = prep(N)
        delta = eps / (n * rot + p["rot"])
        out = {"treatment": tr, "grid": grid, "N": N, "eps": eps, "n_steps": n,
               "qutrits_nt_ft": width(tr, grid, N),
               "qubits_nt_ft": tuple(2 * w if w else None for w in width(tr, grid, N)),
               "nt_sum_step": s_nt,
               "qubit_cnot_step_bound": 13 * s_nt if s_nt else None,
               "qubit_cnot_step_cal": NT_CAL * s_nt if s_nt else None,
               "qubit_rot_step": rot, "delta": delta,
               "qutrit_Teq_total_CD_meas": r.get("Teq_CD_meas_Kmax")}
        for lab, f in (("RS", t_rs), ("RUS", t_rus)):
            tr_ = f(delta)
            lower = n * rot * tr_ + p["rot"] * tr_ + p["T"]
            proxy = lower + n * 12 * (s_nt or 0)
            out[f"qubit_Teq_total_{lab}_lower"] = lower
            out[f"qubit_Teq_total_{lab}_proxy"] = proxy
            q = out["qutrit_Teq_total_CD_meas"]
            out[f"ratio_{lab}_proxy_over_qutrit"] = proxy / q if q else None
        if abs(eps - 1e-2) < 1e-15:
            ntot = r.get("nt_sum_Kmax") or r.get("nt_sum_step", 0) * n
            out["qutrit_nt_sum_total"] = ntot
            out["qubit_cnot_total_cal"] = NT_CAL * (ntot - (C2(N) * (27 * ELL + 1) + 3 * ((N - 2) ** 2 // 4))) + p["cnot"] if ntot else None
        res.append(out)

    def cross(key, grid, eps):
        for N in NS:
            a = [x for x in res if x["treatment"] == "full" and x["grid"] == grid and x["N"] == N and abs(x["eps"] - eps) < 1e-15]
            b = [x for x in res if x["treatment"] == "near-shell" and x["grid"] == grid and x["N"] == N and abs(x["eps"] - eps) < 1e-15]
            if a and b and a[0].get(key) and b[0].get(key) and a[0][key] < b[0][key]:
                return N
        return None

    crossings = {g: {k: cross(k, g, 1e-3) for k in ("qubit_Teq_total_RS_proxy", "qubit_Teq_total_RUS_proxy",
                                                       "qubit_Teq_total_RS_lower", "qutrit_Teq_total_CD_meas")}
                 for g in ("11", "20", "28")}
    meta = {"r_nd_shell_Q1": R_ND_SHELL, "nt_calibration_Q1": NT_CAL, "N_grid": NS,
            "note": "first N in N_grid where full < near-shell; None = not within N_grid"}
    json.dump({"meta": meta, "rows": res, "crossings_eps1e-3": crossings},
              open(os.path.join(HERE, "q2.json"), "w"), indent=1)
    with open(os.path.join(HERE, "q2.out"), "w") as f:
        print(json.dumps(meta), file=f)
        print("tr grid N eps n | qubits(nt,ft) | CNOT/step(cal) | rot/step | qubitTeq RS proxy / lower | RUS proxy | qutrit CD | RS/qutrit", file=f)
        for x in res:
            print(f"{x['treatment']:10s} {x['grid']} {x['N']:3d} {x['eps']:.0e} {x['n_steps']:6d} | {x['qubits_nt_ft']} | "
                  f"{(x['qubit_cnot_step_cal'] or 0):.3g} | {x['qubit_rot_step']:.3g} | "
                  f"{x['qubit_Teq_total_RS_proxy']:.3g} / {x['qubit_Teq_total_RS_lower']:.3g} | "
                  f"{x['qubit_Teq_total_RUS_proxy']:.3g} | {(x['qutrit_Teq_total_CD_meas'] or 0):.3g} | "
                  f"{(x['ratio_RS_proxy_over_qutrit'] or 0):.3g}", file=f)
        print("crossings (eps 1e-3):", json.dumps(crossings), file=f)


if __name__ == "__main__":
    main()
