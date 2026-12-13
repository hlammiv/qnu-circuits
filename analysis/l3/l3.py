"""L3: resource estimates for treatments (A) and (B).

Builds the L3 tables from the committed json files of earlier tasks, plus two
small computations that were missing:

  census  the assembled (A) order-2 step (C6c W, fusion, kg, walk kinetic) on
          11 modes for N = 2..8 and 16, NT and FT, census only (no
          simulation); about 5 min.  Checks the exact a N + b C(N,2) law.
  bound   second-order Trotter commutator bound (Childs et al. Prop. 10, the
          form used by Amitrano et al. App. B) for the pairwise product: exact
          partial-sum evaluation at N = 3 (11 modes; 20 modes for (B)), and
          pattern norms for the triangle-inequality count at any N; about 1 min.
  tables  (default) everything else: L3a-L3d, the FT cost model; prints the
          tables and writes l3.json.  (B) 11 / 20-mode step costs are the
          C10g wrapped-label steps (c10g/c10g.json); Trotter constants for
          N = 6-8 (11 modes) are from l3e/l3e.json.

Run from the qnu-circuits root, one section at a time:

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 1800 \\
      python3 -W ignore analysis/l3/l3.py census bound tables > analysis/l3/l3.out'

No change to qnu/.  Every number in RESULTS.md comes from l3.json.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
AN = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "l3.json")

T_END = 6.0
EPS = [1e-2, 1e-3]
N_EXT = [8, 16, 32]
N_ALL = [2, 3, 4, 5, 6, 8, 12, 16, 24, 32]
KEYS = ["sum", "depth2", "T", "t_depth", "zeta9", "single", "general", "nondiag", "units_ii", "rot"]


def load(rel):
    with open(os.path.join(AN, rel)) as f:
        return json.load(f)


def C2(N):
    return N * (N - 1) // 2


def jdump(obj):
    with open(OUT, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)


def jload():
    if os.path.exists(OUT):
        with open(OUT) as f:
            return json.load(f)
    return {}


# --------------------------------------------------------------------------
# section census: (A) step on 11 modes for larger N (census only)
# --------------------------------------------------------------------------
def section_census(R):
    import importlib.util
    spec = importlib.util.spec_from_file_location("c6c_costs", os.path.join(AN, "c6c", "costs.py"))
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    from qnu import grid, twirl as TW, twirl_opt as TO
    tw = TW.build_twirl(grid.modes(3, True))
    out = {}
    for mode in ("nt", "ft"):
        Wd = TO.preset_W(tw, mode)
        for N in (2, 3, 4, 5, 6, 7, 8, 16):
            t0 = time.time()
            c, k = cc.step_census(tw, N, mode, 2, Wd, True)
            out[f"{mode} N{N}"] = dict(c, qutrits=k, s=round(time.time() - t0, 1))
            print(f"[census] (A) 11 modes {mode} N={N}: {c} qutrits {k} ({time.time() - t0:.0f} s)",
                  flush=True)
    # the N = 2..4 rows must reproduce analysis/c6c/costs.json
    ref = load("c6c/costs.json")["B"]
    for mode in ("nt", "ft"):
        for N in (2, 3, 4):
            r = ref[f"{mode} order2 N{N} C6c"]
            for key in KEYS:
                if key in r:
                    assert out[f"{mode} N{N}"][key] == r[key], (mode, N, key)
    print("[census] N = 2..4 reproduce c6c/costs.json exactly", flush=True)
    R["census_A11"] = out


# --------------------------------------------------------------------------
# section bound: commutator norms for the pairwise Strang step
# --------------------------------------------------------------------------
def section_bound(R):
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    from qnu import grid, hamiltonians as HM
    from qnu.pairwise import one_factorization
    P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)

    from scipy.sparse.linalg import LinearOperator

    # matrix-free operators: (apply, hermitian?) pairs; commutators never formed
    def op(A):
        A = sp.csr_matrix(A)
        return (lambda v: A @ v, True, A.shape[0])

    def comm(A, B):
        fa, ha, n = A
        fb, hb, _ = B
        # [A, B] of two Hermitian (or two anti-Hermitian) ops is anti-Hermitian, else Hermitian
        return (lambda v: fa(fb(v)) - fb(fa(v)), ha != hb, n)

    def add(*ops):
        n = ops[0][2]
        return (lambda v: sum(o[0](v) for o in ops), ops[0][1], n)

    def nrm(A):
        f, herm, n = A
        g = f if herm else (lambda v: 1j * f(v))
        L = LinearOperator((n, n), matvec=g, dtype=complex)
        return float(abs(eigsh(L, k=1, which="LM", return_eigenvectors=False, tol=1e-8)[0]))

    out = {}
    cases = [("11", (3, True), 0.3), ("11", (3, True), None), ("20", (4, True), 0.3)]
    for gname, gspec, dE in cases:
        t0 = time.time()
        m = grid.modes(*gspec)
        h1 = HM.h_kin_1(m, P).tocsr()
        h2 = HM.H_nunu(m, P, dE_tol=dE).tocsr()
        n = h1.shape[0]
        I = sp.identity(n, format="csr")
        N = 3
        dim = n ** N
        idx = np.arange(dim).reshape(n, n, n)

        def perm_matrix(p):
            q = idx.transpose(p).ravel()
            return sp.csr_matrix((np.ones(dim), (np.arange(dim), q)), shape=(dim, dim))

        h01 = sp.kron(h2, I, format="csr")
        Pm = {(0, 1): None, (0, 2): perm_matrix((0, 2, 1)), (1, 2): perm_matrix((2, 1, 0))}
        hp = {}
        for pr, Q in Pm.items():
            hp[pr] = h01 if Q is None else (Q @ h01 @ Q.T).tocsr()
        k = [sp.kron(sp.kron(h1, I), I, format="csr"), sp.kron(sp.kron(I, h1), I, format="csr"),
             sp.kron(sp.kron(I, I), h1, format="csr")]
        Kin = (k[0] + k[1] + k[2]).tocsr()
        # pattern norms (K = (0,1), M = (0,2), c = (1,2); kinetic on M)
        hK, hM, hc = op(hp[(0, 1)]), op(hp[(0, 2)]), op(hp[(1, 2)])
        kM = op(k[0] + k[2])
        cKM = comm(hM, hK)
        pat = {
            "h": nrm(op(h2)), "k": nrm(op(h1)),
            "c2": nrm(cKM),                       # ||[h_M, h_K]|| (3 registers)
            "KMM": nrm(comm(hM, cKM)),            # ||[h_M,[h_M,h_K]]||
            "KMK": nrm(comm(hK, cKM)),            # ||[h_K,[h_K,h_M]]|| = ||[h_K,[h_M,h_K]]||
            "KMc": nrm(comm(hc, cKM)),            # ||[h_c,[h_M,h_K]]||
            "kk": nrm(comm(kM, comm(kM, hM))),    # ||[k_M,[k_M,h_M]]||
            "Mk": nrm(comm(hM, comm(hM, kM))),    # ||[h_M,[h_M,k_M]]||
            "Lk": nrm(comm(hK, comm(hM, kM))),    # ||[h_L,[h_M,k_M]]||, L overlapping M
        }
        # exact partial-sum Prop. 10 at N = 3 for the three layers-cyclic orders
        lay = one_factorization(3)
        rots = [[p for L in lay[r:] + lay[:r] for p in L] for r in range(len(lay))]
        exact = []
        for order in rots:
            H = [op(Kin)] + [op(hp[tuple(sorted(p))]) for p in order]
            t1 = t2 = 0.0
            for g in range(len(H) - 1):
                S = add(*H[g + 1:])
                X = comm(S, H[g])
                t1 += nrm(comm(S, X))
                t2 += nrm(comm(H[g], comm(H[g], S)))
            exact.append({"order": [list(p) for p in order], "T1": t1, "T2": t2,
                          "alpha": t1 / 12 + t2 / 24})
        key = f"{gname} {'A' if dE is None else 'B' + str(dE)}"
        out[key] = {"patterns": pat, "exact_N3": exact, "dim_N3": dim,
                    "s": round(time.time() - t0, 1)}
        print(f"[bound] {key}: patterns {pat}; exact N=3 alpha {[e['alpha'] for e in exact]} "
              f"({time.time() - t0:.0f} s)", flush=True)
    R["bound"] = out


def alpha_count(pat, N):
    """Triangle-inequality count of Prop. 10 for [Kin] + layered pair order at N;
    4-register terms bounded by 2 ||[h_M,h_K]|| ||h||.  Returns alpha with
    ||S2(dt) - e^{-i dt H}|| <= alpha dt^3."""
    from qnu.pairwise import one_factorization
    order = [tuple(sorted(p)) for L in one_factorization(N) for p in L]
    G = len(order)
    four = 2 * pat["c2"] * pat["h"]
    t1 = t2 = 0.0
    sets = [set(p) for p in order]
    for i in range(G):
        K = sets[i]
        for j in range(i + 1, G):
            M = sets[j]
            if len(K & M) != 1:
                continue
            t2 += pat["KMK"]
            S = K | M
            t1 += pat["KMM"]  # L = M
            for l in range(i + 1, G):
                if l == j:
                    continue
                Lr = sets[l]
                ov = len(Lr & S)
                if ov == 2:
                    t1 += pat["KMc"]
                elif ov == 1:
                    t1 += four
    # kinetic as the first term
    t1 += G * (pat["Mk"] + 2 * (N - 2) * pat["Lk"])
    t2 += G * pat["kk"]
    return t1 / 12 + t2 / 24


# --------------------------------------------------------------------------
# section tables
# --------------------------------------------------------------------------
def solve_B(r3, r4):
    """Per-step metric = P(N) x + N y with P(3) = 5, P(4) = 10 (measured)."""
    out = {}
    for key in KEYS:
        if r3.get(key) is None or r4.get(key) is None:
            continue
        A = np.array([[5.0, 3.0], [10.0, 4.0]])
        x, y = np.linalg.solve(A, [r3[key], r4[key]])
        out[key] = (float(x), float(y))
    return out


def pairs_per_step(N):
    """Order-2 layered Strang step: 2 C(N,2) - floor(N/2) pair terms (the middle
    layer runs once at full dt).  Measured 5 (N = 3), 10 (N = 4)."""
    return 2 * C2(N) - N // 2


def B_formula(xy, N):
    return {k: pairs_per_step(N) * x + N * y for k, (x, y) in xy.items()}


def fit_A(rows):
    """Fit metric = a N + b C(N,2) + c on the given {N: row}; returns a, b, c."""
    Ns = sorted(rows)
    out = {}
    for key in KEYS:
        X = np.array([[N, C2(N), 1.0] for N in Ns])
        y = np.array([rows[N][key] for N in Ns], float)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = float(np.max(np.abs(X @ coef - y)))
        out[key] = {"a": float(coef[0]), "b": float(coef[1]), "c": float(coef[2]), "max_resid": res}
    return out


def antisym(N, L=5):
    """C9d formulas (compact layout), one-time state preparation."""
    return {"sum": C2(N) * (27 * L + 1) + 3 * ((N - 2) ** 2 // 4), "T": 75 * L * C2(N),
            "ancillas": math.ceil((N - 1) / 2) + 1}


# FT cost models: T per synthesized rotation unit at precision delta
LOG3 = math.log(3)


def c_unit(model, delta):
    L3 = math.log(1 / delta) / LOG3
    if model == "LB":       # counting lower bound, 8 log_6(1/delta) (c1a RESOURCES.md); heuristic
        return 8 * math.log(1 / delta) / math.log(6)
    if model == "PG":       # phase-gradient addition with the C1 exact adder: 72 b - 144 T, b = ceil(log3 1/delta)
        return 72 * math.ceil(L3) - 144
    if model == "MP":       # metaplectic chain, conditional upper bound: 39 * 16 log3(1/delta) (c3 RESULTS.md)
        return 624 * L3
    if isinstance(model, (int, float)):   # generic a log3(1/delta)
        return model * L3
    raise ValueError(model)


C_Z9 = 39  # T per zeta9-class gate (R-class, one borrowed ancilla; assumption)


def ft_total(step, n, offset_T, model, eps_synth, cz9=C_Z9, offset_units=0):
    """T-equivalents to run n steps: n (T + cz9 Z + c(delta) U) + prep T, with
    delta = eps_synth / (n U + offset units): linear (worst-case) error sum."""
    U = n * step["units_ii"] + offset_units
    delta = eps_synth / U
    c = c_unit(model, delta)
    tot = n * (step["T"] + cz9 * step["zeta9"] + c * step["units_ii"]) + offset_T + c * offset_units
    return tot, delta, c


def section_tables(R):
    c6c = load("c6c/costs.json")
    c10f = load("c10f/c10f.json")
    c5j = load("c5j/c5j.json")
    l1c2 = load("l1c2/l1c2.json")
    l2d = load("l2d/l2d.json")
    l2a = load("l2a/l2a.json")
    m1 = load("m1/validate.json")
    c6e2 = load("c6e2/c6e2.json")
    c6e3 = load("c6e3/c6e3.json")
    l1c = load("l1c/l1c.json")
    c10g = load("c10g/c10g.json")
    l3e = load("l3e/l3e.json")
    cen = R.get("census_A11", {})

    T = {}
    # ---------------- L3a: per-step primitives ----------------
    rows = []

    def row(label, src, N, nt, ft, qutrits, anc, note=""):
        r = {"case": label, "source": src, "N": N, "qutrits": qutrits, "ancillas": anc, "note": note}
        for k in ("sum", "depth2"):
            r["nt_" + k] = nt.get(k) if nt else None
        for k in KEYS:
            r["ft_" + k] = ft.get(k) if ft else None
        rows.append(r)
        return r

    # (A) 11 modes, C6c
    A11 = {}
    for N in (2, 3, 4):
        nt = c6c["B"][f"nt order2 N{N} C6c"]
        ft = c6c["B"][f"ft order2 N{N} C6c"]
        A11[N] = (nt, ft)
        row("(A) 11 flux, C6c", "c6c/costs.json B", N, nt, ft, nt["qutrits"], 3 * N)
    for N in (5, 6, 7, 8, 16):
        if f"nt N{N}" in cen:
            nt, ft = cen[f"nt N{N}"], cen[f"ft N{N}"]
            A11[N] = (nt, ft)
            row("(A) 11 flux, C6c", "l3 census (this task)", N, nt, ft, nt["qutrits"], 3 * N)
    # (A) 20 modes, C10f: N = 3 measured; others from the point fit (labelled)
    tz = c10f["twirl"]["z4-flux"]
    L20 = tz["L"]
    kin20 = c10f["kinetic"]["z4-flux"]
    A20_ab = {}
    for mode in ("nt", "ft"):
        s3 = c10f["stepa"][f"z4-flux/{mode}"]
        ab = {}
        pts = tz[mode]["points"]
        for key in ("sum", "T", "units_ii", "zeta9"):
            # per-point fit a N + b C(N,2) from N = 2, 3, checked at N = 4
            bp = pts["3"][key] - 1.5 * pts["2"][key]
            bp = bp / 1.5
            ap = (pts["2"][key] - bp) / 2
            assert abs(ap * 4 + bp * 6 - pts["4"][key]) < 1e-9, (mode, key)
            a = (2 * L20 - 1) * ap + kin20.get(key, 0)
            b = (s3[key] - 3 * a) / 3.0
            ab[key] = {"alpha": a, "beta": b, "a_point": ap, "beta_points": (2 * L20 - 1) * bp}
        A20_ab[mode] = ab
    for N in (2, 3, 4):
        nt3 = c10f["stepa"]["z4-flux/nt"]
        ft3 = c10f["stepa"]["z4-flux/ft"]
        if N == 3:
            nt, ft, src = nt3, ft3, "c10f/c10f.json stepa"
        else:
            nt = {"sum": A20_ab["nt"]["sum"]["alpha"] * N + A20_ab["nt"]["sum"]["beta"] * C2(N)}
            ft = {k: A20_ab["ft"][k]["alpha"] * N + A20_ab["ft"][k]["beta"] * C2(N) for k in A20_ab["ft"]}
            src = "formula (C10f point fit + N=3 step)"
        row("(A) 20 flux, C10f", src, N, nt, ft, 8 * N, 3 * N)
    # (B) 11 modes: C5j trees with the C10g wrapped Z label (c10g step parts,
    # z_label="wrapped"; the balanced C5j / C10g numbers are kept in "c10g_refresh")
    B = {}
    refresh = []
    for dE in ("0.0", "0.3", "1.0"):
        for N in (3, 4):
            st = c10g["parts"][f"step_z3-flux_N{N}_{dE}.json"]
            nt, ft = st["nt/wrapped"]["per_step"], st["ft/wrapped"]["per_step"]
            B[("11", dE, N)] = (nt, ft)
            refresh.append({"grid": "11", "dE": dE, "N": N,
                            "c5j_nt": c5j["step"][f"N{N}/{dE}/c5j nt"]["per_step"],
                            "c5j_mbu": c5j["step"][f"N{N}/{dE}/c5j mbu"]["per_step"],
                            "balanced_nt": st["nt/balanced"]["per_step"], "balanced_ft": st["ft/balanced"]["per_step"],
                            "wrapped_nt": nt, "wrapped_ft": ft, "variant_ft": st["ft/wrapped"]["variant"],
                            "qutrits": (st["nt/balanced"]["qutrits"], st["nt/wrapped"]["qutrits"])})
            if dE == "0.3":
                row(f"(B) 11 flux, C5j + C10g wrapped, dE {dE}, walk", "c10g/c10g.json parts (wrapped)", N, nt, ft,
                    st["nt/wrapped"]["qutrits"], st["nt/wrapped"]["ancillas"])
    # flagsq kinetic variant by substitution (exact additivity, checked on l1c2)
    kw, kq = l1c2["kin"]["walk"], l1c2["kin"]["flagsq mbu"]
    chk = l1c2["step"]["N3/0.3/mbu"]["per_step"], l1c2["step"]["N3/0.3/mbu walk"]["per_step"]
    for key in ("sum", "T", "units_ii", "single", "general"):
        assert chk[0][key] - chk[1][key] == 3 * (kq[key] - kw[key]), key
    for N in (3, 4):
        nt, ft = B[("11", "0.3", N)]
        ftq = dict(ft)
        for key in ("sum", "T", "t_depth", "single", "general", "nondiag", "zeta9", "units_ii"):
            ftq[key] = ft[key] + N * (kq[key] - kw[key])
        ftq["depth2"] = None
        ftq["t_depth"] = None
        B[("11q", "0.3", N)] = (nt, ftq)
        row("(B) 11 flux, C5j + C10g wrapped, dE 0.3, flagsq", "c10g wrapped + l1c2 kin (substitution)", N, None, ftq,
            5 * N + 6, 6,
            "flagsq: 5 ancillas in the shared block")
    # (B) 20 modes: L2d trees with the C10g wrapped Z label; 28 modes: L2d (the
    # wrapped label is the balanced one there, C10g)
    for g, gl in (("z4-flux", "20"), ("z3-full", "28")):
        for dE in ("0.0", "0.3", "1.0"):
            for N in (3, 4):
                st = l2d["step"][f"{g}_N{N}_{dE}"]
                if gl == "20":
                    sg = c10g["parts"][f"step_{g}_N{N}_{dE}.json"]
                    nt, ft = sg["nt/wrapped"]["per_step"], sg["ft/wrapped"]["per_step"]
                    q, anc = sg["nt/wrapped"]["qutrits"], sg["nt/wrapped"]["ancillas"]
                    lab, src = f"(B) 20 flux, L2d + C10g wrapped, dE {dE}, walk", "c10g/c10g.json parts (wrapped)"
                    refresh.append({"grid": "20", "dE": dE, "N": N,
                                    "balanced_nt": sg["nt/balanced"]["per_step"],
                                    "balanced_ft": sg["ft/balanced"]["per_step"],
                                    "wrapped_nt": nt, "wrapped_ft": ft, "variant_ft": sg["ft/wrapped"]["variant"],
                                    "qutrits": (sg["nt/balanced"]["qutrits"], q)})
                else:
                    nt, ft = st[f"{dE}/nt"]["per_step"], st[f"{dE}/ft"]["per_step"]
                    q, anc = st[f"{dE}/nt"]["qutrits"], 8
                    lab, src = f"(B) 28 full, L2d, dE {dE}, walk", "l2d/l2d.json"
                B[(gl, dE, N)] = (nt, ft)
                if dE == "0.3":
                    row(lab, src, N, nt, ft, q, anc)
    T["L3a"] = rows
    T["c10g_refresh"] = refresh

    # ---------------- L3b: scaling laws and extrapolation ----------------
    lawA = {mode: fit_A({N: A11[N][0 if mode == "nt" else 1] for N in A11 if N <= 8}) for mode in ("nt", "ft")}
    lawA_check = {}
    if 16 in A11:
        for mode in ("nt", "ft"):
            r16 = A11[16][0 if mode == "nt" else 1]
            lawA_check[mode] = {k: {"measured": r16[k],
                                    "law": lawA[mode][k]["a"] * 16 + lawA[mode][k]["b"] * C2(16) + lawA[mode][k]["c"]}
                                for k in ("sum", "T", "units_ii", "zeta9", "depth2", "t_depth")}
    # two-qutrit depth of the (A) step is linear in N for N >= 3 (registers run in parallel)
    depth_law = {}
    for mode in ("nt", "ft"):
        Nd = [N for N in A11 if 3 <= N <= 8]
        p1 = np.polyfit(Nd, [A11[N][0 if mode == "nt" else 1]["depth2"] for N in Nd], 1)
        depth_law[mode] = {"slope": float(p1[0]), "intercept": float(p1[1]),
                           "max_resid_3to8": float(max(abs(np.polyval(p1, N) - A11[N][0 if mode == "nt" else 1]["depth2"]) for N in Nd)),
                           "N16_measured": A11[16][0 if mode == "nt" else 1]["depth2"] if 16 in A11 else None,
                           "N16_law": float(np.polyval(p1, 16))}
    lawB = {}
    for (g, dE, N) in B:
        if N == 3 and (g, dE, 4) in B:
            lawB[f"{g} {dE}"] = {"nt": solve_B(B[(g, dE, 3)][0], B[(g, dE, 4)][0]),
                                 "ft": solve_B(B[(g, dE, 3)][1], B[(g, dE, 4)][1])}

    def A11_at(N, mode):
        i = 0 if mode == "nt" else 1
        if N in A11:
            return dict(A11[N][i], kind="measured")
        L = lawA[mode]
        return {k: L[k]["a"] * N + L[k]["b"] * C2(N) + L[k]["c"] for k in L} | {"kind": "extrapolated"}

    def A20_at(N, mode):
        ab = A20_ab[mode]
        return {k: ab[k]["alpha"] * N + ab[k]["beta"] * C2(N) for k in ab} | {
            "kind": "measured" if N == 3 else "extrapolated"}

    def B_at(g, dE, N, mode):
        r = B_formula(lawB[f"{g} {dE}"][mode], N)
        r["kind"] = "measured" if N in (3, 4) else "extrapolated"
        return r

    ext = []
    for N in N_ALL:
        e = {"N": N, "pairs_per_step_B": pairs_per_step(N)}
        e["A11_nt"] = A11_at(N, "nt")
        e["A11_ft"] = A11_at(N, "ft")
        e["A20_nt"] = A20_at(N, "nt")
        e["A20_ft"] = A20_at(N, "ft")
        for g in ("11", "11q", "20", "28"):
            e[f"B{g}_nt"] = B_at(g, "0.3", N, "nt")
            e[f"B{g}_ft"] = B_at(g, "0.3", N, "ft")
        e["qutrits_A"] = 8 * N
        a = antisym(N)
        # 11-mode wrapped pair term: 2 x 5 register + 6 shared qutrits (C10g)
        e["qutrits_B_serial"] = 5 * N + max(6, a["ancillas"])
        e["qutrits_B_parallel"] = 5 * N + 6 * (N // 2)
        e["antisym"] = a
        # parallel-layer (B) depth model: (2 n_layers - 1) layers of one pair term each
        nl = N - 1 if N % 2 == 0 else N
        e["B11_depth2_parallel_model"] = (2 * nl - 1) * lawB["11 0.3"]["nt"]["depth2"][0] + lawB["11 0.3"]["nt"]["depth2"][1]
        ext.append(e)
    T["L3b"] = {"lawA11": lawA, "lawA11_check16": lawA_check, "depthA11": depth_law, "A20_alpha_beta": A20_ab,
                "lawB_per_pair_per_register": lawB, "rows": ext,
                "notes": {"A_qutrits": "N x (5 register + 3 pool); antisymmetrizer reuses the pool",
                          "B_qutrits": "11 modes, wrapped label (C10g): 5 N + shared 6-qutrit block (serial pair terms); "
                                       "C9d needs ceil((N-1)/2)+1 ancillas",
                          "B_parallel": "model, not built: floor(N/2) blocks, one Strang layer at a time",
                          "twirl_L": {"11": 28, "20": L20}}}

    # ---------------- L3c: empirical Trotter constants ----------------
    emp = []

    def addK(case, N, dt, err, src):
        K = err / dt ** 2
        emp.append({"case": case, "N": N, "dt": dt, "err6": err, "K": K, "C": K / T_END, "source": src})

    # (A) collective kg (the circuit), 11 modes
    for x in c6e3["runs"]:
        if (x["N"] == 2 and x["order"] == 2 and x["dt"] == 0.1 and x["sharing"] == "det"
                and x["model"] == "angle" and x["comps"] == "all"):
            addK("(A) coll kg 11", 2, 0.1, x["trotter"][-1], "c6e3/c6e3.json (one state)")
            break
    fin = [f for f in m1["finals"] if f["scheme"] == "circuit" and f["order"] == 2 and f["dt"] == 0.05][0]
    addK("(A) coll kg 11", 3, 0.05, max(fin["err_A"]), "m1/validate.json (max of 3 states)")
    addK("(A) coll kg 11", 4, 0.05, max(l2a["summary"]["classical err_A(6)"]["0.05"]), "l2a/l2a.json (max of 3)")
    # (A) pairwise layered (reference for the bound)
    finp = [f for f in m1["finals"] if f["scheme"] == "pairwise equal dt" and f["order"] == 2 and f["dt"] == 0.05][0]
    addK("(A) pairwise 11", 3, 0.05, max(finp["err_A"]), "m1/validate.json")
    addK("(A) pairwise 11", 4, 0.05, c6e2["a4"]["runs"]["spw-layers-cyclic"]["0.05"]["errA_T"], "c6e2/c6e2.json")
    addK("(A) pairwise 11", 5, 0.05, c6e2["a5"]["runs"]["spw-layers-cyclic"]["0.05"]["errA_T"], "c6e2/c6e2.json")
    # (B) dE 0.3 layered pairwise
    tr = l2d["summary"]["trotter"]
    for g, gl in (("z3-flux", "11"), ("z4-flux", "20"), ("z3-full", "28")):
        for N in (3, 4):
            for suf in ("", "_mid"):
                k = f"{g}_N{N}_0.3{suf}"
                if k in tr and "layers-cyclic" in tr[k]:
                    r = tr[k]["layers-cyclic"]
                    addK(f"(B) 0.3 {gl}" + (" mid" if suf else ""), N, r["dt"][-1], r["errA6"][-1],
                         "l2d/l2d.json summary.trotter")
    # N >= 5 (11 modes): l3e K_for_l3, the max over the states run at each N (two at
    # N = 5, 6: the c6e2 state chain and a second, y-symmetric one; one at N = 7, 8)
    for trt, case in (("A", "(A) coll kg 11"), ("B", "(B) 0.3 11")):
        for Ns_, r in sorted(l3e["K_for_l3"][trt].items(), key=lambda x: int(x[0])):
            if int(Ns_) >= 5:
                addK(case, int(Ns_), r["dt"], r["err"],
                     f"l3e/l3e.json (max of {r['n_states']} state(s): {r['state']}; {r['source']})")
    # linearity in t (l2a classical, dt = 0.05): err(t) = C t dt^2
    ser = l2a["classical"]["0.05"]["series"]
    ts = np.array([s["t"] for s in ser])
    es = np.array([max(s["err_A"]) for s in ser])
    m = ts > 0
    Cfit = float(np.sum(ts[m] * es[m]) / np.sum(ts[m] ** 2) / 0.05 ** 2)
    Caff = np.polyfit(ts[m], es[m] / 0.05 ** 2, 1)
    lin = {"C_through_origin": Cfit, "affine_slope": float(Caff[0]), "affine_intercept": float(Caff[1]),
           "C_from_t6": float(es[-1] / 6 / 0.05 ** 2), "series_err_over_dt2": (es / 0.05 ** 2).tolist(),
           "t": ts.tolist()}

    def Kof(case, N):
        c = [e for e in emp if e["case"] == case and e["N"] == N]
        return c[0]["K"] if c else None

    KFIT = {"(A) coll kg 11": l3e["fits"]["A"], "(B) 0.3 11": l3e["fits"]["B"]}
    KFORM = ["prop"]          # "prop": K = b N on N >= 5 (used); "affine": sensitivity check

    def Kmodel(case, N):
        """K used for step counts: measured where available (11 modes: N <= 8 for
        (A), N <= 6 for (B), l3e).  Beyond the largest measured N: the l3e fit
        K = b N on N >= 5 (11 modes; extrapolation), or for the 20 / 28-mode (B)
        grids the K at their largest measured N (4) scaled by the 11-mode (B)
        ratio K11(N) / K11(4) (assumption).  Below the smallest measured N: the
        K there."""
        Ns = sorted(e["N"] for e in emp if e["case"] == case)
        if N in Ns:
            return Kof(case, N), "measured"
        if N < Ns[0]:
            return Kof(case, Ns[0]), f"K of N={Ns[0]} (assumption)"
        if case in KFIT:
            f = KFIT[case][KFORM[0]]
            return f["a"] + f["b"] * N, f"fit {f['form']} on N={f['N'][0]}..{f['N'][-1]} (l3e), extrapolated"
        if case in ("(B) 0.3 20", "(B) 0.3 28"):
            k11, _ = Kmodel("(B) 0.3 11", N)
            return (Kof(case, Ns[-1]) * k11 / Kof("(B) 0.3 11", Ns[-1]),
                    f"K(N={Ns[-1]}) x K11(N)/K11({Ns[-1]}) (assumption)")
        return Kof(case, Ns[-1]), f"flat from N={Ns[-1]} (assumption)"

    def nsteps(K, eps):
        return math.ceil(T_END * math.sqrt(K / eps))

    # rigorous bound vs empirical
    bnd = R.get("bound", {})
    bound_rows = []
    for key, case in (("11 B0.3", "(B) 0.3 11"), ("11 A", "(A) pairwise 11"), ("20 B0.3", "(B) 0.3 20")):
        if key not in bnd:
            continue
        pat = bnd[key]["patterns"]
        ex = max(e["alpha"] for e in bnd[key]["exact_N3"])
        for N in (3, 4, 5, 8, 16, 32):
            a = alpha_count(pat, N)
            K = Kof(case, N)
            bound_rows.append({"case": key, "N": N, "alpha_count": a, "alpha_exact_N3": ex if N == 3 else None,
                               "C_emp": K / T_END if K else None,
                               "ratio_count_over_emp": a / (K / T_END) if K else None,
                               "ratio_exact_over_emp": ex / (K / T_END) if (K and N == 3) else None,
                               "steps_bound_eps1e-3": math.ceil(T_END * math.sqrt(T_END * a / 1e-3))})
    T["L3c"] = {"empirical": emp, "linearity_l2a_N4": lin, "bound": bound_rows}

    # step counts and totals
    cases_tot = {
        "(A) 11": ("(A) coll kg 11", lambda N, m: A11_at(N, m)),
        "(A) 20": ("(A) coll kg 11", lambda N, m: A20_at(N, m)),   # K from 11 modes (assumption)
        "(B) 11 walk": ("(B) 0.3 11", lambda N, m: B_at("11", "0.3", N, m)),
        "(B) 11 flagsq": ("(B) 0.3 11", lambda N, m: B_at("11q", "0.3", N, m)),
        "(B) 20": ("(B) 0.3 20", lambda N, m: B_at("20", "0.3", N, m)),
        "(B) 28": ("(B) 0.3 28", lambda N, m: B_at("28", "0.3", N, m)),
    }
    tot = []
    for name, (kc, fn) in cases_tot.items():
        for N in N_ALL:
            K, kk = Kmodel(kc, N)
            if name == "(A) 20":
                kk = "K of (A) 11 modes (assumption)" + ("" if kk == "measured" else "; " + kk)
            nt, ft = fn(N, "nt"), fn(N, "ft")
            prep = antisym(N)
            for eps in EPS:
                n = nsteps(K, eps)
                d = {"case": name, "N": N, "eps": eps, "K": K, "K_kind": kk, "n_steps": n,
                     "nt_sum_total": n * nt["sum"] + prep["sum"], "ft_T_total_raw": n * ft["T"] + prep["T"],
                     "step_kind": nt.get("kind", ft.get("kind"))}
                for model in ("LB", "PG", "MP"):
                    teq, delta, c = ft_total(ft, n, prep["T"], model, eps)
                    d[f"Teq_{model}"] = teq
                    d[f"delta_{model}"] = delta
                    d[f"c_{model}"] = c
                d["Teq_PG_z9free"] = ft_total(ft, n, prep["T"], "PG", eps, cz9=0)[0]
                tot.append(d)
    T["totals"] = tot
    curve = []
    for name in ("(A) 11", "(B) 11 walk", "(B) 11 flagsq", "(B) 20"):
        kc, fn = cases_tot[name]
        for N in (4, 16):
            K, kk = Kmodel(kc, N)
            ft = fn(N, "ft")
            for eps in np.logspace(-4, -1, 13):
                n = nsteps(K, eps)
                curve.append({"case": name, "N": N, "eps": float(eps), "n_steps": n,
                              **{f"Teq_{m}": ft_total(ft, n, antisym(N)["T"], m, float(eps))[0]
                                 for m in ("LB", "PG", "MP")}})
    T["curve"] = curve

    # FT per-step T-equivalents at a fixed reference precision, and crossovers
    def teq_step(ft, c, cz9=C_Z9):
        return ft["T"] + cz9 * ft["zeta9"] + c * ft["units_ii"]

    cross = {}
    for model in ("LB", "PG", "MP"):
        c = c_unit(model, 1e-10)
        prev = None
        for N in range(3, 200):
            a = teq_step(A11_at(N, "ft"), c)
            b = teq_step(B_at("11", "0.3", N, "ft"), c)
            if prev is not None and a < b:
                cross[f"per_step {model}"] = N
                break
            prev = (a, b)
        for N in range(3, 200):
            KA, _ = Kmodel("(A) coll kg 11", N)
            KB, _ = Kmodel("(B) 0.3 11", N)
            a = nsteps(KA, 1e-3) * teq_step(A11_at(N, "ft"), c)
            b = nsteps(KB, 1e-3) * teq_step(B_at("11", "0.3", N, "ft"), c)
            if a < b:
                cross[f"to_t6_eps1e-3 {model}"] = N
                break
    # sensitivity of the to-t6 crossover to the K extrapolation (affine fit)
    KFORM[0] = "affine"
    for model in ("LB", "PG", "MP"):
        c = c_unit(model, 1e-10)
        for N in range(3, 200):
            KA, _ = Kmodel("(A) coll kg 11", N)
            KB, _ = Kmodel("(B) 0.3 11", N)
            if nsteps(KA, 1e-3) * teq_step(A11_at(N, "ft"), c) < nsteps(KB, 1e-3) * teq_step(B_at("11", "0.3", N, "ft"), c):
                cross[f"to_t6_eps1e-3 {model}, affine K fit"] = N
                break
    KFORM[0] = "prop"
    for N in range(3, 400):
        if A11_at(N, "nt")["sum"] < B_at("11", "0.3", N, "nt")["sum"]:
            cross["per_step NT SUM"] = N
            break
    for N in range(3, 400):
        KA, _ = Kmodel("(A) coll kg 11", N)
        KB, _ = Kmodel("(B) 0.3 11", N)
        if nsteps(KA, 1e-3) * A11_at(N, "nt")["sum"] < nsteps(KB, 1e-3) * B_at("11", "0.3", N, "nt")["sum"]:
            cross["to_t6_eps1e-3 NT SUM"] = N
            break
    # walk vs flagsq kinetic (per register): break-even T per unit
    kin = {"walk": kw, "flagsq mbu": kq,
           "breakeven_T_per_unit": (kq["T"] - kw["T"]) / (kw["units_ii"] - kq["units_ii"])}
    # sensitivity in a (generic a log3(1/delta)) for N = 4 and N = 16, eps 1e-3
    sens = []
    for a in (2, 5, 10, 20, 50, 100, 200, 624):
        for N in (4, 16):
            d = {"a": a, "N": N}
            for name in ("(A) 11", "(B) 11 walk", "(B) 11 flagsq", "(B) 20"):
                kc, fn = cases_tot[name]
                K, _ = Kmodel(kc, N)
                n = nsteps(K, 1e-3)
                d[name] = ft_total(fn(N, "ft"), n, antisym(N)["T"], a, 1e-3)[0]
            sens.append(d)
    # C6e3 empirical deterministic-compile factor for (A) (instead of linear sum)
    c6e3_note = {"synth_err_det_over_eps": [80, 170],
                 "source": "c6e3/RESULTS.md (order 2, N = 2, 3, dt = 0.2, t = 6)"}
    T["FT"] = {"crossover_A_beats_B_11": cross, "kinetic": kin, "sensitivity_a": sens,
               "c_unit_examples": {m: {str(d): c_unit(m, d) for d in (1e-6, 1e-8, 1e-10, 1e-12)}
                                   for m in ("LB", "PG", "MP")},
               "c_z9": C_Z9, "c6e3_det": c6e3_note}

    # ---------------- L3d: Turro et al. baseline ----------------
    # Turro et al. (arXiv:2407.13914) Table II: two-qudit gates per pair interaction.
    turro_pair = {"qutrit CX (all-to-all / linear)": 4, "qubit CNOT circuit B, all-to-all": 18,
                  "qubit CNOT circuit B, linear chain": 30}
    # Eq. (19): N_CX [k C(N,2) - (ceil(k/2)-1) ceil(N/2) - floor((k-1)/2) floor(N/2)] for k sweeps
    # (SW, SW^-1 alternating; one sweep pair = one Strang step).  Per Strang step (2 sweeps, k large):
    # N_CX (2 C(N,2) - N).  FT: each pair gate is 4 SUM-type Cliffords + one generic single-qutrit
    # G(theta) (c3/RESULTS.md) = 1 non-diagonal gate = 2 rotation units in model (ii), 0 T.
    turro = []
    for N in N_ALL:
        per = max(2 * C2(N) - N, 1)  # N = 2: one pair, all sweeps merge
        ours11 = B_at("11", "0.3", N, "nt")
        ours20 = B_at("20", "0.3", N, "nt")
        oursft = B_at("11", "0.3", N, "ft")
        turro.append({"N": N, "pair_gates_per_strang_step": per,
                      "qutrit_CX": 4 * per, "qubit_CNOT_a2a": 18 * per, "qubit_CNOT_linear": 30 * per,
                      "qutrit_depth2_linear": 4 * (2 * N - 1),
                      "ft_units": 2 * per, "ft_T": 0,
                      "ours_B11_sum": ours11["sum"], "ours_B20_sum": ours20["sum"],
                      "ours_A11_sum": A11_at(N, "nt")["sum"],
                      "ratio_B11_over_qutrit": ours11["sum"] / (4 * per),
                      "ratio_B20_over_qutrit": ours20["sum"] / (4 * per),
                      "ratio_B11_over_qubitCNOT": ours11["sum"] / (18 * per),
                      "ratio_A11_over_qutrit": A11_at(N, "nt")["sum"] / (4 * per),
                      "ours_B11_units": oursft["units_ii"], "ours_B11_T": oursft["T"],
                      "ratio_units_B11": oursft["units_ii"] / (2 * per)})
    T["L3d"] = {"turro_pair": turro_pair, "rows": turro,
                "eq19_check_N4_k3": 4 * (3 * C2(4) - (math.ceil(3 / 2) - 1) * math.ceil(4 / 2)
                                         - ((3 - 1) // 2) * (4 // 2)),
                "notes": "Turro: forward scattering, one momentum per neutrino, all-to-all J_ij, "
                         "swap network; ours: full momentum exchange on 11/20 modes. Per step only; "
                         "no Trotter constant for their model in this repo."}
    R["tables"] = T
    return T


def fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    if isinstance(x, float) and abs(x - round(x)) > 1e-6:
        return f"{x:.{nd}g}"
    return f"{int(round(x))}"


def print_tables(T):
    print("\n== L3a: per order-2 step (NT: SUM, depth2; FT: T, T-depth, zeta9, single, general, nondiag, units_ii) ==")
    for r in T["L3a"]:
        print(f"{r['case']:38s} N={r['N']:2d} | NT {fmt(r['nt_sum']):>7s} {fmt(r['nt_depth2']):>6s} | FT T {fmt(r['ft_T']):>7s} "
              f"Td {fmt(r['ft_t_depth']):>6s} z9 {fmt(r['ft_zeta9']):>6s} s {fmt(r['ft_single']):>5s} g {fmt(r['ft_general']):>5s} "
              f"nd {fmt(r['ft_nondiag']):>6s} U {fmt(r['ft_units_ii']):>6s} rot {fmt(r['ft_rot']):>5s} | q {r['qutrits']} [{r['source']}]")
    L = T["L3b"]
    print("\n== L3b: (A) 11 modes fits metric = a N + b C(N,2) + c over N = 2..8 ==")
    for mode in ("nt", "ft"):
        for k, v in L["lawA11"][mode].items():
            print(f"  {mode} {k:9s} a={v['a']:.2f} b={v['b']:.2f} c={v['c']:.2f} max resid {v['max_resid']:.3g}")
    print("  N = 16 check:", L["lawA11_check16"])
    print("  (A) 11 depth2 linear law (N >= 3):", L["depthA11"])
    print("  (A) 20 modes alpha/beta:", L["A20_alpha_beta"])
    print("  (B) per pair term / per register (from N = 3, 4):")
    for g, v in L["lawB_per_pair_per_register"].items():
        print(f"   {g}: nt sum {v['nt']['sum']}, depth2 {v['nt']['depth2']}; ft T {v['ft']['T']}, units {v['ft']['units_ii']}, z9 {v['ft']['zeta9']}")
    print("\n  N  | A11 SUM  A11 T  A11 U | A20 SUM | B11 SUM  B11 T  B11 U | B20 SUM | qA  qB(ser) qB(par) | prep SUM/T")
    for e in L["rows"]:
        print(f"  {e['N']:2d} | {fmt(e['A11_nt']['sum']):>8s} {fmt(e['A11_ft']['T']):>7s} {fmt(e['A11_ft']['units_ii']):>6s} "
              f"| {fmt(e['A20_nt']['sum']):>8s} | {fmt(e['B11_nt']['sum']):>7s} {fmt(e['B11_ft']['T']):>6s} {fmt(e['B11_ft']['units_ii']):>6s} "
              f"| {fmt(e['B20_nt']['sum']):>8s} | {e['qutrits_A']:3d} {e['qutrits_B_serial']:4d} {e['qutrits_B_parallel']:4d} "
              f"| {e['antisym']['sum']}/{e['antisym']['T']}  [{e['A11_nt']['kind']}/{e['B11_nt']['kind']}]")
    C = T["L3c"]
    print("\n== L3c: empirical constants K = err_A(6)/dt^2, C = K/6 ==")
    for e in C["empirical"]:
        print(f"  {e['case']:18s} N={e['N']} dt={e['dt']} err6={e['err6']:.3g} K={e['K']:.3g} C={e['C']:.3g}  [{e['source']}]")
    print("  linearity (l2a N=4):", {k: v for k, v in C["linearity_l2a_N4"].items() if not isinstance(v, list)})
    print("  bound vs empirical:")
    for b in C["bound"]:
        print(f"   {b['case']:8s} N={b['N']:2d} alpha_count={b['alpha_count']:.4g} alpha_exact3={fmt(b['alpha_exact_N3'], 4)} "
              f"C_emp={fmt(b['C_emp'], 3)} ratio={fmt(b['ratio_count_over_emp'], 3)} / {fmt(b['ratio_exact_over_emp'], 3)} "
              f"steps(1e-3)={b['steps_bound_eps1e-3']}")
    print("\n== totals to t = 6 (PG model unless noted) ==")
    for d in T["totals"]:
        if d["N"] in (3, 4, 8, 16, 32):
            print(f"  {d['case']:14s} N={d['N']:2d} eps={d['eps']:.0e} K={d['K']:.3g} n={d['n_steps']:4d} NT SUM {d['nt_sum_total']:.3g} "
                  f"FT T raw {d['ft_T_total_raw']:.3g} Teq LB {d['Teq_LB']:.3g} PG {d['Teq_PG']:.3g} MP {d['Teq_MP']:.3g} "
                  f"(delta {d['delta_PG']:.1e}, c_PG {d['c_PG']:.0f}) [{d['step_kind']}; K {d['K_kind']}]")
    print("\n== FT ==")
    print("  crossover N where (A) 11 beats (B) 11:", T["FT"]["crossover_A_beats_B_11"])
    print("  kinetic:", T["FT"]["kinetic"]["breakeven_T_per_unit"], "T per unit break-even (walk vs flagsq)")
    print("  c_unit examples:", T["FT"]["c_unit_examples"])
    for s in T["FT"]["sensitivity_a"]:
        print("  sens", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in s.items()})
    print("\n== L3d: Turro et al. per Strang step ==")
    print("  pair gates:", T["L3d"]["turro_pair"], " Eq.19 check N=4,k=3:", T["L3d"]["eq19_check_N4_k3"])
    for r in T["L3d"]["rows"]:
        print(f"  N={r['N']:2d} qutrit CX {r['qutrit_CX']:6d} qubit CNOT {r['qubit_CNOT_a2a']:7d} | ours B11 {fmt(r['ours_B11_sum']):>8s} "
              f"({r['ratio_B11_over_qutrit']:.0f}x qutrit, {r['ratio_B11_over_qubitCNOT']:.0f}x CNOT) B20 {r['ratio_B20_over_qutrit']:.0f}x "
              f"A11 {r['ratio_A11_over_qutrit']:.0f}x | FT units {r['ft_units']} vs {fmt(r['ours_B11_units'])} ({r['ratio_units_B11']:.0f}x) + {fmt(r['ours_B11_T'])} T")


def main(argv):
    secs = argv or ["tables"]
    R = jload()
    if "census" in secs:
        section_census(R)
        jdump(R)
    if "bound" in secs:
        section_bound(R)
        jdump(R)
    if "tables" in secs:
        T = section_tables(R)
        jdump(R)
        print_tables(T)


if __name__ == "__main__":
    main(sys.argv[1:])
