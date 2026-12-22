"""ANU2: a collective, leak-free (A)-style Trotter step for the nu-nubar term.

Run from anywhere:  python3 analysis/anu2/anu2.py [parts]   (parts: labels alg rec trot gate cost; default all)
Writes analysis/anu2/anu2_<part>.json (and prints a log).  Small: seconds to minutes.

labels : twirl lengths (nu-nu Z labels, crossed nu-nubar labels, joint) on 4/11/20/28/35 modes.
alg    : the MUB identities behind the 3 x 4 group decomposition.
rec    : H_nunubar reconstructed from the 12 L groups vs qnu.antinu.H_nunubar (4, 11 modes);
         also with the nu-nu-only label (fails where it does not separate the crossed momenta).
trot   : collective steps on 4 modes vs exact exponentials: H_nunubar alone (1+1, 2+1), and the
         full H (kinetic + nu-nu + nu-nubar) in the 2+1 sector with one shared point sequence.
gate   : gate-level twirl point (actual W, flags, T_1) vs the exact group exponentials, leak.
cost   : census of one point on 11 modes (C6c W), nu-nubar vs nu-nu, NT and FT.
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from qnu import grid  # noqa: E402
from qnu import hamiltonians as HM  # noqa: E402
from qnu import antinu as AN  # noqa: E402
from qnu import twirl as TW  # noqa: E402
from qnu import twirl_opt as TO  # noqa: E402

P = HM.Params(mu=0.3)
GRIDS = {"4": (2, True), "11": (3, True), "20": (4, True), "28": (3, False), "35": (5, True)}
parts = sys.argv[1:] or ["labels", "alg", "rec", "trot", "gate", "cost"]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def dump(name, obj):
    obj["nb_gamma"] = list(AN.NB_GAMMA)
    with open(os.path.join(HERE, f"anu2_{name}.json"), "w") as fh:
        json.dump(obj, fh, indent=1, default=float)


def M(g):
    return grid.modes(*GRIDS[g])


# ------------------------------------------------------------------ labels
if "labels" in parts:
    out = {}
    for g in GRIDS:
        modes = M(g)
        r = {"modes": len(modes)}
        nZ = len(TW.nonnull_labels(modes)[1])
        nD = len(AN.crossed_labels(modes))
        r.update(n_Z=nZ, n_D=nD)
        iZ, _ = TW.min_lattice_index(modes)
        iD, latD = AN.min_lattice_index_nb(modes, joint=False)
        iJ, latJ = AN.min_lattice_index_nb(modes, joint=True)
        r.update(L_nunu_lattice=iZ, L_nb_lattice=iD, L_joint_lattice=iJ)
        # cyclic labels at (or just above) the lattice index
        aZ, LZ = TW.find_label(modes, Ls=range(iZ, iZ + 40))
        r.update(L_nunu=int(LZ), a_nunu=aZ.tolist(),
                 nunu_label_separates_D=bool(AN.nb_label_ok(modes, aZ, LZ, joint=False)))
        for key, joint, idx in (("nb", False, iD), ("joint", True, iJ)):
            a, L = AN.find_label_nb(modes, joint, L_min=idx, L_max=idx + 60)
            r[f"L_{key}"] = int(L)
            r[f"a_{key}"] = a.tolist()
        out[g] = r
        log("labels", g, r)
    dump("labels", out)

# ------------------------------------------------------------------ algebra
if "alg" in parts:
    out = {}
    B = AN.flavor_mubs()
    # mutually unbiased
    mub = max(abs(abs(B[a][:, x].conj() @ B[b][:, y]) - 1 / np.sqrt(3))
              for a in range(4) for b in range(4) if a != b for x in range(3) for y in range(3))
    E = sum(np.kron(np.outer(B[n][:, x], B[n][:, x].conj()), np.outer(B[n][:, x], B[n][:, x].conj()).conj())
            for n in range(4) for x in range(3))
    phi = AN.singlet(3)
    out["flavor_mub_unbiased_err"] = float(mub)
    out["flavor_sumE_minus_1_plus_3PPhi"] = float(np.abs(E - np.eye(9) - 3 * np.outer(phi, phi)).max())
    out["flavor_F_err"] = float(np.abs(0.5 * E - AN.flavor_F(3)).max())
    # qubit part: (|s><s|)^{T2} = QQ - 1/2 sum_m E_m (bases e_i x conj e_i), inertia (3,1)
    e = [np.eye(2)[:, 0], np.eye(2)[:, 1]]
    r = 1 / np.sqrt(2)
    bases = [np.eye(2, dtype=complex), r * np.array([[1, 1], [1, -1]], dtype=complex),
             r * np.array([[1, 1], [1j, -1j]], dtype=complex)]
    Em = [sum(np.kron(np.outer(b[:, x], b[:, x].conj()), np.outer(b[:, x], b[:, x].conj()).conj())
              for x in range(2)) for b in bases]
    s = (np.kron(e[0], e[1]) - np.kron(e[1], e[0])) * r
    ss = np.outer(s, s).reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)   # T on the 2nd factor
    out["mom_PT_singlet_err"] = float(np.abs(ss - (np.eye(4) - 0.5 * sum(Em))).max())
    out["mom_PT_singlet_eigs"] = np.linalg.eigvalsh(ss).round(12).tolist()
    # operator Schmidt rank of the traceless part of P (x) F on (V x 3) (x) (V x 3): >= 35/5 = 7 groups
    op = np.einsum("abcd,efgh->aebfcgdh", ss.reshape(2, 2, 2, 2), AN.flavor_F(3).reshape(3, 3, 3, 3))
    op = op.reshape(6, 6, 6, 6)            # [i_out, j_out, i_in, j_in]
    S = op.transpose(0, 2, 1, 3).reshape(36, 36)   # (i_out i_in) x (j_out j_in)
    tr = np.eye(6).reshape(36) / np.sqrt(6)
    Pp = np.eye(36) - np.outer(tr, tr)
    out["schmidt_rank_full"] = int(np.linalg.matrix_rank(S, 1e-10))
    out["schmidt_rank_traceless"] = int(np.linalg.matrix_rank(Pp @ S @ Pp, 1e-10))
    dump("alg", out)
    log("alg", out)

# ------------------------------------------------------------------ reconstruction
if "rec" in parts:
    out = {}
    for g in ("4", "11"):
        modes = M(g)
        H = AN.H_nunubar(modes, P, nf_active=3).toarray()
        r = {}
        for key, joint in (("joint", True), ("nb", False)):
            tw = AN.build_twirl_nb(modes, joint)
            Hr = AN.reconstruct_H_nunubar(tw, P)
            r[key] = {"L": tw.L, "max_err": float(np.abs(Hr - H).max()), "max_H": float(np.abs(H).max())}
        tw0 = TW.build_twirl(modes)
        if not AN.nb_label_ok(modes, tw0.a, tw0.L, joint=False):
            Hr = AN.reconstruct_H_nunubar(tw0, P)
            r["nunu_label"] = {"L": tw0.L, "max_err": float(np.abs(Hr - H).max())}
        else:
            r["nunu_label"] = {"L": tw0.L, "separates_D": True,
                               "max_err": float(np.abs(AN.reconstruct_H_nunubar(tw0, P) - H).max())}
        # gamma variants give the same operator
        tw = AN.build_twirl_nb(modes, True)
        for gm in ((1.0, 0.0, 0.0), (0.5, 0.25, 0.25)):
            r[f"gamma_{gm}"] = float(np.abs(AN.reconstruct_H_nunubar(tw, P, gm) - H).max())
        out[g] = r
        log("rec", g, r)
    dump("rec", out)

# ------------------------------------------------------------------ Trotter on 4 modes
def nunu_point_apply(tw, dt, axes, N, psi, k, reverse=False):
    """Collective nu-nu groups (flavor dropped: valid on antisymmetric nu states) of point k on
    register ``axes`` (physical frame), or nubar-nubar with conj columns at -k."""
    Mm = tw.M
    n_sp = 3 * Mm
    batch = psi.shape[1:]
    T = psi.reshape((n_sp,) * N + batch)
    lab = np.full(n_sp, 2)
    mm = np.arange(n_sp) % Mm
    lab[mm < 2] = mm[mm < 2]
    ang = dt * 2.0 * P.mu * tw.weight
    gs = [2, 1, 0] if reverse else [0, 1, 2]
    for g in gs:
        R = np.kron(np.eye(3), TW._complete(tw.columns(k, g, "phys")))
        ph = np.zeros((3, 3))
        ph[:2, :2] = TW.PHI[g]
        Phi = ph[lab][:, lab]
        E = np.zeros((n_sp,) * N)
        for i, j in itertools.combinations(axes, 2):
            shp = [1] * N
            shp[i], shp[j] = n_sp, n_sp
            E = E + Phi.reshape(shp)
        T = AN._apply_axes(T, R.conj().T, axes)
        T = T * np.exp(-1j * ang * E).reshape(E.shape + (1,) * len(batch))
        T = AN._apply_axes(T, R, axes)
    return T.reshape(psi.shape)


def embed(op2, i, j, N, n_sp):
    """Two-register operator on registers (i, j) of N (dense)."""
    others = [r for r in range(N) if r not in (i, j)]
    full = np.kron(op2, np.eye(n_sp ** len(others)))
    order = [i, j] + others
    T = full.reshape((n_sp,) * (2 * N))
    inv = np.argsort(order)
    T = T.transpose(list(inv) + [N + x for x in inv])
    return T.reshape(n_sp ** N, n_sp ** N)


def embed1(op1, i, N, n_sp):
    ops = [np.eye(n_sp)] * N
    ops = list(ops)
    ops[i] = op1
    out = ops[0]
    for o in ops[1:]:
        out = np.kron(out, o)
    return out


if "trot" in parts:
    out = {}
    modes = M("4")
    Mm = len(modes)
    n_sp = 3 * Mm
    tw = AN.build_twirl_nb(modes, True)
    out["L"] = tw.L
    Hnb = AN.H_nunubar(modes, P, nf_active=3).toarray()
    dts = [0.4, 0.2, 0.1, 0.05, 0.025]
    rng = np.random.default_rng(0)
    # (i) H_nunubar alone: one step, operator error on random states, 1+1 and 2+1
    for (nn, nb) in ((1, 1), (2, 1)):
        N = nn + nb
        H = sum(embed(Hnb, i, j, N, n_sp) for i in range(nn) for j in range(nn, N)) if N > 2 else Hnb
        X = rng.normal(size=(n_sp ** N, 6)) + 1j * rng.normal(size=(n_sp ** N, 6))
        X /= np.linalg.norm(X, axis=0)
        r = {}
        for order in (1, 2):
            errs = []
            for dt in dts:
                Y = AN.nb_step_apply(tw, P, dt, nn, nb, X, order=order)
                Z = sla.expm(-1j * dt * H) @ X
                errs.append(float(np.linalg.norm(Y - Z, axis=0).max()))
            sl = np.polyfit(np.log(dts[-3:]), np.log(errs[-3:]), 1)[0]
            r[f"order{order}"] = {"dt": dts, "one_step_err": errs, "local_slope": float(sl)}
        # S_2 symmetry of the step (2+1): U SWAP_nu = SWAP_nu U
        if nn == 2:
            Sw = np.eye(n_sp ** 2).reshape(n_sp, n_sp, n_sp, n_sp).transpose(1, 0, 2, 3).reshape(n_sp ** 2, n_sp ** 2)
            Sw = np.kron(Sw, np.eye(n_sp))
            Y = AN.nb_step_apply(tw, P, 0.2, nn, nb, X, order=2)
            Y2 = Sw @ AN.nb_step_apply(tw, P, 0.2, nn, nb, Sw @ X, order=2)
            r["swap_commutator"] = float(np.abs(Y - Y2).max())
        out[f"nb_only_{nn}+{nb}"] = r
        log("trot nb-only", nn, nb, r)
    # (ii) full H in the 2+1 sector: kinetic + H_nunu(0,1) + H_nunubar(0,2),(1,2); one shared point sequence
    N = 3
    hk = HM.h_kin_1(modes, P).toarray()
    hkb = AN.hbar_kin_1(modes, P).toarray()
    Hnn = HM.H_nunu(modes, P).toarray()
    H = (embed1(hk, 0, N, n_sp) + embed1(hk, 1, N, n_sp) + embed1(hkb, 2, N, n_sp)
         + embed(Hnn, 0, 1, N, n_sp) + embed(Hnb, 0, 2, N, n_sp) + embed(Hnb, 1, 2, N, n_sp))
    Q = HM.antisym_isometry(n_sp).toarray()          # (n_sp^2, n_asym)
    PA = np.kron(Q @ Q.conj().T, np.eye(n_sp))
    # initial state: nu_e(1,-1) ^ nu_mu(1,1)  x  nubar_e(2,0)  (flavor basis)
    def sp_state(a, z):
        v = np.zeros(n_sp, dtype=complex)
        v[a * Mm + modes.index(z)] = 1
        return v
    a1, a2, b1 = sp_state(0, (1, -1)), sp_state(1, (1, 1)), sp_state(0, (2, 0))
    pair = (np.kron(a1, a2) - np.kron(a2, a1)) / np.sqrt(2)
    psi0 = np.kron(pair, b1)
    tfin = 6.0
    res = {}
    for order in (1, 2):
        errs, leaks = [], []
        for dt in (0.4, 0.2, 0.1, 0.05):
            nst = int(round(tfin / dt))
            Uk = [sla.expm(-1j * hk * dt / order), sla.expm(-1j * hkb * dt / order)]
            def kin(v):
                T = v.reshape(n_sp, n_sp, n_sp)
                T = np.einsum("ab,bcd->acd", Uk[0], T)
                T = np.einsum("ab,cbd->cad", Uk[0], T)
                T = np.einsum("ab,cdb->cda", Uk[1], T)
                return T.reshape(-1)
            v = psi0.copy()[:, None]
            lk = 0.0
            for _ in range(nst):
                if order == 2:
                    v = kin(v[:, 0])[:, None]
                    for k in range(tw.L):
                        v = nunu_point_apply(tw, dt / 2, [0, 1], N, v, k)
                        v = AN.nb_point_apply(tw, P, dt / 2, 2, 1, v, k=k)
                    for k in reversed(range(tw.L)):
                        v = AN.nb_point_apply(tw, P, dt / 2, 2, 1, v, k=k, reverse=True)
                        v = nunu_point_apply(tw, dt / 2, [0, 1], N, v, k, reverse=True)
                    v = kin(v[:, 0])[:, None]
                else:
                    v = kin(v[:, 0])[:, None]
                    for k in range(tw.L):
                        v = nunu_point_apply(tw, dt, [0, 1], N, v, k)
                        v = AN.nb_point_apply(tw, P, dt, 2, 1, v, k=k)
                lk = max(lk, float(np.linalg.norm(v[:, 0] - PA @ v[:, 0])))
            ex = sla.expm(-1j * tfin * H) @ psi0
            errs.append(float(np.linalg.norm(PA @ v[:, 0] - ex)))
            leaks.append(lk)
        sl = np.polyfit(np.log([0.2, 0.1, 0.05]), np.log(errs[1:]), 1)[0]
        res[f"order{order}"] = {"dt": [0.4, 0.2, 0.1, 0.05], "err_A_t6": errs, "max_leak": leaks,
                                "slope": float(sl)}
        log("trot full 2+1 order", order, res[f"order{order}"])
    # exact: does the exact flavor content change? (sanity: nontrivial dynamics)
    ex = sla.expm(-1j * tfin * H) @ psi0
    res["exact_overlap_t6"] = float(abs(np.vdot(psi0, ex)) ** 2)
    out["full_2+1"] = res
    dump("trot", out)

# ------------------------------------------------------------------ gate-level point
if "gate" in parts:
    out = {}
    rng = np.random.default_rng(1)
    # the 4-qutrit pair diagonal is exact
    err = 0.0
    from qnu import qutrit_sim as qs
    for _ in range(5):
        phi = rng.normal(size=(3, 3, 3, 3))
        C, oi, oj = AN.pair_diag_4q(phi, [0, 1, 2, 3], 4)
        C.extend(AN._onebody_2q(oi, 0, 1, 4)).extend(AN._onebody_2q(oj, 2, 3, 4))
        U = qs.circuit_unitary(C, 4)
        err = max(err, float(np.abs(U - np.diag(np.exp(1j * phi.reshape(-1)))).max()))
    out["pair_diag_random_err"] = err
    for g, cases in (("4", [(1, 1), (2, 1), (1, 2)]), ("11", [(1, 1)])):
        modes = M(g)
        tw = AN.build_twirl_nb(modes, True)
        for mode in ("nt", "ft"):
            Wd = TO.preset_W(tw, mode) if g == "11" else TW.build_W(tw, mode)
            for nn, nb in cases:
                C, L, _ = AN.nb_point_circuit(tw, P, 0.1, nn, nb, mode, Wd=Wd)
                Mm = tw.M
                inputs = np.array(list(itertools.product(range(3 * Mm), repeat=nn + nb)))
                r = TW.verify_circuit(C, tw, L, inputs,
                                      lambda e: AN.nb_point_apply(tw, P, 0.1, nn, nb, e, k=0,
                                                                  frame="real", with_T=True))
                r.update(qutrits=L.k, L=tw.L)
                out[f"{g} {mode} {nn}+{nb}"] = r
                log("gate", g, mode, nn, nb, r)
    dump("gate", out)

# ------------------------------------------------------------------ cost (11 modes, C6c W)
if "cost" in parts:
    out = {}
    modes = M("11")
    tw = AN.build_twirl_nb(modes, True)
    out["L_joint"] = tw.L
    out["L_nunu"] = TW.build_twirl(modes).L
    keys = ("sum", "T", "rot", "fix", "units_ii")
    for mode in ("nt", "ft"):
        Wd = TO.preset_W(tw, mode)
        rows = {}
        for nn, nb in ((1, 1), (2, 1), (1, 2), (2, 2), (3, 1)):
            pieces, L, _ = AN.nb_point_pieces(tw, P, 0.1, nn, nb, mode, Wd=Wd)
            C = TW.Circuit(L.k)
            for _, Pp in pieces:
                C.extend(Pp)
            c = TW.census(TW.merge_1q(C))
            mid = TW.Circuit(L.k)
            for name, Pp in pieces:
                if name.startswith(("D", "B", "U")):
                    mid.extend(Pp)
            cm = TW.census(TW.merge_1q(mid))
            rows[f"{nn}+{nb}"] = {"point": {x: c[x] for x in keys}, "middle": {x: cm[x] for x in keys},
                                  "qutrits": L.k}
            log("cost nb", mode, nn, nb, rows[f"{nn}+{nb}"])
        # nu-nu point on N registers for comparison (same W, same label)
        nn_rows = {}
        for N in (2, 3, 4):
            Cn, Ln, _ = TW.point_circuit(tw, P, 0.1, N, mode, Wd=Wd)
            c = TW.census(TW.merge_1q(Cn))
            nn_rows[str(N)] = {x: c[x] for x in keys}
            log("cost nunu", mode, N, nn_rows[str(N)])
        # fits: point = a (N_nu + N_nb) + b N_nu N_nb ; nu-nu point = a' N + b' C(N, 2)
        fit = {}
        for x in keys:
            A = np.array([[nn + nb, nn * nb] for nn, nb in ((1, 1), (2, 1), (1, 2), (2, 2), (3, 1))], float)
            y = np.array([rows[f"{nn}+{nb}"]["point"][x] for nn, nb in ((1, 1), (2, 1), (1, 2), (2, 2), (3, 1))], float)
            sol, res, *_ = np.linalg.lstsq(A, y, rcond=None)
            An = np.array([[N, N * (N - 1) / 2] for N in (2, 3, 4)], float)
            yn = np.array([nn_rows[str(N)][x] for N in (2, 3, 4)], float)
            soln, *_ = np.linalg.lstsq(An, yn, rcond=None)
            fit[x] = {"nb_per_register": float(sol[0]), "nb_per_pair": float(sol[1]),
                      "nb_fit_resid": float(np.abs(A @ sol - y).max()),
                      "nunu_per_register": float(soln[0]), "nunu_per_pair": float(soln[1]),
                      "nunu_fit_resid": float(np.abs(An @ soln - yn).max())}
        out[mode] = {"nb": rows, "nunu": nn_rows, "fit": fit}
        log("fit", mode, fit)
    # pair-diagonal cost per group for the gamma splits (grid independent)
    gam = {}
    for gm in ((1 / 3, 1 / 3, 1 / 3), (1.0, 0.0, 0.0), (0.5, 0.25, 0.25)):
        tot = {"sum": 0, "rot": 0}
        per = []
        for m in range(3):
            h = AN.nb_group_phase(m, gm)
            hc = 0.37 * h[AN._FLAG_TO_LAB[:, None, None, None], np.arange(3)[None, :, None, None],
                          AN._FLAG_TO_LAB[None, None, :, None], np.arange(3)[None, None, None, :]]
            C, _, _ = AN.pair_diag_4q(hc, [0, 1, 2, 3], 4)
            c = TW.census(C)
            per.append({"sum": c["sum"], "rot": c["rot"], "lines": sum(1 for op in C.ops if op.label.startswith("rot"))})
            tot["sum"] += 4 * c["sum"]
            tot["rot"] += 4 * c["rot"]
        gam[str(tuple(round(x, 3) for x in gm))] = {"per_m_group": per, "per_pair_per_point": tot}
        log("gamma", gm, per, tot)
    out["pair_diag_by_gamma"] = gam
    dump("cost", out)

log("done")
