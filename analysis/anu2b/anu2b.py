"""ANU2b: antineutrino follow-ups of ANU2.

Parts (run from the qnu-circuits root, e.g. ``python3 analysis/anu2b/anu2b.py bb``):

* ``bb``    nubar-nubar groups (never tested in ANU2, which had at most one nubar):
            collective Trotter steps with conj columns at -k against exact evolution
            on 4 modes, sectors (0, 2) and (1, 2) (kinetic + nubar-nubar [+ nu-nubar]).
* ``count`` the count-register nu-nubar layer (:mod:`qnu.countpair_nb`): one gate-level
            point against the exact group factors, every physical input (4 modes) or a
            sample (11 modes); leak includes the count wires.
* ``costft`` FT census of one point (executed MBU branch), pairwise against the FT count
            layer, 11 modes, default FT W; N list from ANU2B_N.
* ``cost``  NT census of one point, pairwise against count layer, N_nu = N_nubar = N/2,
            11 modes, beam W (qnu.ntbeam), and the crossing in N.

Writes anu2b_<part>.json next to this file.  The reprice (part 1) is reprice.py.
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from qnu import grid  # noqa: E402
from qnu import hamiltonians as HM  # noqa: E402
from qnu import antinu as AN  # noqa: E402
from qnu import countpair_nb as CN  # noqa: E402
from qnu import twirl as TW  # noqa: E402

P = HM.Params(mu=0.3)
GRIDS = {"4": (2, True), "11": (3, True)}
parts = sys.argv[1:] or ["bb", "count", "cost"]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def dump(name, obj):
    with open(os.path.join(HERE, f"anu2b_{name}.json"), "w") as fh:
        json.dump(obj, fh, indent=1, default=float)


def M(g):
    return grid.modes(*GRIDS[g])


# ------------------------------------------------------------------ helpers
def like_point_apply(tw, dt, axes, N, psi, k, *, bar, reverse=False):
    """Collective like-species groups of point k on registers ``axes`` (physical
    frame, flavor dropped: valid on antisymmetric states).  nu: columns at k;
    nubar (``bar``): conj columns at -k, the nubar frame of the shared point
    (as :func:`qnu.antinu.nb_group_bases`), since H_nubarnubar = conj(H_nunu)."""
    Mm = tw.M
    n_sp = 3 * Mm
    batch = psi.shape[1:]
    T = psi.reshape((n_sp,) * N + batch)
    lab = np.full(n_sp, 2)
    mm = np.arange(n_sp) % Mm
    lab[mm < 2] = mm[mm < 2]
    ang = dt * 2.0 * P.mu * tw.weight
    for g in ([2, 1, 0] if reverse else [0, 1, 2]):
        cols = tw.columns((-k) % tw.L, g, "phys").conj() if bar else tw.columns(k, g, "phys")
        R = np.kron(np.eye(3), TW._complete(cols))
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
    others = [r for r in range(N) if r not in (i, j)]
    full = np.kron(op2, np.eye(n_sp ** len(others)))
    order = [i, j] + others
    T = full.reshape((n_sp,) * (2 * N))
    inv = np.argsort(order)
    T = T.transpose(list(inv) + [N + x for x in inv])
    return T.reshape(n_sp ** N, n_sp ** N)


def embed1(op1, i, N, n_sp):
    ops = [np.eye(n_sp)] * N
    ops[i] = op1
    out = ops[0]
    for o in ops[1:]:
        out = np.kron(out, o)
    return out


# ------------------------------------------------------------------ bb
if "bb" in parts:
    out = {}
    modes = M("4")
    Mm = len(modes)
    n_sp = 3 * Mm
    tw = AN.build_twirl_nb(modes, True)
    out["L"] = int(tw.L)
    hkb = AN.hbar_kin_1(modes, P).toarray()
    Hbb = AN.H_nubarnubar(modes, P).toarray()
    Hnb = AN.H_nunubar(modes, P, nf_active=3).toarray()
    hk = HM.h_kin_1(modes, P).toarray()
    Q = HM.antisym_isometry(n_sp).toarray()
    PA2 = Q @ Q.conj().T

    def sp_state(a, z):
        v = np.zeros(n_sp, dtype=complex)
        v[a * Mm + modes.index(z)] = 1
        return v

    # (i) the like-species twirl with conj columns at -k reproduces H_nubarnubar on
    # antisymmetric states: sum over points of the generators
    G = np.zeros((n_sp ** 2, n_sp ** 2), dtype=complex)
    eps = 1e-6
    I2 = np.eye(n_sp ** 2)
    for k in range(tw.L):
        Up = like_point_apply(tw, eps, [0, 1], 2, I2, k, bar=True)
        G += 1j * (Up - I2) / eps
    out["generator_err_on_asym"] = float(np.abs(PA2 @ (G - Hbb) @ PA2).max())
    log("bb generator", out["generator_err_on_asym"])

    tfin = 6.0
    dts = (0.4, 0.2, 0.1, 0.05)
    for sector in ((0, 2), (1, 2)):
        nn, nb = sector
        N = nn + nb
        if sector == (0, 2):
            H = embed1(hkb, 0, N, n_sp) + embed1(hkb, 1, N, n_sp) + Hbb
            PA = PA2
            b1, b2 = sp_state(0, modes[0]), sp_state(1, modes[1])
            psi0 = (np.kron(b1, b2) - np.kron(b2, b1)) / np.sqrt(2)
            kin1 = [hkb, hkb]
        else:
            H = (embed1(hk, 0, N, n_sp) + embed1(hkb, 1, N, n_sp) + embed1(hkb, 2, N, n_sp)
                 + embed(Hbb, 1, 2, N, n_sp) + embed(Hnb, 0, 1, N, n_sp) + embed(Hnb, 0, 2, N, n_sp))
            PA = np.kron(np.eye(n_sp), PA2)
            a1 = sp_state(0, modes[2])
            b1, b2 = sp_state(0, modes[0]), sp_state(1, modes[1])
            psi0 = np.kron(a1, (np.kron(b1, b2) - np.kron(b2, b1)) / np.sqrt(2))
            kin1 = [hk, hkb, hkb]
        bars = list(range(nn, N))
        ex = sla.expm(-1j * tfin * H) @ psi0
        res = {"exact_overlap_t6": float(abs(np.vdot(psi0, ex)) ** 2)}
        for order in (1, 2):
            errs, leaks = [], []
            for dt in dts:
                nst = int(round(tfin / dt))
                Uk = sla.expm(-1j * dt / order * sum(embed1(h1, r, N, n_sp) for r, h1 in enumerate(kin1)))
                v = psi0.copy()[:, None]
                lk = 0.0
                for _ in range(nst):
                    v = Uk @ v
                    if order == 2:
                        for k in range(tw.L):
                            v = like_point_apply(tw, dt / 2, bars, N, v, k, bar=True)
                            if nn:
                                v = AN.nb_point_apply(tw, P, dt / 2, nn, nb, v, k=k)
                        for k in reversed(range(tw.L)):
                            if nn:
                                v = AN.nb_point_apply(tw, P, dt / 2, nn, nb, v, k=k, reverse=True)
                            v = like_point_apply(tw, dt / 2, bars, N, v, k, bar=True, reverse=True)
                        v = Uk @ v
                    else:
                        for k in range(tw.L):
                            v = like_point_apply(tw, dt, bars, N, v, k, bar=True)
                            if nn:
                                v = AN.nb_point_apply(tw, P, dt, nn, nb, v, k=k)
                    lk = max(lk, float(np.linalg.norm(v[:, 0] - PA @ v[:, 0])))
                errs.append(float(np.linalg.norm(PA @ v[:, 0] - ex)))
                leaks.append(lk)
            sl = np.polyfit(np.log(dts[1:]), np.log(errs[1:]), 1)[0]
            res[f"order{order}"] = {"dt": list(dts), "err_t6": errs, "max_leak": leaks, "slope": float(sl)}
            log("bb", sector, "order", order, res[f"order{order}"])
        out[f"{nn}+{nb}"] = res
    dump("bb", out)

# ------------------------------------------------------------------ count (gate level)
if "count" in parts:
    out = {}
    rng = np.random.default_rng(2)
    # (i) the layer alone against the reference phase, random flag / flavor rows
    for nn, nb in ((1, 1), (2, 1), (1, 2), (2, 2), (3, 2), (4, 4)):
        for m in range(3):
            N = nn + nb
            k0 = 2 * N
            fw, xw = list(range(0, 2 * N, 2)), list(range(1, 2 * N, 2))
            cw = CN.nb_count_wires(nn, nb, k0)
            k = k0 + CN.n_nb_count_wires(nn, nb)
            ang = 0.37
            C = CN.nb_count_layer(fw[:nn], xw[:nn], fw[nn:], xw[nn:], m, ang, k, cw)
            n_in = min(3 ** (2 * N), 400)
            if 3 ** (2 * N) <= 400:
                levels = np.array(list(itertools.product(range(3), repeat=2 * N)))
            else:
                levels = rng.integers(0, 3, size=(n_in, 2 * N))
            rows0 = np.zeros((len(levels), k), dtype=np.int8)
            rows0[:, :2 * N] = levels
            from qnu import stateprep as SP
            rows, amps, tags = SP.sim_sparse(C, rows0, np.ones(len(levels)), np.arange(len(levels)))
            ok = np.all(rows[:, :2 * N] == rows0[tags, :2 * N], axis=1) & ~np.any(rows[:, k0:], axis=1)
            ref = CN.nb_layer_target_phase(levels[:, 0::2], levels[:, 1::2], nn, m, ang)
            got = np.zeros(len(levels), dtype=complex)
            np.add.at(got, tags[ok], amps[ok])
            err = float(np.abs(got - np.exp(1j * ref)).max())
            out[f"layer {nn}+{nb} m{m}"] = {"max_err": err, "n_inputs": len(levels),
                                           "ops": len(C.ops)}
            log("layer", nn, nb, m, out[f"layer {nn}+{nb} m{m}"])
    # (ii) one whole point with the count layer against the exact group factors
    for g, cases in (("4", [(1, 1), (2, 1), (1, 2)]), ("11", [(1, 1), (2, 1)])):
        modes = M(g)
        tw = AN.build_twirl_nb(modes, True)
        for nn, nb in cases:
            pieces, L, Wd, cw = CN.nb_point_pieces_count(tw, P, 0.1, nn, nb, "nt")
            C = TW.Circuit(L.k)
            for _, Pp in pieces:
                C.extend(Pp)
            Mm = tw.M
            allin = np.array(list(itertools.product(range(3 * Mm), repeat=nn + nb)))
            inputs = allin if len(allin) <= 2000 else allin[rng.choice(len(allin), 500, replace=False)]
            r = TW.verify_circuit(C, tw, L, inputs,
                                  lambda e: AN.nb_point_apply(tw, P, 0.1, nn, nb, e, k=0,
                                                              frame="real", with_T=True))
            r.update(qutrits=L.k, L=int(tw.L))
            out[f"point {g} {nn}+{nb}"] = r
            log("point", g, nn, nb, r)
    dump("count", out)

# ------------------------------------------------------------------ cost
if "cost" in parts:
    from qnu import ntbeam as NB
    out = {}
    modes = M("11")
    tw = AN.build_twirl_nb(modes, True)
    Wd = NB.beam_W(tw)
    keys = ("sum", "rot", "fix", "units_ii")
    rows = {}
    for N in (2, 4, 8, 16, 32):
        h = N // 2
        r = {}
        for how in ("pairwise", "count"):
            if how == "pairwise":
                pieces, L, _ = AN.nb_point_pieces(tw, P, 0.1, h, h, "nt", Wd=Wd)
            else:
                pieces, L, _, _ = CN.nb_point_pieces_count(tw, P, 0.1, h, h, "nt", Wd=Wd)
            C = TW.Circuit(L.k)
            for _, Pp in pieces:
                C.extend(Pp)
            c = TW.census(TW.merge_1q(C))
            r[how] = {x: c[x] for x in keys}
            r[how]["qutrits"] = L.k
        r["ratio_sum"] = r["count"]["sum"] / r["pairwise"]["sum"]
        rows[str(N)] = r
        log("cost", N, r)
    out["rows"] = rows
    dump("cost", out)

# ------------------------------------------------------------------ costft
if "costft" in parts:
    # FT census of one point (executed branch of the MBU gadgets, merge_1q), pairwise
    # against the FT count layer, N_nu = N_nubar = N/2, 11 modes, the default FT W.
    # N list from ANU2B_N (comma separated), default 2,4,8,16,32.
    Ns = [int(v) for v in os.environ.get("ANU2B_N", "2,4,8,16,32").split(",")]
    from qnu import ftmbu as FM
    modes = M("11")
    tw = AN.build_twirl_nb(modes, True)
    keys = ("sum", "T", "t_depth", "rot", "fix", "units_ii")
    rows = {}
    for N in Ns:
        h = N // 2
        r = {}
        for how in ("pairwise", "count"):
            if how == "pairwise":
                pieces, L, _ = AN.nb_point_pieces(tw, P, 0.1, h, h, "ft")
            else:
                pieces, L, _, _ = CN.nb_point_pieces_count(tw, P, 0.1, h, h, "ft")
            C = TW.Circuit(L.k)
            for _, Pp in pieces:
                C.extend(Pp)
            c = TW.census(TW.merge_1q(FM.realize(C, 1)))
            r[how] = {x: c[x] for x in keys}
            r[how]["qutrits"] = L.k
            del C, pieces
        r["ratio_T"] = r["count"]["T"] / max(r["pairwise"]["T"], 1)
        r["ratio_rot"] = r["count"]["rot"] / max(r["pairwise"]["rot"], 1)
        rows[str(N)] = r
        log("costft", N, r)
        dump("costft", {"rows": rows})

log("done")
