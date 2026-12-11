"""C7c.1-3: operator content, linked-cluster check, model-space census.

  python3 analysis/c7c/structure.py [linked3] [linked4] [closed] [s3] [census] [cross]

(no argument = all sections; results are merged into structure.json; linked4 is
the N = 4 sector of dim 1776 and takes the longest.)

Writes structure.json:
  linked : pair-scheme (1/2)[S, V_2] on Fock sectors vs the first-quantized
           two-body + three-body sum (N = 2, 3, 4), size of the disconnected
           one-sided paths, and the total-energy scheme for contrast.
  closed : the same-pair term vs its closed (rank <= 2 per class) form.
  s3     : S3 flavor content of the three-body term (first quantized, N = 3).
  census : pair vs total-energy model space over all N = 3 sectors (11 modes).
  cross  : size of the vacuum-mixing x interaction terms that the free
           denominators leave out (C7c.2).
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, nbody as NB, heff2 as HE  # noqa: E402

MODES = grid.modes(3, True)
M = len(MODES)
P1 = HM.Params(mu=1.0, dm21=0.3, dm31=1.0)
OUT = os.path.join(HERE, "structure.json")
R = json.load(open(OUT)) if os.path.exists(OUT) else {}
SECTIONS = sys.argv[1:] or ["linked3", "linked4", "closed", "s3", "census", "cross"]


def log(*a):
    print(*a, flush=True)


def ndiff(S):
    """Number of orbitals in which two sector states differ."""
    X = np.zeros((S.dim, S.n_orb))
    X[np.repeat(np.arange(S.dim), S.N), S.occ.astype(np.int64).ravel()] = 1
    return S.N - np.rint(X @ X.T).astype(int)


# ---------------------------------------------------------------- linked cluster
LINKED = []
if "linked3" in SECTIONS:
    LINKED += [(2, (3, -1)), (3, (4, 0)), (3, (3, 0))]
if "linked4" in SECTIONS:
    LINKED += [(4, (6, 0))]
lk = [r for r in R.get("linked", []) if (r["N"], tuple(r["Z"])) not in LINKED]
for N, Z in LINKED:
    for dE in (0.0, 0.3, 1.0):
        t0 = time.time()
        d = HE.connected_parts(MODES, P1, N, Z, dE)
        parts = d["parts"]
        nd = ndiff(parts.S)
        H2 = d["H2"]
        row = dict(N=N, Z=Z, dE=dE, dim=parts.S.dim,
                   max_H2=float(np.abs(H2).max()),
                   resid=float(np.abs(H2 - d["two"] - d["three"]).max()),
                   max_two=float(np.abs(d["two"]).max()),
                   max_three=float(np.abs(d["three"]).max()),
                   max_disc=float(np.abs(d["disc"]).max()),
                   max_disc_one_sided=float(np.abs(d["disc_one_sided"]).max()),
                   max_H2_by_ndiff={int(k): float(np.abs(H2[nd == k]).max(initial=0)) for k in range(N + 1)})
        # total-energy scheme for contrast (not pair local)
        if N >= 3:
            V1t, V2t = HE.split(parts, "total")
            H2t = HE.second_order(HE.generator(V2t, parts.E), V2t)
            row["total_max_H2_by_ndiff"] = {int(k): float(np.abs(H2t[nd == k]).max(initial=0))
                                            for k in range(N + 1)}
        lk.append(row)
        log("linked", N, Z, dE, f"resid {row['resid']:.1e} disc {row['max_disc']:.1e} "
            f"one-sided {row['max_disc_one_sided']:.1e} ndiff {row['max_H2_by_ndiff']} "
            f"total {row.get('total_max_H2_by_ndiff')} ({time.time() - t0:.1f}s)")
R["linked"] = lk

# ---------------------------------------------------------------- closed form
if "closed" in SECTIONS:
    cl = []
    for dE in (0.0, 0.3, 1.0):
        h2 = HE.two_body_fq(MODES, P1, dE).tocoo()
        lab = HE.pair_class_labels_fq(MODES, dE)
        keep = lab[h2.row] == lab[h2.col]
        sec = sp.csr_matrix((h2.data[keep], (h2.row[keep], h2.col[keep])), shape=h2.shape)
        cf = HE.two_body_closed_form(MODES, P1, dE)
        # rank per (Z, class) of the momentum part and the degenerate-class renormalisation
        ranks = []
        for b in HE.W.z_blocks(MODES):
            if b.null:
                continue
            for c in HE.W.energy_classes(b.energies, dE):
                out = np.setdiff1d(np.arange(b.size), c)
                if not out.size:
                    continue
                w = np.abs(b.fvals) ** 2
                kap = np.array([np.sum(w[out] / (b.energies[a] - b.energies[out])) for a in c])
                u = b.fvals.conj()[c]
                blk = 0.5 * (kap[:, None] + kap[None, :]) * np.outer(u, u.conj())
                ranks.append(int(np.linalg.matrix_rank(blk, tol=1e-12)))
        cl.append(dict(dE=dE, max_diff=float(abs(sec - cf).max()), max=float(abs(cf).max()),
                       offclass_max=float(np.abs(h2.data[~keep]).max(initial=0)),
                       rank_hist={int(r): ranks.count(r) for r in sorted(set(ranks))}))
        log("closed", cl[-1])
    R["closed"] = cl

# ---------------------------------------------------------------- S3 flavor content
if "s3" in SECTIONS:
    s3 = []
    basis = HE.s3_basis()
    A = np.stack([basis[k].ravel() for k in basis], axis=1)      # 729 x 6
    Ap = np.linalg.pinv(A)
    for dE in (0.0, 0.3, 1.0):
        s2, v2 = HE.pair_out_fq(MODES, P1, dE)
        for Z in ((4, 0), (3, 0)):
            PS = HE.product_sector(MODES, 3, Z)
            L = {p: (HE.lift_pair(s2, PS, *p), HE.lift_pair(v2, PS, *p))
                 for p in itertools.combinations(range(3), 2)}
            h3 = sp.csr_matrix((PS.dim, PS.dim), dtype=complex)
            for p in L:
                for q in L:
                    if len(set(p) & set(q)) == 1:
                        h3 = h3 + 0.5 * (L[p][0] @ L[q][1] - L[q][1] @ L[p][0])
            h3 = h3.tocoo()
            fr, mr = np.divmod(PS.tuples[h3.row], M)            # flavor, mode per particle
            fc, mc = np.divmod(PS.tuples[h3.col], M)
            fri = (fr[:, 0] * 3 + fr[:, 1]) * 3 + fr[:, 2]
            fci = (fc[:, 0] * 3 + fc[:, 1]) * 3 + fc[:, 2]
            mkey = np.concatenate([mr, mc], axis=1)
            uk, inv = np.unique(mkey, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            F = np.zeros((len(uk), 27 * 27), dtype=complex)
            np.add.at(F, (inv, fri * 27 + fci), h3.data)
            x = F @ Ap.T                                           # (n_mom, 6)
            resid = np.abs(F - x @ A.T).max()
            norms = {k: float(np.sqrt(np.sum(np.abs(x[:, i]) ** 2))) for i, k in enumerate(basis)}
            s3.append(dict(dE=dE, Z=Z, K=PS.dim, resid=float(resid), coef_norms=norms))
            log("s3", dE, Z, f"resid {resid:.1e}", {k: round(v, 4) for k, v in norms.items()})
    R["s3"] = s3

# ---------------------------------------------------------------- census N = 3
if "census" in SECTIONS:
    DES = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]
    cen = {str(dE): dict(sectors=0, differ=0, hops_pair=0, hops_total=0, hops_bare=0,
                         subset_ok=True, min_total_gap=np.inf, max_total_width=0.0,
                         one_class=0) for dE in DES}
    sizes = NB.sector_sizes(MODES, 3)
    for Z, dim in sorted(sizes.items()):
        S = NB.sector_basis(MODES, 3, Z)
        V = NB.sector_H(MODES, P1, 3, Z, include_kin=False, sector=S)[0].toarray()
        E = HE.free_energies(S)
        Es = np.unique(np.round(E, 9))
        nzV = np.abs(V) > 1e-12
        for dE in DES:
            c = cen[str(dE)]
            Vin = NB.sector_H(MODES, P1, 3, Z, include_kin=False, dE_tol=dE, sector=S)[0].toarray()
            lab = HE.gap_labels(E, dE)
            kp = (np.abs(Vin) > 1e-12)
            kt = nzV & (lab[:, None] == lab[None, :])
            off = ~np.eye(dim, dtype=bool)
            c["sectors"] += 1
            c["hops_pair"] += int((kp & off).sum())
            c["hops_total"] += int((kt & off).sum())
            c["hops_bare"] += int((nzV & off).sum())
            c["subset_ok"] &= bool(np.all(kp <= kt))
            c["differ"] += int(np.any(kp != kt))
            c["one_class"] += int(lab.max() == 0 and len(Es) > 1)
            if len(Es) > 1:
                c["min_total_gap"] = min(c["min_total_gap"], float(np.diff(Es).min()))
            for k in range(lab.max() + 1):
                e = E[lab == k]
                c["max_total_width"] = max(c["max_total_width"], float(e.max() - e.min()))
    for dE in DES:
        c = cen[str(dE)]
        c["frac_hops_pair"] = c["hops_pair"] / c["hops_bare"]
        c["frac_hops_total"] = c["hops_total"] / c["hops_bare"]
        log("census", dE, c)
    R["census"] = cen


# ---------------------------------------------------------------- cross terms (C7c.2)
# Size of the third-order terms V_out V_mass V_out / dE^2 that the free
# denominators miss, relative to the second-order term, per sector.
if "cross" in SECTIONS:
    cr = []
    for N, Z in ((2, (3, -1)), (3, (4, 0))):
        for dE in (0.0, 0.3):
            parts = HE.sector_parts(MODES, P1, N, Z, dE)
            _, V2 = HE.split(parts, "pair")
            Hmass = parts.Hkin - np.diag(parts.E)
            Sf = HE.generator(V2, parts.E)
            Sd, dmin = HE.generator_dressed(V2, parts)
            lab = HE.gap_labels(parts.E, dE)
            same = lab[:, None] == lab[None, :]
            H2f = np.where(same, HE.second_order(Sf, V2), 0)
            H2d = np.where(same, HE.second_order(Sd, V2), 0)
            comm = Sf @ Hmass - Hmass @ Sf
            cr.append(dict(N=N, Z=Z, dE=dE,
                           norm_mass=float(np.linalg.norm(Hmass, 2)),
                           norm_H2_free=float(np.linalg.norm(H2f, 2)),
                           norm_H2_dressed=float(np.linalg.norm(H2d, 2)),
                           norm_diff=float(np.linalg.norm(H2d - H2f, 2)),
                           norm_S_free=float(np.linalg.norm(Sf, 2)),
                           norm_S_dressed=float(np.linalg.norm(Sd, 2)),
                           norm_comm_S_mass=float(np.linalg.norm(comm, 2)),
                           min_dressed_denominator=dmin))
            log("cross", cr[-1])
    R["cross"] = cr

with open(OUT, "w") as fh:
    json.dump(R, fh, indent=1, default=float)
log("wrote structure.json")
