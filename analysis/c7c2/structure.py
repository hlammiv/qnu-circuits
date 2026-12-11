"""C7c.6-7 structure: dressed classes, rank one, denominators, three-body term, circuits.

  python3 analysis/c7c2/structure.py [census] [threebody] [gc] [circuit]   (no argument = all)

11-mode grid, Params(mu=1, dm21=0.3, dm31=1.0) (other angles default); results
merged into structure.json.
  census    : dressed pair classes per (Z, {i,j}) at dE_tol in DES: number of
              rank-one terms, ranks, Schmidt ranks (momentum x mass order), split
              classes, OUT forward flavor-exchange hops, distinct momentum supports,
              smallest OUT denominator (dressed / free classes).
  threebody : momentum structure of Gt_01 Gout_12 (free classes and denominators),
              and the shell-span structure of s and v_out (dressed and free).
  gc        : group-commutator realisation of (1/2)[S, V2] on the N = 3 sector
              (4, 0), first quantized (labelled registers), pair-ordered products:
              error vs exp(-i tau H2) on the antisymmetric subspace and leakage.
  circuit   : one pair stage e^{delta s} on a representative dressed block as
              W (1 + e^{delta K} on shell references) W^dag, and the 3-cycle circuit
              with L-frame controlled SWAPs (NT and Clifford+T).
"""
import json
import os
import sys
import time
from collections import Counter

import numpy as np
from scipy.linalg import expm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, heff2 as HE, heff2_dressed as HD  # noqa: E402
from qnu import qutrit_sim as qs, resources as RS, weights as W  # noqa: E402

MODES = grid.modes(3, True)
M = len(MODES)
NF = 3
P1 = HM.Params(mu=1.0, dm21=0.3, dm31=1.0)
DES = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 1.0]
OUT = os.path.join(HERE, "structure.json")
R = json.load(open(OUT)) if os.path.exists(OUT) else {}
SECTIONS = sys.argv[1:] or ["census", "threebody", "gc", "circuit"]


def log(*a):
    print(*a, flush=True)


def fwd_exchange_out(dE):
    """(out, total) forward flavor-exchange hops (z1 i, z2 j) -> (z1 j, z2 i), i != j,
    f(z1, z2) != 0, counted over ordered momentum pairs and unordered {i, j}."""
    lab = HD.pair_class_table(MODES, P1, dE, classes="dressed")
    tot = out = 0
    for m1 in range(M):
        for m2 in range(M):
            if m1 == m2 or abs(W.f(MODES[m1], MODES[m2])) < 1e-12:
                continue
            for i in range(NF):
                for j in range(i + 1, NF):
                    tot += 1
                    out += lab[i * M + m1, j * M + m2] != lab[j * M + m1, i * M + m2]
    return int(out), int(tot)


if "census" in SECTIONS:
    rows = []
    for dE in DES:
        rec = HD.dressed_class_terms(MODES, P1, dE)
        sch1 = [r for r in rec if r["schmidt"] == 1]
        fo, ft = fwd_exchange_out(dE)
        free_terms = sum(1 for b in W.z_blocks(MODES) if not b.null
                         for c in W.energy_classes(b.energies, dE)
                         if np.sum(np.abs(b.fvals[c]) ** 2) > 1e-12)
        row = dict(dE=dE, n_terms=len(rec), rank_hist=dict(Counter(r["rank"] for r in rec)),
                   rank_phys_hist=dict(Counter(r["rank_phys"] for r in rec)),
                   schmidt_hist=dict(Counter(r["schmidt"] for r in rec)),
                   n_split=sum(r["split"] for r in rec),
                   n_nonforward=sum(r["n_pairs"] > 2 for r in rec),
                   n_terms_by_ij=dict(Counter("%d%d" % tuple(r["ij"]) for r in rec)),
                   max_width=max(r["width"] for r in rec),
                   fwd_exchange_out=fo, fwd_exchange_total=ft,
                   n_free_terms=free_terms,
                   min_den_dressed_classes=HD.min_out_denominator(MODES, P1, dE),
                   min_den_free_classes_dressed_E=HD.min_out_denominator(MODES, P1, dE, classes="free"),
                   min_den_free_classes_free_E=HD.min_out_denominator(MODES, P1, dE, classes="free",
                                                                      energies="free"))
        rows.append(row)
        log("census", dE, {k: v for k, v in row.items() if k != "n_terms_by_ij"})
    # dressed pair-energy gaps on the grid (smallest nonzero gap inside a (Z,{i,j}) group)
    e = HD.mass_orbital_energies(MODES, P1)
    R["census"] = rows

if "threebody" in SECTIONS:
    tb = {}
    for dE in (0.0, 0.3, 1.0):
        r = HD.three_body_momentum(MODES, dE)
        ss_d = HD.shell_structure(MODES, P1, dE, classes="dressed")
        tb[str(dE)] = dict(
            blocks=[dict(Z=b["Z"], n_classes=b["n_classes"], n_shells=b["n_shells"],
                         rank_Gt=b["rank_Gt"], rank_Gout=b["rank_Gout"]) for b in r["blocks"]],
            n_terms=len(r["terms"]), term_rank_hist=dict(Counter(t["rank"] for t in r["terms"])),
            max_support=max(t["rows"] for t in r["terms"]),
            dressed_blocks=len(ss_d), dressed_resid=max(s["resid"] for s in ss_d),
            dressed_n_shells_hist=dict(Counter(s["n_shells"] for s in ss_d)),
            dressed_rank_s_hist=dict(Counter(s["rank_s"] for s in ss_d)),
            dressed_inner_givens=int(sum(s["n_shells"] * (s["n_shells"] - 1) // 2 for s in ss_d)),
            free_inner_givens=int(sum(b["n_shells"] * (b["n_shells"] - 1) // 2 for b in r["blocks"])))
        log("threebody", dE, {k: v for k, v in tb[str(dE)].items() if k != "blocks"})
    R["threebody"] = tb

if "gc" in SECTIONS:
    t0 = time.time()
    mu, dE = 0.05, 0.3
    Pm = HM.Params(mu=mu, dm21=0.3, dm31=1.0)
    ms = HD.mass_sector(MODES, P1, 3, (4, 0))
    he = HD.heff_dressed(ms, mu, dE, params=P1, modes=MODES, secular="none")
    PS = HE.product_sector(MODES, 3, (4, 0))
    Q = HE.fock_to_product(PS, ms.S).toarray()
    s2, v2, _ = HD.pair_out_ops(MODES, Pm, dE)
    pairs = [(0, 1), (0, 2), (1, 2)]
    sp_ = {p: HE.lift_pair(s2, PS, *p).toarray() for p in pairs}
    vp_ = {p: HE.lift_pair(v2, PS, *p).toarray() for p in pairs}
    Ssum, Vsum = sum(sp_.values()), sum(vp_.values())
    out = dict(mu=mu, dE=dE, product_dim=PS.dim, fock_dim=ms.S.dim,
               S_match=float(np.abs(Q.conj().T @ Ssum @ Q - he.Sgen).max()),
               V2_match=float(np.abs(Q.conj().T @ Vsum @ Q - he.V2).max()),
               norm_H2=float(np.linalg.norm(he.H2, 2)), rows=[])
    for delta in (0.4, 0.2, 0.1, 0.05):
        tau = 2 * delta ** 2
        tgt = expm(-1j * tau * he.H2)
        for name, fS, fV in (("exact-exp", None, None),
                             ("pair-ordered", [sp_[p] for p in pairs],
                              [vp_[p] for p in pairs[::-1]])):
            UQ = HD.group_commutator(Ssum, Vsum, delta, factors_S=fS, factors_V=fV) @ Q
            inner = Q.conj().T @ UQ
            out["rows"].append(dict(delta=delta, tau=tau, kind=name,
                                    err=float(np.linalg.norm(inner - tgt, 2)),
                                    leak=float(np.linalg.norm(UQ - Q @ inner, 2))))
            log("gc", out["rows"][-1], f"{time.time() - t0:.0f}s")
    R["gc"] = out

if "circuit" in SECTIONS:
    # representative dressed block: Z = (3,-1), {i,j} = {0,2}, dE_tol = 0.3
    dE, mu, delta = 0.3, 0.05, 0.3
    Pm = HM.Params(mu=mu, dm21=0.3, dm31=1.0)
    n = NF * M
    s2, v2, _ = HD.pair_out_ops(MODES, Pm, dE)
    shell = HD.pair_class_table(MODES, P1, 0.0, classes="dressed")
    zs = np.array([MODES[o % M] for o in range(n)])
    o1, o2 = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    o1, o2 = o1.ravel(), o2.ravel()
    mass = np.arange(n) // M
    Z = zs[o1] + zs[o2]
    best = None
    for ZZ in sorted({tuple(z) for z in Z}):
        for ij in ((0, 1), (0, 2), (1, 2)):
            idx = np.flatnonzero((Z[:, 0] == ZZ[0]) & (Z[:, 1] == ZZ[1]) &
                                 (np.minimum(mass[o1], mass[o2]) == ij[0]) &
                                 (np.maximum(mass[o1], mass[o2]) == ij[1]))
            nnz = np.count_nonzero(np.abs(s2[idx][:, idx].toarray()) > 1e-14)
            if best is None or nnz > best[0]:
                best = (nnz, ZZ, ij, idx)
    _, ZZ, ij, idx = best
    sw = HM.swap_operator(n)
    PA = ((np.eye(n * n) - sw.toarray()) * 0.5)[np.ix_(idx, idx)]
    h = (HM.H_nunu(MODES, Pm)).toarray()[np.ix_(idx, idx)]
    sb = PA @ s2[idx][:, idx].toarray() @ PA
    sl = shell.ravel()[idx]
    F = []
    for c in np.unique(sl):
        m = sl == c
        hc = np.where(m[:, None] & m[None, :], PA @ h @ PA, 0)
        w, v = np.linalg.eigh(0.5 * (hc + hc.conj().T))
        F += [v[:, k] for k in np.flatnonzero(np.abs(w) > 1e-12)]
    F = np.array(F).T                                     # (block, n_shells)
    nsh = F.shape[1]
    # W: any unitary with W e_r = F[:, r] (references = first nsh basis states);
    # built from Householder reflections = (nsh) multi-level Givens chains
    Wm, _ = np.linalg.qr(np.concatenate([F, np.random.default_rng(3).normal(size=(len(idx), len(idx) - nsh))], axis=1))
    Wm[:, :nsh] = F
    K = F.conj().T @ sb @ F                               # nsh x nsh anti-Hermitian
    inner = np.eye(len(idx), dtype=complex)
    inner[:nsh, :nsh] = expm(delta * K)
    U = Wm @ inner @ Wm.conj().T
    tgt = expm(delta * sb)
    # compare on the physical (antisymmetric) subspace of the block
    R["circuit"] = dict(block=dict(Z=ZZ, ij=ij, size=int(len(idx)), n_shells=int(nsh),
                                   rank_s=int(np.linalg.matrix_rank(sb, 1e-10)),
                                   K_antiherm=float(np.abs(K + K.conj().T).max()),
                                   err=float(np.abs(PA @ (U - tgt) @ PA).max()),
                                   W_unitary=float(np.abs(Wm.conj().T @ Wm - np.eye(len(idx))).max()),
                                   inner_givens=int(nsh * (nsh - 1) // 2)))
    log("circuit block", R["circuit"]["block"])
    # 3-cycle flavor circuit: old vs L-frame
    rng = np.random.default_rng(7)
    C3 = HE.CYCLE
    errs = {False: [], True: []}
    for _ in range(20):
        a, b, th = rng.normal(size=3)
        target = expm(-1j * th * (a * (C3 + C3.T) + b * 1j * (C3 - C3.T)))
        for ft in (False, True):
            Uc = qs.circuit_unitary(HD.three_body_flavor_circuit_lin(th * HE.cyclic_phases(a, b), ft=ft),
                                    4).reshape(27, 3, 27, 3)
            errs[ft].append(max(np.abs(Uc[:, 0, :, 0] - target).max(), np.abs(Uc[:, 1:, :, 0]).max()))
    phis = [0.3, -1.1, 0.7]
    R["circuit"]["three_cycle"] = dict(
        max_err_nt=max(errs[False]), max_err_ft=max(errs[True]),
        old=RS.nearterm_counts(HE.three_body_flavor_circuit(phis), peephole=True),
        old_cswap=RS.nearterm_counts(HE.cswap_native(0, 1, 1, 2, 3), peephole=True)["n_sum"],
        lin=RS.nearterm_counts(HD.three_body_flavor_circuit_lin(phis), peephole=True),
        lin_cswap=RS.nearterm_counts(HD.cswap_lin(0, 1, 1, 2, 3))["n_sum"],
        lin_controlled_cycle=RS.nearterm_counts(HD.controlled_cycle_power_lin(3, (0, 1, 2), 4),
                                                peephole=True)["n_sum"],
        ft_full=RS.ft_counts(HD.three_body_flavor_circuit_lin(phis, ft=True)),
        ft_cswap=RS.ft_counts(HD.cswap_lin(0, 1, 1, 2, 3, ft=True)),
        ft_cswap_two_values=RS.ft_counts(HD.cswap_lin(0, {1, 2}, 1, 2, 3, ft=True)),
        ft_controlled_cycle=RS.ft_counts(HD.controlled_cycle_power_lin(3, (0, 1, 2), 4, ft=True)),
        ft_nt_sum=RS.nearterm_counts(HD.three_body_flavor_circuit_lin(phis, ft=True), peephole=True)["n2"])
    log("three-cycle", R["circuit"]["three_cycle"])

with open(OUT, "w") as fh:
    json.dump(R, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
log("wrote structure.json")
