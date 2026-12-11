"""M1 / L2: the assembled N = 3 circuit on the 11-mode grid vs exact evolution.

Sections (pass names on the command line to run a subset; default all):
  map       Fock-sector evolution mapped by nbody.first_quantized_isometry vs
            the first-quantized evolution: every sector state of N = 3 on a
            4-mode grid (dense), and the three initial states on 11 modes
            (expm_multiply on the 35937-dim product space).
  plain     one step (order 1 and 2, NT) of the full 24-qutrit circuit with the
            plain sparse simulator (stateprep.sim_sparse, gate by gate on the
            global support) vs the fast ProductSupportSim.
  ft        FT circuits (Clifford + P9 where exact) vs the NT circuits, 2 steps.
  main      circuit (NT) vs exact for t in [0, T], orders 1 and 2, four dt each;
            three initial states; leak, fidelity, flavor populations, echo;
            classical collective product at the final time; the pairwise
            (leaky) product at equal dt and at equal near-term cost.
Writes validate.json, series.csv (one row per run, state and time) and
exact.csv (fine exact reference for the plots).

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 14400 \\
      python3 analysis/m1/validate.py > analysis/m1/validate.out'
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, twirl as TW, evolution as EV, nbody as NB  # noqa: E402
from qnu import assembly as AY, stateprep as SP  # noqa: E402

SECTIONS = sys.argv[1:] or ["map", "plain", "ft", "main"]
m = grid.modes(3, True)
M, N = len(m), 3
n_sp = 3 * M
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
T = 6.0
DTS = {1: [0.2, 0.1, 0.05, 0.025], 2: [0.4, 0.2, 0.1, 0.05]}
zi = {tuple(z): i for i, z in enumerate(m)}
lo = [zi[(1, -1)], zi[(1, 0)], zi[(1, 1)]]
R2 = 1 / math.sqrt(2)
VGATE = np.array([[R2, -R2, 0], [R2, R2, 0], [0, 0, 1]], dtype=complex)  # |e> -> (|e>+|mu>)/sqrt2
# name -> (sorted orbitals s = alpha M + m, flavor gate on every register)
STATES = {"eee": (tuple(lo), None),
          "eemu": ((lo[0], lo[1], M + lo[2]), None),
          "coh": (tuple(lo), VGATE)}
NAMES = list(STATES)
OUT = os.path.join(HERE, "validate.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
res["setup"] = dict(grid="11 modes (zmax 3, flux)", N=N, mu=P.mu, dm21=P.dm21, dm31=P.dm31,
                    angles_deg=[math.degrees(a) for a in P.angles],
                    deltaCP_deg=math.degrees(P.deltaCP), T=T, dts={str(k): v for k, v in DTS.items()},
                    states={k: {"orbitals": v[0], "flavor_gate": v[1] is not None}
                            for k, v in STATES.items()})


def save():
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=float)


def log(*a):
    print(*a, flush=True)


tw = TW.build_twirl(m)
psi0 = np.stack([AY.slater_state(o, n_sp, g, M) for o, g in STATES.values()], axis=1)
Z = tuple(int(x) for x in np.sum([m[o % M] for o in lo], axis=0))
H_S, S = NB.sector_H(m, P, N, Z)
Q_S = NB.first_quantized_isometry(S)
v0 = Q_S.conj().T @ psi0
BE = EV.BlockEvolver(H_S)


def exact(times):
    """{t: (dim, 3)} product-space exact states via the Fock sector."""
    out = {}
    for t in times:
        out[round(t, 12)] = Q_S @ np.stack([BE.evolve(v0[:, i], t) for i in range(3)], axis=1)
    return out


def prep_rows(asm):
    """Run each state's prep circuit (antisymmetrizer [+ flavor gates]) with the
    sparse simulator; return concatenated rows, amps, tags."""
    rr, aa, tt = [], [], []
    for i, (o, g) in enumerate(STATES.values()):
        pc = AY.prep_circuit(asm.spec, asm.layout, asm.mode, flavor_gate=g)
        r, a, _ = SP.sim_sparse(pc, AY.sorted_rows(asm, [o]), np.ones(1))
        rr.append(r)
        aa.append(a)
        tt.append(np.full(len(r), i))
    return np.concatenate(rr), np.concatenate(aa), np.concatenate(tt)


# ----------------------------------------------------------------------------
if "map" in SECTIONS:
    t0 = time.time()
    M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]
    Hfq = NB.first_quantized_H(M4, P, N)
    t_chk = 0.9
    Uex = EV.exact_U(Hfq, t_chk)
    worst, n_states, n_sec = 0.0, 0, 0
    for Zs in NB.sector_sizes(M4, N):
        Hs, Ss = NB.sector_H(M4, P, N, Zs)
        Qs = NB.first_quantized_isometry(Ss).toarray()
        iso = float(np.abs(Qs.conj().T @ Qs - np.eye(Ss.dim)).max())
        Us = EV.exact_U(Hs, t_chk)
        worst = max(worst, float(np.abs(Qs @ Us - Uex @ Qs).max()), iso)
        n_states += Ss.dim
        n_sec += 1
    log(f"[map] 4-mode grid N=3: {n_sec} sectors, {n_states} states, "
        f"max |Q U_S - U_fq Q| and |Q^dag Q - 1| = {worst:.2e}")
    Hfq11 = NB.first_quantized_H(m, P, N)
    norm_in = np.linalg.norm(v0, axis=0)
    w11 = 0.0
    for t in (0.7, 3.0):
        a = exact([t])[round(t, 12)]
        b = np.stack([EV.evolve(Hfq11, psi0[:, i], t) for i in range(3)], axis=1)
        w11 = max(w11, float(np.abs(a - b).max()))
    log(f"[map] 11 modes N=3 sector Z={Z} dim {S.dim}: initial-state norms in sector {norm_in}, "
        f"max |mapped sector evolution - product-space expm_multiply| (t=0.7, 3) = {w11:.2e}")
    res["map"] = dict(small_grid_sectors=n_sec, small_grid_states=n_states, small_grid_max_err=worst,
                      sector_Z=Z, sector_dim=S.dim, init_norm_in_sector=norm_in.tolist(),
                      grid11_max_err=w11, seconds=time.time() - t0)
    save()

# ----------------------------------------------------------------------------
if "plain" in SECTIONS:
    out = {}
    for order in (1, 2):
        t0 = time.time()
        asm = AY.build_assembly(m, P, N, 0.1, order=order, mode="nt", tw=tw, ordering="kg")
        rows0 = AY.sorted_rows(asm, [STATES["eemu"][0]])
        fast = AY.run_evolution(asm, 1, rows0=rows0, record=[1])
        C = asm.circuit(1)
        r, a, tg = SP.sim_sparse(C, rows0, np.ones(1))
        idx = TW.decode_rows(tw, asm.layout, r)
        bad = idx < 0
        v = np.zeros(n_sp ** N, dtype=complex)
        np.add.at(v, idx[~bad], a[~bad])
        d = float(np.abs(v - fast["states"][1][:, 0]).max())
        out[f"order{order}"] = dict(n_ops=len(C.ops), max_diff=d, plain_leak=float(np.sum(np.abs(a[bad]) ** 2)),
                                    plain_rows=len(r), seconds=time.time() - t0)
        log(f"[plain] order {order}: {len(C.ops)} ops, plain sparse vs fast simulator max diff {d:.2e}, "
            f"plain leak {out[f'order{order}']['plain_leak']:.1e}, {time.time() - t0:.0f} s")
    res["plain"] = out
    save()

# ----------------------------------------------------------------------------
if "ft" in SECTIONS:
    out = {}
    for order in (1, 2):
        t0 = time.time()
        st = {}
        for mode in ("nt", "ft"):
            asm = AY.build_assembly(m, P, N, 0.2, order=order, mode=mode, tw=tw, ordering="kg")
            r, a, tg = prep_rows(asm)
            st[mode] = AY.run_evolution(asm, 2, rows0=r, amps0=a, tags0=tg, prep=False)
        d = max(float(np.abs(st["nt"]["states"][j] - st["ft"]["states"][j]).max()) for j in (0, 1, 2))
        lk = max(float(st["ft"]["leak"][j].max()) for j in (0, 1, 2))
        out[f"order{order}"] = dict(max_diff_nt_ft=d, ft_leak=lk, seconds=time.time() - t0)
        log(f"[ft] order {order}: FT vs NT circuit (2 steps, dt 0.2, 3 states) max diff {d:.2e}, "
            f"FT register leak {lk:.1e}, {time.time() - t0:.0f} s")
    res["ft"] = out
    save()

# ----------------------------------------------------------------------------
if "main" in SECTIONS:
    t_fine = np.round(np.arange(0, T + 1e-9, 0.05), 10)
    EX = exact(t_fine)
    # the same evolution without the interaction (mu = 0), to show what it changes
    P0 = HM.Params(mu=0.0, dm21=P.dm21, dm31=P.dm31, angles=P.angles, deltaCP=P.deltaCP)
    BE0 = EV.BlockEvolver(NB.sector_H(m, P0, N, Z, sector=S)[0])
    with open(os.path.join(HERE, "exact.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["state", "t", "N_e", "N_mu", "N_tau", "echo",
                    "N_e_mu0", "N_mu_mu0", "N_tau_mu0", "echo_mu0"])
        for t in t_fine:
            ex = EX[round(t, 12)]
            ex0 = Q_S @ np.stack([BE0.evolve(v0[:, i], t) for i in range(3)], axis=1)
            Na, Na0 = AY.flavor_populations(ex, M, N), AY.flavor_populations(ex0, M, N)
            ec, ec0 = AY.loschmidt(psi0, ex), AY.loschmidt(psi0, ex0)
            for i, nm in enumerate(NAMES):
                w.writerow([nm, t, *Na[:, i], ec[i], *Na0[:, i], ec0[i]])
    # near-term SUM per step, for the equal-cost pairwise comparison
    cj = json.load(open(os.path.join(HERE, "costs.json")))
    kin = cj["runs"]["nt order1"]["parts"]["kinetic"]["sum"]
    pair = cj["pair_nt"]["sum"]
    npair = N * (N - 1) // 2
    sum_coll = {o: cj["runs"][f"nt order{o}"]["per_step_from_totals"]["sum"] for o in (1, 2)}
    sum_pw = {1: npair * pair + kin, 2: (2 * npair - 1) * pair + kin}
    ratio = {o: sum_coll[o] / sum_pw[o] for o in (1, 2)}
    log(f"[main] NT SUM per step: collective {sum_coll}, pairwise {sum_pw}, ratio {ratio}")
    res["cost_ratio"] = dict(collective=sum_coll, pairwise=sum_pw, ratio=ratio)
    terms = EV.pairwise_terms_N(m, P, N)
    series = []
    finals = []

    def metrics(scheme, order, dt, j, states, leak_reg=None):
        t = round(j * dt, 12)
        ex = EX.get(t)
        if ex is None:
            ex = exact([t])[t]
        pa = EV.apply_antisymmetrizer(states, n_sp, N)
        e_full = np.linalg.norm(states - ex, axis=0)
        e_A = np.linalg.norm(pa - ex, axis=0)
        lk = np.linalg.norm(states - pa, axis=0)
        F = np.abs(np.sum(ex.conj() * states, axis=0)) ** 2
        Na = AY.flavor_populations(states, M, N)
        Nx = AY.flavor_populations(ex, M, N)
        ec = AY.loschmidt(psi0, states)
        ecx = AY.loschmidt(psi0, ex)
        for i, nm in enumerate(NAMES):
            series.append(dict(scheme=scheme, order=order, dt=dt, state=nm, t=t, err=e_full[i],
                               err_A=e_A[i], leak_A=lk[i],
                               leak_reg=(np.nan if leak_reg is None else max(leak_reg[i], 0.0)),
                               fidelity=F[i], N_e=Na[0, i], N_mu=Na[1, i], N_tau=Na[2, i],
                               dN_max=float(np.abs(Na[:, i] - Nx[:, i]).max()), echo=ec[i],
                               d_echo=abs(ec[i] - ecx[i])))
        return e_full, e_A, lk, F

    for order in (1, 2):
        for dt in DTS[order]:
            n = int(round(T / dt))
            t0 = time.time()
            asm = AY.build_assembly(m, P, N, dt, order=order, mode="nt", tw=tw, ordering="kg")
            r, a, tg = prep_rows(asm)
            run = AY.run_evolution(asm, n, rows0=r, amps0=a, tags0=tg, prep=False)
            prep_err = float(np.abs(run["states"][0] - psi0).max())
            for j in range(n + 1):
                metrics("circuit", order, dt, j, run["states"][j], run["leak"][j])
            ef, eA, lk, F = metrics("circuit", order, dt, n, run["states"][n], run["leak"][n])
            series[-3:] = []                                     # (duplicate of j = n)
            cl = EV.trotter_evolve_collective(m, P, N, psi0, T, n, order, twirl=tw, ordering="kg")
            d_cl = float(np.abs(cl - run["states"][n]).max())
            maxleak_reg = max(float(v.max()) for v in run["leak"].values())
            maxleak_A = max(s["leak_A"] for s in series if s["scheme"] == "circuit"
                            and s["order"] == order and s["dt"] == dt)
            fr = dict(scheme="circuit", order=order, dt=dt, n_steps=n, err_A=eA.tolist(),
                      err=ef.tolist(), fidelity=F.tolist(), max_leak_A=maxleak_A,
                      max_leak_reg=maxleak_reg, pruned=run["pruned"], prep_err=prep_err,
                      diff_vs_classical_collective=d_cl, seconds=time.time() - t0)
            finals.append(fr)
            log(f"[main] circuit order {order} dt {dt} ({n} steps): err_A(T) {np.round(eA, 6)}, "
                f"F(T) {np.round(F, 6)}, max leak_A {maxleak_A:.1e}, max register leak {maxleak_reg:.1e}, "
                f"pruned {run['pruned']:.1e}, |circuit - classical collective| {d_cl:.1e}, "
                f"{time.time() - t0:.0f} s")
            # pairwise (leaky) product: equal dt and equal near-term cost
            for tag, npw in (("pairwise equal dt", n), ("pairwise equal cost", int(round(ratio[order] * n)))):
                t1 = time.time()
                dtp = T / npw
                seq = EV._step_sequence(len(terms), order)
                ops = {key: EV.blockwise_expm(terms[key[0]], key[1] * dtp) for key in set(seq)}
                cur = psi0.copy()
                rec = sorted({int(round(k * npw / n)) for k in range(n + 1)})
                for jj in range(1, npw + 1):
                    for key in seq:
                        cur = ops[key] @ cur
                    if jj in rec:
                        metrics(tag, order, dtp, jj, cur)
                metrics(tag, order, dtp, 0, psi0)
                ef, eA, lk, F = metrics(tag, order, dtp, npw, cur)
                series[-3:] = []
                finals.append(dict(scheme=tag, order=order, dt=dtp, dt_collective=dt, n_steps=npw,
                                   err_A=eA.tolist(), err=ef.tolist(), fidelity=F.tolist(),
                                   leak_A=lk.tolist(), seconds=time.time() - t1))
                log(f"[main] {tag} order {order} dt {dtp:.4g} ({npw} steps): err(T) {np.round(ef, 6)}, "
                    f"err_A(T) {np.round(eA, 6)}, leak_A(T) {np.round(lk, 6)}, {time.time() - t1:.0f} s")
            res["finals"] = finals
            save()
            with open(os.path.join(HERE, "series.csv"), "w", newline="") as fh:   # incremental
                w = csv.DictWriter(fh, fieldnames=list(series[0]))
                w.writeheader()
                w.writerows(series)
    # convergence slopes of the circuit error at T (log-log fit over the dt list)
    slopes = {}
    for order in (1, 2):
        rows_ = [f for f in finals if f["scheme"] == "circuit" and f["order"] == order]
        x = np.log([f["dt"] for f in rows_])
        for i, nm in enumerate(NAMES):
            y = np.log([f["err_A"][i] for f in rows_])
            loc = np.diff(y) / np.diff(x)
            slopes[f"order{order} {nm}"] = dict(fit=float(np.polyfit(x, y, 1)[0]), local=loc.tolist())
            log(f"[main] slope order {order} {nm}: fit {slopes[f'order{order} {nm}']['fit']:.3f}, "
                f"local {np.round(loc, 3)}")
    res["slopes"] = slopes
    save()
    with open(os.path.join(HERE, "series.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(series[0]))
        w.writeheader()
        w.writerows(series)
