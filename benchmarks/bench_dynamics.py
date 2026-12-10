"""Benchmark the time-evolution ("dynamic simulation") paths of ``qnu``.

Every case runs in its OWN subprocess, one after another (never in parallel),
so the peak RSS of a case is not polluted by earlier cases.  Per case we record

* ``time_s``     : wall time of the timed call (best of ``repeat`` runs when a
                   single run is short, see ``_timeit``);
* ``rss_setup``  : peak RSS (MiB) after imports and the untimed setup;
* ``rss_peak``   : peak RSS (MiB) of the whole case process (ru_maxrss);
* ``tm_peak``    : tracemalloc peak (MiB) of ONE extra run of the timed call
                   (numpy buffers are tracked; skipped for runs > 60 s).

Usage (always under the memory/thread caps, see README):

    bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 1200 \
        python3 benchmarks/bench_dynamics.py --all --out benchmarks/results_after.json'
    python3 benchmarks/bench_dynamics.py --list
    python3 benchmarks/bench_dynamics.py --case evo_csy_35_eig            # one case, JSON line
    python3 benchmarks/bench_dynamics.py --profile trotter_err_dense_11   # cProfile, cumtime
    python3 benchmarks/bench_dynamics.py --table a.json b.json           # before/after table

Cases whose name ends in ``_new`` use APIs added by the optimisation pass
(``evolution.BlockEvolver`` and friends); they do not exist in the baseline.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import subprocess
import sys
import time
import tracemalloc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# QNU_ROOT: directory containing the ``qnu`` package to benchmark (default: this
# repo).  Used to benchmark a pristine copy of the baseline package.
PKG_ROOT = os.environ.get("QNU_ROOT", ROOT)
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

import numpy as np  # noqa: E402

GRIDS = {"11": (3, True), "28": (3, False), "35": (5, True)}
NT = 100                        # time points for the time-grid cases
CASE_TIMEOUT = int(os.environ.get("QNU_BENCH_TIMEOUT", "600"))   # per case, seconds


def _rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ----------------------------------------------------------------------------- helpers
def _modes(g):
    from qnu import grid
    return grid.modes(*GRIDS[g])


def _P():
    from qnu import hamiltonians as HM
    return HM.Params(mu=0.3)


def _psi(modes, seed=0):
    """Random normalised antisymmetric (fermionic) two-neutrino state."""
    from qnu import hamiltonians as HM
    n = HM.n_single(modes)
    rng = np.random.default_rng(seed)
    v = rng.normal(size=n * n) + 1j * rng.normal(size=n * n)
    v = HM.antisym_projector(n) @ v
    return v / np.linalg.norm(v)


CSY_TBAR_MAX = {"11": 10.0, "28": 2.0, "35": 2.0}   # shorter on big grids: expm path is slow


def _csy_setup(g, Tbar=1e3, kec=False):
    """CSY-style long-time run: Params.csy(Tbar), t = Tbar * tbar, NT points with
    tbar in [0, CSY_TBAR_MAX[g]] (t up to 1e4 on 11 modes, 2e3 on 28/35)."""
    from qnu import hamiltonians as HM
    m = _modes(g)
    p = HM.Params.csy(Tbar, 1.0)
    H = HM.H_eff1(m, p, 0.0) if kec else HM.H_full(m, p)
    times = Tbar * np.linspace(0.0, CSY_TBAR_MAX[g], NT)
    return m, H, _psi(m, 1), times


# ----------------------------------------------------------------------------- case registry
CASES: dict = {}


def case(name, repeat=3):
    def deco(fn):
        CASES[name] = (fn, repeat)
        return fn
    return deco


# --- Hamiltonian construction -------------------------------------------------
for _g in GRIDS:
    def _mk(g):
        @case(f"build_Hkin_{g}")
        def _a():
            from qnu import hamiltonians as HM
            m, P = _modes(g), _P()
            return lambda: HM.H_kin(m, P)

        @case(f"build_Hnunu_{g}")
        def _b():
            from qnu import hamiltonians as HM
            m, P = _modes(g), _P()
            return lambda: HM.H_nunu(m, P)

        for dE in (0.0, 0.3, 1.0):
            @case(f"build_Heff1_{g}_dE{dE:g}")
            def _c(dE=dE):
                from qnu import hamiltonians as HM
                m, P = _modes(g), _P()
                return lambda: HM.H_eff1(m, P, dE)

        @case(f"build_Hfull_{g}")
        def _d():
            from qnu import hamiltonians as HM
            m, P = _modes(g), _P()
            return lambda: HM.H_full(m, P)
    _mk(_g)


# --- exact evolution over a time grid (NT points) ---------------------------
@case("evo_grid_11_exactU_per_t_20pts", repeat=1)
def _():
    """Naive dense path: exact_U(H, t) @ psi at every t (one eigh per t).
    Only 20 time points (cost is linear in the number of points)."""
    from qnu import hamiltonians as HM, evolution as EV
    m = _modes("11")
    H, psi = HM.H_full(m, _P()), _psi(m)
    times = np.linspace(0, 20, 20)
    return lambda: [EV.exact_U(H, t) @ psi for t in times]


@case("evo_grid_11_eigh_once", repeat=3)
def _():
    """Dense path with ONE eigh reused for all t (what test_csy_regression does by hand)."""
    from qnu import hamiltonians as HM
    m = _modes("11")
    H, psi = HM.H_full(m, _P()), _psi(m)
    times = np.linspace(0, 20, NT)

    def run():
        w, V = np.linalg.eigh(H.toarray())
        c = V.conj().T @ psi
        return (np.exp(-1j * np.outer(times, w)) * c) @ V.T
    return run


for _g in GRIDS:
    def _mk(g):
        @case(f"evo_grid_{g}_evolve_times", repeat=1)
        def _a():
            from qnu import hamiltonians as HM, evolution as EV
            m = _modes(g)
            H, psi = HM.H_full(m, _P()), _psi(m)
            times = np.linspace(0, 20, NT)
            return lambda: EV.evolve_times(H, psi, times)

        @case(f"evo_grid_{g}_blocks_new", repeat=3)
        def _b():
            from qnu import hamiltonians as HM, evolution as EV
            m = _modes(g)
            H, psi = HM.H_full(m, _P()), _psi(m)
            times = np.linspace(0, 20, NT)
            return lambda: EV.evolve_times(H, psi, times, method="blocks")

        # long-time CSY run (Tbar = 1e3 -> t up to 1e4)
        @case(f"evo_csy_{g}_evolve_times", repeat=1)
        def _c():
            from qnu import evolution as EV
            _, H, psi, times = _csy_setup(g)
            return lambda: EV.evolve_times(H, psi, times)

        @case(f"evo_csy_{g}_blocks_new", repeat=3)
        def _d():
            from qnu import evolution as EV
            _, H, psi, times = _csy_setup(g)
            return lambda: EV.evolve_times(H, psi, times, method="blocks")

        @case(f"evolve_single_{g}_t2", repeat=3)
        def _e():
            from qnu import hamiltonians as HM, evolution as EV
            m = _modes(g)
            H, psi = HM.H_full(m, _P()), _psi(m)
            return lambda: EV.evolve(H, psi, 2.0)
    _mk(_g)


@case("evo_csy_11_eigh_once", repeat=3)
def _():
    _, H, psi, times = _csy_setup("11")

    def run():
        w, V = np.linalg.eigh(H.toarray())
        c = V.conj().T @ psi
        return (np.exp(-1j * np.outer(times, w)) * c) @ V.T
    return run


# --- exact unitaries (dense, 11 modes) ---------------------------------------
@case("exactU_11_Hfull", repeat=3)
def _():
    from qnu import hamiltonians as HM, evolution as EV
    H = HM.H_full(_modes("11"), _P())
    return lambda: EV.exact_U(H, 0.8)


@case("blockwise_expm_11_Hfull", repeat=3)
def _():
    from qnu import hamiltonians as HM, evolution as EV
    H = HM.H_full(_modes("11"), _P())
    return lambda: EV.blockwise_expm(H, 0.8)


for _g in ("28", "35"):
    def _mk(g):
        @case(f"blockwise_expm_{g}_Hfull", repeat=1)
        def _a():
            from qnu import hamiltonians as HM, evolution as EV
            H = HM.H_full(_modes(g), _P())
            return lambda: EV.blockwise_expm(H, 0.8)
    _mk(_g)


# --- Trotter -----------------------------------------------------------------
for _n in (4, 8, 16, 32):
    for _o in (1, 2):
        def _mk(n, o):
            @case(f"trotter_err_dense_11_o{o}_n{n}", repeat=1)
            def _a():
                from qnu import hamiltonians as HM, evolution as EV
                m, P = _modes("11"), _P()
                terms = [HM.H_kin(m, P), HM.H_nunu(m, P)]
                return lambda: EV.trotter_error(terms, 2.0, n, o)
        _mk(_n, _o)


@case("trotter_U_11_o2_n16", repeat=1)
def _():
    from qnu import hamiltonians as HM, evolution as EV
    m, P = _modes("11"), _P()
    terms = [HM.H_kin(m, P), HM.H_nunu(m, P)]
    return lambda: EV.trotter_U(terms, 2.0, 16, 2)


for _g in GRIDS:
    for _n in (8, 32):
        def _mk(g, n):
            @case(f"trotter_err_psi_{g}_o2_n{n}", repeat=1)
            def _a():
                from qnu import hamiltonians as HM, evolution as EV
                m, P = _modes(g), _P()
                terms = [HM.H_kin(m, P), HM.H_nunu(m, P)]
                psi = _psi(m, 6)
                return lambda: EV.trotter_error(terms, 2.0, n, 2, psi=psi)
        _mk(_g, _n)


# --- pair unitaries / chunk targets -------------------------------------------
for _g in GRIDS:
    def _mk(g):
        @case(f"U_pair_{g}", repeat=1)
        def _a():
            from qnu import evolution as EV
            m, P = _modes(g), _P()
            return lambda: EV.U_pair(m, P, 1.3)

        @case(f"U_pair_rank1_{g}", repeat=1)
        def _b():
            from qnu import evolution as EV
            m, P = _modes(g), _P()
            return lambda: EV.U_pair_rank1(m, P, 1.3)

        @case(f"U_pair_rank1_{g}_dE0.3", repeat=1)
        def _c():
            from qnu import evolution as EV
            m, P = _modes(g), _P()
            return lambda: EV.U_pair_rank1(m, P, 1.3, dE_tol=0.3)

        @case(f"pair_term_target_{g}_all", repeat=1)
        def _d():
            """One chunk target per non-null Z block (what a C-chunk sweep does)."""
            from qnu import weights as W, evolution as EV
            m, P = _modes(g), _P()
            Zs = [b.Z for b in W.z_blocks(m) if not b.null]
            return lambda: [EV.pair_term_target(m, P, 1.3, Z) for Z in Zs]
    _mk(_g)


# --- register comparison (two neutrinos) ---------------------------------------
for _g in ("11", "28", "35"):
    def _mk(g):
        @case(f"compare_2nu_{g}", repeat=1)
        def _a():
            """compare_on_physical on the 2-neutrino register: an exp(-i th Pi_sym)
            gate on the two flavor qutrits vs its sparse physical target."""
            import scipy.sparse as sp
            from qnu import grid, embedding as emb, qutrit_sim as qs
            m = _modes(g)
            V2 = emb.isometry_two(m)
            kq1 = grid.qutrits_per_neutrino(grid.n_trits_needed(m))
            M = len(m)
            d1 = 3 * M
            idx = np.arange(d1 * d1)
            j1, j2 = idx // d1, idx % d1
            a1, i1, a2, i2 = j1 // M, j1 % M, j2 // M, j2 % M
            swp = (a2 * M + i1) * d1 + (a1 * M + i2)
            Sf = sp.csr_matrix((np.ones(idx.size), (swp, idx)), shape=(d1 * d1,) * 2)
            I = sp.identity(d1 * d1, format="csr")
            th = 0.37
            Ut = (I + (np.exp(-1j * th) - 1) * 0.5 * (I + Sf)).tocsr()
            C = qs.Circuit(2 * kq1).gate(qs.exp_pi_sym(th), [0, kq1])
            ns = 8 if g != "35" else 2
            return lambda: emb.compare_on_physical(C, Ut, V2, n_random_states=ns, seed=11)
    _mk(_g)


# ----------------------------------------------------------------------------- runner
def _timeit(fn, repeat):
    """(best wall time, best CPU time, CPU time of the FIRST (cold) run, result);
    repeats only while runs are short."""
    best, bcpu, first, res = math.inf, math.inf, None, None
    for i in range(repeat):
        if i and best > 2.0:
            break
        t0, c0 = time.perf_counter(), time.process_time()
        r = fn()
        best = min(best, time.perf_counter() - t0)
        c = time.process_time() - c0
        bcpu = min(bcpu, c)
        first = c if first is None else first
        res = r if res is None else res
    return best, bcpu, first, res


def run_case(name: str, tm: bool = True) -> dict:
    fn_setup, repeat = CASES[name]
    try:
        call = fn_setup()
    except (AttributeError, TypeError) as e:     # new API missing in the baseline
        return dict(case=name, error=f"{type(e).__name__}: {e}")
    rss_setup = _rss_mib()
    try:
        t, tcpu, tfirst, _ = _timeit(call, repeat)
    except (AttributeError, TypeError) as e:
        return dict(case=name, error=f"{type(e).__name__}: {e}")
    rss_peak = _rss_mib()
    import qnu
    out = dict(case=name, time_s=t, cpu_s=tcpu, cpu_first_s=tfirst, load1=os.getloadavg()[0],
               threads=os.environ.get("OPENBLAS_NUM_THREADS"), rss_setup=rss_setup, rss_peak=rss_peak,
               qnu=os.path.dirname(qnu.__file__))
    if tm and t < 60:
        tracemalloc.start()
        call()
        out["tm_peak"] = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
    return out


def run_all(names, out_path, base_root=None):
    """Run every case in its own subprocess.  With ``base_root`` (a directory
    holding the baseline ``qnu``), each case is run first against the baseline
    and then against this repo, back to back, so both see the same machine
    load; results go to ``out_path`` with suffixes _base / _new."""
    if base_root is not None:
        stem, ext = os.path.splitext(out_path)
        _run_list(names, stem + "_base" + ext, stem + "_new" + ext, base_root)
        return
    _run_list(names, out_path, None, None)


def _one(nm, root):
    env = dict(os.environ)
    if root is not None:
        env["QNU_ROOT"] = root
    else:
        env.pop("QNU_ROOT", None)
    cmd = [sys.executable, os.path.abspath(__file__), "--case", nm]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=CASE_TIMEOUT, env=env)
    except subprocess.TimeoutExpired:
        return dict(case=nm, error=f"timeout > {CASE_TIMEOUT} s")
    line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return dict(case=nm, error=(p.stderr.strip().splitlines() or ["?"])[-1])


def _run_list(names, out_a, out_b, base_root):
    ra, rb = [], []
    for nm in names:
        pairs = [(_one(nm, base_root), ra)] if base_root is None else \
            [(_one(nm, base_root), ra), (_one(nm, None), rb)]
        for r, lst in pairs:
            lst.append(r)
            tag = "" if base_root is None else ("[base] " if lst is ra else "[new]  ")
            if "error" in r:
                print(f"{tag}{nm:40s} ERROR {r['error']}", flush=True)
            else:
                print(f"{tag}{nm:40s} {r['time_s']:9.4f} s  cpu {r['cpu_s']:9.4f} s  rss "
                      f"{r['rss_peak']:7.1f} MiB  tm {r.get('tm_peak', float('nan')):7.1f} MiB",
                      flush=True)
    with open(out_a, "w") as fh:
        json.dump(ra, fh, indent=1)
    if out_b:
        with open(out_b, "w") as fh:
            json.dump(rb, fh, indent=1)


def profile(name, n=30):
    import cProfile
    import pstats
    fn_setup, _ = CASES[name]
    call = fn_setup()
    pr = cProfile.Profile()
    pr.enable()
    call()
    pr.disable()
    pstats.Stats(pr).sort_stats("cumulative").print_stats(n)


def table(before_path, after_path=None):
    """Markdown table of one result file, or a before/after comparison.
    Speedup = before CPU / after CPU (CPU time is less sensitive to machine load)."""
    B = {r["case"]: r for r in json.load(open(before_path))}
    A = {r["case"]: r for r in json.load(open(after_path))} if after_path else {}

    def f(r, k, fmt):
        return "n/a" if r is None or "error" in r or k not in r else format(r[k], fmt)
    if not A:
        print("| case | wall [s] | CPU [s] | peak RSS [MiB] | tracemalloc peak [MiB] |")
        print("|---|---:|---:|---:|---:|")
        for k, r in B.items():
            print(f"| {k} | {f(r, 'time_s', '.3g')} | {f(r, 'cpu_s', '.3g')} | "
                  f"{f(r, 'rss_peak', '.0f')} | {f(r, 'tm_peak', '.1f')} |")
        return
    print("| case | before wall [s] | before CPU [s] | after wall [s] | after CPU [s] | speedup (CPU) "
          "| RSS before [MiB] | RSS after [MiB] | tm before [MiB] | tm after [MiB] |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in list(B) + [k for k in A if k not in B]:
        b, a = B.get(k), A.get(k)
        sp = ""
        if b and a and "error" not in b and "error" not in a:
            sp = f"{b['cpu_s'] / a['cpu_s']:.3g}x"
        print(f"| {k} | {f(b, 'time_s', '.3g')} | {f(b, 'cpu_s', '.3g')} | {f(a, 'time_s', '.3g')} | "
              f"{f(a, 'cpu_s', '.3g')} | {sp} | {f(b, 'rss_peak', '.0f')} | {f(a, 'rss_peak', '.0f')} | "
              f"{f(b, 'tm_peak', '.1f')} | {f(a, 'tm_peak', '.1f')} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated substring filter for --all")
    ap.add_argument("--case")
    ap.add_argument("--profile")
    ap.add_argument("--table", nargs="+")
    ap.add_argument("--base-root", default=None,
                    help="with --all: interleave runs against the qnu package in this directory")
    ap.add_argument("--out", default=os.path.join(ROOT, "benchmarks", "results.json"))
    a = ap.parse_args()
    if a.list:
        print("\n".join(CASES))
    elif a.case:
        print(json.dumps(run_case(a.case)))
    elif a.profile:
        profile(a.profile)
    elif a.table:
        table(*a.table)
    elif a.all:
        subs = None if a.only is None else a.only.split(",")
        names = [n for n in CASES if subs is None or any(x in n for x in subs)]
        run_all(names, a.out, a.base_root)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
