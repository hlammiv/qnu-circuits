"""L3e7: firm up the max-over-states Trotter constants K of l3e6 (more states, more grids / N,
delta-t convergence of the maximisers).  Same K definitions and code path as analysis/l3e6
(imported, not copied); only the output directory and the state bookkeeping are new.

Symmetry: the Hamiltonian depends on the modes only through |z| and the pair angles, so K is
invariant under the point group of the grid: D4 (8 elements) on the full-plane 28-mode grid,
the mirror z_y -> -z_y on the flux grids (11, 20 modes).  Surveys run one representative per
orbit (the lexicographically smallest image); `symcheck` verifies the invariance on states run.

Usage (from the qnu-circuits root):
  python3 analysis/l3e7/l3e7.py surv A|B <grid> N dt <states> [part parts]
      as analysis/l3e6 surv, output analysis/l3e7/parts/surv_<A|B>_<grid>_N<N>_dt<dt>.jsonl
  python3 analysis/l3e7/l3e7.py seq A|B <grid> N dt <file1,file2,...>
      surv over several state files in turn in one process (the 28-mode (B) setup is paid once)
  python3 analysis/l3e7/l3e7.py pred <grid> N [varV]
      writes states/pred_<grid>_N<N>.jsonl: every orbit representative with its predictors
      (lam, F, lamA, FA, and varV if asked) and orbit size
  python3 analysis/l3e7/l3e7.py symcheck
      max spread of K within each symmetry orbit over the l3e6 + l3e7 records
"""
import glob
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
spec = importlib.util.spec_from_file_location("l3e6", os.path.join(AN, "l3e6", "l3e6.py"))
X = importlib.util.module_from_spec(spec)
sys.modules["l3e6"] = X
spec.loader.exec_module(X)
X.PARTS = os.path.join(HERE, "parts")
STATES = os.path.join(HERE, "states")


def group(g):
    if g == "28":
        def op(sw, sx, sy):
            return lambda z: (sx * z[1], sy * z[0]) if sw else (sx * z[0], sy * z[1])
        return [op(sw, sx, sy) for sw in (False, True) for sx in (1, -1) for sy in (1, -1)]
    return [lambda z: (z[0], z[1]), lambda z: (z[0], -z[1])]


def canon(g, zs):
    return min(tuple(sorted(op(tuple(z)) for z in zs)) for op in group(g))


def orbits(g, N):
    """{representative: orbit size} over all N-mode states of the grid."""
    out = {}
    for zs in X.all_states(g, N):
        c = canon(g, zs)
        out[c] = out.get(c, 0) + 1
    return out


def pred(g, N, varV=False):
    os.makedirs(STATES, exist_ok=True)
    fn = os.path.join(STATES, f"pred_{g}_N{N}.jsonl")
    orb = sorted(orbits(g, N).items(), key=lambda t: (sum(z[0] for z in t[0]), sum(z[1] for z in t[0])))
    vv = X.var_V(g, N, [list(r) for r, _ in orb]) if varV else [None] * len(orb)
    with open(fn, "w") as fh:
        for (rep, size), v in zip(orb, vv):
            zs = [list(z) for z in rep]
            rec = dict(state=X.fmt(rep), Z=[sum(z[0] for z in rep), sum(z[1] for z in rep)], orbit=size,
                       **X.predictors(g, rep))
            if v is not None:
                rec["varV"] = v
            fh.write(json.dumps(rec) + "\n")
    print(os.path.basename(fn))


def records():
    """(tr, grid, N, dt) -> {state: rec} over analysis/l3e6/parts and analysis/l3e7/parts."""
    import re
    runs = {}
    for d in (os.path.join(AN, "l3e6", "parts"), X.PARTS):
        for fn in glob.glob(os.path.join(d, "surv_*.jsonl")):
            tr, g, N, dt = re.match(r"surv_([AB])_(\d+)_N(\d+)_dt([\d.]+)\.jsonl", os.path.basename(fn)).groups()
            dd = runs.setdefault((tr, g, int(N), float(dt)), {})
            for line in open(fn):
                r = json.loads(line)
                dd.setdefault(r["state"], r)
    for fn in glob.glob(os.path.join(AN, "l3e5", "parts", "prod_N*_layers-cyclic_dt*.json")):
        if "drop" in fn:                        # the (B) 11-mode N = 5-7 runs of analysis/l3e5
            continue
        r = json.load(open(fn))
        st = X.fmt(sorted(map(tuple, r["modes"])))
        runs.setdefault(("B", "11", r["N"], r["dt"]), {}).setdefault(st, dict(
            state=st, modes=r["modes"], Z=r["Z"], K=r["K"], K_phasefixed=r["K_phasefixed"], leak=r["leak"],
            seconds=r["seconds"], source="analysis/l3e5"))
    return runs


def symcheck():
    worst = {}
    for (tr, g, N, dt), d in sorted(records().items()):
        orb = {}
        for s, r in d.items():
            orb.setdefault(canon(g, X.parse(s)), []).append(r)
        for key in ("K", "K_phasefixed"):
            sp = [max(r[key] for r in v) / min(r[key] for r in v) - 1 for v in orb.values() if len(v) > 1]
            if sp:
                worst[(tr, g, N, dt, key)] = (len(sp), max(sp))
    for k, v in worst.items():
        print(k, "orbits with >1 state run:", v[0], "max rel spread %.2e" % v[1])


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "surv":
        tr, g, N, dt, st = a[1], a[2], int(a[3]), float(a[4]), a[5]
        if st == "all":
            states = X.all_states(g, N)
        elif st.startswith("file:"):
            states = [X.parse(line.strip()) for line in open(st[5:]) if line.strip()]
        else:
            states = [X.parse(st)]
        part, parts = (int(a[6]), int(a[7])) if len(a) > 7 else (0, 1)
        X.surv(tr, g, N, dt, states, part, parts)
    elif a[0] == "seq":
        for fn in a[5].split(","):
            X.surv(a[1], a[2], int(a[3]), float(a[4]), [X.parse(line.strip()) for line in open(fn) if line.strip()])
    elif a[0] == "pred":
        pred(a[1], int(a[2]), len(a) > 3 and a[3] == "varV")
    elif a[0] == "symcheck":
        symcheck()
    else:
        raise SystemExit(__doc__)
