"""L3k: new Trotter-constant runs that test the K extrapolation behind the FT (A)-vs-(B) crossings.

Same K definitions, code path and initial states as the existing runs (imported, not copied):
  surv / seq / pred   analysis/l3e7 (-> analysis/l3e6): (A) lean Fock collective, (B) lean
                      product-space pairwise; K = err(t = 6) / dt^2, phase-fixed and raw
  lo                  analysis/l3e3: leading-order (dt -> 0) K of (B) on 11 modes
Only the output directories change: parts/ and states/ here.

Usage (from the qnu-circuits root):
  python3 analysis/l3k/l3k.py surv A|B <grid> N dt <states> [part parts]   (as l3e6 / l3e7 surv)
  python3 analysis/l3k/l3k.py seq A|B <grid> N dt <file1,file2,...>
  python3 analysis/l3k/l3k.py pred <grid> N [varV]       -> states/pred_<grid>_N<N>.jsonl
  python3 analysis/l3k/l3k.py lo N <states> [dt,dt] [part parts] [--batch=B]
                                                         (as l3e3 surv; -> parts/lo_B_11_N<N>.jsonl)
Threads: NUMBA_NUM_THREADS for (B) and lo; (A) is single-threaded.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
PARTS = os.path.join(HERE, "parts")
STATES = os.path.join(HERE, "states")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(AN, rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "lo":
        sys.path.insert(0, os.path.join(AN, "l3e3"))
        L3 = _load("l3e3", "l3e3/l3e3.py")
        L3.PARTS = PARTS
        flags = [x for x in a if x.startswith("--")]
        a = [x for x in a if not x.startswith("--")]
        batch = 8
        for f in flags:
            if f.startswith("--batch="):
                batch = int(f.split("=")[1])
        N = int(a[1])
        dts = tuple(float(x) for x in a[3].split(",")) if len(a) > 3 else L3.DTS
        part, parts = (int(a[4]), int(a[5])) if len(a) > 5 else (0, 1)
        L3.surv(N, L3.states_arg(N, a[2]), dts, part, parts, "flav", batch)
    else:
        L7 = _load("l3e7", "l3e7/l3e7.py")
        L7.X.PARTS = PARTS
        L7.STATES = STATES
        sys.argv = [sys.argv[0]] + a
        X = L7.X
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
                X.surv(a[1], a[2], int(a[3]), float(a[4]),
                       [X.parse(line.strip()) for line in open(fn) if line.strip()])
        elif a[0] == "pred":
            L7.pred(a[1], int(a[2]), len(a) > 3 and a[3] == "varV")
        else:
            raise SystemExit(__doc__)
