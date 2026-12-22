"""C5k2: how many tree blocks are classical (angles 0 or pi on every point).

  python3 analysis/c5ki/c5k2_blocks.py

Run from the qnu-circuits root.  Rebuilds the C5k2 pair terms at dE_tol = 0.3
with tree_classical (the 'lever' spec, the C5k spec of c5ki.json, and the
adopted descent spec 'pair_*_cl' where one exists; specs from c5k2.json) and
records, per tree level, whether the R01 and R12 blocks are classical
(qnu.muxw._is_classical on the level's angles) and which of them
classical_level actually builds without V gates (F_3 degree-<=2 fit found).
A block is one rotation (R01 or R12) of one tree level; a level without
R12 points has one block.

Output: analysis/c5ki/c5k2_blocks.json (table on stdout -> c5k2_blocks.out).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.argv = [os.path.join(HERE, "c5k2.py")]
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("c5k2", os.path.join(HERE, "c5k2.py"))
K2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(K2)
MW = K2.MW

D = json.load(open(os.path.join(HERE, "c5k2.json")))
GRIDS = [("z3-flux", 11), ("z4-flux", 20), ("z3-full", 28)]

rec_levels = []
_orig_cl = MW.classical_level
_orig_bt = MW.build_tree


def classical_level(pts01, v01, pts12, v12, m, *, n_anc=0):
    plan = _orig_cl(pts01, v01, pts12, v12, m, n_anc=n_anc)
    rec_levels[-1].append(dict(
        n01=len(pts01), n12=len(pts12),
        c01=bool(pts01) and MW._is_classical(v01), c12=bool(pts12) and MW._is_classical(v12),
        built=sorted("".join(map(str, b)) for b in (plan["skip"] if plan else ()))))
    return plan


def build_tree(*a, **kw):
    if kw.get("classical"):
        rec_levels.append([])
    return _orig_bt(*a, **kw)


MW.classical_level = classical_level
MW.build_tree = build_tree


def count(g, key):
    r = D[key]
    rec_levels.clear()
    K2.C._TCACHE.clear()   # c5ki.py's tree cache would skip the level records
    M = K2.C.modes_of(g)
    PT = K2.build(M, g, 0.3, r["spec"], r["frame"], pfit=r["pfit"], cl=True)
    trees = [t for t in rec_levels if t]
    names = [[n for n, *_ in ti.lines if "C" in n] for ti in PT.info["tree"]]
    assert names == r["classical_levels"], (names, r["classical_levels"])
    assert len(trees) == len(PT.info["tree"]), (len(trees), len(PT.info["tree"]))
    lv = [x for t in trees for x in t]
    blocks = sum((x["n01"] > 0) + (x["n12"] > 0) for x in lv)
    classical = sum(x["c01"] + x["c12"] for x in lv)
    built = sum(len(x["built"]) for x in lv)
    both_rot = sum((x["n12"] > 0) and not x["c01"] and not x["c12"] for x in lv)
    return dict(spec_key=key, n_trees=len(trees), n_levels=len(lv), blocks=blocks,
                classical_blocks=classical, built_without_V=built,
                levels_both_rotations=both_rot, levels=trees)


def main():
    MW.set_omp_engine("fft")
    out = {}
    for g, nm in GRIDS:
        for key in (f"lever_{g}_0.3", f"pair_{g}_0.3_cl"):
            if key not in D:
                continue
            r = count(g, key)
            r["modes"] = nm
            out[key] = r
            print(f"{g:8s} {nm:3d} modes  {key:22s} trees {r['n_trees']}  levels {r['n_levels']:3d}  "
                  f"classical blocks {r['classical_blocks']:3d} / {r['blocks']:3d}  "
                  f"built w/o V {r['built_without_V']:3d}  levels with 2 rotations "
                  f"{r['levels_both_rotations']}", flush=True)
    json.dump(out, open(os.path.join(HERE, "c5k2_blocks.json"), "w"), indent=1)


main()
