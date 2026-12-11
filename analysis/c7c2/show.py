"""Print errS (mu t in [0,3]) and fitted slopes from dynamics_<case>.json."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
for name in sys.argv[1:]:
    R = json.load(open(os.path.join(HERE, f"dynamics_{name}.json")))
    print(name, R["Z"], "dim", R["dim"])
    for k, v in R["res"].items():
        s = R["slopes"][k]
        vals = " ".join("%.1e" % v[str(mu)]["scaled"]["errS"] if "scaled" in v[str(mu)] else "  ERR  "
                        for mu in R["mus"])
        md = R["info"].get(k, {}).get(str(R["mus"][0]), {}).get("min_denominator")
        print(f"  {k:10s} slope errS {s['errS'] if s['errS'] is None else round(s['errS'], 2)!s:5s} "
              f"dN {s['dN'] if s['dN'] is None else round(s['dN'], 2)!s:5s} mindenom {md if md is None else round(md, 4)!s:7s} | {vals}")
