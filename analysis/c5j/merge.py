"""Merge the part files of parallel c5j.py runs (c5j_*.json) into c5j.json.

  python3 analysis/c5j/merge.py
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "c5j.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for fn in sorted(glob.glob(os.path.join(HERE, "c5j_*.json"))):
    for sec, d in json.load(open(fn)).items():
        res.setdefault(sec, {}).update(d)
    os.remove(fn)
with open(OUT, "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print({k: len(v) for k, v in res.items()})
