"""Opt-in (A) speed-ups of l3e6 (pytest, from qnu-circuits: python3 -m pytest analysis/l3e6/tests):

* FastFockCollective with the parent's frames, batched and parallel: bit-identical to
  l3e.LeanFockCollective; with two-column frames: equal to ~1e-14;
* surv with QNU_A_BATCH / QNU_A_PAR reproduces stored 11-mode N = 3 K values exactly,
  with QNU_A_FRAMES=2col to 1e-10 relative; QNU_VT_CACHE hits are bit-identical.
"""
import importlib.util
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, ROOT)


def _x():
    if "l3e6" in sys.modules:
        return sys.modules["l3e6"]
    spec = importlib.util.spec_from_file_location("l3e6", os.path.join(HERE, "..", "l3e6.py"))
    X = importlib.util.module_from_spec(spec)
    sys.modules["l3e6"] = X
    spec.loader.exec_module(X)
    return X


def test_checkfast_11_N3():
    out = _x().checkfast("11", 3)
    assert out["qr"] == 0.0 and out["qr_par"] == 0.0 and out["qr_1d"] == 0.0
    assert out["2col_par"] < 1e-12


STORED = os.path.join(HERE, "..", "parts", "surv_A_11_N3_dt0.2.jsonl")
ENV = ("QNU_A_BATCH", "QNU_A_PAR", "QNU_A_FRAMES", "QNU_EXACT_BATCH", "QNU_VT_CACHE")


@pytest.mark.parametrize("env,tol", [(dict(QNU_A_BATCH="3", QNU_A_PAR="1"), 0.0),
                                     (dict(QNU_A_BATCH="3", QNU_A_FRAMES="2col"), 1e-10)])
def test_surv_fast_reproduces_stored(tmp_path, monkeypatch, env, tol):
    X = _x()
    recs = [json.loads(line) for line in open(STORED)][:3]
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("QNU_VT_CACHE", str(tmp_path / "vt"))
    monkeypatch.setattr(X, "PARTS", str(tmp_path))
    for rep in range(2):                    # the second pass hits the vt cache
        for f in tmp_path.glob("surv_*.jsonl"):
            f.unlink()
        X.surv("A", "11", 3, 0.2, [X.parse(r["state"]) for r in recs])
        new = {json.loads(line)["state"]: json.loads(line)
               for line in open(tmp_path / "surv_A_11_N3_dt0.2.jsonl")}
        for r in recs:
            for key in ("K", "K_phasefixed", "out_of_Z"):
                a, b = new[r["state"]][key], r[key]
                assert (a == b) if tol == 0.0 else abs(a - b) <= tol * abs(b), (key, a, b)
