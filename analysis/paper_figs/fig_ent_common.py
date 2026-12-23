"""Shared loading for the entanglement figures (analysis/l4: l4.json, parts/*.json)."""
import json
import os

import numpy as np

from paper_style import OI, TREAT, TREAT_MK

HERE = os.path.dirname(os.path.abspath(__file__))
L4 = os.path.join(HERE, "..", "l4")
PARTS = os.path.join(L4, "parts")
HS = ["A", "B03", "B0", "F"]
KEY = {"A": "full", "B03": "near", "B0": "near0", "F": "forward"}
LAB = {"A": r"$H_{\rm f}$", "B03": r"$H_{\rm ns}$", "B0": r"$H_{\rm ns}$, $\Delta E_{\rm tol}=0$",
       "F": r"$H_{\rm fwd}$"}
COL = {h: TREAT[KEY[h]] for h in HS}
MK = {h: TREAT_MK[KEY[h]] for h in HS}
C_SK, C_FL, C_NE = OI[0], OI[4], OI[5]
REP_N, REP_STATE = 8, "emu"
rows = json.load(open(os.path.join(L4, "l4.json")))["rows"]
Ns_all = sorted({r["N"] for r in rows})
N = np.array(Ns_all)


def sel(**kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def part(H, n, mu):
    fn = os.path.join(PARTS, f"{H}_N{n}_mu{mu}.json")
    return json.load(open(fn)) if os.path.exists(fn) else None
