"""Execute every code listing shown in primer.tex and compare its output with
the '# -> ...' comments printed in the listing.

Checkpoint snippets in the exercises use objects the reader builds (V, S, neg,
build_UF, W, c); for those the reference solutions in solutions/ are prepended.
Run from the repository root:
    bash -c 'ulimit -v 2000000; OMP_NUM_THREADS=2 timeout 300 python3 docs/primer/checks/run_listings.py'
"""
import io, os, re, sys, contextlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))  # repo root
L = lambda n: ("L", os.path.join(HERE, "listings", n + ".py"))
S = lambda n: ("S", os.path.join(HERE, "solutions", n + ".py"))

CHAINS = {
    "order": [L("order")],
    "gates": [L("gates")],
    "sum": [L("sum")],
    "ternary": [L("ternary")],
    "relmap": [L("relmap")],
    "flavorgate": [L("relmap"), L("flavorgate")],
    "e1_relmap": [S("common"), S("e1_relmap"), L("e1_relmap")],
    "e1_swap": [S("common"), S("e1_swap"), L("e1_swap")],
    "e1_neg": [S("common"), S("e1_neg"), L("e1_neg")],
    "e2_check": [S("common"), S("e2_check"), L("e2_check")],
    "e3_prep": [S("common"), S("e3_prep"), L("e3_prep")],
    "e3_check": [S("common"), S("e3_prep"), L("e3_prep"), S("e3_check"), L("e3_check")],
}


def expected(src):
    out = []
    for line in src.splitlines():
        m = re.search(r"#\s*->\s*(.*?)(\s{2,}\(.*\))?\s*$", line)
        if m:
            out.append(m.group(1).strip())
    return out


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<listing>", "exec"), {"__name__": "__listing__"})
    return [l.strip() for l in buf.getvalue().splitlines() if l.strip()]


fails = 0
for name, chain in CHAINS.items():
    code, exp = "", []
    for kind, path in chain:
        src = open(path).read()
        code += src + "\n"
        if kind == "L":
            exp += expected(src)
    got = run(code)
    ok = got == exp
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: expected {exp} got {got}")

# test template: substitute the reference gates for the placeholder
src = open(os.path.join(HERE, "listings", "test_template.py")).read()
src = src.replace("    # YOUR GATES, e.g. c.gate(SUM, [i, j])",
                  "    c.gate(SUM, [1, 0]).gate(SUM, [0, 1])")
got = run(src + "\ntest_V_diagonalizes_swap()\nprint('passed')\n")
ok = got == ["passed"]
fails += not ok
print(f"[{'PASS' if ok else 'FAIL'}] test_template: {got}")
# and the unfilled stub must FAIL (identity circuit does not diagonalize SWAP)
src0 = open(os.path.join(HERE, "listings", "test_template.py")).read()
try:
    run(src0 + "\ntest_V_diagonalizes_swap()\n")
    print("[FAIL] empty stub unexpectedly passes"); fails += 1
except AssertionError:
    print("[PASS] empty stub fails as it should")

print("ALL LISTINGS OK" if fails == 0 else f"{fails} FAILURES")
sys.exit(1 if fails else 0)
