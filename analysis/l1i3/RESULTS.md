# L1i3: a 9-step cancelling cycle at N = 5? CP-SAT search (not settled)

![l1i3](l1i3.png)

*Wall time of each CP-SAT run (OR-Tools 9.15, 1 worker, shared machine) against the cycle length K. Circles: infeasibility proved. Stars: a cycle was found and checked exactly. Open triangles: stopped at the time limit without a verdict. Blue: tournament model (`tour`); orange: the same with one order per commutation class (`lex`). The K = 12 points are controls.*

## Answer first

- **K = 9 is still open.** Two global CP-SAT runs gave no verdict, either way:
  - `tour`: 16 000 s, 1.5M conflicts.
  - `lex`: 30 000 s, 2.0M conflicts.
  - A run with one orbit fixed (orbit 0) gave none in 970 s.
- **The exact model is right, and CP-SAT handles the cases that were settled before.**
  - K = 3: infeasible in 0.6 s (`tour`) and 1.0 s (`lex`), against 251 s for the exact HiGHS program of l1i2.
  - K = 6: infeasible in 116 s (`tour`) and 320 s (`lex`), in one global solve. l1i2 needed a 4524-orbit relaxation split plus 22 exact programs.
  - These are independent confirmations of l1i2's K = 3 and K = 6 results.
- **Controls.**
  - With all 12 orders of a known A₄ cycle (l1i2 `single_orbit`, orbit 1056) fixed, the model is feasible at once. With 6 of the 12 fixed, CP-SAT completes the other 6 in 314 s. Both solutions check exactly (integer residual 0).
  - The `lex` model admits exactly 542 880 orders for one order, the number of commutation classes (l1i2 section 1).
  - A free K = 12 search (`tour`) found nothing in 600 s.
- **Cost growth.** Time grows by about 100–300× from K = 3 to K = 6. At that rate K = 9 would need of order 10⁴–10⁵ times the K = 6 time, i.e. 10⁶–10⁷ s, against the 3 × 10⁴ s spent. So the open status is a budget limit, not a sign that a solution exists.
- **No change to the L1i statement:** a cancelling cycle shorter than `"a4"` (K = 12) would need K = 9 and no relabeling symmetry (l1i2 section 5). Low priority stays the right call.

## Method

`cpsat.py` builds the exact program of `../l1i2/ilp_orders.py` and hands it to CP-SAT instead of HiGHS.
- **Unknowns.** K orders as 45 tournament literals each, with transitivity clauses. The triple features are AND literals. The 119 visible equations Rint (12 Σ_k φ(w_k) − 12 K φ̄) = 0 are integer linear constraints, divided by each row's gcd.
- **`lex` form.** Adds the Anisimov–Knuth lexicographic normal form of the commutation class: if b precedes a with a < b and the two pairs disjoint, some pair overlapping a lies between them. Each class then has exactly one order (checked: 542 880). c(w) depends only on the class, so this is WLOG, and it removes the about 6.7 orders per class from the search.
- **Symmetry breaking (WLOG).** Pair (0,1) comes first in order 1 (S₅ relabeling). Orders 2..K are sorted by their literal vector read as a binary number (a cycle is a multiset).
- **Checks.** Every solution is decoded to linear orders and checked against the integer features (`exact_c`, as `../l1i2/classes.py`).
- **Tried and dropped (scratch, not kept).** An edge-only model with 30 literals per order needs c written as a low-degree polynomial in the overlap-edge orientations. Polynomials with products of up to two edges sharing a pair, plus triangle products, do not fit c exactly over the 542 880 classes. The triple features with a non-overlapping comparison are not local in the edges.

## Files

| file | what |
|---|---|
| `cpsat.py` | model, `count`, `solve K [--form lex\|tour] [--fix r]`, `control nfix` |
| `results.jsonl` | every run in the figure (status, time, conflicts) |
| `plot.py` | draws `l1i3.png/.pdf` from `results.jsonl` |

- Needs `ortools` on `PYTHONPATH` (pip, not in the environment used for the other folders).
- `--fix` and `control` read `../l1i2/classes.npz`, from `PYTHONPATH=analysis/l1i python3 analysis/l1i2/classes.py`; about 230 MB, not committed.
- All runs used 1 thread and at most 0.5 GB.

## What would settle K = 9

- **More time on the global `lex` model with a multi-worker portfolio.** The K = 6 → 9 extrapolation suggests weeks on one worker; 16–32 workers might bring it to days, with no guarantee.
- **A per-orbit split** (4524 solves, order 1 fixed) with a stronger per-orbit bound. The plain fixed-order K = 9 solve gave no verdict in 16 min, so this needs a better cut first (the l1i2 region relaxation does not filter K = 9).
