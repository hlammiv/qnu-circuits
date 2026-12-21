# L3f: the qutrit phase-gradient rotation synthesis, built

![l3f](l3f.png)

*T per L3 rotation unit vs precision δ (operator-norm distance per rotation, modulo global phase). Gray: the three L3 models (LB, the assumed PG, MP). Color: the built construction, priced per L3 unit (single = 1 unit, general diagonal = 2, non-diagonal = 2). Dots: circuits built and simulated exactly (b = 2–7). Steps are the ceiling in b.*

Scripts (from the `qnu-circuits` root):
- `l3f.py` (sections `build model totals`, about 1 min): builds, verifies and counts; writes `l3f.json` and prints `l3f.out`.
- `plot.py`: draws `l3f.png/.pdf`.
- Code: `qnu/phasegrad.py` (new; nothing else in `qnu/` changed). Tests: `tests/test_phasegrad.py` (20 tests, about 3 s).

## Construction

- **Gradient state.** |Φ_b⟩ = 3^{−b/2} Σ_k ω_N^{−k} |k⟩ with N = 3^b, k balanced ternary (repo encoding). Adding a into it gives ω_N^{a} |Φ_b⟩, so the phase 2πa/N is kicked back.
  - It is a product state: F|0⟩ and then one diagonal per trit.
  - Top trit: Clifford, and never stored (next bullet). Trit b−2: one exact T. Trits 0…b−3: b−2 special-form rotations diag(1, e^{−it}, e^{it}), paid **once per run**.
  - If the prepared Φ has error e, the whole run has error ≤ |e| however often Φ is used.
- **Virtual top trit.** The adder never reads the top trit of Φ, and that trit is an X eigenstate. So every addition into it becomes a phase:
  - the top-digit SUM becomes a Clifford phase;
  - each of the two carries into it becomes a 3-T cubic phase (`ftmbu.phase2`) instead of a 9-T shift.

  This saves 12 T and one qutrit.
- **One diagonal rotation** diag(e^{iφ_0}, e^{iφ_1}, e^{iφ_2}) on target x:
  1. Quantize: a_x = round(Nφ_x/2π + μ). μ puts the rounding cut in the largest gap, which uses the global-phase freedom. `keep_global=True` keeps the global phase instead (error π/N per entry).
  2. Compute s = x² into a clean ancilla: C′(X), 3 T. Every balanced digit of a(x), as a level, is α + βx + γx² over F₃. So **loading a(x) into a b-trit register r costs only SUMs from x and s, plus X powers (Clifford)**. If every γ is 0 (e.g. the special form), s is skipped.
  3. Add r into Φ with the repo's balanced ripple adder (half cells). Each carry shift is `ftmbu.shift2` (9 T with MBU of its product ancilla), and the carries are cleared by Fourier measurement (MBU; deferred form in the simulations). The top trit is virtual (above).
  4. Unload r (Clifford). Clear s by MBU: the correction ω^{−m x²} is Clifford, so this costs 0 T.
  - **Constant-adder simplification:** if an addend digit is identically 0, its half-carry and SUM steps are dropped. This saves 12 T per such digit; it is common for single-level phases.
- **Non-diagonal gates.** U = D₀ F D₁ F D₂ F D₃ F D₄, with F the qutrit Fourier gate (Clifford), so **5 general PG rotations**. The phases come from a numerical Levenberg–Marquardt solve (`df_decompose`).
  - 4 diagonals (8 = dim SU(3) parameters) suffice for only 32/40 Haar-random U.
  - 5 suffice for 40/40 here and 100/100 in a separate run.
  - D(FD)^k with F, FS or FT separators and k ≤ 3 is not universal.
  - Built and simulated end to end at b = 3 (`test_nondiag_five_rotations`).
- **Width.** x + s + r (b) + Φ (b−1) + carries (b−2) + 1 product ancilla = 3b + 1 qutrits counting the target. Everything except Φ is clean after each rotation and is reused.

## Verification (exact sparse simulation, `l3f.out`, tests)

- **General diagonals** at b = 2–7, MBU and unitary, random angles. On |x⟩|0…⟩|Φ_b⟩ for x = 0, 1, 2:
  - the output is e^{2πi a_x/N}|x⟩|0…⟩|Φ_b⟩, max error 2.6e-15;
  - Φ is unchanged and every ancilla is clean;
  - the global phase is included, not fitted.
- **Single-level phases** at b = 3–5 and the zero-digit case are checked the same way. With `keep_global` each entry is within π/N.
- **Precision.** The measured δ never exceeds the bound δ ≤ 2 sin(π/3N) (general) or 2 sin(π/4N) (single). Worst observed δ/bound: 0.87 (general), 0.997 (single).
- **End to end.** Prep, then rotation, then prep† on |x, 0…⟩ gives the phase only (b = 3).
- **T counts.** Counted on `ftmbu.realize` for both measurement outcomes (equal), b = 2–8. They equal the formulas below exactly.

## Exact T count and c(δ)

| b | 2 | 3 | 4 | 5 | 6 | 7 | 8 | b ≥ 3 |
|---|---|---|---|---|---|---|---|---|
| T, MBU | 6 | 21 | 45 | 69 | 93 | 117 | 141 | **24b − 51** |
| T-depth, MBU | 6 | 19 | 40 | 61 | 82 | 103 | 124 | 21b − 44 |
| T, unitary (no MBU) | 12 | 42 | 90 | 138 | 186 | 234 | 282 | 48b − 102 |
| single-level, mean over 40 angles (MBU) | – | 14 | 35 | 56 | 74 | 97 | 118 | ≈ 20.3b − 46 |
| δ bound, general | 0.23 | 0.078 | 0.026 | 8.6e-3 | 2.9e-3 | 9.6e-4 | 3.2e-4 | 2π/3^{b+1} |

- **Per rotation:** T_gen(δ) = 24⌈log₃(2π/3δ)⌉ − 51 ≈ 24 log₃(1/δ) − 35 (+ ≤ 24 from the ceiling). For single-level phases use log₃(π/2δ) in place of log₃(2π/3δ).
- **Adder lineage (forward adder, n trits):**
  - C1 exact (`ours_ripple_adder_exact_ft`): 72n − 144. This is L3's PG.
  - `ftmbu` exact carries: 48n − 96.
  - plus MBU: 24n − 42.
  - plus virtual top trit: 24b − 54.
  - L3's PG formula therefore over-prices the adder by 3×.
- **At δ = 1e-10** (b = 22):
  - built PG: **477 T per general rotation**, i.e. 238.5 per unit; 477 per single-level rotation (worst case; ≈ 400 on average); 5 × 477 = 2385 per non-diagonal gate.
  - L3 per unit: PG 1368, LB 103, MP 13078.
  - Per unit, the built construction is 5.7× (general), 2.9× (single) and 1.15× (non-diagonal) below L3's PG.
- **One-time Φ_b:** b − 2 special-form rotations (20 at b = 22), plus 1 T. Even priced at MP this is ≈ 2–3e5 T per run, < 1% of every total below (included in the totals).

## L3 totals re-evaluated (`l3f.json` `totals`; T-equivalents to t = 6)

The L3 inputs are read from `analysis/l3/l3.json`: per-step census, step counts and antisymmetrizer T. They reproduce L3's PG totals exactly (rel. dev. 0). New models:
- **PGb/unit:** a drop-in for L3's c(δ). Each L3 unit is priced as one built general rotation.
- **PGb/kind5:** per kind. Single → T_single(δ), general → T_gen(δ), non-diagonal → 5 T_gen(δ). Here δ = ε / (total rotations), as in L3. **This is the honest model.**
- **PGb/kind4:** non-diagonal → 4 rotations (≈ 80% of generic U).
- (A) 20 has no kind split in L3; the split of its measured N = 3 step is used.

N = 4, ε = 1e-3:

> **Superseded:** historical pricing; current totals are in `analysis/l3cd`. The (A) 20 row uses L3's formula with the N = 3 gate-kind split (exact per-kind law in l3cd).

| case | LB | PG (L3) | PGb/unit | **PGb/kind5** | PGb/kind4 | MP | kind5 / L3-PG |
|---|---|---|---|---|---|---|---|
| (A) 11 | 5.5e8 | 6.9e9 | 2.3e9 | **5.3e9** | 4.3e9 | 6.3e10 | 0.77 |
| (A) 20 | 2.3e9 | 2.8e10 | 1.0e10 | **2.5e10** | 1.9e10 | 2.6e11 | 0.86 |
| (B) 11 walk | 2.9e7 | 3.8e8 | 1.3e8 | **1.26e8** | 1.1e8 | 3.6e9 | 0.34 |
| (B) 11 flagsq | 2.9e7 | 3.7e8 | 1.3e8 | **1.27e8** | 1.1e8 | 3.6e9 | 0.34 |
| (B) 20 | 1.3e8 | 1.7e9 | 5.8e8 | **4.3e8** | 4.0e8 | 1.6e10 | 0.25 |
| (B) 28 | 1.8e8 | 2.4e9 | 8.3e8 | **5.8e8** | 5.4e8 | 2.2e10 | 0.24 |

N = 16, ε = 1e-3, PGb/kind5 (L3 PG in parentheses): (A) 11 2.7e10 (4.0e10); (B) 11 4.6e9 (1.4e10); (B) 20 1.2e10 (4.4e10).

## Findings

- **The PG model is now a construction.** It is exact Clifford+T, verified to b = 7 and counted to b = 8, at **24b − 51 T** per diagonal rotation (MBU) against the assumed 72b − 144.
- **c(δ) corrected:** a diagonal rotation costs ≈ 24 log₃(1/δ) − 35 T, which is 477 T at δ = 1e-10.
- **The "unit" accounting of L3 is wrong in both directions under PG:**
  - A general diagonal costs the same as a single-level phase: one addition, since the load is Clifford. L3 counts it as 2 units.
  - A non-diagonal gate needs 5 diagonals (4 for most U). L3 counts it as 2 units.
- **(B) gets 3–4× cheaper; (A) only 1.2–1.3×.** (A)'s rotations are dominated by non-diagonal gates (9464 of 12400 gates per step at N = 4, the fixed frames V of W and U_g). Under PGb/kind5 these are 94% of (A)'s rotations.
- **(B) beats (A) by 42× instead of 18×** (N = 4, ε = 1e-3, PGb/kind5; 38× with kind4). Under the L3 per-unit models the ratio was 17–19×, and PGb/unit gives 17×. The FT ranking (B) > (A) is unchanged; the gap widens.
- **The LB–MP band still brackets everything.** The built PG sits 2–5× above LB per unit for diagonals, and 11–55× below MP.

## Open items

- **Non-diagonal gates dominate (A).** Possible fixes, none built:
  - merge D₀ / D₄ of the D F D … form into neighbouring diagonals, which saves up to 2 of 5;
  - rewrite the fixed frames (V of W, U_g) in a diagonal-friendly basis;
  - use a proof, or a better Clifford separator, for 4 diagonals.
- **5 diagonals is numerical evidence** (140/140 Haar U), not a proof.
- **Cheaper adders.** A clean-target product shift (now 2 C′(X) = 6 T), sharing the s ancilla across rotations, and a Horner-type adder (the c1a referee's 48n − 96 without MBU) are not tried.
- **Width (3b + 1 at b ≈ 20–25: about 60–75 qutrits) is not in L3's qutrit counts.** Loading a(x) without r, as on-the-fly linear forms of (x, s) during the adder, would save b qutrits; this is not built.
- **Parallel rotations need one adder workspace each.** Φ itself can be shared, since addition into it commutes.
- **T-depth ≈ 21b per rotation**, serial. L3's T-depth column does not include synthesis.
