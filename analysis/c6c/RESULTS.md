# C6c: cheaper basis change W for the collective (A) step

![c6c](c6c.png)

Code:
- `qnu/twirl_opt.py`: `fuse_sums`, `flag_controls`, `build_W_opt`, `search_W`.
- Optional hooks:
  - `qnu/twirl.py`: `synth_isometry(keep=, max_ctrls=)`, plus pruned flag controls read from `WData.info`;
  - `qnu/assembly.py`: `build_assembly(fuse=)`.
- The defaults of C6 and M1 are unchanged.
- Tests: `tests/test_twirl_opt.py`.

Scripts:
- `search.py`: searches seeds × special-code pairs and writes `search_<grid>_<mode>.json`.
- `costs.py`: writes `costs.json` / `.csv`.
  - A: one twirl point per register.
  - B: the assembled (A) step on 11 modes, N = 2–4. These rows are labelled `[B]` in `costs_B.out`; that is the script's section name, not treatment (B).
  - C: point cost against N.
- `junction.py`: merged junctions, `junction.json` / `.out`.
- `verify.py`: gate-level checks, `verify.json`.
- `plot.py`: draws `c6c.png/.pdf`.

## What changed in W

Three exact changes, applied in sequence in Fig. (a)/(b):

1. **SUM fusion.** Consecutive Givens steps on the same pivot end and start with SUM ladders on the same control. These commute and collapse to one gate per target. The pass also merges SUM^a SUM^b across commuting gates.
2. **Pruned flags.** The flag test needs only the non-pivot trits that separate the special codes from the codes physical states occupy. That is 2 of 3 trits on 11 modes, which drops zero-test nodes.
3. **New W.** W = Y P, with P built by a ladder-aware Givens elimination: each step is costed after fusion, and the seed and special-code pair are searched. On 28 modes, the axis modes are their own mirror, and this design handles them directly.

## Results

**One twirl point, per register** (SUM / T):

| grid | mode | C6 | + fusion | + pruned flags | C6c |
|---|---|---|---|---|---|
| 11 | NT | 170 / 24 | 152 / 24 | 140 / 12 | **116 / 12** |
| 11 | FT | 378 / 318 | 356 / 318 | 344 / 306 | **282 / 234** |
| 28 | NT | 820 / 120 | 810 / 120 | 810 / 120 | **404 / 48** |
| 28 | FT | 1734 / 1518 | 1682 / 1518 | 1682 / 1518 | **786 / 702** |
| 35 | NT | 552 / 48 | 538 / 48 | 514 / 24 | **458 / 48** |
| 35 | FT | 1290 / 1158 | 1266 / 1158 | 1242 / 1134 | **1034 / 960** |

Point cost fits a·N + b·C(N,2) exactly at N = 2–4, with b = 9 SUM and 0 T. The per-register a is the C6c column above to within 2 SUM.

**Assembled (A) step on 11 modes, order 2, kg** (Fig. (c)):

| N | NT SUM, C6 → C6c | FT T, C6 → C6c |
|---|---|---|
| 2 | 19227 → 13507 | 34980 → 25740 |
| 3 | 29592 → 21012 | 52470 → 38610 |
| 4 | 40458 → 29018 | 69960 → 51480 |

**Merged junction** (Fig. (d), 11 modes, NT). Consecutive points meet at W† T₁† W.
- The literal junction is dense on the occupied codes and costs 4914 SUM.
- A junction that only fixes the two rows it must fix costs 205–293 SUM.
- Both are more than the 116 SUM of the two cheaper W's it would replace. **Not adopted.**

## Verification (`verify.json`)

- **W columns:** gate level, 11 / 28 / 35 modes, NT and FT. Error ≤ 1.7e-14, ancillas clean.
- **One twirl point** against the exact group exponentials, global phase included:
  - 11 modes, N = 2, all 1089 inputs: error ≤ 6.5e-14, leak 0 (NT and FT).
  - 11 modes, N = 3, all 1331 momentum triples: error 4.9e-15 (NT) and 9.7e-14 (FT), leak 0.
  - 28 modes, N = 2, all 784 inputs: error 1.8e-14 (NT) and 1.9e-13 (FT), leak 0.
  - 35 modes, N = 2, all 1225 inputs: error 1.9e-14 (NT) and 2.6e-13 (FT), leak 0.
- **Whole assembled circuit, 4-mode grid, N = 3**, orders 1 and 2, NT and FT, against the classical collective product: error ≤ 3e-13, leak 0.
- **M1 circuit, 11 modes, N = 3, 24 qutrits**, with the C6c W and fusion. Orders 1 and 2, three initial states: error ≤ 3.9e-12, register leak 0, output antisymmetric.

## Findings

- **The (A) step is 1.4× cheaper on 11 modes** (SUM and T), and **2× cheaper per point on 28 modes**. 35 modes gains 17–20%.
- **Most of the gain is the new W.** Fusion and pruning together give 9–18% on 11 modes, and about nothing on 28 modes.
- **The step is still leak-free.** The changes are exact on the physical space.
- **Merging the junction does not pay.**
- **Against (B):** the leak-free (A) step at N = 3 is 21012 SUM, about 7.6× the (B) step at ΔE_tol = 0.3 (2779 SUM, C5w).
