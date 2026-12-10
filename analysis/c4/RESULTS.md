# C4: rank-one block table of the pair interaction

Input for C5 (state preparation `W`), C3b.2 (multiplexed flavor gate) and C7b (the (B) circuit). Reproduce from the `qnu-circuits` root (about 10 s):

```
bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 900 python3 analysis/c4/block_table.py --check --plot'
```

![C4 blocks](c4_blocks.png)

*Top: cumulative number of non-null blocks with size ≤ k. Bottom: distinct λ per treatment, with marker area ∝ multiplicity and the number of distinct values at the right.*

## Files
- `block_table.py`: the table, the summaries, the checks (`--check`) and the figure (`--plot`).
- `blocks_{11,28,35}.csv`: one row per block, all treatments. The columns are:
  - `Z`, `cls` (−1 for (A));
  - `k`, `lam`, `null`;
  - `support` (nonzero amplitudes of f̂) and `n_unordered` = support/2;
  - `real` (real up to a global phase);
  - `n_phases`: distinct amplitude phases mod π after removing the global phase. A value of 1 means real;
  - `E_min`/`E_max`;
  - `orbit` (the block's grid-symmetry representative);
  - `z1_ref` and `z1_ref_inblock`;
  - `z1_values` and `z1_codes`. The codes are the qutrit levels on the 2n z1 trits: zx LSB→MSB, then zy.
- `amplitudes_{11,28,35}.csv`: one row per (block, z1). It holds z1, z2, E, Re/Im/|f̂| and the register code. This is the input for the C5 state preparation.
- `summary.csv`: one row per grid × treatment, with every count below plus the histograms.

Treatments are (A) bare, one term per Z, and (B) with gap-based classes at ΔE_tol = 0, 0.3 and 1. The class census as a function of ΔE_tol is in `analysis/c7a` and is not repeated here.

## Checks (all pass)
- **Rank one.** On every block (187 / 852 / 1188 on the 11 / 28 / 35-mode grids), the bare G restricted to the block equals λ f̂f̂† to 1e-12, and its second singular value is below 1e-10.
- **Reproduces H_nunu.** `tests/test_c4_table.py` checks that Σ_B λ_B |f̂_B⟩⟨f̂_B| ⊗ Π_sym built from the table equals `H_nunu(dE_tol)/(2μ)` on the 11-mode grid, to 1e-12, for all four treatments.
- **Partition.** In every treatment the blocks partition the M² ordered pairs (Σk = 121 / 784 / 1225). f̂ is odd under z1↔z2.
- **Symmetry.** Each grid symmetry (y-reflection on the flux grids, all of D4 on the 28-mode grid) maps every block to a block with the same λ and the same |f̂| on the mapped z1.
- **Matches c7a.** The block counts agree: 33 Z blocks with 6 null on 11 modes, as the notes' appendix says, and 105/12 and 121/8 on 28/35. The (Z, class) counts and the distinct-λ counts are identical to `analysis/c7a`.
- **Stable λ counts.** The distinct-λ count is the same for absolute fusion at 1e-11, 1e-9 and 1e-7 and for relative grouping at 1e-8 and 1e-6.

## Summary table

"#λ" is the number of distinct non-null λ; it is also the number of phases 2μλt that C3b.2 multiplexes. "orbits" is the number of distinct f̂ up to grid symmetry. "|f̂| sets" is the number of distinct sorted |f̂| profiles, i.e. distinct sets of rotation angles up to ordering.

| grid | treatment | blocks | non-null | max k | mean k (nn) | #λ | max λ mult | real f̂ | orbits | \|f̂\| sets | Σ support | W angles (naive / antisym) | layers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11 | A    | 33  | 27  | 10 | 4.2  | 13  | 6  | 16  | 15  | 11 | 100  | 73 / 23   | 8  |
| 11 | B 0  | 63  | 48  | 4  | 2.1  | 12  | 12 | 46  | 27  | 2  | 100  | 52 / 2    | 4  |
| 11 | B 0.3| 53  | 40  | 4  | 2.6  | 15  | 6  | 30  | 23  | 5  | 100  | 60 / 10   | 4  |
| 11 | B 1  | 38  | 32  | 8  | 3.6  | 15  | 6  | 22  | 19  | 10 | 100  | 68 / 18   | 8  |
| 28 | A    | 105 | 93  | 28 | 8.3  | 16  | 8  | 32  | 16  | 14 | 724  | 631 / 269 | 28 |
| 28 | B 0  | 342 | 302 | 8  | 2.4  | 23  | 60 | 244 | 56  | 3  | 724  | 422 / 60  | 8  |
| 28 | B 0.3| 270 | 234 | 8  | 3.1  | 28  | 36 | 128 | 46  | 12 | 724  | 490 / 128 | 8  |
| 28 | B 1  | 135 | 123 | 20 | 6.2  | 21  | 12 | 52  | 24  | 16 | 724  | 601 / 239 | 20 |
| 35 | A    | 121 | 113 | 32 | 10.8 | 55  | 4  | 22  | 60  | 49 | 1150 | 1037 / 462| 30 |
| 35 | B 0  | 589 | 542 | 5  | 2.1  | 99  | 38 | 509 | 289 | 2  | 1150 | 608 / 33  | 4  |
| 35 | B 0.3| 314 | 299 | 16 | 4.0  | 125 | 12 | 150 | 163 | 71 | 1150 | 851 / 276 | 16 |
| 35 | B 1  | 164 | 156 | 30 | 7.8  | 83  | 4  | 47  | 89  | 58 | 1150 | 994 / 419 | 30 |

Register sizes: z1 takes 2n trits, with n = 2 / 2 / 3 on the 11 / 28 / 35-mode grids. Z takes 3 trits per component on every grid (33 / 105 / 121 values).

## Reference value for W (proposal)
- **Take z1_ref = (0,0) for every block. This is the all-|0⟩ code on the 2n z1 trits.**
  - It is out of the grid (zero mode excluded); the test checks that no mode on the three grids has this code.
  - This is the notes' choice (App. `app:rank-one`). The block CSVs list it as `z1_ref`.
  - `qnu.evolution.U_pair_rank1` instead uses the first in-block pair, listed as `z1_ref_inblock`. Both give the same physical unitary.
- **What it buys:**
  - C3b needs one fixed control value (2n-trit all-zero, via C0a.2), and its phase D is multiplexed on Z alone.
  - With an in-block reference, the control value would depend on Z, so D would become a diagonal on (Z, z1).
  - (B) can use the same z1 = 0 for every class, because the class ancilla already separates the references |Z, c, 0⟩. C7b.4 needs no per-class reference value.
- **What it costs:** W acts on span{z1 ∈ B} ⊕ |0⟩, of dimension k+1.
  - Preparing f̂ from |0⟩ takes s two-level rotations, where s is the support: s−1 data-dependent angles plus one fixed transfer off |0⟩.
  - An in-block reference would save that one transfer per block (Σ = 27 / 93 / 113 non-null blocks in (A)).
- **Leakage:**
  - W† maps the in-block complement of f̂ to states orthogonal to |0⟩, which stay inside the block, so the controlled phase leaves them alone. The net leakage is exactly zero; `test_out_of_grid_reference_no_leakage` checks this for every block.
  - The only out-of-grid amplitude, on |Z, 0⟩, exists only between W† and W.
  - Any residual weight on z1 = 0 after W is therefore a flag for an error in W (a cheap leakage check).
- **Don't-cares:** for a given Z, only the k in-block z1 codes and |0⟩ have to be mapped correctly. The other 3^{2n} − k − 1 codes are unphysical, so C5 can use them freely for control pruning.

## Findings
- **f̂ is fixed for single-pair blocks.**
  - A block with support 2 holds one unordered pair, and its f̂ is (|z1,z2⟩ − |z2,z1⟩)/√2 up to a global phase. It is real, and its W has no data-dependent angle.
  - This covers 46 of 48 non-null blocks at ΔE_tol = 0 on 11 modes (509 of 542 on 35 modes), and 14 / 24 / 20 of the bare Z blocks.
  - The number of distinct |f̂| profiles is therefore tiny for the exact shell: 2 / 3 / 2.
- **Real f̂ means support 2.**
  - Almost every real f̂ is a single-pair block. The exceptions are a few blocks with Z on a symmetry axis of the grid: 2 / 8 / 2 in (A), e.g. Z=(2,0) and (4,0) on 11 modes, and the axes and diagonals with |Z_x|,|Z_y| ∈ {0,3,4} on 28 modes.
  - Larger blocks are complex, with up to 4 / 9 / 12 distinct phases (A) on 11 / 28 / 35 modes. W then needs complex Givens rotations, or real rotations plus a diagonal phase on z1 multiplexed on Z.
- **Antisymmetry halves the angles.** Since f̂(z2,z1) = −f̂(z1,z2), one can prepare u = s/2 amplitudes on unordered pairs (u−1 angles) and then apply one fixed antisymmetrizing step. This cuts the data-dependent angle count from Σ(s−1) to Σ(u−1), e.g. 73 → 23 on 11 modes (A) and 1037 → 462 on 35 modes (A).
- **λ is degenerate.**
  - (A) on 11 / 28 modes has only 13 / 16 distinct λ for 27 / 93 non-null blocks. On 28 modes every λ but one appears 4 or 8 times, which is the D4 symmetry.
  - The exact shell is even more degenerate on 28 / 35 modes: one λ is shared by 60 / 38 blocks.
  - On the flux grids the degeneracy goes beyond the y-reflection. On 11 modes (A), 13 λ cover 15 symmetry orbits, e.g. λ = 0.1026 occurs 6 times, in single-pair blocks with the same opening angle.
- **Σ support is the same in every treatment** (100 / 724 / 1150), because it counts the non-parallel ordered pairs. The (B) partition only redistributes the support into more, smaller blocks. The naive rotation count Σs is the same in every treatment; only the angle counts and the layer depth (max s) change.
- **35 modes is the hard case for C3b.2.** 55 to 125 distinct phases, compared with 12 to 16 on 11 modes.

## Cost estimates for downstream (estimates, not circuits)
- **W (C5), naive, per block.**
  - A chain of s two-level rotations on the 2n-trit z1 register, each fully controlled on Z (2 × 3 Z trits) and on the class for (B).
  - Total Σs = 100 / 724 / 1150 rotations, of which Σ(s−1) carry data-dependent angles (the "naive" column).
  - Each two-level rotation between codes that differ in several trits needs extra multi-controlled steps on top. This is not counted here.
- **W (C5), layered.** max s layers (8 / 28 / 30 in (A); 4 / 8 / 4 at the exact shell). Each layer is a rotation multiplexed over the non-null blocks (27 / 93 / 113 in (A)). The "antisym" column is the angle count if the z1↔z2 structure is exploited.
- **C3b.2.** One diagonal phase 2μλ_B t per distinct λ (the "#λ" column), multiplexed over the non-null blocks and controlled on z1 = 0. On 11 modes that is 12 to 15 phases in every treatment.

## Open issues
- The two-level-rotation estimate ignores the cost of addressing codes that differ in many trits. C5 should cost a Möttönen tree on the sparse support against Givens chains in a Gray-code order of the z1 codes.
- Whether the fixed antisymmetrizing step is cheap depends on how z1 and z2 = Z − z1 sit in the register, since swapping the pair means z1 → Z − z1 (an adder, C1). This needs C5 to decide.
- Phase fusion in C3b.2 counts distinct λ only. Fusing phases that are equal mod 2π at a given t (or zero) is not attempted.
