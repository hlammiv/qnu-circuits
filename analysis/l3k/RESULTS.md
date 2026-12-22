# L3k: how robust are the FT (A)-vs-(B) crossings to the Trotter constant K?

![l3k](l3k.png)

**Figure.** Phase-fixed K = err(t = 6) / δt², max over states, as in l3e6 / l3e7 / l3e3. FT totals as in `analysis/l3cd` (Clifford+D measured, ε = 1e-3, n = ⌈6 √(K/ε)⌉).
- **(a) 11 modes.** Dots: earlier measurements. Open diamond: the new (A) N = 8 point. Solid: l3cd's extrapolation, max(K_last, b·N cover). Dashed: least-squares a + bN over the measured N = 5–9. The new (B) points at N = 10, 11 (K_pf ≤ 0.10) are off the bottom of the plot; see the table.
- **(b) 20 / 28 modes.** Measured K over the scaling guess K_g(4)·K11(N)/K11(4). Filled: earlier. Open: l3k. Grey band: l3cd's 1.1 margin.
- **(c) Crossing N against a factor f on every modelled (A) K.** f is equivalent to 1/f on (B). Red markers: the 28-mode crossing at f = 1 under the other extrapolation laws, before the l3k points.

## Answer

- **11 modes, N = 6: holds.**
  - At N = 6 both K are measured, not extrapolated, so the crossing is 6 for any factor 0.25–4 on the modelled K.
  - The measured K_A/K_B at N = 6 could be 15% too low (f* = 1.15) before it moves.
- **20 modes, N = 6: holds, with about a 10% margin.**
  - f* = 1.10 at N = 6: it moves to 7 if the modelled K_A/K_B is ≥ 10% too low, and to 5 if it is ≥ 1.5× too high.
  - The direct N = 5 measurements put the true K_A/K_B at 0.90 of the model: (A) 0.84, (B) 0.93 of model. That is the safe side.
  - Changing the scaling margin to 1.0 or 1.25 leaves it at 6.
- **28 modes, N ≈ 29: a model number, not robust.**
  - At N = 29, f* = 1.00. The crossing is 22 / 29 / 40 for a factor 0.5 / 1 / 2 on K_A/K_B, and 16 / 56 for 0.25 / 4.
  - It needs K_A and K_B to grow alike from N = 4 to N ≈ 29. That growth is taken from 11-mode data, which stop at N = 11.
  - With extrapolations that agree with the data, it lands at about 30:
    - both flat: 30;
    - least-squares fit of both, including the new (A) N = 8 point: 30.
  - If only (B) stays flat while (A) grows, it moves to 67–126.
  - Suggested wording: **"N ≈ 30 (about 20–70 depending on the K extrapolation)"**.

## Measured K against the model

"Model" is what l3cd would use without that point.
- 11 modes: that point and every larger N are withheld. The l3e6 fits come from N = 5–7, so N ≥ 8 is out of sample.
- 20 / 28 modes: the scaling guess × 1.1.

| case | N | states | K_pf (raw) | l3cd model | meas / model | source |
|---|---|---|---|---|---|---|
| (A) 11 | 6 / 7 | 46 / 22 guided | 3.04 / 3.36 | 3.40 / 3.97 | 0.90 / 0.85 | l3e7 |
| (A) 11 | **8** | 12 of 165 (6 orbits by predictor, both mirror images) | **2.91** (5.72) | 4.53 | **0.64** | new |
| (B) 11 | 7 / 8 / 9 | LO, all states | 5.92 / 6.02 / 6.20 | 8.04 / 9.18 / 10.33 | 0.74 / 0.66 / 0.60 | l3e3 |
| (B) 11 | **10 / 11** | LO, all 7 / 1 | **0.10 / 0.087** (34.0 / 36.1) | 11.5 / 12.6 | — | new; grid (nearly) filled |
| (A) 20 | 3 | 143 guided | 9.05 | 10.72 | 0.84 | l3e7 |
| (A) 20 | **5** | 2 (both images of the N = 4 maximiser + (3, ±2)) | **11.84** (16.56) | 14.13 | **0.84** | new |
| (B) 20 | 3 / 5 | all / 50 orbits | 4.98 / 20.27 | 7.73 / 21.71 | 0.64 / 0.93 | l3e7 |
| (A) 28 | **3** | 84 guided (14 orbits by varV, Λ_A, F_A, Λ, F, every image) | **883** (944) | 1141 | **0.77** | new |
| (B) 28 | **3** | **all 444 orbits** | **36.5** (41.1) | 34.1 | **1.08** | new |
| (B) 28 | **5** | 8 orbits (top 4 by F, top 4 by Λ) | **108** (130) | 95.8 | **1.13** | new |

- **(B) on 11 modes is flat:** about 6 from N = 4 to 9. The l3cd cover law 1.148 N overestimates it out of sample by 1.5× at N = 8 and 1.7× at N = 9.
- **(A) on 11 modes grows slowly.** The new N = 8 maximum (2.91, 12 of 165 states) sits below N = 7. The cover law 0.566 N is high by about 1.5× at N = 8.
- **N = 10, 11 on 11 modes are not dilute.** One hole or none in the 11 modes. Phase-fixed K is about 0.1 there, while raw K is 18–36. They are reported, but not used in any model or law.
- **Scaling guess on 20 / 28 modes:** good to about ±30%.
  - (A) is always below the guess × 1.1: 0.77–0.84.
  - (B) scatters on both sides: 0.64–1.13.
  - On 28 modes, the measured K_A/K_B at N = 3 is 0.72 of the guess, which favours (A). At N = 5 only (B) is measured, at 1.13 of model, which also favours (A).
- **Predictors work on 28 modes.** For (B) 28 N = 3, Λ and F both rank the exhaustive maximum first (Spearman 0.90 / 0.89). They were then used to pick the N = 5 states.

## δt convergence of the new maxima

| case | state | δt → K_pf (raw) |
|---|---|---|
| (A) 28 N = 3 | (−2,−2),(2,1),(2,2) | 0.0125 → 875.2 (933.9); 0.00625 → 882.7 (944.0): +0.9% |
| (B) 28 N = 3 | (−2,−1),(−1,0),(2,1) | 0.05 / 0.025 / 0.0125 → 36.71 / 36.55 / 36.50 |
| (B) 28 N = 5 | (−2,−2),(−2,−1),(−1,0),(1,0),(2,1) | 0.025 → 108.09 (130.08); 0.0125 → 107.71 (129.74): −0.35% |
| (B) 28 N = 5 | runner-up (−3,0),(−1,−2),(0,−1),(0,1),(1,2) | 0.025 → 99.37; 0.0125 → 99.02 |
| (A) 20 N = 5 | (1,±3),(2,±3),(3,−2) | 0.2 → 11.24 (15.99); 0.1 → 11.01 (16.33): −2% |
| (A) 11 N = 8 | — | δt = 0.2 only. At N = 4–7 on 11 modes, 0.2 and 0.1 agree to about 1% (l3e7). |
| (B) 11 LO N = 10, 11 | — | Leading order: δt-independent. At N = 11, δt = 0.4 and 0.2 agree to 1e-6. |

- The (A) 28 N = 3 value is at δt = 0.00625, as l3e7 required for (A) 28 N = 4.
- `sens.py` uses the max over every δt run, as l3e6 "used" does.

## Sensitivity of the crossings (`sens.py`)

**Validation.** `sens.py` imports l3cd's pricing. It reproduces every (A) / (B) 11 / 20 / 28 FT total in `l3cd.json` to 1.4e-14, and l3cd's crossings.

**f\*** is the factor on K_A/K_B at which (A) and (B) cost the same. Above 1, (A) is cheaper at the model by that margin.

| modes | f* at N = 5 | N = 6 | N = 8 | N = 12 | N = 24 | N = 29 | N = 40 |
|---|---|---|---|---|---|---|---|
| 11 | 0.66 | 1.15 | 1.82 | 8.4 | 39 | 61 | 128 |
| 20 | 0.65 | 1.10 | 1.68 | 7.4 | 35 | 54 | 110 |
| 28 | 0.013 | 0.022 | 0.033 | 0.14 | 0.66 | 1.00 | 2.0 |

**Crossing N against f** (factor on every modelled (A) K):

| f | 0.25 | 0.5 | 0.67 | 0.8 | 1 | 1.25 | 1.5 | 2 | 4 |
|---|---|---|---|---|---|---|---|---|---|
| 11 modes | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 |
| 20 modes | 5 | 5 | 6 | 6 | 6 | 7 | 7 | 9 | 10 |
| 28 modes | 16 | 22 | 25 | 27 | 29 | 33 | 35 | 40 | 56 |

**Crossing under other extrapolation laws.** First N with (A) below (B), on integer N. On 11 and 20 modes it is 6 in every row.

| K extrapolation beyond the measured N | K_A, K_B at N = 29 (11 modes) | 28 modes |
|---|---|---|
| l3cd: (A) max(K7, 0.566 N), (B) max(K9, 1.148 N), margin 1.1 | 16.4, 33.3 | **29** |
| (A) affine 1.51 + 0.265 N | 9.2, 33.3 | 23 |
| both flat (max measured) | 3.4, 6.7 | 30 |
| least squares a + bN, N = 5–9, earlier points only | 9.2, 8.6 | 47 |
| the same with the l3k points (the (A) N = 8 dip flattens (A)) | 4.2, 8.6 | 30 |
| (A) affine, (B) flat | 9.2, 6.7 | 67 |
| (A) l3cd, (B) least squares | 16.4, 8.6 | 68 |
| (A) l3cd, (B) flat | 16.4, 6.7 | 126 |
| margin 1.0 / 1.25 | — | 29 / 29 |

- The 28-mode crossing is set by the growth of K_A relative to K_B.
- It is near 30 when both grow alike, whether both linear (l3cd) or both flat (the data).
- The l3cd law overestimates the growth of both treatments by similar factors. The errors largely cancel, which is why the model value 29 and the data-fit value 30 agree.

## What was not measured, and why

- **(B) on 20 modes at N = 6** is not feasible. The product space is up to 7.2e8 states per sector, about 11.5 GB per complex vector.
- **(A) on 20 modes at N = 6** is too slow: about 4 h per state already at N = 5.
- **Larger N on 28 modes:** (A) at N = 4 took 20 h per state (l3e7), and the (B) product space at N = 6 is 3.6e9.
- **So the 20-mode N = 6 point stays modelled.** It is bracketed by N = 4 and N = 5 measurements on both sides.

## Files

**Scripts and outputs:**
- `l3k.py`: runner. It imports l3e7 → l3e6 (`surv`, `seq`, `pred`) and l3e3 (`lo`) unchanged; only the output directories `parts/` and `states/` are new.
- `sens.py` (seconds) → `sens.json`, `sens.out`:
  - imports l3cd's pricing and validates against `l3cd.json`;
  - adds the K model with alternative laws, the measured-vs-model table, f*, crossing against f, and the scenarios.
- `plot.py` → `l3k.png`, `l3k.pdf` (from `sens.json`).

**Data:**
- `parts/`: one JSON line per state run.
  - `surv_<A|B>_<grid>_N<N>_dt<dt>.jsonl`: l3e6 format.
  - `lo_B_11_N<N>.jsonl`: l3e3 format.
- `states/`: the state lists run, and predictor tables from `l3k.py pred`. `pred_28_N5.jsonl` is git-ignored; regenerate it with `python3 analysis/l3k/l3k.py pred 28 5`.

**Run scripts** (from the `qnu-circuits` root; set `PYTHON` to choose the interpreter):

| script | what it runs |
|---|---|
| `run_a11n8.sh` | (A) 11 N = 8 |
| `run_a20n5.sh`, `run_a20n5b.sh` | (A) 20 N = 5 |
| `run_a28n3.sh`, `run_a28n3p.sh` | (A) 28 N = 3 |
| `run_b28n3p.sh`, `run_b28n3c.sh` | (B) 28 N = 3 survey and δt check |
| `run_b28n5.sh` | (B) 28 N = 5 |
| `run_lo.sh`, `run_lo10.sh` | (B) 11 LO at N = 11 and 10 |

**Run times** (one thread unless noted):

| run | time |
|---|---|
| (A) 11 N = 8 | about 4–5 h per state |
| (A) 20 N = 5 | 3.8 h per state at δt 0.2, 7.6 h at δt 0.1 |
| (A) 28 N = 3 | 12 min per state |
| (B) 28 N = 3 | 38 min setup, then 1 s per state |
| (B) 28 N = 5 | 6 threads, 17–30 min per state |
| (B) 11 LO N = 11 | 2 threads, 11 h |
| (B) 11 LO N = 10 | 6 threads, 20–35 min per state |
