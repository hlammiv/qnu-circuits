# L3j: our rotations through the Clifford+D compiler

![l3j](l3j.png)

*Used in `analysis/l3cd`: the census ratios below (fewer R_Z, mostly one reflection per (A) non-diagonal) are applied at every N; per-gate costs stay on the fits (the compiler step model is 2-12% higher at the δ of the totals).*

*T per synthesized factor against the Frobenius error δ per factor.*
- *Lines: the fits used in L3cd (solid: R_Z with phase copies; dashed: reflections as found).*
- *Grey: the compiler's own step model for generic angles. Each angle goes to the lowest search level whose best error is ≤ δ; the 500 generic angles per level come from the compiler's data.*
- *Filled points: our gates compiled at δ = 1e-4 (paper protocol). Open points: the cheapest approximant with ε ≤ δ in the same pool. Black bars: means.*

## Files

- `census.py` (about 3 min) builds the FT steps and writes `angles.json`, which holds angles only.
- The compiler (Clifford+D, in preparation) and the driver that calls it are not in this repo; `l3j.json` holds the angles, δ, T counts, errors and timings they produced.
- `plot.py` draws the figure.

## Census (per Trotter step, dt = 0.1, merged as in L3)

| | (B) 11 N=3 | (B) 11 N=4 | (B) 20 N=4 | (A) 11 N=3 | (A) 11 N=4 |
|---|---|---|---|---|---|
| single / general / nondiag | 105/951/255 | 210/1868/510 | 304/8326/1120 | 1002/699/7098 | 2004/932/9464 |
| distinct gates (s/g/nd) | 24/225/13 | 24/225/13 | 36/949/31 | 6/21/29 | 6/21/29 |
| distinct R_Z angles (mod Clifford+D) | 254 | 254 | 1078 | 35 | 35 |
| general diagonals needing only 1 R_Z | 281 | 558 | 1294 | 654 | 872 |
| R_Z per step (model 2/diag) | 1821 (2112) | 3578 (4156) | 15846 (17260) | 2748 (3402) | 5000 (5872) |
| nondiag as 1 / 2 / 3 reflections | 65/170/20 | 130/340/40 | 170/740/210 | 6768/162/168 | 9024/216/224 |
| synthesized factors (model) | – | **4508** (5686) | **18126** (20620) | – | **15128** (34264) |

- **Many gates repeat.** The step is the same pair or point body repeated. The distinct set does not grow with N.
- **No angle is exactly Clifford+D.** About 5–17% of R_Z uses sit at rational angles 2πk/(9q) with q ≤ 12 (for example 2π/27). These still need synthesis.
- **One R_Z instead of two.** A diagonal is E·R_Z, with E a signed ζ₉ diagonal, whenever p_i + p_j − 2p_k ≡ 0 (mod π/9). The residual E costs at most a D₄ gadget and is included: 160 T per step for (B) 11 and 0 for (A) 11.
- **(A) non-diagonals are almost all one reflection.**
  - (A)'s non-diagonal gates are real two-level Givens rotations, possibly with signs. Each is Clifford × one Householder reflection, so 9024 of 9464 cost 1 reflection, not 3.
  - The test is exact: U C† must have spectrum μ(−1,1,1) for some single-qutrit Clifford C (1 reflection), or an eigenvalue e with e³ = det (2 reflections).
- **Rotation angles scale with dt.** The production dt (about 0.01–0.04) makes the 'rot' angles smaller. None comes close to δ, so the costs do not change.

## Compiled vs. fit, δ = 1e-4 (all 35 (A) angles, 40 of 254 (B) angles, all 16 one-reflection targets)

| target | level used | fit(δ) meas/unit | **compiled, paper protocol** meas/unit (sd; range) | cheapest in pool meas/unit |
|---|---|---|---|---|
| R_Z (A) | 8 (one at 6) | 57.8 / 87.7 | **74.4 / 114.5** (8.1; 60–92) | 57.5 / 74.1 |
| R_Z (B) | 8 (one at 6) | 57.8 / 87.7 | **72.8 / 110.3** (9.2; 58–94) | 57.4 / 74.5 |
| reflection (A) | 8 (two at 6) | 67.0 / 103.8 | **79.4 / 121.4** (10.6; 65–99) | 62.0 / 86.1 |
| reflection (B) | 6, 8 | 67.0 / 103.8 | 86 / 140 (n = 2) | 69 / 102 |

- **The fit is optimistic at a prescribed δ.**
  - The fit is a line through the achieved ε. The search moves in levels, and each level gains about 30× in ε, so a target δ lands on the next full level: about +28% at δ = 1e-4.
  - Against the compiler's generic angles, our angles behave the same: 74 and 73 vs. 73.4 from the step model.
- **Generic step model vs. fit (meas / unit):**

  | δ | step model | fit |
  |---|---|---|
  | 1e-6 | 91 / 138 | 85 / 128 |
  | 1e-8 | 116 / 176 | 111 / 169 |
  | 3e-9 | 132 / 201 | 118 / 180 |
  | 1e-10 | 150 / 227 | 138 / 210 |

  The excess is 5–28%, depending on where δ falls relative to the levels.
- **Choosing the cheapest acceptable approximant recovers the fit.**
  - Our run picks the cheapest of the first 100 candidates by error (pool capped at 1000) with ε ≤ δ, with phase copies. That lands back on the fit at 1e-4: 57.5 vs. 57.8.
  - This works only when δ is well above the level's best error. Here δ is about 16× the best error at level 8.
- **Reflections cost about 1.07× a phase-copied R_Z** (as found vs. paper protocol), which is the model's value. The 3-reflection count was the error for (A), not the per-reflection rate.

## Revised totals, N = 4 (T-equivalents to t = 6, max-state phase-fixed K, as in L3cd)

| case | ε | L3cd (meas) | new census + fit | **new census + compiler step model** (meas / unit) | ratio to L3cd |
|---|---|---|---|---|---|
| (B) 11 walk | 1e-3 | 3.86e8 | 3.02e8 | **3.08e8 / 4.69e8** | 0.80 |
| (B) 11 walk | 1e-2 | 1.04e8 | 8.11e7 | **8.30e7 / 1.26e8** | 0.80 |
| (B) 20 | 1e-3 | 2.73e9 | 2.39e9 | **2.54e9 / 3.85e9** | 0.93 |
| (B) 20 | 1e-2 | 7.45e8 | 6.49e8 | **7.09e8 / 1.08e9** | 0.95 |
| (A) 11 | 1e-3 | 1.49e9 | 6.43e8 | **7.20e8 / 1.08e9** | 0.48 |
| (A) 11 | 1e-2 | 4.11e8 | 1.76e8 | **2.01e8 / 3.03e8** | 0.49 |

- **(A)/(B) on 11 modes at ε = 1e-3 falls from 3.9× to 2.3×.**
- The step model prices R_Z and reflections at the paper protocol (best-error approximant, phase-copied), with reflections × 1.07.

## Caveats

- **Only δ = 1e-4 was compiled.**
  - The δ = 1e-6 (level 10) and 1e-8 (level 12) runs were stopped before finishing. No results for them are included.
  - At δ ≤ 1e-6 and in the totals, the per-factor costs come from the compiler's own 500-angle generic data per level (levels up to 16, ε ≥ 1.1e-11). They are not from our angles. At 1e-4 our angles match those data.
  - δ = 3e-9 and 1e-10 need levels 14 and 16. The compiler's logs show about 30 and about 60 thread-hours per angle there, which exceeds the 2 h per angle limit, so those δ were not attempted.
- **The cheapest-in-pool saving is not in the totals.** It is measured only at 1e-4, where δ is far above the level's best error. At the production δ, δ is close to the level boundary, so the saving is likely small.
- **No two-parameter diagonal target.** The compiler has no direct search for diag(e^{ia}, e^{ib}, 1): its targets are R_Z, two-level and full Householder reflections. Diagonals stay at 2 R_Z, or 1 R_Z where the census shows one is enough.
- **2- and 3-reflection non-diagonals were counted, not compiled.** Their reflection vectors were not extracted.
- **The error budget is unchanged from L3cd.** δ = ε / (n · factors), in Frobenius norm.
