# L3j: our rotations through the Clifford+D compiler

![l3j](l3j.png)

*Used in `analysis/l3cd`: the census ratios below (fewer R_Z, mostly one reflection per (A) non-diagonal) are applied at every N; per-gate costs stay on the fits. Compiled at δ = 1e-4 to 6e-10, our angles follow the compiler's generic step model, which is 3–15% above the fit at the δ of the totals.*

*T per synthesized factor against the Frobenius error δ per factor.*
- *Lines: the fits used in L3cd (solid: R_Z with phase copies; dashed: reflections as found).*
- *Grey: the compiler's own step model for generic angles. Each angle goes to the lowest search level whose best error is ≤ δ; the 500 generic angles per level come from the compiler's data.*
- *Filled points: our gates compiled at δ = 1e-4, 1e-6, 1e-8 (paper protocol); squares: level-14 pilot at 6e-10; brown: reflections of the 2-/3-reflection gates. Open points: the cheapest approximant with ε ≤ δ in the same pool. Black bars: means.*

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

## Compiled vs. fit vs. step model (T per factor, measured / unitary gadgets)

Targets: all 35 (A) R_Z angles, 40 of 254 (B) angles, the 16 one-reflection gates; at δ = 1e-4 also the 34 reflections of the 2-/3-reflection gates. Paper protocol: lowest search level with a hit, best-error approximant, phase copies for R_Z.

| δ (level) | R_Z (A) | R_Z (B) | refl. (A) | fit R_Z / refl. | step model R_Z / refl. | cheapest in pool, R_Z (A) |
|---|---|---|---|---|---|---|
| 1e-4 (8) | 74.4 / 114.5 | 72.8 / 110.3 | 79.4 / 121.4 | 57.8 / 67.0 | 73.3 / 82.7 | 57.5 |
| 1e-6 (10) | 91.4 / 138.7 | 90.7 / 137.1 | 105.3 / 165.5 | 84.5 / 93.7 | 91.0 / 100.0 | 74.7 |
| 1e-8 (12)* | 113.6 / 173.0 | 109.1 / 164.1 | 125.6 / 196.4 | 111.1 / 120.4 | 115.8 / 125.1 | 108.1 |
| 6e-10 (14), pilot | 128.0 / 192.5 (n = 2) | – | 131 / 197 (n = 1) | 127.4 / 136.7 | 132.0 / 141.1 | 112.5 |

\* At 1e-8 level 12 found 28/35, 36/40 and 10/14 targets; the rest need level 14, so these means are slightly low.

- **Our angles are generic.** At every level tried (8–14) the compiled mean sits on the compiler's own 500-angle step model, for R_Z and for reflections.
- **The fit's optimism shrinks with δ.** +28% at 1e-4, +8% at 1e-6, +2–4% at 1e-8, 0–4% at 6e-10. The excess comes from where δ falls relative to the levels (each level gains about 30× in ε); at the totals' δ (6e-11 to 4e-10) the step model is 2–13% above the fit.
- **Cheapest acceptable approximant** recovers the fit when δ is far above the level's best error (1e-4: 57.5 vs. 57.8) and saves little near the level boundary (1e-8: 108 vs. 114).
- **Reflections cost 1.02–1.15× a phase-copied R_Z** (mean 1.11 measured, 1.13 unitary); the totals in L3cd use 1.07.
- **Level 16** (δ ≈ 1e-10) is extrapolated from the generic data: +18 T measured / +26 T unitary over level 14. The pilot took 43–51 min (R_Z) and 2 h (reflection) of search per angle on 4 threads.

## Multi-reflection gates (δ = 1e-4, each reflection compiled separately)

| gate | k | uses / step | compiled sum, meas / unit | model k × 1.11 × R_Z |
|---|---|---|---|---|
| (B) 11 nd4, nd5, nd7, nd8 | 2 | 50–70 | 116–148 / 170–229 | 165 / 260 |
| (B) 11 nd0, nd1 | 3 | 10 | 204–213 / 327–339 | 248 / 390 |
| (A) 11 nd20, nd28 | 2 | 108 | 132–134 / 198–206 | 165 / 260 |
| (A) 11 nd18 | 3 | 224 | 211 / 334 | 248 / 390 |
| (B) 20 nd6, nd7 | 2 | 150–160 | 168–186 / 264–300 | 165 / 260 |
| (B) 20 nd0, nd1 | 3 | 10 | 195–197 / 309–311 | 248 / 390 |
| Turro et al. G(0.37) | 3 | – | 208 / 328 | 248 / 390 |

- **Composite gates cost k reflections, no more.** The sums are 0.84× the model on average. The reflections were extracted by a least-squares fit to Clifford × k reflections (residual ≤ 2e-15) and compiled as ordinary one-reflection targets.
- **Why below the model:** 27 of 34 reflections hit 1e-4 already at level 6 (generic level-6 median ε is 2e-4), against 2 of 14 for the one-reflection set. Per reflection: 69.5 / 109.1 vs. fit 67.0 / 103.8. This is a level-boundary effect at 1e-4, not a saving to carry to small δ.
- **Turro et al.'s G(θ) costs 3 reflections** (208 T measured at 1e-4), as priced in L3cd.

## Revised totals, N = 4 (T-equivalents to t = 6, max-state phase-fixed K, as in L3cd)

| case | ε | L3cd (fit, meas) | new census + fit | **new census + step model** (meas / unit) | step model / fit |
|---|---|---|---|---|---|
| (B) 11 walk | 1e-3 | 3.03e8 | 3.02e8 | **3.11e8 / 4.76e8** | 1.03 |
| (B) 11 walk | 1e-2 | 8.14e7 | 8.11e7 | **8.37e7 / 1.28e8** | 1.03 |
| (B) 20 | 1e-3 | 2.39e9 | 2.39e9 | **2.55e9 / 3.88e9** | 1.07 |
| (B) 20 | 1e-2 | 6.51e8 | 6.49e8 | **7.12e8 / 1.09e9** | 1.09 |
| (A) 11 | 1e-3 | 6.44e8 | 6.43e8 | **7.39e8 / 1.13e9** | 1.15 |
| (A) 11 | 1e-2 | 1.77e8 | 1.76e8 | **2.06e8 / 3.17e8** | 1.17 |

- L3cd keeps the fit (with the compiled census). The step model is an upper bracket: +3–9% for (B), +15% for (A), so (A)/(B) on 11 modes at 1e-3 is 2.1× (fit) to 2.4× (step model).
- The step model prices reflections at 1.11× R_Z (measured here); the fit column uses 1.07.

## Caveats

- **Levels 14 and 16 are mostly extrapolated.** Level 14 was compiled for 3 targets only; level 16 (about 60 thread-hours per angle) was not run. Both rely on the compiler's generic data, which our angles match at levels 8–14.
- **No two-parameter diagonal target.** The compiler has no direct search for diag(e^{ia}, e^{ib}, 1): its targets are R_Z, two-level and full Householder reflections. Diagonals stay at 2 R_Z, or 1 R_Z where the census shows one is enough.
- **Multi-reflection gates were compiled at 1e-4 only.** At smaller δ the k × reflection model is used.
- **The error budget is unchanged from L3cd.** δ = ε / (n · factors), in Frobenius norm.
