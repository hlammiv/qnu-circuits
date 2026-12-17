# L3e5: why the (B) Trotter constant jumps at N = 7, and which K L3 should use

![l3e5](l3e5.png)

*11 modes, μ = 0.3, dm21 = 0.3, dm31 = 1.0, t = 6, (B) = windowed H_eff at ΔE_tol = 0.3, pairwise Strang, layers-cyclic (as l3e / l3e2). K = err_A(6)/δt². "Phase-fixed" K: the same with the best global phase removed, min_φ ‖e^{iφ} P_A ψ(6) − ψ_exact(6)‖/δt². All states are all-e Slater determinants.*
- *(a) K (as defined) vs N at δt = 0.2. N = 5: all 462 states. N = 6: 23 states (random, plus the ones the proxies below rank highest). N = 7: the states run on the remote machine. Open symbols: the two l3e states. Black: max over the states run. Dotted: the current L3 fit 0.134 N.*
- *(b) The same with the global phase removed.*
- *(c) err_A(t)/δt² (solid) and its phase-fixed part (dashed) for the N = 7 runs.*

## Answers

1. **Real, and reproducible, but almost all of it is a global phase.**
   - The same order of magnitude with a different pair ordering: cycle "none" (lexicographic order every step) gives K = 7.27 (phase-fixed 0.12), against layers-cyclic 6.24 (0.20).
   - An independent rerun of the N = 7 second state (new script, err measured along the way) gives K = 6.2362, identical to l3e2. The error converges as δt² (l3e2) and the reference passes the split check (2e-14).
   - Kinetic-vs-pair splitting is not the cause. Strang in K and V = Σ h_ij (V applied exactly, Fock space): K_KV ≤ 0.011 for every l3e state at N = 5–7.
   - **err_A(t) grows exactly linearly in t**: for the N = 7 second state, err/δt² = 1.08, 2.08, 3.10, 4.20, 5.24, 6.24 at t = 1…6. The error vector is ψ_exact times a phase: the best global phase removes 97% of it. **Phase-fixed K = 0.20** (raw 6.24).
   - At N = 5 the eigen-decomposition shows a uniform energy shift. The second state's populated eigenstates (161 of them carry 99.9997% of the weight) are all shifted by δE = −0.1107 δt². The weighted spread is 0.0016 δt², and the slope against E is −0.002. Moduli are unchanged to 3e-5. For a fixed initial state the shift is unobservable. It differs between states, from 0.04 δt² to ≈ 2 δt².
2. **Mechanism: strong large-angle pair classes, not near-window classes.**
   - **The global phase comes from strong forward pair terms between occupied column-1 modes.** These are the classes (1,−2)(1,2) (λ = 3.2) and (1,±2)(1,∓1) (λ = 2.63), where 2μλ is up to 1.9. The third-order Strang term of the register-pair product turns them into an almost constant energy shift.
     - Removing these three classes from H takes the N = 5 state (1,±2),(1,−1),(2,2),(3,0) from K = 6.23 to 1.24.
     - It takes the state (1,±2),(1,±1),(2,1) from 7.96 to 0.32.
     - The N = 7 second state has all five column-1 modes occupied, so it has these pairs; the N ≤ 6 l3e states do not.
   - **The phase-fixed error comes mainly from the strongest momentum-changing class**, (1,∓1)(2,±2) ↔ (1,±2)(2,∓1): pair momentum (3,±1), λ = 4.0, width 0.229.
     - It matters when an occupied pair can scatter into an empty partner pair.
     - Removing only this class takes the N = 5 state (1,±2),(1,0),(2,±1) from phase-fixed K = 3.64 to 0.29, and its leak from 0.165 to 0.006.
     - Removing the whole (3,±1) block takes it to 0.009.
   - The class width (0.229, close to ΔE_tol) is not what matters: the K–V splitting error is tiny. What matters is the coupling strength in the pair–pair (register ordering) commutators.
   - **Proxies (Fock space, cheap).** Both work at N = 5 (all 462 states):
     - Λ = Σ over occupied mode pairs of the class weight λ. Its rank correlation with K (as defined) is 0.93.
     - F = Σ over momentum-changing classes of λ × (number of occupied pairs) × (number of empty partner pairs). Its rank correlation with the phase-fixed K is 0.88.
     - The top-Λ / top-F states at N = 6 are indeed the largest K / phase-fixed K found there.
3. **State dependence: the l3e states were near the bottom; 6.2 is not an outlier.**
   - N = 5, all 462 states: K median 1.85, 90th percentile 6.4, max **9.44**. The l3e chain and second states rank 414th and 362nd (K = 0.22, 0.66).
   - N = 6, 23 states (12 random, the 6 top-Λ and 3 top-F states, and the l3e states): max **19.2** (the top-Λ state (1,±1),(1,±2),(2,±2); 18.9 at δt = 0.1). The l3e states are the two lowest.
   - N = 7, 6 states (table): K = 6.2–22.5, max **22.45** for the top-Λ state. The second state ranks 263rd of 330 by Λ, and its 6.2 is the lowest K of the six.
   - Phase-fixed: max 5.24 (N = 5, all states), 5.48 (N = 6), **5.15** (N = 7, the top-F state). It is flat in N. Median 0.45 at N = 5.
4. **K for L3 at N = 7:** 22.5 with err_A as defined (b = 3.2 for N > 7), or 5.2 with the global phase removed (b = 1.05), which is the recommended option (next-to-last section).

## N = 7 runs (remote, complex128, δt = 0.2 unless noted)

| state (all e) | Z | Λ (rank of 330) | K | phase-fixed K | leak |
|---|---|---|---|---|---|
| l3e second: (1,0),(1,±1),(1,±2),(2,0),(3,0) | (10,0) | 21.7 (263) | 6.236 | 0.203 | 0.078 |
| (1,0),(1,±1),(1,±2),(2,±1) | (9,0) | 32.1 (56) | 12.44 | 0.390 | 0.145 |
| same, δt = 0.1 | | | 12.76 | 0.319 | 0.054 |
| (1,0),(1,±1),(1,±2),(2,0),(2,1) | (9,1) | 27.3 (154) | 9.28 | 0.230 | 0.104 |
| (1,±1),(1,±2),(2,0),(2,±1) | (10,0) | 32.5 (52) | 11.87 | 1.216 | 0.158 |
| top Λ: (1,±1),(1,±2),(2,±2),(2,−1) | (10,−1) | 41.5 (1) | **22.45** | 0.676 | 0.230 |
| top F: (1,−2),(1,−1),(1,0),(2,0),(2,1),(2,2),(3,0) | (12,0) | 25.4 (202) | 7.79 | **5.150** | 0.125 |
| l3e second, cycle "none" (lexicographic pair order every step) | (10,0) | | 7.27 | 0.124 | 0.027 |

- The l3e2 chain state (K = 0.99) was not rerun. Its Λ = 17.6 is rank 317 of 330.

## δt check for the large-K states (survey K is at δt = 0.2)

| N | state | K(0.2) / K(0.1) [/ K(0.05)] | phase-fixed |
|---|---|---|---|
| 5 | (1,±2),(1,0),(2,±1) | 5.34 / 5.49 / 5.41 | 3.64 / 3.74 / 3.67 |
| 6 | (1,±2),(1,1),(2,±1),(2,2) | 9.16 / 10.09 | 1.61 / 1.83 |
| 6 | (1,±1),(1,±2),(2,±2) (top Λ) | 19.16 / 18.91 | 0.76 / 0.11 |
| 7 | (1,0),(1,±1),(1,±2),(2,±1) | 12.44 / 12.76 | 0.39 / 0.32 |

- K at δt = 0.2 is within about 10% of the δt = 0.1 value for these states. The phase-fixed part is less converged when it is small, since higher orders are not negligible next to it.

## (A) on the same high-K states (N = 5, δt = 0.2)

| state | (A) K / phase-fixed | (B) K / phase-fixed |
|---|---|---|
| l3e chain | 1.38 / 1.13 | 0.22 / 0.007 |
| l3e second | 2.39 / 2.05 | 0.66 / 0.013 |
| (1,±2),(1,0),(2,±1) | 2.10 / 1.80 | 5.34 / 3.64 |
| (1,±2),(1,±1),(2,1) | 1.54 / 1.05 | 7.96 / 1.65 |
| (1,±2),(1,−1),(2,2),(3,0) | 3.28 / 1.54 | 6.23 / 0.51 |

- (A) is mildly state-dependent and only partly phase.
- (B) is strongly state-dependent. On the states where (B) is large, (B) needs **more** Trotter steps than (A). The (B)/(A) K ratio of 0.28 that L3 uses at N = 5, 6 came from the two low-K states.

## Recommendation for L3

Two options. They differ by a factor of about 4 in K at N = 7, and by about 2 in step count.

**(i) Keep err_A as defined** (global phase counted), with the max-over-states rule:
- **K(5) = 9.44** (all states), **K(6) = 19.2**, **K(7) = 22.5** (at δt = 0.2; δt = 0.1 is 1–10% higher for the strongest states checked).
- These replace 0.657, 0.820 and 0.99. The l3e N ≤ 6 values were 10–25× too low, because the two l3e states sit near the bottom of the distribution.
- Beyond N = 7, the envelope K = bN with **b = 3.2** covers N = 5–7 (16.0, 19.2, 22.4). The least-squares b on N = 5–7 is 2.90, but it misses N = 5 by 54%.
- On 11 modes the worst case tracks Λ_max(N) = 23, 32, 42, 52 for N = 5–8, which grows about linearly in N. So K = bN is a sensible form.
- With these numbers (B) needs more steps than (A) at every N ≥ 5. (A) itself was only sampled on 2 states, and its K reaches 3.3 on another N = 5 state.

**(ii) Recommended: remove the global phase** (for both treatments):
- The global phase has no effect on any observable of the evolved (N, Z)-sector state, and it is most of the (B) error. (A) drops by only 14–53% on the states checked.
- (B), phase-fixed, max over states: **K(5) = 5.24** (exhaustive), **K(6) = 5.48**, **K(7) = 5.15**.
  - Flat in N. **Use K(7) = 5.2.**
  - Beyond N = 7, the project's bN rule: the least-squares fit b = 0.86 (max residual 18%), or the envelope **b = 1.05**, which covers N = 5–7. I suggest the envelope.
- (A) would have to be re-measured phase-fixed over more states. On the 5 N = 5 states checked, (A) phase-fixed is 1.05–2.05, so (B) phase-fixed is still worse than (A) at its worst states.

**Confidence.**
- High that the N = 7 number is real (reproduced, two orderings, clean δt²) and that the jump is state choice, not N. N = 5 is exhaustive: the K spread over states is 0.004–9.4.
- High that the (B) error is dominantly a global phase from the strong forward classes (drop tests, linear err(t), uniform eigenvalue shift).
- Medium on the N = 6, 7 maxima. They come from 23 and 6 states chosen by proxies that were validated at N = 5. The true maxima are probably ≤ 30% higher.
- Either way, the current L3 (B) totals (K = 0.134 N) underestimate the (B) step count:
  - by √(3.2/0.134) ≈ 4.9× under (i);
  - by about 2.4–2.8× under (ii).

## Code and runs

- `l3e5.py`. It imports `analysis/l3e2/l3e2.py` (LeanPairwise, complex128) and `analysis/l3e/l3e.py`. No change to `qnu/` or other folders.
  - `prod N <state> dt [cycle] [every] [drop]`: a (B) product-space run with err_A, phase-fixed err and leak every `every` steps. It writes `parts/prod_*.json`. `drop` removes pair-momentum blocks or single classes from both the product and the exact H (diagnostic).
  - `kv N <state>`: the Fock-space K–V Strang check.
  - `coll N <state> dt`: (A) as in l3e, plus the phase-fixed error.
  - `proxy N <state>`: Fock-space class weights.
- `survey.sh`, `survey_all.sh`: the N = 5 / 6 surveys. `summary.py` writes `l3e5.json` and `l3e5.png/.pdf`.
- Local runs (N ≤ 6; 2–4 numba threads, 3 GB cap): every N = 5 state (≈ 10–25 s each), 20 N = 6 states (2–5 min each), the drop tests, the (A) checks, and K–V.
- Remote (8 threads total, ≤ 28 GB): the N = 7 rows above, 25–55 min each at 4 threads. The remote directory was deleted afterwards.

## Caveats

- Phase-fixed removes one global phase per state. That is the right measure for observables in one (N, Z) sector, which is what the simulation evolves. It is not the right measure if the Trotterized U is used inside phase estimation or controlled evolutions.
- The max over states is a search, not a bound. N = 5 is exhaustive. N = 6 and 7 rely on the proxies picking the worst states, and the proxies were validated at N = 5 (rank correlations 0.93 / 0.88), not proven.
- Survey K is at δt = 0.2: up to about 10% low for the strongest states.
- Only all-e Slater states. Mixed-flavor or entangled initial states were not tried.
- 11 modes only. Λ_max grows with N on this grid (23, 32, 42, 52 at N = 5–8) because more strong pairs fit. On larger grids the strongest classes (wide-angle pairs) change, so the 11-mode K(N) should not be read as a law in the mode count.
