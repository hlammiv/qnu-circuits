# K20: the flagsq kinetic layer on the production grids

Script: `k20.py` (sections `search`, `kin`, `step`) writes `k20.json`.

Code:
- `qnu/kinetic.py`: `feature_indicators`, `search_features`, `flagsq_plan`, and `diag_flagsq(indicators=)` ('auto', 'rank1', 'features');
- `qnu/assembly_b.py`: the flagsq ancilla count now includes the features.

Tests: `tests/test_kinetic.py` (20 and 28 modes exact, NT and MBU; 11 modes still uses the L1c2 indicators).

## Construction

On 20 and 28 modes, some energy classes have no rank ≤ 1 quadratic indicator on z. An exhaustive scan over all quadratic polynomials on the 4 z trits gives the minimum indicator rank per class:
- 20 modes: rank 2 for |z| = √2, √8, √10, √13.
- 28 modes: rank 3 for |z| = 1, 2, √5.

Shared square features remove this obstacle:
- Compute f_k = L_k(z)² once per diagonal for r linear forms L_k: one C'(X), 3 T each, on its own ancilla.
- Each class then gets an indicator that is **affine** in v = (z trits, f_1..f_r). There are two kinds:
  - `bin0`: values 0 and 1, so 0 T.
  - `u0`: 0 exactly on the class; then a = u² costs 3 T.
- The rest of flagsq is unchanged: 3K single-level rotations, h = a + q_c, and the MBU corrections. The features are cleared last. Under MBU, the correction for a feature is a quadratic-phase Clifford (0 T).

T per diagonal with MBU = 3r + 3·#u0 + 6, where the 6 is for q_1, q_2. Without MBU it is twice that.

The feature set is chosen by `search_features`, a deterministic local search (add, swap and remove moves from 41 starts). It is cross-checked by an exhaustive scan over all sets of r ≤ 4 squares (`search` section). The results are stored for the two production grids and re-checked on use:

| grid | classes | features L_k (z_x0, z_x1, z_y0, z_y1) | indicators | T (MBU) |
|---|---|---|---|---|
| 11 flux (opt-in, `indicators="features"`) | 6 | (0,1,1,0) | 5 u0 + 1 bin0 | 3 + 15 + 6 = **24** |
| 20 flux | 9 | (0,0,0,1), (0,1,1,2), (1,0,0,1) | 9 u0 | 9 + 27 + 6 = **42** |
| 28 full | 6 | (0,1,0,2), (1,0,1,0), (1,0,2,0), (1,1,1,1) | 6 u0 | 12 + 18 + 6 = **36** |

- The exhaustive scan finds nothing cheaper with r ≤ 4. The best cost (features + classes) for exactly r = 0..4 squares is:
  - 11 modes: – / 18 / 21 / 24 / 27;
  - 20 modes: – / – / – / 36 / 36;
  - 28 modes: – / – / – / – / 30.

  Here "–" means some class has no affine indicator. The scan took 6–10 min per grid; the local search takes 2–53 s.
- Some classes must stay u0: the class indicator vectors are not in the span of {1, z, all 40 squares} on the physical codes on any of the three grids, so an all-bin0 plan from squares alone does not exist.
- The default `indicators="auto"` uses the L1c2 rank-1 indicators whenever they exist. The 11-mode circuits are therefore unchanged, op for op; this was checked against the previous `kinetic.py` for 3 Params × 2 t × NT/MBU × mass basis on and off.
- On 11 modes the feature plan (opt-in) would cut the flagsq MBU kinetic from 36 to 24 T.

## Kinetic layer, one register

Census of the mass-basis diagonal D(δt = 0.1) per register, without `merge_1q`. MBU is counted on the executed branch, and both branches give equal T and SUM (asserted).

Checks for every row:
- The full kinetic step (PMNS included) against `evolution.U_kin_1` on all 3M physical inputs at t = 0.37 and 1.7, with the global phase not fitted: max error ≤ 3.0e-13 and leak 0, so ancillas end clean.
- For flagsq, also D against exp(i `kinetic_phases`).

| grid | design | SUM | T | single | general | units | ancillas |
|---|---|---|---|---|---|---|---|
| 11 flux | walk | 13 | 0 | 0 | 17 | 34 | 0 |
| | flags (C2) | 1002 | 1002 | 18 | 0 | 18 | 5 |
| | flagsq exact | 148 | 72 | 18 | 0 | 18 | 5 |
| | flagsq MBU | 102 | **36** | 18 | 0 | 18 | 5 |
| | flagsq + features, exact | 138 | 48 | 18 | 0 | 18 | 6 |
| | flagsq + features, MBU | 95 | **24** | 18 | 0 | 18 | 6 |
| **20 flux** | walk | 27 | 0 | 1 | 29 | 59 | 0 |
| | flags (C2) | 1776 | 1776 | 27 | 0 | 27 | 5 |
| | flagsq exact | 260 | 84 | 27 | 0 | 27 | 8 |
| | flagsq MBU | 172 | **42** | 27 | 0 | 27 | 8 |
| 28 full | walk | 38 | 0 | 14 | 28 | 70 | 0 |
| | flags (C2) | 2328 | 2328 | 18 | 0 | 18 | 5 |
| | flagsq exact | 180 | 72 | 18 | 0 | 18 | 9 |
| | flagsq MBU | 126 | **36** | 18 | 0 | 18 | 9 |

- "single" counts single-level rotations, "general" counts general diagonal rotations, and "units" is `units_ii` = single + 2·general. flagsq uses exactly 3K angles (K classes; 28 full has K = 6).
- The walk kinetic is 27 and 38 SUM per register, against the lower bound ⌈(3M − 1 − 2W)/2⌉ + 1 = 26 and 38. The "108 / 152 SUM per register" in L2d's RESULTS is the N = 4 total (4 × 27, 4 × 38).
- flagsq MBU vs flags: 42× fewer T on 20 modes and 65× fewer on 28.
- 3D grids (10 flux and 32 full at z_max = 2) also have no rank-1 plan. The feature search over the 364 forms on 6 z trits was not run (only the empty start, which gets stuck), so they are not costed.

## Step impact, 20 modes, ΔE_tol = 0.3

The layers-cyclic order-2 step has **one** K(δt) diagonal per register per step, because the Strang halves merge. The extra K(δt/2) per register goes into the offset. The step cost therefore changes by N × (kinetic difference per register): +145 SUM, +42 T, −29 general and +26 single rotations per register.

The steps were assembled with `kinetic_design="flagsq"`, `kinetic_opts={"mbu": True}` and the L2d 'flag' pair-term spec. The census is per step, on both MBU branches. Each build took about 4 min locally. Rows marked "L2d walk" are from `l2d.json`.

| N | kinetic | SUM | T | single | general | nondiag | units | qutrits |
|---|---|---|---|---|---|---|---|---|
| 3 | L2d walk | 7551 | 910 | 153 | 4192 | 560 | 9657 | 23 |
| 3 | flagsq MBU | 7986 | 1036 | 231 | 4105 | 560 | 9561 | 23 |
| 4 | L2d walk | 15048 | 1820 | 304 | 8326 | 1120 | 19196 | 28 |
| 4 | flagsq MBU | 15628 | 1988 | 408 | 8210 | 1120 | 19068 | 28 |

- flagsq adds **+14% T, +6% SUM** per step and removes 87 / 116 general rotations (−1% units).
- The features fit in the 8 shared ancillas on 20 modes, so the qutrit count is unchanged. On 28 modes flagsq needs 9 shared ancillas against 8, so one more qutrit.
- The assembled flagsq step was **not** checked against `PairwiseProduct` on 20 modes (too slow locally). The kinetic layer check above (all physical inputs, NT and MBU) covers the change, and the pair term is the L2d one (T and SUM asserted equal).

## Findings

- **flagsq exists on the production grids.** With shared square features it costs 42 T (20 modes) and 36 T (28 modes) per register with MBU, against 1776 and 2328 for the C2 flags design. It needs no general rotations and still uses one angle per distinct phase.
- **The walk kinetic is still the cheaper choice in T.** On 20 modes, flagsq trades 126 T (N = 3) for 87 general rotations, which become single-level ones. As in L1c2, the choice depends on the rotation-synthesis cost model (L3). Both designs are kept.
