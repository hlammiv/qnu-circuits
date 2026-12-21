# L3cd: L3 totals priced with published qutrit synthesis (Clifford+D, Clifford+R)

![l3cd](l3cd.png)

*(a) T per synthesized gate vs. its precision. Bands span measured to unitary gadgets. (b) T-equivalents to t = 6 on 11 modes at ε = 1e-3 vs. N, for (A) and (B); the band is Clifford+D measured to unitary. (A) Clifford+D / Clifford+R use the shared W with the L3i2 junctions, (B) Clifford+D / Clifford+R the C5k2 pair term; the built-PG lines are still the C6c W / pre-C5k pair term.*

Scripts (from the `qnu-circuits` root): `l3cd.py` (seconds) writes `l3cd.json` and `l3cd.out`; `plot.py` draws the figure; `plot_resources.py` redraws L3's four-panel resources figure (`resources.png/pdf`, used in the notes) with the FT panels priced by Clifford+D. There are no new circuits: the per-step census by gate kind comes from `analysis/l3` (and `analysis/l3h` for the axis W).

> **Update (L3j, L3e6, L3e3):** the totals table below uses L3's step counts and the model census. The notes and figures use (i) the max-over-states phase-fixed Trotter constant (`*_Kmax`; raw in `*_Kraw`): `analysis/l3e6` for (A), the leading-order δt → 0 value of `analysis/l3e3` for (B) on 11 modes (every state, N = 3–9), and on 20 / 28 modes K(4) × K11(N)/K11(4) × 1.1 for N ≠ 4 (the margin from `analysis/l3e7`) and (ii) the compiled census from `analysis/l3j` (`census_corr`): R_Z per diagonal 0.85-0.92 of the 2-per-diagonal model, reflections per non-diagonal 0.36 ((A): mostly one reflection) and 0.61-0.68 ((B)) of the 3-per-gate model, plus one leftover zeta9 phase per one-R_Z diagonal. `*_modelcensus` keeps the old census. At N = 4, eps = 1e-3: (B) 11 2.9e8, (A) 11 6.4e8, (A)/(B) = 2.2x.

> **(A) 28 (L3e7c):** `l3cd.json` key `A28` holds the (A) 28-mode rows (census law from `analysis/l3e7c`, K = 1163 / 1276 from `analysis/l3e7`, (A) 11 compiled-census ratios), the comparison with (B) 28 and the crossings. N = 4, eps = 1e-3, Clifford+D measured: (A) 28 1.08e11 T-eq, 13.7x (B) 28; no crossing up to N = 400. All other keys are unchanged. See `analysis/l3e7c/RESULTS.md`.

> **(B) fault tolerant now uses the C5k2 pair term (C5k2 adoption).** `c5k2_change()` reads the C5k2 pair terms of `analysis/c5ki/c5k2.py` at ΔE_tol = 0.3 (`c5k2.json` `summary` census minus the `c5ki.json` baseline; asserted equal to the C5k change plus `c5k2.json`'s per-pair C5k2 − C5k in `totals`). Every FT price of (B) 11 walk / 11 flagsq / 20 / 28 (`Teq_*`, `step_*`, `delta_*`, the census fields, the (B) 28 side of `A28`, the headline ratios and crossings) uses per-step census = L3 census + (2 C(N,2) − ⌊N/2⌋) × (C5k2 − baseline). flagsq takes the walk change, as for C5k.
>
> - Per pair term, C5k2 − baseline (T / single / general / non-diagonal / ζ₉): 11 modes +238 / −8 / −26 / −21 / −26; 20 modes +520 / −12 / −175 / −54 / +3; 28 modes +1064 / +15 / −217 / −47 / −27. C5k2 − C5k is +138 / +2 / +4 / −11 / −14, +408 / −1 / +12 / −36 / −37, +828 / −5 / −33 / −15 / −39.
> - The (B) totals reproduce `c5k2.json` `totals` exactly (CD meas / unit, CR meas, all N): ×0.971 / 0.959 / 0.957 of C5k (11 / 20 / 28), flat in N. flagsq ×0.950 (compiled census does not apply to it).
> - Unchanged, checked key by key against the previous file: near term, K and step counts, the L3 legacy columns, all (A) values, `A28.rows`, the axis rows, and the `A_FT_L3i` / `A_FT_C6cW` / `B_FT_preC5k` / `C5k` blocks. `A_FT_L3i` still compares the L3i W with C5k (B).
> - The C5k values are kept in `B_FT_C5k`: per (B) row, and at top level the summaries, the axis ratio and the `A28` compare / crossings / large-N ratios with the L3i2 (A). All are equal to the previous file's headline. New key `C5k2` holds the per-pair change.
> - Readers: `analysis/l3i/l3i2.py totals` reads its (A)/(B) from `B_FT_C5k` and `analysis/c5ki/c5k2.py totals` its C5k rows from `B_FT_C5k`. `l3i_totals.py` and `c5ki.py` read `B_FT_preC5k`, unchanged. Rerun, `l3i.json`, `l3i_totals.out`, `l3i2.json`, `l3i2_totals.out`, `c5k2.json` (and its `parts2/totals.json`) are byte-identical. `c5ki.json` has no parts to rerun from; the values `c5ki.py` reads (`B_FT_preC5k` rows, `census_corr`) are identical.
> - `l3cd.png` (b), `resources.png` (FT panels, `l3cd.ft_c5k2`) and `analysis/l3e7c` panel (b) are redrawn.
>
> N = 4, T-eq to t = 6, Kmax ((B): C5k in brackets; (A) unchanged, as in the L3i2 block):
>
> | case | ε | CD meas | CD unit | CR meas | CR unit | raw K (CD meas) | model census (CD meas) |
> |---|---|---|---|---|---|---|---|
> | (B) 11 walk | 1e-3 | **2.27e8** [2.34e8] | 3.46e8 [3.57e8] | 7.18e8 [7.38e8] | 1.26e9 [1.29e9] | 2.55e8 [2.63e8] | 2.83e8 [2.98e8] |
> | (A) 11 | 1e-3 | **3.63e8** | 5.47e8 | 1.08e9 | 1.87e9 | 4.75e8 | 7.83e8 |
> | (A) 20 | 1e-3 | **2.63e9** | 3.93e9 | 7.61e9 | 1.32e10 | 3.05e9 | 6.38e9 |
> | (B) 20 | 1e-3 | **1.77e9** [1.85e9] | 2.70e9 [2.82e9] | 5.64e9 [5.87e9] | 9.87e9 [1.03e10] | 1.96e9 [2.04e9] | 2.00e9 [2.12e9] |
> | (A) 28 | 1e-3 | **7.54e10** | 1.13e11 | 2.21e11 | 3.83e11 | 7.91e10 | 1.85e11 |
> | (B) 28 | 1e-3 | **6.49e9** [6.78e9] | 9.88e9 [1.03e10] | 2.07e10 [2.16e10] | 3.62e10 [3.79e10] | 6.93e9 [7.24e9] | 7.33e9 [7.68e9] |
> | (B) 11 walk | 1e-2 | **6.11e7** [6.30e7] | 9.29e7 [9.60e7] | 1.92e8 [1.97e8] | 3.36e8 [3.45e8] | 6.85e7 [7.06e7] | 7.62e7 [8.03e7] |
> | (B) 20 | 1e-2 | **4.82e8** [5.03e8] | 7.33e8 [7.66e8] | 1.53e9 [1.59e9] | 2.68e9 [2.79e9] | 5.32e8 [5.55e8] | 5.43e8 [5.77e8] |
> | (B) 28 | 1e-2 | **1.78e9** [1.86e9] | 2.70e9 [2.83e9] | 5.65e9 [5.90e9] | 9.88e9 [1.03e10] | 1.90e9 [1.98e9] | 2.00e9 [2.10e9] |
>
> (B) 11 flagsq (model census), N = 4, ε = 1e-3, CD meas: 2.84e8 [2.99e8].
>
> - (A)/(B) vs N (ε = 1e-3, CD meas, Kmax) at N = 2, 3, 4, 5, 6, 8, 12, 16, 24, 32 (C5k (B) in brackets):
>   - 11 modes: 10.2, 3.7, **1.60**, 1.48, 1.31, 1.33, 0.87, 0.79, 0.71, 0.67 [9.9, 3.6, 1.55, 1.44, 1.27, 1.29, 0.85, 0.77, 0.69, 0.65].
>     - (A) is cheaper from N = 12 on L3's N grid (unchanged, both ε, every compiler). Log-interpolated (log ratio vs log N), the crossing moves from N ≈ 10.2 to N ≈ 10.5.
>     - At N = 4: Clifford+D unit 1.58, Clifford+R 1.50 (unit 1.49).
>     - Raw K: 1.86 at N = 4; crossing from N = 6 (unchanged), log-interpolated ≈ 5.9 (was ≈ 5.8).
>     - Model census: from N = 16 (unchanged), log-interpolated ≈ 15.8 (was ≈ 14.5).
>   - 20 modes: 12.7, 3.9, **1.48**, 1.25, 1.01, 0.89, 0.47, 0.36, 0.26, 0.22 [12.2, 3.7, 1.42, 1.20, 0.97, 0.85, 0.45, 0.35, 0.25, 0.21].
>     - Under Clifford+D measured (A) is cheaper from N = 8 on L3's grid, at both ε (was 6; N = 6 is now 1.01). Log-interpolated ≈ 6.1 (was ≈ 5.8).
>     - Clifford+D unit: from N = 6 at ε = 1e-3, from 8 at 1e-2. Clifford+R: from N = 6 (unchanged).
>     - At N = 4: Clifford+D unit 1.46, Clifford+R 1.35 (unit 1.34).
>     - Raw K: 1.56 at N = 4; from N = 6 (unchanged), log-interpolated ≈ 5.1 (was ≈ 5.0).
>     - Model census: from N = 16 (was 12), log-interpolated ≈ 12.3 (was ≈ 11.7).
>   - 28 modes: 92, 29, **11.6**, 10.1, 8.4, 7.9, 4.6, 3.9, 3.2, 2.83 [88, 28, 11.1, 9.7, 8.1, 7.6, 4.4, 3.7, 3.0, 2.70].
>     - 2.35, 2.12, 2.01, 1.97 at N = 64, 128, 256, 400 (was 2.25, 2.03, 1.92, 1.89).
>     - Still no crossing to N = 400 (any model, either ε, raw K).
>     - Per step (δ = 1e-10, CD meas), (A) 28 is cheaper from N = 15 (was 14). NT is unchanged (N = 74).
>     - At N = 4: Clifford+D unit 11.4, Clifford+R 10.7 (unit 10.6), raw K 11.4.

> **(A) fault tolerant now uses the L3i2 junctions (L3i2 adoption).** `shared_w_change()` reads the beam-search steps of `analysis/l3i/l3i2.py` (`parts/step2_<grid>_<conf>_N<N>.json`, pairs conf10 / conf12 / conf1 for 11 / 20 / 28, `SW2_USE`) in place of l3i's `parts/step_*.json`. Per-register change per order-2 step vs the C6c W (l3i in brackets): 11 modes T +1290 [+4512], ζ₉ −588 [−480], general −216 [−216], non-diagonal −1186 [−836]; 20 modes −4998 [+7068], −2598 [−2178], −390 [−390], −5588 [−4360]; 28 modes +30120 [+55248], −2954 [−2076], −624 [−624], −5884 [−3826]; still exactly linear in N (from N = 2, 3), depth2 a constant. Every FT price of (A) 11 / 20 / 28 (`Teq_*`, `step_*`, `delta_*`, the census fields, the (A) side of `A28`, the headline ratios and crossings, `shared_W`) changes; the totals reproduce `analysis/l3i/l3i2_totals.out` exactly. Near term, all (B) values (C5k, unchanged), K and step counts, the L3 legacy columns, the axis rows, and the `A_FT_C6cW` / `B_FT_preC5k` blocks are unchanged (checked key by key against the previous file; `B_FT_preC5k` keeps the l3i shared-W (A), the headline when C5k was adopted; only its note text was edited). The l3i shared-W FT values are kept in `A_FT_L3i` (per (A) row and per `A28` row; at top level the summaries and the `A28` compare / crossings / large-N ratios vs C5k (B), i.e. the previous headline, plus l3i's per-register change), all equal to the previous file's headline. `l3i_totals.py` and `l3i2.py totals` now assert against `A_FT_L3i`; rerun, their outputs are byte-identical. `l3cd.png` (b), `resources.png` (b), (c) and `analysis/l3e7c` panel (b) are redrawn.
>
> N = 4, T-eq to t = 6, Kmax, compiled census ((A): l3i shared W in brackets; (B): C5k, as in the C5k block):
>
> | case | ε | CD meas | CD unit | CR meas | CR unit | raw K (CD meas) | model census (CD meas) |
> |---|---|---|---|---|---|---|---|
> | (B) 11 walk | 1e-3 | **2.34e8** | 3.57e8 | 7.38e8 | 1.29e9 | 2.63e8 | 2.98e8 |
> | (A) 11 | 1e-3 | **3.63e8** [4.31e8] | 5.47e8 [6.51e8] | 1.08e9 [1.28e9] | 1.87e9 [2.22e9] | 4.75e8 [5.64e8] | 7.83e8 [9.73e8] |
> | (A) 20 | 1e-3 | **2.63e9** [3.18e9] | 3.93e9 [4.76e9] | 7.61e9 [9.21e9] | 1.32e10 [1.60e10] | 3.05e9 [3.69e9] | 6.38e9 [7.90e9] |
> | (B) 20 | 1e-3 | **1.85e9** | 2.82e9 | 5.87e9 | 1.03e10 | 2.04e9 | 2.12e9 |
> | (A) 28 | 1e-3 | **7.54e10** [8.61e10] | 1.13e11 [1.29e11] | 2.21e11 [2.52e11] | 3.83e11 [4.37e11] | 7.91e10 [9.03e10] | 1.85e11 [2.15e11] |
> | (B) 28 | 1e-3 | **6.78e9** | 1.03e10 | 2.16e10 | 3.79e10 | 7.24e9 | 7.68e9 |
> | (B) 11 walk | 1e-2 | **6.30e7** | 9.60e7 | 1.97e8 | 3.45e8 | 7.06e7 | 8.03e7 |
> | (A) 11 | 1e-2 | **9.95e7** [1.19e8] | 1.50e8 [1.78e8] | 2.92e8 [3.46e8] | 5.06e8 [6.00e8] | 1.30e8 [1.54e8] | 2.15e8 [2.68e8] |
> | (A) 20 | 1e-2 | **7.29e8** [8.82e8] | 1.09e9 [1.32e9] | 2.08e9 [2.52e9] | 3.59e9 [4.35e9] | 8.47e8 [1.03e9] | 1.77e9 [2.19e9] |
> | (B) 20 | 1e-2 | **5.03e8** | 7.66e8 | 1.59e9 | 2.79e9 | 5.55e8 | 5.77e8 |
> | (A) 28 | 1e-2 | **2.12e10** [2.42e10] | 3.17e10 [3.63e10] | 6.13e10 [7.00e10] | 1.06e11 [1.21e11] | 2.22e10 [2.54e10] | 5.20e10 [6.03e10] |
> | (B) 28 | 1e-2 | **1.86e9** | 2.83e9 | 5.90e9 | 1.03e10 | 1.98e9 | 2.10e9 |
>
> (A) totals at N = 4, ε = 1e-3, CD meas: ×0.84 (11), ×0.83 (20), ×0.88 (28) vs l3i; ×0.56 / 0.50 / 0.70 vs the C6c W.
>
> - (A)/(B) vs N (ε = 1e-3, CD meas, Kmax) at N = 2, 3, 4, 5, 6, 8, 12, 16, 24, 32 (l3i shared W vs C5k (B) in brackets):
>   - 11 modes: 9.9, 3.6, **1.55**, 1.44, 1.27, 1.29, 0.85, 0.77, 0.69, 0.65 [12.4, 4.4, 1.84, 1.68, 1.46, 1.45, 0.93, 0.82, 0.72, 0.68]. (A) is cheaper from N = 12 on L3's N grid (unchanged, both ε, every compiler); log-interpolated the crossing moves from N ≈ 11.2 to N ≈ 10.2. Clifford+D unit 1.53, Clifford+R 1.46 (unit 1.45) at N = 4; raw K: 1.81 (crossing from N = 6, log-interpolated ≈ 5.8; was 8 / ≈ 6.6); model census: from N = 16 (was 24; log-interpolated ≈ 14.5, was ≈ 18.2).
>   - 20 modes: 12.2, 3.7, **1.42**, 1.20, 0.97, 0.85, 0.45, 0.35, 0.25, 0.21 [14.9, 4.5, 1.72, 1.44, 1.16, 1.01, 0.53, 0.40, 0.29, 0.23]. (A) is cheaper from N = 6 (was 12 under Clifford+D measured, 8 under CD unit / Clifford+R), at both ε and under every compiler; log-interpolated ≈ 5.8 (was ≈ 8.1). Clifford+D unit 1.40, Clifford+R 1.30 (unit 1.28) at N = 4; raw K 1.49 (from N = 6, log-interpolated ≈ 5.0; was 6 / ≈ 5.4); model census from N = 12 (was 16).
>   - 28 modes: 88, 28, **11.1**, 9.7, 8.1, 7.6, 4.4, 3.7, 3.0, 2.70 [103, 32, 12.7, 11.0, 9.1, 8.4, 4.9, 4.0, 3.2, 2.85]; 2.25, 2.03, 1.92, 1.89 at N = 64, 128, 256, 400 (was 2.32, 2.06, 1.94, 1.90). Still no crossing to N = 400 (any model, either ε, raw K). Per step (δ = 1e-10, CD meas) (A) 28 is cheaper from N = 14 (was 16); NT unchanged (N = 74). Clifford+D unit 10.9, Clifford+R 10.2 at N = 4.

> **(B) fault tolerant now uses the C5k pair term (C5k adoption).** Every FT price of (B) 11 walk / 11 flagsq / 20 / 28 (`Teq_*`, `step_*`, `delta_*`, the census fields, the (B) 28 side of `A28`, the ratios and crossings) uses the C5k FT pair term of `analysis/c5ki` (Clifford+T negations and sign lookup in S, FT tree search) at ΔE_tol = 0.3: per-step census = L3 census + (2 C(N,2) − ⌊N/2⌋) × (C5k − baseline per pair term), read from `c5ki.json` and asserted equal to c5ki's assembled FT steps at N = 3, 4 (11, 20 modes). Per pair term: 11 modes +100 T, −12 ζ₉, −10 single, −30 general, −10 non-diagonal; 20 modes +112, +40, −11, −187, −18; 28 modes +236, +12, +20, −184, −32. flagsq differs from walk only in the kinetic layer and takes the same change. Same step counts, prep and pricing; the (B) totals drop by 0.80 / 0.77 / 0.86 (11 / 20 / 28), flat in N. Near term (NT SUM; the NT pair terms stay C10h's), the L3 legacy columns (LB, PG_L3, PGb, MP), K and step counts, and all (A) values are unchanged (checked key by key against the previous file). The pre-C5k FT values are kept in `B_FT_preC5k` (per (B) row; at top level the summaries, the axis ratio and the `A28` compare / crossings with shared-W (A), i.e. the previous headline). The top-level `A_FT_C6cW` summaries stay C6c-W (A) vs pre-C5k (B). New key `C5k` (the per-pair change). `resources.png` panels (b)–(d) and `l3cd.png` (b) use C5k for (B) (the built-PG lines stay legacy); `analysis/l3e7c` panel (b) uses C5k for (B) 28. `analysis/c5ki/c5ki.py` and `analysis/l3i/l3i_totals.py` read the pre-C5k values from `B_FT_preC5k`, so their outputs are unchanged.
>
> N = 4, T-eq to t = 6, Kmax, compiled census ((B): pre-C5k in brackets; (A): shared W, as above):
>
> | case | ε | CD meas | CD unit | CR meas | CR unit | raw K (CD meas) | model census (CD meas) |
> |---|---|---|---|---|---|---|---|
> | (B) 11 walk | 1e-3 | **2.34e8** [2.93e8] | 3.57e8 [4.46e8] | 7.38e8 [9.23e8] | 1.29e9 [1.62e9] | 2.63e8 [3.28e8] | 2.98e8 [3.73e8] |
> | (A) 11 | 1e-3 | **4.31e8** | 6.51e8 | 1.28e9 | 2.22e9 | 5.64e8 | 9.73e8 |
> | (A) 20 | 1e-3 | **3.18e9** | 4.76e9 | 9.21e9 | 1.60e10 | 3.69e9 | 7.90e9 |
> | (B) 20 | 1e-3 | **1.85e9** [2.39e9] | 2.82e9 [3.64e9] | 5.87e9 [7.61e9] | 1.03e10 [1.33e10] | 2.04e9 [2.64e9] | 2.12e9 [2.73e9] |
> | (A) 28 | 1e-3 | **8.61e10** | 1.29e11 | 2.52e11 | 4.37e11 | 9.03e10 | 2.15e11 |
> | (B) 28 | 1e-3 | **6.78e9** [7.88e9] | 1.03e10 [1.20e10] | 2.16e10 [2.51e10] | 3.79e10 [4.40e10] | 7.24e9 [8.41e9] | 7.68e9 [8.96e9] |
> | (B) 11 walk | 1e-2 | **6.30e7** [7.87e7] | 9.60e7 [1.20e8] | 1.97e8 [2.47e8] | 3.45e8 [4.33e8] | 7.06e7 [8.83e7] | 8.03e7 [1.00e8] |
> | (A) 11 | 1e-2 | **1.19e8** | 1.78e8 | 3.46e8 | 6.00e8 | 1.54e8 | 2.68e8 |
> | (A) 20 | 1e-2 | **8.82e8** | 1.32e9 | 2.52e9 | 4.35e9 | 1.03e9 | 2.19e9 |
> | (B) 20 | 1e-2 | **5.03e8** [6.51e8] | 7.66e8 [9.92e8] | 1.59e9 [2.07e9] | 2.79e9 [3.62e9] | 5.55e8 [7.18e8] | 5.77e8 [7.45e8] |
> | (A) 28 | 1e-2 | **2.42e10** | 3.63e10 | 7.00e10 | 1.21e11 | 2.54e10 | 6.03e10 |
> | (B) 28 | 1e-2 | **1.86e9** [2.16e9] | 2.83e9 [3.29e9] | 5.90e9 [6.87e9] | 1.03e10 [1.20e10] | 1.98e9 [2.30e9] | 2.10e9 [2.45e9] |
>
> (B) 11 flagsq (model census), N = 4, ε = 1e-3, CD meas: 2.99e8 [3.73e8].
>
> - (A)/(B) vs N (ε = 1e-3, CD meas, Kmax) at N = 2, 3, 4, 5, 6, 8, 12, 16, 24, 32 (shared-W (A) vs pre-C5k (B) in brackets):
>   - 11 modes: 12.4, 4.4, **1.84**, 1.68, 1.46, 1.45, 0.93, 0.82, 0.72, 0.68 [10.1, 3.5, 1.47, 1.35, 1.17, 1.16, 0.74, 0.66, 0.58, 0.54]. (A) is cheaper from N = 12 on L3's N grid (unchanged); log-interpolated the crossing moves from N ≈ 9.2 to N ≈ 11.2. Clifford+D unit 1.82, Clifford+R 1.73 (unit 1.72) at N = 4; raw K: 2.15 (crossing from N = 8, log-interpolated ≈ 6.6; was 6 / ≈ 5.6); model census: from N = 24 (was 16).
>   - 20 modes: 14.9, 4.5, **1.72**, 1.44, 1.16, 1.01, 0.53, 0.41, 0.29, 0.24 [11.7, 3.5, 1.33, 1.11, 0.90, 0.78, 0.41, 0.31, 0.22, 0.18]. (A) is cheaper from N = 12 under Clifford+D measured (was 6; at ε = 1e-3 Clifford+D unit and Clifford+R from N = 8); log-interpolated ≈ 8.1 (was ≈ 5.5). Clifford+R 1.57 at N = 4; raw K 1.81 (from N = 6, was 5).
>   - 28 modes: 103, 32, **12.7**, 11.0, 9.1, 8.4, 4.9, 4.0, 3.2, 2.85 [89, 28, 10.9, 9.4, 7.8, 7.2, 4.2, 3.4, 2.8, 2.45]; 2.32, 2.06, 1.94, 1.90 at N = 64, 128, 256, 400 (was 2.0, 1.78, 1.67, 1.63). No crossing to N = 400 (any model, either ε, raw K). Per step (δ = 1e-10, CD meas) (A) 28 is cheaper from N = 16 (was 13); NT unchanged (N = 74). Clifford+R ratio at N = 4: 11.7.

> **(A) fault tolerant now uses the shared W (L3i2).** Every FT price of (A) 11 / 20 / 28 (`Teq_*`, `step_*`, `delta_*`, the census fields, `A28`, the ratios and crossings) uses the shared-W step of `analysis/l3i`: per-step census = C6c-W census + N × the l3i per-register change (exactly linear in N; two-qutrit depth + a constant), same step counts, prep and pricing. The l3j compiled-census ratios of (A) 11 are applied to the junction gates as to W (assumption: the junctions are the same kind of controlled phase-reflection steps, but were not compiled; the model census gives the same picture). Near term (NT SUM), all (B) values, the L3 legacy columns (LB, PG_L3, PGb, MP) and the axis rows stay on the C6c W. The C6c-W FT values are kept in `A_FT_C6cW` (per (A) row and per `A28` row; the old summaries and `A28` compare / crossings at top level), and every key that should not change was checked identical to the previous file. Also new: `shared_W` (the per-register change), `A20_over_B20_vsN_CDmeas_Kmax`, `crossing_Kmax_first_N_A_below_B`. `resources.png` panels (b), (c) use the shared W for (A). The (B) values in this block are pre-C5k (see the C5k block above). The sections below (and the notes above) quote the C6c-W (A) values and are kept as the record; at L3's step counts (A) 11 / (B) 11 at N = 4 is now 15.9x (was 24x) under Clifford+D.
>
> N = 4, T-eq to t = 6, Kmax, compiled census (C6c W in brackets):
>
> | case | ε | CD meas | CD unit | CR meas | CR unit | raw K (CD meas) | model census (CD meas) |
> |---|---|---|---|---|---|---|---|
> | (B) 11 walk | 1e-3 | 2.93e8 | 4.46e8 | 9.23e8 | 1.62e9 | 3.28e8 | 3.73e8 |
> | (A) 11 | 1e-3 | **4.31e8** [6.44e8] | 6.51e8 [9.79e8] | 1.28e9 [1.93e9] | 2.22e9 [3.37e9] | 5.64e8 [8.42e8] | 9.73e8 [1.49e9] |
> | (A) 20 | 1e-3 | **3.18e9** [5.29e9] | 4.76e9 [8.01e9] | 9.21e9 [1.56e10] | 1.60e10 [2.72e10] | 3.69e9 [6.15e9] | 7.90e9 [1.36e10] |
> | (B) 20 | 1e-3 | 2.39e9 | 3.64e9 | 7.61e9 | 1.33e10 | 2.64e9 | 2.73e9 |
> | (A) 28 | 1e-3 | **8.61e10** [1.08e11] | 1.29e11 [1.64e11] | 2.52e11 [3.23e11] | 4.37e11 [5.62e11] | 9.03e10 [1.13e11] | 2.15e11 [2.73e11] |
> | (B) 28 | 1e-3 | 7.88e9 | 1.20e10 | 2.51e10 | 4.40e10 | 8.41e9 | 8.96e9 |
> | (B) 11 walk | 1e-2 | 7.87e7 | 1.20e8 | 2.47e8 | 4.33e8 | 8.83e7 | 1.00e8 |
> | (A) 11 | 1e-2 | **1.19e8** [1.77e8] | 1.78e8 [2.69e8] | 3.46e8 [5.25e8] | 6.00e8 [9.15e8] | 1.54e8 [2.30e8] | 2.68e8 [4.11e8] |
> | (A) 20 | 1e-2 | **8.82e8** [1.47e9] | 1.32e9 [2.22e9] | 2.52e9 [4.28e9] | 4.35e9 [7.45e9] | 1.03e9 [1.70e9] | 2.19e9 [3.77e9] |
> | (B) 20 | 1e-2 | 6.51e8 | 9.92e8 | 2.07e9 | 3.62e9 | 7.18e8 | 7.45e8 |
> | (A) 28 | 1e-2 | **2.42e10** [3.03e10] | 3.63e10 [4.59e10] | 7.00e10 [8.96e10] | 1.21e11 [1.56e11] | 2.54e10 [3.18e10] | 6.03e10 [7.66e10] |
> | (B) 28 | 1e-2 | 2.16e9 | 3.29e9 | 6.87e9 | 1.20e10 | 2.30e9 | 2.45e9 |
>
> - (A)/(B) vs N (ε = 1e-3, CD meas, Kmax) at N = 2, 3, 4, 5, 6, 8, 12, 16, 24, 32:
>   - 11 modes: 10.1, 3.5, **1.47**, 1.35, 1.17, 1.16, 0.74, 0.66, 0.58, 0.54 (was 16.4, 5.5, 2.2, 1.95, 1.64, 1.56, 0.94, 0.80, 0.67, 0.61). (A) is cheaper from N = 12 on L3's N grid, as before; log-interpolated the crossing moves from N ≈ 11 to N ≈ 9. Clifford+R: 1.38 at N = 4; raw K: 1.72 (crossing from N = 6, was 8); model census: from N = 16 (was 24).
>   - 20 modes: 11.7, 3.5, **1.33**, 1.11, 0.90, 0.78, 0.41, 0.31, 0.22, 0.18 (was 19.7, 5.9, 2.2, 1.84, 1.47, 1.27, 0.65, 0.48, 0.33, 0.26). (A) is cheaper from N = 6 (was 12), at ε = 1e-2 and 1e-3 and under every compiler; raw K from N = 5.
>   - 28 modes: 89, 28, **10.9**, 9.4, 7.8, 7.2, 4.2, 3.4, 2.8, 2.45 (was 114, 35, 13.7, 11.7, 9.7, 8.8, 4.9, 4.0, 3.1, 2.7); 2.0, 1.78, 1.67, 1.63 at N = 64, 128, 256, 400. Still no crossing to N = 400 (any model, either ε, raw K). Per step (δ = 1e-10, CD meas) (A) 28 is cheaper from N = 13 (was 16); NT unchanged (N = 74).

## Why

L3/L3f priced synthesized rotations with our own c(δ) models:
- LB, a counting heuristic;
- the phase-gradient (PG) estimate;
- MP, BCKW Conj. 29 × 39 T per R;
- the built PG adder.

None is a synthesis compiler. This folder replaces them with published compilers that find Clifford+T approximants.

## Pricing rules

- **Clifford+D** (Clifford + signed ζ₉ diagonals). Exact synthesis by sde peeling. The approximation searches Householder-form approximants of R_Z(θ) = diag(e^{−iθ/2}, e^{iθ/2}, 1), with Frobenius error ε.
  - R_Z, phase-copy fits: 4.5 + 6.36 log₃(1/ε) T (measured gadgets), 6.4 + 9.70 log₃(1/ε) (unitary).
  - Householder reflection, as-found fit: 13.6 + 6.37 log₃(1/ε) (measured), 22.5 + 9.70 log₃(1/ε) (unitary).
  - A D₄-type ζ₉ phase costs 4 T (measured) or 7 T (unitary). This replaces the 39 T assumed in L3. Every ζ₉-type phase diag(1, ζ₉^a, ζ₉^b) with a + b ≢ 0 (mod 3) is D₄^{±1} up to Cliffords.
- **Clifford+R Householder** (Gustafson et al., arXiv:2503.20203): N_R = 3.20 + 10.77 log₁₀(1/ε) R gates per R_Z or reflection, at 4 T (measured) or 7 T (unitary) per R. ζ₉ phases are priced as above.
- **Gate kinds** (from `qnu.resources.ft_counts`):
  - **single-level phase diag(e^{iφ}, 1, 1) → 2 R_Z.** Its spectrum {e^{iφ}, 1, 1} cannot be matched to {e^{−iθ/2}, e^{iθ/2}, 1} by Cliffords and global phase, so one R_Z is not enough. A qubit would need one.
  - general diagonal → 2 R_Z.
  - non-diagonal gate → 3 Householder reflections.
- **Error budget.** δ = ε / (number of synthesized factors). Each factor gets δ in Frobenius norm, which bounds the operator norm. For Householder-form errors, ‖·‖_F = √2 ‖·‖_op exactly, so this is conservative by about 2 T per factor.
- **Check:** at ε = 1e-10 the rules reproduce the paper's 138 / 210 T per R_Z and 460 / 706 T per arbitrary gate.

| T per gate at 1e-10 | R_Z | diagonal (2 R_Z) | arbitrary (3 refl.) |
|---|---|---|---|
| Clifford+D, measured | 138 | 284 | 460 |
| Clifford+D, unitary | 210 | 432 | 706 |
| Clifford+R, measured | 444 | 913 | 1393 |
| Clifford+R, unitary | 776 | 1598 | 2437 |
| built PG (L3f) | – | 477 | 2385 |

## Totals (N = 4, ε = 1e-3, T-equivalents to t = 6)

| case | LB | built PG | **CD meas** | CD unit | CR meas | CR unit | MP |
|---|---|---|---|---|---|---|---|
| (A) 11 | 5.5e8 | 5.3e9 | **1.09e9** | 1.67e9 | 3.3e9 | 5.8e9 | 6.3e10 |
| (A) 11, axis W | – | 1.75e9 | **1.07e9** | 1.60e9 | 3.3e9 | 5.8e9 | – |
| (A) 20 | 2.3e9 | 2.5e10 | **4.6e9** | 7.0e9 | 1.4e10 | 2.4e10 | 2.6e11 |
| (B) 11 walk | 2.9e7 | 1.23e8 | **4.5e7** | 6.9e7 | 1.4e8 | 2.5e8 | 3.6e9 |
| (B) 20 | 1.3e8 | 4.3e8 | **1.85e8** | 2.8e8 | 5.9e8 | 1.0e9 | 1.6e10 |
| (B) 28 | 1.8e8 | 5.8e8 | **2.6e8** | 4.0e8 | 8.3e8 | 1.5e9 | 2.2e10 |

- **Absolute costs.** Clifford+D (measured) lowers (B) by 2.7× and (A) by 4.9× relative to the built PG. The totals end up 1.5× (B) and 2.0× (A) above the counting heuristic LB.
- **(A)/(B) at N = 4 is 24×** under both Clifford+D and Clifford+R, against 43× with the built PG. Clifford+D charges a non-diagonal gate only 1.6× a diagonal (built PG: 5×), so (A)'s non-diagonal frames lose most of their penalty. They are still 83% of (A)'s cost.
- **The axis W stops paying off under Clifford+D.** It swaps 9464 non-diagonal gates per step (28 392 reflections) for 15 140 general diagonals (30 280 R_Z) and 4× the exact T. The (A) total moves from 1.09e9 to 1.07e9, against ÷3.0 under PG.
- **(A)/(B) vs. N** (Clifford+D measured, measured K and K = bN beyond): 94, 33, 24, 9.5, 7.9, 3.9, 2.8, 1.8 at N = 2, 3, 4, 5, 6, 8, 16, 32. (A) does not overtake (B) by N = 32 under any model. LB and the L3 per-unit models reach 1.2 at N = 32.
- **Per step** (δ = 1e-10, Clifford+D measured), (A) 11 / (B) 11 walk = 26.8, 9.0, 6.3, 4.6, 3.8, 2.8, 2.0, 1.6, 1.2, 1.07 at N = 2, 3, 4, 5, 6, 8, 12, 16, 24, 32. Per step, (A) becomes cheaper only from N ≈ 35 (it was N ≈ 19 under the L3 per-unit models).
- **The ranking is model-independent.** Clifford+D and Clifford+R differ by a nearly constant factor of 3.0–3.2 (measured), so the comparisons from L3 hold for both.
- ε = 1e-2, N = 4, Clifford+D measured: (B) 11 1.2e7, (B) 20 4.9e7, (A) 11 3.0e8.

## Compiled census (l3j)

Ratios measured at N = 4 (N = 3 agrees within 5%) and applied at every N; (A) 20 uses (A) 11's and (B) 28 uses (B) 20's ratios; (B) 11 flagsq stays on the model census. Per-gate costs stay on the fits: the compiler's own step model is 2% ((B), delta ~ 4e-10) to 12% ((A), 1.3e-10) higher, because a prescribed delta lands on the next search level.
- **N = 4, eps = 1e-3, Clifford+D measured (unitary), phase-fixed K:** (B) 11 **2.9e8** (4.5e8), (B) 20 **2.4e9** (3.6e9), (A) 11 **6.4e8** (9.8e8), (A) 20 5.3e9. Clifford+R measured: (B) 11 9.2e8, (A) 11 1.9e9. Raw K: (B) 11 3.3e8, (A) 11 8.4e8.
- **(A)/(B) at N = 4 is 2.2x** on 11 modes (2.1x Clifford+R, 2.6x raw K); 2.2x on 20 modes. Against N (11 modes): 16, 5.5, 2.2, 2.0, 1.6, 1.6, 0.94, 0.80, 0.67, 0.61 at N = 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, so the totals cross near N = 11. (B) at N = 8 now uses the measured K_LO = 6.0 instead of the cover 9.2.
- **Per step** at delta = 1e-10, (A)/(B) is 4.9, 3.6, 2.7, 2.3, 1.8, 1.35, 1.15, 0.97, 0.88 at N = 3, 4, 5, 6, 8, 12, 16, 24, 32: crossover near N = 22 (was 35).
- The Turro et al. baseline in `resources.png` (d) is still priced as 2 R_Z per pair.

## Trotter constant: max over all states (l3e6; `*_Kmax` = phase-fixed, `*_Kraw` = raw)

L3 took (B) K at N <= 4 from two hand-picked low-momentum states (l2d LO4 and "mid"). L3e6 ran every state on 11 modes up to N = 5 and on 20 modes at N = 4, and guided samples beyond. Same K definition (err(t = 6)/dt^2), same n = ceil(6 sqrt(K/eps)).
- **K used:** 11 modes measured at N = 3-7, then the bN cover fit (A pf 0.57 N, raw 0.94 N; B pf max(7.2, 1.15 N), raw 3.41 N); N = 2 uses N = 3. 20 / 28 modes: measured at N = 4 ((A) 20: 10.9 / 14.6 from 17 guided states; (B) 20: 23.7 / 28.8 from all states; (B) 28: 105 / 119 from 122 guided states, converged in dt), scaled by K11(N)/K11(4) elsewhere (an assumption).
- **Phase-fixed** removes one global phase per initial state; for (B) about 97% of err_A is such a phase (l3e5). It is the right measure for observables of a fixed initial state, not inside phase estimation.
- **N = 4, eps = 1e-3, Clifford+D measured (unitary), phase-fixed K:** (B) 11 **3.9e8** (5.9e8), (B) 20 **2.7e9** (4.2e9), (A) 11 **1.5e9** (2.3e9), (A) 20 1.4e10. Clifford+R measured: (B) 11 1.2e9, (B) 20 8.7e9, (A) 11 4.5e9. Raw K: (B) 11 4.3e8, (B) 20 3.0e9, (A) 11 2.0e9.
- **(A)/(B) at N = 4 is 3.9x** on 11 modes (3.7x Clifford+R; 4.5x raw), down from 10.5x; on 20 modes 5.0x. Against N (11 modes, CD measured, pf): 32, 10.2, 3.9, 3.4, 2.9, 2.0, 1.4, 1.1, 0.86, 0.74 at N = 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, so (B) becomes the more expensive treatment near N = 20.
- **Near term, eps = 1e-2, N = 4 (SUM gates):** (B) 11 6.7e5, (B) 20 4.2e6, (B) 28 1.3e7; (A) 11 2.7e6 (raw: 7.4e5, 4.6e6, 1.4e7; 3.5e6).

## Side fix

`analysis/l3f/l3f.json` (totals section) was recomputed against the current `analysis/l3/l3.json`; it had been computed before the L3e update (measured K, C10g costs).
- N = 4 changes slightly: (B) 11 is 1.23e8 instead of 1.26e8, and (A)/(B) is 43× instead of 42×.
- N = 16 changes substantially: (B) 11 is 1.49e10 instead of 4.6e9.

## Caveats

- The Clifford+D and Clifford+R rates are fits for R_Z targets, applied per factor. Our rotations were not run through either compiler.
- A diagonal is priced as 2 R_Z, which is an upper bound. A direct search for two-parameter diagonals might do better.
- The 3-reflection rate is the paper's projection from the R_Z fit. The paper measures reflection targets about 6% cheaper end to end.
- Synthesis widths (none for Clifford+D beyond the gadget ancilla) are not in L3's qutrit counts.
