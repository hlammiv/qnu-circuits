# trace: derived values from stored outputs

`values.py` reads committed outputs (and does a few small recomputations
with `qnu`). It writes one entry per derived value to `values.json`
(value, source, check) and a one-line summary per key to `values.out`.
Each line starts with `ok` or `FLAG`. `FLAG` means the value does not match
the reference figure stored in that entry's `check.expected`. Both figures
are kept.

Run from the repo root (about 2 s, under 100 MB):

    python3 analysis/trace/values.py

Nothing here needs a long run.

| key | value | source |
|---|---|---|
| c7c.mass_norm_vs_class_gaps | norm H_mass 0.724 (N=2), 1.077 (N=3); 11-mode class gaps 0.178-0.408 | c7c/structure.json, c7a/plateaus_11.csv |
| c10f.err_ratio_per_unit_zmax | 2D flux 1.3-3.1x per unit zmax | c10f/c10f.json |
| c10f.zmax3_to_4_flux_N3 | 1.795 (mu 0.05), 3.049 (mu 0.3) | c10f/c10f.json |
| c10.W_sum_per_M2 | 2D 2.51-2.91, 3D 2.33-3.33; 3D/2D full W 2.08x (W only), 1.91x (FT), 1.56x per M^2 | c10/c10.json, c10i/c10i.json |
| c1a.adder_physics_case | native 30/27, exact Clifford+T 75/53 (T 72/44); BCRS native 38/33 pp, P9 160/141 pp (T 120/105); 1 ancilla | recomputed: qnu.arith, qnu.arith_bcrs, qnu.resources |
| c9d.insertion_vs_mergesort | crossing N 27.95 (SUM), 29.8 (T) at L=5; 16.8 / 17.4 at L=7 | c9d/antisym_n.json, c9/c9_costs.out |
| c9.minus_state | success 2/3, overlap 1, ord_9(2) = 6; prep class "other" | recomputed: qnu.antisym, qnu.resources |
| c4.distinct_lambda_stable | counts the same at every tolerance (12 grid/treatment pairs) | c4/summary.csv, c4/blocks_*.csv |
| c3.multiplexed_ft | T formula matches all rows; ancillas L+2 (built 2n=4: L+2n+1) | c3/c3_counts.out; recomputed qnu.flavor |
| c6d.groups_per_order2_step | L = 28, 55 points, 165 groups | c6d/c6d.json |
| c6h.B0_collective_count_vs_pairwise | crossing N 18.6 (log interp.), first grid N 24 | c6h/c6h.json |
| l3cd.A20_census_split_fix | new/old 1.072 (N=4), 2.322 (N=32); old 2.626e9 / 1.109e11 | recomputed l3cd; l3/l3.json, l3cd/l3cd.json |
| l2a.kg_vs_pairwise_N4 | 1.52x (relabeled), 1.294x (layers-cyclic, dt 0.1), 1.54x (lex) | l2a/l2a.json, l1f/leak_bound.json, c6e2/c6e2.json |
| c6e3.eps_star_det_N2_dt0.1 | 4.93e-5 (angle), 5.28e-5 (unitary) | c6e3/c6e3.json |
| l1i3.K9_time_extrapolation | 5.1e6-3.3e7 s if growth factor squares; 2.4e4-1.0e5 s if constant | l1i3/results.jsonl |
| l3.flagsq_minus_walk_T | 108 / 144 (= 36 N) | l3/l3.json |
| l3.pair_term_share_of_SUM | 98.1-99.3 % | c10h/c10h.json, l2d/l2d.json |
| l3.commutator_bound_over_empirical | 42.8-557 | l3/l3.json |
| l3e.product_space_sector_N8 | 2.73e10 amplitudes (4,156,208 x 3^8) | recomputed qnu.grid; l3e2/l3e2.json |
| l2c.Z_nonconservation | weight slope 4.03; sqrt(weight)/err_A 0.25-0.27 | l2c/l2c.json, l2a/l2a.json |
| l2c.S_rel_err_dt0.2 | 0.39 / 0.22 / 0.32 % | l2c/l2c.json |
| l5.trotter_error_mode_occupation | 0.120 (dt 0.4), 0.0299 (dt 0.2) | l5/l5.json |
| l5.post_selection | raw 0.118-0.567; PS max 0.057 / 0.037 / 0.099 (s 1e-4 / 3e-4 / 1e-3); accept/F 0.53-0.59 (s <= 3e-4) | l5/l5.json |
| l5.hardware_estimate | 18 qutrits, 1108 gates, 519.7 us, 29.9 errors; 4-mode gain 3.2x | l5/l5.json |
| l5.hardware_requirements | s=1e-3: p2 2.7e-5, T1/t2q 1.03e5; F(15) >= 1/2 needs s <= 3.5e-4 | l5/l5.json, l5/decay_fit.json |
| l3cd.per_step_crossing_C6cW_preC5k | first N 23, log interp. 22.3 | recomputed l3cd, derived; l3cd/l3cd.json |
| l3cd.A28_over_B28_steps | **FLAG** 3.33-3.96 (N=4-6, N>=12); 4.82 (N=8); 5.78 (N=2,3) | l3cd/l3cd.json |
| l3f.phase_gradient_vs_cliffordD | 24b-51 law; b=22; 477 / 2385 T; 1.682 / 5.18 | l3f/l3f.json, l3cd/l3cd.json |
| l3j.compiled_levels | **FLAG** levels 6-14; level 6 hit by 1/35 rz_A, 2/14 refl_A, 27/34 multi-reflection at 1e-4 | l3j/l3j.json |
| l3j.compiled_over_fit | **FLAG** rz_A +28.7 % at 1e-4; 0.958-1.043 from 1e-8 (both signs); one refl_B target +22 % at 1e-8 | l3j/l3j.json |
| l3j.step_model_over_fit_totals | 1.029-1.17 | l3j/l3j.json |
| l3j.reflection_over_RZ | 1.023-1.152 | l3j/l3j.json |
| l3j.multi_reflection_gates | compiled T = 0.844 x model | l3j/l3j.json |
| l4.mode_entropy_over_haar | **FLAG** (A) 0.863-0.924; forward 0.865-0.918 (min at N=8 rounds to 0.86) | l4/l4.json |
| l4.forward_above_logN | from N = 4 | l4/l4.json |
| l4.one_body_S_saturation | 2.78-2.92; excess 0.30-0.99 | l4/l4.json |
| l4.flavor_part_speedup | **FLAG** median ratio 1.12-2.98 (mu 0.3, N=3-7); per state 0.60-2.98; all mu 0.67-3.66 | l4/l4.json |
| l4x.shell_and_cut_fractions | **FLAG** x1 0.948-1.008; 5 cuts 0.903-1.015; random-cut medians 0.853-0.970 (19 cuts at N=4,5); sigE shell lower (x1 0.90-0.99) | l4x/l4x.json |
| l4x.random_states | 12 states per N; medians 0.915-0.952 | l4x/l4x.json |
| l4x.B03_vs_A_mu0.05 | **FLAG** x1 late window max 0.337; t in [100,200] 0.675; other cuts 0.56; N = 4-6 only | l4x/l4x.json |
| l4x.g20_emu | Haar 0.727-0.860; shell N=6 0.928 (narrow), 0.878 (sigE) | l4x/l4x.json |

Paths in the source column are relative to `analysis/`. The full sources
and reference figures are in `values.json`.
