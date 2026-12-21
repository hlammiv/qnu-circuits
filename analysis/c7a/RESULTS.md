# C7a: model space of the effective Hamiltonian (B)

Reproduce from the `qnu-circuits` root:

```
bash -c 'ulimit -v 2500000; OMP_NUM_THREADS=2 timeout 900 python3 analysis/c7a/census.py --grid 11 28 35 --check --plot'
```

This takes about 1 min. The run is deterministic, and `qnu` is imported read-only.

Files:
- `census.py`: the census, the exact plateau enumeration and the `--check` sanity checks.
- `plot_census.py`: makes the figure from the CSVs.
- `census_{11,28,35}.csv`: the scan. It covers `dE_tol` = 0, 31 log-spaced values from 1e-6 to 1, the points 0.05/0.1/0.2/0.3/0.5, a linear scan up past the largest intra-block spread, and `inf` (bare).
- `plateaus_{11,28,35}.csv`: the exact plateau tables.
- `c7a_census.pdf/.png`: the figure.

Conventions:
- Energies are in units of 2π/L.
- A class "size" counts ordered pair states.
- "Partners" are momentum-changing partners per ordered pair state. Forward/exchange partners {z3,z4} = {z1,z2} are excluded. The definition is the same as `weights.partner_stats`.

## Sanity checks (all pass, `--check`)
- **dE_tol = 0 gives the exact shells.** The partner averages equal `partner_stats(...,'shell')`: 0.165 / 0.663 / 0.255 on the 11 / 28 / 35-mode grids.
- **dE_tol → ∞ gives the bare interaction.** There is one class per Z, the partner averages equal the bare ones (3.27 / 9.89 / 14.05), and `H_eff1(1e6) == H_full` to 1e-12.
- **Rank one.** The bare G restricted to each class is rank one with eigenvalue λ_c. This holds for every class at dE_tol ∈ {0, 0.1, 0.3, 1} (197 / 1053 / 1518 class blocks).
- **Frobenius norm.** The ratio computed from the class λ's equals ‖H_nunu(dE_tol)‖_F / ‖H_nunu(bare)‖_F from the sparse operators, at dE_tol = 0, 0.05, 0.3 and 1.
- **Gap to integrated-out states.** The minimum energy gap is ≥ dE_tol at every scan point (asserted). On a plateau (g_k, g_{k+1}] it equals the upper edge g_{k+1}.

## Findings
- **The class structure is a step function of dE_tol.** It changes only when dE_tol crosses one of the in-block gaps between consecutive distinct energies. Each plateau is a half-open interval (g_k, g_{k+1}], and all plateaus are enumerated exactly (`plateaus_*.csv`).
  - The 11-mode grid has only **12 plateaus** and the 28-mode grid has 18.
  - The 35-mode grid has **118**. Above about 0.02 its plateaus are short: their log10 widths are ≲ 0.03 everywhere above 0.12.
- **Below the smallest gap, (B) is exactly CSY's H^(K).** The smallest gap is **0.178** on the 11-mode grid, 0.064 on the 28-mode grid and 0.0093 on the 35-mode grid. On the 11-mode grid any dE_tol < 0.178 gives exactly H^(K).
- **Above the largest gap, (B) is the bare H.** The largest gap is 1.64 (11 modes), 1.53 (28) and 1.92 (35).
- **Chaining is mild on 11 modes and strong on 35.** This is the ratio of max class width to dE_tol:
  - 11 modes: max width / dE_tol ≤ 1 up to dE_tol ≈ 0.4, and 1.24 at dE_tol = 1.
  - 35 modes: the ratio is 3.5 at dE_tol = 0.3 (width 1.06) and 4.0 at dE_tol = 1.
  - Kept hops can therefore change |z1|+|z2| by several times dE_tol.
- **Sparsity.** At the exact shell, 95% (11 modes) and 93% (35 modes) of the classes contain a single unordered pair, so they have no momentum-changing hop. At dE_tol = 0.3 these fractions are 75% and 49%, and in the bare limit 48% and 20%.
- **Gate-cost proxy.** The number of distinct class λ's (fused at 1e-9) barely changes on 11 modes (12 → 15 → 13 for shell → 0.3 → bare). On 35 modes it is 99 at the shell, a maximum of 128 near 0.3, and 55 bare on 35 modes. It peaks near dE_tol ≈ 0.3, where classes are split most unevenly. Counting only classes with momentum-changing hops ("non-forward classes"):
  - 11 modes: 2 → 6 → 10;
  - 35 modes: 21 → 81 → 49.
- **Retained interaction norm.** This is ‖H_eff1 − H_kin‖_F / ‖H_bare − H_kin‖_F (non-forward part in brackets):

  | dE_tol | 11 modes | 35 modes |
  |---|---|---|
  | 0 | 0.72 (0.40) | 0.41 (0.17) |
  | 0.3 | 0.78 (0.57) | 0.53 (0.40) |
  | 1.0 | 0.86 (0.73) | 0.78 (0.73) |

  The forward/exchange diagonal carries most of the norm.

## Key numbers

The "partners" column gives gap-based classes with the sliding window in brackets. "λ (nf)" is the number of distinct λ over all classes, with the non-forward classes in brackets. "gap_out" is the minimum gap to integrated-out states.

| grid | dE_tol | blocks (λ>0) | mean / max size | singleton frac | max width | partners (window) | λ (nf) | gap_out |
|---|---|---|---|---|---|---|---|---|
| 11 | 0 | 63 (48) | 1.92 / 4 | 0.95 | 0 | 0.165 (0.165) | 12 (2) | 0.178 |
| 11 | 0.3 | 53 (40) | 2.28 / 4 | 0.75 | 0.229 | 0.826 (0.826) | 15 (6) | 0.356 |
| 11 | 1.0 | 38 (32) | 3.18 / 8 | 0.58 | 1.236 | 2.48 (2.08) | 15 (10) | 1.185 |
| 11 | bare | 33 (27) | 3.67 / 10 | 0.48 | 2.472 | 3.27 | 13 (10) | – |
| 28 | 0 | 342 (302) | 2.29 / 8 | 0.82 | 0 | 0.663 | 23 (9) | 0.064 |
| 28 | 0.3 | 270 (234) | 2.90 / 8 | 0.58 | 0.472 | 1.64 (1.56) | 28 (18) | 0.343 |
| 28 | 1.0 | 135 (123) | 5.81 / 20 | 0.41 | 2.828 | 7.70 (4.66) | 21 (16) | 1.172 |
| 28 | bare | 105 (93) | 7.47 / 28 | 0.34 | 4.0 | 9.89 | 16 (13) | – |
| 35 | 0 | 589 (542) | 2.08 / 5 | 0.93 | 0 | 0.255 (0.255) | 99 (21) | 0.0093 |
| 35 | 0.054 | 534 (495) | 2.29 / 6 | 0.84 | 0.064 | 0.633 (0.607) | 108 (36) | 0.060 |
| 35 | 0.3 | 314 (299) | 3.90 / 16 | 0.49 | 1.058 | 3.74 (2.84) | 125 (81) | 0.314 |
| 35 | 1.0 | 164 (156) | 7.47 / 30 | 0.29 | 4.0 | 11.0 (6.96) | 83 (64) | 1.036 |
| 35 | bare | 121 (113) | 10.12 / 32 | 0.20 | 6.246 | 14.05 | 55 (49) | – |

The Z-block counts are 33 / 105 / 121, of which 6 / 12 / 8 are null.

Class-size histograms (ordered pair states: count):
- **11 modes, dE_tol = 0:** {1:10, 2:50, 3:1, 4:2}
- **11 modes, dE_tol = 0.3:** {1:10, 2:30, 3:1, 4:12}
- **11 modes, bare:** {1:5, 2:11, 3:2, 4:4, 5:3, 6:4, 7:1, 8:2, 10:1}
- **35 modes, dE_tol = 0:** {1:30, 2:519, 3:4, 4:35, 5:1}
- **35 modes, dE_tol = 0.3:** {1:10, 2:143, 3:9, 4:70, 5:6, 6:35, 7:6, 8:17, 9:4, 10:8, 14:4, 16:2}
- **35 modes, bare:** sizes run up to 32, with mean 10.1.

## Plateau table, 11-mode grid (exact)

| k | dE_tol range | log10 width | blocks | max width | partners | λ (nf) | ‖·‖ kept |
|---|---|---|---|---|---|---|---|
| 0 | [0, 0.178] | – | 63 | 0 | 0.165 | 12 (2) | 0.72 |
| 1 | (0.178, 0.229] | 0.11 | 57 | 0.178 | 0.562 | 14 (4) | 0.73 |
| **2** | **(0.229, 0.356]** | **0.19** | 53 | 0.229 | 0.826 | 15 (6) | 0.78 |
| 3 | (0.356, 0.408] | 0.06 | 51 | 0.356 | 0.893 | 15 (7) | 0.78 |
| 4 | (0.408, 0.472] | 0.06 | 45 | 0.764 | 1.42 | 16 (8) | 0.80 |
| 5 | (0.472, 0.650] | 0.14 | 44 | 0.764 | 1.52 | 16 (9) | 0.80 |
| 6 | (0.650, 0.828] | 0.11 | 41 | 0.828 | 1.92 | 16 (10) | 0.82 |
| **7** | **(0.828, 1.185]** | **0.16** | 38 | 1.236 | 2.48 | 15 (10) | 0.86 |
| 8 | (1.185, 1.236] | 0.02 | 37 | 1.657 | 2.64 | 15 (10) | 0.87 |
| 9 | (1.236, 1.414] | 0.06 | 35 | 1.657 | 2.78 | 15 (11) | 0.88 |
| 10 | (1.414, 1.644] | 0.07 | 34 | 2.065 | 3.17 | 14 (10) | 0.97 |
| 11 | (1.644, ∞) | – | 33 | 2.472 | 3.27 | 13 (10) | 1 |

The other grids are in `plateaus_28.csv` and `plateaus_35.csv`.

- **28 modes.** The widest non-trivial plateaus are:
  - (0.064, 0.178], 0.44 decades;
  - (0.243, 0.343], 0.15 decades, which contains 0.3;
  - (0.828, 1.172], 0.15 decades, which contains 1.
- **35 modes.** The widest non-trivial plateaus are:
  - (0.0093, 0.0198], 0.33 decades. It adds only 2 classes over the exact shell.
  - (0.0485, 0.0596], 0.09 decades.
  - Above that, every plateau is under 0.06 decades.
  - 0.3 lies in (0.294, 0.314], at its log centre (0.304).
  - 1.0 lies in (0.971, 1.036], at its log centre (1.003).

## Recommended dE_tol for physics runs
1. **dE_tol = 0** (exact shell = CSY H^(K)). This is the baseline. On the 11-mode grid it covers every dE_tol < 0.178.
2. **dE_tol = 0.3 (main near-resonance choice).**
   - On 11 modes it sits in the widest non-trivial plateau, (0.229, 0.356]. It gives 0.83 partners per state, 5× the shell value, and keeps chaining below dE_tol: the max width is 0.229.
   - It is the same value as the notes' old window, so the numbers stay comparable.
   - On 28 and 35 modes it sits mid-plateau.
   - Every integrated-out state is at least 0.31 to 0.36 away.
   - It requires ω = 2Nμ ≪ 0.3, i.e. μ ≪ 0.075 for N = 2.
3. **dE_tol = 1.0 (interpolating point).** It is mid-plateau on all three grids: (0.83, 1.18] on 11 modes. It recovers about 75% of the bare non-forward partners on 11 and 35 modes, and 86% / 78% of the bare interaction norm. It violates dE_tol ≪ 2π/L, so treat it as a check of the interpolation toward (A), not as a controlled (B).
4. **Bare limit** (dE_tol > 1.92 covers all grids), which equals (A).
5. *(Optional, 35 modes only)* **dE_tol = 0.054**, mid-plateau in (0.048, 0.060]. It is the smallest tolerance that clearly enlarges the shell on 35 modes: 0.63 partners vs 0.25. On 11 modes the same value is identical to the exact shell.

## Discrepancies with, and notes on, the existing text in `main.tex`
- **The bare averages are reproduced.** The notes give 3.3 / 9.9 / 14.1; the census gives 3.27 / 9.89 / 14.05. The exact-shell value 0.17 is also reproduced (0.165).
- **Window ΔE ≤ 0.3 → 0.83.** On 11 modes, gap-based classes at dE_tol = 0.3 give **the same 0.826**, because the max class width there (0.229) is below 0.3. On larger grids they differ: chaining makes the gap-based count higher than the window (28 modes: 1.64 vs 1.56; 35 modes: 3.74 vs 2.84; at dE_tol = 1 on 35 modes: 11.0 vs 6.96).
- **"3 (6) distinct controlled-rotation angles".** This count of distinct non-forward |g| (rounded to 1e-6) is reproduced exactly: 3 at the shell and 6 at 0.3.
  - For the rank-one (Z, class) circuit, however, the relevant count is **distinct class λ**: 12 (shell) and 15 (0.3) on 11 modes.
  - Restricted to classes with momentum-changing hops, it is 2 and 6.
  - On 35 modes it is 99 / 125 (21 / 81).
- **Possible error in the notes.** The notes say, at the end of the (B) paragraph, that "the first-order term commutes with the free kinetic energy". This holds **only at dE_tol = 0**. For dE_tol > 0 a kept hop changes |z1|+|z2| by up to the max class width: 0.23 at dE_tol = 0.3 on 11 modes, and 1.06 on 35 modes. So [H_eff1, Σ|z|] ≠ 0.
  - One option is to split H_kin into the class-mean energy, which commutes, plus a residual bounded by the class width.
  - The other is to state the Trotter error between H_kin and the kept hops.
- **The constraint ω ≪ dE_tol ≪ 2π/L is tighter than it looks on small grids.** On 11 modes, every dE_tol below 0.178 is exactly H^(K). The non-trivial near-resonance regime is therefore only 0.18 < dE_tol ≲ 0.4.

## LaTeX snippet (to replace the C7a task box)

```latex
\paragraph{Model space for (B).}
The gap-based class structure is a step function of $\Delta E_{\rm tol}$: it changes
only when $\Delta E_{\rm tol}$ crosses one of the in-block gaps between consecutive pair
energies, which gives 12, 18 and 118 plateaus on the 11-, 28- and 35-mode grids
(Fig.~\ref{fig:c7a}, Table~\ref{tab:c7a}).
\begin{itemize}\setlength{\itemsep}{0pt}
  \item Below the smallest in-block gap ($0.178$ on 11 modes, $0.0093$ on 35) (B) is
        exactly $H^{(K)}_{\nu\nu}$; above the largest ($1.64$, $1.92$) it is the bare $H_{\nu\nu}$.
  \item Every integrated-out state lies at least the plateau's upper edge
        ($\geq\Delta E_{\rm tol}$) away, and each $(\mathbf Z,\text{class})$ block is rank one
        (both checked on every class).
  \item At $\Delta E_{\rm tol}=0.3$ the 11-mode grid has $0.83$ momentum-changing partners
        per state, the same as the sliding window, because the widest class ($0.23$) is narrower
        than $\Delta E_{\rm tol}$; on 35 modes classes chain up to a width of $1.06$ and give $3.7$ (window: $2.8$).
  \item The number of distinct class $\lambda$ (controlled-rotation angles) varies only
        between $12$ and $16$ on 11 modes and between $55$ and $128$ on 35 modes, peaking near
        $\Delta E_{\rm tol}\simeq0.3$.
  \item Because kept hops change $|\mathbf z_1|+|\mathbf z_2|$ by up to the class width, the
        first-order term commutes with $H_{\rm kin}$ only at $\Delta E_{\rm tol}=0$.
\end{itemize}
We use $\Delta E_{\rm tol}=0$, $0.3$ (the widest non-trivial 11-mode plateau,
$(0.229,0.356]$), $1$ (mid-plateau on all grids) and the bare limit.
\begin{table}[h]\centering\small
\begin{tabular}{cc|ccccc}
grid & $\Delta E_{\rm tol}$ & blocks & mean/max size & partners & distinct $\lambda$ & $\|H_{\nu\nu}^{\rm eff}\|/\|H_{\nu\nu}\|$\\\hline
11 & 0    & 63  & 1.9/4   & 0.17 & 12  & 0.72\\
11 & 0.3  & 53  & 2.3/4   & 0.83 & 15  & 0.78\\
11 & 1    & 38  & 3.2/8   & 2.48 & 15  & 0.86\\
11 & bare & 33  & 3.7/10  & 3.27 & 13  & 1\\\hline
35 & 0    & 589 & 2.1/5   & 0.25 & 99  & 0.41\\
35 & 0.3  & 314 & 3.9/16  & 3.74 & 125 & 0.53\\
35 & 1    & 164 & 7.5/30  & 11.0 & 83  & 0.78\\
35 & bare & 121 & 10.1/32 & 14.05& 55  & 1
\end{tabular}
\caption{$(\mathbf Z,\text{class})$ census of (B). Sizes count ordered pair states;
partners are momentum-changing (non-forward) partners per state.}\label{tab:c7a}
\end{table}
\begin{figure}[h]\centering
\includegraphics[width=\linewidth]{c7a_census.pdf}
\caption{Model-space census vs.\ $\Delta E_{\rm tol}$ (exact step functions). Dotted
verticals: recommended $\Delta E_{\rm tol}=0.3,1$.}\label{fig:c7a}
\end{figure}
```

## Sliding window and exact-shell partners (`window_partners.py`)

`window_partners.json` / `.out`:
- A sliding window (keep G[D', D] iff |E_D' − E_D| ≤ dE) is not positive semidefinite: the first negative eigenvalue on a 0.05-step dE scan appears at dE = 0.45 / 0.25 / 0.05 on 11 / 28 / 35 modes (min eigenvalue −0.08 / −0.14 / −0.15 of the largest λ_Z). The gap partition is block diagonal in classes, hence PSD.
- Exact-shell (dE_tol = 0) non-forward partners per pair state: 0.165 on 11 modes, of which 0.132 (80%) are z_y → −z_y reflections and the rest have zero weight (|f|² product 0); 28 modes 0.663 (31% y-, 25% x-reflections, 42% other square symmetries); 35 modes 0.255 (54% y-reflections).
