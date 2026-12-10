# Leak-free Trotter evolution for first-quantized identical neutrinos: synthesis

Report of a multi-agent design-and-referee round (2026-12-10): four routes were developed independently, each re-checked by an adversarial referee with its own code, then synthesized. The scripts and outputs of every route and referee are in this directory (`schmidt/`, `contact/`, `alternatives/`, `diagnose/`, `verify_*/`); they are prototypes, not part of the `qnu` package.
Sources: the four routes live in `{schmidt,contact,alternatives,diagnose}`, with the referee's independent checks in `verify_*`. The numbers below come from those runs. Neither repository was modified during the round.

## 1. Diagnosis

Each pair unitary exp(-i dt h_ij) commutes only with P_ij. In the first-order product, the dt^2 interaction error comes entirely from commutators of pairs that share a particle, [h_ij, h_jk].

**Proven, and checked by the referee:** P_A [h_ij,h_jk] P_A = 0, because P_ik flips the sign of the commutator. So the whole dt^2 interaction error of the current scheme is leak. The leak goes only into the mixed-symmetry irreps: [2,1] for N=3, and [2,1,1], [3,1], [2,2] for N=4. It never reaches the fully symmetric irrep [N], because h_ij is zero on pair-symmetric states.

Measured on N=3, 4 modes, no kinetic term, one step at dt = 0.4/0.2/0.1/0.05:
- The leak **norm** per step is 3.76e-4 / 9.41e-5 / 2.35e-5 / 5.88e-6, so it scales as dt^2.
- The task text called these numbers "norm^2". They are norms; the norm^2 per step scales as dt^4.
- At fixed T the accumulated leak norm^2 scales as dt^2. With mu=0.05 and T=1.6 it is 5.4e-4 / 1.4e-4 / 3.4e-5 / 8.5e-6.

No ordering of pair unitaries removes the leak. All 720 orderings for N=4 were checked, including swap networks. That *no* product of pair unitaries can be exactly leak-free is still a conjecture.

## 2. Routes

The "product twirl" (schmidt route) and the "contact factorization" (alternatives route) turned out to be **the same construction**. Both rest on three facts:
- The pair function is a wedge: f(p,q) = (u_p − u_q)/√2.
- The momentum-conservation delta δ(Z) can be written as a Fourier sum over an additive momentum label.
- Each Fourier term is a projector onto the antisymmetric part of a 2-dimensional space T_x·span(u,1).

They differ only in which label they sum over. A single cyclic label needs L = 28 terms on 11 modes, while the rectangular lattice needs V = 45. So the cyclic version needs fewer groups.

Cost below is per step relative to the current pairwise scheme, for N=3 on 11 modes (current step ≈ 3 × 920 = 2760 SUM).

| Route | Leak | (A) | (B) | Model change | Cost per step | Verdict |
|---|---|---|---|---|---|---|
| **R1. Collective twirl / contact factorization.** Kinetic step, then 3L groups B^{⊗N} exp(−iθ Σ_{i<j} D(s_i,s_j)) B^{†⊗N} | **Exact** (proven; leak^2 ≤ 3e-28, ‖[U,P]‖ ≤ 9e-15) | Yes, exact: 84 / 315 / 375 groups on 11 / 28 / 35 modes (L = 28 / 105 / 125, random-search upper bounds) | dE=0: yes, L ≈ 87–91 on 11 modes (≈261–273 groups); impractical on 28/35 modes (L ≤ 1287 / 6217). Gap-clustered dE>0: **proven impossible** (note 1) | None. The flavor projector is dropped, which is exact on Λ^N. Adds 1 flag per particle, plus optional count registers | **Estimates only, no circuits built**: ~10x (schmidt proposer) to 20–50x (alternatives proposer). Pair-phase part is O(N log N) with counters, vs O(N^2) now. Break-even near N ~ 40 (proposer) or 50–70 (referee) | **Confirmed.** Recommended for (A) |
| **R2. Generic Hermitian operator-Schmidt groups** | **Exact** (proven and checked) | Yes: 89 / 327 / 425 groups | Yes, including dE>0: ~103–105 groups on 11 modes, 703–1163 on 28/35 | None | Each group needs a full M×M single-register unitary (O(M^2) gates), so much costlier than R1 | **Confirmed.** Only exact option found for gap-clustered (B) |
| **R3. Contact form on the full Z_{3^n}^2 lattice** (spin lift + QFT, 3 groups per step) | Exact, but for a different model | Only a lattice-Weyl version of (A) | No | **Large:** umklapp, twisted boundary conditions, both helicities, 81–729 modes. Infidelity 0.1–0.8 vs CSY at mu=0.05 (proposer's numbers, not re-verified) | Cheap per step (60–150 gates per pair), but the coupling c = 8μV forces dt down roughly as 1/V | Math confirmed. **Rejected** for this project |
| **R4. Strang + palindromic A_N relabeling twirl** | **Not exact:** dt^3 per step (Strang), ~dt^5 per cycle (twirl) | Yes | Yes | None | Strang at step 2dt ≈ current cost per unit time. The twirl adds 0 gates if any register pair can be addressed | **Refuted as leak-free.** Useful as a zero-cost mitigation |
| **R5. Qubitization/QSP with a permutation-symmetric block encoding** | Exact in the success branch (standard argument) | Yes | Yes | None | Not estimated beyond ~αt queries | Untested; fault-tolerant candidate |
| **R6. Projection onto Λ^N each step / second quantization (Jordan-Wigner) / sorted (CI) registers** | Heralded / exact / exact | Yes | Yes | Jordan-Wigner and CI change the encoding | — | Not pursued: non-unitary, or abandons the qutrit first-quantized encoding |

Note 1: the referee proved, with an integer lattice (Smith normal form) argument, that no diagonal-phase twirl of any period exists for gap-clustered (B). Cases checked: dE = 0.3 and 1.0 on 11 modes, and dE = 1.0 on 12 modes.

**Trotter error of the exact routes.** First order, state error at fixed T, relative to first-order pairwise:
- R2 Schmidt groups: 0.6–1.1x.
- R1 twirl: 1.0–1.6x.
- R1 contact version: 1.8–2.9x. The 2.9x case is the referee's run (N=4, 5 modes, mu=0.5); the proposer had claimed at most 2.5x.

At second order (palindromic Strang), the contact version is within ~1.3x of pairwise Strang. That was checked for N=3 only.

**Largest verified cases:**
- N=3 on the full 11-mode grid for (A), (B, dE=0), and (B, dE=0.3) via R2.
- N=4 on 11 modes for (A) at dt=0.2 only: Schmidt 0.80x and twirl 1.08x the pairwise error, leak^2 ≤ 3e-29.

### Disagreements between designer and referee

- **R1 fault-tolerant cost is undercounted.** The fixed twirl phases T_k (2πk a·3^t / L) and the angles inside the basis change W are generally non-Clifford. They are applied per particle per twirl point every step, so they likely dominate the T-count. Choosing L as a power of 3 might help; nobody has tried it.
- **R1 gate counts are unverified.** The ~10x and 20–50x overheads and the break-even N are guesses. The basis change W, the flags and the counters were never built.
- **R4, twirled first-order cycle:** the proposer said dt^3 per cycle; the referee measured about dt^3.9.
- **R4 at large dt:** the A4 twirl makes the leak *worse* at dt=0.4 (1.53e-3 vs 1.16e-3 for N=4) and helps only 1.5x at dt=0.2. The gain is x7 at dt=0.1 and x57 at dt=0.05. It needs (cycle length)·dt·‖H‖ ≪ 1.
- **R4 cost table:** at equal dt, Strang uses 5/3 (N=3) or 11/6 (N=4) of the first-order pair gates. A fair comparison runs Strang at step 2dt.
- **(B, dE=0) twirl length on 11 modes:** 87 (proposer) vs 91 (referee). Both are random-search upper bounds.
- **R3 "Strang" count:** it is only a true Strang step if the group sequence is also mirrored, which doubles the factor count shown.

## 3. Recommendation

**(A) bare pair term.**
- Use **R1**: the collective twirl groups with the cyclic label (84 groups on 11 modes), in a palindromic second-order step.
- It is exactly leak-free at any dt and reproduces H on the antisymmetric space to ~1e-14.
- It needs no model change and keeps the qutrit first-quantized encoding.
- Until R1 circuits exist, use **R4** (Strang at step 2dt plus the A_N relabeling twirl) as a free mitigation in cost studies, and state clearly that it is *not* leak-free.

**(B) effective H.**
- dE_tol = 0 on 11 modes: R1 works, with about 261–273 groups.
- dE_tol = 0 on 28/35 modes, or any gap-clustered dE>0: no cheap exact route survived. Options:
  - R2 Schmidt groups: exact, but each group needs a dense M×M register unitary.
  - Redefine the energy classes as level sets of an additive single-particle bin, ε(p)+ε(q). This is a model change that needs agreement; after it, R1 applies.
  - Simulate (A) instead, which is the cheaper exact target.
  - An approximate energy filter built from a Fourier sum over kinetic phases is untested conjecture.

**Still open:**
- Real near-term and fault-tolerant gate counts for R1: the basis change W, the T_k angles, the flags and the counters.
- The smallest possible number of permutation-symmetric commuting groups. It lies between SchmidtRank/M ≈ 8–12 and 3L; the current twirl is within ~1.8x of the bound for rank-2 groups.
- How the Trotter error of 3L non-commuting factors grows with N (tested only up to N=4).
- A cost comparison with R5 (qubitization).
- Hardware robustness: synthesis errors that differ between registers can still cause leak.

## 4. Next steps

**Notes (main.tex, sections "Fermi statistics" and "C6").**
- Add a leak lemma:
  - State P_A [h_ij,h_jk] P_A = 0, so the first-order dt^2 interaction error is pure leak.
  - State that the leak never reaches the fully symmetric irrep [N].
  - Fix the norm vs norm^2 wording.
- Add the collective-group construction:
  - G⊗Π_sym = G⊗1 on the antisymmetric space.
  - The wedge identity and the Fourier sum over an additive label.
  - The singlet projector (QQ − XX − YY − ZZ)/4, which gives 3 groups per twirl point.
  - Lemma: [h12,h23] = 0 if and only if h is diagonal in a product basis V⊗V.
- Add the (B) caveats:
  - dE=0 works because the energy label is additive: |p| = a√s with s squarefree, and the √s are linearly independent.
  - The lattice obstruction for gap-clustered classes.
  - The additive-bin redefinition, as a decision for collaborators.
- Say that validation on the full product space must be restricted to the antisymmetric space, because the new generator differs from H by O(1) outside it.

**Code (proposals only; nothing was applied to qnu-circuits).**
- New `qnu/twirl.py`:
  - Find an additive label and cyclic L (port `schmidt/cyclic_twirl.py`).
  - Build the list of groups (basis change B_k, diagonal phase D_k).
  - Check the reconstruction against `H_nunu`.
- `qnu/evolution.py`:
  - Add `trotter_U_collective(order=1|2)`.
  - Project the leak and error tests onto the antisymmetric space.
- Build one twirl point end-to-end and verify it with `sim_sparse`:
  - The basis change W: a rank-2 isometry on the 4-qutrit momentum register, with don't-care codes.
  - T_k as single-qutrit phases.
  - Flag compute and uncompute.
  - The pair-phase layer, in both the pairwise-diagonal and counter versions.
- Costs:
  - Report both the near-term SUM count and the fault-tolerant count per twirl point, including the fixed-angle T_k and W rotations.
  - Then try L as a power of 3, and try to reduce L.
- Benchmarks:
  - N=3 and N=4 on 11 modes: R1 Strang vs pairwise Strang (with and without the R4 twirl), at matched cost with Strang at step 2dt.
  - (B) with dE=0 on 11 modes.
- Optional: a cost sketch for an R5 block encoding that reuses the existing pair-term circuits.