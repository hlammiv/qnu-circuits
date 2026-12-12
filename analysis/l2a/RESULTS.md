# L2a: the (A) circuit at N = 4 against exact evolution

![l2a](l2a.png)

Scripts:
- `l2a.py`: sections `plain`, `run`, `classical`, `compare`, `exact`, `merge`. Results go to `parts/*.json` and then `l2a.json`; state vectors go to `scratch/`, which is not kept.
- `plot.py`: draws `l2a.png/.pdf`.

## Setup

- 11 modes, N = 4, μ = 0.3, δm²₂₁ = 0.3, δm²₃₁ = 1. Total momentum Z = (6, 0); the sector dimension is 1776.
- **Circuit:** the leak-free collective (A) step (`qnu.assembly`, order 2, ordering kg).
  - It uses the C6c W with SUM fusion and has 55 twirl points per step.
  - There are 32 qutrits: 4 × (5 register + 3 pool).
- **State preparation:** the C9d antisymmetrizer for N = 4, plus an optional fixed flavor gate per register.
- **Initial states** (orbitals (1,−1), (1,0), (1,1), (3,0)):
  - eeee;
  - eeμμ;
  - (e+μ)/√2 on every orbital.
- **Runs:** circuit at δt = 0.2 and 0.1; classical collective product at δt = 0.2, 0.1 and 0.05; exact evolution to t = 6.

## Results

**The circuit is the classical product** (Fig. (c)):
- The circuit and the classical collective product agree to ≤ 2.1e-13 at t = 0, 1, …, 6, for both δt.
- The state preparation has error 1.1e-14 and leak 0.
- One full 32-qutrit step (82935 ops) was run on three simulators, and each matches the classical product: the flavor-split simulator to 2.7e-15, and the unsplit `ProductSupportSim` to 3.1e-15 (fast path) and 2.6e-15 (stock path).
  - The plain gate-by-gate sparse simulator needs about 94M rows at N = 4, which is more memory than allowed, so it was not run (`plain full noplain`).
- Leak out of the antisymmetric space stays ≤ 2.0e-14. Register leak is 0.

**Error at t = 6 against exact**, err_A = ‖P_A ψ(6) − ψ_exact(6)‖ (Fig. (a)):

| δt | eeee | eeμμ | (e+μ)/√2 | source |
|---|---|---|---|---|
| 0.2 | 0.054 | 0.042 | 0.052 | circuit |
| 0.1 | 0.0133 | 0.0105 | 0.0129 | circuit |
| 0.05 | 0.0033 | 0.0026 | 0.0032 | classical product (= circuit) |

- The slope in δt is 2.01–2.02, as second order should give.
- The fidelity at t = 6 is 0.998 for δt = 0.2 and 0.99988 for δt = 0.1.
- At δt = 0.1, the electron number per flavor is off by ≤ 4.9e-4, the electron number per mode by ≤ 4.5e-3, and the Loschmidt echo by ≤ 3.0e-3.

**Against the other orderings** (eeee, err_A(6)):
- The (A) pairwise product with the relabeling twirl (L1f) gives 0.082 / 0.021 / 0.0051 at δt = 0.2 / 0.1 / 0.05. **The collective step is 1.5× more accurate** at the same δt, and it does not leak.
- Fig. (a) also shows the (B) circuit (L1c, ΔE_tol = 0.3) at 4.5e-3 / 1.1e-3. That error is measured against evolution under the windowed H_eff, not under (A), so it is a different reference.

## Findings

- **The N = 4 (A) circuit is validated end to end.** Prep, 60 steps and readout reproduce the classical product to 2e-13, with no leak.
- **The Trotter error is the only error.** It scales as δt². Reaching err_A ≈ 1e-2 at t = 6 needs δt ≈ 0.1, which is 60 steps.
- The collective step beats the pairwise ordering by about 1.5× in error at equal δt, on top of being leak-free.
- **The collective step does not conserve total momentum exactly** (found in L2c).
  - Each twirl factor alone changes Z; only the sum over the L points restores Π_Z (`qnu/twirl.py`).
  - The weight outside Z = (6, 0) at t ≤ 6 is 1.9e-4 / 1.1e-5 / 7.1e-7 at δt = 0.2 / 0.1 / 0.05. That is an amplitude of about 25% of err_A, scaling as δt².
  - It is part of the Trotter error and does not grow on top of it. Unlike the antisymmetry leak, it could be removed by measuring Z.
