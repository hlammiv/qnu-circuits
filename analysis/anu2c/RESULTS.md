# ANU2c: fewer than 12 groups for the νν̄ pair operator

`groups.py`. The question is whether the pair operator O = (|s⟩⟨s|)^{T₂} ⊗ F_νν̄ on (V ⊗ flavor)^{⊗2} can be written with fewer than the 12 product-diagonal groups of ANU2.

## Setup

- One group = a local unitary U_g on the 6-dim V ⊗ flavor space (ν side; ν̄ side conj U_g, as in ANU2) and a real diagonal in the basis {u_a ⊗ conj u_b}.
- Bound: the traceless part of O has operator Schmidt rank 35, and one group spans at most 5 traceless local directions, so G ≥ 7.
- 7 groups with *orthogonal* local Cartan subalgebras would be 7 mutually unbiased bases in dimension 6, which are believed not to exist. The groups need not be orthogonal, so the search allows any U_g.
- For fixed {U_g} the diagonals come from linear least squares. The search minimizes the residual over the unitaries: analytic Riemannian gradient (the least-squares coefficients are optimal, so only the explicit dependence on U_g counts), descent with Armijo backtracking, random restarts.
- Entangled U_g are two-qutrit gates on (flag, flavor) per register and are not Clifford in general, so a solution with fewer groups trades O(N²) pair diagonals for O(N) non-Clifford frames per group. That trade is priced only after a solution exists.

## Checks so far (`parts/known.json`)

- ‖O‖_F = 2.449. The 12 ANU2 product groups give residual 4e-15.
- Dropping one qutrit MUB (9 groups) leaves 0.707, dropping one qubit basis (8 groups) leaves 1.225. So no product subset works.
- Gradient: analytic against central differences, agreement to 1e-8.
- Short runs: G = 12 from a random start reaches 0.158 in 200 iterations (49 s, 90 MB). Plain descent therefore needs a few thousand iterations per start. G = 7 with the earlier finite-difference version: 1.41 after 3 iterations (not meaningful).

## Staged (not run)

    for G in 7 8 9 10 11 12; do for s in 0 1 2; do
      python3 analysis/anu2c/groups.py search $G 4 3000 $s; done; done

Each start is about 12 min on one core at 3000 iterations, and a few MB. G = 12 is the control: it must reach about 0.
