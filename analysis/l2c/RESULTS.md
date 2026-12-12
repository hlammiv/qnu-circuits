# L2c: one-body entanglement entropy at N = 4 (A)

![l2c](l2c.png)

*(a) CSY one-body entropy S(ρ⁽¹⁾): exact (lines) and the assembled (A) circuit at δt = 0.2 (circles). (b) Exact kinetic part S(ρ⁽¹⁾ᴷ) (dashed) and flavor part S⁽¹⁾ᴬᶠ = S − S_K (dash-dot). (c) max over t = 1..6 of |S − S_exact| (filled) and |S⁽¹⁾ᴬᶠ − exact| (open) against δt.*

Scripts:
- `l2c.py`: sections `exact`, `states [--scratch DIR]`, `merge`. Results go to `parts/*.json` and then `l2c.json`.
  - `states` reads the L2a state files (`circ_c6c_<dt>_t<t>.npy`, `cl_<dt>_t<t>.npy`), which are not kept. They are saved only at t = 0, 1, …, 6.
- `plot.py`: draws `l2c.png/.pdf`.
- Library: `qnu/observables.py` (`one_body_rdm`, `one_body_rdm_fock`, `entropies`), tested in `tests/test_observables.py`.

## Definition (CSY, arXiv:2404.16690 Sec. 4)

- ρ⁽¹⁾ᵢⱼ = ⟨b†ⱼ bᵢ⟩ / N over the 33 single-particle states (3 flavors × 11 modes); trace 1. Natural logarithms are used throughout.
- S = S(ρ⁽¹⁾) (CSY eq:ee1), the entanglement of one neutrino with the other N − 1.
- S_K = −Σₘ (Nₘ⁺/N) log(Nₘ⁺/N) is the kinetic part, with flavor traced out (CSY eq:ek1). The flavor part is S⁽¹⁾ᴬᶠ = S − S_K.
- S_F = S(Σₘ ρ⁽¹⁾(m)) has momentum traced out (CSY ρ⁽¹⁾ᶠ). The per-mode flavor entropies S(ρ̄⁽ᵐ⁾) are stored in `l2c.json`.
- S is computed from the full 33 × 33 matrix. CSY's block form (momentum-diagonal) is exact for the exact states.
- A Slater determinant has S = log N = 1.386, not zero. All three L2a initial states are Slater determinants.
- Two independent routes give the same γ for the exact states (difference 8.9e-16 at t = 0..6):
  - first-quantized, a partial trace of the product-space vector;
  - Fock, from sector occupations with fermionic signs.

## Results

**Exact entropy** (11 modes, sector Z = (6, 0), dim 1776, t ≤ 6):
- All three states start at log 4 = 1.386. The ceiling is log 33 = 3.50.
- eeee: S peaks at 2.258 (t = 1.75), with S(6) = 2.126.
- eeμμ: S peaks at 2.985 (t = 3.5), with S(6) = 2.917.
- (e+μ)/√2 orbitals: S peaks at 2.262 (t = 1.75), with S(6) = 2.146.
- The kinetic part carries almost all of the growth.
  - The flavor part S⁽¹⁾ᴬᶠ at t = 6 is 0.022 (eeee), 0.739 (eeμμ) and 0.052 ((e+μ)/√2).
  - Only the mixed-flavor state eeμμ builds real flavor entanglement on this time scale.

**Circuit vs exact** (Fig. (a), (c)):
- The circuit entropies equal the classical collective product to ≤ 6.2e-13 at both δt. This is expected, because the states agree to 2e-13 (L2a).
- max over t of |S − S_exact|, for the states eeee / eeμμ / (e+μ)/√2:
  - δt = 0.2 (circuit): 8.7e-3 / 6.6e-3 / 7.2e-3, about 0.4% of S;
  - δt = 0.1 (circuit): 2.2e-3 / 1.7e-3 / 1.9e-3;
  - δt = 0.05 (classical product): 5.7e-4 / 4.1e-4 / 4.7e-4.
  - The fitted slope over δt is 1.97 / 2.00 / 1.97, which is second order, as in err_A of L2a.
- The flavor part has a smaller error.
  - max |ΔS⁽¹⁾ᴬᶠ| at δt = 0.2 is 9.2e-5 / 1.9e-3 / 1.9e-4.
  - max |ΔS_F| at δt = 0.2 is 7.4e-5 / 3.3e-4 / 1.6e-4.
  - All slopes lie between 2.0 and 2.25.
  - The entropy error is mostly kinetic (S_K).
- γ of every circuit and classical state has eigenvalues in [−3e-16, 1] (Pauli), and the norm deviates from 1 by ≤ 1e-11.

**Total momentum is conserved only to O(δt²) by the collective step:**
- The circuit and classical states have weight outside the Z = (6, 0) sector of up to:
  - 1.9e-4 at δt = 0.2;
  - 1.1e-5 at δt = 0.1;
  - 7.1e-7 at δt = 0.05.
- Their ρ⁽¹⁾ has momentum-off-diagonal elements of norm up to 1.8e-3, 4.4e-4 and 1.1e-4 at the same δt.
- The exact states have none (0).
- This is consistent with the twirl construction, where only the sum over the L twirl points restores the momentum projector. It is not checked further here.
