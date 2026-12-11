# Literature review: neutrino quantum simulation and the first-quantized antisymmetry leak

Review of 2026-12-10, done with web reads of arXiv abstract and HTML pages. Every arXiv id was checked on its abstract page. Entries marked "unverified" are taken from search summaries, not the paper text.

**The issue.**
- In first quantization, N identical fermions are N particle registers, and the physical states form the antisymmetric subspace.
- The Hamiltonian sum_{i<j} h_ij preserves that subspace. A Trotter product over pairs does not when h_ij is not diagonal in a common single-particle basis.
- For N >= 3 the product leaks at the Trotter-error order (see `RESULTS.md` and `design_round/REPORT.md`).

## Bottom line

**No published neutrino quantum-computing approach has the leak today.** Each one avoids it for one of three reasons:
1. **Fixed momentum labels** (forward scattering). The neutrinos are distinguishable, and the pair gate is a flavor SWAP.
2. **Second quantization** (CSY; Froustey et al. 2026). Antisymmetry is built into the occupation basis.
3. **No product formula on the device** (annealers, quantum-assisted or hybrid evolution).

The leak appears when the per-neutrino encodings (one qubit or qutrit per neutrino) are extended with momentum registers to go beyond forward scattering, and the pair terms are then exponentiated one pair at a time. That is the setting of this project.

We found no exactly permutation-invariant product formula for flavor- or spin-dependent pair terms, like the collective twirl of `RESULTS.md`, in either the neutrino or the general first-quantized literature. The two closest papers were read in full (Sec. 2a).

## 1. Neutrino quantum-computing papers

**Why the forward-scattering pair term is safe.** For two flavors, sigma_p . sigma_q = 2 P_pq - 1, where P_pq swaps the flavors of neutrinos p and q. For three flavors, lambda_p . lambda_q = 2 P_pq - 2/3, the same structure. Two facts follow:
- Neutrinos with fixed momentum labels are distinguishable, so the flavor register has no antisymmetry constraint.
- exp(-i theta P_pq) is a pure phase on the fully symmetric and fully antisymmetric sectors, so a pairwise product of these gates cannot leak out of either sector.

**Columns.** "Now" means the leak applies to the paper as published. "Scaled / non-fwd" means it would apply after adding momentum registers in the same encoding and Trotterizing pair by pair.

| Paper | arXiv | Model | Encoding | Method | Largest system | Now | Scaled / non-fwd |
|---|---|---|---|---|---|---|---|
| Hall, Roggero, Baroni, Carlson, PRD 104, 063009 (2021) | 2102.12556 | forward, 2 flavors | qubit per neutrino | pairwise Trotter, swap network | N=4, IBM | no | yes |
| Yeter-Aydeniz, Bangar, Siopsis, Pooser, QIP 21, 84 (2021) | 2104.03273 | forward | qubit per neutrino / bin (unverified) | QLanczos; Trotter | small, IBM (unverified) | no | yes |
| Illa, Savage, PRA 106, 052605 (2022) | 2202.12340 | forward | qubit per neutrino; annealer clock | no Trotter | 4, D-Wave | no | no product formula |
| Amitrano et al., PRD 107, 023007 (2022) | 2207.03189 | forward, 2 flavors | qubit per neutrino | 2nd-order Trotter vs QSP | N=4, Quantinuum (unverified) | no | Trotter: yes; QSP: no |
| Illa, Savage, PRL 130, 221003 (2023) | 2210.08656 | forward, 2 flavors | qubit per neutrino | Trotter pair circuits | N up to 12, Quantinuum | no | yes |
| Siwach, Harrison, Balantekin (2023) | 2308.09123 | forward, time-dependent | qubit per energy bin | Trotter + KAK; quantum-assisted | N=4, simulator | no | Trotter part: yes |
| Chernyshev (2024) | 2405.20436 | forward, 3 flavors | annealer (unverified) | annealing eigensolver | small, D-Wave | no | no product formula |
| Turro, Chernyshev, Bhaskar, Illa, PRD 111, 043038 (2025) | 2407.13914 | forward, 3 flavors | qutrit per neutrino; qubit version | pair SU(9) gate (4 CX-type), Trotter | N up to 8, IBM and Quantinuum | no | **yes** (qutrit flavor ⊗ momentum) |
| Spagnoli et al., PRD (2025) | 2503.00607 | forward, 3 flavors | qubit pairs and qutrits | optimized Trotter | N=2, IBM and AQT | no (its "leakage" is into the unused 4th qubit state) | yes |
| Tripathi, Joshi, Rajpoot, Shukla, QIP 25, 163 (2025) | 2508.11610 | forward | qubit per neutrino | Trotter | N=2, 3, IBM | no | yes |
| Bleau, Ilic, Kopp, Rahaman, Yu (2026) | 2604.07452 | forward, single angle | Dicke (collective-spin) registers | 2nd-order Trotter between beams | 7+7 in 3 qubits, IBM | no (fixed spin irrep) | encoding cannot change momentum |
| Bleau, Ilic, Kopp, Rahaman, Yu (2026) | 2611.08595 | forward, bipolar | Dicke + sum register | 2nd-order Trotter, multiplexers | 3+3 on IBM; classical > 10^6 | no | as above |
| Heimsoth, Balantekin, Siwach, PRD 114, 043055 (2026) | 2605.01099 | forward, 3 flavors | qutrits | quantum-assisted | unverified | no | only via the ansatz |
| Cirigliano, Sen, Yamauchi, PRD 110, 123028 (2024) | 2404.16690 | **full, non-forward** | second quantization | classical exact | N ≤ 10 | n/a | no |
| Froustey, Rrapaj, Liu, Li, Iancu, Cirigliano (2026) | 2606.12404 | **full, non-forward** | second quantization (JW, BK, HattMapper) | 1st-order Trotter, mass basis | 24 qubits (3ν × 3 flavors × 8 modes); estimate ~10^10 gates at ~100 modes | no | no |

- **Froustey et al. 2606.12404, second half (Sec. IV.2, V).** First-order Trotter split into one-body and individual two-body terms; commutator bound ∝ N_F³ N³ N_PS² (N = number of momentum modes, N_PS the non-forward phase-space factor, O(1) on their grids). Circuits are Qiskit-transpiled (CZ, RZ, H, S); qubits N_q = N_F × N; RZ count ∝ N_q², CZ from fits. HattMapper beats Jordan–Wigner and Bravyi–Kitaev by up to 10×. Estimate: ~10^10 gates for 100 modes at 10³ steps. State-vector simulations only (24 qubits), no hardware. No first-quantized encodings; antisymmetry only in the initial state, automatic thereafter.
- **Discussion of statistics.** Only the second-quantized papers (2404.16690, 2606.12404) treat antisymmetry and exchange explicitly. The forward-scattering papers do not discuss why the neutrinos can be treated as distinguishable. This was checked in the full text of 2102.12556 and 2407.13914, and at abstract level only for the others.
- **Dicke encodings.** A beam of N_i neutrinos with spin N_i/2 is treated as distinguishable but exchange-symmetric. A non-forward extension changes N_i, so the fixed-irrep registers no longer apply.
- **Related work that is not a quantum algorithm or is out of scope:**
  - Classical studies of non-forward scattering and Pauli blocking: 2412.12268, 2603.12192, 2605.31242, 2510.22005.
  - Tensor-network studies of the fast flavor instability: 2507.02040, 2511.16506.
  - Single-neutrino simulations: 2412.15617, 2606.18755.
  - Review: 2305.01150.
  - LANL use-case report 2406.06625: a mode-occupation picture with no algorithm.
  - Neutrino-nucleus scattering, 1911.06368: second-quantized, plus a toy first-quantized model with N=2 and a diagonal interaction, so safe.
- **Searches that found nothing:** no analog trapped-ion or Rydberg proposal for collective oscillations.

## 2. First-quantized fermion simulation

| Paper | arXiv | How antisymmetry is kept | Leak? |
|---|---|---|---|
| Abrams, Lloyd, PRL 79, 2586 (1997) | quant-ph/9703054 | antisymmetrized initial state; split operator with position-diagonal pair potentials (all pair terms commute) | no |
| Kivlichan et al., J. Phys. A 50, 305301 (2017) | 1608.05696 | truncated Taylor series (LCU) of the symmetric H | no |
| Berry et al., npj QI 4, 22 (2018) | 1711.10460 | polylog-depth antisymmetrization by sorting; qubitization | no |
| Babbush, Berry, McClean, Neven, npj QI 5, 92 (2019) | 1807.09802 | plane waves: the Coulomb term is a non-diagonal sum over momentum transfers, block-encoded (LCU) rather than Trotterized pair by pair; "maintains antisymmetry provided it exists in the initial state" | no |
| Su, Berry, Wiebe, Rubin, Babbush, PRX Quantum 2, 040332 (2021) | 2105.12767 | qubitization / interaction picture with the same momentum-transfer structure | no |
| Chan et al., Sci. Adv. (2023) | 2202.05864 | grid split operator with QFT; all steps diagonal and permutation-symmetric | no |
| Georges et al., npj QI 11, 55 (2025) | 2408.03145 | arbitrary bases (non-diagonal two-body terms); block-encoding / phase-estimation style (details unverified) | no |
| Spagnoli, Lissoni, Roggero, Quantum 10, 2200 (2026) | 2507.22814 | first-quantized pionless EFT; split H = T + V with T diagonal after QFT and V diagonal in position, so every fragment is permutation invariant; antisymmetry only at state prep | no (main text); App. E σ·σ terms: leaky kind, not analyzed |
| Stetcu (2025) | 2512.16138 | antisymmetrization of composite states (state preparation only) | n/a |
| Gálvez-Viruet, Llanes-Estrada (2024) | 2406.03147 | Sec. VI.2.1: Trotter over non-commuting per-register terms keeps exchange symmetry only to O(Δt²); fix in VI.2.2 by unitary step antisymmetrizers. Sec. V.2: scalar momentum exchange, pair terms commute when λ_ξ = λ_{−ξ} | **states the leak** (number-changing terms) |

- **Closest structure to the collective twirl.** This is the plane-wave decomposition V = Σ_ν Σ_{i≠j} (shift by ν on i)(shift by −ν on j) in 1807.09802 and 2105.12767. There it sits inside an LCU, not regrouped into commuting, permutation-invariant exponentials.
- **Trotter symmetry mitigation in general:**
  - symmetry protection, Tran, Su, Carney, Taylor, PRX Quantum 2, 010323 (2006.16248);
  - post-processed symmetry twirling, Lee & Choi (2606.20242);
  - phase averaging for auxiliary-orbital leakage, Casares et al. (2606.30741);
  - randomized term ordering.

  All of these reduce the leak; none removes it exactly.

## 2a. Full reads of the two closest papers

**2507.22814 (Spagnoli, Lissoni, Roggero).** v3 PDF, main text through Sec. 2.3, App. C.1, D, E.
- Antisymmetry is imposed on the initial state only; "the Hamiltonian commutes with the permutation operator", so statistics is preserved. State prep is not costed.
- Main model: H = T + V. T is diagonal after a QFT per particle, V₂ and V₃ are diagonal in position, so each fragment is permutation invariant and the pair circuits are commuting diagonal phases. No leak.
- Trotter error is bounded in a "fermionic semi-norm" ‖Π_A O Π_A‖, defined only for permutation-invariant O. This assumes, without examining, that fragments are permutation invariant.
- App. E adds C₁ σ_i·σ_j contact terms, exponentiated pair by pair (controlled on r_i = r_j). They note the terms no longer commute and add Trotter error; they do not quantify it and do not discuss leakage. Those per-pair factors are exactly the leaky kind. They rewrite C₀ + C₁σ·σ = (C₀ − C₁) + 2C₁ SWAP for QSP/LCU, left for future work. Isospin exchange is not treated.
- No collective grouping, no Fourier decomposition of the contact term.

**2406.03147 (Gálvez-Viruet, Llanes-Estrada).** HTML, read through a summarizer; quotes near-verbatim, equations to be checked by eye before quoting.
- Sec. VI.2.1: exchange symmetry is kept only to O(Δt²) because the per-register boson emission/absorption terms do not commute. This is a number-changing interaction, not a number-conserving two-body one.
- Sec. VI.2.2: exact conservation by promoting the step antisymmetrizers to unitaries (sorting-type, explicitly costlier). Not a regrouping of H.
- Sec. V.2: spin-independent momentum exchange written as a sum over transfers ξ; pair terms sharing a register commute when λ_ξ = λ_{−ξ}, so the decomposition is exact (Eq. 92). This is the scalar case of our lemma (diagonal in position ⊗ position). They then Trotterize at fixed momenta with O(Δt²) error, without a statement on antisymmetry.

**Credit.** The first-quantization stance (antisymmetrize once) and the semi-norm (2507.22814); the observation that per-register Trotterization breaks antisymmetry at O(Δt²), and the exact but costly antisymmetrizer fix (2406.03147); the scalar commuting case (both).
**Not found.** Leak from number-conserving flavor/spin-dependent pair terms at N ≥ 3; the lemma [h₁₂, h₂₃] = 0 iff h is diagonal in V⊗V; the grouping into V_g^{⊗N} (diagonal) V_g^{†⊗N}; the additive-label Fourier twirl and wedge pair wavefunction.
**Gaps.** 2507.22814 pp. 19–52 and 56–59 (QSP, state prep, results, App. C.2) not read; 2406.03147 end of VI.2.2 and Sec. VII not read.

## 3. Synthesis

- **Safe:**
  - every forward-scattering qubit or qutrit circuit (distinguishable labels; SWAP-generated pair gates);
  - Dicke encodings (fixed spin irrep);
  - second-quantized non-forward work (antisymmetry is built in, at the cost of sign strings and N_F × N_modes qubits);
  - annealer and hybrid methods (no product formula on the device).
- **Would hit the leak at scale:** any first-quantized extension of the per-neutrino encodings with momentum registers and pairwise Trotterization. That is our setting.
- **Novelty of the collective twirl:** new as far as we can tell (Sec. 2a). The known results cover the scalar case (pair terms diagonal in position, which commute) and a costly exact fix by unitary antisymmetrizers; the flavor/spin-dependent case, the lemma, and the twirl are not in the literature we found.

## Open checks
- 2406.03147: check Eq. 92 and Eqs. 146–154 by eye before quoting.

## References (arXiv ids checked)
Neutrino: 2102.12556, 2104.03273, 2202.12340, 2207.03189, 2210.08656, 2308.09123, 2405.20436, 2407.13914, 2503.00607, 2508.11610, 2604.07452, 2605.01099, 2606.12404, 2611.08595, 2305.01150, 2404.16690, 2412.12268, 2603.12192, 2605.31242, 2510.22005, 2507.02040, 2511.16506, 2406.06625, 2412.15617, 2606.18755, 1911.06368.
First-quantized fermions and Trotter symmetry: quant-ph/9703054, 1608.05696, 1711.10460, 1807.09802, 2105.12767, 2202.05864, 2408.03145, 2507.22814, 2512.16138, 2406.03147, 2006.16248, 2606.20242, 2606.30741.
