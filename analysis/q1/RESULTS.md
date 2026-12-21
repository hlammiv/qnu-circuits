# Q1: the (B) step compiled to qubits (N = 3, 11 modes)

![q1](q1.png)

*One order-2 (B) Trotter step at N = 3 on the 11-mode grid (μ = 0.3, ΔE_tol = 0.3, wrapped Z label, walk kinetic), compiled to qubits gate by gate. (a) Near-term two-body entangling gates per step, log scale. Qutrit SUM and qubit CNOT for our step; qutrit CX and qubit CNOT (all-to-all) for the forward-scattering step of Turro et al. (b) Fault-tolerant T-equivalents per step at the ε = 1e-3, t = 6 budget. Qutrit: Clifford+D (analysis/l3cd). Qubit: T + rotations priced with RUS or Ross–Selinger.*

Scripts (run from the `qnu-circuits` root):
- `q1.py gates step split price e2e` writes `q1.json` and `q1_fits.json`. The logs are `q1.out` (gates), `q1_step_run1.out` (step) and `q1_e2e.out` (split, price, e2e).
- `plot.py` draws `q1.png/.pdf`.
- No change to `qnu/` or to other analysis folders.

## What was compiled

- **The circuit.** This is the step of `analysis/c10g` (section `step`), rebuilt with the same builders and tree choices.
  - NT: the `c5j` variant with the native adder.
  - FT: the `both` variant with the Clifford+T adder and MBU, on the executed branch (`ftmbu.realize`, outcome 1).
  - The qutrit census reproduces `c10g` / `l3` exactly: NT 2089 SUM; FT 310 T, 170 ζ9, and 105 / 951 / 255 single / general / non-diagonal rotations.
- **Per step.** As in `assembly_b.census_per_step`: (c(2R) − c(R)) / R over the R = 3 relabeling cycle, with prep excluded.
- **Gate set.** The realized step contains only SUM / SUM† and single-qutrit gates. This was checked: there are no controlled or other multi-qutrit ops.
- **Embedding.** |0⟩ → |00⟩, |1⟩ → |01⟩, |2⟩ → |10⟩, with |11⟩ never occupied. Qutrit wire w maps to qubits (2w, 2w+1).
  - A qubit block is accepted only if it acts on the embedded subspace as the qutrit gate, up to one global phase, with zero amplitude into |11⟩.
  - Leakage therefore never arises, so it never comes back.
- **Merging.** Adjacent single-qutrit gates on a wire are multiplied first (including qutrit Cliffords and T, which are not free on qubits). The MBU Fourier measurement is a barrier.

## Per-gate translation

| qutrit gate | qubit NT | qubit FT | how |
|---|---|---|---|
| SUM, SUM† | **13 CNOT** | **12 T**, 0 rot. | 3 Toffolis + 4 CNOT, every Toffoli made a Margolus (3 CNOT, 4 T); the relative phases cancel exactly on the 9 embedded inputs. With exact Toffolis: 22 CNOT, 21 T. |
| diagonal diag(e^{ia}, e^{ib}, e^{ic}) | 0 CNOT | ≤ 2 rot. | two phase gates; conjugating by CX(hi→lo) or CX(lo→hi) makes the two angles any two of b−a, c−a, c−b, so a π/4-multiple difference saves a rotation. |
| … single-level phase (any level) | 0 | **1 rot.** | (qutrit: 2 R_Z under Clifford+D) |
| … qutrit T diag(1, ζ9, ζ9⁻¹) | 0 | 2 rot. | exact on qutrits, synthesized on qubits |
| … D4 = diag(1, 1, ζ9); qutrit S diag(1, 1, ω) | 0 | 1 rot. | qutrit S is Clifford on qutrits |
| … qutrit Z diag(1, ω, ω²) | 0 | 2 rot. | qutrit Pauli |
| monomial (level permutation × phases) | 0–2 CNOT | perm. free + diagonal | perm. CNOT: (01), (02) 1; 3-cycles 2; (12) = SWAP 3 → the 2-CNOT fit is used |
| non-monomial single-qutrit gate | **2 CNOT** (1 for 4 of 40 distinct gates) | 0–10 rot. found (11 generic) | NT: 1 CNOT reaches 0/20 Haar gates, 2 CNOT reach 20/20. FT: greedy deletion from the 11-Pauli-rotation qutrit emulation, in each of the 6 level-permutation frames |
| qutrit DFT (MBU measurement, Clifford) | 2 CNOT | 2 rot. + 4 T | |
| B12 (Hadamard on levels 1, 2) | 2 CNOT | 0 rot., 2 T | exact Clifford+T on qubits |

- **Toffoli count of SUM.** A BFS over Toffoli count, with CNOT/X circuits free and classes taken modulo left affine maps, reaches neither SUM nor SUM† with ≤ 2 Toffolis (1816 classes at 2). So 3 is optimal over {X, CNOT, Toffoli}. Gates outside that set (other relative-phase gates, ancillas) are not covered.
- **Rotations per FT non-monomial gate** (30 distinct gates in the step): 0 for 9 of them, then 1, 2, 3, 4, 6 or 10. The search is greedy, so these are upper bounds. Example: the Turro G(θ) came out at 3, but B12 · diag · B12† gives 1 rotation + 4 T (checked).

## Per step, N = 3

| | qutrit | qubit (embedded) | ratio |
|---|---|---|---|
| **NT** two-body gates | 2089 SUM | **27 846 CNOT** | 13.3 |
| NT two-body depth | 1676 (depth₂, cycle avg.) | 22 137 (CNOT depth) | 13.2 |
| width | 21 qutrits | 42 qubits (36 touched by the step) | |
| **FT** exact non-Clifford | 310 T + 170 ζ9 (D4) | **27 708 T** | |
| **FT** synthesized | 1056 diagonals + 255 non-diagonal = 2877 Clifford+D factors (2 R_Z / 3 refl.) | **3247 rotations** | 1.13 (factors) |
| T-equiv. per step, ε = 1e-3 (n = 61) | 3.37e5 (CD meas.), 5.14e5 (unit.) | **2.96e5 (RS), 1.60e5 (RUS)** | 0.88 / 0.48 vs CD meas. |
| T-equiv. per step, ε = 1e-2 (n = 20) | 2.80e5 / 4.28e5 | 2.48e5 / 1.42e5 | 0.89 / 0.51 |
| T-equiv. to t = 6, ε = 1e-3, steps only | 2.06e7 (CD meas.) | 1.81e7 (RS), 9.8e6 (RUS) | |

**Cost split by qutrit gate type** (per step, `q1.json` `split`):

| type | count NT / FT | qubit CNOT (NT) | qubit T (FT) | qubit rotations (FT) |
|---|---|---|---|---|
| SUM-type | 2089 / 2199 | 27 157 | 26 388 | 0 |
| diagonal | 1453 / 1396 | 0 | 0 | 2597 |
| monomial | 30 / 170 | 60 | 0 | 40 |
| non-monomial | 344 / 385 | 629 | 1320 | 530 |
| MBU Fourier | – / 40 | – | (incl. above) | 80 |

**FT pricing.**
- Qubit: δ = ε / (n × 3247) is the operator-norm budget per rotation (5.0e-9 at ε = 1e-3).
  - Ross–Selinger: 3 log₂(1/δ) = 82.7 T per rotation.
  - RUS: 9.2 + 3.82 log₁₀(1/δ) = 40.9 T per rotation.
- Qutrit: `analysis/l3cd` with the same ε and n. δ = 5.7e-9 in Frobenius norm. Clifford+D measured costs 114 T per R_Z and 124 T per reflection, plus 4 T per ζ9.
- Prep (antisymmetrizer) is excluded on both sides. The qutrit total including prep is 2.06e7 (l3cd).
- The step compiled here has the pre-C5k pair term, so the qutrit side uses l3cd's `B_FT_preC5k` values. The l3cd headline (B) step ((B) with C5k2, (A) with L3i2) is a different, cheaper circuit: 2.57e5 T-eq per step (CD meas., ε = 1e-3), 1.57e7 to t = 6 including prep. It has not been compiled to qubits; against it the RS / RUS qubit numbers above would read 1.15 / 0.63.

## Comparison with the forward-scattering circuits (Turro et al.)

- **Per Strang step at N = 3** (3 pair gates; `l3.json` L3d): 12 qutrit CX, or 54 qubit CNOT with their native all-to-all qubit circuit (90 on a line).
- **Our (B) step on qubits:** 27 846 CNOT. That is 516× their qubit count, against 174× in qutrit gates (2089 / 12).
- **Their pair gate through our translator:** 4 SUM + G(θ) gives 54 CNOT, 52 T and 1 rotation per pair gate (G = B12 · diag · B12†, 4 T + 1 rotation). Their own qubit circuit (18 CNOT) is 3× better in CNOTs, as expected from a native design.
- **FT for their step on qubits:** 3 rotations + 156 T per step (our translation). The notes do not give their qubit rotation count.

## End-to-end check

(`q1.json` `e2e`; logs `q1_e2e.out`, `q1_e2e2.out`.) The whole explicit qubit circuit of one step, every fitted single-qutrit block included, was simulated sparsely on embedded basis rows. It was compared with the qutrit circuit run through `qnu.stateprep.sim_sparse`.
- **Inputs:** two Slater-sorted N = 3 inputs, the c10g step-check states.
- **NT:** max amplitude difference 2.4e-13, leak into |11⟩ components 0.
- **FT:** the realized MBU branch, with both states projected on outcome 1 at each of the 40 Fourier measurements and renormalized (without the projection the run exceeds the memory limit in `sim_sparse` itself). Max amplitude difference 1.9e-12 over all measurement points, leak 6e-26 (log `q1_e2e2.out`).
- **A third input** with flavor-2 orbitals was dropped: its qubit superposition exceeded the 3 GB limit. It had passed under NT in an earlier run (`q1_step_run1.out`, max difference 7.8e-13, before that run was stopped for time).

## Findings

- **Near term: qubits cost about 13× more two-body gates.** Each SUM costs 13 CNOT on embedded qubits, and SUMs are 98% of the qubit CNOTs. Single-qutrit gates cost at most 2 CNOT each (689 CNOT per step).
- **Fault tolerant: qubits are at parity or slightly cheaper in T-equivalents.**
  - Ross–Selinger gives 0.88× and RUS 0.48× the qutrit Clifford+D (measured) cost per step.
  - Four effects largely cancel:
    - qubit synthesis is cheaper per rotation (83 / 41 T against 114–124 T);
    - the qubit step has 13% more synthesized rotations;
    - exact gates that are free or cheap on qutrits become rotations on qubits (qutrit T, ζ9, Clifford phases, DFT);
    - every SUM costs 12 T (27 708 T, 9% of the RS total).
  - The diagonals carry 80% of the qubit rotations (2597 of 3247), about 1.9 each.
- **Width:** 2× (42 qubits for 21 qutrits).
- **The T-equivalents do not compare one to one** (notes, Resources): qutrit and qubit T come from different, uncosted factories. The qubit side also uses standard, well-characterized compilers, whereas the qutrit side uses fitted Clifford+D rates.

## Caveats

- **The embedded translation is an upper bound for a qubit design.** It keeps our ternary arithmetic (balanced-ternary adder, ternary flag trees, ternary MBU).
  - A qubit-native design would use binary momentum registers: 33 states per neutrino fit in 6 qubits, against 10 embedded, giving 18 + ancillas instead of 30 data qubits at N = 3.
  - It would also use binary adders and qubit MBU (Gidney 4-T AND).
  - Its cost was not built or estimated here, so there is no second column.
- **SUM:** 13 CNOT / 12 T is constructive and verified, but not proven optimal. Only the Toffoli count (3) is optimal, and only within {X, CNOT, Toffoli}. With one clean ancilla per Toffoli and measurement uncompute it would be 3 × 4 T anyway, the same 12 T.
- **Rotation counts for non-monomial gates** come from a greedy search, so they are upper bounds (example: G(θ), 3 found against 1 constructed). These gates are 16% of the qubit rotations.
- **CNOT depth** is ASAP on all-to-all connectivity with no routing, like the qutrit depth₂.
- **MBU on qubits.** The qubit MBU branch is the qutrit one translated: an encoded Fourier transform before measurement and ω-phase corrections, which become rotations on qubits. 40 DFTs per step cost 80 rotations. A qubit-native uncompute would avoid these.
- **Error norms.** Qubit rotations are budgeted in operator norm, the Clifford+D factors in Frobenius norm (√2 larger for Householder-form errors). The qutrit side is therefore conservative by about 2 T per factor.
