# fd2bec.asdm — anharmonic special-displacement method

Self-consistent anharmonic phonons and free energies following Zacharias,
Volonakis, Giustino and Even, *Anharmonic lattice dynamics via the special
displacement method*, PRB **108**, 035155 (2023), implemented from the paper
(no code taken from elsewhere).

## Commands

| Command | Role |
|---|---|
| `fd2bec_store_model` | register a model: files, command template, environment setups, defaults, per-atom arrays (e.g. oxidation numbers) |
| `fd2bec_eval_model -i in.extxyz -o out.extxyz -m NAME` | evaluate a registered model |
| `asdm_phase_cells` | per-phase pseudo-cubic cells versus temperature from MD averages |
| `asdm_run` | A-SDM for one phase and supercell over a list of temperatures |
| `asdm_transitions` | collect results, free energies relative to cubic, transition temperatures |

`asdm_run` writes `results.csv` in the thermophase SCP results format, so
`thermophase_scp_to_dataset` turns a campaign into a phase-diagram dataset.

## Algorithm (per temperature)

1. **Start**: finite-difference force constants of the centroid structure in
   the L×L×L supercell (first temperature only; later temperatures start
   from the previous solution, with the cell of the new temperature).
2. **Phonons**: force constants are stored per unit cell (translational
   symmetry exact); dynamical matrices on the commensurate q grid are
   diagonalized one by one. Imaginary or very soft modes are clamped at
   1 meV for the amplitudes, as in the paper (soft modes "switched to the
   real axis").
3. **Special displacements**: every mode gets the thermal amplitude
   σ² = (ħω/2) coth(ħω/2kT)/ω² with a random phase (sign at self-conjugate
   q). Hence the harmonic energy of every configuration is exactly Σω²σ²/2.
   Each configuration is evaluated with its opposite (± pair).
4. **Force constants**: least-squares fit of the force residual of the
   current harmonic model on all samples of this temperature, solved by
   conjugate gradients *inside* the space of symmetric (space group, or the
   subgroup leaving **E** invariant), Hermitian and, optionally, short-ranged
   force constants; then the acoustic sum rule; linear mixing (β = 0.5).
5. **Centroid** (the paper's Eq. 15): damped Newton step with the mean force
   of the pairs, symmetrized.
6. **Free energy** (the paper's Eq. 10):
   F = ⟨U⟩ − Σω²σ²/2 + Σ[ħω/2 + kT ln(1 − e^(−ħω/kT))],
   averaged over the last `--window` iterations (standard error reported).

## Differences from the paper (and why)

- **Force-constant update**: the paper uses one configuration per
  iteration and the single-configuration estimator (Eq. 13), relying on the
  optimal ZG signs and on many q points for self-averaging. With few q
  points (small supercells) and low-symmetry phases that estimator was too
  noisy in tests (20 % error with 200 configurations of a 2×2×2 harmonic
  model). The constrained least-squares fit has the same fixed point
  (⟨F Y†⟩ = −D⟨Y Y†⟩) and is exact for harmonic forces (tested).
- **Signs**: random phases instead of the EPW sign selection, with ± pairs
  (the force difference removes the even, e.g. cubic, part of the forces).
- **Centroid relaxation** is included (the paper describes it but does not
  use it). Without it, polar phases would keep their 0 K displacements.
- **Polar long-range (LO–TO)**: no non-analytic correction. Phonons are only
  computed on the commensurate supercell grid, where it is not needed. The
  ML model provides the interactions in the supercell. For L ≥ 6 a 10 Å
  real-space cutoff on the force-constant updates reduces noise.
- **Cell**: fixed per temperature (no stress self-consistency). Here, cells
  come from MD averages (`asdm_phase_cells`). For temperatures where a phase
  was not observed in MD, the cell of the nearest observed temperature is
  used.

## Electric field

With `--field F --field-direction hkl` (needs `--in-process`), the evaluator
returns the electric enthalpy H = U − **μ**·**E** and forces F + Z*ᵀ**E**,
with the conventions of i-PI's dielectric force field. Symmetrization uses
only the operations with R·**E** = **E**. Cubic and tetragonal structures
along [001] then have the same symmetry (4mm). They are distinguished only
by their cells, and in a field the cubic chain polarizes. The reported phase
(`final_phase`) comes from the direction of the nominal-charge polarization
(number of comparable Cartesian components). In a field, intermediate
(monoclinic-like) states are assigned to the nearest of the four labels.

## Known limitations

- Statistical error: ⟨U⟩ is estimated from 2 × `--n-pairs` configurations
  per iteration. The error per formula unit falls roughly as
  1/√(cells × pairs × window).
- `final_phase = cubic` means a vanishing centroid polarization in that
  chain's cell. For example, a tetragonal cell without polarization is still
  labelled cubic.
- Fixed cells: no thermal expansion beyond what the MD cells contain, and no
  cell relaxation in the field.
