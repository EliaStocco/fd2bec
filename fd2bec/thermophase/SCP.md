# SCP producer (provisional)

`thermophase_scp_to_dataset` turns self-consistent-phonon (SCP) results into a
phase-diagram dataset (`FORMAT.md`). The free energy is the A-SDM free energy
(Zacharias et al., PRB **108**, 035155, Eq. 10), with the electric-field terms
added by the i-PI driver. The input table below is a **first proposal**: the
open questions at the end must be settled before it is frozen.

## Input table

CSV, one row per SCP calculation, i.e. per (condition, starting phase).
Several files are concatenated.

| Column | Required | Meaning |
|---|---|---|
| `temperature` | yes | K |
| `field` | one of | field magnitude in MV/m ... |
| `field_intensity` | one of | ... or in simulation units, with `--field-to-mv-per-m` |
| `field_direction` | yes | Miller indices of the cubic parent (`1` or `001`) |
| `phase` | yes | starting phase: canonical name or alias (`C`, `T`, `O`, `R`, `MA`, `P4mm`, ...) |
| `free_energy` | yes | potential at fixed (T, E); empty if the run did not converge |
| `converged` | yes | `true`/`false` (or `1`/`0`) |
| `branch` | no | `equilibrium` (default), `heating`, `cooling` |
| `stable` | no | no imaginary renormalized frequencies (default and empty: `true`) |
| `final_phase` | no | phase actually reached (default and empty: `phase`) |
| `polarization_x/y/z` | no | ⟨P⟩ of the solution, e/Å² (all three or none) |
| `volume` | no | Å³, the same amount of material as `free_energy` |
| `a`, `b`, `c`, `alpha`, `beta`, `gamma` | no | cell of the solution (Å, degrees) |

Extra aliases: `--phase-aliases '{"T1": "tetragonal"}'` (or a JSON file).

## What the producer does

1. **Usable solutions**: converged and, unless `--include-unstable`, stable.
2. **Reached phase**: a run that started in one phase but relaxed into another
   counts for the phase it reached (`final_phase`). Per condition and reached
   phase the lowest free energy is kept.
3. **Dataset**: one row per condition with `free_energy_<phase>`; a phase
   without a usable solution has an empty cell: it does not exist there, not
   even as a metastable state. `n_samples = 1` (deterministic).
   Observables of the equilibrium (lowest) solution: `obs_free_energy`,
   `obs_free_energy_gap` (second-lowest minus lowest), and, if present,
   `obs_polarization`, `obs_volume`, `obs_lattice_length`, `obs_lattice_angle`.
4. Conditions without any usable solution are left out and listed.

## Field coupling

Phases are compared with the potential minimized at fixed T and E, which
includes −Ω **E**·**P** (the electric enthalpy). If the i-PI driver already
adds the field terms, `free_energy` is that potential and nothing is done.
Otherwise `--add-field-coupling --energy-scale S` subtracts
Ω E·P × 1e-4 eV × S, since (MV/m)(e/Å²)(Å³) = 1e-4 eV; S converts eV to the
units of `free_energy` (1000 for meV).

## Consumers on free-energy datasets

When a dataset has free energies and no fractions, consumers use them
automatically (`--boundary-kind auto`):

- **Phase map**: phase of the lowest interpolated free energy.
- **Free-energy crossings** (`free_energy_crossing`): zero contour of
  G_a − G_b where a and b are the two lowest phases. Each phase is
  interpolated linearly only over the conditions where it exists. Linear
  free energies are reproduced exactly (tested on the toy model).
- **Mirroring**: G is even in E but has a cusp at E = 0 in polar phases
  (∂G/∂E = −P), so interpolation uses the E ≥ 0 conditions and the grid is
  evaluated at |E|. Mirroring of non-equilibrium branches is refused.
- **Metastability limits** (`--metastability`, type `spinodal`,
  `phase_b = unassigned`): the 0.5 contour of the interpolated existence
  indicator. It is precise only to about half the condition spacing
  (half of ΔT, or of ΔE × slope of the line), and the lines look stepped.

### Known limitation: holes in the existence regions

The existence of a phase is inferred from its neighbouring conditions. An
isolated missing solution (one failed or collapsed run inside a region where
the phase otherwise exists) makes a hole: the map shows a spurious patch and
the metastability limit a small closed loop around that condition. Such
artefacts point to runs worth repeating; they are not physical. Isolated
failures do not affect the crossings as long as the phases around the
crossing exist on both neighbouring conditions.

## Open questions

- Exact column names and units in the i-PI/SCP output, so that the reader can
  take that output directly instead of a hand-made table.
- Whether the driver's free energy already includes −Ω E·P (assumed yes).
- Energy normalization (per formula unit or per simulation cell).
- How `final_phase` is decided (symmetry of the converged structure, with
  which tolerance) and whether "stable" checks all q-points.
- Whether non-equilibrium branches (field ramps) will be computed with SCP.
