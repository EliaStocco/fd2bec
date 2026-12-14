"""Self-consistent A-SDM loop for one phase and supercell over temperatures.

The energy/force evaluator is a callable ``evaluate(structures) -> (energies,
forces)`` (eV, eV/Å), so the loop does not depend on the model; see
:func:`registry_evaluator` for models stored with ``fd2bec_store_model``.

With an applied field **E** (V/Å) the evaluator must return the electric
enthalpy ``U − E·μ`` and the corresponding forces; only operations that leave
**E** invariant are used to symmetrize.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms

from . import core
from .phases import classify, nominal_polarization
from .symmetry import (
    operations,
    spacegroup,
    symmetrize_force_constants,
    symmetrize_positions,
    symmetrize_vectors,
)

Evaluator = Callable[[Sequence[Atoms]], Tuple[np.ndarray, np.ndarray]]


@dataclass
class Settings:
    size: Tuple[int, int, int] = (2, 2, 2)
    n_pairs: int = 2
    min_iterations: int = 6
    max_iterations: int = 16
    #: Iterations averaged for the reported free energy.
    window: int = 4
    beta: float = 0.5
    #: Converged when the windowed free-energy standard error is below this (meV/cell).
    tolerance_mev: float = 0.5
    #: and the last centroid step below this (Å).
    step_tolerance: float = 2e-3
    fd_delta: float = 0.01
    symprec: float = 1e-3
    damping: float = 0.5
    seed: int = 0
    field: Optional[Tuple[float, float, float]] = None
    #: Pairs of earlier iterations (same temperature) reused in the fit; 0 = all.
    memory: int = 0
    #: Real-space cutoff (Å) of the force-constant corrections; None = whole supercell.
    cutoff: Optional[float] = None


@dataclass
class State:
    unit: Atoms
    phi: np.ndarray
    history: List[Dict] = field(default_factory=list)
    #: (odd forces, Y(q)) of the samples at the current temperature.
    samples: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)


def finite_difference(unit: Atoms, settings: Settings, evaluate: Evaluator, ops) -> np.ndarray:
    """Harmonic force constants of the centroid structure (starting point)."""
    size, nat = settings.size, len(unit)
    structures = []
    for k in range(nat):
        for a in range(3):
            for sign in (1.0, -1.0):
                displacement = np.zeros((int(np.prod(size)) * nat, 3))
                displacement[k, a] = sign * settings.fd_delta
                structures.append(core.build_supercell(unit, size, displacement))
    _, forces = evaluate(structures)
    phi = core.finite_difference_force_constants(list(forces[0::2]), list(forces[1::2]),
                                                 settings.fd_delta, size, nat)
    return clean(phi, ops)


def clean(phi: np.ndarray, ops) -> np.ndarray:
    return core.acoustic_sum_rule(core.hermitian(symmetrize_force_constants(phi, ops)))


def relax_positions(unit: Atoms, evaluate: Evaluator, ops, fmax: float = 1e-3,
                    max_steps: int = 100, max_step: float = 0.04) -> Tuple[Atoms, Dict[str, float]]:
    """Relax atomic positions at fixed cell while preserving a supplied symmetry group.

    The evaluator supplies energy and forces for a one-structure batch.  At
    every step the force and the trial positions are projected onto ``ops``;
    this prevents numerical force noise from lowering the symmetry.  A small
    backtracking steepest-descent scheme is deliberately used instead of an
    ASE calculator/optimizer adapter so the routine works with the batched
    model evaluator used by A-SDM.
    """
    if fmax <= 0 or max_steps < 1 or max_step <= 0:
        raise ValueError("fmax, max_steps and max_step must all be positive.")
    atoms = unit.copy()
    atoms.positions = symmetrize_positions(atoms, ops)
    energy = float(evaluate([atoms])[0][0])
    initial_energy = energy
    for step in range(max_steps + 1):
        _, forces = evaluate([atoms])
        forces = symmetrize_vectors(np.asarray(forces[0]), ops)
        maximum_force = float(np.linalg.norm(forces, axis=1).max())
        if maximum_force <= fmax:
            return atoms, {"initial_energy": initial_energy, "energy": energy,
                           "max_force": maximum_force, "steps": float(step)}
        if step == max_steps:
            break
        displacement = forces * min(max_step / maximum_force, 1.0)
        trial_step = 1.0
        accepted = False
        for _ in range(20):
            trial = atoms.copy()
            trial.positions += trial_step * displacement
            trial.positions = symmetrize_positions(trial, ops)
            trial_energy = float(evaluate([trial])[0][0])
            if trial_energy <= energy:
                atoms, energy, accepted = trial, trial_energy, True
                break
            trial_step *= 0.5
        if not accepted:
            raise RuntimeError("Symmetry-constrained relaxation could not find an energy-lowering step.")
    raise RuntimeError(
        "Symmetry-constrained relaxation did not reach fmax={} eV/Angstrom in {} steps "
        "(last maximum force {:.6g} eV/Angstrom).".format(fmax, max_steps, maximum_force)
    )


def iterate(state: State, temperature: float, settings: Settings, evaluate: Evaluator,
            rng: np.random.Generator, ops) -> Dict:
    """One A-SDM iteration: sample, evaluate, update force constants and centroid."""
    unit, size = state.unit, settings.size
    masses = unit.get_masses()
    n_cells = int(np.prod(size))
    modes = core.phonon_modes(state.phi, masses)
    sigma2 = core.amplitudes(modes, temperature)
    structures, y_qs = [], []
    for _ in range(settings.n_pairs):
        displacement, y_q = core.special_displacement(modes, sigma2, masses, size, rng)
        structures += [core.build_supercell(unit, size, displacement),
                       core.build_supercell(unit, size, -displacement)]
        y_qs += [y_q, -y_q]
    energies, forces = evaluate(structures)
    odd = [(forces[2 * i] - forces[2 * i + 1]) / 2 for i in range(settings.n_pairs)]
    even = np.mean([(forces[2 * i] + forces[2 * i + 1]) / 2 for i in range(settings.n_pairs)], axis=0)

    harmonic = core.harmonic_free_energy(modes, temperature)
    potential = core.harmonic_potential(modes, sigma2)
    free_energy = float(np.mean(energies)) - potential + harmonic
    pair_means = 0.5 * (energies[0::2] + energies[1::2])

    state.samples += list(zip(odd, y_qs[0::2]))
    if settings.memory:
        state.samples = state.samples[-settings.memory * settings.n_pairs:]
    old = core.dynamical_matrices(state.phi, masses)
    mask = core.cutoff_mask(unit, size, settings.cutoff) if settings.cutoff is not None else None

    def project(d_q):
        phi = core.force_constants(d_q.reshape(*size, *d_q.shape[1:]), masses)
        phi = core.hermitian(symmetrize_force_constants(phi if mask is None else phi * mask, ops))
        return core.dynamical_matrices(phi, masses).reshape(d_q.shape)

    correction = core.correction_dynamical_matrices([s[0] for s in state.samples],
                                                    [s[1] for s in state.samples], old, masses, size,
                                                    project=project)
    delta = clean(core.force_constants(correction, masses), ops)
    change = float(np.linalg.norm(delta) / max(np.linalg.norm(state.phi), 1e-12))
    state.phi = state.phi + settings.beta * delta

    mean_force = symmetrize_vectors(core.cell_average(core.to_grid(even, size, len(unit))), ops)
    step = core.newton_step(state.phi, mean_force, settings.damping)
    moved = unit.copy()
    moved.positions += step
    moved.positions = symmetrize_positions(moved, ops)
    state.unit = moved

    polarization = nominal_polarization(unit)
    record = {
        "temperature": temperature,
        "free_energy": free_energy / n_cells,
        "free_energy_pair_spread": float(np.std(pair_means)) / n_cells if len(pair_means) > 1 else np.nan,
        "mean_potential": float(np.mean(energies)) / n_cells,
        "harmonic_free_energy": harmonic / n_cells,
        "harmonic_potential": potential / n_cells,
        "n_imaginary": modes.n_imaginary(),
        "lowest_mode_mev": float(np.sign(np.min(modes.omega2[~modes.acoustic]))
                                 * np.sqrt(np.abs(np.min(modes.omega2[~modes.acoustic])))
                                 * core.HBAR_OMEGA_EV * 1e3),
        "phi_change": change,
        "max_mean_force": float(np.abs(mean_force).max()),
        "centroid_step": float(np.linalg.norm(step, axis=1).max()),
        "polarization": polarization.tolist(),
    }
    state.history.append(record)
    return record


def solve_temperature(state: State, temperature: float, settings: Settings, evaluate: Evaluator,
                      log: Optional[Callable[[str], None]] = None) -> Dict:
    """Iterate to self-consistency at one temperature; return the result row."""
    rng = np.random.default_rng([settings.seed, int(round(temperature * 1000))])
    ops = operations(state.unit, settings.symprec, settings.field)
    state.samples = []
    records = []
    converged = False
    for iteration in range(settings.max_iterations):
        record = iterate(state, temperature, settings, evaluate, rng, ops)
        record["iteration"] = iteration
        records.append(record)
        if log:
            log(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in record.items()}))
        if len(records) >= max(settings.min_iterations, settings.window):
            window = np.array([r["free_energy"] for r in records[-settings.window:]])
            error_mev = 1e3 * window.std(ddof=1) / np.sqrt(len(window))
            if error_mev < settings.tolerance_mev and record["centroid_step"] < settings.step_tolerance:
                converged = True
                break
    window = records[-settings.window:]
    energies = np.array([r["free_energy"] for r in window])
    unit = state.unit
    polarization = nominal_polarization(unit)
    cell = unit.cell.cellpar()
    return {
        "temperature": temperature,
        "free_energy": float(energies.mean()),
        "free_energy_error": float(energies.std(ddof=1) / np.sqrt(len(energies))) if len(energies) > 1 else np.nan,
        "converged": converged,
        "stable": records[-1]["n_imaginary"] == 0,
        "n_imaginary": records[-1]["n_imaginary"],
        "lowest_mode_mev": records[-1]["lowest_mode_mev"],
        "iterations": len(records),
        "final_phase": classify(polarization),
        "spacegroup": spacegroup(unit, settings.symprec),
        "polarization_x": polarization[0], "polarization_y": polarization[1],
        "polarization_z": polarization[2],
        "volume": unit.get_volume(),
        **dict(zip(("a", "b", "c", "alpha", "beta", "gamma"), map(float, cell))),
    }


def rescale(unit: Atoms, cell: np.ndarray) -> Atoms:
    """Same fractional coordinates in a new cell."""
    scaled = unit.get_scaled_positions(wrap=False)
    moved = unit.copy()
    moved.set_cell(cell, scale_atoms=False)
    moved.set_scaled_positions(scaled)
    return moved


def save_state(state: State, path: Path, settings: Settings) -> None:
    np.savez_compressed(path, phi=state.phi, positions=state.unit.positions, cell=state.unit.cell.array,
                        numbers=state.unit.numbers, settings=json.dumps(asdict(settings)))


def load_state(path: Path) -> State:
    data = np.load(path)
    unit = Atoms(numbers=data["numbers"], positions=data["positions"], cell=data["cell"], pbc=True)
    return State(unit=unit, phi=data["phi"])


def registry_evaluator(model: str, setup: Optional[str] = None, overrides: Optional[Dict[str, str]] = None,
                       workdir: Optional[Path] = None, log: Optional[Path] = None) -> Evaluator:
    """Evaluator calling a model stored with ``fd2bec_store_model`` (one call per batch)."""
    from fd2bec.model_registry import evaluate as run
    from fd2bec.model_registry import load_model, output_key

    spec = load_model(model)
    energy_key, forces_key = output_key(spec, "energy"), output_key(spec, "forces")

    def evaluate(structures: Sequence[Atoms]) -> Tuple[np.ndarray, np.ndarray]:
        results = run(spec, structures, setup=setup, overrides=overrides, workdir=workdir, log=log)
        energies = np.array([a.info[energy_key] for a in results], dtype=float)
        forces = np.array([a.arrays[forces_key] for a in results], dtype=float)
        return energies, forces

    return evaluate


def batched_mace_evaluator(model: str, device: str = "cuda",
                           field: Optional[Sequence[float]] = None) -> Evaluator:
    """In-process evaluator for registered i-PI MACE models (loaded once).

    Use when the driver runs in the model's own Python environment; the
    registry provides the model file, keyword file and per-atom arrays.
    With ``field`` (V/Å) it returns the electric enthalpy ``U − μ·E`` and its
    forces. If the i-PI installation provides ``ExtendedMACECalculator``
    (``ipi.pes.extmace``), the coupling is applied inside the model call with
    the same (proper) dipole as i-PI simulations, and forces follow by
    automatic differentiation. Otherwise ``BatchedMACE`` with Born charges is
    used: ``F_ik + Σ_j Z_ijk E_j`` (``Z[i, dipole, position]``, the convention
    of i-PI's dielectric force field).
    """
    import json as _json

    from fd2bec.model_registry import add_per_atom_arrays, load_model

    spec = load_model(model)
    kwargs = _json.loads(spec.file_path("mace_kwargs").read_text()) if "mace_kwargs" in spec.files else {}
    vector = None if field is None or not np.any(field) else np.asarray(field, dtype=float)
    extended = None
    if vector is not None:
        try:
            from ipi.pes.extmace import ExtendedMACECalculator as extended
            from ipi.utils.units import unit_to_internal
        except ImportError:
            extended = None
    if extended is not None:
        calculator = extended(model_paths=str(spec.file_path("model")), device=device, **kwargs)
        # Field in atomic units; the calculator converts it back to V/Å.
        calculator.extras = {"Efield": np.array([unit_to_internal("electric-field", "v/ang", x)
                                                 for x in vector])}
    else:
        from ipi.pes._mace import BatchedMACE

        if vector is not None:
            kwargs.setdefault("instructions", {})["compute_BEC"] = True
        calculator = BatchedMACE(model_paths=str(spec.file_path("model")), device=device, **kwargs)
    born_charges = vector is not None and extended is None

    def evaluate(structures: Sequence[Atoms]) -> Tuple[np.ndarray, np.ndarray]:
        structures = [s.copy() for s in structures]
        add_per_atom_arrays(structures, spec.per_atom_arrays)
        results = calculator.compute_batched(structures)
        energies = np.array([float(np.asarray(r["energy"]).reshape(-1)[0]) for r in results])
        forces = np.array([np.asarray(r["forces"], float).reshape(-1, 3) for r in results])
        if born_charges:
            dipoles = np.array([np.asarray(r["dipole"], float).reshape(3) for r in results])
            charges = np.array([np.asarray(r["BEC"], float).reshape(-1, 3, 3) for r in results])
            energies = energies - dipoles @ vector
            forces = forces + np.einsum("sijk,j->sik", charges, vector)
        return energies, forces

    return evaluate
