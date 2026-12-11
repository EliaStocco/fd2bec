"""Tests of the anharmonic special-displacement method (fd2bec.asdm)."""

import numpy as np
import pandas as pd
import pytest
from ase.neighborlist import neighbor_list

from fd2bec.asdm import core, driver
from fd2bec.asdm.phases import (
    PHASES,
    classify,
    md_phase_cells,
    nominal_polarization,
    phase_cell,
    phase_structure,
)
from fd2bec.asdm.symmetry import operations, spacegroup, symmetrize_force_constants

CELLS = {"cubic": (4.0, 4.0, 4.0, 90.0), "tetragonal": (3.99, 3.99, 4.03, 90.0),
         "orthorhombic": (3.98, 4.01, 4.01, 89.85), "rhombohedral": (4.0, 4.0, 4.0, 89.87)}


def structure(phase, displacement=0.08):
    a, b, c, alpha = CELLS[phase]
    return phase_structure(phase, phase_cell(phase, a, b, c, alpha), displacement)


@pytest.mark.parametrize("phase, group, n_field_001", [("cubic", 221, 8), ("tetragonal", 99, 8),
                                                       ("orthorhombic", 38, 2), ("rhombohedral", 160, 2)])
def test_phase_symmetry_and_field_subgroup(phase, group, n_field_001):
    atoms = structure(phase)
    assert spacegroup(atoms).endswith(f"({group})")
    assert len(operations(atoms, field=(0, 0, 1))) == n_field_001
    assert classify(nominal_polarization(atoms)) == phase


def test_md_phase_cells_sort_lengths_and_fill_missing_temperatures():
    rows = pd.DataFrame({
        "temperature": [100.0, 200.0, 200.0, 300.0], "field": 0.0,
        "obs_lattice_length_a": [40.0, 40.2, 39.9, 40.0], "obs_lattice_length_b": [40.0, 39.9, 40.2, 40.0],
        "obs_lattice_length_c": [40.0, 39.9, 39.9, 40.0],
        "obs_lattice_angle_alpha": [89.9, 90.0, 90.0, 90.0], "obs_lattice_angle_beta": [89.9, 90.0, 90.0, 90.0],
        "obs_lattice_angle_gamma": [89.9, 90.0, 90.0, 90.0]})
    labels = pd.Series(["rhombohedral", "tetragonal", "tetragonal", "cubic"], index=rows.index)
    rows.loc[3, "obs_lattice_length_a"] = 40.0
    orthorhombic = rows.iloc[[0]].assign(temperature=150.0)
    rows = pd.concat([rows, orthorhombic], ignore_index=True)
    labels = pd.concat([labels, pd.Series(["orthorhombic"])], ignore_index=True)
    cells = md_phase_cells(rows, labels, [100.0, 250.0], repetitions=10).set_index(["phase", "temperature"])
    tetragonal = cells.loc[("tetragonal", 250.0)]
    assert tetragonal["c"] == pytest.approx(4.02) and tetragonal["a"] == pytest.approx(3.99)
    assert tetragonal["source"] == "md-nearest"
    assert cells.loc[("rhombohedral", 100.0), "alpha"] == pytest.approx(89.9)


def _springs(atoms, cutoff=3.0, k=2.0):
    i, j, d = neighbor_list("ijD", atoms, cutoff)
    n = len(atoms)
    matrix = np.zeros((n, 3, n, 3))
    for a, b, v in zip(i, j, d):
        e = v / np.linalg.norm(v)
        matrix[a, :, b, :] -= k * np.outer(e, e)
        matrix[a, :, a, :] += k * np.outer(e, e)
    return matrix.reshape(3 * n, 3 * n)


def _harmonic(unit, size):
    reference = core.build_supercell(unit, size)
    matrix = _springs(reference)

    def evaluate(structures):
        u = np.array([s.positions - reference.positions for s in structures]).reshape(len(structures), -1)
        forces = -(u @ matrix.T)
        energies = 0.5 * np.einsum("si,si->s", u, u @ matrix.T) + 1.0
        return energies, forces.reshape(len(structures), -1, 3)

    return evaluate


def test_finite_differences_and_symmetrization_are_exact_for_springs():
    unit, size = structure("tetragonal", 0.0), (2, 2, 2)
    evaluate = _harmonic(unit, size)
    ops = operations(unit)
    phi = driver.finite_difference(unit, driver.Settings(size=size), evaluate, ops)
    assert np.allclose(symmetrize_force_constants(phi, ops), phi)
    assert np.allclose(core.hermitian(phi), phi)
    assert np.allclose(phi.sum(axis=(0, 1, 2, 5)), 0.0, atol=1e-10)  # acoustic sum rule


def test_fixed_symmetry_relaxation_reaches_symmetric_minimum():
    target = structure("tetragonal", 0.12)
    initial = structure("tetragonal", 0.04)

    def evaluate(structures):
        displacements = [atoms.positions - target.positions for atoms in structures]
        energies = np.array([0.5 * np.sum(value * value) for value in displacements])
        return energies, -np.asarray(displacements)

    relaxed, summary = driver.relax_positions(initial, evaluate, operations(initial),
                                               fmax=1e-5, max_steps=20, max_step=0.04)
    assert summary["max_force"] <= 1e-5
    assert summary["energy"] < summary["initial_energy"]
    assert spacegroup(relaxed).endswith("(99)")
    np.testing.assert_allclose(relaxed.positions, target.positions, atol=1e-5)


@pytest.mark.parametrize("size, pairs, cutoff, iterations", [((2, 2, 2), 2, None, 12), ((4, 4, 4), 1, 5.0, 8)])
def test_self_consistency_recovers_harmonic_force_constants_and_free_energy(size, pairs, cutoff, iterations):
    unit = structure("tetragonal", 0.0)
    evaluate = _harmonic(unit, size)
    settings = driver.Settings(size=size, n_pairs=pairs, min_iterations=iterations, max_iterations=iterations,
                               cutoff=cutoff, window=2)
    ops = operations(unit)
    exact_phi = driver.finite_difference(unit, settings, evaluate, ops)
    state = driver.State(unit=unit.copy(), phi=0.5 * exact_phi)
    row = driver.solve_temperature(state, 300.0, settings, evaluate)
    masses = unit.get_masses()
    exact = (1.0 + core.harmonic_free_energy(core.phonon_modes(exact_phi, masses), 300.0)) / np.prod(size)
    assert np.linalg.norm(state.phi - exact_phi) / np.linalg.norm(exact_phi) < 0.01
    assert row["free_energy"] == pytest.approx(exact, abs=1e-4)  # 0.1 meV per cell
    assert row["stable"] and row["final_phase"] == "cubic"  # undisplaced centroid stays put


def test_special_displacements_have_exact_harmonic_energy():
    unit, size = structure("cubic", 0.0), (3, 3, 3)
    evaluate = _harmonic(unit, size)
    phi = driver.finite_difference(unit, driver.Settings(size=size), evaluate, operations(unit))
    masses = unit.get_masses()
    modes = core.phonon_modes(phi, masses)
    sigma2 = core.amplitudes(modes, 200.0)
    rng = np.random.default_rng(0)
    for _ in range(3):
        displacement, _ = core.special_displacement(modes, sigma2, masses, size, rng)
        energy, _ = evaluate([core.build_supercell(unit, size, displacement)])
        assert energy[0] - 1.0 == pytest.approx(core.harmonic_potential(modes, sigma2), rel=1e-8)


def test_free_energy_limits():
    unit = structure("cubic", 0.0)
    phi = driver.finite_difference(unit, driver.Settings(size=(2, 2, 2)), _harmonic(unit, (2, 2, 2)),
                                   operations(unit))
    modes = core.phonon_modes(phi, unit.get_masses())
    zero_point = 0.5 * np.sum(modes.omega[~modes.acoustic]) * core.HBAR_OMEGA_EV
    assert core.harmonic_free_energy(modes, 0.0) == pytest.approx(zero_point)
    assert core.harmonic_free_energy(modes, 1.0) == pytest.approx(zero_point, rel=1e-6)
    assert core.harmonic_free_energy(modes, 300.0) < zero_point
    assert set(PHASES) == {"cubic", "tetragonal", "orthorhombic", "rhombohedral"}
