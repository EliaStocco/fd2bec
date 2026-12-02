"""MD observables, field-aligned tensors, direction families and observable maps."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.grids import GridSettings
from fd2bec.thermophase.analysis.observables import (
    direction_family_grid,
    field_aligned_tensor,
    family_distances,
    observable_rows,
)
from fd2bec.thermophase.md.io import read_snapshot_tables
from fd2bec.thermophase.md.observables import (
    ANGSTROM_CUBED,
    ANGSTROM_SQUARED,
    BOLTZMANN_CONSTANT,
    ELEMENTARY_CHARGE,
    VACUUM_PERMITTIVITY,
    condition_observables,
    dielectric_tensor,
)
from fd2bec.thermophase.synthetic import toy_dataset

DATA = Path(__file__).resolve().parent / "data"


def test_dielectric_fluctuation_formula():
    rng = np.random.default_rng(0)
    covariance = np.array([[4.0, 1.0, 0.0], [1.0, 2.0, 0.5], [0.0, 0.5, 1.0]]) * 1e-6
    p = rng.multivariate_normal([0.01, 0.0, -0.02], covariance, size=200)  # e/Å²
    volume = np.full(200, 64000.0)  # Å³
    tensor = dielectric_tensor(p, volume, 300.0)
    expected = np.eye(3) + 64000.0 * ANGSTROM_CUBED * np.cov(
        p * ELEMENTARY_CHARGE / ANGSTROM_SQUARED, rowvar=False
    ) / (VACUUM_PERMITTIVITY * BOLTZMANN_CONSTANT * 300.0)
    np.testing.assert_allclose(tensor, expected, rtol=1e-12)
    np.testing.assert_allclose(tensor, tensor.T)
    # A constant polarization offset does not change the fluctuation tensor.
    np.testing.assert_allclose(dielectric_tensor(p + 0.5, volume, 300.0), tensor, rtol=1e-9)
    with pytest.raises(ValueError, match="positive"):
        dielectric_tensor(p, volume, 0.0)


@pytest.fixture(scope="module")
def observables():
    return condition_observables(read_snapshot_tables([DATA / "snapshots_iter0.csv"]))


def test_condition_observables_on_fixture(observables):
    assert len(observables.table) == 135 and not observables.has_phase_information
    assert (observables.observable("samples") == 20).all()
    snapshots = read_snapshot_tables([DATA / "snapshots_iter0.csv"])
    first = snapshots[(snapshots.temperature == 70.0) & (snapshots.field_intensity == 0.0)
                      & (snapshots.field_direction == 1)]
    row = observables.table.query("temperature == 70.0 and field == 0.0 and field_direction == '001'")
    np.testing.assert_allclose(row["obs_lattice_length_a"], first["a"].mean())
    p = first[["dipole_without_oxn_x", "dipole_without_oxn_y", "dipole_without_oxn_z"]].to_numpy() \
        / first["cell_volume"].to_numpy()[:, None]
    np.testing.assert_allclose(row["obs_polarization_norm_without_oxn"], np.linalg.norm(p, axis=1).mean())
    for name in ("polarization_without_oxn", "polarization_with_oxn", "dielectric_without_oxn",
                 "lattice_angle", "lattice_distortion", "cell_volume"):
        assert name in observables.observables()
    assert observables.units("obs_lattice_angle") == "deg"


def test_field_aligned_tensor_by_hand():
    table = pd.DataFrame({
        "temperature": [300.0, 300.0], "field": [1.0, 1.0], "field_direction": ["001", "111"],
        "branch": ["equilibrium"] * 2,
        "obs_t_xx": [1.0, 1.0], "obs_t_yy": [2.0, 2.0], "obs_t_zz": [3.0, 3.0],
        "obs_t_xy": [0.0, 0.0], "obs_t_xz": [0.0, 0.0], "obs_t_yz": [0.0, 0.0],
    })
    data = ds.create(table, method="t", columns={"obs_t": {
        "units": "1", "components": ["xx", "yy", "zz", "xy", "xz", "yz"]}})
    aligned = field_aligned_tensor(data, "t")
    np.testing.assert_allclose(aligned.loc[0, ["parallel", "transverse_min", "transverse_max"]], [3, 1, 2])
    np.testing.assert_allclose(aligned.loc[1, "parallel"], 2.0)  # (1 + 2 + 3) / 3
    np.testing.assert_allclose(aligned["frobenius"], np.sqrt(14.0))
    # The transverse eigenvalues and the parallel value conserve the trace.
    np.testing.assert_allclose(aligned.loc[1, ["parallel", "transverse_min", "transverse_max"]].sum(), 6.0)


def test_family_distances_vanish_on_their_families():
    q = np.array([[0, 0, 1], [0, 0.5, 0.5], [1 / 3] * 3, [0.1, 0.1, 0.8], [0.1, 0.45, 0.45], [0, 0.3, 0.7]])
    distances = family_distances(q)
    for index in range(6):
        assert distances[index, index] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("monoclinic", [False, True])
def test_direction_families_of_polarization_along_the_field(monoclinic):
    data = toy_dataset(temperatures=np.arange(80.0, 361.0, 40.0))
    expected = {"001": "[001]", "011": "[011]", "111": "[111]"}
    for direction, family in expected.items():
        series = data.select(field_direction=direction)
        grid = direction_family_grid(series, series.observable("polarization"),
                                     GridSettings(grid_size=40, smooth_sigma=2.0), monoclinic=monoclinic)
        polarized = grid.valid & (grid.intensity > 1e-3)
        assert {grid.families[i] for i in np.unique(grid.family[polarized])} == {family}


def test_observable_rows(observables):
    rows = observable_rows(observables, ["lattice_length"], ["a", "c"])
    assert [name for name, _, _ in rows] == ["lattice_length_a", "lattice_length_c"]
    rows = observable_rows(observables, ["dielectric_without_oxn"], field_aligned=True)
    assert [name.rsplit("_oxn_", 1)[1] for name, _, _ in rows] == [
        "parallel", "transverse_min", "transverse_max", "frobenius"]
    with pytest.raises(KeyError, match="no component"):
        observable_rows(observables, ["lattice_length"], ["d"])


def run(command, *args):
    result = subprocess.run(
        [sys.executable, "-m", f"fd2bec.thermophase.cli.{command}", *map(str, args)],
        capture_output=True, text=True, env={**__import__("os").environ, "MPLBACKEND": "Agg"})
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_observables_merge_and_every_rendering(tmp_path):
    run("thermophase_md_observables", "-i", DATA / "snapshots_iter0.csv", "-o", tmp_path / "obs",
        "--material", "BaTiO3")
    fractions = toy_dataset(temperatures=[70.0, 100.0, 130.0, 160.0, 190.0, 220.0, 250.0, 280.0, 300.0],
                            fields=[0.0, 5.0, 10.0, 15.0, 20.0], polarization=False)
    ds.write(fractions, tmp_path / "fractions")
    run("thermophase_merge", "-i", tmp_path / "fractions", tmp_path / "obs", "-o", tmp_path / "merged")
    merged = ds.read(tmp_path / "merged")
    assert merged.has_fractions and "dielectric_without_oxn" in merged.observables()
    common = ["-i", tmp_path / "merged", "--grid-size", 60, "--map-grid-size", 50]
    for name, options in {
        "norm": ["--observable", "polarization_norm_without_oxn"],
        "lattice": ["--observable", "lattice_distortion", "lattice_anisotropy", "--colour-scale", "per-row"],
        "dielectric": ["--observable", "dielectric_without_oxn", "--field-aligned", "--render",
                       "phase-aware", "--log", "--colour-scale", "per-row", "--no-row-labels"],
        "families": ["--observable", "polarization_without_oxn", "--render", "direction-families"],
        "monoclinic": ["--observable", "polarization_without_oxn", "--render", "monoclinic-families"],
    }.items():
        run("thermophase_plot_observable", *common, "-o", tmp_path / f"{name}.pdf", *options)
        assert (tmp_path / f"{name}.pdf").stat().st_size > 0
        assert (tmp_path / f"{name}.plotted.csv").is_file()
