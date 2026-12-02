"""Average-lattice structures and clustering diagnostics."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.io import read, write

from fd2bec.thermophase.md.io import read_snapshot_tables
from fd2bec.thermophase.md.structures import (
    condition_mean_cells,
    structure_name,
    write_average_structures,
)

DATA = Path(__file__).resolve().parent / "data"


def template(path):
    atoms = Atoms("BaTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5],
                                                [0, .5, .5]], cell=[4.0, 4.0, 4.0], pbc=True)
    write(path, atoms, format="extxyz")
    return atoms


def test_mean_cells_and_names():
    means = condition_mean_cells(read_snapshot_tables([DATA / "snapshots_iter0.csv"]))
    assert len(means) == 135
    snapshots = pd.read_csv(DATA / "snapshots_iter0.csv")
    first = snapshots[(snapshots.field_direction == 11) & (snapshots.field_intensity == 1.5)
                      & (snapshots.temperature == 190.0)]
    row = means[(means.field_direction == 11) & (means.field_intensity == 1.5)
                & (means.temperature == 190.0)].iloc[0]
    assert row["a"] == pytest.approx(first["a"].mean())
    assert structure_name(row) == "E011=1.5-T=190K.extxyz"


def test_structures_keep_fractional_coordinates(tmp_path):
    original = template(tmp_path / "template.extxyz")
    means = condition_mean_cells(read_snapshot_tables([DATA / "snapshots_iter1.csv"]))
    written = write_average_structures(tmp_path / "template.extxyz", tmp_path / "out", means)
    assert len(written) == 4 and (tmp_path / "out" / "average_lattice_conditions.csv").is_file()
    atoms = read(written[0])
    np.testing.assert_allclose(atoms.get_scaled_positions(wrap=False),
                               original.get_scaled_positions(wrap=False), atol=1e-9)  # EXTXYZ text precision
    np.testing.assert_allclose(atoms.cell.cellpar(), means.iloc[0][["a", "b", "c", "alpha", "beta", "gamma"]], rtol=1e-10)
    assert atoms.info["field_direction_label"] == "[001]"
    with pytest.raises(FileExistsError):
        write_average_structures(tmp_path / "template.extxyz", tmp_path / "out", means)


def run(command, *args):
    result = subprocess.run(
        [sys.executable, "-m", f"fd2bec.thermophase.cli.{command}", *map(str, args)],
        capture_output=True, text=True, env={**__import__("os").environ, "MPLBACKEND": "Agg"})
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_average_lattice_command(tmp_path):
    template(tmp_path / "template.extxyz")
    run("thermophase_md_average_lattice_extxyz", "-i", DATA / "snapshots_iter1.csv",
        "-t", tmp_path / "template.extxyz", "-o", tmp_path / "structures")
    assert len(list((tmp_path / "structures").glob("*.extxyz"))) == 4


def test_cluster_diagnostics_command(tmp_path):
    pytest.importorskip("hdbscan")
    settings = tmp_path / "settings.json"
    settings.write_text('{"features": ["polarization_without_oxn_2", "lattice_distortion", '
                        '"polarization_direction_max"], "cluster_selection_epsilon": 0.1}')
    run("thermophase_cluster_train", "-i", DATA / "snapshots_iter0.csv", "-o", tmp_path / "run",
        "--settings", settings)
    run("thermophase_cluster_plot_diagnostics", "-r", tmp_path / "run",
        "-i", DATA / "snapshots_iter0.csv")
    folder = tmp_path / "run" / "diagnostics"
    for name in ("features_density.pdf", "features_by_field_direction_temperature.pdf",
                 "cluster_scatter.pdf", "training_diagnostics.pdf"):
        assert (folder / name).stat().st_size > 0
    assert len(list((folder / "pair_plots").glob("*.pdf"))) == 3
