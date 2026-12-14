"""Command-line tests of the thermophase_* scripts.

Consumer commands run on synthetic datasets of every kind (fractions, labels,
free energies), which no simulation method produced: this is the test that
the consumers are method-agnostic.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.synthetic import toy_dataset

CLI_ROOT = Path(__file__).resolve().parents[2] / "fd2bec" / "thermophase" / "cli"
COMMANDS = sorted(p.stem for p in CLI_ROOT.glob("thermophase_*.py"))


def run(command, *args, cwd=None):
    result = subprocess.run(
        [sys.executable, "-m", f"fd2bec.thermophase.cli.{command}", *map(str, args)],
        capture_output=True,
        text=True,
        cwd=cwd,
        env={"MPLBACKEND": "Agg", **__import__("os").environ},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_commands_exist():
    assert {"thermophase_boundaries", "thermophase_plot_phase_diagram"} <= set(COMMANDS)


@pytest.mark.parametrize("command", COMMANDS)
def test_help_works_without_optional_dependencies(command):
    assert "usage:" in run(command, "--help")


@pytest.mark.parametrize("kind", ["fractions", "labels", "free_energy"])
def test_boundaries_and_phase_diagram_for_every_kind(tmp_path, kind):
    ds.write(toy_dataset(kind=kind), tmp_path / kind)
    run("thermophase_boundaries", "-i", tmp_path / kind, "--grid-size", 80)
    boundaries = ds.read_boundaries(tmp_path / kind)
    assert not boundaries.table.empty

    figure = tmp_path / f"{kind}.pdf"
    run("thermophase_plot_phase_diagram", "-i", tmp_path / kind, "-o", figure,
        "--grid-size", 80, "--save-grid-data")
    assert figure.stat().st_size > 0
    assert (tmp_path / f"{kind}.plotted.csv").is_file()
    assert (tmp_path / f"{kind}.grid.csv").is_file()


def test_overlaying_boundaries_from_another_method(tmp_path):
    """MD-like fractions with boundaries from an SCP-like free-energy dataset on top."""
    ds.write(toy_dataset(kind="fractions", seed=1), tmp_path / "md")
    ds.write(toy_dataset(kind="free_energy"), tmp_path / "scp")
    run("thermophase_boundaries", "-i", tmp_path / "scp", "--grid-size", 60)
    out = run(
        "thermophase_plot_phase_diagram", "-i", tmp_path / "md", "-o", tmp_path / "both.pdf",
        "-b", tmp_path / "scp.boundaries.csv", "--labels", "MD clustering", "SCP",
        "--grid-size", 60, "--boundaries-only",
    )
    assert "Reading boundary dataset" in out
    assert (tmp_path / "both.pdf").stat().st_size > 0


def test_observables_only_dataset_is_refused(tmp_path):
    data = toy_dataset()
    table = data.table.drop(columns=[c for c in data.table if c.startswith("fraction_")] + ["n_samples"])
    columns = {k: v for k, v in data.columns.items() if k.startswith("obs_")}
    ds.write(ds.create(table, method="observables", columns=columns), tmp_path / "obs")
    result = subprocess.run(
        [sys.executable, "-m", "fd2bec.thermophase.cli.thermophase_plot_phase_diagram",
         "-i", str(tmp_path / "obs"), "-o", str(tmp_path / "x.pdf")],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "observables only" in result.stdout + result.stderr
