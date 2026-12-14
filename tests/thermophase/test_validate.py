"""thermophase_validate command."""

import subprocess
import sys

from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.boundaries import extract_boundaries
from fd2bec.thermophase.analysis.grids import GridSettings
from fd2bec.thermophase.synthetic import toy_dataset


def run(*args):
    return subprocess.run(
        [sys.executable, "-m", "fd2bec.thermophase.cli.thermophase_validate", *map(str, args)],
        capture_output=True, text=True)


def test_valid_and_invalid_files(tmp_path):
    data = toy_dataset()
    ds.write(data, tmp_path / "good")
    ds.write_boundaries(extract_boundaries(data, GridSettings(grid_size=40)), tmp_path / "good")
    result = run(tmp_path / "good", tmp_path / "good.boundaries.csv")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "VALID phase-diagram dataset" in result.stdout and "VALID boundary dataset" in result.stdout

    csv_path, _ = ds.write(data, tmp_path / "bad")
    csv_path.write_text(csv_path.read_text().replace(",011,", ",11,"), encoding="utf-8")
    result = run(tmp_path / "good", tmp_path / "bad")
    assert result.returncode != 0
    assert "INVALID dataset" in result.stdout and "three Miller indices" in result.stdout
