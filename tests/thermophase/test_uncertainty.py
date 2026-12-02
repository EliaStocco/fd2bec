"""Uncertainty and active-learning proposals: formulas, regression and commands."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.proposals import ProposalSettings, propose
from fd2bec.thermophase.analysis.uncertainty import (
    WITH,
    WITHOUT,
    smooth_condition_values,
    uncertainty_table,
)
from fd2bec.thermophase.clustering.to_dataset import assignments_to_dataset
from fd2bec.thermophase.md.io import condition_columns, read_snapshot_tables

DATA = Path(__file__).resolve().parent / "data"
REFERENCE = DATA / "reference"
# config/base.json proposal settings, with the fixture's larger triangle edge.
ORIGINAL = ProposalSettings(
    n_points=16, temperature_range=(65, 305, 1), field_range=(0, 20, 0.2),
    min_distance_to_existing=3.0, smooth_temperature=10.0, smooth_field=2.0,
    min_proposal_separation=9.0, max_triangle_edge=0.35,
    temperature_limits=(65, 305), field_limits=(-0.5, 20.5),
)


@pytest.fixture(scope="module")
def fixture_dataset():
    """Phase fractions from the original 'full' run's saved cluster labels."""
    snapshots = read_snapshot_tables([DATA / "snapshots_iter0.csv"])
    saved = pd.read_csv(REFERENCE / "full_assignments.csv")
    assignments = condition_columns(snapshots.loc[saved["source_row"]]).reset_index(drop=True)
    assignments["cluster"] = saved["cluster"].to_numpy()
    return assignments_to_dataset(assignments)


def test_uncertainty_formulas():
    table = pd.DataFrame({
        "temperature": [100.0, 200.0, 300.0], "field": [0.0] * 3, "field_direction": ["001"] * 3,
        "branch": ["equilibrium"] * 3, "n_samples": [10] * 3,
        "fraction_cubic": [0.6, 0.0, 0.5], "fraction_tetragonal": [0.2, 0.0, 0.5],
        "fraction_unassigned": [0.2, 1.0, 0.0],
    })
    result = uncertainty_table(ds.create(table, method="t", phases=["cubic", "tetragonal", "unassigned"]))
    np.testing.assert_allclose(result[WITH], [0.4, 1.0, 0.5])
    np.testing.assert_allclose(result[WITHOUT], [0.25, np.nan, 0.5])
    np.testing.assert_allclose(result["unassigned_fraction"], [0.2, 1.0, 0.0])


def test_smoothing_keeps_constants_and_respects_directions():
    table = pd.DataFrame({"temperature": [100.0, 110.0, 100.0], "field": [0.0, 0.0, 0.0],
                          "field_direction": ["001", "001", "111"], "branch": ["equilibrium"] * 3,
                          "u": [0.3, 0.3, 0.9]})
    smoothed = smooth_condition_values(table, "u", 10.0, 2.0)
    np.testing.assert_allclose(smoothed["u_smoothed"], [0.3, 0.3, 0.9])


def test_uncertainty_matches_original(fixture_dataset):
    reference = pd.read_csv(REFERENCE / "full_uncertainty.csv")
    reference["field_direction"] = reference["field_direction"].map(lambda v: str(v).zfill(3))
    reference["field"] = reference["field_intensity"]  # already in MV/m in this table
    result = propose(fixture_dataset, ORIGINAL).conditions
    merged = result.merge(reference, on=["temperature", "field", "field_direction"])
    assert len(merged) == 135
    for mine, theirs in [(WITH, "uncertainty_with_noise"), (WITHOUT, "uncertainty_without_noise"),
                         (f"{WITH}_smoothed", "uncertainty_with_noise_smoothed"),
                         (f"{WITHOUT}_smoothed", "uncertainty_without_noise_smoothed")]:
        np.testing.assert_allclose(merged[mine], merged[theirs], rtol=0, atol=1e-12)


def test_proposals_match_original(fixture_dataset):
    reference = pd.read_csv(REFERENCE / "full_proposals.csv")
    proposals = propose(fixture_dataset, ORIGINAL).proposals
    assert len(proposals) == len(reference) == 48
    np.testing.assert_array_equal(proposals["field_direction"],
                                  reference["field_direction"].map(lambda v: str(v).zfill(3)))
    np.testing.assert_allclose(proposals["temperature"], reference["temperature"])
    np.testing.assert_allclose(proposals["field"], reference["field_intensity_MV_m"])
    np.testing.assert_allclose(proposals["acquisition_score"], reference["acquisition_score"], atol=1e-12)
    assert list(proposals["selection_tier"]) == list(reference["selection_tier"])


def test_proposals_respect_spacing_and_novelty(fixture_dataset):
    settings = ProposalSettings(**{**ORIGINAL.__dict__, "n_points": 5})
    proposals = propose(fixture_dataset, settings).proposals
    strict = proposals[proposals["selection_tier"] == "strict"]
    scaled = np.column_stack([strict["temperature"] / 1.0, strict["field"] / 0.2])
    distances = np.linalg.norm(scaled[:, None] - scaled[None, :], axis=-1)
    assert distances[np.triu_indices(len(strict), 1)].min() >= 9.0
    assert (strict["distance_to_existing_grid_steps"] >= 3.0).all()
    assert (strict["uncertainty"] >= 0.1).all()


def run(command, *args):
    result = subprocess.run(
        [sys.executable, "-m", f"fd2bec.thermophase.cli.{command}", *map(str, args)],
        capture_output=True, text=True, env={**__import__("os").environ, "MPLBACKEND": "Agg"})
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_uncertainty_and_proposal_commands(tmp_path, fixture_dataset):
    ds.write(fixture_dataset, tmp_path / "md")
    limits = ["--temperature-limits", 65, 305, "--field-limits", -0.5, 20.5, "--grid-size", 80]
    run("thermophase_plot_uncertainty", "-i", tmp_path / "md", "-o", tmp_path / "unc", *limits)
    for name in ("unc_with_unassigned.pdf", "unc_without_unassigned.pdf", "unc.csv"):
        assert (tmp_path / name).is_file()
    settings = tmp_path / "proposal_settings.json"
    settings.write_text(pd.Series({k: v for k, v in ORIGINAL.__dict__.items()
                                   if k not in ("temperature_limits", "field_limits")}).to_json())
    run("thermophase_propose_conditions", "-i", tmp_path / "md", "-o", tmp_path / "al",
        "--label", "three_feature_uncertainty", "--settings", settings,
        "--field-to-mv-per-m", 10, *limits)
    folder = tmp_path / "al" / "three_feature_uncertainty"
    written = pd.read_csv(folder / "active_learning_three_feature_uncertainty_suggestions__field_direction_001.csv",
                          dtype={"field_direction": str})
    np.testing.assert_allclose(written["field_intensity"], written["field"] / 10.0)
    assert (folder / "proposed_conditions.pdf").is_file() and (folder / "proposal_settings.json").is_file()
