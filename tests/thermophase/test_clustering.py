"""Clustering producer: regression against the original workflow, and the CLI chain.

References in data/reference were produced by the original scripts on the
same fixtures (see data/README.md).
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.clustering.relabel import relabel_by_zero_field_temperature
from fd2bec.thermophase.clustering.to_dataset import (
    assignments_to_dataset,
    parse_cluster_to_phase,
    phase_counts,
)
from fd2bec.thermophase.md.io import read_snapshot_tables

DATA = Path(__file__).resolve().parent / "data"
REFERENCE = DATA / "reference"
ORIGINAL_SETTINGS = dict(  # config/base.json + polarization_lattice_direction_max.json
    features=("polarization_without_oxn_2", "lattice_distortion", "polarization_direction_max"),
    display_features=("polarization_without_oxn_2", "lattice_distortion"),
    min_cluster_size=100,
    min_samples=100,
    cluster_selection_method="eom",
    cluster_selection_epsilon=0.1,
)


# ----------------------------------------------------------- without hdbscan


def test_relabel_orders_clusters_from_hot_to_cold_at_zero_field():
    labels = np.array([5, 5, 7, 7, 9, 9, -1])
    temperature = np.array([300, 310, 100, 120, 200, 210, 50])
    field = np.zeros(7)
    new, mapping, ranking, reference = relabel_by_zero_field_temperature(labels, temperature, field)
    assert mapping == {5: 0, 9: 1, 7: 2} and reference == 0.0
    np.testing.assert_array_equal(new, [0, 0, 2, 2, 1, 1, -1])


def test_cluster_to_phase_mapping():
    assert parse_cluster_to_phase({"-1": "noise", "0": "cubic"}) == {-1: "unassigned", 0: "cubic"}
    with pytest.raises(ValueError, match="Unknown phase"):
        parse_cluster_to_phase({"0": "liquid"})
    assignments = pd.DataFrame(
        {"temperature": [100.0] * 3, "field": [0.0] * 3, "field_direction": ["001"] * 3,
         "branch": ["equilibrium"] * 3, "cluster": [0, 0, 4]}
    )
    with pytest.raises(ValueError, match="Unmapped cluster labels: \\[4\\]"):
        phase_counts(assignments, {0: "cubic", -1: "unassigned"})
    data = assignments_to_dataset(assignments, {0: "cubic", 4: "unassigned"})
    np.testing.assert_allclose(data.table[["fraction_cubic", "fraction_unassigned"]], [[2 / 3, 1 / 3]])
    assert data.table["n_samples"].tolist() == [3]


# -------------------------------------------------------------- regression


def reference_conditions(run):
    ref = pd.read_csv(REFERENCE / f"{run}_conditions.csv")
    ref["field_direction"] = ref["field_direction"].map(lambda v: str(v).zfill(3))
    ref["field"] = ref["field_intensity"] * 10.0
    return ref


@pytest.fixture(scope="module")
def runs():
    pytest.importorskip("hdbscan")
    from fd2bec.thermophase.clustering.hdbscan_model import ClusteringSettings, fit, predict

    iteration0 = read_snapshot_tables([DATA / "snapshots_iter0.csv"])
    both = read_snapshot_tables([DATA / "snapshots_iter0.csv", DATA / "snapshots_iter1.csv"])
    full = fit(iteration0, ClusteringSettings(**ORIGINAL_SETTINGS))
    return {
        "full": full,
        "sampled": fit(iteration0, ClusteringSettings(**ORIGINAL_SETTINGS, analysis_rows=1500)),
        "reuse": predict(both, full.model, ClusteringSettings(**ORIGINAL_SETTINGS)),
    }


@pytest.mark.parametrize("run", ["full", "sampled", "reuse"])
def test_assignments_match_original_workflow(runs, run):
    reference = pd.read_csv(REFERENCE / f"{run}_assignments.csv").sort_values("source_row")
    ported = runs[run].assignments.sort_values("source_row")
    np.testing.assert_array_equal(ported["source_row"], reference["source_row"])
    np.testing.assert_array_equal(ported["cluster"], reference["cluster"])
    # Labels must be identical; strengths (in [0, 1]) may differ by last-bit
    # rounding between numpy/scikit-learn versions (1.2e-12 seen in CI).
    np.testing.assert_allclose(
        ported["membership_strength"], reference["membership_strength"], rtol=0, atol=1e-9
    )


@pytest.mark.parametrize("run", ["full", "sampled"])
def test_cluster_renumbering_matches_original(runs, run):
    reference = json.loads((REFERENCE / f"{run}_metadata.json").read_text())
    ported = runs[run].summary["cluster_label_ordering"]["old_to_new"]
    assert {str(k): v for k, v in ported.items()} == reference["cluster_label_ordering"]["old_to_new"]


@pytest.mark.parametrize("run", ["full", "sampled", "reuse"])
def test_condition_counts_match_original_workflow(runs, run):
    data = assignments_to_dataset(runs[run].assignments)
    reference = reference_conditions(run)
    merged = data.table.merge(reference, on=["temperature", "field", "field_direction"],
                              how="outer", indicator=True)
    assert (merged["_merge"] == "both").all()
    np.testing.assert_array_equal(merged["n_samples"], merged["n_frames_total"])
    for phase, original in [("cubic", "cubic"), ("tetragonal", "tetragonal"),
                            ("orthorhombic", "orthorhombic"), ("rhombohedral", "rhombohedral"),
                            ("unassigned", "noise")]:
        counts = merged[f"fraction_{phase}"] * merged["n_samples"]
        np.testing.assert_allclose(counts, merged[original], atol=1e-9)


# ---------------------------------------------------------------- CLI chain


def run_cli(command, *args):
    result = subprocess.run(
        [sys.executable, "-m", f"fd2bec.thermophase.cli.{command}", *map(str, args)],
        capture_output=True, text=True, env={**__import__("os").environ, "MPLBACKEND": "Agg"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_train_reuse_dataset_and_plot_chain(tmp_path):
    pytest.importorskip("hdbscan")
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({**ORIGINAL_SETTINGS, "analysis_rows": 1500}))
    run_cli("thermophase_cluster_train", "-i", DATA / "snapshots_iter0.csv",
            "-o", tmp_path / "train", "--settings", settings, "--analysis-rows", "all")
    summary = json.loads((tmp_path / "train" / "clustering_summary.json").read_text())
    assert summary["n_assigned_rows"] == 2700  # the flag overrode the settings file
    description = json.loads((tmp_path / "train" / "hdbscan_model.json").read_text())
    assert len(description["scaler"]["center"]) == 3 and description["old_to_new"]

    run_cli("thermophase_cluster_train", "-i", DATA / "snapshots_iter0.csv",
            DATA / "snapshots_iter1.csv", "-o", tmp_path / "reuse", "--settings", settings,
            "--reuse-model", tmp_path / "train" / "hdbscan_model.joblib")
    reused = pd.read_csv(REFERENCE / "reuse_assignments.csv")
    got = pd.read_csv(tmp_path / "reuse" / "assignments.csv").sort_values("source_row")
    np.testing.assert_array_equal(got["cluster"], reused.sort_values("source_row")["cluster"])

    run_cli("thermophase_cluster_to_dataset", "-a", tmp_path / "reuse" / "assignments.csv",
            "-o", tmp_path / "md", "--material", "BaTiO3",
            "--summary", tmp_path / "reuse" / "clustering_summary.json")
    data = ds.read(tmp_path / "md")
    assert data.method == "md-hdbscan" and data.meta["material"] == "BaTiO3"
    assert data.meta["provenance"]["config"]["cluster_to_phase"]["-1"] == "unassigned"
    assert len(data.table) == 139

    run_cli("thermophase_plot_phase_diagram", "-i", tmp_path / "md", "-o", tmp_path / "md.pdf",
            "--grid-size", 80)
    assert (tmp_path / "md.pdf").stat().st_size > 0
