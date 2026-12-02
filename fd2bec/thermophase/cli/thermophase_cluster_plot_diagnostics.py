"""Diagnostic figures of a clustering run (features, clusters, pair plots, training)."""

# Tested by pytest: tests/thermophase/test_structures.py

import argparse
import json
from pathlib import Path

import pandas as pd

from fd2bec.cli import cli
from fd2bec.thermophase.clustering.diagnostics import (
    cluster_scatter_figure,
    feature_density_figure,
    features_by_direction_figure,
    pair_figures,
    training_figure,
)
from fd2bec.thermophase.clustering.hdbscan_model import ClusteringSettings, snapshot_features
from fd2bec.thermophase.clustering.to_dataset import DEFAULT_CLUSTER_TO_PHASE, parse_cluster_to_phase
from fd2bec.thermophase.config import settings_from
from fd2bec.thermophase.md.io import condition_columns, read_snapshot_tables
from fd2bec.thermophase.plotting.style import save_figure

description = (
    "Plot the diagnostics of a thermophase_cluster_train run: feature density, features by "
    "field direction, labelled clusters, robust-scaled pair plots and training summary."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-r", "--run", type=Path, required=True,
                        help="folder written by thermophase_cluster_train")
    parser.add_argument("-i", "--input", nargs="+", type=Path, required=True,
                        help="the snapshot CSV file(s) used for that run")
    parser.add_argument("-o", "--output-dir", type=Path, default=None,
                        help="figure folder (default: <run>/diagnostics)")
    parser.add_argument("--cluster-to-phase", default=None, help="JSON object or file")
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    summary = json.loads((args.run / "clustering_summary.json").read_text(encoding="utf-8"))
    settings = settings_from(ClusteringSettings, summary["settings"], "clustering")
    assignments = pd.read_csv(args.run / "assignments.csv", dtype={"field_direction": str},
                              float_precision="round_trip")
    snapshots = read_snapshot_tables(args.input)
    features = snapshot_features(snapshots, settings)
    conditions = condition_columns(snapshots)
    mapping = dict(DEFAULT_CLUSTER_TO_PHASE)
    if args.cluster_to_phase:
        path = Path(args.cluster_to_phase)
        mapping = parse_cluster_to_phase(json.loads(path.read_text() if path.is_file()
                                                    else args.cluster_to_phase))
    output = args.output_dir or args.run / "diagnostics"
    x, y = settings.display
    figures = [
        ("features_density.pdf", feature_density_figure(features, x, y)),
        ("features_by_field_direction_temperature.pdf",
         features_by_direction_figure(features, conditions, x, y)),
        ("cluster_scatter.pdf", cluster_scatter_figure(assignments, x, y, mapping)),
        ("training_diagnostics.pdf", training_figure(assignments)),
    ]
    figures += [(f"pair_plots/{name}.pdf", figure)
                for name, figure in pair_figures(assignments, list(settings.features))]
    for name, figure in figures:
        print(f"Saved: {save_figure(figure, output / name)}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
