"""Cluster MD snapshots with HDBSCAN on collective variables (or reuse a model)."""

# Tested by pytest: tests/thermophase/test_clustering.py

import argparse
import json
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.thermophase.clustering.hdbscan_model import (
    DIPOLE_CONVENTIONS,
    ClusteringSettings,
    fit,
    load_model,
    model_description,
    predict,
    save_model,
    silhouette,
)
from fd2bec.thermophase.config import settings_from
from fd2bec.thermophase.md.io import FIELD_TO_MV_PER_M, read_snapshot_tables
from fd2bec.thermophase.provenance import file_record, now_iso

description = (
    "Train HDBSCAN on robust-scaled per-snapshot features (or label new snapshots with a "
    "saved model) and write the model, its JSON description and per-snapshot assignments."
)

FLAG_TO_SETTING = {
    "features": "features",
    "display_features": "display_features",
    "dipole_convention": "dipole_convention",
    "min_cluster_size": "min_cluster_size",
    "min_samples": "min_samples",
    "cluster_selection_method": "cluster_selection_method",
    "cluster_selection_epsilon": "cluster_selection_epsilon",
    "analysis_rows": "analysis_rows",
    "random_state": "random_state",
}


def _rows(value: str):
    """``'all'`` (kept as text so it differs from 'not given') or a row count."""
    return "all" if value.lower() in ("all", "none") else int(value)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-i", "--input", nargs="+", type=Path, required=True,
                        help="snapshot CSV file(s), concatenated in order")
    parser.add_argument("-o", "--output-dir", type=Path, required=True,
                        help="folder for the model, assignments and summary")
    parser.add_argument("--settings", type=Path, default=None,
                        help="JSON object of clustering settings (flags below override it)")
    parser.add_argument("--reuse-model", type=Path, default=None,
                        help="label the input with this saved model instead of training")
    parser.add_argument("--features", nargs="+", default=None, help="clustering features")
    parser.add_argument("--display-features", nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--dipole-convention", choices=sorted(DIPOLE_CONVENTIONS), default=None)
    parser.add_argument("--min-cluster-size", type=int, default=None)
    parser.add_argument("--min-samples", type=int, default=None)
    parser.add_argument("--cluster-selection-method", choices=("eom", "leaf"), default=None)
    parser.add_argument("--cluster-selection-epsilon", type=float, default=None)
    parser.add_argument("--analysis-rows", type=_rows, default=None,
                        help="maximum training rows, or 'all'")
    parser.add_argument("--random-state", type=int, default=None)
    parser.add_argument("--field-to-mv-per-m", type=float, default=FIELD_TO_MV_PER_M,
                        help="field_intensity × this = MV/m (default: %(default)s)")
    return parser


def settings_from_args(args: argparse.Namespace) -> ClusteringSettings:
    values = {}
    if args.settings is not None:
        values.update(json.loads(args.settings.read_text(encoding="utf-8")))
    for flag, name in FLAG_TO_SETTING.items():
        value = getattr(args, flag)
        if value is not None:
            values[name] = value
    if values.get("analysis_rows") == "all":
        values["analysis_rows"] = None
    return settings_from(ClusteringSettings, values, "clustering")


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    settings = settings_from_args(args)
    print(f"Reading {len(args.input)} snapshot table(s) ... ", end="")
    snapshots = read_snapshot_tables(args.input)
    print(f"done ({len(snapshots):,} snapshots)")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.reuse_model is None:
        print("Training HDBSCAN ... ", end="")
        result = fit(snapshots, settings, field_to_mv_per_m=args.field_to_mv_per_m)
        print("done")
        description_json = model_description(result.model, settings, result.summary, args.input)
        for path in save_model(result.model, output / "hdbscan_model", description_json):
            print(f"Saved: {path}")
    else:
        print(f"Labelling with saved model {args.reuse_model} ... ", end="")
        result = predict(snapshots, load_model(args.reuse_model), settings,
                         field_to_mv_per_m=args.field_to_mv_per_m)
        print("done")
        result.summary["reused_model"] = file_record(args.reuse_model)

    scaled = result.assignments[[f"scaled_{f}" for f in settings.features]].to_numpy(float)
    labels = result.assignments["cluster"].to_numpy()
    result.summary["silhouette_non_noise"] = silhouette(scaled, labels, random_state=settings.random_state)
    result.summary.update(created=now_iso(), inputs=[file_record(p) for p in args.input],
                          settings={k: v for k, v in settings.to_dict().items()})

    assignments_path = output / "assignments.csv"
    result.assignments.to_csv(assignments_path, index=False)
    summary_path = output / "clustering_summary.json"
    summary_path.write_text(json.dumps(result.summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Saved: {assignments_path}")
    print(f"Saved: {summary_path}")
    print(f"Clusters: {result.summary['n_clusters']}; noise: {result.summary['noise_fraction']:.1%}")
    for cluster, size in result.summary["cluster_sizes"].items():
        print(f"  cluster {cluster:>3}: {size:>8,} snapshots")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
