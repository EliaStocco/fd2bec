"""Possibilistic (multi-label) memberships of MD snapshots to fixed reference clusters."""

# Tested by pytest: tests/thermophase/test_possibilistic.py

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fd2bec.cli import cli
from fd2bec.thermophase.clustering.hdbscan_model import ClusteringSettings, snapshot_features
from fd2bec.thermophase.clustering.possibilistic import (
    METRICS,
    by_condition,
    fit_reference,
    membership_table,
)
from fd2bec.thermophase.clustering.to_dataset import parse_cluster_to_phase
from fd2bec.thermophase.config import settings_from
from fd2bec.thermophase.md.io import FIELD_TO_MV_PER_M, condition_columns, read_snapshot_tables
from fd2bec.thermophase.provenance import file_record, now_iso

description = (
    "Score every snapshot against fixed reference clusters (e.g. HDBSCAN phases at E = 0) "
    "with possibilistic c-means memberships (Krishnapuram & Keller 1993): one value in "
    "[0, 1] per cluster, not constrained to add up to 1."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-i", "--input", nargs="+", type=Path, required=True,
                        help="snapshot CSV file(s) to score")
    parser.add_argument("-r", "--reference", type=Path, required=True,
                        help="assignments CSV of the reference snapshots (feature columns + labels)")
    parser.add_argument("-o", "--output-dir", type=Path, required=True)
    parser.add_argument("--settings", type=Path, default=None,
                        help="clustering settings JSON (features, dipole convention)")
    parser.add_argument("--label-column", default="cluster",
                        help="column of --reference with the crisp labels (default: %(default)s)")
    parser.add_argument("--exclude", type=int, nargs="*", default=[-1],
                        help="labels that give no prototype (default: -1, noise)")
    parser.add_argument("--cluster-to-phase", type=Path, default=None,
                        help="JSON cluster → phase map; names the membership columns")
    parser.add_argument("--metric", choices=METRICS, default="mahalanobis")
    parser.add_argument("-m", "--fuzzifier", type=float, default=2.0,
                        help="PCM fuzzifier m > 1 (default: %(default)s)")
    parser.add_argument("-K", "--eta-scale", type=float, default=1.0,
                        help="eta_i = K × mean squared distance of the members (default: %(default)s)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="membership threshold of the per-condition fractions (default: %(default)s)")
    parser.add_argument("--field-to-mv-per-m", type=float, default=FIELD_TO_MV_PER_M)
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    values = json.loads(args.settings.read_text(encoding="utf-8")) if args.settings else {}
    settings = settings_from(ClusteringSettings, values, "clustering")
    features = list(settings.features)

    reference = pd.read_csv(args.reference, dtype={"field_direction": str})
    missing = sorted(set(features + [args.label_column]) - set(reference.columns))
    if missing:
        raise SystemExit(f"--reference is missing columns: {missing}")
    x_reference = reference[features].to_numpy(float)
    # Robust scaling of the reference set (as for HDBSCAN): affects only the
    # Euclidean metric, and the conditioning of the Mahalanobis one.
    center = np.median(x_reference, axis=0)
    q1, q3 = np.percentile(x_reference, [25, 75], axis=0)
    scale = np.where(q3 - q1 > 0, q3 - q1, 1.0)
    names = None
    if args.cluster_to_phase is not None:
        names = parse_cluster_to_phase(json.loads(args.cluster_to_phase.read_text(encoding="utf-8")))
    model = fit_reference(
        x_reference, reference[args.label_column].to_numpy(int), features=features, names=names,
        exclude=args.exclude, metric=args.metric, m=args.fuzzifier, eta_scale=args.eta_scale,
        scale_center=center, scale=scale,
    )
    model.info.update(created=now_iso(), reference=file_record(args.reference),
                      label_column=args.label_column)

    print(f"Reading {len(args.input)} snapshot table(s) ... ", end="")
    snapshots = read_snapshot_tables(args.input)
    print(f"done ({len(snapshots):,} snapshots)")
    derived = snapshot_features(snapshots, settings)
    valid = np.isfinite(derived[features].to_numpy(float)).all(axis=1)
    rows = derived.index[valid]
    table = condition_columns(snapshots.loc[rows], args.field_to_mv_per_m).reset_index(drop=True)
    table.insert(0, "source_row", rows.to_numpy())
    for name in features:
        table[name] = derived.loc[rows, name].to_numpy(float)
    table = pd.concat([table, membership_table(model, table[features].to_numpy(float))], axis=1)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    model.info["inputs"] = [file_record(p) for p in args.input]
    paths = [model.save(output / "possibilistic_model.json"), output / "memberships.csv",
             output / "memberships_by_condition.csv"]
    table.to_csv(paths[1], index=False)
    by_condition(table, model.names, threshold=args.threshold).to_csv(paths[2], index=False)
    for path in paths:
        print(f"Saved: {path}")
    print(f"Scored {len(table):,} snapshots ({int((~valid).sum())} skipped: non-finite features)")
    for name, eta in zip(model.names, model.eta):
        column = table[f"membership_{name}"]
        print(f"  {name:>14}: eta = {eta:.3g}; mean membership {column.mean():.3f}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
