"""Turn per-snapshot cluster assignments into a phase-diagram dataset."""

# Tested by pytest: tests/thermophase/test_clustering.py

import argparse
import json
from pathlib import Path

import pandas as pd

from fd2bec.cli import cli
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.clustering.to_dataset import (
    DEFAULT_CLUSTER_TO_PHASE,
    assignments_to_dataset,
    cluster_to_phase_record,
    parse_cluster_to_phase,
)
from fd2bec.thermophase.provenance import provenance

description = (
    "Count clustered snapshots per condition and phase and write the phase fractions "
    "as a phase-diagram dataset (<stem>.conditions.csv + <stem>.meta.json)."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-a", "--assignments", type=Path, required=True,
                        help="assignments.csv written by thermophase_cluster_train")
    parser.add_argument("-o", "--output", type=Path, required=True, help="output dataset stem")
    parser.add_argument(
        "--cluster-to-phase",
        default=None,
        help="JSON object (or file) mapping cluster numbers to phase names; default "
        + json.dumps(cluster_to_phase_record(DEFAULT_CLUSTER_TO_PHASE)),
    )
    parser.add_argument("--material", default="", help="material name stored in the sidecar")
    parser.add_argument("--summary", type=Path, default=None,
                        help="clustering_summary.json to record in the provenance")
    return parser


def _mapping(value):
    if value is None:
        return dict(DEFAULT_CLUSTER_TO_PHASE)
    path = Path(value)
    text = path.read_text(encoding="utf-8") if path.is_file() else value
    return parse_cluster_to_phase(json.loads(text))


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    mapping = _mapping(args.cluster_to_phase)
    print(f"Reading {args.assignments} ... ", end="")
    assignments = pd.read_csv(args.assignments, dtype={"field_direction": str, "branch": str},
                              float_precision="round_trip")
    print(f"done ({len(assignments):,} labelled snapshots)")
    inputs = [args.assignments] + ([args.summary] if args.summary is not None else [])
    data = assignments_to_dataset(
        assignments,
        mapping,
        material=args.material,
        provenance=provenance(
            config={"cluster_to_phase": cluster_to_phase_record(mapping)},
            inputs=inputs,
            packages=("fd2bec", "numpy", "pandas", "scikit-learn", "hdbscan"),
        ),
    )
    for path in ds.write(data, args.output):
        print(f"Saved: {path}")
    print(f"Conditions: {len(data.table):,}; field directions: {data.field_directions()}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
