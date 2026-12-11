"""Build paired observable/phase blocks from ordered MD snapshots."""

import argparse
import json
from pathlib import Path

import numpy as np

from fd2bec.cli import cli
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.block_bootstrap import bootstrap_blocks, condition_blocks
from fd2bec.thermophase.clustering.to_dataset import (
    DEFAULT_CLUSTER_TO_PHASE,
    parse_cluster_to_phase,
)
from fd2bec.thermophase.md.io import FIELD_TO_MV_PER_M, condition_columns, read_snapshot_tables
from fd2bec.thermophase.md.observables import CONVENTIONS
from fd2bec.thermophase.md.polarization import polarization

description = (
    "Create time-contiguous per-condition blocks containing a polarization observable "
    "and cluster-derived phase fractions.  Optional bootstrap replicates resample "
    "whole blocks, retaining their correlation."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-i", "--input", type=Path, nargs="+", required=True,
                        help="ordered snapshot CSV file(s), concatenated in this order")
    parser.add_argument("-a", "--assignments", type=Path, required=True,
                        help="per-snapshot assignments.csv from thermophase_cluster_train")
    parser.add_argument("-o", "--output", type=Path, required=True, help="block-statistics CSV")
    parser.add_argument("--polarization", choices=sorted(CONVENTIONS), default="without_oxn",
                        help="dipole convention (default: %(default)s)")
    parser.add_argument("--field-aligned", action="store_true",
                        help="use |P dot Ehat| instead of |P|")
    parser.add_argument("--block-size", type=int, default=10, metavar="SNAPSHOTS",
                        help="consecutive snapshots per block (default: %(default)s)")
    parser.add_argument("--bootstrap-resamples", type=int, default=0, metavar="N",
                        help="also write N resampled condition means")
    parser.add_argument("--seed", type=int, default=0, help="random seed for block bootstrap")
    parser.add_argument("--field-to-mv-per-m", type=float, default=FIELD_TO_MV_PER_M)
    parser.add_argument("--cluster-to-phase", default=None,
                        help="JSON object or file mapping cluster numbers to phase names")
    return parser


def mapping(value):
    """Read an optional cluster-to-phase JSON mapping."""
    if value is None:
        return dict(DEFAULT_CLUSTER_TO_PHASE)
    path = Path(value)
    return parse_cluster_to_phase(json.loads(path.read_text(encoding="utf-8") if path.is_file() else value))


def snapshot_phase(assignments, n_snapshots, cluster_to_phase):
    """Return assignment labels aligned to the original snapshot row order."""
    required = {"source_row", "cluster"}
    missing = required - set(assignments)
    if missing:
        raise KeyError("Assignments are missing: " + ", ".join(sorted(missing)))
    ordered = assignments.sort_values("source_row")
    rows = ordered["source_row"].to_numpy(int)
    if len(rows) != n_snapshots or not np.array_equal(rows, np.arange(n_snapshots)):
        raise ValueError("Assignments must contain every snapshot exactly once (source_row = 0..N-1).")
    labels = ordered["cluster"].map(cluster_to_phase)
    if labels.isna().any():
        unknown = sorted(ordered.loc[labels.isna(), "cluster"].unique().tolist())
        raise ValueError(f"Unmapped cluster labels: {unknown}")
    return labels.to_numpy(object)


def snapshot_polarization(snapshots, conditions, convention, field_aligned):
    """Calculate the selected snapshot polarization invariant in e/Å²."""
    values = polarization(snapshots, CONVENTIONS[convention])
    if not field_aligned:
        return np.linalg.norm(values, axis=1), "polarization_norm_" + convention
    axes = np.array([ds.direction_vector(label) for label in conditions["field_direction"]])
    return np.abs(np.einsum("ni,ni->n", values, axes)), "polarization_" + convention + "_parallel"


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    snapshots = read_snapshot_tables(args.input)
    assignments = ds.read_table(args.assignments, ("field_direction", "branch"))
    conditions = condition_columns(snapshots, args.field_to_mv_per_m)
    phase = snapshot_phase(assignments, len(snapshots), mapping(args.cluster_to_phase))
    values, name = snapshot_polarization(snapshots, conditions, args.polarization, args.field_aligned)
    blocks = condition_blocks(conditions, {name: values}, phase, block_size=args.block_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    blocks.to_csv(args.output, index=False)
    print(f"Saved: {args.output} ({len(blocks)} trajectory blocks)")
    if args.bootstrap_resamples:
        bootstrapped = bootstrap_blocks(blocks, args.bootstrap_resamples, args.seed)
        output = args.output.with_name(args.output.stem + ".bootstrap.csv")
        bootstrapped.to_csv(output, index=False)
        print(f"Saved: {output} ({len(bootstrapped)} condition replicates)")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
