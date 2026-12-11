"""Average snapshot observables separately for each phase at each condition."""

import argparse
import json
from pathlib import Path

import pandas as pd

from fd2bec.cli import cli
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.clustering.to_dataset import DEFAULT_CLUSTER_TO_PHASE, parse_cluster_to_phase
from fd2bec.thermophase.md import phase_resolved
from fd2bec.thermophase.md.io import FIELD_TO_MV_PER_M, read_snapshot_tables
from fd2bec.thermophase.provenance import provenance

description = (
    "Average snapshot observables (|P|, <P>, lattice, strain, dielectric tensor) per condition "
    "and per phase, using the per-snapshot cluster assignments (unassigned is a phase of its "
    "own). Input of the 'snapshot' source of thermophase_plot_piecewise."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-i", "--input", nargs="+", type=Path, required=True,
                        help="snapshot CSV file(s), in the order used for clustering")
    parser.add_argument("-a", "--assignments", type=Path, required=True,
                        help="clustering assignments.csv")
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="output stem (writes STEM.csv and STEM.meta.json)")
    parser.add_argument("--cluster-to-phase", type=Path, default=None,
                        help="JSON cluster → phase mapping (default: the original workflow's)")
    parser.add_argument("--min-snapshots", type=int, default=10,
                        help="snapshots of a phase needed at a condition (default: %(default)s)")
    parser.add_argument("--field-to-mv-per-m", type=float, default=FIELD_TO_MV_PER_M,
                        help="field_intensity × this = MV/m (default: %(default)s)")
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    mapping = (parse_cluster_to_phase(json.loads(args.cluster_to_phase.read_text()))
               if args.cluster_to_phase else DEFAULT_CLUSTER_TO_PHASE)
    print(f"Reading {len(args.input)} snapshot table(s) ... ", end="")
    snapshots = read_snapshot_tables(args.input)
    print(f"done ({len(snapshots):,} snapshots)")
    assignments = ds.read_table(args.assignments, string_columns=("field_direction", "branch"))
    phases = phase_resolved.snapshot_phases(snapshots, assignments, mapping,
                                            args.field_to_mv_per_m)
    print("Averaging observables per condition and phase ... ", end="")
    table = phase_resolved.phase_resolved_observables(snapshots, phases, args.field_to_mv_per_m,
                                                      args.min_snapshots)
    print(f"done ({len(table):,} rows)")
    counts = table.groupby("phase").size()
    print("Conditions per phase: " + ", ".join(f"{p} {n}" for p, n in counts.items()))
    inputs = list(args.input) + [args.assignments]
    if args.cluster_to_phase:
        inputs.append(args.cluster_to_phase)
    paths = phase_resolved.write(
        table, args.output, min_snapshots=args.min_snapshots,
        provenance=provenance(config={"field_to_mv_per_m": args.field_to_mv_per_m,
                                      "min_snapshots": args.min_snapshots,
                                      "cluster_to_phase": {str(k): v for k, v in mapping.items()}},
                              inputs=inputs))
    for path in paths.values():
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
