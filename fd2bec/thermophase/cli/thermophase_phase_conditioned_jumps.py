"""Estimate boundary jumps from phase-conditioned MD snapshot populations."""

import argparse
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.discontinuity import JumpSettings, significant_jump_fraction
from fd2bec.thermophase.analysis.phase_conditioned import condition_phase_means, phase_conditioned_jumps
from fd2bec.thermophase.cli.thermophase_snapshot_blocks import mapping, snapshot_phase, snapshot_polarization
from fd2bec.thermophase.md.io import FIELD_TO_MV_PER_M, condition_columns, read_snapshot_tables

description = "Test candidate boundaries with polarization branches conditioned on snapshot phase labels."


def prepare_args(descr):
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-i", "--input", type=Path, nargs="+", required=True)
    parser.add_argument("-a", "--assignments", type=Path, required=True)
    parser.add_argument("-b", "--boundaries", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--polarization", choices=("without_oxn", "with_oxn"), default="without_oxn")
    parser.add_argument("--field-aligned", action="store_true")
    parser.add_argument("--cluster-to-phase", default=None)
    parser.add_argument("--field-to-mv-per-m", type=float, default=FIELD_TO_MV_PER_M)
    parser.add_argument("--minimum-snapshots", type=int, default=5)
    parser.add_argument("--temperature-width", type=float, default=20.0)
    parser.add_argument("--field-width", type=float, default=2.0)
    return parser


@cli(prepare_args, description)
def main(args):
    snapshots = read_snapshot_tables(args.input)
    assignments = ds.read_table(args.assignments, ("field_direction", "branch"))
    conditions = condition_columns(snapshots, args.field_to_mv_per_m)
    phase = snapshot_phase(assignments, len(snapshots), mapping(args.cluster_to_phase))
    values, name = snapshot_polarization(snapshots, conditions, args.polarization, args.field_aligned)
    means = condition_phase_means(conditions, values, phase)
    boundaries = ds.read_boundaries(args.boundaries)
    settings = JumpSettings(args.temperature_width, args.field_width)
    estimates = phase_conditioned_jumps(means, boundaries, name, settings, args.minimum_snapshots)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(args.output, index=False)
    summary = significant_jump_fraction(estimates)
    summary.to_csv(args.output.with_name(args.output.stem + ".summary.csv"), index=False)
    means.to_csv(args.output.with_name(args.output.stem + ".phase_means.csv"), index=False)
    print(f"Saved: {args.output} ({len(estimates)} estimates)")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
