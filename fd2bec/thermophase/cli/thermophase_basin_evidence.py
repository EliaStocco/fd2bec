"""Measure one- versus two-basin evidence from raw polarization snapshots."""

import argparse
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.thermophase.analysis.bimodality import condition_basin_evidence
from fd2bec.thermophase.cli.thermophase_snapshot_blocks import snapshot_polarization
from fd2bec.thermophase.md.io import FIELD_TO_MV_PER_M, condition_columns, read_snapshot_tables

description = "Compare one- and two-basin Gaussian models of a snapshot polarization observable per T--E condition."


def prepare_args(descr):
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-i", "--input", type=Path, nargs="+", required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--polarization", choices=("without_oxn", "with_oxn"), default="without_oxn")
    parser.add_argument("--field-aligned", action="store_true")
    parser.add_argument("--field-to-mv-per-m", type=float, default=FIELD_TO_MV_PER_M)
    parser.add_argument("--minimum-samples", type=int, default=40)
    parser.add_argument("--minimum-weight", type=float, default=0.1)
    parser.add_argument("--minimum-separation", type=float, default=2.0)
    return parser


@cli(prepare_args, description)
def main(args):
    snapshots = read_snapshot_tables(args.input)
    conditions = condition_columns(snapshots, args.field_to_mv_per_m)
    values, _name = snapshot_polarization(snapshots, conditions, args.polarization, args.field_aligned)
    result = condition_basin_evidence(
        conditions, values, minimum_samples=args.minimum_samples,
        minimum_weight=args.minimum_weight, minimum_separation=args.minimum_separation,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Saved: {args.output} ({len(result)} conditions; {int(result['two_basin'].sum())} two-basin)")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
