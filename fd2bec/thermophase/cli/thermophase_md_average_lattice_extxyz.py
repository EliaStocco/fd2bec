"""Write one structure per condition with the condition-mean cell."""

# Tested by pytest: tests/thermophase/test_structures.py

import argparse
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.thermophase.md.io import FIELD_TO_MV_PER_M, read_snapshot_tables
from fd2bec.thermophase.md.structures import condition_mean_cells, write_average_structures

description = (
    "Average a, b, c, alpha, beta, gamma over the snapshots of every condition and apply the "
    "mean cell to a template EXTXYZ, keeping its fractional coordinates."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-i", "--input", nargs="+", type=Path, required=True,
                        help="snapshot CSV file(s)")
    parser.add_argument("-t", "--template", type=Path, required=True, help="periodic template EXTXYZ")
    parser.add_argument("-o", "--output-dir", type=Path, required=True,
                        help="new (or empty) output folder")
    parser.add_argument("--field-to-mv-per-m", type=float, default=FIELD_TO_MV_PER_M)
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    means = condition_mean_cells(read_snapshot_tables(args.input))
    written = write_average_structures(args.template, args.output_dir, means,
                                       args.field_to_mv_per_m)
    print(f"Wrote {len(written)} EXTXYZ structures to: {args.output_dir}")
    print(f"Condition manifest: {args.output_dir / 'average_lattice_conditions.csv'}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
