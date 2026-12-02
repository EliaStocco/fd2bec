"""Extract phase boundaries from a phase-diagram dataset."""

# Tested by pytest: tests/thermophase/test_thermophase_cli.py

import argparse
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.thermophase import arguments
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.boundaries import extract_boundaries

description = (
    "Extract phase boundaries from any phase-diagram dataset: label-based (zero contours "
    "of pairwise phase-fraction differences where both phases dominate) or, for "
    "free-energy datasets, free-energy crossings and optionally metastability limits. "
    "Writes <stem>.boundaries.csv + <stem>.boundaries.meta.json."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    arguments.add_input_dataset(parser)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="output stem (default: the input stem)",
    )
    arguments.add_grid_arguments(parser)
    arguments.add_boundary_arguments(parser)
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    print(f"Reading phase-diagram dataset {args.input} ... ", end="")
    data = ds.read(args.input)
    print(f"done ({len(data.table)} conditions, method '{data.method}')")

    print("Extracting boundaries ... ", end="")
    boundaries = extract_boundaries(
        data,
        arguments.grid_settings(args),
        arguments.boundary_settings(args),
        source_path=args.input, **arguments.boundary_kwargs(args),
    )
    n_segments = boundaries.table["segment"].nunique() if not boundaries.table.empty else 0
    print(f"done ({n_segments} polylines)")

    output = args.output if args.output is not None else ds.dataset_stem(args.input)
    csv_path, meta_path = ds.write_boundaries(boundaries, output)
    print(f"Saved: {csv_path}")
    print(f"Saved: {meta_path}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
