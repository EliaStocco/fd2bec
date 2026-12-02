"""Merge phase-diagram datasets describing the same conditions."""

# Tested by pytest: tests/thermophase/test_observables.py

import argparse
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.thermophase import dataset as ds

description = (
    "Join datasets of the same conditions, e.g. clustering phase fractions and MD "
    "observables, into one phase-diagram dataset (refuses mismatched conditions)."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-i", "--input", nargs="+", type=Path, required=True,
                        help="dataset stems (at most one with phase information)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="output dataset stem")
    parser.add_argument("--method", default=None, help="method name of the merged dataset")
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    datasets = []
    for stem in args.input:
        print(f"Reading {stem} ... ", end="")
        datasets.append(ds.read(stem))
        print(f"done (method '{datasets[-1].method}', {len(datasets[-1].table)} conditions)")
    merged = ds.merge(datasets, method=args.method)
    for path in ds.write(merged, args.output):
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
