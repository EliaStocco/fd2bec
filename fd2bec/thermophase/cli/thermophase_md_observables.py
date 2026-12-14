"""Average MD snapshot observables per condition into a phase-diagram dataset."""

# Tested by pytest: tests/thermophase/test_observables.py

import argparse
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.md.io import FIELD_TO_MV_PER_M, read_snapshot_tables
from fd2bec.thermophase.md.observables import condition_observables
from fd2bec.thermophase.provenance import provenance

description = (
    "Average snapshot observables (|P|, <P>, lattice lengths/angles/distortion, dielectric "
    "tensor from polarization fluctuations) per condition and write an observables dataset."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-i", "--input", nargs="+", type=Path, required=True,
                        help="snapshot CSV file(s), concatenated in order")
    parser.add_argument("-o", "--output", type=Path, required=True, help="output dataset stem")
    parser.add_argument("--material", default="", help="material name stored in the sidecar")
    parser.add_argument("--field-to-mv-per-m", type=float, default=FIELD_TO_MV_PER_M,
                        help="field_intensity × this = MV/m (default: %(default)s)")
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    print(f"Reading {len(args.input)} snapshot table(s) ... ", end="")
    snapshots = read_snapshot_tables(args.input)
    print(f"done ({len(snapshots):,} snapshots)")
    print("Averaging observables per condition ... ", end="")
    data = condition_observables(
        snapshots,
        args.field_to_mv_per_m,
        material=args.material,
        provenance=provenance(config={"field_to_mv_per_m": args.field_to_mv_per_m},
                              inputs=args.input),
    )
    print(f"done ({len(data.table):,} conditions)")
    for path in ds.write(data, args.output):
        print(f"Saved: {path}")
    print("Observables: " + ", ".join(data.observables()))


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
