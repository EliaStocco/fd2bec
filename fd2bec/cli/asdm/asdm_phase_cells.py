#!/usr/bin/env python3
"""Per-phase pseudo-cubic cells versus temperature from zero-field MD averages."""

# Tested by pytest: tests/test_asdm.py

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fd2bec.asdm.phases import md_phase_cells
from fd2bec.cli import cli

description = (
    "Build the cell table used by asdm_run: for each phase (cubic, tetragonal, "
    "orthorhombic, rhombohedral) and temperature, symmetric cell parameters from the "
    "zero-field MD conditions where that phase dominates (nearest observed temperature "
    "outside its range). Inputs are thermophase datasets (MD observables and phase fractions)."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("--observables", type=Path, required=True,
                        help="<stem>.conditions.csv with obs_lattice_length_* and obs_lattice_angle_*")
    parser.add_argument("--fractions", type=Path, required=True,
                        help="<stem>.conditions.csv with fraction_<phase> columns")
    parser.add_argument("--repetitions", type=int, required=True, help="MD supercell size per axis")
    parser.add_argument("-t", "--temperatures", nargs=3, type=float, required=True,
                        metavar=("START", "STOP", "STEP"), help="temperature grid in K (inclusive)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="output CSV")
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    keys = ["temperature", "field", "field_direction", "branch"]
    observables = pd.read_csv(args.observables, dtype={"field_direction": str})
    fractions = pd.read_csv(args.fractions, dtype={"field_direction": str})
    columns = [c for c in fractions if c.startswith("fraction_") and c != "fraction_unassigned"]
    fractions["label"] = fractions[columns].idxmax(axis=1).str.replace("fraction_", "", regex=False)
    merged = observables.merge(fractions[keys + ["label"]], on=keys, how="inner")
    start, stop, step = args.temperatures
    temperatures = np.arange(start, stop + step / 2, step)
    cells = md_phase_cells(merged, merged["label"], temperatures, args.repetitions)
    cells.to_csv(args.output, index=False)
    print(cells.to_string(index=False))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
