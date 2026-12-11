#!/usr/bin/env python3
"""Transition temperatures from A-SDM free energies of several phases and supercells."""

# Tested by pytest: tests/test_asdm.py

import argparse
from pathlib import Path

import pandas as pd

from fd2bec.asdm.analysis import (
    best_per_phase,
    plot_free_energies,
    relative_free_energies,
    transitions,
)
from fd2bec.cli import cli

description = (
    "Collect asdm_run results (results.csv of each chain), keep per temperature the lowest "
    "free energy of each reached phase, and report where the equilibrium phase changes "
    "(linear interpolation of the free-energy difference). Also writes all solutions as one "
    "table in the thermophase SCP results format and a plot of F - F_cubic."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-i", "--input", nargs="+", type=Path, required=True,
                        help="results.csv files or folders containing them (searched recursively)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="output prefix")
    parser.add_argument("--require-converged", action="store_true",
                        help="ignore temperatures whose iterations did not meet the tolerance")
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    files = []
    for path in args.input:
        files += sorted(path.rglob("results.csv")) if path.is_dir() else [path]
    results = pd.concat([pd.read_csv(f, dtype={"field_direction": str}) for f in files], ignore_index=True)
    print(f"Read {len(results)} solutions from {len(files)} files")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(f"{args.output}.scp_results.csv", index=False)
    best = best_per_phase(results, args.require_converged)
    relative = relative_free_energies(best)
    relative.to_csv(f"{args.output}.relative_free_energies.csv", index=False)
    found = transitions(best)
    found.to_csv(f"{args.output}.transitions.csv", index=False)
    print(found.to_string(index=False))
    plot_free_energies(relative[relative["field"] == 0], f"{args.output}.free_energies.pdf")
    print(f"Saved: {args.output}.*")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
