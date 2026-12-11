#!/usr/bin/env python3
"""Fixed-cell, symmetry-constrained relaxation with an A-SDM model evaluator."""

import argparse
import json
from pathlib import Path

from ase.io import read, write

from fd2bec.asdm import driver
from fd2bec.asdm.symmetry import operations, spacegroup
from fd2bec.cli import cli

description = (
    "Relax an ASE structure with a registered model at fixed cell, projecting positions and "
    "forces onto the input structure's space group after every step."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-i", "--input", type=Path, required=True, help="input structure readable by ASE")
    parser.add_argument("-o", "--output", type=Path, required=True, help="relaxed structure (EXTXYZ)")
    parser.add_argument("-m", "--model", required=True, help="registered model name")
    parser.add_argument("--setup", default=None, help="model environment setup name")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="model parameters")
    parser.add_argument("--in-process", action="store_true", help="load the batched MACE model in-process")
    parser.add_argument("--fmax", type=float, default=1e-3, help="force convergence threshold (eV/Angstrom)")
    parser.add_argument("--max-steps", type=int, default=100, help="maximum relaxation steps")
    parser.add_argument("--max-step", type=float, default=0.04, help="maximum atomic step (Angstrom)")
    parser.add_argument("--symprec", type=float, default=1e-3, help="space-group tolerance (Angstrom)")
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    atoms = read(args.input)
    if isinstance(atoms, list):
        raise SystemExit("Input must contain exactly one structure.")
    overrides = dict(item.split("=", 1) for item in args.set)
    if args.in_process:
        evaluate = driver.batched_mace_evaluator(args.model, overrides.get("device", "cuda"))
    else:
        evaluate = driver.registry_evaluator(args.model, args.setup, overrides,
                                             workdir=args.output.parent,
                                             log=args.output.with_suffix(".model.log"))
    ops = operations(atoms, args.symprec)
    relaxed, summary = driver.relax_positions(atoms, evaluate, ops, args.fmax,
                                              args.max_steps, args.max_step)
    summary.update(spacegroup=spacegroup(relaxed, args.symprec), n_operations=len(ops))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, relaxed, format="extxyz")
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("Saved: {}".format(args.output))


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
