#!/usr/bin/env python3
"""Run the anharmonic special-displacement method for one phase over temperatures."""

# Tested by pytest: tests/test_asdm.py

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read

from fd2bec.asdm import driver
from fd2bec.asdm.phases import PHASES, lookup_cell, phase_structure
from fd2bec.cli import cli

description = (
    "Self-consistent anharmonic phonons (A-SDM, Zacharias et al. PRB 108, 035155) for one "
    "BaTiO3-type phase in an LxLxL supercell, temperature by temperature (each starting from "
    "the previous solution). Energies and forces come from a model stored with "
    "fd2bec_store_model. Writes one row per temperature in the thermophase SCP results format."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--cells", type=Path, required=True, help="cell table from asdm_phase_cells")
    parser.add_argument("-L", "--size", type=int, required=True, help="supercell repetitions per axis")
    parser.add_argument("-t", "--temperatures", nargs="+", type=float, required=True,
                        help="temperatures in K, in the order they are solved")
    parser.add_argument("-m", "--model", required=True, help="registered model name")
    parser.add_argument("--setup", default=None, help="model environment setup name")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="model parameters")
    parser.add_argument("-o", "--output", type=Path, required=True, help="output folder")
    parser.add_argument("--field", type=float, default=0.0, help="field magnitude in MV/m")
    parser.add_argument("--field-direction", default="001", help="Miller indices, e.g. 001")
    parser.add_argument("--n-pairs", type=int, default=2)
    parser.add_argument("--min-iterations", type=int, default=6)
    parser.add_argument("--max-iterations", type=int, default=16)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--first-min-iterations", type=int, default=12,
                        help="minimum iterations at the first temperature of a chain (finite-difference start)")
    parser.add_argument("--first-max-iterations", type=int, default=40,
                        help="maximum iterations at the first temperature of a chain")
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--tolerance-mev", type=float, default=0.5,
                        help="standard error of the windowed free energy per cell (meV)")
    parser.add_argument("--cutoff", type=float, default=None, help="real-space cutoff (Å)")
    parser.add_argument("--polar-displacement", type=float, default=0.08,
                        help="initial Ti displacement along the polar axis (Å)")
    parser.add_argument("--initial-structure", type=Path, default=None,
                        help="ASE-readable unit-cell structure used at the first temperature; "
                             "its fractional coordinates are retained while the cell comes from --cells")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--in-process", action="store_true",
                        help="load the (i-PI BatchedMACE) model once in this Python process; needs "
                             "the model environment; device from --set device=... (default cuda)")
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    from fd2bec.thermophase.dataset import direction_label, direction_vector

    args.output.mkdir(parents=True, exist_ok=True)
    direction = direction_label(args.field_direction)
    if args.field and not args.in_process:
        raise SystemExit("Fields need the in-process evaluator (--in-process): it adds −μ·E and Z*·E.")
    #: 1 MV/m = 1e-4 V/Å
    field_vector = direction_vector(direction) * args.field * 1e-4
    settings = driver.Settings(size=(args.size,) * 3, n_pairs=args.n_pairs,
                               min_iterations=args.min_iterations, max_iterations=args.max_iterations,
                               window=args.window, beta=args.beta, tolerance_mev=args.tolerance_mev,
                               cutoff=args.cutoff, seed=args.seed,
                               field=tuple(direction_vector(direction)) if args.field else None)
    overrides = dict(item.split("=", 1) for item in args.set)
    if args.in_process:
        evaluate = driver.batched_mace_evaluator(args.model, overrides.get("device", "cuda"),
                                                 field_vector if args.field else None)
    else:
        evaluate = driver.registry_evaluator(args.model, args.setup, overrides, workdir=args.output,
                                             log=args.output / "model.log")
    cells = pd.read_csv(args.cells)
    results_path = args.output / "results.csv"
    state_path = args.output / "state.npz"
    log_file = (args.output / "iterations.jsonl").open("a")
    done = pd.read_csv(results_path) if results_path.is_file() else pd.DataFrame()
    state = driver.load_state(state_path) if state_path.is_file() else None
    (args.output / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2))

    for temperature in args.temperatures:
        if not done.empty and np.isclose(done["temperature"], temperature).any():
            print(f"T = {temperature} K already done")
            continue
        cell = lookup_cell(cells, args.phase, temperature)
        if state is None:
            if args.initial_structure is None:
                unit = phase_structure(args.phase, cell, args.polar_displacement)
            else:
                unit = read(args.initial_structure)
                if isinstance(unit, list):
                    raise SystemExit("--initial-structure must contain exactly one structure.")
                if len(unit) != 5:
                    raise SystemExit("--initial-structure must be the five-atom BaTiO3 unit cell.")
                unit = driver.rescale(unit, cell)
            from fd2bec.asdm.symmetry import operations

            ops = operations(unit, settings.symprec, settings.field)
            print(f"Finite-difference start: {len(ops)} symmetry operations")
            state = driver.State(unit=unit, phi=driver.finite_difference(unit, settings, evaluate, ops))
            # The harmonic start may be far from self-consistency (soft modes): iterate longer.
            current = dataclasses.replace(settings, min_iterations=args.first_min_iterations,
                                          max_iterations=args.first_max_iterations)
        else:
            state.unit = driver.rescale(state.unit, cell)
            current = settings

        def log(line, temperature=temperature):
            log_file.write(line + "\n")
            log_file.flush()

        row = driver.solve_temperature(state, temperature, current, evaluate, log)
        row.update(phase=args.phase, field=args.field, field_direction=direction, branch="equilibrium",
                   supercell=args.size)
        print(json.dumps(row))
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(results_path, index=False)
        driver.save_state(state, state_path, settings)
    log_file.close()
    print(f"Saved: {results_path}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
