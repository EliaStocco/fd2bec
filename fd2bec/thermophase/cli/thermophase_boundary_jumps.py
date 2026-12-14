"""Measure observable jumps across candidate phase-boundary polylines."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fd2bec.cli import cli
from fd2bec.thermophase import arguments
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.discontinuity import (
    JumpSettings,
    boundary_jumps,
    bootstrap_jump_intervals,
    significant_jump_fraction,
)
from fd2bec.thermophase.analysis.response import field_aligned_strain

description = (
    "Test cluster-derived candidate phase boundaries with a local two-sided jump in a "
    "scalar observable. The result is evidence for a discontinuity, not by itself a "
    "thermodynamic phase-transition classification."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    arguments.add_input_dataset(parser)
    parser.add_argument("-b", "--boundaries", type=Path, required=True,
                        help="boundary dataset stem or .boundaries.csv file")
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="CSV file for one jump estimate per boundary vertex")
    parser.add_argument("--observable", required=True,
                        help="scalar or vector observable name, without the obs_ prefix")
    parser.add_argument("--component", default=None,
                        help="component of a vector/tensor observable")
    parser.add_argument("--field-aligned", action="store_true",
                        help="for a three-component vector, test |<O>·Ehat|")
    parser.add_argument("--field-aligned-strain", action="store_true",
                        help="for a symmetric strain tensor, test Ehat·<strain>·Ehat")
    parser.add_argument("--temperature-width", type=float, default=20.0, metavar="K")
    parser.add_argument("--field-width", type=float, default=2.0, metavar="MV_PER_M")
    parser.add_argument("--minimum-purity", type=float, default=0.8)
    parser.add_argument("--minimum-points", type=int, default=4)
    parser.add_argument("--z-threshold", type=float, default=1.96,
                        help="threshold used by the adjacent segment summary")
    parser.add_argument("--bootstrap-blocks", type=Path, default=None,
                        help="block-bootstrap CSV from thermophase_snapshot_blocks")
    parser.add_argument("--bootstrap-output", type=Path, default=None,
                        help="CSV for bootstrap jump intervals (requires --bootstrap-blocks)")
    return parser


def observable_values(data: ds.PhaseDiagramData, args: argparse.Namespace):
    """Resolve the requested scalar, component, or field-aligned vector."""
    if getattr(args, "field_aligned_strain", False):
        if args.component is not None or args.field_aligned:
            raise ValueError("--field-aligned-strain cannot be combined with --component or --field-aligned.")
        return field_aligned_strain(data, args.observable)["strain_parallel"].to_numpy(), (
            args.observable + "_parallel"
        )
    values = data.observable(args.observable)
    components = data.components(args.observable)
    if not components:
        if args.component is not None or args.field_aligned:
            raise ValueError("--component and --field-aligned need a vector or tensor observable.")
        return values, args.observable
    if args.field_aligned:
        if args.component is not None or values.ndim != 2 or values.shape[1] != 3:
            raise ValueError("--field-aligned needs a three-component vector and no --component.")
        axis = data.table[list(ds.FIELD_VECTOR_COLUMNS)].to_numpy(float)
        return np.abs(np.einsum("ni,ni->n", values, axis)), args.observable + "_parallel"
    if args.component is None:
        raise ValueError(
            f"{args.observable!r} has components {components}; choose --component or --field-aligned."
        )
    if args.component not in components:
        raise KeyError(f"Unknown component {args.component!r}; choose from {components}.")
    return values[:, components.index(args.component)], args.observable + "_" + args.component


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    data = ds.read(args.input)
    boundaries = ds.read_boundaries(args.boundaries)
    values, name = observable_values(data, args)
    settings = JumpSettings(
        temperature_width=args.temperature_width,
        field_width=args.field_width,
        minimum_purity=args.minimum_purity,
        minimum_points=args.minimum_points,
    )
    result = boundary_jumps(data, boundaries, values, name, settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    summary = significant_jump_fraction(result, args.z_threshold)
    summary_path = args.output.with_name(args.output.stem + ".summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"Saved: {args.output} ({len(result)} vertex estimates)")
    print(f"Saved: {summary_path} ({len(summary)} boundary segments)")
    if args.bootstrap_blocks is not None:
        blocks = ds.read_table(args.bootstrap_blocks, ("field_direction", "branch"))
        value_column = "mean_" + name
        intervals = bootstrap_jump_intervals(
            data, boundaries, blocks, value_column, name, settings,
        )
        output = args.bootstrap_output or args.output.with_name(args.output.stem + ".bootstrap.csv")
        intervals.to_csv(output, index=False)
        print(f"Saved: {output} ({len(intervals)} bootstrap jump intervals)")
    elif args.bootstrap_output is not None:
        raise ValueError("--bootstrap-output requires --bootstrap-blocks.")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
