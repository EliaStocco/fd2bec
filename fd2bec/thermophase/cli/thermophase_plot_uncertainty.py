"""Map the phase-assignment uncertainty of a phase-diagram dataset."""

# Tested by pytest: tests/thermophase/test_uncertainty.py

import argparse
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.thermophase import arguments
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.boundaries import extract_boundaries
from fd2bec.thermophase.analysis.uncertainty import (
    WITH,
    WITHOUT,
    smooth_condition_values,
    uncertainty_table,
)
from fd2bec.thermophase.plotting import style
from fd2bec.thermophase.plotting.maps import BoundaryLayer
from fd2bec.thermophase.plotting.uncertainty import uncertainty_figure

description = (
    "Map the phase-assignment uncertainty 1 - max(physical fraction) per condition, "
    "with 'unassigned' counted as uncertain and among physical phases only."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    arguments.add_input_dataset(parser)
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="output stem: writes <stem>_with_unassigned.pdf, "
                             "<stem>_without_unassigned.pdf and <stem>.csv")
    parser.add_argument("--no-smooth-uncertainty", action="store_true")
    parser.add_argument("--smooth-temperature", type=float, default=10.0, help="K")
    parser.add_argument("--smooth-field", type=float, default=2.0, help="MV/m")
    parser.add_argument("-b", "--boundaries", nargs="+", type=Path, default=[], metavar="STEM")
    parser.add_argument("--no-computed-boundaries", action="store_true")
    parser.add_argument("--branch", default="equilibrium", choices=ds.BRANCHES)
    parser.add_argument("--style", type=Path, default=None, help="Matplotlib style file")
    arguments.add_grid_arguments(parser)
    arguments.add_boundary_arguments(parser)
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    style.use_style(args.style)
    data = ds.read(args.input)
    if not data.has_phase_information:
        raise SystemExit("The dataset holds observables only; there is no uncertainty to map.")
    grid = arguments.grid_settings(args)
    layers = [] if args.no_computed_boundaries else [BoundaryLayer(extract_boundaries(
        data, grid, arguments.boundary_settings(args), source_path=args.input, **arguments.boundary_kwargs(args)))]
    layers += [BoundaryLayer(ds.read_boundaries(stem)) for stem in args.boundaries]

    table = uncertainty_table(data)
    columns = {WITH: WITH, WITHOUT: WITHOUT}
    if not args.no_smooth_uncertainty:
        for column in (WITH, WITHOUT):
            table = smooth_condition_values(table, column, args.smooth_temperature, args.smooth_field)
            columns[column] = f"{column}_smoothed"
    limits = (grid.temperature_limits, grid.field_limits)
    for column, suffix, title in (
        (WITH, "with_unassigned", "Phase uncertainty ('unassigned' counts as no physical phase)"),
        (WITHOUT, "without_unassigned", "Phase uncertainty among assigned conditions"),
    ):
        figure = uncertainty_figure(table, columns[column], layers, limits=limits,
                                    branch=args.branch, title=title)
        print(f"Saved: {style.save_figure(figure, Path(f'{args.output}_{suffix}.pdf'))}")
    csv_path = Path(f"{args.output}.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
