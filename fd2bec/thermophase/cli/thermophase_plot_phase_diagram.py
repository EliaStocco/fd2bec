"""Plot a phase diagram from any phase-diagram dataset, with boundary overlays."""

# Tested by pytest: tests/thermophase/test_thermophase_cli.py

import argparse
from pathlib import Path

import pandas as pd

from fd2bec.cli import cli
from fd2bec.thermophase import arguments
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.boundaries import extract_boundaries
from fd2bec.thermophase.analysis.phase_map import condition_summary, grid_table, phase_map
from fd2bec.thermophase.plotting import style
from fd2bec.thermophase.plotting.maps import BoundaryLayer, MapStyle, phase_diagram_figure

description = (
    "Plot the dominant-phase map of a phase-diagram dataset (one panel per field "
    "direction) with boundaries (label-based or free-energy crossings) and, optionally, boundary datasets from "
    "other methods overlaid for comparison."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    arguments.add_input_dataset(parser)
    parser.add_argument("-o", "--output", type=Path, required=True, help="output figure (PDF)")
    parser.add_argument(
        "-b",
        "--boundaries",
        nargs="+",
        type=Path,
        default=[],
        metavar="STEM",
        help="extra boundary datasets to overlay (stems or .boundaries.csv files)",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="legend labels: one for the computed boundaries, then one per --boundaries",
    )
    parser.add_argument(
        "--no-computed-boundaries",
        action="store_true",
        help="do not extract and draw boundaries from the input dataset",
    )
    parser.add_argument(
        "--boundaries-only", action="store_true", help="draw boundaries without the coloured map"
    )
    parser.add_argument(
        "--topology-boundaries",
        type=Path,
        default=None,
        metavar="STEM",
        help=("bootstrap-supported first-order boundaries; phase labels in a pair are merged "
              "above the supported critical field"),
    )
    parser.add_argument(
        "--supercritical-blend-width",
        type=float,
        default=0.5,
        metavar="MV_PER_M",
        help="colour-blending half-width around a critical endpoint (default: %(default)s)",
    )
    parser.add_argument(
        "--supercritical-pair", nargs=2, action="append", default=[], metavar=("PHASE_A", "PHASE_B"),
        help="phase pair to merge above its supported endpoint (repeatable)",
    )
    parser.add_argument(
        "--supercritical-direction", action="append", default=[], metavar="DIRECTION",
        help="field direction to which supercritical merging applies (repeatable)",
    )
    parser.add_argument("--branch", default="equilibrium", choices=ds.BRANCHES)
    parser.add_argument("--no-conditions", action="store_true", help="hide condition markers")
    parser.add_argument("--no-legend", action="store_true", help="hide the legends")
    parser.add_argument("--figsize", nargs=2, type=float, default=None, metavar=("W", "H"))
    parser.add_argument("--style", type=Path, default=None, help="Matplotlib style file")
    parser.add_argument(
        "--save-grid-data",
        action="store_true",
        help="also write the interpolated grid as <output>.grid.csv (can be several MB)",
    )
    arguments.add_grid_arguments(parser)
    arguments.add_boundary_arguments(parser)
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    style.use_style(args.style)
    print(f"Reading phase-diagram dataset {args.input} ... ", end="")
    data = ds.read(args.input)
    print(f"done ({len(data.table)} conditions, method '{data.method}')")
    if not data.has_phase_information:
        raise SystemExit("The dataset holds observables only; there is no phase map to plot.")

    grid_settings = arguments.grid_settings(args)
    labels = list(args.labels or [])
    layers = []
    if not args.no_computed_boundaries:
        computed = extract_boundaries(
            data, grid_settings, arguments.boundary_settings(args), source_path=args.input, **arguments.boundary_kwargs(args)
        )
        layers.append(BoundaryLayer(computed, label=labels.pop(0) if labels else None))
    for stem in args.boundaries:
        print(f"Reading boundary dataset {stem} ... ", end="")
        layers.append(BoundaryLayer(ds.read_boundaries(stem), label=labels.pop(0) if labels else None))
        print("done")
    topology = None
    if args.topology_boundaries is not None:
        print(f"Reading topology-supported boundaries {args.topology_boundaries} ... ", end="")
        topology = ds.read_boundaries(args.topology_boundaries)
        print("done")

    defaults = MapStyle()
    map_style = MapStyle(
        figsize=tuple(args.figsize) if args.figsize else defaults.figsize,
        show_conditions=not args.no_conditions,
        show_legend=not args.no_legend,
        supercritical_blend_width=args.supercritical_blend_width,
    )
    figure = phase_diagram_figure(
        data,
        layers,
        grid_settings,
        map_style,
        branch=args.branch,
        show_map=not args.boundaries_only,
        topology=topology,
        supercritical_pairs=args.supercritical_pair,
        supercritical_directions=args.supercritical_direction,
    )
    print(f"Saved: {style.save_figure(figure, args.output)}")

    stem = args.output.with_suffix("")
    summary_path = Path(f"{stem}.plotted.csv")
    condition_summary(data).to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")

    if args.save_grid_data:
        tables = [
            grid_table(phase_map(data.select(field_direction=d, branch=args.branch), grid_settings),
                       field_direction=d, branch=args.branch)
            for d in data.field_directions()
            if not data.select(field_direction=d, branch=args.branch).table.empty
        ]
        grid_path = Path(f"{stem}.grid.csv")
        pd.concat(tables, ignore_index=True).to_csv(grid_path, index=False)
        print(f"Saved: {grid_path}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
