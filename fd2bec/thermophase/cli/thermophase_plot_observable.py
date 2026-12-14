"""Map observables of a phase-diagram dataset over temperature and field."""

# Tested by pytest: tests/thermophase/test_observables.py

import argparse
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.thermophase import arguments
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.boundaries import extract_boundaries
from fd2bec.thermophase.analysis.grids import GridSettings
from fd2bec.thermophase.analysis.observables import condition_table, observable_rows
from fd2bec.thermophase.plotting import style
from fd2bec.thermophase.plotting.maps import BoundaryLayer
from fd2bec.thermophase.plotting.observables import (
    ObservableStyle,
    direction_family_figure,
    observable_figure,
)

description = (
    "Map one or more observables (rows) for every field direction (columns), with phase "
    "boundaries overlaid: smooth interpolated maps, phase-aware triangulations, or "
    "polarization-direction families."
)

RENDERS = ("smooth", "phase-aware", "topology-aware", "direction-families", "monoclinic-families")


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    arguments.add_input_dataset(parser)
    parser.add_argument("-o", "--output", type=Path, required=True, help="output figure (PDF)")
    parser.add_argument("--observable", nargs="+", required=True,
                        help="observable name(s) without the obs_ prefix")
    parser.add_argument("--components", nargs="+", default=None,
                        help="components to map (default: all)")
    parser.add_argument("--field-aligned", action="store_true",
                        help="map n·T·n, the transverse eigenvalues and |T|_F of a tensor")
    parser.add_argument("--render", choices=RENDERS, default="smooth")
    parser.add_argument(
        "--topology-boundaries", type=Path, default=None, metavar="STEM",
        help=("bootstrap-supported first-order boundaries required by --render topology-aware; "
              "the paired phases are interpolated separately only below their endpoint"),
    )
    parser.add_argument("--supercritical-pair", nargs=2, action="append", default=[],
                        metavar=("PHASE_A", "PHASE_B"),
                        help="phase pair to merge above its supported endpoint (repeatable)")
    parser.add_argument("--supercritical-direction", action="append", default=[],
                        metavar="DIRECTION",
                        help="field direction to which supercritical merging applies (repeatable)")
    parser.add_argument("--log", action="store_true", help="logarithmic colour scale")
    parser.add_argument("--colour-scale", choices=("shared", "per-row"), default="shared")
    parser.add_argument("--colour-quantiles", nargs=2, type=float, default=None,
                        metavar=("LOW", "HIGH"), help="colour range from value quantiles")
    parser.add_argument("--mark-clipped", action="store_true",
                        help="mark conditions above the colour range with triangles")
    parser.add_argument("--labels", nargs="+", default=None, help="row/colour-bar labels")
    parser.add_argument("--colorbar-label", default=None,
                        help="label of the shared colour bar (default: the row labels)")
    parser.add_argument("--map-grid-size", type=int, default=300,
                        help="observable grid points per axis (default: %(default)s)")
    parser.add_argument("--map-smooth-sigma", type=float, default=None,
                        help="observable smoothing in grid cells (default: 3, direction maps 5)")
    parser.add_argument("--contour-levels", type=int, default=8)
    parser.add_argument("--title", default=None, help="figure title")
    parser.add_argument("--no-row-labels", action="store_true",
                        help="do not label rows on the left (colour bars still carry labels)")
    parser.add_argument("--alpha-reference", type=float, default=None,
                        help="|<P>| giving full opacity in direction maps (default: maximum)")
    parser.add_argument("-b", "--boundaries", nargs="+", type=Path, default=[], metavar="STEM",
                        help="extra boundary datasets to overlay")
    parser.add_argument("--no-computed-boundaries", action="store_true",
                        help="do not extract boundaries from the input's phase information")
    parser.add_argument("--branch", default="equilibrium", choices=ds.BRANCHES)
    parser.add_argument("--no-conditions", action="store_true", help="hide condition markers")
    parser.add_argument("--style", type=Path, default=None, help="Matplotlib style file")
    arguments.add_grid_arguments(parser)
    arguments.add_boundary_arguments(parser)
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    style.use_style(args.style)
    print(f"Reading phase-diagram dataset {args.input} ... ", end="")
    data = ds.read(args.input)
    print(f"done ({len(data.table)} conditions, method '{data.method}')")

    boundary_grid = arguments.grid_settings(args)
    layers = []
    if not args.no_computed_boundaries and data.has_phase_information:
        layers.append(BoundaryLayer(extract_boundaries(
            data, boundary_grid, arguments.boundary_settings(args), source_path=args.input, **arguments.boundary_kwargs(args))))
    for stem in args.boundaries:
        layers.append(BoundaryLayer(ds.read_boundaries(stem)))
    topology = ds.read_boundaries(args.topology_boundaries) if args.topology_boundaries else None

    families = args.render.endswith("families")
    sigma = args.map_smooth_sigma if args.map_smooth_sigma is not None else (5.0 if families else 3.0)
    map_grid = GridSettings(
        grid_size=args.map_grid_size,
        interpolation=boundary_grid.interpolation,
        fill_outside_hull=boundary_grid.fill_outside_hull,
        mirror_field=boundary_grid.mirror_field,
        smooth=sigma > 0,
        smooth_sigma=sigma,
        temperature_limits=boundary_grid.temperature_limits,
        field_limits=boundary_grid.field_limits,
    )
    obs_style = ObservableStyle(
        log=args.log,
        colour_scale=args.colour_scale.replace("-", "_"),
        contour_levels=args.contour_levels,
        show_conditions=not args.no_conditions,
        alpha_reference=args.alpha_reference,
        row_labels=not args.no_row_labels,
        colour_quantiles=tuple(args.colour_quantiles) if args.colour_quantiles else None,
        mark_clipped=args.mark_clipped,
    )

    if families:
        if len(args.observable) != 1:
            raise SystemExit("Direction-family maps take exactly one vector observable.")
        figure = direction_family_figure(
            data, args.observable[0], layers, map_grid, obs_style,
            monoclinic=args.render == "monoclinic-families", branch=args.branch)
        rows = observable_rows(data, args.observable)
    else:
        if args.render in ("phase-aware", "topology-aware") and not data.has_phase_information:
            raise SystemExit("Phase-aware maps need phase information in the dataset.")
        if args.render == "topology-aware" and topology is None:
            raise SystemExit("Topology-aware maps require --topology-boundaries from thermophase_boundary_topology.")
        rows = observable_rows(data, args.observable, args.components, args.field_aligned)
        figure = observable_figure(
            data, rows, layers, map_grid, obs_style,
            render=args.render.replace("-", "_"), branch=args.branch, labels=args.labels,
            colorbar_label=args.colorbar_label, title=args.title, topology=topology,
            supercritical_pairs=args.supercritical_pair,
            supercritical_directions=args.supercritical_direction)
    print(f"Saved: {style.save_figure(figure, args.output)}")
    table_path = Path(f"{args.output.with_suffix('')}.plotted.csv")
    condition_table(data, rows).to_csv(table_path, index=False)
    print(f"Saved: {table_path}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
