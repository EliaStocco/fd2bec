"""Map field-derivative responses (dielectric, piezoelectric) over temperature and field."""

# Tested by pytest: tests/thermophase/test_response.py

import argparse
from pathlib import Path

import pandas as pd

from fd2bec.cli import cli
from fd2bec.thermophase import arguments
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.boundaries import extract_boundaries
from fd2bec.thermophase.analysis.response import (
    FIELD_ALIGNED_STRAINS,
    ResponseSettings,
    condition_samples,
    differential_susceptibility,
    field_aligned_strain,
    piezoelectric_components,
    response_axes,
    strain_response,
)
from fd2bec.thermophase.plotting import style
from fd2bec.thermophase.plotting.maps import BoundaryLayer
from fd2bec.thermophase.plotting.response import Panel, ResponseStyle, response_figure

description = (
    "Map field derivatives at fixed temperature: the differential dielectric response "
    "from <P>, or the piezoelectric strain response (strain components, field-aligned "
    "strain invariants, or reconstructed d_iJ) from the mean strain tensor."
)

RESPONSES = ("differential-dielectric", "strain", "strain-field-aligned", "strain-components")
STRAIN_LABELS = {"11": r"$d\varepsilon_{11}/dE$", "22": r"$d\varepsilon_{22}/dE$",
                 "33": r"$d\varepsilon_{33}/dE$", "23": r"$d\varepsilon_{23}/dE$",
                 "13": r"$d\varepsilon_{13}/dE$", "12": r"$d\varepsilon_{12}/dE$"}
ALIGNED_LABELS = {
    "strain_parallel": r"$d\varepsilon_{\parallel}/dE$",
    "strain_transverse_mean": r"$d\varepsilon_{\perp}/dE$",
    "strain_parallel_transverse_shear": r"$d\gamma_{\parallel\perp}/dE$",
    "strain_transverse_deviatoric": r"$d\gamma_{\perp\mathrm{dev}}/dE$",
}


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    arguments.add_input_dataset(parser)
    parser.add_argument("-o", "--output", type=Path, required=True, help="output figure (PDF)")
    parser.add_argument("--response", choices=RESPONSES, required=True)
    parser.add_argument("--polarization", default="polarization_with_oxn",
                        help="vector observable <P> in e/Å² (default: %(default)s)")
    parser.add_argument("--strain", default="strain", help="strain tensor observable")
    parser.add_argument("--response-grid-size", type=int, default=300)
    parser.add_argument("--smooth-temperature", type=float, default=10.0,
                        help="Gaussian width before differentiating, K (default: %(default)s)")
    parser.add_argument("--smooth-field", type=float, default=2.5,
                        help="Gaussian width before differentiating, MV/m (default: %(default)s)")
    parser.add_argument("--no-ridge", action="store_true",
                        help="do not draw the Widom-like ridge of the dielectric response")
    parser.add_argument(
        "--topology-boundaries", type=Path, default=None, metavar="STEM",
        help=("bootstrap-supported first-order boundaries; interpolate branches separately "
              "below their endpoint and mask derivatives on the discontinuity"),
    )
    parser.add_argument("--supercritical-pair", nargs=2, action="append", default=[],
                        metavar=("PHASE_A", "PHASE_B"),
                        help="phase pair to merge above its supported endpoint (repeatable)")
    parser.add_argument("--supercritical-direction", action="append", default=[],
                        metavar="DIRECTION",
                        help="field direction to which supercritical merging applies (repeatable)")
    parser.add_argument("-b", "--boundaries", nargs="+", type=Path, default=[], metavar="STEM")
    parser.add_argument("--no-computed-boundaries", action="store_true")
    parser.add_argument("--branch", default="equilibrium", choices=ds.BRANCHES)
    parser.add_argument("--no-conditions", action="store_true")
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
    layers += [BoundaryLayer(ds.read_boundaries(stem)) for stem in args.boundaries]
    topology = ds.read_boundaries(args.topology_boundaries) if args.topology_boundaries else None

    settings = ResponseSettings(
        grid_size=args.response_grid_size,
        temperature_sigma=args.smooth_temperature,
        field_sigma=args.smooth_field,
        temperature_limits=boundary_grid.temperature_limits,
        field_limits=boundary_grid.field_limits,
    )
    axes = response_axes(data, settings)
    directions = [d for d in data.field_directions()
                  if not data.select(field_direction=d, branch=args.branch).table.empty]
    response_style = ResponseStyle(show_conditions=not args.no_conditions)
    samples = []
    title = None

    if args.response == "differential-dielectric":
        vectors = data.observable(args.polarization)
        rows = {"epsilon_trace_over_3": [], "chi_perpendicular": []}
        for d in directions:
            series = data.select(field_direction=d, branch=args.branch)
            mask = ((data.table["field_direction"] == d) & (data.table["branch"] == args.branch)).to_numpy()
            grids = differential_susceptibility(
                series, vectors[mask], settings, axes, topology, args.supercritical_pair,
                args.supercritical_direction
            )
            for name in rows:
                rows[name].append(Panel(grids[name], series, d, ridge=(name == "epsilon_trace_over_3"
                                                                        and not args.no_ridge)))
            samples.append(condition_samples(series, grids))
        panels = list(rows.values())
        labels = [r"$1 + \chi_{\parallel}/3$", r"$|\boldsymbol{\chi}_{\perp}|$"]
        titles = [style.direction_label(d) for d in directions]
        title = rf"Differential polarization response from smooth $\mathbf{{P}}(T,E)$ ({args.polarization})"
    elif args.response in ("strain", "strain-field-aligned"):
        response_style = ResponseStyle(scale="symmetric", condition_size=10.0, condition_alpha=0.8,
                                       condition_color="black", show_conditions=not args.no_conditions)
        if args.response == "strain":
            names = data.components(args.strain)
            values = {c: data.observable(args.strain)[:, i] for i, c in enumerate(names)}
            labels = [STRAIN_LABELS.get(c, c) + " (pm/V)" for c in names]
            reference = data.columns[f"obs_{args.strain}"].get("reference", {})
            title = ("Directional piezoelectric strain response"
                     + (f" (reference: {reference['temperature']:.0f} K, zero field)" if reference else ""))
        else:
            aligned = field_aligned_strain(data, args.strain)
            names = list(FIELD_ALIGNED_STRAINS)
            values = {n: aligned[n].to_numpy(float) for n in names}
            labels = [ALIGNED_LABELS[n] + " (pm/V)" for n in names]
            title = "Field-aligned piezoelectric strain responses"
        panels = []
        per_direction = {d: {} for d in directions}
        for name in names:
            row = []
            for d in directions:
                series = data.select(field_direction=d, branch=args.branch)
                mask = ((data.table["field_direction"] == d) & (data.table["branch"] == args.branch)).to_numpy()
                grid = strain_response(
                    series, values[name][mask], settings, axes, topology,
                    args.supercritical_pair, args.supercritical_direction
                )
                per_direction[d][f"piezo_{name}"] = grid
                row.append(Panel(grid, series, d))
            panels.append(row)
        samples = [condition_samples(data.select(field_direction=d, branch=args.branch), g)
                   for d, g in per_direction.items()]
        titles = [style.direction_label(d) for d in directions]
    else:  # strain-components
        response_style = ResponseStyle(scale="symmetric", show_conditions=False)
        components = piezoelectric_components(
            data, settings, args.strain, args.branch, topology, args.supercritical_pair,
            args.supercritical_direction
        )
        panels = [[Panel(components[J][i]) for i in ("1", "2", "3")] for J in components]
        labels = [rf"$d_{{i{J}}}$ (pm/V)" for J in components]
        titles = [rf"$d_{{{i}J}}$" for i in ("1", "2", "3")]
        title = "Reconstructed piezoelectric components $d_{iJ}$ in the 1--2--3 lattice basis"
        grids = {f"d_{i}{J}": components[J][i] for J in components for i in ("1", "2", "3")}
        samples = [condition_samples(data, grids)]

    figure = response_figure(
        panels, labels, titles, layers, response_style,
        limits=(boundary_grid.temperature_limits, boundary_grid.field_limits),
        branch=args.branch, title=title)
    print(f"Saved: {style.save_figure(figure, args.output)}")
    table_path = Path(f"{args.output.with_suffix('')}.plotted.csv")
    pd.concat(samples, ignore_index=True).to_csv(table_path, index=False)
    print(f"Saved: {table_path}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
