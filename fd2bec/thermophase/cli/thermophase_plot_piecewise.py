"""Boundary-aware (piecewise) observable and response maps: each phase uses only its own data."""

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from fd2bec.cli import cli
from fd2bec.thermophase import arguments
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis import piecewise as pw
from fd2bec.thermophase.analysis.zero_field import align_zero_field
from fd2bec.thermophase.analysis.boundaries import extract_boundaries
from fd2bec.thermophase.analysis.observables import observable_rows
from fd2bec.thermophase.analysis.response import (
    ANGSTROM_SQUARED,
    ELEMENTARY_CHARGE,
    FIELD_ALIGNED_STRAINS,
    PER_MV_PER_M_TO_PM_PER_V,
    VACUUM_PERMITTIVITY,
    ResponseGrid,
    align_with_field,
    field_aligned_strain,
    field_derivative,
    perpendicular_axes,
)
from fd2bec.thermophase.md import phase_resolved
from fd2bec.thermophase.plotting import style
from fd2bec.thermophase.plotting.maps import BoundaryLayer
from fd2bec.thermophase.plotting.piecewise import (
    FamilyPanel,
    MapPanel,
    PiecewiseStyle,
    piecewise_family_figure,
    piecewise_map_figure,
)
from fd2bec.thermophase.plotting.response import Panel, ResponseStyle, response_figure

description = (
    "Recompute the observable and response figures with boundary-aware interpolation: the "
    "region of every phase (dominant phase of the boundary grid) is filled from data of that "
    "phase only, smoothed inside the region, and derivatives are masked on boundaries. "
    "--source snapshot uses per-phase snapshot averages (thermophase_md_phase_resolved_"
    "observables); --source dominant uses the conditions dominated by each phase."
)

FIGURES = ("polarization", "directions", "lattice", "dielectric", "correlation", "responses")
P_LABEL = "Mean polarization {} |P| (e/Å$^2$)"
STRAIN_LABELS = {c: rf"$d\varepsilon_{{{c}}}/dE$" for c in ("11", "22", "33", "23", "13", "12")}
ALIGNED_LABELS = {
    "strain_parallel": r"$d\varepsilon_{\parallel}/dE$",
    "strain_transverse_mean": r"$d\varepsilon_{\perp}/dE$",
    "strain_parallel_transverse_shear": r"$d\gamma_{\parallel\perp}/dE$",
    "strain_transverse_deviatoric": r"$d\gamma_{\perp\mathrm{dev}}/dE$",
}


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    arguments.add_input_dataset(parser)
    parser.add_argument("-o", "--output", type=Path, required=True, help="output folder")
    parser.add_argument("--source", choices=pw.SOURCES, required=True,
                        help="per-phase data: snapshot averages or dominant-phase conditions")
    parser.add_argument("--phase-resolved", type=Path, default=None, metavar="STEM",
                        help="phase-resolved observables (required by --source snapshot)")
    parser.add_argument("--figures", nargs="+", choices=FIGURES, default=list(FIGURES))
    parser.add_argument("--polarization", default="polarization_with_oxn",
                        help="<P> used by the dielectric response (default: %(default)s)")
    # Default widths equal the cell-based widths of the non-piecewise figures
    # (3, 5 and 2 cells of a 300-point grid over 65–305 K and −0.5–20.5 MV/m).
    parser.add_argument("--map-sigma", nargs=2, type=float, default=(2.41, 0.211),
                        metavar=("K", "MV/m"), help="smoothing of observable maps")
    parser.add_argument("--family-sigma", nargs=2, type=float, default=(4.01, 0.351),
                        metavar=("K", "MV/m"), help="smoothing of direction maps")
    parser.add_argument("--correlation-sigma", nargs=2, type=float, default=(1.61, 0.140),
                        metavar=("K", "MV/m"), help="smoothing of correlation-length maps")
    parser.add_argument("--response-sigma", nargs=2, type=float, default=(10.0, 2.5),
                        metavar=("K", "MV/m"), help="smoothing before differentiating")
    parser.add_argument("--zero-field", choices=("domain-aligned", "as-is"), default="domain-aligned",
                        help=("E = 0 rows: map each to the cubic-equivalent domain best aligned with n "
                              "(the E → 0⁺ limit, chosen from --polarization), or keep the MD domain"))
    parser.add_argument("--branch", default="equilibrium", choices=ds.BRANCHES)
    parser.add_argument("--style", type=Path, default=None, help="Matplotlib style file")
    arguments.add_grid_arguments(parser)
    arguments.add_boundary_arguments(parser)
    return parser


class Context:
    """Everything shared by the figures of one run."""

    def __init__(self, args):
        self.args = args
        self.data = ds.read(args.input)
        self.grid = arguments.grid_settings(args)
        self.limits = (self.grid.temperature_limits, self.grid.field_limits)
        self.layers = [BoundaryLayer(extract_boundaries(
            self.data, self.grid, arguments.boundary_settings(args), source_path=args.input,
            **arguments.boundary_kwargs(args)))]
        self.resolved = phase_resolved.read(args.phase_resolved) if args.phase_resolved else None
        if args.zero_field == "domain-aligned":
            self.data = align_zero_field(self.data, args.polarization)
            if self.resolved is not None:
                self.resolved = {p: align_zero_field(d, args.polarization)
                                 for p, d in self.resolved.items()}
        if args.source == "snapshot" and self.resolved is None:
            raise SystemExit("--source snapshot needs --phase-resolved.")
        self.directions = [d for d in self.data.field_directions()
                           if not self.series(d).table.empty]
        self.regions = {d: pw.phase_regions(self.series(d), self.grid) for d in self.directions}

    def series(self, direction):
        return self.data.select(field_direction=direction, branch=self.args.branch)

    def sources(self, direction, observable=None):
        """Per-phase datasets; the dominant source if the observable is not phase-resolved."""
        source = self.args.source
        if source == "snapshot" and observable is not None:
            first = next(iter(self.resolved.values()))
            if observable not in first.observables():
                source = "dominant"
        return pw.phase_sources(self.series(direction), source, self.resolved), source

    def save(self, figure, name, samples: List[pd.DataFrame]):
        out = self.args.output / f"{name}.pdf"
        print(f"Saved: {style.save_figure(figure, out)}")
        table = out.with_suffix(".plotted.csv")
        pd.concat(samples, ignore_index=True).to_csv(table, index=False)
        print(f"Saved: {table}")


def sample(series, regions: pw.Regions, grids: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Grid values at the conditions (nearest cell) and the region phase there."""
    table = series.table[["temperature", "field", "field_direction", "branch"]].copy()
    t = table["temperature"].to_numpy(float)
    e = table["field"].to_numpy(float)
    table["region_phase"] = regions.phase_at(t, e)
    ti = np.abs(regions.temperature[None, :] - t[:, None]).argmin(axis=1)
    ei = np.abs(regions.field[None, :] - e[:, None]).argmin(axis=1)
    for name, values in grids.items():
        table[name] = values[ei, ti]
    return table


def scalar_maps(ctx: Context, observables, *, field_aligned=False, sigma=(2.41, 0.211)):
    """{row name: {direction: grid}}, row labels/units, and the source actually used."""
    grids: Dict[str, Dict[str, np.ndarray]] = {}
    used = set()
    for d in ctx.directions:
        datasets, source = ctx.sources(d, observables[0])
        used.add(source)
        rows = {phase: observable_rows(part, observables, field_aligned=field_aligned)
                for phase, part in datasets.items()}
        names = [name for name, _u, _v in next(iter(rows.values()))]
        regions = ctx.regions[d]
        for index, name in enumerate(names):
            values = {phase: r[index][2] for phase, r in rows.items()}
            grids.setdefault(name, {})[d] = pw.piecewise_grid(
                regions, pw.points_of(datasets, values), regions.sigma_cells(*sigma),
                mirror_field=ctx.grid.mirror_field)
    return grids, "/".join(sorted(used))


def map_figure(ctx: Context, name, observables, labels, *, field_aligned=False, sigma=None,
               title=None, colorbar_label=None, piecewise_style=PiecewiseStyle()):
    grids, used = scalar_maps(ctx, observables, field_aligned=field_aligned,
                              sigma=sigma or tuple(ctx.args.map_sigma))
    rows = [[MapPanel(by_direction[d], ctx.regions[d], ctx.series(d), d)
             for d in ctx.directions] for by_direction in grids.values()]
    note = f"piecewise, {used} source"
    figure = piecewise_map_figure(
        rows, labels, ctx.layers, piecewise_style, limits=ctx.limits, branch=ctx.args.branch,
        colorbar_label=colorbar_label, title=f"{title} ({note})" if title else note)
    samples = [sample(ctx.series(d), ctx.regions[d], {n: g[d] for n, g in grids.items()})
               for d in ctx.directions]
    ctx.save(figure, name, samples)


def family_figure(ctx: Context, name, observable, monoclinic):
    sigma = tuple(ctx.args.family_sigma)
    panels, samples, maxima = [], [], []
    used = set()
    for d in ctx.directions:
        datasets, source = ctx.sources(d, observable)
        used.add(source)
        regions = ctx.regions[d]
        vectors = {phase: part.observable(observable) for phase, part in datasets.items()}
        maxima += [np.nanmax(np.linalg.norm(v, axis=1)) for v in vectors.values()]
        components = np.stack([pw.piecewise_grid(
            regions, pw.points_of(datasets, {p: v[:, i] for p, v in vectors.items()}),
            regions.sigma_cells(*sigma), mirror_field=ctx.grid.mirror_field) for i in range(3)],
            axis=-1)
        family, intensity, valid, families = pw.classify_families(components,
                                                                  monoclinic=monoclinic)
        panels.append(FamilyPanel(family, intensity, valid, families, regions, ctx.series(d), d))
        samples.append(sample(ctx.series(d), regions, {
            "family": np.where(valid, np.array(families, dtype=object)[family], ""),
            "polarization_norm": intensity}))
    figure = piecewise_family_figure(panels, float(np.nanmax(maxima)), ctx.layers,
                                     monoclinic=monoclinic, limits=ctx.limits,
                                     branch=ctx.args.branch,
                                     title=f"{observable} (piecewise, {'/'.join(sorted(used))} source)")
    ctx.save(figure, name, samples)


# ------------------------------------------------------------------ responses


def response_grid(ctx: Context, d, values_by_phase, datasets) -> ResponseGrid:
    regions = ctx.regions[d]
    values = pw.piecewise_grid(regions, pw.points_of(datasets, values_by_phase),
                               regions.sigma_cells(*ctx.args.response_sigma), mirror_field=False)
    return ResponseGrid(regions.temperature, regions.field, values, regions.index)


def derivative_grid(template: ResponseGrid, values: np.ndarray) -> ResponseGrid:
    return ResponseGrid(template.temperature, template.field, values, template.regime)


def dielectric_response(ctx: Context):
    observable = ctx.args.polarization
    conversion = (ELEMENTARY_CHARGE / ANGSTROM_SQUARED / 1e6) / VACUUM_PERMITTIVITY
    upper, lower, samples, used = [], [], [], set()
    for d in ctx.directions:
        datasets, source = ctx.sources(d, observable)
        used.add(source)
        axis = ctx.series(d).table[list(ds.FIELD_VECTOR_COLUMNS)].to_numpy(float)[0]
        first, second = perpendicular_axes(axis)
        aligned = {p: align_with_field(part.observable(observable), axis)
                   for p, part in datasets.items()}
        grids = {name: response_grid(ctx, d, {p: a @ vector for p, a in aligned.items()},
                                     datasets)
                 for name, vector in (("parallel", axis), ("first", first), ("second", second))}
        chi_parallel = np.maximum(field_derivative(grids["parallel"]), 0.0) * conversion
        chi_perp = np.hypot(field_derivative(grids["first"]),
                            field_derivative(grids["second"])) * conversion
        eps = derivative_grid(grids["parallel"], 1.0 + chi_parallel / 3.0)
        perp = derivative_grid(grids["parallel"], chi_perp)
        upper.append(Panel(eps, ctx.series(d), d))
        lower.append(Panel(perp, ctx.series(d), d))
        samples.append(sample(ctx.series(d), ctx.regions[d], {
            "epsilon_trace_over_3": eps.values, "chi_perpendicular": perp.values}))
    titles = [style.direction_label(d) for d in ctx.directions]
    note = f"piecewise, {'/'.join(sorted(used))} source"
    labels = [r"$1 + \chi_{\parallel}/3$", r"$|\boldsymbol{\chi}_{\perp}|$"]
    for name, panels, row_labels in (("response_differential-dielectric", [upper, lower], labels),
                                     ("response_differential-dielectric_upper", [upper],
                                      labels[:1])):
        figure = response_figure(
            panels, row_labels, titles, ctx.layers, ResponseStyle(), limits=ctx.limits,
            branch=ctx.args.branch,
            title=rf"Differential polarization response ({observable}; {note})")
        ctx.save(figure, name, samples)


def strain_responses(ctx: Context, aligned: bool):
    names: List[str] = []
    panels: Dict[str, list] = {}
    per_direction: Dict[str, Dict[str, np.ndarray]] = {}
    used = set()
    for d in ctx.directions:
        datasets, source = ctx.sources(d, "strain")
        used.add(source)
        if aligned:
            values = {p: field_aligned_strain(part) for p, part in datasets.items()}
            names = list(FIELD_ALIGNED_STRAINS)
            columns = {n: {p: v[n].to_numpy(float) for p, v in values.items()} for n in names}
        else:
            names = next(iter(datasets.values())).components("strain")
            columns = {c: {p: part.observable("strain")[:, i] for p, part in datasets.items()}
                       for i, c in enumerate(names)}
        per_direction[d] = {}
        for n in names:
            grid = response_grid(ctx, d, columns[n], datasets)
            response = derivative_grid(grid, field_derivative(grid) * PER_MV_PER_M_TO_PM_PER_V)
            panels.setdefault(n, []).append(Panel(response, ctx.series(d), d))
            per_direction[d][f"piezo_{n}"] = response.values
    labels = [(ALIGNED_LABELS if aligned else STRAIN_LABELS)[n] + " (pm/V)" for n in names]
    note = f"piecewise, {'/'.join(sorted(used))} source"
    figure = response_figure(
        [panels[n] for n in names], labels, [style.direction_label(d) for d in ctx.directions],
        ctx.layers, ResponseStyle(scale="symmetric", condition_size=10.0, condition_alpha=0.8,
                                  condition_color="black"),
        limits=ctx.limits, branch=ctx.args.branch,
        title=("Field-aligned piezoelectric strain responses" if aligned
               else "Directional piezoelectric strain response") + f" ({note})")
    samples = [sample(ctx.series(d), ctx.regions[d], per_direction[d]) for d in ctx.directions]
    ctx.save(figure, "response_strain-field-aligned" if aligned else "response_strain", samples)
    return per_direction


def strain_components(ctx: Context, per_direction):
    """``d_iJ`` from the three directional responses; NaN where any direction is masked."""
    vectors = np.array([ctx.series(d).table[list(ds.FIELD_VECTOR_COLUMNS)].to_numpy(float)[0]
                        for d in ctx.directions])
    if len(vectors) < 3 or np.linalg.matrix_rank(vectors) < 3:
        print("Skipping d_iJ: needs three independent field directions.")
        return
    inverse = np.linalg.pinv(vectors)  # column-wise, so NaN stays local
    template = ctx.regions[ctx.directions[0]]
    components = ("11", "22", "33", "23", "13", "12")
    panels, grids = [], {}
    for J in components:
        stacked = np.stack([per_direction[d][f"piezo_{J}"] for d in ctx.directions])
        if J in ("23", "13", "12"):
            stacked = stacked * 2.0  # tensor → engineering shear
        solved = np.einsum("ij,jkl->ikl", inverse, stacked)
        row = []
        for i in range(3):
            grid = ResponseGrid(template.temperature, template.field, solved[i])
            row.append(Panel(grid))
            grids[f"d_{i + 1}{J}"] = solved[i]
        panels.append(row)
    figure = response_figure(
        panels, [rf"$d_{{i{J}}}$ (pm/V)" for J in components],
        [rf"$d_{{{i}J}}$" for i in ("1", "2", "3")], ctx.layers,
        ResponseStyle(scale="symmetric", show_conditions=False), limits=ctx.limits,
        branch=ctx.args.branch,
        title="Reconstructed $d_{iJ}$ (1--2--3 lattice basis; piecewise; blank where any "
              "direction is on a boundary)")
    t_grid, e_grid = np.meshgrid(template.temperature, template.field)
    table = pd.DataFrame({"temperature": t_grid.ravel(), "field": e_grid.ravel()})
    for name, values in grids.items():
        table[name] = values.ravel()
    ctx.save(figure, "response_strain-components", [table.iloc[::7]])


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    style.use_style(args.style)
    args.output.mkdir(parents=True, exist_ok=True)
    ctx = Context(args)
    print(f"Source: {args.source}; {len(ctx.data.table)} conditions; directions "
          + ", ".join(ctx.directions))
    if "polarization" in args.figures:
        for variant in ("without_oxn", "with_oxn"):
            map_figure(ctx, f"polarization_{variant}", [f"polarization_norm_{variant}"],
                       [P_LABEL.format(variant.replace("_", " "))])
    if "directions" in args.figures:
        family_figure(ctx, "polarization_direction", "polarization_without_oxn", False)
        family_figure(ctx, "polarization_with_oxn_direction", "polarization_with_oxn", False)
        family_figure(ctx, "polarization_direction_monoclinic", "polarization_without_oxn", True)
    if "lattice" in args.figures:
        map_figure(ctx, "lattice_vectors", ["lattice_length"],
                   ["$a$ (Å)", "$b$ (Å)", "$c$ (Å)"],
                   colorbar_label="Mean lattice-vector length (Å)")
        map_figure(ctx, "lattice_metrics", ["lattice_distortion", "lattice_anisotropy"],
                   ["Lattice distortion $D$", "Lattice anisotropy"],
                   piecewise_style=PiecewiseStyle(colour_scale="per_row"))
        map_figure(ctx, "lattice_angles", ["lattice_angle"],
                   [r"$\alpha$ (°)", r"$\beta$ (°)", r"$\gamma$ (°)"],
                   colorbar_label="Mean lattice angle (°)")
    if "dielectric" in args.figures:
        map_figure(ctx, "dielectric_tensor", ["dielectric_without_oxn"],
                   [r"$\epsilon_\parallel$", r"$\epsilon_{\perp,1}$", r"$\epsilon_{\perp,2}$",
                    r"$\|\epsilon_r\|_F$"], field_aligned=True,
                   piecewise_style=PiecewiseStyle(log=True, colour_scale="per_row",
                                                  row_labels=False))
    if "correlation" in args.figures:
        for variant in ("without_oxn", "with_oxn"):
            if f"correlation_length_{variant}" not in ctx.data.observables():
                continue
            map_figure(ctx, f"correlation_length_{variant}", [f"correlation_length_{variant}"],
                       [r"Correlation length $\xi$ (Å)"], sigma=tuple(args.correlation_sigma),
                       title=f"Correlation length ({variant.replace('_', ' ')}; colour range 1%–99%)",
                       piecewise_style=PiecewiseStyle(colour_quantiles=(0.01, 0.99),
                                                      show_conditions=False))
    if "responses" in args.figures:
        dielectric_response(ctx)
        per_direction = strain_responses(ctx, aligned=False)
        strain_responses(ctx, aligned=True)
        strain_components(ctx, per_direction)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
