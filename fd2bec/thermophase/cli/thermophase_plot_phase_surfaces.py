"""3D surfaces P_parallel(T, E), one per phase, from that phase's data only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from fd2bec.cli import cli
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis import piecewise as pw
from fd2bec.thermophase.analysis.zero_field import align_zero_field
from fd2bec.thermophase.analysis.grids import masked_triangulation
from fd2bec.thermophase.analysis.response import align_with_field
from fd2bec.thermophase.md import phase_resolved
from fd2bec.thermophase.plotting import style

description = (
    "Plot the polarization along the field, P·n (sign chosen so that P·n ≥ 0, as in the "
    "dielectric response), over temperature and field as one surface per phase. Each "
    "surface is the Delaunay triangulation of that phase's own conditions (no smoothing, "
    "no extrapolation; triangles bridging large gaps are dropped), so surfaces of "
    "different phases overlap where both phases occur. Writes a PDF (two views) and an "
    "interactive HTML."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-i", "--input", type=Path, required=True,
                        help="phase-diagram dataset stem (phase fractions and observables)")
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="output stem (writes STEM.pdf, STEM.html, STEM.plotted.csv)")
    parser.add_argument("--source", choices=pw.SOURCES, required=True)
    parser.add_argument("--phase-resolved", type=Path, default=None, metavar="STEM")
    parser.add_argument("--polarization", default="polarization_with_oxn")
    parser.add_argument("--exclude-phases", nargs="+", default=[],
                        help="phases not drawn (e.g. unassigned)")
    parser.add_argument("--max-triangle-edge", type=float, default=0.3,
                        help="drop triangles longer than this fraction of the axis ranges")
    parser.add_argument("--zero-field", choices=("domain-aligned", "as-is"), default="domain-aligned",
                        help=("E = 0 rows: map each to the cubic-equivalent domain best aligned with n "
                              "(the E → 0⁺ limit, chosen from --polarization), or keep the MD domain"))
    parser.add_argument("--branch", default="equilibrium", choices=ds.BRANCHES)
    parser.add_argument("--views", nargs="+", type=float, default=[25, -60, 15, -150],
                        metavar="ELEV AZIM", help="elevation/azimuth pairs of the PDF views")
    return parser


def phase_points(data, resolved, source, direction, branch, observable):
    """{phase: (T, E, P·n)} of one field direction."""
    series = data.select(field_direction=direction, branch=branch)
    axis = series.table[list(ds.FIELD_VECTOR_COLUMNS)].to_numpy(float)[0]
    result = {}
    for phase, part in pw.phase_sources(series, source, resolved).items():
        parallel = align_with_field(part.observable(observable), axis) @ axis
        result[phase] = (part.table["temperature"].to_numpy(float),
                         part.table["field"].to_numpy(float), parallel)
    return result


def triangles(t, e, limits, max_edge):
    triangulation = masked_triangulation(t, e, *limits, max_edge=max_edge)
    if triangulation is None:
        return None
    return triangulation, triangulation.get_masked_triangles()


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    data = ds.read(args.input)
    resolved = phase_resolved.read(args.phase_resolved) if args.phase_resolved else None
    if args.zero_field == "domain-aligned":
        data = align_zero_field(data, args.polarization)
        if resolved is not None:
            resolved = {p: align_zero_field(d, args.polarization) for p, d in resolved.items()}
    if args.source == "snapshot" and resolved is None:
        raise SystemExit("--source snapshot needs --phase-resolved.")
    directions = [d for d in data.field_directions()
                  if not data.select(field_direction=d, branch=args.branch).table.empty]
    limits = ((float(data.table["temperature"].min()), float(data.table["temperature"].max())),
              (float(data.table["field"].min()), float(data.table["field"].max())))
    points = {d: phase_points(data, resolved, args.source, d, args.branch, args.polarization)
              for d in directions}
    phases = [p for p in data.phases
              if p not in args.exclude_phases and any(p in points[d] for d in directions)]
    z_max = max(np.nanmax(v[2]) for d in directions for p, v in points[d].items() if p in phases)
    z_label = r"$\mathbf{P}\cdot\hat{\mathbf{n}}$ (e/Å$^2$)"
    title = f"{args.polarization} along the field, one surface per phase ({args.source} source)"

    # ---- static PDF: rows = views, columns = directions
    views = list(zip(args.views[::2], args.views[1::2]))
    figure = Figure(figsize=(5.0 * len(directions), 4.6 * len(views)), layout="constrained")
    for r, (elev, azim) in enumerate(views):
        for c, d in enumerate(directions):
            ax = figure.add_subplot(len(views), len(directions), r * len(directions) + c + 1,
                                    projection="3d")
            for phase in phases:
                if phase not in points[d]:
                    continue
                t, e, z = points[d][phase]
                colour = style.PHASE_COLOURS[phase]
                mesh = triangles(t, e, limits, args.max_triangle_edge)
                if mesh is not None and len(mesh[1]):
                    ax.plot_trisurf(t, e, z, triangles=mesh[1], color=colour, alpha=0.55,
                                    linewidth=0.1, edgecolor=colour, shade=True)
                ax.scatter(t, e, z, color=colour, s=4, depthshade=False)
            ax.view_init(elev=elev, azim=azim)
            ax.set_xlim(*limits[0])
            ax.set_ylim(*limits[1])
            ax.set_zlim(0, z_max * 1.05)
            ax.set_xlabel("T (K)")
            ax.set_ylabel("E (MV/m)")
            ax.set_zlabel(z_label)
            if r == 0:
                ax.set_title(style.direction_label(d))
    figure.legend(handles=[Patch(color=style.PHASE_COLOURS[p], label=style.phase_label(p))
                           for p in phases], loc="outside lower center", ncol=len(phases))
    figure.suptitle(title)
    pdf = style.save_figure(figure, args.output.with_suffix(".pdf"))
    print(f"Saved: {pdf}")

    # ---- interactive HTML: one 3D scene per direction
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    html = make_subplots(rows=1, cols=len(directions),
                         specs=[[{"type": "scene"}] * len(directions)],
                         subplot_titles=[f"E ∥ [{d}]" for d in directions],
                         horizontal_spacing=0.01)
    for c, d in enumerate(directions):
        for phase in phases:
            if phase not in points[d]:
                continue
            t, e, z = points[d][phase]
            colour = style.PHASE_COLOURS[phase]
            mesh = triangles(t, e, limits, args.max_triangle_edge)
            first = c == 0
            if mesh is not None and len(mesh[1]):
                tri = mesh[1]
                html.add_trace(go.Mesh3d(x=t, y=e, z=z, i=tri[:, 0], j=tri[:, 1], k=tri[:, 2],
                                         color=colour, opacity=0.6, name=phase,
                                         legendgroup=phase, showlegend=first,
                                         flatshading=False, hoverinfo="skip"), row=1, col=c + 1)
            html.add_trace(go.Scatter3d(
                x=t, y=e, z=z, mode="markers", marker=dict(size=2.5, color=colour),
                name=f"{phase} conditions", legendgroup=phase, showlegend=False,
                hovertemplate=f"{phase}<br>T=%{{x}} K<br>E=%{{y}} MV/m<br>P·n=%{{z:.4f}}"
                              "<extra></extra>"), row=1, col=c + 1)
    scene = dict(xaxis_title="T (K)", yaxis_title="E (MV/m)", zaxis_title="P·n (e/Å²)",
                 zaxis_range=[0, z_max * 1.05], aspectmode="cube")
    html.update_layout(title=title, height=650, width=600 * len(directions),
                       **{f"scene{'' if c == 0 else c + 1}": scene
                          for c in range(len(directions))})
    html_path = args.output.with_suffix(".html")
    html.write_html(html_path, include_plotlyjs=True)
    print(f"Saved: {html_path}")

    rows = [pd.DataFrame({"field_direction": d, "phase": p, "temperature": v[0], "field": v[1],
                          "polarization_parallel": v[2]})
            for d in directions for p, v in points[d].items()]
    table = Path(f"{args.output}.plotted.csv")
    pd.concat(rows, ignore_index=True).to_csv(table, index=False)
    print(f"Saved: {table}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
