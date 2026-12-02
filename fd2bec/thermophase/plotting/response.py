"""Figures of field-derivative responses (grids from :mod:`..analysis.response`)."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure

from ..analysis.response import ResponseGrid, widom_ridge
from ..dataset import PhaseDiagramData
from . import style
from .maps import BoundaryLayer, MapStyle, draw_boundaries


@dataclass(frozen=True)
class ResponseStyle:
    panel_size: Tuple[float, float] = (4.0, 4.0)
    cmap: str = "viridis"
    #: "log" (positive responses) or "symmetric" (signed, centred on zero).
    scale: str = "log"
    contour_levels: int = 8
    contour_color: str = "white"
    contour_width: float = 0.6
    show_conditions: bool = True
    condition_size: float = 12.0
    condition_alpha: float = 0.9
    condition_color: str = "#303030"
    ridge_color: str = "#d62728"
    ridge_width: float = 2.0


@dataclass
class Panel:
    grid: ResponseGrid
    #: Series whose conditions and boundaries are drawn (None: no overlays).
    series: Optional[PhaseDiagramData] = None
    direction: Optional[str] = None
    ridge: bool = False


def _norm(grids: Sequence[ResponseGrid], scale: str):
    values = np.concatenate([g.values.ravel() for g in grids])
    values = values[np.isfinite(values)]
    if scale == "log":
        positive = values[values > 0]
        if not len(positive):
            raise ValueError("No positive values for a logarithmic colour scale.")
        return LogNorm(vmin=float(positive.min()), vmax=float(positive.max()))
    maximum = max(float(np.max(np.abs(values))) if len(values) else 0.0, np.finfo(float).eps)
    return Normalize(vmin=-maximum, vmax=maximum)


def response_figure(
    panels: Sequence[Sequence[Panel]],
    row_labels: Sequence[str],
    column_titles: Sequence[str],
    boundary_layers: Sequence[BoundaryLayer] = (),
    response_style: ResponseStyle = ResponseStyle(),
    *,
    limits: Optional[Tuple[Optional[Tuple], Optional[Tuple]]] = None,
    branch: str = "equilibrium",
    title: Optional[str] = None,
    map_style: MapStyle = MapStyle(),
) -> Figure:
    """Rows of panels sharing one colour scale per row."""
    n_rows, n_columns = len(panels), max(len(row) for row in panels)
    figure = Figure(figsize=(response_style.panel_size[0] * n_columns,
                             response_style.panel_size[1] * n_rows), layout="constrained")
    axes = figure.subplots(n_rows, n_columns, sharex=True, sharey=True, squeeze=False)
    for r, row in enumerate(panels):
        norm = _norm([p.grid for p in row], response_style.scale)
        cmap = response_style.cmap if response_style.scale == "log" else "RdBu_r"
        if response_style.scale == "log":
            levels = np.geomspace(norm.vmin, norm.vmax, response_style.contour_levels + 2)[1:-1]
        else:
            levels = np.linspace(norm.vmin, norm.vmax, response_style.contour_levels + 2)[1:-1]
        image = None
        for c, panel in enumerate(row):
            ax = axes[r, c]
            grid = panel.grid
            image = ax.imshow(grid.values, origin="lower", aspect="auto", extent=list(grid.extent),
                              cmap=cmap, norm=norm, interpolation="bilinear", zorder=1)
            if len(levels):
                t_grid, e_grid = np.meshgrid(grid.temperature, grid.field)
                ax.contour(t_grid, e_grid, grid.values, levels=levels,
                           colors=response_style.contour_color,
                           linewidths=response_style.contour_width, zorder=2)
            if panel.series is not None:
                if response_style.show_conditions:
                    ax.scatter(panel.series.table["temperature"], panel.series.table["field"],
                               color=response_style.condition_color, marker="+",
                               s=response_style.condition_size,
                               alpha=response_style.condition_alpha, zorder=3)
                for index, layer in enumerate(boundary_layers):
                    draw_boundaries(ax, layer, field_direction=panel.direction, branch=branch,
                                    map_style=map_style,
                                    color=style.SOURCE_COLOURS[index % len(style.SOURCE_COLOURS)])
            if panel.ridge:
                ridge = widom_ridge(grid)
                if ridge is not None:
                    ax.plot(*ridge, color=response_style.ridge_color,
                            linewidth=response_style.ridge_width, solid_capstyle="round", zorder=7)
            if limits is not None:
                if limits[0] is not None:
                    ax.set_xlim(*limits[0])
                if limits[1] is not None:
                    ax.set_ylim(*limits[1])
            if r == 0:
                ax.set_title(column_titles[c])
            if c == 0 and n_rows > 1:
                ax.annotate(row_labels[r], xy=(0, 0.5), xycoords="axes fraction", xytext=(-48, 0),
                            textcoords="offset points", ha="right", va="center", rotation=90)
        figure.colorbar(image, ax=list(axes[r, :]), shrink=0.9).set_label(row_labels[r])
    figure.supxlabel(map_style.xlabel, fontsize=11)
    figure.supylabel(map_style.ylabel, fontsize=11)
    if title:
        figure.suptitle(title)
    return figure
