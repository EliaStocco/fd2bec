"""Figures of boundary-aware (piecewise) maps from :mod:`..analysis.piecewise`.

Contour lines are drawn region by region, so they never pile up along a
boundary where the map jumps. Pixels without a value (a region with no data
of its phase) show the axes background.
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ..analysis.piecewise import Regions
from ..dataset import PhaseDiagramData
from . import style
from .maps import BoundaryLayer, MapStyle, draw_boundaries


@dataclass(frozen=True)
class PiecewiseStyle:
    panel_size: Tuple[float, float] = (4.0, 4.0)
    cmap: str = "viridis"
    log: bool = False
    #: "shared" (one colour scale for all rows) or "per_row".
    colour_scale: str = "shared"
    colour_quantiles: Optional[Tuple[float, float]] = None
    contour_levels: int = 8
    contour_color: str = "white"
    contour_width: float = 0.6
    show_conditions: bool = True
    condition_size: float = 12.0
    background: str = "#d9d9d9"
    row_labels: bool = True


@dataclass
class MapPanel:
    values: np.ndarray  # (n_e, n_t)
    regions: Regions
    series: PhaseDiagramData
    direction: str


def _norm(values: np.ndarray, log: bool, quantiles=None):
    finite = values[np.isfinite(values)]
    if not len(finite):
        return Normalize(0.0, 1.0)
    if log:
        positive = finite[finite > 0]
        return LogNorm(float(positive.min()), float(positive.max()))
    low, high = ((float(v) for v in np.quantile(finite, quantiles)) if quantiles
                 else (float(finite.min()), float(finite.max())))
    if np.isclose(low, high):
        low, high = low - 0.5, high + 0.5
    return Normalize(low, high)


def _levels(norm, count: int) -> np.ndarray:
    if count <= 0:
        return np.array([])
    if isinstance(norm, LogNorm):
        return np.geomspace(norm.vmin, norm.vmax, count + 2)[1:-1]
    return np.linspace(norm.vmin, norm.vmax, count + 2)[1:-1]


def _overlays(ax, panel: MapPanel, layers, branch, map_style, piecewise_style, limits):
    if piecewise_style.show_conditions:
        ax.scatter(panel.series.table["temperature"], panel.series.table["field"],
                   color="black", marker="+", s=piecewise_style.condition_size, zorder=3)
    for index, layer in enumerate(layers):
        draw_boundaries(ax, layer, field_direction=panel.direction, branch=branch,
                        map_style=map_style,
                        color=style.SOURCE_COLOURS[index % len(style.SOURCE_COLOURS)])
    if limits is not None:
        ax.set_xlim(*limits[0])
        ax.set_ylim(*limits[1])


def piecewise_map_figure(
    rows: Sequence[Sequence[MapPanel]],
    labels: Sequence[str],
    boundary_layers: Sequence[BoundaryLayer] = (),
    piecewise_style: PiecewiseStyle = PiecewiseStyle(),
    *,
    limits=None,
    branch: str = "equilibrium",
    colorbar_label: Optional[str] = None,
    title: Optional[str] = None,
    map_style: MapStyle = MapStyle(),
) -> Figure:
    """Rows = quantities, columns = field directions."""
    n_rows, n_columns = len(rows), max(len(r) for r in rows)
    figure = Figure(figsize=(piecewise_style.panel_size[0] * n_columns,
                             piecewise_style.panel_size[1] * n_rows), layout="constrained")
    axes = figure.subplots(n_rows, n_columns, sharex=True, sharey=True, squeeze=False)
    shared = _norm(np.concatenate([p.values.ravel() for row in rows for p in row]),
                   piecewise_style.log, piecewise_style.colour_quantiles)
    image = None
    for r, row in enumerate(rows):
        norm = (shared if piecewise_style.colour_scale == "shared" else
                _norm(np.concatenate([p.values.ravel() for p in row]), piecewise_style.log,
                      piecewise_style.colour_quantiles))
        levels = _levels(norm, piecewise_style.contour_levels)
        for c, panel in enumerate(row):
            ax = axes[r, c]
            ax.set_facecolor(piecewise_style.background)
            image = ax.imshow(np.ma.masked_invalid(panel.values), origin="lower", aspect="auto",
                              extent=list(panel.regions.extent), cmap=piecewise_style.cmap,
                              norm=norm, interpolation="nearest", zorder=1)
            t_grid, e_grid = np.meshgrid(panel.regions.temperature, panel.regions.field)
            for k in range(len(panel.regions.phases)):
                part = np.ma.masked_where(panel.regions.index != k,
                                          np.ma.masked_invalid(panel.values))
                if np.ma.count(part) < 4:
                    continue
                inside = levels[(levels > part.min()) & (levels < part.max())]
                if len(inside):
                    ax.contour(t_grid, e_grid, part, levels=inside,
                               colors=piecewise_style.contour_color,
                               linewidths=piecewise_style.contour_width, zorder=2)
            _overlays(ax, panel, boundary_layers, branch, map_style, piecewise_style, limits)
            if n_rows == 1:
                ax.text(0.97, 0.97, style.direction_label(panel.direction), transform=ax.transAxes,
                        ha="right", va="top", zorder=10, fontsize=10,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black"))
            elif r == 0:
                ax.set_title(style.direction_label(panel.direction))
            if c == 0 and n_rows > 1 and piecewise_style.row_labels:
                ax.annotate(labels[r], xy=(0, 0.5), xycoords="axes fraction", xytext=(-48, 0),
                            textcoords="offset points", ha="right", va="center", rotation=90)
        if piecewise_style.colour_scale == "per_row":
            figure.colorbar(image, ax=list(axes[r, :]), shrink=0.9).set_label(labels[r])
    if piecewise_style.colour_scale == "shared":
        label = colorbar_label or (labels[0] if n_rows == 1 else ", ".join(labels))
        figure.colorbar(image, ax=list(axes.ravel()), shrink=0.9).set_label(label)
    figure.supxlabel(map_style.xlabel, fontsize=11)
    figure.supylabel(map_style.ylabel, fontsize=11)
    if title:
        figure.suptitle(title)
    return figure


@dataclass
class FamilyPanel:
    family: np.ndarray
    intensity: np.ndarray
    valid: np.ndarray
    families: Sequence[str]
    regions: Regions
    series: PhaseDiagramData
    direction: str


def piecewise_family_figure(
    panels: Sequence[FamilyPanel],
    reference: float,
    boundary_layers: Sequence[BoundaryLayer] = (),
    piecewise_style: PiecewiseStyle = PiecewiseStyle(),
    *,
    monoclinic: bool = False,
    limits=None,
    branch: str = "equilibrium",
    title: Optional[str] = None,
    map_style: MapStyle = MapStyle(),
) -> Figure:
    """Colour = direction family of <P>, opacity = |<P>| / reference."""
    figure = Figure(figsize=(piecewise_style.panel_size[0] * len(panels),
                             piecewise_style.panel_size[1]), layout="constrained")
    axes = figure.subplots(1, len(panels), sharex=True, sharey=True, squeeze=False)
    for c, panel in enumerate(panels):
        ax = axes[0, c]
        colours = np.array([style.FAMILY_COLOURS[f] for f in panel.families])
        rgba = np.zeros(panel.family.shape + (4,))
        rgba[..., :3] = colours[panel.family]
        alpha = np.clip(np.nan_to_num(panel.intensity) / reference, 0.0, 1.0)
        rgba[..., 3] = np.where(panel.valid, alpha, 0.0)
        ax.imshow(rgba, origin="lower", aspect="auto", extent=list(panel.regions.extent),
                  interpolation="nearest", zorder=1)
        _overlays(ax, panel, boundary_layers, branch, map_style, piecewise_style, limits)
        ax.text(0.97, 0.97, style.direction_label(panel.direction), transform=ax.transAxes,
                ha="right", va="top", zorder=10, fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black"))
    families = panels[0].families
    handles = [Line2D([], [], color=style.FAMILY_COLOURS[f], linewidth=5,
                      label=style.FAMILY_LABELS[f]) for f in families]
    axes[0, 0].legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.02),
                      title="Polarization direction family" if monoclinic
                      else "Polarization direction")
    figure.supxlabel(map_style.xlabel, fontsize=11)
    figure.supylabel(map_style.ylabel, fontsize=11)
    if title:
        figure.suptitle(title)
    return figure
