"""Phase-diagram figures: dominant-phase maps, boundaries and condition markers.

Everything here reads phase-diagram and boundary datasets only, so the same
figure works for any producing method, and boundaries from several methods
can be overlaid for comparison.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..analysis.grids import GridSettings, condition_points
from ..analysis.phase_map import PhaseMap, phase_map
from ..dataset import BoundaryData, PhaseDiagramData
from . import style


@dataclass(frozen=True)
class MapStyle:
    """Appearance of phase-diagram figures (no effect on any computed value)."""

    figsize: Tuple[float, float] = (12.0, 4.0)
    max_columns: int = 3
    background: str = "#F2F2F2"
    image_interpolation: str = "bilinear"
    show_conditions: bool = True
    condition_size: float = 12.0
    condition_alpha: float = 1.0
    show_legend: bool = True
    legend_position: Tuple[float, float] = (0.0, 0.03)
    show_direction_labels: bool = True
    direction_label_position: Tuple[float, float] = (0.97, 0.94)
    label_fontsize: float = 10.0
    boundary_linewidth: float = 1.5
    boundary_alpha: float = 1.0
    show_grid: bool = False
    title: Optional[str] = None
    xlabel: str = style.TEMPERATURE_LABEL
    ylabel: str = style.FIELD_LABEL


@dataclass
class BoundaryLayer:
    """One boundary dataset to overlay, with an optional legend label and colour."""

    data: BoundaryData
    label: Optional[str] = None
    color: Optional[str] = None
    extra: dict = field(default_factory=dict)


def draw_phase_map(ax, pmap: PhaseMap, map_style: MapStyle = MapStyle()) -> None:
    """Colour = dominant phase, opacity = its fraction; transparent where invalid."""
    grid = pmap.grid
    palette = np.array([to_rgb(style.PHASE_COLOURS[p]) for p in grid.phases])
    rgba = np.zeros(pmap.dominant.shape + (4,), dtype=float)
    rgba[..., :3] = palette[pmap.dominant]
    rgba[..., 3] = np.where(grid.valid, np.nan_to_num(pmap.confidence), 0.0)
    ax.set_facecolor(map_style.background)
    ax.imshow(
        rgba,
        origin="lower",
        aspect="auto",
        extent=list(grid.extent),
        interpolation=map_style.image_interpolation,
        zorder=1,
    )


def draw_conditions(ax, data: PhaseDiagramData, mirror_field: bool, map_style: MapStyle) -> None:
    """Mark the simulated (or measured) conditions, mirrored if the map is mirrored."""
    points, _ = condition_points(data, mirror_field)
    ax.scatter(
        points[:, 0],
        points[:, 1],
        color="black",
        marker="+",
        s=map_style.condition_size,
        alpha=map_style.condition_alpha,
        zorder=4,
    )


def draw_boundaries(
    ax,
    layer: BoundaryLayer,
    *,
    field_direction: str,
    branch: str,
    map_style: MapStyle = MapStyle(),
    color: str = "black",
) -> int:
    """Draw the polylines of one direction and branch; return how many were drawn."""
    table = layer.data.table
    if table.empty:
        return 0
    mask = (table["field_direction"] == field_direction) & (table["branch"] == branch)
    drawn = 0
    for _, segment in table.loc[mask].groupby("segment", sort=True):
        segment = segment.sort_values("vertex")
        kind = segment["boundary_type"].iloc[0]
        ax.plot(
            segment["temperature"].to_numpy(float),
            segment["field"].to_numpy(float),
            color=layer.color or color,
            linewidth=map_style.boundary_linewidth,
            alpha=map_style.boundary_alpha,
            zorder=3,
            **style.BOUNDARY_STYLES.get(kind, {}),
        )
        drawn += 1
    return drawn


def _panels(n: int, map_style: MapStyle):
    columns = max(1, min(map_style.max_columns, n))
    rows = int(np.ceil(n / columns))
    figure = Figure(figsize=map_style.figsize, layout="constrained")
    axes = figure.subplots(rows, columns, sharex=True, sharey=True, squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return figure, axes.ravel()[:n]


def phase_diagram_figure(
    data: PhaseDiagramData,
    boundary_layers: Sequence[BoundaryLayer] = (),
    grid_settings: GridSettings = GridSettings(),
    map_style: MapStyle = MapStyle(),
    *,
    branch: str = "equilibrium",
    show_map: bool = True,
) -> Figure:
    """One panel per field direction: dominant-phase map plus boundary overlays.

    With ``show_map=False`` only boundaries (and condition markers) are drawn,
    like the original boundary-only figure.
    """
    directions = data.field_directions()
    if not directions:
        raise ValueError("The dataset has no conditions.")
    figure, axes = _panels(len(directions), map_style)
    phases_present: List[str] = []
    for ax, direction in zip(axes, directions):
        series = data.select(field_direction=direction, branch=branch)
        if series.table.empty:
            continue
        if show_map:
            pmap = phase_map(series, grid_settings)
            draw_phase_map(ax, pmap, map_style)
        else:
            ax.set_facecolor("white")
        for index, layer in enumerate(boundary_layers):
            draw_boundaries(
                ax,
                layer,
                field_direction=direction,
                branch=branch,
                map_style=map_style,
                color=style.SOURCE_COLOURS[index % len(style.SOURCE_COLOURS)],
            )
        if map_style.show_conditions:
            draw_conditions(ax, series, grid_settings.mirror_field, map_style)
        if grid_settings.temperature_limits is not None:
            ax.set_xlim(*grid_settings.temperature_limits)
        if grid_settings.field_limits is not None:
            ax.set_ylim(*grid_settings.field_limits)
        if map_style.show_grid:
            ax.grid(alpha=0.2)
        if map_style.show_direction_labels:
            ax.text(
                *map_style.direction_label_position,
                style.direction_label(direction),
                transform=ax.transAxes,
                zorder=10,
                fontsize=map_style.label_fontsize,
                ha="right",
                va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black"),
            )
        fractions = series.fractions()
        phases_present += [p for p in fractions.columns if fractions[p].sum() > 0]

    figure.supxlabel(map_style.xlabel, fontsize=map_style.label_fontsize)
    figure.supylabel(map_style.ylabel, fontsize=map_style.label_fontsize)
    if map_style.title:
        figure.suptitle(map_style.title)
    if map_style.show_legend:
        _legends(axes[0], data, phases_present, boundary_layers, map_style, show_map)
    return figure


def _legends(ax, data, phases_present, boundary_layers, map_style, show_map) -> None:
    """One legend: phases on the map, condition markers, then one entry per boundary source."""
    handles = []
    if show_map:
        handles += [
            Patch(facecolor=style.PHASE_COLOURS[p], edgecolor="none", label=style.phase_label(p))
            for p in data.phases
            if p in set(phases_present)
        ]
    if map_style.show_conditions:
        handles.append(
            Line2D([], [], color="black", marker="+", linestyle="none", label="conditions")
        )
    for index, layer in enumerate(boundary_layers):
        if not layer.label:
            continue
        kinds = [] if layer.data.table.empty else list(layer.data.table["boundary_type"].unique())
        linestyle = style.BOUNDARY_STYLES.get(kinds[0], {}).get("linestyle", "-") if kinds else "-"
        handles.append(
            Line2D(
                [],
                [],
                color=layer.color or style.SOURCE_COLOURS[index % len(style.SOURCE_COLOURS)],
                linestyle=linestyle,
                label=layer.label,
            )
        )
    if handles:
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=map_style.legend_position)
