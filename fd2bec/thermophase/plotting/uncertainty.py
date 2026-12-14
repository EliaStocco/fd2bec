"""Uncertainty maps and active-learning proposals."""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from ..analysis.grids import masked_triangulation
from . import style
from .maps import BoundaryLayer, MapStyle, draw_boundaries


@dataclass(frozen=True)
class UncertaintyStyle:
    panel_size: Tuple[float, float] = (4.0, 4.0)
    cmap: str = "YlOrRd"
    max_triangle_edge: float = 0.25
    show_conditions: bool = True
    condition_size: float = 12.0
    condition_color: str = "#555555"
    proposal_size: float = 55.0
    background: str = "#f2f2f2"


def _limits(values, limits):
    low = float(np.min(values)) if limits is None or limits[0] is None else float(limits[0])
    high = float(np.max(values)) if limits is None or limits[1] is None else float(limits[1])
    return low, high


def draw_uncertainty(ax, part: pd.DataFrame, column: str, limits, ustyle: UncertaintyStyle):
    valid = part[np.isfinite(part[column].to_numpy(float))]
    valid = valid.iloc[np.lexsort((valid["temperature"].to_numpy(float),
                                   valid["field"].to_numpy(float)))]
    t, e = valid["temperature"].to_numpy(float), valid["field"].to_numpy(float)
    ax.set_facecolor(ustyle.background)
    image = None
    if len(valid):
        triangulation = masked_triangulation(t, e, _limits(t, limits[0]), _limits(e, limits[1]),
                                             ustyle.max_triangle_edge)
        if triangulation is not None and (~triangulation.mask).any():
            image = ax.tripcolor(triangulation, valid[column].to_numpy(float), shading="gouraud",
                                 cmap=ustyle.cmap, norm=Normalize(0.0, 1.0), zorder=1)
    if ustyle.show_conditions:
        ax.scatter(t, e, color=ustyle.condition_color, marker="+", s=ustyle.condition_size,
                   zorder=4)
    return image


def uncertainty_figure(
    conditions: pd.DataFrame,
    column: str,
    boundary_layers: Sequence[BoundaryLayer] = (),
    *,
    limits=(None, None),
    proposals: Optional[pd.DataFrame] = None,
    branch: str = "equilibrium",
    title: Optional[str] = None,
    colorbar_label: str = "Phase-assignment uncertainty",
    ustyle: UncertaintyStyle = UncertaintyStyle(),
    map_style: MapStyle = MapStyle(),
) -> Figure:
    """One panel per field direction; proposals (if given) as stars."""
    conditions = conditions[conditions["branch"] == branch]
    directions = sorted(conditions["field_direction"].unique())
    figure = Figure(figsize=(ustyle.panel_size[0] * len(directions), ustyle.panel_size[1]),
                    layout="constrained")
    axes = figure.subplots(1, len(directions), sharex=True, sharey=True, squeeze=False)[0]
    image = None
    for ax, direction in zip(axes, directions):
        part = conditions[conditions["field_direction"] == direction]
        image = draw_uncertainty(ax, part, column, limits, ustyle) or image
        for index, layer in enumerate(boundary_layers):
            draw_boundaries(ax, layer, field_direction=direction, branch=branch,
                            map_style=map_style,
                            color=style.SOURCE_COLOURS[index % len(style.SOURCE_COLOURS)])
        if proposals is not None:
            chosen = proposals[proposals["field_direction"] == direction]
            ax.scatter(chosen["temperature"], chosen["field"], color="#00bcd4", edgecolor="black",
                       marker="*", s=ustyle.proposal_size, linewidth=0.5, label="proposed",
                       zorder=5)
        if limits[0] is not None:
            ax.set_xlim(*limits[0])
        if limits[1] is not None:
            ax.set_ylim(*limits[1])
        ax.set_title(style.direction_label(direction))
    if image is not None:
        figure.colorbar(image, ax=list(axes), shrink=0.9).set_label(colorbar_label)
    if proposals is not None:
        axes[0].legend(loc="best")
    figure.supxlabel(map_style.xlabel, fontsize=11)
    figure.supylabel(map_style.ylabel, fontsize=11)
    if title:
        figure.suptitle(title)
    return figure
