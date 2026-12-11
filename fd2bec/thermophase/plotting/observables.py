"""Maps of observables over the phase diagram, with boundary overlays.

Three renderings, all reading only the phase-diagram dataset:

``smooth``
    Interpolated, Gaussian-filtered image with contour lines (polarization
    magnitude, lattice maps).
``phase_aware``
    Gouraud-shaded triangulations of the conditions, one per dominant phase,
    over a fallback layer of all conditions, so values are not blended across
    phase boundaries (dielectric maps).
``topology_aware``
    Phase-conditioned interpolation below bootstrap-supported critical
    endpoints and one merged interpolation above them.  This is the rendering
    for observables with a genuine first-order jump.
``direction families``
    Colour = polarization-direction family, opacity = |<P>| (direction maps).
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.tri import LinearTriInterpolator

from .. import phases as phase_vocabulary
from ..analysis.grids import GridSettings, condition_points, masked_triangulation, resolve_limits
from ..analysis.observables import (
    direction_family_grid,
    dominant_phases,
    observable_grid,
    topology_aware_observable_grid,
)
from ..dataset import PhaseDiagramData
from . import style
from .maps import BoundaryLayer, MapStyle, draw_boundaries

Row = Tuple[str, str, np.ndarray]  # (name, units, values per condition)


@dataclass(frozen=True)
class ObservableStyle:
    """Appearance of observable maps (no effect on computed values)."""

    panel_size: Tuple[float, float] = (4.0, 4.0)
    cmap: str = "viridis"
    contour_levels: int = 8
    contour_color: str = "white"
    contour_width: float = 0.6
    log: bool = False
    #: "shared" (one colour scale for all rows) or "per_row".
    colour_scale: str = "shared"
    #: Colour range from these quantiles of the condition values (None: min–max).
    colour_quantiles: Optional[Tuple[float, float]] = None
    #: Mark conditions above the colour range with white triangles.
    mark_clipped: bool = False
    show_conditions: bool = True
    condition_size: float = 12.0
    #: Label each row on the left (multi-row figures).
    row_labels: bool = True
    # phase-aware rendering
    max_triangle_edge: float = 0.25
    show_fallback: bool = True
    include_unassigned: bool = False
    contour_grid_size: int = 250
    contour_smooth_sigma: float = 3.0
    background: str = "#f2f2f2"
    # direction-family rendering
    alpha_reference: Optional[float] = None
    alpha_power: float = 1.0
    high_symmetry_max_distance: float = 0.15


def _figure(n_rows: int, n_columns: int, panel_size) -> Tuple[Figure, np.ndarray]:
    figure = Figure(figsize=(panel_size[0] * n_columns, panel_size[1] * n_rows),
                    layout="constrained")
    axes = figure.subplots(n_rows, n_columns, sharex=True, sharey=True, squeeze=False)
    return figure, axes


def _norm(values: np.ndarray, log: bool, quantiles=None):
    finite = values[np.isfinite(values)]
    if quantiles is not None and not log:
        low, high = np.quantile(finite, quantiles)
        if np.isfinite(low) and np.isfinite(high) and low < high:
            return Normalize(vmin=float(low), vmax=float(high))
    if log:
        positive = finite[finite > 0]
        if not len(positive):
            raise ValueError("No positive values for a logarithmic colour scale.")
        return LogNorm(vmin=float(positive.min()), vmax=float(positive.max()))
    low, high = float(finite.min()), float(finite.max())
    if np.isclose(low, high):
        low, high = low - 0.5, high + 0.5
    return Normalize(vmin=low, vmax=high)


def _levels(norm, count: int) -> np.ndarray:
    if count <= 0:
        return np.array([])
    if isinstance(norm, LogNorm):
        return np.geomspace(norm.vmin, norm.vmax, count + 2)[1:-1]
    return np.linspace(norm.vmin, norm.vmax, count + 2)[1:-1]


def _smooth_masked(values, sigma: float):
    from scipy.ndimage import gaussian_filter

    values = np.ma.masked_invalid(values)
    if sigma <= 0:
        return values
    valid = ~np.ma.getmaskarray(values)
    weights = gaussian_filter(valid.astype(float), sigma=sigma, mode="nearest")
    filtered = gaussian_filter(values.filled(0.0), sigma=sigma, mode="nearest")
    smoothed = np.divide(filtered, weights, out=np.zeros_like(filtered), where=weights > 1e-12)
    return np.ma.array(smoothed, mask=~valid)


def draw_smooth(ax, series, values, map_grid: GridSettings, norm, obs_style: ObservableStyle):
    grid = observable_grid(series, values, map_grid)
    image = ax.imshow(grid.values, origin="lower", aspect="auto", extent=list(grid.extent),
                      cmap=obs_style.cmap, norm=norm, interpolation="bilinear", zorder=1)
    levels = _levels(norm, obs_style.contour_levels)
    if len(levels):
        t_grid, e_grid = np.meshgrid(grid.temperature, grid.field)
        ax.contour(t_grid, e_grid, grid.values, levels=levels, colors=obs_style.contour_color,
                   linewidths=obs_style.contour_width, zorder=2)
    if obs_style.show_conditions:
        ax.scatter(grid.points[:, 0], grid.points[:, 1], color="black", marker="+",
                   s=obs_style.condition_size, zorder=3)
    return image


def draw_phase_aware(ax, series, values, map_grid: GridSettings, norm, obs_style: ObservableStyle):
    # Fixed point order (field, then temperature): the Delaunay triangulation of
    # a rectangular set of conditions is ambiguous and Qhull picks the cell
    # diagonals by input order, which changes Gouraud shading.
    order = np.lexsort((series.table["temperature"].to_numpy(float),
                        series.table["field"].to_numpy(float)))
    temperature = series.table["temperature"].to_numpy(float)[order]
    field = series.table["field"].to_numpy(float)[order]
    t_limits = resolve_limits(temperature, map_grid.temperature_limits)
    e_limits = resolve_limits(field, map_grid.field_limits)
    values = np.asarray(values, float)[order]
    finite = np.isfinite(values)
    phases = dominant_phases(series)[order]
    levels = _levels(norm, obs_style.contour_levels)
    ax.set_facecolor(obs_style.background)
    image = None
    if obs_style.show_fallback:
        fallback = masked_triangulation(temperature[finite], field[finite], t_limits, e_limits,
                                        obs_style.max_triangle_edge)
        if fallback is not None and (~fallback.mask).any():
            image = ax.tripcolor(fallback, values[finite], shading="gouraud", cmap=obs_style.cmap,
                                 norm=norm, zorder=0)
    for phase in series.phases:
        if phase == phase_vocabulary.UNASSIGNED and not obs_style.include_unassigned:
            continue
        mask = finite & (phases == phase)
        triangulation = masked_triangulation(temperature[mask], field[mask], t_limits, e_limits,
                                             obs_style.max_triangle_edge)
        if triangulation is None or not (~triangulation.mask).any():
            continue
        image = ax.tripcolor(triangulation, values[mask], shading="gouraud", cmap=obs_style.cmap,
                             norm=norm, zorder=1)
        phase_levels = levels[(levels > values[mask].min()) & (levels < values[mask].max())]
        if len(phase_levels):
            interpolator = LinearTriInterpolator(triangulation, values[mask])
            t_grid, e_grid = np.meshgrid(np.linspace(*t_limits, obs_style.contour_grid_size),
                                         np.linspace(*e_limits, obs_style.contour_grid_size))
            smooth = _smooth_masked(interpolator(t_grid, e_grid), obs_style.contour_smooth_sigma)
            if np.ma.count(smooth):
                ax.contour(t_grid, e_grid, smooth, levels=phase_levels,
                           colors=obs_style.contour_color, linewidths=obs_style.contour_width,
                           zorder=2)
    if obs_style.show_conditions:
        ax.scatter(temperature, field, color="black", marker="+", s=obs_style.condition_size,
                   zorder=4)
    return image


def draw_topology_aware(ax, series, values, map_grid, norm, obs_style, topology,
                        supercritical_pairs, supercritical_directions):
    """Draw a grid whose interpolation respects evidence-supported topology."""
    grid = topology_aware_observable_grid(
        series, values, map_grid, topology, supercritical_pairs, supercritical_directions
    )
    image = ax.imshow(grid.values, origin="lower", aspect="auto", extent=list(grid.extent),
                      cmap=obs_style.cmap, norm=norm, interpolation="nearest", zorder=1)
    levels = _levels(norm, obs_style.contour_levels)
    if len(levels):
        t_grid, e_grid = np.meshgrid(grid.temperature, grid.field)
        ax.contour(t_grid, e_grid, grid.values, levels=levels,
                   colors=obs_style.contour_color, linewidths=obs_style.contour_width, zorder=2)
    if obs_style.show_conditions:
        ax.scatter(grid.points[:, 0], grid.points[:, 1], color="black", marker="+",
                   s=obs_style.condition_size, zorder=3)
    return image


def _finish_axes(ax, map_grid: GridSettings):
    if map_grid.temperature_limits is not None:
        ax.set_xlim(*map_grid.temperature_limits)
    if map_grid.field_limits is not None:
        ax.set_ylim(*map_grid.field_limits)


def _row_label(name: str, units: str) -> str:
    return f"{name} ({units})" if units and units != "1" else name


def observable_figure(
    data: PhaseDiagramData,
    rows: Sequence[Row],
    boundary_layers: Sequence[BoundaryLayer] = (),
    map_grid: GridSettings = GridSettings(grid_size=300, smooth_sigma=3.0),
    obs_style: ObservableStyle = ObservableStyle(),
    *,
    render: str = "smooth",
    branch: str = "equilibrium",
    labels: Optional[Sequence[str]] = None,
    colorbar_label: Optional[str] = None,
    title: Optional[str] = None,
    map_style: MapStyle = MapStyle(),
    topology=None,
    supercritical_pairs=(),
    supercritical_directions=(),
) -> Figure:
    """Rows = quantities, columns = field directions."""
    if render not in ("smooth", "phase_aware", "topology_aware"):
        raise ValueError("render must be 'smooth', 'phase_aware' or 'topology_aware'.")
    if render == "topology_aware" and topology is None:
        raise ValueError("topology_aware rendering needs bootstrap-supported boundaries.")
    directions = data.field_directions()
    figure, axes = _figure(len(rows), len(directions), obs_style.panel_size)
    labels = list(labels) if labels else [_row_label(name, units) for name, units, _ in rows]
    shared_norm = _norm(np.concatenate([np.ravel(v) for _, _, v in rows]), obs_style.log,
                        obs_style.colour_quantiles)
    images = []
    for r, (name, _units, values) in enumerate(rows):
        norm = (shared_norm if obs_style.colour_scale == "shared"
                else _norm(values, obs_style.log, obs_style.colour_quantiles))
        clipped_label = None
        image = None
        for c, direction in enumerate(directions):
            ax = axes[r, c]
            mask = ((data.table["field_direction"] == direction)
                    & (data.table["branch"] == branch)).to_numpy()
            series = data.select(field_direction=direction, branch=branch)
            if series.table.empty:
                ax.set_visible(False)
                continue
            if render == "smooth":
                image = draw_smooth(ax, series, values[mask], map_grid, norm, obs_style) or image
            elif render == "phase_aware":
                image = draw_phase_aware(ax, series, values[mask], map_grid, norm, obs_style) or image
            else:
                image = draw_topology_aware(
                    ax, series, values[mask], map_grid, norm, obs_style, topology,
                    supercritical_pairs, supercritical_directions,
                ) or image
            if obs_style.mark_clipped:
                above = values[mask] > norm.vmax
                if above.any():
                    ax.scatter(series.table["temperature"].to_numpy(float)[above],
                               series.table["field"].to_numpy(float)[above], marker="^", s=38,
                               facecolor="white", edgecolor="black", linewidth=0.7, zorder=8)
                    clipped_label = f"> {norm.vmax:.2g}"
            for index, layer in enumerate(boundary_layers):
                draw_boundaries(ax, layer, field_direction=direction, branch=branch,
                                map_style=map_style,
                                color=style.SOURCE_COLOURS[index % len(style.SOURCE_COLOURS)])
            _finish_axes(ax, map_grid)
            if len(rows) == 1:
                ax.text(0.97, 0.97, style.direction_label(direction), transform=ax.transAxes,
                        ha="right", va="top", zorder=10, fontsize=10,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black"))
            elif r == 0:
                ax.set_title(style.direction_label(direction))
            if c == 0 and len(rows) > 1 and obs_style.row_labels:
                ax.annotate(labels[r], xy=(0, 0.5), xycoords="axes fraction", xytext=(-48, 0),
                            textcoords="offset points", ha="right", va="center", rotation=90)
        images.append(image)
        if clipped_label:
            axes[r, 0].scatter([], [], marker="^", s=38, facecolor="white", edgecolor="black",
                               linewidth=0.7, label=clipped_label)
            axes[r, 0].legend(loc="lower right", frameon=True)
        if obs_style.colour_scale == "per_row" and image is not None:
            figure.colorbar(image, ax=list(axes[r, :]), shrink=0.9).set_label(labels[r])
    if obs_style.colour_scale == "shared" and images and images[-1] is not None:
        label = colorbar_label or (labels[0] if len(rows) == 1 else ", ".join(labels))
        figure.colorbar(images[-1], ax=list(axes.ravel()), shrink=0.9).set_label(label)
    figure.supxlabel(map_style.xlabel, fontsize=11)
    figure.supylabel(map_style.ylabel, fontsize=11)
    if title:
        figure.suptitle(title)
    return figure


def direction_family_figure(
    data: PhaseDiagramData,
    observable: str,
    boundary_layers: Sequence[BoundaryLayer] = (),
    map_grid: GridSettings = GridSettings(grid_size=300, smooth_sigma=5.0),
    obs_style: ObservableStyle = ObservableStyle(),
    *,
    monoclinic: bool = False,
    branch: str = "equilibrium",
    map_style: MapStyle = MapStyle(),
) -> Figure:
    """Colour = direction family of <P>, opacity = |<P>| / reference."""
    vectors = data.observable(observable)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError(f"{observable!r} is not a three-component vector observable.")
    reference = obs_style.alpha_reference or float(np.nanmax(np.linalg.norm(vectors, axis=1)))
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("The opacity reference must be positive.")
    directions = data.field_directions()
    figure, axes = _figure(1, len(directions), obs_style.panel_size)
    families = None
    for c, direction in enumerate(directions):
        ax = axes[0, c]
        mask = ((data.table["field_direction"] == direction)
                & (data.table["branch"] == branch)).to_numpy()
        series = data.select(field_direction=direction, branch=branch)
        grid = direction_family_grid(series, vectors[mask], map_grid, monoclinic=monoclinic,
                                     high_symmetry_max_distance=obs_style.high_symmetry_max_distance)
        families = grid.families
        colours = np.array([style.FAMILY_COLOURS[f] for f in families])
        rgba = np.zeros(grid.family.shape + (4,))
        rgba[..., :3] = colours[grid.family]
        alpha = np.clip(grid.intensity / reference, 0.0, 1.0) ** obs_style.alpha_power
        rgba[..., 3] = np.where(grid.valid, np.nan_to_num(alpha), 0.0)
        ax.imshow(rgba, origin="lower", aspect="auto", extent=list(grid.extent),
                  interpolation="bilinear", zorder=1)
        for index, layer in enumerate(boundary_layers):
            draw_boundaries(ax, layer, field_direction=direction, branch=branch,
                            map_style=map_style,
                            color=style.SOURCE_COLOURS[index % len(style.SOURCE_COLOURS)])
        if obs_style.show_conditions:
            points, _ = condition_points(series, map_grid.mirror_field)
            ax.scatter(points[:, 0], points[:, 1], color="black", marker="+",
                       s=obs_style.condition_size, zorder=3)
        _finish_axes(ax, map_grid)
        ax.text(0.97, 0.97, style.direction_label(direction), transform=ax.transAxes, ha="right",
                va="top", zorder=10, fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black"))
    handles = [Line2D([], [], color=style.FAMILY_COLOURS[f], linewidth=5,
                      label=style.FAMILY_LABELS[f]) for f in families]
    axes[0, 0].legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.02),
                      title="Polarization direction family" if monoclinic
                      else "Polarization direction")
    figure.supxlabel(map_style.xlabel, fontsize=11)
    figure.supylabel(map_style.ylabel, fontsize=11)
    return figure
