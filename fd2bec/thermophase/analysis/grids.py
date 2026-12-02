"""Phase fractions interpolated from scattered conditions onto a regular T–E grid.

This is method-agnostic: it uses only :meth:`PhaseDiagramData.fractions`,
which every kind of phase information (fractions, labels, free energies)
provides.

Algorithm (faithful port of the original HDBSCAN workflow):

1. Optionally mirror the conditions to negative field (``E → -E``).
2. Interpolate each phase fraction on a ``grid_size × grid_size`` grid
   (``scipy.interpolate.griddata``), optionally filling the outside of the
   interpolation hull with the nearest condition.
3. Clip fractions to [0, 1] and renormalize them to unit sum.
4. Optionally Gaussian-smooth them with a normalized convolution that keeps
   the unit sum (:func:`smooth_fractions`). ``smooth_sigma`` is in grid cells,
   as in the original scripts.
"""

from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.tri import Triangulation
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter

from .. import phases as phase_vocabulary
from ..dataset import PhaseDiagramData

Limits = Optional[Tuple[Optional[float], Optional[float]]]


@dataclass(frozen=True)
class GridSettings:
    """How scattered conditions are turned into a regular grid."""

    grid_size: int = 400
    interpolation: str = "linear"
    fill_outside_hull: bool = True
    mirror_field: bool = True
    smooth: bool = True
    #: Gaussian width in grid cells (original-workflow convention).
    smooth_sigma: float = 10.0
    #: Temperature limits (K); ``None`` entries use the data range.
    temperature_limits: Limits = None
    #: Field limits (MV/m, signed when mirrored); ``None`` entries use the data range.
    field_limits: Limits = None
    #: Include ``unassigned`` as a competing population.
    include_unassigned: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PhaseGrid:
    """Interpolated phase fractions of one field direction and branch."""

    temperature: np.ndarray  # (n_t,)
    field: np.ndarray  # (n_e,)
    phases: List[str]
    fractions: np.ndarray  # (n_e, n_t, n_phases), NaN where invalid
    valid: np.ndarray  # (n_e, n_t) bool
    #: The (possibly mirrored) condition coordinates used for interpolation.
    points: np.ndarray  # (n_points, 2): temperature, field

    @property
    def extent(self) -> Tuple[float, float, float, float]:
        return (
            float(self.temperature[0]),
            float(self.temperature[-1]),
            float(self.field[0]),
            float(self.field[-1]),
        )

    def dominant(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return the index of the dominant phase and its fraction at each grid point."""
        filled = np.where(np.isfinite(self.fractions), self.fractions, -np.inf)
        index = np.argmax(filled, axis=-1)
        confidence = np.where(self.valid, np.max(filled, axis=-1), np.nan)
        return index, confidence


def resolve_limits(values: np.ndarray, limits: Limits) -> Tuple[float, float]:
    """Replace missing limits by the data range."""
    low = float(np.min(values)) if limits is None or limits[0] is None else float(limits[0])
    high = float(np.max(values)) if limits is None or limits[1] is None else float(limits[1])
    return low, high


def interpolate_values(
    points: np.ndarray,
    values: np.ndarray,
    temperature_grid: np.ndarray,
    field_grid: np.ndarray,
    method: str = "linear",
    fill_outside_hull: bool = True,
) -> np.ndarray:
    """Interpolate scattered values; optionally fill outside the hull by nearest neighbour."""
    try:
        result = griddata(points, values, (temperature_grid, field_grid), method=method)
    except Exception as exc:  # scipy raises QhullError for collinear points
        raise ValueError(
            "Could not interpolate the condition data; the method requires "
            "non-collinear temperature–field coordinates."
        ) from exc
    if fill_outside_hull and np.isnan(result).any():
        nearest = griddata(points, values, (temperature_grid, field_grid), method="nearest")
        result = np.where(np.isfinite(result), result, nearest)
    return result


def smooth_fractions(fractions: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian-smooth fractions within the valid region, preserving their unit sum."""
    weights = gaussian_filter(valid.astype(float), sigma=sigma, mode="nearest")
    smoothed = np.empty_like(fractions)
    for index in range(fractions.shape[-1]):
        values = np.where(valid, fractions[..., index], 0.0)
        filtered = gaussian_filter(values, sigma=sigma, mode="nearest")
        smoothed[..., index] = np.divide(
            filtered, weights, out=np.zeros_like(filtered), where=weights > 0
        )
    smoothed[~valid] = np.nan
    totals = np.nansum(smoothed, axis=-1, keepdims=True)
    smoothed = np.divide(smoothed, totals, out=np.full_like(smoothed, np.nan), where=totals > 0)
    smoothed[~valid] = np.nan
    return smoothed


def grid_phases(data: PhaseDiagramData, include_unassigned: bool = True) -> List[str]:
    """Phases that compete on the grid, in canonical order."""
    names = data.phases
    if not include_unassigned:
        names = [p for p in names if p != phase_vocabulary.UNASSIGNED]
    return names


def condition_points(
    data: PhaseDiagramData, mirror_field: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(points, row_index)``, mirrored to negative field if requested.

    Points are sorted by field, then temperature, regardless of the row order
    of the dataset. On a rectangular set of conditions the Delaunay
    triangulation behind linear interpolation is not unique (each cell can be
    split along either diagonal) and Qhull's choice depends on the input
    order, so a fixed order makes the result independent of how a CSV is
    sorted. This order is the one of the original workflow.
    """
    rows = np.lexsort(
        (data.table["temperature"].to_numpy(float), data.table["field"].to_numpy(float))
    )
    temperature = data.table["temperature"].to_numpy(float)[rows]
    field = data.table["field"].to_numpy(float)[rows]
    if mirror_field:
        temperature = np.concatenate([temperature, temperature])
        field = np.concatenate([field, -field])
        rows = np.concatenate([rows, rows])
    return np.column_stack([temperature, field]), rows


def _check_single_series(data: PhaseDiagramData) -> None:
    if len(data.field_directions()) != 1 or len(data.branches()) != 1:
        raise ValueError(
            "Interpolate one field direction and branch at a time; use data.select(...)."
        )


def interpolate_fractions(
    data: PhaseDiagramData,
    settings: GridSettings = GridSettings(),
    *,
    symmetrize_mirror: bool = False,
) -> PhaseGrid:
    """Interpolate the phase fractions of one field direction and branch.

    ``symmetrize_mirror`` averages the grid with its field reflection when the
    field limits are symmetric, as the original filled phase map did.
    """
    _check_single_series(data)
    if settings.mirror_field and set(data.branches()) - {"equilibrium"}:
        raise ValueError("Mirroring E → -E is only valid for equilibrium data.")
    names = grid_phases(data, settings.include_unassigned)
    fractions_table = data.fractions()[names].to_numpy(float)
    points, rows = condition_points(data, settings.mirror_field)
    if np.unique(points[:, 0]).size < 2 or np.unique(points[:, 1]).size < 2:
        raise ValueError("Each series needs at least two temperatures and two fields.")

    t_min, t_max = resolve_limits(points[:, 0], settings.temperature_limits)
    e_min, e_max = resolve_limits(points[:, 1], settings.field_limits)
    temperature = np.linspace(t_min, t_max, settings.grid_size)
    field = np.linspace(e_min, e_max, settings.grid_size)
    temperature_grid, field_grid = np.meshgrid(temperature, field)

    stacked = np.stack(
        [
            interpolate_values(
                points,
                fractions_table[rows, index],
                temperature_grid,
                field_grid,
                settings.interpolation,
                settings.fill_outside_hull,
            )
            for index in range(len(names))
        ],
        axis=-1,
    )
    if symmetrize_mirror and settings.mirror_field and np.isclose(e_min, -e_max):
        stacked = 0.5 * (stacked + stacked[::-1])

    valid = np.isfinite(stacked).all(axis=-1)
    stacked = np.clip(np.where(np.isfinite(stacked), stacked, 0.0), 0.0, 1.0)
    totals = stacked.sum(axis=-1, keepdims=True)
    stacked = np.divide(stacked, totals, out=np.zeros_like(stacked), where=totals > 0)
    stacked[~valid] = np.nan
    if settings.smooth:
        stacked = smooth_fractions(stacked, valid, settings.smooth_sigma)
    return PhaseGrid(temperature, field, names, stacked, valid, points)


def interpolate_observable(
    data: PhaseDiagramData,
    values: np.ndarray,
    settings: GridSettings = GridSettings(),
    *,
    odd_in_field: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate one condition-level quantity of a single series onto the grid.

    ``odd_in_field`` flips the sign of the mirrored values (for quantities
    that change sign with the field). Returns ``(temperature, field, grid)``.
    """
    _check_single_series(data)
    values = np.asarray(values, dtype=float)
    points, rows = condition_points(data, settings.mirror_field)
    mirrored = values[rows].copy()
    if settings.mirror_field and odd_in_field:
        mirrored[len(values) :] *= -1.0
    t_min, t_max = resolve_limits(points[:, 0], settings.temperature_limits)
    e_min, e_max = resolve_limits(points[:, 1], settings.field_limits)
    temperature = np.linspace(t_min, t_max, settings.grid_size)
    field = np.linspace(e_min, e_max, settings.grid_size)
    temperature_grid, field_grid = np.meshgrid(temperature, field)
    finite = np.isfinite(mirrored)
    grid = interpolate_values(
        points[finite],
        mirrored[finite],
        temperature_grid,
        field_grid,
        settings.interpolation,
        settings.fill_outside_hull,
    )
    return temperature, field, grid


def masked_triangulation(
    temperature: Sequence[float],
    field: Sequence[float],
    temperature_limits: Tuple[float, float],
    field_limits: Tuple[float, float],
    max_edge: float = 0.25,
) -> Optional[Triangulation]:
    """Delaunay triangulation of conditions, masking triangles that span large gaps.

    Edge lengths are measured after scaling each axis by its displayed range,
    so interpolation does not bridge holes in an irregular set of conditions.
    Returns ``None`` when fewer than three non-collinear points exist.
    """
    temperature = np.asarray(temperature, dtype=float)
    field = np.asarray(field, dtype=float)
    if len(temperature) < 3:
        return None
    t_scale = temperature_limits[1] - temperature_limits[0]
    e_scale = field_limits[1] - field_limits[0]
    if t_scale <= 0 or e_scale <= 0:
        raise ValueError("Limits must span a non-zero temperature and field range.")
    x = (temperature - temperature_limits[0]) / t_scale
    y = (field - field_limits[0]) / e_scale
    try:
        triangulation = Triangulation(x, y)
    except (RuntimeError, ValueError):
        return None
    vertices = np.column_stack([x, y])[triangulation.triangles]
    edges = np.stack(
        [
            np.linalg.norm(vertices[:, 0] - vertices[:, 1], axis=1),
            np.linalg.norm(vertices[:, 1] - vertices[:, 2], axis=1),
            np.linalg.norm(vertices[:, 2] - vertices[:, 0], axis=1),
        ],
        axis=1,
    )
    triangulation.set_mask(edges.max(axis=1) > max_edge)
    triangulation.x = temperature
    triangulation.y = field
    return triangulation
