"""Phase boundaries and maps from per-phase free energies (any method).

Free energies ``G_p(T, E)`` of a series (one field direction and branch) are
interpolated linearly on the T–E grid, each phase only over the conditions
where it exists, as differences from the lowest free energy of each condition
(that common reference is interpolated over all conditions and added back);
no smoothing is applied, since the data are deterministic.
With mirroring, interpolation uses the measured E ≥ 0 conditions and the grid
is evaluated at |E|: G is even in E but has a cusp at E = 0 in polar phases
(∂G/∂E = −P changes sign with the domain), which interpolating across E = 0
would smooth away.

* **Free-energy crossings** (``boundary_type = free_energy_crossing``): for
  every pair (a, b), the zero contour of ``G_a − G_b``, kept where a and b are
  the two lowest phases, i.e. ``max(G_a, G_b) ≤ min_{c≠a,b} G_c``.
  Interpolating the smooth difference gives the transition line directly,
  unlike the label-based boundaries of one-hot labels.
* **Metastability limits** (``boundary_type = spinodal``): where a phase stops
  having a (stable) solution. The 0.5 contour of the interpolated existence
  indicator approximates the limit; ``phase_b`` is ``unassigned`` ("no
  solution beyond"). Its precision is limited by the condition spacing.
"""

from dataclasses import replace
from itertools import combinations
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator, griddata

from .. import dataset as ds
from ..phases import UNASSIGNED
from .boundaries import contour_lines
from .grids import GridSettings, PhaseGrid, condition_points, resolve_limits

#: Stand-in free energy of a phase that does not exist at a grid point.
ABSENT = 1e300


class _Axes:
    def __init__(self, temperature: np.ndarray, field: np.ndarray):
        self.temperature, self.field = temperature, field


def _interpolate(points: np.ndarray, values: np.ndarray, t_grid: np.ndarray,
                 e_grid: np.ndarray) -> np.ndarray:
    """Linear interpolation of scattered (T, E) values; NaN outside the data.

    Degenerate point sets need care: Delaunay triangulation of collinear points
    is ill-defined (SciPy may return meaningless values instead of failing).
    If all points share one field (or one temperature), the values are
    interpolated along that line and held constant across it; the existence
    mask then limits how far that extends.
    """
    if len(points) == 0:
        return np.full(t_grid.shape, np.nan)
    for axis, grid_along in ((1, t_grid), (0, e_grid)):
        # axis = the coordinate that is constant over all points
        if np.ptp(points[:, axis]) == 0:
            along = points[:, 1 - axis]
            if len(np.unique(along)) < 2:
                return np.full(t_grid.shape, float(values.mean()) if len(values) else np.nan)
            order = np.argsort(along)
            result = np.interp(grid_along, along[order], values[order], left=np.nan, right=np.nan)
            return result
    if len(points) < 3 or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        return np.full(t_grid.shape, np.nan)
    return griddata(points, values, (t_grid, e_grid), method="linear")


def energy_grids(series: ds.PhaseDiagramData, settings: GridSettings):
    """Interpolated free energy of each phase; NaN where a phase has no data nearby."""
    if settings.mirror_field and set(series.branches()) - {"equilibrium"}:
        raise ValueError("Mirroring E → -E is only valid for equilibrium data.")
    phases = [p for p in series.phases if ds.FREE_ENERGY_PREFIX + p in series.table]
    mirrored, _ = condition_points(series, settings.mirror_field)
    t_min, t_max = resolve_limits(mirrored[:, 0], settings.temperature_limits)
    e_min, e_max = resolve_limits(mirrored[:, 1], settings.field_limits)
    temperature = np.linspace(t_min, t_max, settings.grid_size)
    field = np.linspace(e_min, e_max, settings.grid_size)
    t_grid, e_grid = np.meshgrid(temperature, field)
    # Interpolate on measured (T, E ≥ 0); mirroring evaluates the grid at |E|.
    points, rows = condition_points(series, mirror_field=False)
    if settings.mirror_field:
        e_grid = np.abs(e_grid)
    grids: Dict[str, np.ndarray] = {}
    existence: Dict[str, np.ndarray] = {}
    table = np.column_stack([series.table[ds.FREE_ENERGY_PREFIX + p].to_numpy(float)[rows] for p in phases])
    # Interpolate each phase relative to the lowest free energy of its condition
    # (a smooth, common reference known everywhere): G varies steeply with T, so
    # interpolating G itself across the large triangles of a phase that exists
    # only in part of the plane would be badly biased; the argmin is unaffected.
    reference_values = np.nanmin(np.where(np.isfinite(table), table, np.nan), axis=1)
    known = np.isfinite(reference_values)
    reference = _interpolate(points[known], reference_values[known], t_grid, e_grid)
    for index, phase in enumerate(phases):
        values = table[:, index]
        finite = np.isfinite(values)
        existence[phase] = griddata(points, finite.astype(float), (t_grid, e_grid), method="linear")
        grids[phase] = reference + _interpolate(points[finite], values[finite] - reference_values[finite],
                                                t_grid, e_grid)
        # Outside its existence region a phase has no free energy.
        grids[phase] = np.where(existence[phase] >= 0.5, grids[phase], np.nan)
    return temperature, field, grids, existence


def free_energy_phase_grid(series: ds.PhaseDiagramData, settings: GridSettings) -> PhaseGrid:
    """One-hot 'fractions' of the lowest interpolated free energy (for phase maps)."""
    temperature, field, grids, _ = energy_grids(series, settings)
    phases = list(grids)
    stacked = np.stack([grids[p] for p in phases], axis=-1)
    valid = np.isfinite(stacked).any(axis=-1)
    lowest = np.argmin(np.where(np.isfinite(stacked), stacked, np.inf), axis=-1)
    fractions = np.zeros_like(stacked)
    np.put_along_axis(fractions, lowest[..., None], 1.0, axis=-1)
    fractions[~valid] = np.nan
    points, _ = condition_points(series, settings.mirror_field)
    return PhaseGrid(temperature, field, phases, fractions, valid, points)


def _rows(lines, phase_a, phase_b, kind, direction, branch, segment):
    rows = []
    for line in lines:
        for vertex, (t, e) in enumerate(line):
            rows.append({"segment": segment, "vertex": vertex, "temperature": float(t),
                         "field": float(e), "field_direction": direction, "branch": branch,
                         "phase_a": phase_a, "phase_b": phase_b, "boundary_type": kind})
        segment += 1
    return rows, segment


def series_boundaries(series: ds.PhaseDiagramData, settings: GridSettings, *, tolerance: float = 0.0,
                      metastability: bool = False, segment: int = 0):
    """Boundary rows of one series; returns ``(rows, next_segment)``."""
    direction, branch = series.field_directions()[0], series.branches()[0]
    temperature, field, grids, existence = energy_grids(series, settings)
    axes = _Axes(temperature, field)
    phases = list(grids)
    rows: List[dict] = []
    for a, b in combinations(phases, 2):
        # A phase absent at a grid point cannot be lower there: give it a huge
        # (finite, so interpolation stays defined) free energy. Where a or b
        # is absent the margin is NaN and the vertex is rejected.
        others = [np.where(np.isfinite(grids[c]), grids[c], ABSENT) for c in phases if c not in (a, b)]
        lowest_other = np.min(np.stack(others), axis=0) if others else np.full(grids[a].shape, ABSENT)
        margin = lowest_other - np.maximum(grids[a], grids[b])
        margin_at = RegularGridInterpolator((field, temperature), margin, bounds_error=False,
                                            fill_value=np.nan)
        kept = []
        for line in contour_lines(axes, grids[a] - grids[b]):
            keep = margin_at(line[:, [1, 0]]) >= -tolerance
            edges = np.flatnonzero(np.diff(np.r_[False, keep, False]))
            kept += [line[s:e] for s, e in zip(edges[::2], edges[1::2]) if e - s >= 2]
        new, segment = _rows(kept, a, b, "free_energy_crossing", direction, branch, segment)
        rows += new
    if metastability:
        for phase in phases:
            indicator = existence[phase]
            if np.nanmin(indicator) >= 0.5:
                continue  # the phase exists everywhere: no limit
            lines = [line for line in contour_lines(axes, indicator, 0.5) if len(line) >= 2]
            new, segment = _rows(lines, phase, UNASSIGNED, "spinodal", direction, branch, segment)
            rows += new
    return rows, segment


def free_energy_boundaries(
    data: ds.PhaseDiagramData,
    settings: GridSettings = GridSettings(smooth=False),
    *,
    tolerance: float = 0.0,
    metastability: bool = False,
    source_path: Optional[ds.PathLike] = None,
) -> ds.BoundaryData:
    """Free-energy crossings (and optionally metastability limits) of every series."""
    if not data.has_free_energies:
        raise ValueError("The dataset has no free_energy_* columns.")
    settings = replace(settings, smooth=False)
    rows: List[dict] = []
    segment = 0
    for direction in data.field_directions():
        for branch in data.branches():
            series = data.select(field_direction=direction, branch=branch)
            if series.table.empty:
                continue
            new, segment = series_boundaries(series, settings, tolerance=tolerance,
                                             metastability=metastability, segment=segment)
            rows += new
    return ds.create_boundaries(
        pd.DataFrame(rows, columns=list(ds.BOUNDARY_COLUMNS)),
        source=ds.source_record(data, source_path),
        settings={"grid": settings.to_dict(),
                  "free_energy": {"tolerance": tolerance, "metastability": metastability},
                  "note": "field is signed: negative values come from mirroring E -> -E"},
    )
