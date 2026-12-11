"""Boundary-aware ("piecewise") maps: every phase region is filled from its own data only.

The phase regions are the dominant phase of the interpolated fractions with
the boundary settings, i.e. the same grid whose contours are the drawn
boundaries (``unassigned`` included as a phase). Inside the region of phase X,
the map value comes from data of phase X only:

``snapshot`` source
    per-(condition, phase) averages over the snapshots of phase X
    (:mod:`fd2bec.thermophase.md.phase_resolved`): a mixed condition feeds
    every phase it contains.
``dominant`` source
    the full condition averages of the conditions whose dominant phase is X.

Per phase: linear interpolation of its points over the whole grid (nearest
neighbour outside their hull; nearest only with fewer than three points), then
Gaussian smoothing restricted to the region (normalized convolution: no value
from another region enters), then the region is copied into the map. A region
without any point of its phase stays NaN. Maps therefore jump at boundaries;
field derivatives are masked on the boundary pixels (``regime`` = region index).
"""

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter

from ..dataset import PhaseDiagramData
from .grids import GridSettings, interpolate_fractions, interpolate_values
from .observables import (
    HIGH_SYMMETRY_FAMILIES,
    MONOCLINIC_FAMILIES,
    dominant_phases,
    family_distances,
)

SOURCES = ("snapshot", "dominant")
#: (temperature, field, values) of one phase.
PhasePoints = Tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass
class Regions:
    """Phase regions of one series on the boundary grid."""

    temperature: np.ndarray  # (n_t,)
    field: np.ndarray  # (n_e,)
    phases: Sequence[str]
    index: np.ndarray  # (n_e, n_t) index into phases, -1 where invalid

    @property
    def extent(self):
        return (float(self.temperature[0]), float(self.temperature[-1]),
                float(self.field[0]), float(self.field[-1]))

    def sigma_cells(self, temperature_sigma: float, field_sigma: float) -> Tuple[float, float]:
        """Physical Gaussian widths (K, MV/m) → (field, temperature) grid cells."""
        return (field_sigma / (self.field[1] - self.field[0]),
                temperature_sigma / (self.temperature[1] - self.temperature[0]))

    def phase_at(self, temperature, field) -> np.ndarray:
        """Region phase of the grid cell nearest to each point ('' outside)."""
        t = np.clip(np.searchsorted(self.temperature, temperature), 1, len(self.temperature) - 1)
        t -= (temperature - self.temperature[t - 1]) < (self.temperature[t] - temperature)
        e = np.clip(np.searchsorted(self.field, field), 1, len(self.field) - 1)
        e -= (field - self.field[e - 1]) < (self.field[e] - field)
        index = self.index[e, t]
        names = np.array(list(self.phases) + [""], dtype=object)
        return names[np.where(index >= 0, index, len(self.phases))]


def phase_regions(series: PhaseDiagramData, grid_settings: GridSettings) -> Regions:
    """Dominant phase of the fractions interpolated exactly as for the boundaries."""
    grid = interpolate_fractions(series, grid_settings)
    index, _ = grid.dominant()
    return Regions(grid.temperature, grid.field, list(grid.phases),
                   np.where(grid.valid, index, -1))


def dominant_subsets(series: PhaseDiagramData) -> Dict[str, PhaseDiagramData]:
    """``{phase: conditions of series whose dominant phase is that phase}``."""
    dominant = dominant_phases(series)
    return {phase: PhaseDiagramData(series.table.loc[dominant == phase].reset_index(drop=True),
                                    dict(series.meta))
            for phase in series.phases if (dominant == phase).any()}


def phase_sources(series: PhaseDiagramData, source: str,
                  resolved: Optional[Mapping[str, PhaseDiagramData]] = None,
                  ) -> Dict[str, PhaseDiagramData]:
    """Per-phase datasets of one series (one field direction and branch)."""
    if source == "dominant":
        return dominant_subsets(series)
    if source != "snapshot":
        raise ValueError(f"source must be one of {SOURCES}.")
    if resolved is None:
        raise ValueError("The snapshot source needs phase-resolved observables.")
    direction, branch = series.field_directions()[0], series.branches()[0]
    result = {}
    for phase, data in resolved.items():
        part = data.select(field_direction=direction, branch=branch)
        if not part.table.empty:
            result[phase] = part
    return result


def _interpolate(points: np.ndarray, values: np.ndarray, t_grid, e_grid) -> np.ndarray:
    unique = np.unique(points, axis=0)
    if len(unique) >= 3:
        try:
            return interpolate_values(points, values, t_grid, e_grid, "linear", True)
        except ValueError:  # collinear points
            pass
    return griddata(points, values, (t_grid, e_grid), method="nearest")


def smooth_inside(values: np.ndarray, inside: np.ndarray, sigma) -> np.ndarray:
    """Gaussian smoothing that only uses (and only returns meaningful values in) ``inside``."""
    if np.all(np.asarray(sigma, float) <= 0):
        return values
    weights = gaussian_filter(inside.astype(float), sigma=sigma, mode="nearest")
    filtered = gaussian_filter(np.where(inside, values, 0.0), sigma=sigma, mode="nearest")
    return np.divide(filtered, weights, out=np.full_like(filtered, np.nan), where=weights > 1e-12)


def piecewise_grid(regions: Regions, per_phase: Mapping[str, PhasePoints], sigma_cells,
                   *, mirror_field: bool = False, odd_in_field: bool = False) -> np.ndarray:
    """Fill every phase region from that phase's points only (see module docstring)."""
    t_grid, e_grid = np.meshgrid(regions.temperature, regions.field)
    result = np.full(t_grid.shape, np.nan)
    for k, phase in enumerate(regions.phases):
        inside = regions.index == k
        if not inside.any() or phase not in per_phase:
            continue
        temperature, field, values = (np.asarray(a, float) for a in per_phase[phase])
        finite = np.isfinite(values)
        temperature, field, values = temperature[finite], field[finite], values[finite]
        if not len(values):
            continue
        if mirror_field:
            temperature = np.concatenate([temperature, temperature])
            field = np.concatenate([field, -field])
            values = np.concatenate([values, -values if odd_in_field else values])
        grid = _interpolate(np.column_stack([temperature, field]), values, t_grid, e_grid)
        result[inside] = smooth_inside(grid, inside, sigma_cells)[inside]
    return result


def points_of(datasets: Mapping[str, PhaseDiagramData], values: Mapping[str, np.ndarray]
              ) -> Dict[str, PhasePoints]:
    """Pair each phase's values with its condition coordinates."""
    return {phase: (data.table["temperature"].to_numpy(float),
                    data.table["field"].to_numpy(float), np.asarray(values[phase], float))
            for phase, data in datasets.items() if phase in values}


def classify_families(components: np.ndarray, *, monoclinic: bool = False,
                      high_symmetry_max_distance: float = 0.15):
    """Direction family of already-smoothed gridded ``<P>`` components (n_e, n_t, 3).

    Same rules as :func:`~.observables.direction_family_grid`, without its
    smoothing (the piecewise components are smoothed within their regions).
    Returns ``(family, intensity, valid, families)``.
    """
    intensity = np.linalg.norm(components, axis=-1)
    valid = np.isfinite(components).all(axis=-1) & (intensity > 0)
    safe = np.where(valid[..., None], components, 0.0)
    norm = np.where(valid, intensity, 1.0)[..., None]
    if not monoclinic:
        references = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
        references /= np.linalg.norm(references, axis=1)[:, None]
        scores = np.sort(np.abs(safe) / norm, axis=-1) @ references.T
        return np.argmax(scores, axis=-1), intensity, valid, HIGH_SYMMETRY_FAMILIES
    distances = family_distances(np.sort(safe**2 / norm**2, axis=-1))
    family = np.argmin(distances, axis=-1)
    near = np.min(distances[..., :3], axis=-1) <= high_symmetry_max_distance
    family[near] = np.argmin(distances[..., :3], axis=-1)[near]
    return family, intensity, valid, MONOCLINIC_FAMILIES
