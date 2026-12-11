"""Method-agnostic analysis of observables in a phase-diagram dataset.

* :func:`field_aligned_tensor` projects a symmetric rank-2 observable (e.g.
  the dielectric tensor) on the applied-field direction: ``n·ε·n``, the two
  eigenvalues of the block transverse to ``n``, and the Frobenius norm.
* :func:`observable_grid` interpolates a condition-level scalar on a T–E grid
  and applies a plain Gaussian filter (σ in grid cells), as the original
  observable maps did.
* :func:`direction_family_grid` classifies an interpolated polarization vector
  field into direction families: [001], [011], [111], and optionally the
  monoclinic M_A, M_B, M_C lines, in sorted squared-direction-cosine space.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from ..dataset import FIELD_VECTOR_COLUMNS, PhaseDiagramData
from .grids import GridSettings, condition_points, interpolate_values, resolve_limits
from .phase_map import phase_map
from .topology import supercritical_endpoints

TENSOR_INDEX = {"xx": (0, 0), "yy": (1, 1), "zz": (2, 2), "xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
FIELD_ALIGNED = ("parallel", "transverse_min", "transverse_max", "frobenius")

HIGH_SYMMETRY_FAMILIES = ("[001]", "[011]", "[111]")
MONOCLINIC_FAMILIES = ("[001]", "[011]", "[111]", "M_A", "M_B", "M_C")


# ------------------------------------------------------------ tensors


def tensor_values(data: PhaseDiagramData, observable: str) -> np.ndarray:
    """Return a symmetric rank-2 observable as an ``(n, 3, 3)`` array."""
    components = data.components(observable)
    if set(components) != set(TENSOR_INDEX):
        raise ValueError(
            f"Observable {observable!r} is not a symmetric tensor "
            f"(components {components}, expected {sorted(TENSOR_INDEX)})."
        )
    values = data.observable(observable)
    tensor = np.zeros((len(values), 3, 3))
    for index, component in enumerate(components):
        i, j = TENSOR_INDEX[component]
        tensor[:, i, j] = tensor[:, j, i] = values[:, index]
    return tensor


def transverse_basis(axis: np.ndarray) -> np.ndarray:
    """Two orthonormal vectors perpendicular to ``axis`` (as columns)."""
    trial = np.eye(3)[np.argmin(np.abs(axis))]
    first = np.cross(axis, trial)
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    return np.column_stack([first, second])


def field_aligned_tensor(data: PhaseDiagramData, observable: str) -> pd.DataFrame:
    """Field-aligned projections of a symmetric tensor observable, one row per condition.

    The transverse eigenvalues do not depend on the choice of transverse
    basis, so the result is well defined for every field direction.
    """
    tensors = tensor_values(data, observable)
    axes = data.table[list(FIELD_VECTOR_COLUMNS)].to_numpy(float)
    rows = []
    for tensor, axis in zip(tensors, axes):
        basis = transverse_basis(axis)
        transverse = np.linalg.eigvalsh(basis.T @ tensor @ basis)
        rows.append(
            {
                "parallel": axis @ tensor @ axis,
                "transverse_min": transverse[0],
                "transverse_max": transverse[1],
                "frobenius": np.linalg.norm(tensor, ord="fro"),
            }
        )
    return pd.DataFrame(rows, index=data.table.index)


# ---------------------------------------------------------------- grids


@dataclass
class ObservableGrid:
    temperature: np.ndarray
    field: np.ndarray
    values: np.ndarray  # (n_e, n_t)
    points: np.ndarray  # mirrored condition coordinates

    @property
    def extent(self) -> Tuple[float, float, float, float]:
        return (float(self.temperature[0]), float(self.temperature[-1]),
                float(self.field[0]), float(self.field[-1]))


def _grid(series: PhaseDiagramData, settings: GridSettings):
    points, rows = condition_points(series, settings.mirror_field)
    t_min, t_max = resolve_limits(points[:, 0], settings.temperature_limits)
    e_min, e_max = resolve_limits(points[:, 1], settings.field_limits)
    temperature = np.linspace(t_min, t_max, settings.grid_size)
    field = np.linspace(e_min, e_max, settings.grid_size)
    return points, rows, temperature, field, np.meshgrid(temperature, field)


def observable_grid(
    series: PhaseDiagramData, values: np.ndarray, settings: GridSettings
) -> ObservableGrid:
    """Interpolate one series' condition values; smooth with a plain Gaussian filter."""
    points, rows, temperature, field, (t_grid, e_grid) = _grid(series, settings)
    mirrored = np.asarray(values, float)[rows]
    finite = np.isfinite(mirrored)  # missing values (e.g. excluded fits) are skipped
    grid = interpolate_values(points[finite], mirrored[finite], t_grid, e_grid,
                              settings.interpolation, settings.fill_outside_hull)
    if settings.smooth and settings.smooth_sigma > 0:
        grid = gaussian_filter(grid, sigma=settings.smooth_sigma, mode="nearest")
    return ObservableGrid(temperature, field, grid, points)


def _selected_observable_grid(points, rows, values, selected, temperature, field, settings):
    """Interpolate one selected condition population on precomputed axes."""
    selected = np.asarray(selected, bool)[rows]
    finite = selected & np.isfinite(values[rows])
    if finite.sum() < 3:
        return None
    t_grid, e_grid = np.meshgrid(temperature, field)
    try:
        result = interpolate_values(points[finite], values[rows][finite], t_grid, e_grid,
                                    settings.interpolation, settings.fill_outside_hull)
    except ValueError:
        return None
    if settings.smooth and settings.smooth_sigma > 0:
        result = gaussian_filter(result, sigma=settings.smooth_sigma, mode="nearest")
    return result


def topology_aware_observable_grid(
    series: PhaseDiagramData,
    values: np.ndarray,
    settings: GridSettings,
    topology,
    supercritical_pairs=(),
    supercritical_directions=(),
) -> ObservableGrid:
    """Interpolate an observable without smoothing across supported first-order lines.

    Below an evidence-supported endpoint, each member of the boundary pair is
    interpolated from its own dominant-phase conditions.  Above that endpoint
    the pair is interpolated as one population.  Thus a jump can remain a jump
    below ``E_c`` while the same quantity is continuous in the supercritical
    regime.  Other phases retain the ordinary interpolation.

    ``topology`` must be the trimmed boundary output, never a raw clustering
    contour.  If it contains no pair for this series this function is exactly
    equivalent to :func:`observable_grid`.
    """
    baseline = observable_grid(series, values, settings)
    if not series.has_phase_information:
        return baseline
    endpoints = supercritical_endpoints(
        topology, supercritical_pairs or None, supercritical_directions or None
    ) if supercritical_pairs else pd.DataFrame()
    direction = series.field_directions()[0]
    branch = series.branches()[0]
    endpoints = endpoints[(endpoints["field_direction"] == direction)
                          & (endpoints["branch"] == branch)]
    if endpoints.empty:
        return baseline
    points, rows, temperature, field, _ = _grid(series, settings)
    values = np.asarray(values, float)
    result = baseline.values.copy()
    condition_phase = dominant_phases(series)
    pmap = phase_map(series, settings)
    absolute_field = np.abs(field)[:, None]
    for endpoint in endpoints.itertuples(index=False):
        phases = (endpoint.phase_a, endpoint.phase_b)
        if any(phase not in pmap.grid.phases for phase in phases):
            continue
        indices = [pmap.grid.phases.index(phase) for phase in phases]
        low = absolute_field <= endpoint.critical_field
        high = absolute_field > endpoint.critical_field
        for phase, index in zip(phases, indices):
            branch_grid = _selected_observable_grid(
                points, rows, values, condition_phase == phase, temperature, field, settings
            )
            if branch_grid is not None:
                target = low & (pmap.dominant == index)
                result[target] = branch_grid[target]
        # Use only points known to be beyond the endpoint for the merged regime.
        merged = _selected_observable_grid(
            points, rows, values,
            np.isin(condition_phase, phases)
            & (np.abs(series.table["field"].to_numpy(float)) >= endpoint.critical_field),
            temperature, field, settings,
        )
        if merged is not None:
            target = high & ((pmap.dominant == indices[0]) | (pmap.dominant == indices[1]))
            result[target] = merged[target]
    return ObservableGrid(temperature, field, result, baseline.points)


def smooth_fields(fields: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian-smooth the last-axis fields inside ``valid`` without bleeding outside it."""
    weights = gaussian_filter(valid.astype(float), sigma=sigma, mode="nearest")
    smoothed = np.empty_like(fields)
    for index in range(fields.shape[-1]):
        values = np.where(valid, fields[..., index], 0.0)
        filtered = gaussian_filter(values, sigma=sigma, mode="nearest")
        smoothed[..., index] = np.divide(filtered, weights, out=np.full_like(filtered, np.nan),
                                         where=weights > 0)
    smoothed[~valid] = np.nan
    return smoothed


def family_distances(sorted_q: np.ndarray) -> np.ndarray:
    """Distances to [001], [011], [111] and to the M_A, M_B, M_C lines in q-space.

    ``sorted_q`` holds ``q_min ≤ q_mid ≤ q_max`` (squared direction cosines).
    M_A is the line ``(u, u, 1-2u)``, M_B ``(1-2v, v, v)``, M_C ``(0, w, 1-w)``.
    """
    references = np.array([[0.0, 0.0, 1.0], [0.0, 0.5, 0.5], [1 / 3, 1 / 3, 1 / 3]])
    high_symmetry = np.linalg.norm(sorted_q[..., None, :] - references, axis=-1)
    q_min, q_mid, q_max = np.moveaxis(sorted_q, -1, 0)
    ma = (q_mid - q_min) / np.sqrt(2.0)
    mb = (q_max - q_mid) / np.sqrt(2.0)
    mc = np.sqrt(1.5) * q_min
    return np.concatenate([high_symmetry, ma[..., None], mb[..., None], mc[..., None]], axis=-1)


@dataclass
class FamilyGrid:
    temperature: np.ndarray
    field: np.ndarray
    family: np.ndarray  # (n_e, n_t) index into ``families``
    intensity: np.ndarray  # (n_e, n_t) |<P>| on the grid (smoothed)
    valid: np.ndarray
    families: Tuple[str, ...]
    points: np.ndarray

    @property
    def extent(self) -> Tuple[float, float, float, float]:
        return (float(self.temperature[0]), float(self.temperature[-1]),
                float(self.field[0]), float(self.field[-1]))


def direction_family_grid(
    series: PhaseDiagramData,
    vectors: np.ndarray,
    settings: GridSettings,
    *,
    monoclinic: bool = False,
    high_symmetry_max_distance: float = 0.15,
) -> FamilyGrid:
    """Classify the interpolated vector field of one series into direction families.

    High-symmetry only: the family maximizing ``sort(|p̂|) · reference``.
    Monoclinic: the nearest family in sorted q-space, except that points
    within ``high_symmetry_max_distance`` of [001], [011] or [111] keep the
    high-symmetry family. Scores, distances and intensity are smoothed inside
    the valid region when ``settings.smooth`` (σ = ``settings.smooth_sigma``).
    """
    points, rows, temperature, field, (t_grid, e_grid) = _grid(series, settings)
    vectors = np.asarray(vectors, float)[rows]
    components = np.stack(
        [interpolate_values(points, vectors[:, i], t_grid, e_grid, settings.interpolation,
                            settings.fill_outside_hull) for i in range(3)],
        axis=-1,
    )
    intensity = np.linalg.norm(components, axis=-1)
    if not monoclinic:
        references = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
        references /= np.linalg.norm(references, axis=1)[:, None]
        direction = np.divide(np.abs(components), intensity[..., None],
                              out=np.zeros_like(components), where=intensity[..., None] > 0)
        scores = np.sort(direction, axis=-1) @ references.T
        valid = np.isfinite(components).all(axis=-1)
        if settings.smooth:
            scores = smooth_fields(scores, valid, settings.smooth_sigma)
            intensity = smooth_fields(intensity[..., None], valid, settings.smooth_sigma)[..., 0]
        family = np.argmax(scores, axis=-1)
        families = HIGH_SYMMETRY_FAMILIES
    else:
        valid = np.isfinite(components).all(axis=-1) & (intensity > 0)
        q = np.divide(components**2, intensity[..., None] ** 2,
                      out=np.full_like(components, np.nan), where=intensity[..., None] > 0)
        distances = family_distances(np.sort(q, axis=-1))
        if settings.smooth:
            distances = smooth_fields(distances, valid, settings.smooth_sigma)
            intensity = smooth_fields(intensity[..., None], valid, settings.smooth_sigma)[..., 0]
        safe = np.where(np.isfinite(distances), distances, np.inf)
        family = np.argmin(safe, axis=-1)
        near = np.min(safe[..., :3], axis=-1) <= high_symmetry_max_distance
        family[near] = np.argmin(safe[..., :3], axis=-1)[near]
        families = MONOCLINIC_FAMILIES
    return FamilyGrid(temperature, field, family, intensity, valid, families, points)


# ------------------------------------------------------------ helpers


def observable_rows(
    data: PhaseDiagramData,
    observables: List[str],
    components: Optional[List[str]] = None,
    field_aligned: bool = False,
) -> List[Tuple[str, str, np.ndarray]]:
    """Return ``(name, units, values)`` rows to map, one per scalar quantity.

    Multi-component observables give one row per (selected) component; with
    ``field_aligned`` a symmetric tensor gives the four field-aligned
    projections instead.
    """
    rows: List[Tuple[str, str, np.ndarray]] = []
    for observable in observables:
        units = data.units(f"obs_{observable}") or ""
        if field_aligned:
            projections = field_aligned_tensor(data, observable)
            for name in FIELD_ALIGNED:
                rows.append((f"{observable}_{name}", units, projections[name].to_numpy(float)))
            continue
        available = data.components(observable)
        if not available:
            rows.append((observable, units, data.observable(observable)))
            continue
        selected = components or available
        unknown = sorted(set(selected) - set(available))
        if unknown:
            raise KeyError(f"{observable!r} has no component(s) {unknown}; available: {available}")
        values = data.observable(observable)
        for component in selected:
            rows.append((f"{observable}_{component}", units, values[:, available.index(component)]))
    return rows


def dominant_phases(data: PhaseDiagramData) -> np.ndarray:
    """Dominant phase of each condition (requires phase information)."""
    return data.fractions().idxmax(axis=1).to_numpy()


def condition_table(data: PhaseDiagramData, rows) -> pd.DataFrame:
    """Condition keys plus the mapped values (written next to each figure)."""
    table = data.table[["temperature", "field", "field_direction", "branch"]].copy()
    for name, _units, values in rows:
        table[name] = values
    return table


def summary_ranges(rows) -> Dict[str, Tuple[float, float]]:
    return {name: (float(np.nanmin(v)), float(np.nanmax(v))) for name, _u, v in rows}
