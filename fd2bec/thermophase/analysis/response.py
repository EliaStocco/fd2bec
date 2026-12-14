"""Field-derivative response functions from condition-level observables.

Method-agnostic: only ``<P>`` (any vector observable in e/Å²) or a strain
tensor observable and the field direction of each condition are used.

Each quantity is interpolated on a T–E grid *without* mirroring, Gaussian
smoothed with widths in physical units (K and MV/m) and differentiated with
respect to the field at fixed temperature. All of this is a faithful port of
the original response scripts.

Differential susceptibility (from ``<P>`` aligned so that ``P·n ≥ 0``)::

    χ_∥ = max(∂P_∥/∂E, 0) / ε₀,   |χ_⊥| = |∂P_⊥/∂E| / ε₀,   shown as 1 + χ_∥/3

Piezoelectric strain response: ``∂ε/∂E`` in pm/V, for the six strain
components, for four field-aligned strain invariants, or reconstructed as
``d_iJ`` from directional responses ``q_J(n) = n_i d_iJ``.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from ..dataset import FIELD_VECTOR_COLUMNS, PhaseDiagramData
from .grids import GridSettings, condition_points, interpolate_values, resolve_limits
from .phase_map import phase_map
from .topology import supercritical_endpoints

ELEMENTARY_CHARGE = 1.602176634e-19
ANGSTROM_SQUARED = 1e-20
VACUUM_PERMITTIVITY = 8.8541878128e-12
#: d(dimensionless)/d(MV/m) → pm/V
PER_MV_PER_M_TO_PM_PER_V = 1e6
STRAIN_INDEX = {"11": (0, 0), "22": (1, 1), "33": (2, 2), "23": (1, 2), "13": (0, 2), "12": (0, 1)}
FIELD_ALIGNED_STRAINS = (
    "strain_parallel",
    "strain_transverse_mean",
    "strain_parallel_transverse_shear",
    "strain_transverse_deviatoric",
)


@dataclass(frozen=True)
class ResponseSettings:
    grid_size: int = 300
    temperature_sigma: float = 10.0  # K
    field_sigma: float = 2.5  # MV/m
    temperature_limits: Optional[Tuple[Optional[float], Optional[float]]] = None
    field_limits: Optional[Tuple[Optional[float], Optional[float]]] = None


@dataclass
class ResponseGrid:
    temperature: np.ndarray
    field: np.ndarray
    values: np.ndarray  # (n_e, n_t)
    #: Integer interpolation regime.  A derivative is masked at a regime seam.
    regime: Optional[np.ndarray] = None

    @property
    def extent(self):
        return (float(self.temperature[0]), float(self.temperature[-1]),
                float(self.field[0]), float(self.field[-1]))

    def sample(self, temperature: np.ndarray, field: np.ndarray) -> np.ndarray:
        """Linear interpolation of the grid at condition coordinates."""
        t_grid, e_grid = np.meshgrid(self.temperature, self.field)
        points = np.column_stack([t_grid.ravel(), e_grid.ravel()])
        return griddata(points, self.values.ravel(), np.column_stack([temperature, field]),
                        method="linear")


def response_axes(data: PhaseDiagramData, settings: ResponseSettings):
    """Common grid axes (limits from the whole dataset, so directions share a grid)."""
    t_min, t_max = resolve_limits(data.table["temperature"].to_numpy(float),
                                  settings.temperature_limits)
    e_min, e_max = resolve_limits(data.table["field"].to_numpy(float), settings.field_limits)
    return (np.linspace(t_min, t_max, settings.grid_size),
            np.linspace(e_min, e_max, settings.grid_size))


def smoothed_grid(series: PhaseDiagramData, values: np.ndarray, settings: ResponseSettings,
                  axes=None) -> ResponseGrid:
    """Interpolate (no mirroring, nearest outside the hull) and smooth in physical units."""
    temperature, field = axes if axes is not None else response_axes(series, settings)
    t_grid, e_grid = np.meshgrid(temperature, field)
    points, rows = condition_points(series, mirror_field=False)
    grid = interpolate_values(points, np.asarray(values, float)[rows], t_grid, e_grid,
                              "linear", True)
    sigma = (settings.field_sigma / (field[1] - field[0]),
             settings.temperature_sigma / (temperature[1] - temperature[0]))
    return ResponseGrid(temperature, field, gaussian_filter(grid, sigma=sigma, mode="nearest"))


def _response_population_grid(points, rows, values, selected, temperature, field, settings):
    selected = np.asarray(selected, bool)[rows]
    values = np.asarray(values, float)
    usable = selected & np.isfinite(values[rows])
    if usable.sum() < 3:
        return None
    t_grid, e_grid = np.meshgrid(temperature, field)
    try:
        grid = interpolate_values(points[usable], values[rows][usable], t_grid, e_grid,
                                  "linear", True)
    except ValueError:
        return None
    sigma = (settings.field_sigma / (field[1] - field[0]),
             settings.temperature_sigma / (temperature[1] - temperature[0]))
    return gaussian_filter(grid, sigma=sigma, mode="nearest")


def topology_smoothed_grid(
    series, values, settings, topology, axes=None, supercritical_pairs=(),
    supercritical_directions=(),
) -> ResponseGrid:
    """Response interpolation with separate first-order branches and a merged regime.

    Its grid values follow the same rule as topology-aware observable maps.  A
    ``regime`` array is attached so :func:`field_derivative` never evaluates a
    finite difference across a discontinuity.
    """
    baseline = smoothed_grid(series, values, settings, axes)
    if topology is None or not series.has_phase_information:
        return baseline
    endpoints = supercritical_endpoints(
        topology, supercritical_pairs or None, supercritical_directions or None
    ) if supercritical_pairs else pd.DataFrame()
    direction, branch = series.field_directions()[0], series.branches()[0]
    endpoints = endpoints[(endpoints["field_direction"] == direction)
                          & (endpoints["branch"] == branch)]
    if endpoints.empty:
        return baseline
    temperature, field = baseline.temperature, baseline.field
    phase_settings = GridSettings(
        grid_size=len(temperature), mirror_field=False, smooth=False,
        temperature_limits=(float(temperature[0]), float(temperature[-1])),
        field_limits=(float(field[0]), float(field[-1])),
    )
    pmap = phase_map(series, phase_settings)
    points, rows = condition_points(series, mirror_field=False)
    values = np.asarray(values, float)
    phases_at_conditions = series.fractions().idxmax(axis=1).to_numpy()
    result = baseline.values.copy()
    regime = np.zeros_like(result, dtype=int)
    absolute_field = np.abs(field)[:, None]
    for pair_number, endpoint in enumerate(endpoints.itertuples(index=False), start=1):
        pair = (endpoint.phase_a, endpoint.phase_b)
        if any(phase not in pmap.grid.phases for phase in pair):
            continue
        indices = [pmap.grid.phases.index(phase) for phase in pair]
        low = absolute_field <= endpoint.critical_field
        high = absolute_field > endpoint.critical_field
        for phase, index, code in zip(pair, indices, (2 * pair_number - 1, 2 * pair_number)):
            branch_grid = _response_population_grid(
                points, rows, values, phases_at_conditions == phase, temperature, field, settings
            )
            if branch_grid is not None:
                target = low & (pmap.dominant == index)
                result[target] = branch_grid[target]
                regime[target] = code
        merged = _response_population_grid(
            points, rows, values,
            np.isin(phases_at_conditions, pair)
            & (np.abs(series.table["field"].to_numpy(float)) >= endpoint.critical_field),
            temperature, field, settings,
        )
        if merged is not None:
            target = high & ((pmap.dominant == indices[0]) | (pmap.dominant == indices[1]))
            result[target] = merged[target]
            regime[target] = 1000 + pair_number
    return ResponseGrid(temperature, field, result, regime)


def field_derivative(grid: ResponseGrid) -> np.ndarray:
    """∂/∂E at fixed temperature (field on axis 0)."""
    derivative = np.gradient(grid.values, grid.field, axis=0)
    if grid.regime is not None:
        seam = grid.regime[1:] != grid.regime[:-1]
        invalid = np.zeros_like(derivative, dtype=bool)
        invalid[:-1] |= seam
        invalid[1:] |= seam
        derivative[invalid] = np.nan
    return derivative


def _series_axis(series: PhaseDiagramData) -> np.ndarray:
    vectors = np.unique(series.table[list(FIELD_VECTOR_COLUMNS)].to_numpy(float), axis=0)
    if len(vectors) != 1:
        raise ValueError("A response series must have a single field direction.")
    return vectors[0]


def perpendicular_axes(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Two reproducible unit vectors perpendicular to ``axis`` (original convention)."""
    trial = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(axis, trial)) > 0.9:
        trial = np.array([0.0, 1.0, 0.0])
    first = trial - np.dot(trial, axis) * axis
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    return first, second / np.linalg.norm(second)


def align_with_field(vectors: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Flip sign-reversed domains so that ``P·n ≥ 0``."""
    signs = np.where(vectors @ axis < 0.0, -1.0, 1.0)
    return vectors * signs[:, None]


def differential_susceptibility(
    series: PhaseDiagramData, polarization: np.ndarray, settings: ResponseSettings, axes=None,
    topology=None, supercritical_pairs=(), supercritical_directions=(),
) -> Dict[str, ResponseGrid]:
    """``1 + χ_∥/3`` and ``|χ_⊥|`` of one series from ``<P>`` in e/Å²."""
    axis = _series_axis(series)
    first, second = perpendicular_axes(axis)
    aligned = align_with_field(np.asarray(polarization, float), axis)
    grids = {name: topology_smoothed_grid(
        series, aligned @ vector, settings, topology, axes, supercritical_pairs,
        supercritical_directions
    )
             for name, vector in (("parallel", axis), ("first", first), ("second", second))}
    conversion = (ELEMENTARY_CHARGE / ANGSTROM_SQUARED / 1e6) / VACUUM_PERMITTIVITY
    chi_parallel = np.maximum(field_derivative(grids["parallel"]), 0.0) * conversion
    chi_perpendicular = np.hypot(field_derivative(grids["first"]),
                                 field_derivative(grids["second"])) * conversion
    template = grids["parallel"]
    return {
        "epsilon_trace_over_3": ResponseGrid(template.temperature, template.field,
                                             1.0 + chi_parallel / 3.0, template.regime),
        "chi_perpendicular": ResponseGrid(template.temperature, template.field, chi_perpendicular,
                                            template.regime),
    }


def widom_ridge(grid: ResponseGrid, margin: float = 5.0, sigma: float = 2.0):
    """Temperature of maximum response at each field (a Widom-line analogue).

    Points within ``margin`` K of the temperature edges are dropped; the ridge
    temperature is smoothed along the field with ``sigma`` (in field steps).
    Returns ``(temperature, field)`` or ``None``. Not a thermodynamic boundary.
    """
    maximum = np.argmax(grid.values, axis=1)
    step = max(np.diff(grid.temperature).mean(), np.finfo(float).eps)
    edge = max(1, int(np.ceil(margin / step)))
    valid = (maximum >= edge) & (maximum < len(grid.temperature) - edge)
    if valid.sum() < 2:
        return None
    temperature = grid.temperature[maximum[valid]]
    if sigma > 0:
        temperature = gaussian_filter1d(temperature, sigma, mode="nearest")
    return temperature, grid.field[valid]


def strain_tensors(data: PhaseDiagramData, observable: str = "strain") -> np.ndarray:
    components = data.components(observable)
    values = data.observable(observable)
    tensors = np.zeros((len(values), 3, 3))
    for index, component in enumerate(components):
        i, j = STRAIN_INDEX[component]
        tensors[:, i, j] = tensors[:, j, i] = values[:, index]
    return tensors


def field_aligned_strain(data: PhaseDiagramData, observable: str = "strain") -> pd.DataFrame:
    """Rotation-invariant strain measures adapted to the field direction n.

    With ``P = 1 - n nᵀ``: ``ε_∥ = n·ε·n``, ``ε_⊥ = Tr(Pε)/2``,
    ``γ_∥⊥ = 2‖Pεn‖`` and ``γ_⊥dev = √2 ‖PεP - ε_⊥P‖_F``; both shears are
    invariant under rotations about n.
    """
    tensors = strain_tensors(data, observable)
    axes = data.table[list(FIELD_VECTOR_COLUMNS)].to_numpy(float)
    rows = []
    for tensor, axis in zip(tensors, axes):
        projector = np.eye(3) - np.outer(axis, axis)
        parallel = axis @ tensor @ axis
        transverse_mean = (np.trace(tensor) - parallel) / 2.0
        deviator = projector @ tensor @ projector - transverse_mean * projector
        rows.append({
            "strain_parallel": parallel,
            "strain_transverse_mean": transverse_mean,
            "strain_parallel_transverse_shear": 2.0 * np.linalg.norm(projector @ tensor @ axis),
            "strain_transverse_deviatoric": np.sqrt(2.0) * np.linalg.norm(deviator),
        })
    return pd.DataFrame(rows, index=data.table.index)


def strain_response(series: PhaseDiagramData, values: np.ndarray, settings: ResponseSettings,
                    axes=None, topology=None, supercritical_pairs=(),
                    supercritical_directions=()) -> ResponseGrid:
    """``∂(strain)/∂E`` in pm/V of one series."""
    grid = topology_smoothed_grid(
        series, values, settings, topology, axes, supercritical_pairs, supercritical_directions
    )
    return ResponseGrid(grid.temperature, grid.field,
                        field_derivative(grid) * PER_MV_PER_M_TO_PM_PER_V, grid.regime)


def piezoelectric_components(
    data: PhaseDiagramData, settings: ResponseSettings, observable: str = "strain",
    branch: str = "equilibrium", topology=None, supercritical_pairs=(),
    supercritical_directions=(),
) -> Dict[str, Dict[str, ResponseGrid]]:
    """Reconstruct ``d_iJ`` (pm/V; J in Voigt order, engineering shears).

    Solves ``q_J(n) = n_i d_iJ`` at every grid point from the directional
    responses of all field directions (least squares if more than three);
    assumes a response linear in the field direction at fixed T and |E|.
    Returns ``{J: {i: grid}}`` with ``i`` in ``"1", "2", "3"``.
    """
    axes = response_axes(data, settings)
    directions = data.field_directions()
    vectors = np.array([_series_axis(data.select(field_direction=d, branch=branch))
                        for d in directions])
    if len(directions) < 3 or np.linalg.matrix_rank(vectors) < 3:
        raise ValueError("Reconstructing d_iJ needs three linearly independent field directions.")
    components = data.components(observable)
    values = data.observable(observable)
    result: Dict[str, Dict[str, ResponseGrid]] = {}
    for index, component in enumerate(components):
        responses = []
        for direction in directions:
            series = data.select(field_direction=direction, branch=branch)
            mask = ((data.table["field_direction"] == direction)
                    & (data.table["branch"] == branch)).to_numpy()
            responses.append(strain_response(
                series, values[mask, index], settings, axes, topology, supercritical_pairs,
                supercritical_directions
            ).values)
        stacked = np.stack(responses)
        if component in ("23", "13", "12"):
            stacked = stacked * 2.0  # tensor → engineering (Voigt) shear strain
        solved, *_ = np.linalg.lstsq(vectors, stacked.reshape(len(directions), -1), rcond=None)
        solved = solved.reshape((3,) + stacked.shape[1:])
        result[component] = {str(i + 1): ResponseGrid(axes[0], axes[1], solved[i])
                             for i in range(3)}
    return result


def condition_samples(series: PhaseDiagramData, grids: Dict[str, ResponseGrid]) -> pd.DataFrame:
    """Sample named grids at the series' conditions (written next to figures)."""
    table = series.table[["temperature", "field", "field_direction", "branch"]].copy()
    for name, grid in grids.items():
        table[name] = grid.sample(table["temperature"].to_numpy(float),
                                  table["field"].to_numpy(float))
    return table
