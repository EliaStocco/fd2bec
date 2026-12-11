"""Finite-field critical-point estimators from phase-diagram observables.

The estimator is intentionally operational: it selects the largest sampled
longitudinal dielectric response at a nonzero, interior field and reports the
field-aligned polarization at that same thermodynamic condition.  It does not
claim a singularity in a finite simulation cell.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..dataset import PhaseDiagramData


@dataclass(frozen=True)
class CriticalPointEstimate:
    """One sampled finite-field dielectric maximum and its polarization."""

    temperature: float
    field: float
    polarization: float
    dielectric: float
    direction: str
    branch: str
    condition_index: int


def _field_axis(series: PhaseDiagramData) -> np.ndarray:
    columns = ("field_vector_x", "field_vector_y", "field_vector_z")
    vectors = np.unique(series.table[list(columns)].to_numpy(float), axis=0)
    if len(vectors) != 1:
        raise ValueError("A critical-point estimate needs one field direction.")
    return vectors[0]


def _symmetric_tensors(values: np.ndarray, components) -> np.ndarray:
    """Return symmetric 3x3 tensors from xx, yy, zz, xy, xz, yz components."""
    required = ("xx", "yy", "zz", "xy", "xz", "yz")
    if tuple(components) != required:
        raise ValueError("The dielectric observable must use components xx, yy, zz, xy, xz, yz.")
    tensors = np.zeros((len(values), 3, 3), dtype=float)
    tensors[:, 0, 0], tensors[:, 1, 1], tensors[:, 2, 2] = values[:, :3].T
    tensors[:, 0, 1] = tensors[:, 1, 0] = values[:, 3]
    tensors[:, 0, 2] = tensors[:, 2, 0] = values[:, 4]
    tensors[:, 1, 2] = tensors[:, 2, 1] = values[:, 5]
    return tensors


def longitudinal_dielectric(series: PhaseDiagramData, observable: str) -> np.ndarray:
    """Return ``n . epsilon . n`` for the field axis ``n`` of one series."""
    tensors = _symmetric_tensors(series.observable(observable), series.components(observable))
    axis = _field_axis(series)
    return np.einsum("i,nij,j->n", axis, tensors, axis)


def field_aligned_polarization(series: PhaseDiagramData, observable: str) -> np.ndarray:
    """Return the nonnegative longitudinal mean polarization of one series."""
    axis = _field_axis(series)
    return np.abs(series.observable(observable) @ axis)


def finite_field_dielectric_maximum(
    data: PhaseDiagramData,
    polarization: str = "polarization_with_oxn",
    dielectric: str = "dielectric_with_oxn",
    field_direction: str = "001",
    branch: str = "equilibrium",
    field_range: Optional[Tuple[float, float]] = None,
    temperature_range: Optional[Tuple[float, float]] = None,
) -> CriticalPointEstimate:
    """Estimate ``(T_c, E_c, P_c)`` from a sampled finite-field dielectric peak.

    The zero-field transition is excluded automatically.  The selected point
    must also be interior to the requested temperature and field ranges, so an
    edge maximum is rejected instead of being silently reported as a critical
    point.  Ranges are inclusive for the search but their endpoints cannot be
    selected.
    """
    series = data.select(field_direction=field_direction, branch=branch)
    table = series.table
    if table.empty:
        raise ValueError("No conditions match the requested field direction and branch.")
    field = table["field"].to_numpy(float)
    temperature = table["temperature"].to_numpy(float)
    lower_field, upper_field = field_range or (0.0, float(np.nanmax(field)))
    lower_temperature, upper_temperature = temperature_range or (
        float(np.nanmin(temperature)), float(np.nanmax(temperature))
    )
    finite_field = (field > max(0.0, lower_field)) & (field < upper_field)
    interior_temperature = (temperature > lower_temperature) & (temperature < upper_temperature)
    eligible = finite_field & interior_temperature
    if not eligible.any():
        raise ValueError("No nonzero interior conditions remain in the requested ranges.")
    epsilon = longitudinal_dielectric(series, dielectric)
    polarization_values = field_aligned_polarization(series, polarization)
    score = np.where(eligible & np.isfinite(epsilon), epsilon, -np.inf)
    index = int(np.argmax(score))
    if not np.isfinite(score[index]):
        raise ValueError("No finite dielectric response remains in the requested ranges.")
    return CriticalPointEstimate(
        temperature=float(temperature[index]), field=float(field[index]),
        polarization=float(polarization_values[index]), dielectric=float(epsilon[index]),
        direction=str(field_direction), branch=str(branch), condition_index=int(table.index[index]),
    )
