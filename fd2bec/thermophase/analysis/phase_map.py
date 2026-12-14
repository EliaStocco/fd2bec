"""Dominant-phase maps and condition-level phase summaries."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..dataset import KEY_COLUMNS, PhaseDiagramData
from .grids import GridSettings, PhaseGrid, interpolate_fractions


@dataclass
class PhaseMap:
    """Dominant phase and its fraction on the grid of one series."""

    grid: PhaseGrid
    dominant: np.ndarray  # (n_e, n_t) index into grid.phases
    confidence: np.ndarray  # (n_e, n_t) dominant fraction, NaN where invalid


def phase_map(data: PhaseDiagramData, settings: GridSettings = GridSettings()) -> PhaseMap:
    """Interpolate one field direction and branch and take the dominant phase.

    As in the original filled phase map, a mirrored grid with symmetric field
    limits is averaged with its reflection before normalization.
    """
    from .boundaries import uses_free_energies

    if uses_free_energies(data):
        from .free_energy import free_energy_phase_grid

        grid = free_energy_phase_grid(data, settings)  # lowest interpolated free energy
    else:
        grid = interpolate_fractions(data, settings, symmetrize_mirror=True)
    dominant, confidence = grid.dominant()
    return PhaseMap(grid, dominant, confidence)


def condition_summary(data: PhaseDiagramData) -> pd.DataFrame:
    """Return one row per condition: fractions, dominant phase and its fraction."""
    fractions = data.fractions()
    columns = [c for c in KEY_COLUMNS if c in data.table]
    summary = data.table[columns].copy()
    if "n_samples" in data.table:
        summary["n_samples"] = data.table["n_samples"]
    for phase in fractions.columns:
        summary[f"fraction_{phase}"] = fractions[phase].to_numpy(float)
    summary["dominant_phase"] = fractions.idxmax(axis=1).to_numpy()
    summary["dominant_fraction"] = fractions.max(axis=1).to_numpy(float)
    return summary


def grid_table(pmap: PhaseMap, **labels) -> pd.DataFrame:
    """Return the interpolated map as a long table (one row per grid point).

    Extra keyword arguments (e.g. ``field_direction="001"``) become constant columns.
    """
    grid = pmap.grid
    temperature, field = np.meshgrid(grid.temperature, grid.field)
    table = pd.DataFrame(
        {"temperature": temperature.ravel(), "field": field.ravel(), "valid": grid.valid.ravel()}
    )
    for index, phase in enumerate(grid.phases):
        table[f"fraction_{phase}"] = grid.fractions[..., index].ravel()
    names = np.array(grid.phases, dtype=object)
    table["dominant_phase"] = np.where(grid.valid.ravel(), names[pmap.dominant.ravel()], "")
    table["dominant_fraction"] = pmap.confidence.ravel()
    for name, value in labels.items():
        table.insert(0, name, value)
    return table
