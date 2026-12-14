"""Label-based phase boundaries extracted from interpolated phase fractions.

For every pair of phases ``(a, b)`` the boundary is the zero contour of
``f_a - f_b`` on the smoothed grid of :mod:`.grids`, kept only where ``a`` and
``b`` are the two dominant phases::

    min(f_a, f_b) - max(other fractions) >= -dominance_tolerance

With ``dominance_tolerance = 0`` the boundaries are exactly the edges of the
dominant-phase (argmax) map. This is a faithful port of the original
workflow, with one correction: each disconnected piece of a contour is kept
as its own polyline (the original joined pieces of the same phase pair with
spurious straight segments when Matplotlib returned them as one path).

The result is a :class:`~fd2bec.thermophase.dataset.BoundaryData` of type
``label_based``; drawing is left to :mod:`fd2bec.thermophase.plotting`.
"""

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional

import contourpy
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from .. import dataset as ds
from .grids import GridSettings, PhaseGrid, interpolate_fractions


@dataclass(frozen=True)
class BoundarySettings:
    """Settings of label-based boundary extraction (on top of :class:`GridSettings`)."""

    dominance_tolerance: float = 0.0
    #: Drop polylines with fewer vertices than this.
    min_vertices: int = 2


def contour_lines(grid: PhaseGrid, values: np.ndarray, level: float = 0.0) -> List[np.ndarray]:
    """Return the separate ``(n, 2)`` polylines (temperature, field) of one contour level.

    Uses contourpy with Matplotlib's default algorithm (``mpl2014``, corner
    masking on), so results match ``Axes.contour``; invalid cells are masked.
    """
    generator = contourpy.contour_generator(
        x=grid.temperature,
        y=grid.field,
        z=np.ma.masked_invalid(values),
        name="mpl2014",
        corner_mask=True,
        line_type=contourpy.LineType.SeparateCode,
    )
    points, _codes = generator.lines(level)
    # One array per disconnected line; closed loops repeat their first point.
    return [np.asarray(line, dtype=float) for line in points]


def pair_boundaries(
    grid: PhaseGrid, settings: BoundarySettings = BoundarySettings()
) -> List[Dict[str, object]]:
    """Return boundary polylines between every pair of phases of one grid."""
    fractions = grid.fractions
    found: List[Dict[str, object]] = []
    for first, second in combinations(range(len(grid.phases)), 2):
        a = fractions[..., first]
        b = fractions[..., second]
        others = [k for k in range(len(grid.phases)) if k not in (first, second)]
        other_max = np.max(fractions[..., others], axis=-1) if others else np.zeros_like(a)
        dominance = np.minimum(a, b) - other_max
        dominance_at = RegularGridInterpolator(
            (grid.field, grid.temperature),
            dominance,
            bounds_error=False,
            fill_value=-np.inf,
        )
        for line in contour_lines(grid, a - b):
            if len(line) < 2:
                continue
            keep = dominance_at(line[:, [1, 0]]) >= -settings.dominance_tolerance
            # Split the polyline into runs of kept vertices.
            edges = np.flatnonzero(np.diff(np.r_[False, keep, False]))
            for start, end in zip(edges[::2], edges[1::2]):
                piece = line[start:end]
                if len(piece) >= max(2, settings.min_vertices):
                    found.append(
                        {"phase_a": grid.phases[first], "phase_b": grid.phases[second],
                         "vertices": piece}
                    )
    return found


def uses_free_energies(data: ds.PhaseDiagramData) -> bool:
    """Whether phase maps and boundaries should come from free energies."""
    return data.has_free_energies and not data.has_fractions


def extract_boundaries(
    data: ds.PhaseDiagramData,
    grid_settings: GridSettings = GridSettings(),
    settings: BoundarySettings = BoundarySettings(),
    *,
    source_path: Optional[ds.PathLike] = None,
    kind: str = "auto",
    metastability: bool = False,
) -> ds.BoundaryData:
    """Extract boundaries for every field direction and branch of ``data``.

    ``kind``: ``"label"`` (from phase fractions), ``"free-energy"`` (crossings
    of per-phase free energies, see :mod:`.free_energy`) or ``"auto"``:
    free-energy crossings when the dataset has free energies and no
    fractions, label-based boundaries otherwise. ``metastability`` adds the
    limits where phases stop existing (free-energy data only).
    """
    if kind not in ("auto", "label", "free-energy"):
        raise ValueError("kind must be 'auto', 'label' or 'free-energy'.")
    if kind == "free-energy" or (kind == "auto" and uses_free_energies(data)):
        from .free_energy import free_energy_boundaries

        return free_energy_boundaries(data, grid_settings, tolerance=settings.dominance_tolerance,
                                      metastability=metastability, source_path=source_path)
    rows: List[dict] = []
    segment = 0
    for direction in data.field_directions():
        for branch in data.branches():
            series = data.select(field_direction=direction, branch=branch)
            if series.table.empty:
                continue
            grid = interpolate_fractions(series, grid_settings)
            for boundary in pair_boundaries(grid, settings):
                for vertex, (temperature, field) in enumerate(boundary["vertices"]):
                    rows.append(
                        {
                            "segment": segment,
                            "vertex": vertex,
                            "temperature": float(temperature),
                            "field": float(field),
                            "field_direction": direction,
                            "branch": branch,
                            "phase_a": boundary["phase_a"],
                            "phase_b": boundary["phase_b"],
                            "boundary_type": "label_based",
                        }
                    )
                segment += 1
    table = pd.DataFrame(rows, columns=list(ds.BOUNDARY_COLUMNS))
    return ds.create_boundaries(
        table,
        source=ds.source_record(data, source_path),
        settings={
            "grid": grid_settings.to_dict(),
            "boundaries": {
                "dominance_tolerance": settings.dominance_tolerance,
                "min_vertices": settings.min_vertices,
            },
            "note": "field is signed: negative values come from mirroring E -> -E",
        },
    )
