"""Active learning: propose new conditions where the phase assignment is uncertain.

Method-agnostic port of the original ``propose_uncertain_conditions.py``:

1. Per field direction, smooth the condition uncertainty with a Gaussian
   kernel (widths in K and MV/m).
2. Evaluate smoothed (and raw) uncertainty on a regular candidate grid by
   linear interpolation over a masked triangulation of the conditions.
3. Score candidates by ``uncertainty × (1 + w · min(d / d₀, 1))``, where d is
   the distance to the nearest existing condition in units of the grid steps.
4. Keep candidates with uncertainty ≥ ``min_uncertainty`` and d ≥
   ``min_distance_to_existing``; pick them round-robin over directions in
   order of score, with a global minimum separation between proposals.
5. If a direction gets fewer than ``n_points``, fill it from a relaxed pass.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from matplotlib.tri import LinearTriInterpolator
from scipy.spatial import cKDTree

from ..dataset import PhaseDiagramData
from .grids import masked_triangulation
from .uncertainty import WITH, WITHOUT, smooth_condition_values, uncertainty_table

PROPOSAL_COLUMNS = (
    "field_direction", "branch", "temperature", "field", "uncertainty", "raw_uncertainty",
    "distance_to_existing_grid_steps", "acquisition_score", "selection_tier",
)


@dataclass(frozen=True)
class ProposalSettings:
    """Defaults: the original script's defaults (the original runs override several)."""

    n_points: int = 40
    include_unassigned_as_uncertainty: bool = False
    temperature_range: Tuple[float, float, float] = (65.0, 305.0, 1.0)  # min, max, step (K)
    field_range: Tuple[float, float, float] = (0.0, 20.0, 1.0)  # min, max, step (MV/m)
    directions: Optional[Tuple[str, ...]] = None  # None: every direction of the data
    min_distance_to_existing: float = 1.0  # grid steps
    smooth_temperature: float = 10.0  # K
    smooth_field: float = 2.0  # MV/m
    novelty_weight: float = 0.25
    novelty_distance_scale: float = 5.0  # grid steps
    min_uncertainty: float = 0.10
    min_proposal_separation: float = 2.0  # grid steps
    max_triangle_edge: float = 0.25
    #: Limits used to scale the triangulation (the displayed plot limits).
    temperature_limits: Optional[Tuple[float, float]] = None
    field_limits: Optional[Tuple[float, float]] = None
    relaxed_min_uncertainty: float = 0.0
    relaxed_min_distance_to_existing: float = 0.01
    relaxed_min_proposal_separation: float = 0.01

    def validate(self) -> None:
        if self.n_points <= 0:
            raise ValueError("n_points must be positive.")
        if self.temperature_range[2] <= 0 or self.field_range[2] <= 0:
            raise ValueError("Grid spacings must be positive.")
        if not 0.0 <= self.min_uncertainty <= 1.0:
            raise ValueError("min_uncertainty must lie between zero and one.")
        if self.smooth_temperature <= 0 or self.smooth_field <= 0:
            raise ValueError("Smoothing widths must be positive.")
        if self.min_distance_to_existing < 0:
            raise ValueError("min_distance_to_existing must be non-negative.")

    @property
    def column(self) -> str:
        return WITH if self.include_unassigned_as_uncertainty else WITHOUT


def grid_values(start: float, stop: float, step: float) -> np.ndarray:
    values = np.arange(start, stop + 0.5 * step, step, dtype=float)
    if not len(values):
        raise ValueError("The requested candidate grid is empty.")
    return values


def _scaled(temperature, field, settings: ProposalSettings) -> np.ndarray:
    return np.column_stack([np.asarray(temperature, float) / settings.temperature_range[2],
                            np.asarray(field, float) / settings.field_range[2]])


def smoothed_uncertainty(data: PhaseDiagramData, settings: ProposalSettings) -> pd.DataFrame:
    table = uncertainty_table(data)
    for column in (WITH, WITHOUT):
        table = smooth_condition_values(table, column, settings.smooth_temperature,
                                        settings.smooth_field)
    return table


def _limits(values: np.ndarray, limits):
    low = float(np.min(values)) if limits is None or limits[0] is None else float(limits[0])
    high = float(np.max(values)) if limits is None or limits[1] is None else float(limits[1])
    return low, high


def candidate_grid(part: pd.DataFrame, settings: ProposalSettings) -> pd.DataFrame:
    """Smoothed and raw uncertainty on the candidate grid points inside the triangulation."""
    column = settings.column
    smoothed = f"{column}_smoothed"
    valid = part[np.isfinite(part[smoothed].to_numpy(float))]
    columns = ["field_direction", "branch", "temperature", "field", "uncertainty",
               "raw_uncertainty"]
    if valid.empty:
        return pd.DataFrame(columns=columns)
    # Canonical (field, temperature) order: Delaunay ties on rectangular grids
    # are resolved by input order.
    valid = valid.iloc[np.lexsort((valid["temperature"].to_numpy(float),
                                   valid["field"].to_numpy(float)))]
    t = valid["temperature"].to_numpy(float)
    e = valid["field"].to_numpy(float)
    triangulation = masked_triangulation(t, e, _limits(t, settings.temperature_limits),
                                         _limits(e, settings.field_limits),
                                         settings.max_triangle_edge)
    if triangulation is None or not (~triangulation.mask).any():
        return pd.DataFrame(columns=columns)
    temperatures, fields = np.meshgrid(grid_values(*settings.temperature_range),
                                       grid_values(*settings.field_range))
    temperature, field = temperatures.ravel(), fields.ravel()
    uncertainty = np.asarray(LinearTriInterpolator(triangulation, valid[smoothed].to_numpy(float))(
        temperature, field).filled(np.nan), float)
    raw = np.asarray(LinearTriInterpolator(triangulation, valid[column].to_numpy(float))(
        temperature, field).filled(np.nan), float)
    keep = np.isfinite(uncertainty)
    return pd.DataFrame({
        "field_direction": str(part["field_direction"].iloc[0]),
        "branch": str(part["branch"].iloc[0]),
        "temperature": temperature[keep],
        "field": field[keep],
        "uncertainty": uncertainty[keep],
        "raw_uncertainty": raw[keep],
    })


def candidate_rows(grid: pd.DataFrame, part: pd.DataFrame, settings: ProposalSettings,
                   min_uncertainty: float, min_distance: float, tier: str) -> pd.DataFrame:
    """Keep novel, sufficiently uncertain candidates and score them."""
    if grid.empty:
        return grid.assign(distance_to_existing_grid_steps=pd.Series(dtype=float),
                           acquisition_score=pd.Series(dtype=float),
                           selection_tier=pd.Series(dtype=str))
    # Distances to every existing condition (also all-unassigned ones).
    tree = cKDTree(_scaled(part["temperature"], part["field"], settings))
    distance, _ = tree.query(_scaled(grid["temperature"], grid["field"], settings))
    novelty = np.clip(distance / settings.novelty_distance_scale, 0.0, 1.0)
    score = grid["uncertainty"].to_numpy(float) * (1.0 + settings.novelty_weight * novelty)
    keep = (grid["uncertainty"].to_numpy(float) >= min_uncertainty) & (distance >= min_distance)
    result = grid.loc[keep].copy()
    result["distance_to_existing_grid_steps"] = distance[keep]
    result["acquisition_score"] = score[keep]
    result["selection_tier"] = tier
    return result


def select_diverse(candidates: pd.DataFrame, directions: Sequence[str], settings: ProposalSettings,
                   minimum_separation: float, seed: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Round-robin over directions in score order, with a global minimum separation."""
    ranked, positions = {}, {}
    chosen = {d: [] for d in directions}
    for d in directions:
        ranked[d] = candidates.loc[candidates["field_direction"].astype(str) == d].sort_values(
            ["acquisition_score", "uncertainty", "distance_to_existing_grid_steps"],
            ascending=[False, False, False], kind="stable")
        positions[d] = 0
    taken: List[np.ndarray] = []
    if seed is not None:
        for d in directions:
            seeded = seed.loc[seed["field_direction"].astype(str) == d]
            chosen[d].extend(row for _, row in seeded.iterrows())
            taken.extend(_scaled(seeded["temperature"], seeded["field"], settings))
    progress = True
    while progress:
        progress = False
        for d in directions:
            if len(chosen[d]) >= settings.n_points:
                continue
            rows = ranked[d]
            while positions[d] < len(rows):
                row = rows.iloc[positions[d]]
                positions[d] += 1
                point = _scaled([row.temperature], [row.field], settings)[0]
                if taken and np.linalg.norm(np.asarray(taken) - point, axis=1).min() < minimum_separation:
                    continue
                chosen[d].append(row)
                taken.append(point)
                progress = True
                break
    selected = [row for d in directions for row in chosen[d]]
    return pd.DataFrame(selected, columns=candidates.columns)


@dataclass
class ProposalResult:
    proposals: pd.DataFrame
    candidates: pd.DataFrame  # the full candidate grid (all directions)
    conditions: pd.DataFrame  # uncertainty table with smoothed columns
    shortfalls: List[str]


def propose(data: PhaseDiagramData, settings: ProposalSettings, branch: str = "equilibrium") -> ProposalResult:
    settings.validate()
    conditions = smoothed_uncertainty(data, settings)
    conditions = conditions[conditions["branch"] == branch]
    directions = list(settings.directions or data.field_directions())
    missing = sorted(set(directions) - set(conditions["field_direction"]))
    if missing:
        raise ValueError(f"Requested field directions are absent from the data: {missing}")
    parts = {d: conditions[conditions["field_direction"] == d] for d in directions}
    grid = pd.concat([candidate_grid(parts[d], settings) for d in directions], ignore_index=True)

    def rows(min_uncertainty, min_distance, tier):
        return pd.concat(
            [candidate_rows(grid[grid["field_direction"] == d], parts[d], settings,
                            min_uncertainty, min_distance, tier) for d in directions],
            ignore_index=True)

    strict = rows(settings.min_uncertainty, settings.min_distance_to_existing, "strict")
    if strict.empty:
        raise ValueError("No candidate grid points lie inside the sampled uncertainty triangulations.")
    proposals = select_diverse(strict, directions, settings, settings.min_proposal_separation)
    if any((proposals["field_direction"] == d).sum() < settings.n_points for d in directions):
        relaxed = rows(settings.relaxed_min_uncertainty, settings.relaxed_min_distance_to_existing,
                       "relaxed")
        proposals = select_diverse(relaxed, directions, settings,
                                   settings.relaxed_min_proposal_separation, seed=proposals)
    if proposals.empty:
        raise ValueError("No proposals remain after excluding existing conditions.")
    shortfalls = [f"direction {d}: requested {settings.n_points}, selected "
                  f"{int((proposals['field_direction'] == d).sum())}"
                  for d in directions if (proposals["field_direction"] == d).sum() < settings.n_points]
    return ProposalResult(proposals[list(PROPOSAL_COLUMNS)].reset_index(drop=True), grid,
                          conditions, shortfalls)
