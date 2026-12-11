"""Quantify observable jumps across cluster-derived candidate boundaries.

Cluster fractions propose a boundary; this module tests it with an observable
instead of assuming that every equal-fraction contour is a phase transition.
At every boundary vertex, local weighted planes are fitted independently to
high-purity conditions dominated by the two adjacent phases.  Their intercept
difference is the estimated jump.

The returned standard error is a local regression estimate only.  Production
MD analysis should replace it with a block-bootstrap uncertainty once
decorrelated snapshot blocks are available.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from ..dataset import BoundaryData, PhaseDiagramData


@dataclass(frozen=True)
class JumpSettings:
    """Local neighbourhood and purity requirements for jump estimates."""

    temperature_width: float = 20.0
    field_width: float = 2.0
    minimum_purity: float = 0.8
    minimum_points: int = 4
    minimum_weight: float = 1e-3

    def __post_init__(self):
        if self.temperature_width <= 0 or self.field_width <= 0:
            raise ValueError("Local widths must be positive.")
        if not 0 <= self.minimum_purity <= 1:
            raise ValueError("minimum_purity must be between zero and one.")
        if self.minimum_points < 4:
            raise ValueError("minimum_points must be at least four for a planar local fit.")


def _local_plane(
    temperature: np.ndarray,
    field: np.ndarray,
    values: np.ndarray,
    center_temperature: float,
    center_field: float,
    settings: JumpSettings,
):
    """Return intercept, its regression error and effective local sample size."""
    scaled_temperature = (temperature - center_temperature) / settings.temperature_width
    scaled_field = (field - center_field) / settings.field_width
    weight = np.exp(-0.5 * (scaled_temperature ** 2 + scaled_field ** 2))
    keep = np.isfinite(values) & (weight >= settings.minimum_weight)
    if int(keep.sum()) < settings.minimum_points:
        return np.nan, np.nan, np.nan, 0
    design = np.column_stack([
        np.ones(int(keep.sum())), scaled_temperature[keep], scaled_field[keep]
    ])
    root_weight = np.sqrt(weight[keep])
    fitted, _residuals, rank, _singular = np.linalg.lstsq(
        design * root_weight[:, None], values[keep] * root_weight, rcond=None
    )
    if rank < design.shape[1]:
        return np.nan, np.nan, np.nan, int(keep.sum())
    residual = values[keep] - design @ fitted
    effective = float(weight[keep].sum() ** 2 / np.square(weight[keep]).sum())
    degrees = max(effective - design.shape[1], 1.0)
    variance = float((weight[keep] * residual ** 2).sum() / degrees)
    covariance = variance * np.linalg.pinv((design * weight[keep, None]).T @ design)
    return float(fitted[0]), float(np.sqrt(max(covariance[0, 0], 0.0))), effective, int(keep.sum())


def boundary_jumps(
    data: PhaseDiagramData,
    boundaries: BoundaryData,
    values: Sequence[float],
    observable: str,
    settings: JumpSettings = JumpSettings(),
) -> pd.DataFrame:
    """Estimate the two-sided jump in a scalar observable at each boundary vertex.

    ``values`` must contain one scalar per condition in ``data``.  Each side
    is fitted only with conditions whose dominant phase matches ``phase_a`` or
    ``phase_b`` and whose dominant fraction is at least ``minimum_purity``.
    The reported jump is ``phase_b - phase_a``.

    A missing estimate means that one side lacks enough nearby high-purity
    conditions; it is deliberately not replaced by an extrapolated value.
    """
    if not data.has_phase_information:
        raise ValueError("Boundary jumps need phase information in the condition dataset.")
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) != len(data.table):
        raise ValueError("values must be one finite-or-NaN scalar per condition.")
    fractions = data.fractions()
    dominant = fractions.idxmax(axis=1).to_numpy()
    purity = fractions.max(axis=1).to_numpy(float)
    rows = []
    for segment in boundaries.segments():
        direction = segment["field_direction"].iloc[0]
        branch = segment["branch"].iloc[0]
        phase_a = segment["phase_a"].iloc[0]
        phase_b = segment["phase_b"].iloc[0]
        condition = ((data.table["field_direction"] == direction)
                     & (data.table["branch"] == branch)).to_numpy()
        if not condition.any() or phase_a not in fractions or phase_b not in fractions:
            continue
        temperature = data.table["temperature"].to_numpy(float)
        field = data.table["field"].to_numpy(float)
        base = condition & (purity >= settings.minimum_purity) & np.isfinite(values)
        side_a = base & (dominant == phase_a)
        side_b = base & (dominant == phase_b)
        if not side_a.any() or not side_b.any():
            continue
        for vertex in segment.itertuples(index=False):
            value_a, stderr_a, effective_a, count_a = _local_plane(
                temperature[side_a], field[side_a], values[side_a], vertex.temperature,
                vertex.field, settings,
            )
            value_b, stderr_b, effective_b, count_b = _local_plane(
                temperature[side_b], field[side_b], values[side_b], vertex.temperature,
                vertex.field, settings,
            )
            jump = value_b - value_a
            stderr = np.hypot(stderr_a, stderr_b)
            rows.append({
                "segment": int(vertex.segment), "vertex": int(vertex.vertex),
                "temperature": float(vertex.temperature), "field": float(vertex.field),
                "field_direction": direction, "branch": branch,
                "phase_a": phase_a, "phase_b": phase_b, "observable": observable,
                "value_a": value_a, "value_b": value_b, "jump": jump,
                "jump_stderr": stderr, "z_score": abs(jump) / stderr if stderr > 0 else np.nan,
                "n_effective_a": effective_a, "n_effective_b": effective_b,
                "n_points_a": count_a, "n_points_b": count_b,
            })
    columns = [
        "segment", "vertex", "temperature", "field", "field_direction", "branch",
        "phase_a", "phase_b", "observable", "value_a", "value_b", "jump",
        "jump_stderr", "z_score", "n_effective_a", "n_effective_b", "n_points_a",
        "n_points_b",
    ]
    return pd.DataFrame(rows, columns=columns)


def significant_jump_fraction(estimates: pd.DataFrame, z_threshold: float = 1.96) -> pd.DataFrame:
    """Summarize the fraction of vertices with a nonzero local jump per segment."""
    if z_threshold <= 0:
        raise ValueError("z_threshold must be positive.")
    required = {"segment", "jump", "z_score"}
    missing = required - set(estimates)
    if missing:
        raise KeyError(f"Jump estimates are missing columns: {sorted(missing)}")
    usable = estimates[np.isfinite(estimates["jump"]) & np.isfinite(estimates["z_score"])].copy()
    if usable.empty:
        return pd.DataFrame(columns=["segment", "n_vertices", "significant_fraction", "median_jump"])
    usable["significant"] = usable["z_score"] >= z_threshold
    return usable.groupby("segment", as_index=False).agg(
        n_vertices=("jump", "size"),
        significant_fraction=("significant", "mean"),
        median_jump=("jump", "median"),
    )


def bootstrap_boundary_jumps(
    data: PhaseDiagramData,
    boundaries: BoundaryData,
    replicas: pd.DataFrame,
    value_column: str,
    observable: str,
    settings: JumpSettings = JumpSettings(),
) -> pd.DataFrame:
    """Re-evaluate boundary jumps for paired block-bootstrap condition means.

    ``replicas`` is the output of :func:`block_bootstrap.bootstrap_blocks`.
    Each replica resamples time-contiguous observable means and phase fractions
    together.  The phase-domain geometry is held fixed here: this quantifies
    whether the observable discontinuity persists, not the uncertainty in the
    clustering model or in the extracted boundary position.
    """
    keys = ["temperature", "field", "field_direction", "branch"]
    required = set(keys) | {"bootstrap", value_column}
    missing = required - set(replicas)
    if missing:
        raise KeyError("Bootstrap replicas are missing: " + ", ".join(sorted(missing)))
    condition_index = pd.MultiIndex.from_frame(data.table[keys])
    results = []
    for bootstrap, part in replicas.groupby("bootstrap", sort=True):
        series = part.set_index(keys)[value_column]
        values = series.reindex(condition_index).to_numpy(float)
        if not np.isfinite(values).any():
            raise ValueError("A bootstrap replica contains no finite condition values.")
        estimate = boundary_jumps(data, boundaries, values, observable, settings)
        estimate["bootstrap"] = bootstrap
        results.append(estimate)
    if not results:
        raise ValueError("No bootstrap replicas were supplied.")
    return pd.concat(results, ignore_index=True)


def summarize_bootstrap_jumps(estimates: pd.DataFrame, confidence: float = 0.95) -> pd.DataFrame:
    """Summarize bootstrap jump replicates at every boundary vertex."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one.")
    required = {"segment", "vertex", "bootstrap", "jump"}
    missing = required - set(estimates)
    if missing:
        raise KeyError("Bootstrap jump estimates are missing: " + ", ".join(sorted(missing)))
    level = (1.0 - confidence) / 2.0
    group = ["segment", "vertex", "temperature", "field", "field_direction", "branch",
             "phase_a", "phase_b", "observable"]
    rows = []
    for key, part in estimates.groupby(group, sort=False):
        jump = part["jump"].to_numpy(float)
        finite = jump[np.isfinite(jump)]
        row = dict(zip(group, key))
        row["n_bootstrap"] = len(finite)
        if len(finite):
            row.update({
                "jump_median": float(np.median(finite)),
                "jump_lower": float(np.quantile(finite, level)),
                "jump_upper": float(np.quantile(finite, 1.0 - level)),
                "probability_positive": float(np.mean(finite > 0)),
                "interval_excludes_zero": bool(
                    np.quantile(finite, level) > 0 or np.quantile(finite, 1.0 - level) < 0
                ),
            })
        else:
            row.update({
                "jump_median": np.nan, "jump_lower": np.nan, "jump_upper": np.nan,
                "probability_positive": np.nan, "interval_excludes_zero": False,
            })
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_jump_intervals(
    data: PhaseDiagramData,
    boundaries: BoundaryData,
    replicas: pd.DataFrame,
    value_column: str,
    observable: str,
    settings: JumpSettings = JumpSettings(),
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Return bootstrap intervals without retaining repeated boundary metadata.

    This is the memory-efficient form for production trajectories.  It stores
    just one jump number per boundary vertex and replica, rather than a full
    copy of the vertex metadata for every replicate.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one.")
    keys = ["temperature", "field", "field_direction", "branch"]
    required = set(keys) | {"bootstrap", value_column}
    missing = required - set(replicas)
    if missing:
        raise KeyError("Bootstrap replicas are missing: " + ", ".join(sorted(missing)))
    condition_index = pd.MultiIndex.from_frame(data.table[keys])
    reference = None
    jumps = []
    for _bootstrap, part in replicas.groupby("bootstrap", sort=True):
        values = part.set_index(keys)[value_column].reindex(condition_index).to_numpy(float)
        if not np.isfinite(values).any():
            raise ValueError("A bootstrap replica contains no finite condition values.")
        estimate = boundary_jumps(data, boundaries, values, observable, settings)
        columns = [
            "segment", "vertex", "temperature", "field", "field_direction", "branch",
            "phase_a", "phase_b", "observable",
        ]
        if reference is None:
            reference = estimate[columns].copy()
        elif not reference.equals(estimate[columns]):
            raise ValueError("Boundary vertex order changed between bootstrap replicas.")
        jumps.append(estimate["jump"].to_numpy(float))
    if reference is None:
        raise ValueError("No bootstrap replicas were supplied.")
    values = np.asarray(jumps, dtype=float)
    lower, upper = (1.0 - confidence) / 2.0, (1.0 + confidence) / 2.0
    rows = []
    for index, row in reference.iterrows():
        finite = values[:, index][np.isfinite(values[:, index])]
        result = row.to_dict()
        result["n_bootstrap"] = len(finite)
        if len(finite):
            low, high = np.quantile(finite, [lower, upper])
            result.update({
                "jump_median": float(np.median(finite)), "jump_lower": float(low),
                "jump_upper": float(high), "probability_positive": float(np.mean(finite > 0)),
                "interval_excludes_zero": bool(low > 0 or high < 0),
            })
        else:
            result.update({
                "jump_median": np.nan, "jump_lower": np.nan, "jump_upper": np.nan,
                "probability_positive": np.nan, "interval_excludes_zero": False,
            })
        rows.append(result)
    return pd.DataFrame(rows)
