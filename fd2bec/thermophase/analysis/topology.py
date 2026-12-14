"""Convert discontinuity evidence into a conservative boundary topology.

Clustering supplies candidate structural boundaries.  This module retains only
the contiguous portions supported by a bootstrap-resolved observable jump;
unsupported sampled portions are reported as crossover/merged-region
candidates, rather than being silently drawn as first-order phase lines.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import dataset as ds


@dataclass(frozen=True)
class TopologySettings:
    """Evidence thresholds for a discontinuity-supported boundary."""

    minimum_bootstrap: int = 20
    minimum_vertices: int = 5

    def __post_init__(self):
        if self.minimum_bootstrap < 1:
            raise ValueError("minimum_bootstrap must be positive.")
        if self.minimum_vertices < 2:
            raise ValueError("minimum_vertices must be at least two.")


def _boolean(values: pd.Series) -> np.ndarray:
    """Read a CSV boolean column without treating nonempty text as true."""
    if values.dtype == bool:
        return values.to_numpy(bool)
    normalized = values.astype(str).str.lower().str.strip()
    return normalized.isin(("true", "1", "yes")).to_numpy(bool)


def _runs(mask: np.ndarray):
    """Yield half-open contiguous true runs in a one-dimensional mask."""
    start = None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        if start is not None and (not value or index == len(mask) - 1):
            stop = index if not value else index + 1
            yield start, stop
            start = None


def classify_boundary_support(
    boundaries: ds.BoundaryData,
    intervals: pd.DataFrame,
    settings: TopologySettings = TopologySettings(),
):
    """Trim candidate polylines to bootstrap-supported first-order pieces.

    Returns ``(supported_boundaries, evidence)``.  ``evidence`` has one row
    per original boundary vertex and a ``boundary_status`` of
    ``first_order``, ``crossover_candidate`` or ``insufficient_evidence``.
    A short isolated significant run is conservatively classified as a
    crossover candidate until more neighbouring conditions are sampled.
    """
    required = {"segment", "vertex", "n_bootstrap", "interval_excludes_zero"}
    missing = required - set(intervals)
    if missing:
        raise KeyError("Interval table is missing: " + ", ".join(sorted(missing)))
    key = ["segment", "vertex"]
    if intervals.duplicated(key).any():
        raise ValueError("Interval table must contain at most one row per boundary vertex.")
    columns = key + ["n_bootstrap", "interval_excludes_zero"]
    evidence = boundaries.table.merge(intervals[columns], on=key, how="left", validate="one_to_one")
    count = pd.to_numeric(evidence["n_bootstrap"], errors="coerce").fillna(0).to_numpy(float)
    sampled = count >= settings.minimum_bootstrap
    supported = sampled & _boolean(evidence["interval_excludes_zero"])
    keep = np.zeros(len(evidence), dtype=bool)
    for _segment, part in evidence.groupby("segment", sort=False):
        indices = part.sort_values("vertex").index.to_numpy()
        local = supported[indices]
        for start, stop in _runs(local):
            if stop - start >= settings.minimum_vertices:
                keep[indices[start:stop]] = True
    evidence["boundary_status"] = np.where(
        keep, "first_order", np.where(sampled, "crossover_candidate", "insufficient_evidence")
    )
    output = []
    segment_id = 0
    for _segment, part in evidence.groupby("segment", sort=True):
        part = part.sort_values("vertex")
        local = part["boundary_status"].eq("first_order").to_numpy()
        for start, stop in _runs(local):
            run = part.iloc[start:stop].copy()
            run["segment"] = segment_id
            run["vertex"] = np.arange(len(run))
            output.append(run[list(ds.BOUNDARY_COLUMNS)])
            segment_id += 1
    table = pd.concat(output, ignore_index=True) if output else pd.DataFrame(columns=ds.BOUNDARY_COLUMNS)
    source = dict(boundaries.meta.get("source", {}))
    source["topology_evidence"] = "bootstrap discontinuity intervals"
    supported_boundaries = ds.create_boundaries(
        table,
        source=source,
        settings={
            "minimum_bootstrap": settings.minimum_bootstrap,
            "minimum_vertices": settings.minimum_vertices,
            "rule": "contiguous bootstrap-supported observable jumps",
        },
    )
    return supported_boundaries, evidence


def supercritical_endpoints(
    boundaries: ds.BoundaryData, phase_pairs=None, field_directions=None
) -> pd.DataFrame:
    """Return the field endpoint of every evidence-supported phase boundary.

    The input must be the *trimmed* output of :func:`classify_boundary_support`,
    not an unvalidated cluster contour.  ``phase_pairs`` and
    ``field_directions`` make the physical supercritical interpretation
    explicit.  A finite line ending in a sampled window is not automatically a
    critical line; callers should select only the pair/direction whose
    field-compatible symmetry and thermodynamics justify this interpretation.

    This deliberately does not try to infer an endpoint from an unsupported
    contour.  It is therefore conservative: a pair is merged only after a
    discontinuity analysis has retained a finite boundary segment for it.
    """
    columns = ["field_direction", "branch", "phase_a", "phase_b", "critical_field"]
    if boundaries.table.empty:
        return pd.DataFrame(columns=columns)
    table = boundaries.table.copy()
    # A/B is an unordered pair for the purpose of a shared supercritical colour.
    pairs = np.sort(table[["phase_a", "phase_b"]].to_numpy(str), axis=1)
    table["_phase_a"] = pairs[:, 0]
    table["_phase_b"] = pairs[:, 1]
    if phase_pairs is not None:
        allowed = {tuple(sorted(map(str, pair))) for pair in phase_pairs}
        table = table[[tuple(pair) in allowed for pair in
                       table[["_phase_a", "_phase_b"]].to_numpy(str)]]
    if field_directions is not None:
        table = table[table["field_direction"].isin([str(d) for d in field_directions])]
    if table.empty:
        return pd.DataFrame(columns=columns)
    result = (table.groupby(["field_direction", "branch", "_phase_a", "_phase_b"], sort=True)["field"]
              .apply(lambda field: float(np.max(np.abs(field.to_numpy(float)))))
              .reset_index(name="critical_field")
              .rename(columns={"_phase_a": "phase_a", "_phase_b": "phase_b"}))
    return result[columns]
