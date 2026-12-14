"""Observable branches conditioned on snapshot-level structural populations."""

import numpy as np
import pandas as pd

from .. import dataset as ds
from .discontinuity import JumpSettings, _local_plane


def condition_phase_means(conditions, values, phase):
    """Mean a scalar observable separately for every phase at each condition."""
    values = np.asarray(values, dtype=float)
    phase = np.asarray(phase, dtype=object)
    if len(values) != len(conditions) or len(phase) != len(conditions):
        raise ValueError("conditions, values and phase must have the same length.")
    table = conditions[list(ds.KEY_COLUMNS)].copy()
    table["phase"] = phase
    table["value"] = values
    return table.groupby(list(ds.KEY_COLUMNS) + ["phase"], as_index=False, sort=True).agg(
        n_snapshots=("value", "size"), value=("value", "mean"), value_std=("value", "std")
    )


def phase_conditioned_jumps(means, boundaries, observable, settings=JumpSettings(), minimum_snapshots=5):
    """Compare local phase-conditioned observable branches across a boundary.

    Unlike a dominant-label analysis, a mixed condition contributes to each
    branch for which it contains snapshots.  This is essential near a first
    order line, where using only the total condition mean artificially blends
    the two populations.
    """
    required = set(ds.KEY_COLUMNS) | {"phase", "n_snapshots", "value"}
    missing = required - set(means)
    if missing:
        raise KeyError("Phase-conditioned means are missing: " + ", ".join(sorted(missing)))
    if minimum_snapshots < 1:
        raise ValueError("minimum_snapshots must be positive.")
    rows = []
    for segment in boundaries.segments():
        direction = segment["field_direction"].iloc[0]
        branch = segment["branch"].iloc[0]
        phase_a, phase_b = segment["phase_a"].iloc[0], segment["phase_b"].iloc[0]
        selected = means[(means["field_direction"] == direction) & (means["branch"] == branch)]
        sides = []
        for phase in (phase_a, phase_b):
            side = selected[(selected["phase"] == phase) & (selected["n_snapshots"] >= minimum_snapshots)]
            sides.append(side)
        if any(side.empty for side in sides):
            continue
        for vertex in segment.itertuples(index=False):
            fit = []
            for side in sides:
                fit.append(_local_plane(
                    side["temperature"].to_numpy(float), side["field"].to_numpy(float),
                    side["value"].to_numpy(float), vertex.temperature, vertex.field, settings,
                ))
            value_a, stderr_a, effective_a, count_a = fit[0]
            value_b, stderr_b, effective_b, count_b = fit[1]
            jump = value_b - value_a
            stderr = np.hypot(stderr_a, stderr_b)
            rows.append({
                "segment": int(vertex.segment), "vertex": int(vertex.vertex),
                "temperature": float(vertex.temperature), "field": float(vertex.field),
                "field_direction": direction, "branch": branch, "phase_a": phase_a,
                "phase_b": phase_b, "observable": observable, "value_a": value_a,
                "value_b": value_b, "jump": jump, "jump_stderr": stderr,
                "z_score": abs(jump) / stderr if stderr > 0 else np.nan,
                "n_effective_a": effective_a, "n_effective_b": effective_b,
                "n_points_a": count_a, "n_points_b": count_b,
            })
    return pd.DataFrame(rows)
