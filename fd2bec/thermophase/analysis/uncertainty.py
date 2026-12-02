"""Phase-assignment uncertainty of each condition, and its smoothing.

From the phase fractions ``f_p`` of a condition (any method):

* ``uncertainty_with_unassigned = 1 - max_p f_p`` over physical phases, so an
  all-unassigned condition has uncertainty 1;
* ``uncertainty_without_unassigned = 1 - max_p f_p / Σ_p f_p`` over physical
  phases only (undefined, NaN, for an all-unassigned condition);
* ``unassigned_fraction``.

Note that ``1 - max f`` mixes genuine coexistence (near a first-order
boundary) with finite-sampling noise; it is an acquisition heuristic, not a
statistical error.
"""

from typing import Optional

import numpy as np
import pandas as pd

from .. import phases as phase_vocabulary
from ..dataset import KEY_COLUMNS, PhaseDiagramData

WITH = "uncertainty_with_unassigned"
WITHOUT = "uncertainty_without_unassigned"


def uncertainty_table(data: PhaseDiagramData) -> pd.DataFrame:
    """Condition keys plus the uncertainty columns."""
    fractions = data.fractions()
    physical = [p for p in fractions.columns if p != phase_vocabulary.UNASSIGNED]
    physical_values = fractions[physical].to_numpy(float)
    total = fractions.to_numpy(float).sum(axis=1)
    physical_total = physical_values.sum(axis=1)
    maximum = physical_values.max(axis=1)
    table = data.table[list(KEY_COLUMNS)].copy()
    table[WITH] = 1.0 - np.divide(maximum, total, out=np.full(len(table), np.nan), where=total > 0)
    table[WITHOUT] = 1.0 - np.divide(maximum, physical_total, out=np.full(len(table), np.nan),
                                     where=physical_total > 0)
    unassigned = (fractions[phase_vocabulary.UNASSIGNED].to_numpy(float)
                  if phase_vocabulary.UNASSIGNED in fractions else np.zeros(len(table)))
    table["unassigned_fraction"] = unassigned / np.where(total > 0, total, np.nan)
    return table


def smooth_condition_values(
    table: pd.DataFrame,
    column: str,
    temperature_width: float,
    field_width: float,
    output: Optional[str] = None,
) -> pd.DataFrame:
    """Gaussian-kernel average of one condition-level value within each field direction.

    Each condition receives ``Σ_j w_ij v_j / Σ_j w_ij`` with
    ``w_ij = exp(-½[(ΔT/σ_T)² + (ΔE/σ_E)²])`` over the finite values of its
    direction (and branch).
    """
    if temperature_width <= 0 or field_width <= 0:
        raise ValueError("Smoothing widths must be positive.")
    output = output or f"{column}_smoothed"
    result = table.copy()
    result[output] = np.nan
    for _, part in result.groupby(["field_direction", "branch"], sort=False):
        valid = part[np.isfinite(part[column].to_numpy(float))]
        if valid.empty:
            continue
        t = valid["temperature"].to_numpy(float)
        e = valid["field"].to_numpy(float)
        squared = (((t[:, None] - t[None, :]) / temperature_width) ** 2
                   + ((e[:, None] - e[None, :]) / field_width) ** 2)
        weights = np.exp(-0.5 * squared)
        result.loc[valid.index, output] = weights @ valid[column].to_numpy(float) / weights.sum(axis=1)
    return result
