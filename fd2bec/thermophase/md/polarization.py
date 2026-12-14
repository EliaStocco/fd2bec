"""Polarization from cell dipoles, and permutation-invariant direction descriptors."""

from typing import Dict, Sequence

import numpy as np
import pandas as pd

WITHOUT_OXN_COLUMNS = ("dipole_without_oxn_x", "dipole_without_oxn_y", "dipole_without_oxn_z")
WITH_OXN_COLUMNS = ("dipole_with_oxn_x", "dipole_with_oxn_y", "dipole_with_oxn_z")


def polarization(data: pd.DataFrame, dipole_columns: Sequence[str]) -> np.ndarray:
    """Return ``P = dipole / cell_volume`` with shape ``(n, 3)``.

    With dipoles in e·Å and volumes in Å³, P is in e/Å². A zero volume gives
    non-finite values, which callers drop.
    """
    if len(dipole_columns) != 3:
        raise ValueError("Provide exactly three dipole-component column names.")
    dipole = data.loc[:, list(dipole_columns)].to_numpy(float)
    volume = data["cell_volume"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return dipole / volume[:, None]


def direction_invariants(components: np.ndarray) -> Dict[str, np.ndarray]:
    """Sorted squared direction cosines of P, plus an M_A/M_B coordinate.

    With ``q_min ≤ q_mid ≤ q_max`` the sorted values of ``P_i² / |P|²``:
    tetragonal (P ∥ <001>) has ``q_max = 1``, orthorhombic (<011>) ``½`` and
    rhombohedral (<111>) ``⅓``. M_A ([uuv], u < v) has ``q_min = q_mid < q_max``
    and M_B (u > v) ``q_min < q_mid = q_max``; ``polarization_ma_mb_coordinate
    = (q_max - q_mid) - (q_mid - q_min)`` is positive on the ideal M_A branch
    and negative on M_B. Rows with P = 0 or non-finite P give NaN.
    """
    components = np.asarray(components, dtype=float)
    if components.ndim != 2 or components.shape[1] != 3:
        raise ValueError("Expected a shape (n, 3) array of polarization components.")
    norm_squared = np.sum(components**2, axis=1)
    valid = np.isfinite(components).all(axis=1) & (norm_squared > 0)
    q = np.full_like(components, np.nan)
    q[valid] = np.sort(components[valid] ** 2 / norm_squared[valid, None], axis=1)
    lower_gap = q[:, 1] - q[:, 0]
    upper_gap = q[:, 2] - q[:, 1]
    return {
        "polarization_direction_min": q[:, 0],
        "polarization_direction_mid": q[:, 1],
        "polarization_direction_max": q[:, 2],
        "polarization_direction_lower_gap": lower_gap,
        "polarization_direction_upper_gap": upper_gap,
        "polarization_ma_mb_coordinate": upper_gap - lower_gap,
    }
