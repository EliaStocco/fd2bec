"""Per-snapshot features (collective variables) for clustering and diagnostics.

:func:`derive_features` reproduces the feature derivation of the original
``train_hdbscan.py``; it adds every feature the original workflow could
select, so any of them can be used for clustering.
"""

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .lattice import add_lattice_invariants, metric_from_cell
from .polarization import WITH_OXN_COLUMNS, WITHOUT_OXN_COLUMNS, direction_invariants, polarization


def hencky_reference_metric(
    snapshots: pd.DataFrame,
    temperature: Optional[float] = None,
    field_intensity: Optional[float] = None,
) -> np.ndarray:
    """Mean metric of the reference condition (default: hottest T at the smallest |field|).

    ``field_intensity`` is in the snapshot table's own units, as in the original.
    """
    t = pd.to_numeric(snapshots["temperature"], errors="coerce").to_numpy(float)
    e = pd.to_numeric(snapshots["field_intensity"], errors="coerce").to_numpy(float)
    t_ref = np.nanmax(t) if temperature is None else temperature
    e_ref = np.nanmin(np.abs(e)) if field_intensity is None else abs(field_intensity)
    mask = np.isclose(t, t_ref) & np.isclose(np.abs(e), e_ref)
    if not mask.any():
        raise ValueError("No rows match the requested Hencky reference condition.")
    return metric_from_cell(snapshots.loc[mask]).mean(axis=0)


def derive_features(
    snapshots: pd.DataFrame,
    dipole_columns: Sequence[str] = WITHOUT_OXN_COLUMNS,
    *,
    hencky: bool = False,
    hencky_reference: Tuple[Optional[float], Optional[float]] = (None, None),
) -> pd.DataFrame:
    """Return a copy of ``snapshots`` with every derived feature added.

    ``dipole_columns`` select the dipole convention used for ``polarization*``
    and the direction invariants. ``polarization_without_oxn_2`` and
    ``polarization_with_oxn_2`` are always added when their columns exist.
    With ``hencky=True`` the reference-dependent ``hencky_*`` invariants are
    added, relative to the condition ``hencky_reference = (T, field_intensity)``.
    """
    result = snapshots.copy()
    components = polarization(result, dipole_columns)  # e/Å²
    result["polarization"] = np.linalg.norm(components, axis=1)
    result["polarization_2"] = np.sum(components**2, axis=1)  # e²/Å⁴
    result["polarization_3"] = np.sum(np.abs(components) ** 3, axis=1)
    # Original features.py definition (a scaled quartic minus the quadratic).
    result["polarization_4"] = 1e9 * np.sum(components**4, axis=1) - result["polarization_2"]
    for name, columns in (
        ("polarization_without_oxn_2", WITHOUT_OXN_COLUMNS),
        ("polarization_with_oxn_2", WITH_OXN_COLUMNS),
    ):
        if set(columns).issubset(result.columns):
            result[name] = np.sum(polarization(result, columns) ** 2, axis=1)

    reference = (
        hencky_reference_metric(snapshots, *hencky_reference) if hencky else None
    )
    result = add_lattice_invariants(result, reference_metric=reference)
    # Direction cosines are scale-free; using the dipoles themselves (as the
    # original did) keeps the clustering inputs bit-identical.
    dipoles = result.loc[:, list(dipole_columns)].to_numpy(float)
    for name, values in direction_invariants(dipoles).items():
        result[name] = values
    return result


def needs_hencky(features: Sequence[str]) -> bool:
    """Whether any requested feature is a reference-dependent Hencky invariant."""
    return any(feature.startswith("hencky_") for feature in features)
