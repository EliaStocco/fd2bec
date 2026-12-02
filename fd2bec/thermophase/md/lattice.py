"""Rotation- and permutation-invariant lattice descriptors from cell parameters.

All descriptors use the cell metric ``G = H Hᵀ`` (``G_ij = a_i · a_j``), so
they do not change under a rigid rotation of the cell or a relabelling of its
three lattice vectors.

``lattice_distortion`` is the norm of the isochoric Hencky strain relative to
an isotropic cell of the same volume: with ``λ_k`` the eigenvalues of
``G / det(G)^(1/3)``, it is ``|| ½ log λ ||``. It vanishes for any cubic cell.

Reference-dependent Hencky strains ``½ log(G_ref^(-1/2) G G_ref^(-1/2))`` measure
the strain relative to a chosen reference metric (e.g. the mean metric of the
highest-temperature, zero-field condition).
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

CELL_LENGTH_COLUMNS = ("a", "b", "c")
CELL_ANGLE_COLUMNS = ("alpha", "beta", "gamma")


def metric_from_cell(data: pd.DataFrame) -> np.ndarray:
    """Return metrics ``(n, 3, 3)`` from columns ``a, b, c`` (Å) and ``alpha, beta, gamma`` (°).

    ``alpha``, ``beta`` and ``gamma`` are the angles between b–c, a–c and a–b.
    """
    missing = sorted(set(CELL_LENGTH_COLUMNS + CELL_ANGLE_COLUMNS) - set(data.columns))
    if missing:
        raise KeyError(f"Missing cell columns required for the metric: {missing}")
    lengths = data.loc[:, list(CELL_LENGTH_COLUMNS)].to_numpy(float)
    angles = np.deg2rad(data.loc[:, list(CELL_ANGLE_COLUMNS)].to_numpy(float))
    metric = np.full((len(data), 3, 3), np.nan, dtype=float)
    metric[:, 0, 0] = lengths[:, 0] ** 2
    metric[:, 1, 1] = lengths[:, 1] ** 2
    metric[:, 2, 2] = lengths[:, 2] ** 2
    metric[:, 0, 1] = metric[:, 1, 0] = lengths[:, 0] * lengths[:, 1] * np.cos(angles[:, 2])
    metric[:, 0, 2] = metric[:, 2, 0] = lengths[:, 0] * lengths[:, 2] * np.cos(angles[:, 1])
    metric[:, 1, 2] = metric[:, 2, 1] = lengths[:, 1] * lengths[:, 2] * np.cos(angles[:, 0])
    return metric


def positive_definite_eigenvalues(matrices: np.ndarray, *, name: str) -> np.ndarray:
    """Return eigenvalues, rejecting non-finite or non-positive-definite matrices."""
    matrices = np.asarray(matrices, dtype=float)
    if matrices.shape[-2:] != (3, 3):
        raise ValueError(f"{name} must have trailing shape (3, 3).")
    if not np.isfinite(matrices).all():
        raise ValueError(f"{name} must contain only finite values.")
    eigenvalues = np.linalg.eigvalsh(matrices)
    if np.any(eigenvalues <= 0):
        raise ValueError(f"{name} must be positive definite.")
    return eigenvalues


def volume_normalized_metric(metric: np.ndarray) -> np.ndarray:
    """Remove the isotropic size from metrics while keeping their shape."""
    metric = np.asarray(metric, dtype=float)
    eigenvalues = positive_definite_eigenvalues(metric, name="Cell metric")
    determinant = np.prod(eigenvalues, axis=-1)
    reference_length = determinant ** (1.0 / 6.0)
    return metric / reference_length[..., None, None] ** 2


def isochoric_hencky_principal_strains(metric: np.ndarray) -> np.ndarray:
    """Sorted principal isochoric Hencky strains of each metric."""
    return 0.5 * np.log(np.linalg.eigvalsh(volume_normalized_metric(metric)))


def lattice_distortion(metric: np.ndarray) -> np.ndarray:
    """Scale-free Hencky distortion (zero for a cubic cell)."""
    return np.linalg.norm(isochoric_hencky_principal_strains(metric), axis=-1)


def lattice_anisotropy(lengths: np.ndarray) -> np.ndarray:
    """``max(a, b, c) / min(a, b, c) - 1`` for each cell."""
    lengths = np.asarray(lengths, dtype=float)
    if lengths.ndim != 2 or lengths.shape[1] != 3:
        raise ValueError("Expected a shape (n, 3) array of cell lengths.")
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("Cell lengths must be finite and strictly positive.")
    return lengths.max(axis=1) / lengths.min(axis=1) - 1.0


def inverse_square_root(matrix: np.ndarray) -> np.ndarray:
    """Symmetric inverse square root of one positive-definite 3×3 metric."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError("The reference metric must have shape (3, 3).")
    positive_definite_eigenvalues(matrix, name="Reference metric")
    values, vectors = np.linalg.eigh(matrix)
    return (vectors / np.sqrt(values)) @ vectors.T


def hencky_strain(metric: np.ndarray, reference_metric: np.ndarray) -> np.ndarray:
    """``½ log(G_ref^(-1/2) G G_ref^(-1/2))`` for each metric (shape ``(..., 3, 3)``)."""
    metric = np.asarray(metric, dtype=float)
    inverse_root = inverse_square_root(reference_metric)
    relative = np.einsum("ij,...jk,kl->...il", inverse_root, metric, inverse_root)
    values, vectors = np.linalg.eigh(relative)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Metrics relative to the reference must be positive definite.")
    return 0.5 * np.einsum("...ij,...j,...kj->...ik", vectors, np.log(values), vectors)


def hencky_invariants(strain: np.ndarray) -> Dict[str, np.ndarray]:
    """Principal, volumetric and deviatoric invariants of Hencky strain tensors."""
    strain = np.asarray(strain, dtype=float)
    if strain.shape[-2:] != (3, 3) or not np.isfinite(strain).all():
        raise ValueError("Hencky strain must be a finite array with trailing shape (3, 3).")
    principal = np.linalg.eigvalsh(strain)
    deviatoric = principal - principal.mean(axis=-1, keepdims=True)
    return {
        "hencky_principal_min": principal[..., 0],
        "hencky_principal_mid": principal[..., 1],
        "hencky_principal_max": principal[..., 2],
        "hencky_volume_strain": principal.sum(axis=-1) / np.sqrt(3.0),
        "hencky_deviatoric_norm": np.linalg.norm(deviatoric, axis=-1),
        "hencky_deviatoric_det": np.prod(deviatoric, axis=-1),
    }


def smooth_three_value_equality(
    values: np.ndarray, tolerance: float, *, relative: bool
) -> np.ndarray:
    """Smooth 0–2 score: ≈0, 1 and 2 for zero, one and three equal pairs of values.

    Each pair contributes a Gaussian similarity ``exp(-Δ²/2)`` with
    ``Δ = (v_i - v_j) / (tolerance · scale)``; ``scale`` is the mean absolute
    value when ``relative`` and 1 otherwise. Pairs combine as
    ``s₁ + s₂ + s₃ - s₁ s₂ s₃``.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("Expected an array with exactly three values per row.")
    if tolerance <= 0:
        raise ValueError("The equality tolerance must be positive.")
    scale = np.mean(np.abs(values), axis=1) if relative else np.ones(len(values))
    scale = np.where(scale > 0, scale, np.nan)
    first, second, third = (
        np.exp(-0.5 * ((values[:, i] - values[:, j]) / (tolerance * scale)) ** 2)
        for i, j in ((0, 1), (0, 2), (1, 2))
    )
    return first + second + third - first * second * third


def add_lattice_invariants(
    data: pd.DataFrame,
    *,
    reference_metric: Optional[np.ndarray] = None,
    length_relative_tolerance: float = 0.005,
    angle_cosine_tolerance: float = 0.005,
) -> pd.DataFrame:
    """Return a copy with ``lattice_anisotropy``, ``lattice_distortion``,
    ``equal_length_score`` and ``equal_angle_score``; with ``reference_metric``
    also the six ``hencky_*`` invariants."""
    result = data.copy()
    lengths = result.loc[:, list(CELL_LENGTH_COLUMNS)].to_numpy(float)
    angles = np.deg2rad(result.loc[:, list(CELL_ANGLE_COLUMNS)].to_numpy(float))
    metric = metric_from_cell(result)
    result["lattice_anisotropy"] = lattice_anisotropy(lengths)
    result["lattice_distortion"] = lattice_distortion(metric)
    result["equal_length_score"] = smooth_three_value_equality(
        lengths, length_relative_tolerance, relative=True
    )
    result["equal_angle_score"] = smooth_three_value_equality(
        np.cos(angles), angle_cosine_tolerance, relative=False
    )
    if reference_metric is not None:
        for name, values in hencky_invariants(hencky_strain(metric, reference_metric)).items():
            result[name] = values
    return result
