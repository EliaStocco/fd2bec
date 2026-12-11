"""Condition-level observables averaged over MD snapshots.

Every observable is computed from **all** snapshots of a condition (unlike
phase fractions, which come from the clustered snapshots). The result is an
observables-only phase-diagram dataset; merge it with a dataset carrying phase
information (e.g. from clustering) with :func:`fd2bec.thermophase.dataset.merge`.

Dielectric tensor from polarization fluctuations (fluctuation–dissipation)::

    ε_r = I + <V> cov(P) / (ε₀ k_B T)

with P in C/m², V in m³ and the sample covariance (ddof = 1) over the
snapshots of the condition. Only the *spread* of P enters, so the tensor is
insensitive to a constant polarization offset, but switching between
symmetry-equivalent domains during a run inflates it.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .. import dataset as ds
from .io import FIELD_TO_MV_PER_M, condition_columns
from .lattice import (
    CELL_ANGLE_COLUMNS,
    CELL_LENGTH_COLUMNS,
    add_lattice_invariants,
    hencky_strain,
    metric_from_cell,
)
from .polarization import WITH_OXN_COLUMNS, WITHOUT_OXN_COLUMNS, polarization

ELEMENTARY_CHARGE = 1.602176634e-19  # C
ANGSTROM_SQUARED = 1e-20  # m²
ANGSTROM_CUBED = 1e-30  # m³
VACUUM_PERMITTIVITY = 8.8541878128e-12  # F/m
BOLTZMANN_CONSTANT = 1.380649e-23  # J/K

CONVENTIONS = {"without_oxn": WITHOUT_OXN_COLUMNS, "with_oxn": WITH_OXN_COLUMNS}
TENSOR_COMPONENTS = ("xx", "yy", "zz", "xy", "xz", "yz")
_TENSOR_INDEX = {"xx": (0, 0), "yy": (1, 1), "zz": (2, 2), "xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
#: Strain components in the 1–2–3 lattice basis (tensor, not engineering, shears).
STRAIN_COMPONENTS = ("11", "22", "33", "23", "13", "12")
_STRAIN_INDEX = {"11": (0, 0), "22": (1, 1), "33": (2, 2), "23": (1, 2), "13": (0, 2), "12": (0, 1)}


def strain_reference(snapshots: pd.DataFrame, field: np.ndarray):
    """Mean metric of all snapshots at the highest temperature and zero field.

    Returns ``(metric, temperature, n_snapshots)``. This is the original
    workflow's reference for the piezoelectric strain response.
    """
    temperature = pd.to_numeric(snapshots["temperature"], errors="raise").to_numpy(float)
    reference_temperature = float(np.max(temperature))
    rows = (temperature == reference_temperature) & np.isclose(field, 0.0)
    if not rows.any():
        raise ValueError("No highest-temperature, zero-field snapshots for the strain reference.")
    return metric_from_cell(snapshots.loc[rows]).mean(axis=0), reference_temperature, int(rows.sum())


def dielectric_tensor(polarization_e_per_a2: np.ndarray, volume_a3: np.ndarray,
                      temperature: float) -> np.ndarray:
    """``I + <V> cov(P) / (ε₀ k_B T)`` from the snapshots of one condition."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperatures used for dielectric fluctuations must be positive.")
    if len(polarization_e_per_a2) < 2:
        raise ValueError("At least two snapshots are required per dielectric condition.")
    p_si = np.asarray(polarization_e_per_a2, float) * ELEMENTARY_CHARGE / ANGSTROM_SQUARED
    covariance = np.cov(p_si, rowvar=False, ddof=1)
    mean_volume = float(np.mean(volume_a3)) * ANGSTROM_CUBED
    return np.eye(3) + mean_volume * covariance / (
        VACUUM_PERMITTIVITY * BOLTZMANN_CONSTANT * temperature
    )


def observable_declarations() -> Dict[str, Dict]:
    """Units and meaning of every observable written by :func:`condition_observables`."""
    columns: Dict[str, Dict] = {
        "obs_samples": {"units": "1", "description": "number of snapshots averaged"},
        "obs_cell_volume": {"units": "Å^3", "description": "mean cell volume"},
        "obs_lattice_length": {"units": "Å", "components": list(CELL_LENGTH_COLUMNS),
                               "description": "mean lattice-vector lengths"},
        "obs_lattice_angle": {"units": "deg", "components": list(CELL_ANGLE_COLUMNS),
                              "description": "mean lattice angles (b–c, a–c, a–b)"},
        "obs_lattice_distortion": {"units": "1",
                                   "description": "mean isochoric Hencky distortion"},
        "obs_lattice_anisotropy": {"units": "1",
                                   "description": "mean of max(a,b,c)/min(a,b,c) - 1"},
        "obs_strain": {"units": "1", "components": list(STRAIN_COMPONENTS), "symmetric": True,
                       "description": "mean Hencky strain relative to the reference metric "
                                      "(tensor shears, 1-2-3 lattice basis)"},
    }
    for convention in CONVENTIONS:
        label = convention.replace("_", " ")
        columns[f"obs_polarization_norm_{convention}"] = {
            "units": "e/Å^2", "description": f"mean |P| per snapshot, dipoles {label}"}
        columns[f"obs_polarization_{convention}"] = {
            "units": "e/Å^2", "components": ["x", "y", "z"],
            "description": f"mean polarization vector, dipoles {label}"}
        columns[f"obs_dielectric_{convention}"] = {
            "units": "1", "components": list(TENSOR_COMPONENTS), "symmetric": True,
            "description": f"relative permittivity from polarization fluctuations, dipoles {label}"}
    return columns


def condition_observables(
    snapshots: pd.DataFrame,
    field_to_mv_per_m: float = FIELD_TO_MV_PER_M,
    *,
    material: str = "",
    provenance: Optional[dict] = None,
    strain_reference_override: Optional[tuple] = None,
) -> ds.PhaseDiagramData:
    """Average every observable over the snapshots of each condition.

    ``strain_reference_override`` is a ``(metric, temperature, n_snapshots)``
    tuple from :func:`strain_reference`; give it when ``snapshots`` is a
    subset (e.g. one phase) that must share the reference of the full set.
    """
    conditions = condition_columns(snapshots, field_to_mv_per_m)
    frame = conditions.copy()
    frame["cell_volume"] = snapshots["cell_volume"].to_numpy(float)
    for name in CELL_LENGTH_COLUMNS + CELL_ANGLE_COLUMNS:
        frame[name] = snapshots[name].to_numpy(float)
    invariants = add_lattice_invariants(snapshots[list(CELL_LENGTH_COLUMNS + CELL_ANGLE_COLUMNS)])
    frame["lattice_distortion"] = invariants["lattice_distortion"].to_numpy()
    frame["lattice_anisotropy"] = invariants["lattice_anisotropy"].to_numpy()
    volume = snapshots["cell_volume"].to_numpy(float)
    if np.any(~np.isfinite(volume)) or np.any(volume <= 0):
        raise ValueError("cell_volume must be finite and strictly positive.")
    reference_metric, reference_temperature, reference_count = (
        strain_reference_override if strain_reference_override is not None
        else strain_reference(snapshots, conditions["field"].to_numpy(float)))
    strain = hencky_strain(metric_from_cell(snapshots), reference_metric)
    for component, (i, j) in _STRAIN_INDEX.items():
        frame[f"strain_{component}"] = strain[:, i, j]
    for convention, columns in CONVENTIONS.items():
        if not set(columns).issubset(snapshots.columns):
            continue
        components = polarization(snapshots, columns)
        frame[f"norm_{convention}"] = np.linalg.norm(components, axis=1)
        for index, axis in enumerate("xyz"):
            frame[f"p_{convention}_{axis}"] = components[:, index]

    rows = []
    keys = list(ds.KEY_COLUMNS)
    for key, part in frame.groupby(keys, sort=True):
        row = dict(zip(keys, key))
        row["obs_samples"] = len(part)
        row["obs_cell_volume"] = part["cell_volume"].mean()
        for name in CELL_LENGTH_COLUMNS:
            row[f"obs_lattice_length_{name}"] = part[name].mean()
        for name in CELL_ANGLE_COLUMNS:
            row[f"obs_lattice_angle_{name}"] = part[name].mean()
        row["obs_lattice_distortion"] = part["lattice_distortion"].mean()
        row["obs_lattice_anisotropy"] = part["lattice_anisotropy"].mean()
        for component in STRAIN_COMPONENTS:
            row[f"obs_strain_{component}"] = part[f"strain_{component}"].mean()
        for convention in CONVENTIONS:
            if f"norm_{convention}" not in part:
                continue
            row[f"obs_polarization_norm_{convention}"] = part[f"norm_{convention}"].mean()
            vectors = part[[f"p_{convention}_{axis}" for axis in "xyz"]].to_numpy(float)
            for index, axis in enumerate("xyz"):
                row[f"obs_polarization_{convention}_{axis}"] = vectors[:, index].mean()
            tensor = dielectric_tensor(vectors, part["cell_volume"].to_numpy(float),
                                       float(row["temperature"]))
            for component, (i, j) in _TENSOR_INDEX.items():
                row[f"obs_dielectric_{convention}_{component}"] = tensor[i, j]
        rows.append(row)

    table = pd.DataFrame(rows)
    declared = {name: info for name, info in observable_declarations().items()
                if any(column.startswith(name) for column in table.columns)}
    declared["obs_strain"]["reference"] = {
        "rule": "mean metric of all snapshots at the highest temperature and zero field",
        "temperature": reference_temperature,
        "field": 0.0,
        "n_snapshots": reference_count,
    }
    return ds.create(
        table,
        method="md-observables",
        material=material,
        columns=declared,
        provenance=provenance or {},
    )
