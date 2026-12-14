"""BaTiO3-type perovskite phases on a 5-atom pseudo-cubic cell.

Cells are given per phase by symmetric parameters:

=============  ==================================  ===============
phase          parameters                          polar axis
=============  ==================================  ===============
cubic          a                                   none
tetragonal     a (= b), c                          [001]
orthorhombic   a, b (= c), alpha (between b, c)    [011]
rhombohedral   a (= b = c), alpha (= beta = gamma) [111]
=============  ==================================  ===============

:func:`md_phase_cells` derives them from MD averages (condition table with
the cell of each run and the dominant phase), sorting lengths so that domain
orientation does not matter. At temperatures where a phase was not observed,
the parameters of the nearest temperature where it was observed are used.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd
from ase import Atoms
from scipy.optimize import brentq

PHASES = ("cubic", "tetragonal", "orthorhombic", "rhombohedral")
POLAR_AXIS = {"cubic": np.zeros(3), "tetragonal": np.array([0.0, 0.0, 1.0]),
              "orthorhombic": np.array([0.0, 1.0, 1.0]) / np.sqrt(2),
              "rhombohedral": np.ones(3) / np.sqrt(3)}
#: Ideal fractional positions (Ba, Ti, O1, O2, O3) and nominal charges.
SYMBOLS = ("Ba", "Ti", "O", "O", "O")
IDEAL = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
NOMINAL_CHARGES = np.array([2.0, 4.0, -2.0, -2.0, -2.0])
PARAMETERS = ("a", "b", "c", "alpha", "beta", "gamma")


def phase_cell(phase: str, a: float, b: float = np.nan, c: float = np.nan,
               alpha: float = 90.0) -> np.ndarray:
    """Lattice vectors (rows) of a phase, oriented with its polar axis as in the table."""
    if phase == "cubic":
        return np.eye(3) * a
    if phase == "tetragonal":
        return np.diag([a, a, c])
    if phase == "orthorhombic":
        psi = 0.5 * np.arcsin(np.cos(np.radians(alpha)))
        u, v = np.cos(psi), np.sin(psi)
        return np.array([[a, 0, 0], [0, b * u, b * v], [0, b * v, b * u]])
    if phase == "rhombohedral":
        cosine = np.cos(np.radians(alpha))
        # rows a (p, q, q) cyclic with p² + 2q² = 1 and 2pq + q² = cos(alpha)
        q = brentq(lambda x: 2 * np.sqrt(1 - 2 * x * x) * x + x * x - cosine, -0.3, 0.5)
        p = np.sqrt(1 - 2 * q * q)
        return a * np.array([[p, q, q], [q, p, q], [q, q, p]])
    raise ValueError(f"Unknown phase {phase!r}.")


def phase_structure(phase: str, cell: np.ndarray, polar_displacement: float = 0.08) -> Atoms:
    """Unit cell with Ti displaced by ``+d`` and O by ``-d/2`` along the polar axis (Å)."""
    atoms = Atoms(symbols=list(SYMBOLS), scaled_positions=IDEAL, cell=cell, pbc=True)
    axis = POLAR_AXIS[phase]
    if np.any(axis):
        # The polar axis is given in pseudo-cubic (lattice) directions.
        direction = axis @ cell
        direction /= np.linalg.norm(direction)
        shift = np.zeros((5, 3))
        shift[1] = polar_displacement * direction
        shift[2:] = -0.5 * polar_displacement * direction
        atoms.positions += shift
    return atoms


def nominal_polarization(atoms: Atoms) -> np.ndarray:
    """Σ Z_k (r_k − r_k^ideal) / Ω with nominal charges (e/Å²), Ba as origin."""
    ideal = IDEAL @ atoms.cell.array + atoms.positions[0]
    return NOMINAL_CHARGES @ (atoms.positions - ideal) / atoms.get_volume()


def classify(polarization: np.ndarray, threshold: float = 2e-3) -> str:
    """Phase of a pseudo-cubic polarization: number of comparable Cartesian components."""
    magnitude = np.abs(polarization)
    if magnitude.max() < threshold:
        return "cubic"
    count = int(np.sum(magnitude > 0.5 * magnitude.max()))
    return PHASES[count]


def _phase_parameters(phase: str, lengths: np.ndarray, angles: np.ndarray) -> Dict[str, float]:
    order = np.argsort(lengths)
    if phase == "cubic":
        a = float(np.cbrt(np.prod(lengths)))
        return {"a": a, "b": a, "c": a, "alpha": 90.0}
    if phase == "tetragonal":
        a = float(lengths[order[:2]].mean())
        return {"a": a, "b": a, "c": float(lengths[order[2]]), "alpha": 90.0}
    if phase == "orthorhombic":
        b = float(lengths[order[1:]].mean())
        return {"a": float(lengths[order[0]]), "b": b, "c": b, "alpha": float(angles[order[0]])}
    if phase == "rhombohedral":
        a = float(lengths.mean())
        return {"a": a, "b": a, "c": a, "alpha": float(angles.mean())}
    raise ValueError(phase)


def md_phase_cells(observables: pd.DataFrame, labels: pd.Series, temperatures,
                   repetitions: int = 1, field_tolerance: float = 1e-9) -> pd.DataFrame:
    """Per-phase cell parameters at ``temperatures`` from zero-field MD averages.

    ``observables`` has ``temperature``, ``field`` and ``obs_lattice_length_a/b/c``,
    ``obs_lattice_angle_alpha/beta/gamma`` of the MD supercell; ``labels`` is the
    dominant phase of each row; ``repetitions`` the MD supercell size per axis.
    """
    zero = observables["field"].abs() <= field_tolerance
    rows = []
    for index in observables.index[zero]:
        phase = labels.loc[index]
        if phase not in PHASES:
            continue
        record = observables.loc[index]
        lengths = np.array([record[f"obs_lattice_length_{x}"] for x in "abc"], float) / repetitions
        angles = np.array([record[f"obs_lattice_angle_{x}"] for x in ("alpha", "beta", "gamma")], float)
        rows.append({"temperature": float(record["temperature"]), "phase": phase,
                     **_phase_parameters(phase, lengths, angles)})
    measured = pd.DataFrame(rows).groupby(["phase", "temperature"]).mean().reset_index()
    result = []
    for phase in PHASES:
        own = measured[measured["phase"] == phase].sort_values("temperature")
        if own.empty:
            raise ValueError(f"No zero-field MD condition with dominant phase {phase!r}.")
        t = own["temperature"].to_numpy(float)
        for temperature in temperatures:
            values = {key: float(np.interp(temperature, t, own[key].to_numpy(float)))
                      for key in ("a", "b", "c", "alpha")}
            inside = t.min() <= temperature <= t.max()
            result.append({"temperature": float(temperature), "phase": phase, **values,
                           "source": "md" if inside else "md-nearest"})
    return pd.DataFrame(result)


def cell_from_row(row) -> np.ndarray:
    return phase_cell(row["phase"], row["a"], row["b"], row["c"], row["alpha"])


def lookup_cell(cells: pd.DataFrame, phase: str, temperature: float) -> Optional[np.ndarray]:
    """Cell of ``phase`` at ``temperature`` (linear interpolation over the table)."""
    own = cells[cells["phase"] == phase].sort_values("temperature")
    if own.empty:
        return None
    t = own["temperature"].to_numpy(float)
    values = {k: float(np.interp(temperature, t, own[k].to_numpy(float))) for k in ("a", "b", "c", "alpha")}
    return phase_cell(phase, **values)
