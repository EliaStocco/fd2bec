"""Reading and checking tables of SCP results.

One row per (condition, starting phase) of an SCP calculation:

=================  ========  ====================================================
column             required  meaning
=================  ========  ====================================================
temperature        yes       K
field              one of    field magnitude in MV/m ...
field_intensity    one of    ... or in simulation units (converted with a factor)
field_direction    yes       Miller indices of the cubic parent (``1`` → ``001``)
phase              yes       starting phase (canonical name or alias, e.g. ``T``)
free_energy        yes       thermodynamic potential at fixed (T, E), see below
converged          yes       the SCP loop converged (true/false, 1/0)
branch             no        equilibrium (default), heating or cooling
stable             no        no imaginary renormalized modes (default/empty: true)
final_phase        no        phase actually reached (default/empty: ``phase``)
polarization_x/y/z no        <P> of the solution, e/Å²
volume             no        Å³, the same amount of material as ``free_energy``
a, b, c, alpha,    no        cell of the solution (Å, degrees)
beta, gamma
=================  ========  ====================================================

``free_energy`` must be the potential minimized at fixed temperature and
field, i.e. it must include the field coupling −Ω E·P (the electric
enthalpy). When the energies come from a driver that already adds the field
terms this holds by construction; otherwise use :func:`add_field_coupling`.
"""

from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .. import phases as phase_vocabulary
from ..dataset import BRANCHES, direction_label, direction_vector

PathLike = Union[str, Path]

#: Common short names of phases, mapped to the canonical vocabulary.
PHASE_ALIASES: Dict[str, str] = {
    "C": "cubic", "T": "tetragonal", "O": "orthorhombic", "R": "rhombohedral",
    "MA": "monoclinic_MA", "M_A": "monoclinic_MA", "MB": "monoclinic_MB",
    "M_B": "monoclinic_MB", "MC": "monoclinic_MC", "M_C": "monoclinic_MC",
    "Pm-3m": "cubic", "P4mm": "tetragonal", "Amm2": "orthorhombic", "R3m": "rhombohedral",
}
POLARIZATION_COLUMNS = ("polarization_x", "polarization_y", "polarization_z")
CELL_COLUMNS = ("a", "b", "c", "alpha", "beta", "gamma")
REQUIRED = ("temperature", "field_direction", "phase", "free_energy", "converged")
#: (MV/m) × (e/Å²) × (Å³) → eV
FIELD_COUPLING_EV = 1e-4


def canonical_phase(name, aliases: Mapping[str, str] = PHASE_ALIASES) -> str:
    """Return the canonical phase name of ``name`` (alias or canonical)."""
    text = str(name).strip()
    canonical = aliases.get(text, text)
    if not phase_vocabulary.is_phase(canonical):
        raise ValueError(f"Unknown phase {name!r}; use a canonical name {list(phase_vocabulary.PHASES)} "
                         f"or an alias {sorted(aliases)}.")
    return canonical


def _boolean(values: pd.Series, name: str, missing: Optional[bool] = None) -> pd.Series:
    """Parse true/false, 1/0, yes/no; empty cells become ``missing`` (error if None)."""
    mapping = {"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False,
               "1.0": True, "0.0": False}
    text = pd.Series([str(v).strip().lower() if pd.notna(v) else "" for v in values],
                     index=values.index)
    if missing is not None:
        mapping[""] = missing
    unknown = sorted(set(text) - set(mapping))
    if unknown:
        raise ValueError(f"Column {name!r} must be true/false (or 1/0); got {unknown}.")
    return text.map(mapping).astype(bool)


def normalize_results(
    table: pd.DataFrame,
    field_to_mv_per_m: Optional[float] = None,
    aliases: Mapping[str, str] = PHASE_ALIASES,
) -> pd.DataFrame:
    """Check an SCP results table and return it with canonical columns and names."""
    missing = sorted(set(REQUIRED) - set(table.columns))
    if missing:
        raise KeyError(f"SCP results are missing required columns: {missing}")
    result = table.copy()
    if "field" in result:
        result["field"] = pd.to_numeric(result["field"], errors="raise").astype(float)
    elif "field_intensity" in result and field_to_mv_per_m is not None:
        result["field"] = (pd.to_numeric(result["field_intensity"], errors="raise").astype(float)
                           * field_to_mv_per_m)
    else:
        raise KeyError("Give 'field' in MV/m, or 'field_intensity' with field_to_mv_per_m.")
    result["temperature"] = pd.to_numeric(result["temperature"], errors="raise").astype(float)
    result["free_energy"] = pd.to_numeric(result["free_energy"], errors="raise").astype(float)
    result["field_direction"] = [direction_label(v) for v in result["field_direction"]]
    result["branch"] = result["branch"].astype(str) if "branch" in result else "equilibrium"
    bad = sorted(set(result["branch"]) - set(BRANCHES))
    if bad:
        raise ValueError(f"'branch' must be one of {list(BRANCHES)}; got {bad}.")
    result["phase"] = [canonical_phase(v, aliases) for v in result["phase"]]
    # Empty cells (e.g. runs that failed) mean "unchanged" / "not checked".
    final = result["final_phase"].where(result["final_phase"].notna(), result["phase"]) \
        if "final_phase" in result else result["phase"]
    result["final_phase"] = [canonical_phase(v, aliases) for v in final]
    result["converged"] = _boolean(result["converged"], "converged")
    result["stable"] = (_boolean(result["stable"], "stable", missing=True) if "stable" in result
                        else True)
    if (result["temperature"] <= 0).any() or (result["field"] < 0).any():
        raise ValueError("Temperatures must be positive and field magnitudes non-negative.")
    if not np.isfinite(result.loc[result["converged"], "free_energy"]).all():
        raise ValueError("Converged solutions must have a finite free energy.")
    present = [c for c in POLARIZATION_COLUMNS if c in result]
    if present and len(present) != 3:
        raise KeyError("Give all three polarization components or none.")
    return result


def read_results(paths: Sequence[PathLike], field_to_mv_per_m: Optional[float] = None,
                 aliases: Mapping[str, str] = PHASE_ALIASES) -> pd.DataFrame:
    """Read and concatenate SCP result tables (CSV)."""
    frames = [pd.read_csv(path, dtype={"field_direction": str, "phase": str, "final_phase": str})
              for path in paths]
    if not frames:
        raise ValueError("At least one SCP results file is required.")
    return normalize_results(pd.concat(frames, ignore_index=True), field_to_mv_per_m, aliases)


def add_field_coupling(results: pd.DataFrame, energy_scale: float = 1.0) -> pd.DataFrame:
    """Return a copy with ``free_energy`` ← ``free_energy − Ω E·P``.

    Use only when ``free_energy`` is the zero-field-form free energy F of the
    solution. Ω is ``volume`` (Å³), E the field vector (MV/m), P the
    polarization (e/Å²); the product in eV is multiplied by ``energy_scale``
    to match the units of ``free_energy`` (1 for eV, 1000 for meV). Volume and
    free energy must refer to the same amount of material.
    """
    needed = ["volume", *POLARIZATION_COLUMNS]
    missing = sorted(set(needed) - set(results.columns))
    if missing:
        raise KeyError(f"The field coupling needs columns {missing}.")
    result = results.copy()
    vectors = np.vstack([direction_vector(d) for d in result["field_direction"]])
    field = vectors * result["field"].to_numpy(float)[:, None]
    polarization = result[list(POLARIZATION_COLUMNS)].to_numpy(float)
    coupling = (np.sum(field * polarization, axis=1) * result["volume"].to_numpy(float)
                * FIELD_COUPLING_EV * energy_scale)
    result["free_energy"] = result["free_energy"].to_numpy(float) - coupling
    return result


def condition_keys() -> Iterable[str]:
    return ("temperature", "field", "field_direction", "branch")
