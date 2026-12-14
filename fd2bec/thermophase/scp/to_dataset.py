"""SCP results → phase-diagram dataset (free energies per phase and condition).

For every condition and phase, the free energy is the lowest one among the
converged (and, by default, dynamically stable) solutions that ended in that
phase: a calculation started in one symmetry may relax into another, and
then it counts for the phase it reached (``final_phase``). A phase without
such a solution at a condition has no free energy there (missing value): it
does not exist even as a metastable state. Conditions where no phase has a
solution are left out and reported.

Observables are those of the equilibrium solution (lowest free energy):
``obs_free_energy``, ``obs_free_energy_gap`` (second-lowest minus lowest phase,
the metastability margin), and, when the table has them, ``obs_polarization``,
``obs_volume``, ``obs_lattice_length`` and ``obs_lattice_angle``.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .. import dataset as ds
from .. import phases as phase_vocabulary
from .results import CELL_COLUMNS, POLARIZATION_COLUMNS, condition_keys


def best_solutions(results: pd.DataFrame, require_stable: bool = True) -> pd.DataFrame:
    """Lowest free energy per (condition, reached phase) among usable solutions."""
    usable = results[results["converged"]]
    if require_stable:
        usable = usable[usable["stable"]]
    keys = list(condition_keys()) + ["final_phase"]
    order = usable.sort_values("free_energy", kind="stable")
    return order.drop_duplicates(keys, keep="first").reset_index(drop=True)


def results_to_dataset(
    results: pd.DataFrame,
    *,
    energy_units: str,
    material: str = "",
    require_stable: bool = True,
    provenance: Optional[dict] = None,
    method: str = "scp",
) -> Tuple[ds.PhaseDiagramData, pd.DataFrame]:
    """Build the dataset; also return the conditions that had no usable solution."""
    best = best_solutions(results, require_stable)
    keys = list(condition_keys())
    all_conditions = results[keys].drop_duplicates()
    covered = best[keys].drop_duplicates()
    dropped = all_conditions.merge(covered, how="left", indicator=True)
    dropped = dropped[dropped["_merge"] == "left_only"].drop(columns="_merge").reset_index(drop=True)
    if best.empty:
        raise ValueError("No converged (and stable) SCP solution in the results.")

    energies = best.pivot_table(index=keys, columns="final_phase", values="free_energy",
                                aggfunc="min")
    phases = phase_vocabulary.ordered(energies.columns)
    energies = energies[phases]
    table = energies.reset_index()
    table.columns.name = None
    table = table.rename(columns={p: ds.FREE_ENERGY_PREFIX + p for p in phases})

    values = energies.to_numpy(float)
    filled = np.where(np.isfinite(values), values, np.inf)
    order = np.sort(filled, axis=1)
    lowest_index = np.argmin(filled, axis=1)
    table["obs_free_energy"] = order[:, 0]
    gap = order[:, 1] - order[:, 0] if order.shape[1] > 1 else np.full(len(order), np.inf)
    table["obs_free_energy_gap"] = np.where(np.isfinite(gap), gap, np.nan)
    table["n_samples"] = 1

    columns: Dict[str, Dict] = {
        "n_samples": {"units": "1", "description": "deterministic SCP solution (one per condition)"},
        "obs_free_energy": {"units": energy_units,
                            "description": "free energy of the equilibrium phase at fixed (T, E)"},
        "obs_free_energy_gap": {"units": energy_units, "description": (
            "second-lowest minus lowest phase free energy (missing if only one phase exists)")},
    }
    equilibrium = _equilibrium_rows(best, energies.index, [phases[i] for i in lowest_index])
    optional: List[Tuple[str, Tuple[str, ...], Dict]] = [
        ("obs_polarization", POLARIZATION_COLUMNS,
         {"units": "e/Å^2", "components": ["x", "y", "z"],
          "description": "<P> of the equilibrium SCP solution"}),
        ("obs_volume", ("volume",), {"units": "Å^3", "description": "volume of the equilibrium solution"}),
        ("obs_lattice_length", CELL_COLUMNS[:3],
         {"units": "Å", "components": ["a", "b", "c"], "description": "cell lengths of the equilibrium solution"}),
        ("obs_lattice_angle", CELL_COLUMNS[3:],
         {"units": "deg", "components": ["alpha", "beta", "gamma"],
          "description": "cell angles of the equilibrium solution"}),
    ]
    for name, source, info in optional:
        if all(c in equilibrium for c in source):
            parts = info.get("components")
            for index, column in enumerate(source):
                target = f"{name}_{parts[index]}" if parts else name
                table[target] = equilibrium[column].to_numpy(float)
            columns[name] = info

    data = ds.create(table, method=method, phases=phases, material=material, columns=columns,
                     free_energy_units=energy_units, provenance=provenance or {})
    return data, dropped


def _equilibrium_rows(best: pd.DataFrame, index: pd.MultiIndex, phases: List[str]) -> pd.DataFrame:
    keyed = best.set_index(list(condition_keys()) + ["final_phase"])
    lookup = [tuple(condition) + (phase,) for condition, phase in zip(index, phases)]
    return keyed.loc[lookup].reset_index(drop=True)
