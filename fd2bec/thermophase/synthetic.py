"""Synthetic phase-diagram datasets from a toy free-energy model.

These datasets do not come from any simulation method. They exercise the
consumers (analysis, plotting) with every kind of phase information the format
allows, which is how the method-agnostic design is tested.

Model
-----
Phases ``p_0, p_1, ...`` (e.g. cubic → tetragonal → orthorhombic →
rhombohedral) are separated by straight transition lines
``T_c,i(E) = T_i + s_i E`` in the temperature–field plane. Free energies are
built so that consecutive phases cross exactly on those lines::

    G_0 = 0,    G_i - G_(i-1) = k (T - T_c,(i-1)(E))

so ``p_i`` is favoured below ``T_c,(i-1)``. Fractions are Boltzmann weights
``exp(-G_i / (k w))`` normalized over phases, where ``w`` (in K) sets how
smeared the transitions are; labels are the phase of lowest free energy.
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import dataset as ds
from .phases import UNASSIGNED

#: Default phase sequence and transition lines ``(T_i [K], s_i [K/(MV/m)])``.
TOY_PHASES: Tuple[str, ...] = ("cubic", "tetragonal", "orthorhombic", "rhombohedral")
TOY_TRANSITIONS: Tuple[Tuple[float, float], ...] = ((400.0, 6.0), (280.0, 4.0), (190.0, 3.0))
TOY_DIRECTIONS: Tuple[str, ...] = ("001", "011", "111")
#: Free-energy scale ``k`` in meV/K per formula unit.
TOY_ENERGY_SCALE = 0.1
#: Spontaneous polarization at T = 0 (e/Å^2) and linear susceptibility (e/Å^2 per MV/m).
TOY_POLARIZATION = 0.02
TOY_SUSCEPTIBILITY = 2e-4


def toy_free_energies(
    temperature: np.ndarray,
    field: np.ndarray,
    transitions: Sequence[Tuple[float, float]] = TOY_TRANSITIONS,
    energy_scale: float = TOY_ENERGY_SCALE,
) -> np.ndarray:
    """Return free energies with shape ``(n_conditions, len(transitions) + 1)``."""
    temperature = np.asarray(temperature, dtype=float)
    field = np.asarray(field, dtype=float)
    energies = [np.zeros_like(temperature)]
    for t_zero, slope in transitions:
        critical = t_zero + slope * field
        energies.append(energies[-1] + energy_scale * (temperature - critical))
    return np.stack(energies, axis=-1)


def toy_conditions(
    temperatures: Sequence[float],
    fields: Sequence[float],
    directions: Sequence[str] = TOY_DIRECTIONS,
) -> pd.DataFrame:
    """Return every (temperature, field, direction) combination as condition rows."""
    rows = [
        {"temperature": float(t), "field": float(e), "field_direction": d, "branch": "equilibrium"}
        for d in directions
        for e in fields
        for t in temperatures
    ]
    return pd.DataFrame(rows)


def toy_dataset(
    temperatures: Sequence[float] = tuple(np.arange(80.0, 461.0, 20.0)),
    fields: Sequence[float] = (0.0, 2.5, 5.0, 10.0, 15.0, 20.0),
    directions: Sequence[str] = TOY_DIRECTIONS,
    *,
    kind: str = "fractions",
    width: float = 8.0,
    unassigned: float = 0.0,
    n_samples: int = 100,
    phases: Sequence[str] = TOY_PHASES,
    transitions: Sequence[Tuple[float, float]] = TOY_TRANSITIONS,
    polarization: bool = True,
    seed: Optional[int] = None,
) -> ds.PhaseDiagramData:
    """Build a validated toy dataset.

    Parameters
    ----------
    kind
        ``"fractions"`` (Boltzmann fractions), ``"labels"`` (one label per
        condition, as from literature) or ``"free_energy"`` (per-phase free
        energies, as from SCP).
    width
        Transition smearing in K for ``"fractions"``.
    unassigned
        Constant fraction assigned to ``unassigned`` (``"fractions"`` only).
    polarization
        Add ``obs_polarization`` along the field: a spontaneous part that
        vanishes at the highest transition, plus a linear field response.
    seed
        If given, add multinomial sampling noise with ``n_samples`` draws.
    """
    if len(phases) != len(transitions) + 1:
        raise ValueError("Need exactly one more phase than transitions.")
    table = toy_conditions(temperatures, fields, directions)
    energies = toy_free_energies(table["temperature"], table["field"], transitions)

    columns: Dict[str, Dict] = {}
    if kind == "fractions":
        scaled = -energies / (TOY_ENERGY_SCALE * width)
        scaled -= scaled.max(axis=1, keepdims=True)
        weights = np.exp(scaled)
        fractions = weights / weights.sum(axis=1, keepdims=True) * (1.0 - unassigned)
        if seed is not None:
            rng = np.random.default_rng(seed)
            probabilities = np.column_stack([fractions, np.full(len(table), unassigned)])
            counts = np.array([rng.multinomial(n_samples, p / p.sum()) for p in probabilities])
            fractions = counts[:, :-1] / n_samples
            unassigned_fraction = counts[:, -1] / n_samples
        else:
            unassigned_fraction = np.full(len(table), unassigned)
        for index, phase in enumerate(phases):
            table[ds.FRACTION_PREFIX + phase] = fractions[:, index]
        table[ds.FRACTION_PREFIX + UNASSIGNED] = unassigned_fraction
        declared_phases = list(phases) + [UNASSIGNED]
    elif kind == "labels":
        table["phase_label"] = [phases[int(i)] for i in np.argmin(energies, axis=1)]
        declared_phases = list(phases)
    elif kind == "free_energy":
        for index, phase in enumerate(phases):
            table[ds.FREE_ENERGY_PREFIX + phase] = energies[:, index]
        declared_phases = list(phases)
    else:
        raise ValueError(f"Unknown kind {kind!r}; use 'fractions', 'labels' or 'free_energy'.")
    table["n_samples"] = n_samples

    if polarization:
        t_high = transitions[0][0] + transitions[0][1] * table["field"].to_numpy(float)
        reduced = np.clip(1.0 - table["temperature"].to_numpy(float) / t_high, 0.0, None)
        magnitude = TOY_POLARIZATION * np.sqrt(reduced) + TOY_SUSCEPTIBILITY * table["field"]
        vectors = np.vstack([ds.direction_vector(d) for d in table["field_direction"]])
        for index, axis in enumerate("xyz"):
            table[f"obs_polarization_{axis}"] = magnitude.to_numpy(float) * vectors[:, index]
        columns["obs_polarization"] = {
            "units": "e/Å^2",
            "components": ["x", "y", "z"],
            "description": "toy polarization along the applied field",
        }

    return ds.create(
        table,
        method=f"synthetic-{kind}",
        phases=declared_phases,
        material="toy",
        columns=columns,
        free_energy_units="meV/f.u." if kind == "free_energy" else None,
        provenance={
            "model": "toy linear free energies (fd2bec.thermophase.synthetic)",
            "transitions_K_and_K_per_MV_m": [list(t) for t in transitions],
            "width_K": width,
            "seed": seed,
        },
    )


def toy_scp_results(
    temperatures: Sequence[float] = tuple(np.arange(80.0, 461.0, 20.0)),
    fields: Sequence[float] = (0.0, 2.5, 5.0, 10.0, 15.0, 20.0),
    directions: Sequence[str] = TOY_DIRECTIONS,
    *,
    phases: Sequence[str] = TOY_PHASES,
    transitions: Sequence[Tuple[float, float]] = TOY_TRANSITIONS,
    metastability_window: float = 3.0,
    collapse_every: int = 0,
    failure_every: int = 0,
) -> pd.DataFrame:
    """A table in the SCP results format (one row per condition and starting phase).

    Free energies (meV/f.u.) come from :func:`toy_free_energies`. A phase has a
    converged, stable solution only within ``metastability_window`` meV above
    the equilibrium free energy (its spinodal lies there); otherwise its run
    is reported unstable. Every ``collapse_every``-th usable run instead relaxes
    into the equilibrium phase (``final_phase``), and every
    ``failure_every``-th run does not converge.
    """
    table = toy_conditions(temperatures, fields, directions)
    energies = toy_free_energies(table["temperature"], table["field"], transitions)
    lowest = energies.min(axis=1)
    rows = []
    counter = 0
    for i, condition in table.iterrows():
        equilibrium = phases[int(np.argmin(energies[i]))]
        for j, phase in enumerate(phases):
            counter += 1
            usable = energies[i, j] - lowest[i] <= metastability_window
            final, energy = phase, float(energies[i, j])
            if usable and collapse_every and counter % collapse_every == 0:
                final, energy = equilibrium, float(lowest[i])
            converged = not (failure_every and counter % failure_every == 0)
            rows.append({**condition.to_dict(), "phase": phase, "final_phase": final,
                         "free_energy": energy if converged else np.nan,
                         "converged": converged, "stable": bool(usable)})
    return pd.DataFrame(rows)
