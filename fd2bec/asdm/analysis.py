"""Transition temperatures from A-SDM free energies.

Rows are solutions (one per phase chain and temperature). A chain started in
one phase may lose its distortion (``final_phase`` differs from ``phase``);
like the thermophase SCP producer, each solution counts for the phase it
reached, and per temperature the lowest free energy of each reached phase is
kept. Transition temperatures are where the equilibrium phase changes: the
zero of the free-energy difference of the two phases, interpolated linearly
between the bracketing temperatures, with an uncertainty propagated from the
free-energy standard errors (δT = δΔF / |dΔF/dT|).
"""

from typing import List, Sequence

import numpy as np
import pandas as pd

from .phases import PHASES

GROUP = ["supercell", "field", "field_direction"]


def best_per_phase(results: pd.DataFrame, require_converged: bool = False) -> pd.DataFrame:
    """Lowest free energy per (group, temperature, final_phase) among stable solutions."""
    usable = results[results["stable"].astype(bool)]
    if require_converged:
        usable = usable[usable["converged"].astype(bool)]
    keys = GROUP + ["temperature", "final_phase"]
    return usable.sort_values("free_energy").drop_duplicates(keys).sort_values(keys).reset_index(drop=True)


def relative_free_energies(best: pd.DataFrame, reference: str = "cubic") -> pd.DataFrame:
    """Wide table of F_phase − F_reference (meV/f.u.) per group and temperature."""
    wide = best.pivot_table(index=GROUP + ["temperature"], columns="final_phase", values="free_energy")
    errors = best.pivot_table(index=GROUP + ["temperature"], columns="final_phase", values="free_energy_error")
    phases = [p for p in PHASES if p in wide]
    out = pd.DataFrame(index=wide.index)
    for phase in phases:
        base = wide[reference] if reference in wide else wide[phases].min(axis=1)
        out[phase] = 1e3 * (wide[phase] - base)
        out[f"{phase}_error"] = 1e3 * errors[phase]
    out["equilibrium"] = wide[phases].idxmin(axis=1)
    return out.reset_index()


def transitions(best: pd.DataFrame) -> pd.DataFrame:
    """Temperatures where the equilibrium phase changes, per group."""
    rows: List[dict] = []
    for key, group in best.groupby(GROUP):
        wide = group.pivot_table(index="temperature", columns="final_phase", values="free_energy")
        error = group.pivot_table(index="temperature", columns="final_phase", values="free_energy_error")
        temperatures = wide.index.to_numpy(float)
        equilibrium = wide.idxmin(axis=1).to_numpy()
        for i in range(len(temperatures) - 1):
            low, high = equilibrium[i], equilibrium[i + 1]
            if low == high:
                continue
            t0, t1 = temperatures[i], temperatures[i + 1]
            d0 = wide.loc[t0, high] - wide.loc[t0, low]
            d1 = wide.loc[t1, high] - wide.loc[t1, low]
            if not (np.isfinite(d0) and np.isfinite(d1)):
                tc, sigma = np.nan, np.nan  # one phase missing at a bracket: no crossing
            else:
                slope = (d1 - d0) / (t1 - t0)
                tc = t0 - d0 / slope
                e0 = np.hypot(error.loc[t0, high], error.loc[t0, low])
                e1 = np.hypot(error.loc[t1, high], error.loc[t1, low])
                sigma = float(np.nanmax([e0, e1]) / abs(slope)) if slope else np.nan
            rows.append({**dict(zip(GROUP, key)), "low_phase": low, "high_phase": high,
                         "transition_temperature": tc, "uncertainty": sigma,
                         "bracket_low": t0, "bracket_high": t1})
    return pd.DataFrame(rows)


def plot_free_energies(relative: pd.DataFrame, path, sizes: Sequence[int] = ()):
    """One panel per supercell: F − F_cubic versus temperature for each phase."""
    import matplotlib.pyplot as plt

    sizes = list(sizes) or sorted(relative["supercell"].unique())
    figure, axes = plt.subplots(1, len(sizes), figsize=(3.2 * len(sizes), 3.2), sharey=True, squeeze=False)
    colors = {"cubic": "C0", "tetragonal": "C1", "orthorhombic": "C2", "rhombohedral": "C3"}
    for ax, size in zip(axes[0], sizes):
        panel = relative[relative["supercell"] == size]
        for phase in PHASES:
            if phase not in panel or panel[phase].isna().all():
                continue
            ax.errorbar(panel["temperature"], panel[phase], yerr=panel.get(f"{phase}_error"), marker="o",
                        ms=3, capsize=2, color=colors[phase], label=phase)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{size}×{size}×{size}")
        ax.set_xlabel("Temperature (K)")
    axes[0][0].set_ylabel("F − F$_{cubic}$ (meV/f.u.)")
    axes[0][-1].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
