"""Clustering diagnostics: feature densities, clusters, pair plots, training summary.

Method-specific figures of snapshot-level data (not of the phase-diagram
dataset); producers may use only :mod:`..plotting.style`.
"""

from itertools import combinations
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ..plotting import style

NOISE_COLOUR = "lightgray"
DEFAULT_SCALES = {"polarization_2": 1e6, "polarization_without_oxn_2": 1e6,
                  "polarization_with_oxn_2": 1e6, "lattice_distortion": 100.0}
DEFAULT_LABELS = {
    "polarization_2": r"Squared polarization $|\mathbf{P}|^2$ [(me/Å$^2$)$^2$]",
    "polarization_without_oxn_2": r"Squared polarization $|\mathbf{P}|^2$ [(me/Å$^2$)$^2$]",
    "polarization_with_oxn_2": r"Squared polarization (with oxn) $|\mathbf{P}|^2$ [(me/Å$^2$)$^2$]",
    "lattice_distortion": r"Lattice distortion $100\times D$ [dimensionless]",
}


def _axis(feature: str) -> Tuple[float, str]:
    scale = DEFAULT_SCALES.get(feature, 1.0)
    return scale, DEFAULT_LABELS.get(feature, feature)


def cluster_scatter_figure(
    assignments: pd.DataFrame,
    x: str,
    y: str,
    cluster_to_phase: Mapping[int, str],
    *,
    figsize=(5.0, 4.0),
    point_size: float = 3.0,
) -> Figure:
    """Labelled snapshots in a display projection, coloured by assigned phase."""
    x_scale, x_label = _axis(x)
    y_scale, y_label = _axis(y)
    figure = Figure(figsize=figsize, layout="constrained")
    ax = figure.subplots()
    labels = assignments["cluster"].to_numpy(int)
    for cluster in sorted(np.unique(labels), key=lambda c: (c != -1, c)):  # noise first
        mask = labels == cluster
        phase = cluster_to_phase.get(int(cluster), f"cluster {cluster}")
        colour = NOISE_COLOUR if cluster == -1 else style.PHASE_COLOURS.get(phase, "black")
        ax.scatter(assignments.loc[mask, x] * x_scale, assignments.loc[mask, y] * y_scale,
                   s=point_size, color=colour, alpha=0.7 if cluster == -1 else 1.0,
                   linewidths=0, label=style.phase_label(phase) if cluster != -1 else "noise")
    ax.set(xlabel=x_label, ylabel=y_label, xlim=(0, None), ylim=(0, None))
    ax.legend(markerscale=3, fontsize=8)
    return figure


def pair_figures(assignments: pd.DataFrame, features: Sequence[str],
                 max_points: int = 15000, random_state: int = 20261023) -> List[Tuple[str, Figure]]:
    """One robust-scaled scatter per feature pair, coloured by cluster number."""
    import matplotlib

    rng = np.random.default_rng(random_state)
    index = rng.choice(len(assignments), size=min(max_points, len(assignments)), replace=False)
    labels = assignments["cluster"].to_numpy(int)[index]
    figures = []
    for number, (first, second) in enumerate(combinations(features, 2), start=1):
        figure = Figure(figsize=(6, 5.2), layout="constrained")
        ax = figure.subplots()
        for cluster in sorted(np.unique(labels)):
            mask = labels == cluster
            colour = "#B0B0B0" if cluster == -1 else matplotlib.colormaps["tab10"](int(cluster) % 10)
            ax.scatter(assignments[f"scaled_{first}"].to_numpy()[index][mask],
                       assignments[f"scaled_{second}"].to_numpy()[index][mask], s=5, alpha=0.35,
                       color=colour, label="noise" if cluster == -1 else f"cluster {cluster}")
        ax.set(xlabel=f"{first} (robust-scaled)", ylabel=f"{second} (robust-scaled)",
               title=f"HDBSCAN ({len(features)}D): {first} vs {second}")
        ax.grid(alpha=0.2)
        ax.legend(markerscale=2, fontsize=7, loc="best")
        figures.append((f"{number:02d}_{first}__vs__{second}", figure))
    return figures


def training_figure(assignments: pd.DataFrame) -> Figure:
    """Cluster sizes and the membership strengths of non-noise snapshots."""
    figure = Figure(figsize=(9, 3.5), layout="constrained")
    left, right = figure.subplots(1, 2)
    sizes = assignments["cluster"].value_counts().sort_index()
    left.bar([str(c) for c in sizes.index], sizes.to_numpy(), color="steelblue")
    left.set(xlabel="Cluster (-1 = noise)", ylabel="Number of points", title="Cluster sizes")
    strengths = assignments.loc[assignments["cluster"] >= 0, "membership_strength"]
    right.hist(strengths, bins=30, color="steelblue", edgecolor="white")
    right.set(xlabel="HDBSCAN membership strength", ylabel="Number of points",
              title="Non-noise membership strengths")
    return figure


def feature_density_figure(features: pd.DataFrame, x: str, y: str, *, max_kde_points: int = 15000,
                           random_state: int = 20261023) -> Figure:
    """Snapshots coloured by Gaussian-KDE density (reflected at x = 0, as x ≥ 0)."""
    from scipy.stats import gaussian_kde

    x_scale, x_label = _axis(x)
    y_scale, y_label = _axis(y)
    points = features[[x, y]].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
    points = points * [x_scale, y_scale]
    rng = np.random.default_rng(random_state)
    sample = points[rng.choice(len(points), max_kde_points, replace=False)] \
        if len(points) > max_kde_points else points
    reflected = np.vstack([sample, sample * [-1.0, 1.0]])
    density = 2 * gaussian_kde(reflected.T)(points.T)
    density /= density.max()
    order = np.argsort(density)
    figure = Figure(figsize=(5, 4), layout="constrained")
    ax = figure.subplots()
    image = ax.scatter(points[order, 0], points[order, 1], c=density[order], s=2, alpha=0.6,
                       cmap="viridis")
    ax.set(xlabel=x_label, ylabel=y_label, xlim=(0, None), ylim=(0, None))
    figure.colorbar(image, ax=ax).set_label("Local density (arb. units)")
    return figure


def features_by_direction_figure(features: pd.DataFrame, conditions: pd.DataFrame, x: str, y: str,
                                 panel_size=(4.0, 4.0)) -> Figure:
    """One feature scatter per field direction, coloured by temperature."""
    from matplotlib.colors import Normalize

    x_scale, x_label = _axis(x)
    y_scale, y_label = _axis(y)
    directions = sorted(conditions["field_direction"].unique())
    figure = Figure(figsize=(panel_size[0] * len(directions), panel_size[1]), layout="constrained")
    axes = figure.subplots(1, len(directions), sharex=True, sharey=True, squeeze=False)[0]
    norm = Normalize(conditions["temperature"].min(), conditions["temperature"].max())
    image = None
    for ax, direction in zip(axes, directions):
        mask = (conditions["field_direction"] == direction).to_numpy()
        image = ax.scatter(features.loc[mask, x] * x_scale, features.loc[mask, y] * y_scale,
                           c=conditions.loc[mask, "temperature"], cmap="viridis", norm=norm,
                           s=3, alpha=0.6, linewidths=0)
        ax.set_title(style.direction_label(direction))
        ax.set(xlim=(0, None), ylim=(0, None))
    figure.supxlabel(x_label)
    figure.supylabel(y_label)
    figure.colorbar(image, ax=list(axes), shrink=0.9).set_label("Temperature (K)")
    return figure
