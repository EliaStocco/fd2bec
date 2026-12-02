"""Diagnostic figures of dipole correlation-function fits (method-specific)."""

from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .correlation import KEYS, MAX_VALID_CORRELATION_LENGTH, VARIANTS, _normalise

PathLike = Union[str, Path]
VARIANT_COLOURS = {"without_oxn": "#1f77b4", "with_oxn": "#d62728"}
MODEL_LABELS = {"ornstein_zernike": "Ornstein–Zernike", "pure_exponential": "Pure exponential",
                "damped_cosine": "Damped cosine"}


def predict(fit: pd.Series, distance: np.ndarray) -> np.ndarray:
    """Model prediction of one fit row (``fit_model`` selects the formula)."""
    a, xi, c0 = float(fit["fit_amplitude"]), float(fit["correlation_length_A"]), float(fit["fit_offset"])
    model = str(fit["fit_model"])
    if model == "ornstein_zernike":
        return a * np.exp(-distance / xi) / distance + c0
    if model == "pure_exponential":
        return a * np.exp(-distance / xi) + c0
    if model == "damped_cosine":
        return a * np.exp(-distance / xi) * np.cos(float(fit["fit_wave_number_A_inv"]) * distance) + c0
    raise ValueError(f"Unknown fit model: {model}")


def raw_curves(files: Iterable[PathLike]) -> Dict[Tuple, pd.DataFrame]:
    """Nonzero-distance raw curves keyed by (direction, field_intensity, T, variant)."""
    curves = {}
    for path in files:
        raw = _normalise(pd.read_csv(path))
        for key, part in raw.groupby(KEYS, sort=False):
            keep = (part["distance_A"] > 0) & np.isfinite(part["correlation"])
            curves[key] = part.loc[keep, ["distance_A", "correlation"]]
    return curves


def _indexed(fits: pd.DataFrame) -> pd.DataFrame:
    return fits.set_index(KEYS, verify_integrity=True)


def scaled_curves_figure(curves, fits: pd.DataFrame,
                         max_valid: float = MAX_VALID_CORRELATION_LENGTH) -> Figure:
    """C/A against r/ξ for one model; curves should collapse onto the model shape."""
    fits = _indexed(fits)
    figure = Figure(figsize=(11.5, 4.8), layout="constrained")
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    for ax, variant in zip(axes, VARIANTS):
        for key, curve in curves.items():
            if key[3] != variant or key not in fits.index:
                continue
            fit = fits.loc[key]
            if float(fit["correlation_length_A"]) > max_valid:
                continue
            x = curve["distance_A"].to_numpy() / float(fit["correlation_length_A"])
            y = curve["correlation"].to_numpy() / float(fit["fit_amplitude"])
            ax.scatter(x, y, s=3, color=VARIANT_COLOURS[variant], alpha=0.15, linewidths=0,
                       rasterized=True)
            grid = np.geomspace(max(x.min(), 1e-3), x.max(), 120)
            model = predict(fit, grid * float(fit["correlation_length_A"])) / float(fit["fit_amplitude"])
            ax.plot(grid, model, color="black", alpha=0.05, linewidth=0.6)
        ax.set_xscale("log")
        ax.set_title(variant.replace("_", " "))
        ax.grid(alpha=0.2)
    figure.supxlabel(r"$r/\xi$")
    figure.supylabel(r"$C(r)/A$")
    return figure


def predictions_figure(curves, fits_by_model: Dict[str, pd.DataFrame],
                       max_valid: float = MAX_VALID_CORRELATION_LENGTH) -> Figure:
    """Observed raw correlations against every model's prediction.

    Curves whose length exceeds ``max_valid`` in any model are omitted, so
    every panel uses the same raw values.
    """
    indexed = {name: _indexed(f) for name, f in fits_by_model.items()}
    usable = [key for key in curves
              if all(key in f.index and float(f.loc[key, "correlation_length_A"]) <= max_valid
                     for f in indexed.values())]
    pairs: Dict[str, Dict[str, np.ndarray]] = {}
    for name, fits in indexed.items():
        per_variant: Dict[str, List[np.ndarray]] = {v: [] for v in VARIANTS}
        for key in usable:
            curve = curves[key]
            observed = curve["correlation"].to_numpy(float)
            per_variant[key[3]].append(np.column_stack(
                [observed, predict(fits.loc[key], curve["distance_A"].to_numpy(float))]))
        pairs[name] = {v: np.vstack(p) if p else np.empty((0, 2)) for v, p in per_variant.items()}
    combined = np.vstack([v for d in pairs.values() for v in d.values() if len(v)])
    low, high = np.quantile(combined, [0.001, 0.999])
    pad = 0.04 * (high - low)
    limits = (low - pad, high + pad)
    figure = Figure(figsize=(10.5, 4.3 * len(pairs)), layout="constrained")
    axes = figure.subplots(len(pairs), len(VARIANTS), sharex=True, sharey=True, squeeze=False)
    for r, (name, per_variant) in enumerate(pairs.items()):
        for c, variant in enumerate(VARIANTS):
            ax = axes[r, c]
            observed, predicted = per_variant[variant].T
            residual = observed - predicted
            ax.scatter(observed, predicted, s=5, color=VARIANT_COLOURS[variant], alpha=0.10,
                       linewidths=0, rasterized=True)
            ax.plot(limits, limits, color="black", linestyle="--", linewidth=1.0)
            ax.set_xlim(limits)
            ax.set_ylim(limits)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.2)
            if r == 0:
                ax.set_title(variant.replace("_", " "))
            if c == 0:
                ax.set_ylabel(f"{MODEL_LABELS.get(name, name)}\nprediction")
            if len(residual):
                ax.text(0.04, 0.95, f"{len(observed):,} points\nRMSE = {np.sqrt(np.mean(residual**2)):.4f}"
                        f"\nMAE = {np.mean(np.abs(residual)):.4f}", transform=ax.transAxes,
                        ha="left", va="top",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    figure.supxlabel(r"Observed raw correlation $C(r)$")
    figure.suptitle("Raw correlations versus fitted predictions (dashed: perfect fit)")
    return figure
