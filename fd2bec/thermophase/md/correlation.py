"""Dipole–dipole correlation functions: fits and correlation-length observables.

Raw curves (one CSV per condition) hold ``C(r)`` of the unit-cell dipoles
for each dipole convention, with columns ``temperature, field_direction,
field_intensity, dipole_variant, distance_A, correlation`` (plus standard
deviations and counts). The ``r = 0`` normalization point is never fitted.

Models (``A, ξ, q, C₀`` fitted with ``scipy.optimize.curve_fit``):

* ``exponential``:     ``C(r) = A exp(-r/ξ) + C₀``
* ``damped_cosine``:   ``C(r) = A exp(-r/ξ) cos(q r) + C₀`` (several starts in q)

Ornstein–Zernike fits (``A exp(-r/ξ)/r + C₀``) were produced by an external
script; their tables are read with :func:`read_fit_tables`.

Model selection uses the small-sample corrected Akaike criterion with the
original convention ``AICc = n ln(SSE/n) + 2k + 2k(k+1)/(n-k-1)``.
"""

from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .. import dataset as ds
from .io import FIELD_TO_MV_PER_M, direction_label

PathLike = Union[str, Path]
MAX_FIT_CORRELATION_LENGTH = 10_000.0  # Å, optimizer upper bound
MAX_VALID_CORRELATION_LENGTH = 1_000.0  # Å, larger values are cap hits
MAX_WAVE_NUMBER = 1.0  # 1/Å
WAVE_NUMBER_STARTS = (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0)
VARIANTS = ("without_oxn", "with_oxn")
KEYS = ["field_direction", "field_intensity", "temperature", "dipole_variant"]


def exponential(distance, amplitude, correlation_length, offset):
    return amplitude * np.exp(-distance / correlation_length) + offset


def damped_cosine(distance, amplitude, correlation_length, wave_number, offset):
    return amplitude * np.exp(-distance / correlation_length) * np.cos(wave_number * distance) + offset


MODELS = {"exponential": exponential, "damped_cosine": damped_cosine}
MODEL_NAMES = {"exponential": "pure_exponential", "damped_cosine": "damped_cosine"}


def aicc(sse: float, n_points: int, n_parameters: int) -> float:
    return float(n_points * np.log(sse / n_points) + 2 * n_parameters
                 + 2 * n_parameters * (n_parameters + 1) / (n_points - n_parameters - 1))


def fit_curve(distance: np.ndarray, correlation: np.ndarray, model: str) -> Dict[str, float]:
    """Fit one curve (r = 0 excluded); returns parameters, RMSE and AICc."""
    from scipy.optimize import curve_fit

    distance = np.asarray(distance, float)
    correlation = np.asarray(correlation, float)
    keep = np.isfinite(distance) & np.isfinite(correlation) & (distance > 0)
    distance, correlation = distance[keep], correlation[keep]
    minimum = {"exponential": 5, "damped_cosine": 6}[model]
    if len(distance) < minimum:
        raise ValueError(f"At least {minimum} nonzero-distance correlation values are required.")
    tail = correlation[np.argsort(distance)][-min(5, len(correlation)):]
    offset_guess = float(np.median(tail))
    amplitude_guess = max(float(correlation.max() - offset_guess), 1e-8)
    length_guess = max(float(np.median(distance)), 1e-3)
    if model == "exponential":
        starts = [(amplitude_guess, length_guess, offset_guess)]
        bounds = ([0.0, 1e-6, -np.inf], [np.inf, MAX_FIT_CORRELATION_LENGTH, np.inf])
    else:
        starts = [(amplitude_guess, length_guess, q, offset_guess) for q in WAVE_NUMBER_STARTS]
        bounds = ([0.0, 1e-6, 0.0, -np.inf],
                  [np.inf, MAX_FIT_CORRELATION_LENGTH, MAX_WAVE_NUMBER, np.inf])
    function = MODELS[model]
    best = None
    for start in starts:
        try:
            parameters, _ = curve_fit(function, distance, correlation, p0=start, bounds=bounds,
                                      maxfev=100_000)
        except RuntimeError:
            if model == "exponential":
                raise
            continue
        residual = correlation - function(distance, *parameters)
        sse = float(np.dot(residual, residual))
        if best is None or sse < best[0]:
            best = (sse, parameters)
    if best is None:
        raise RuntimeError("No fit converged from the configured starting values.")
    sse, parameters = best
    n = len(correlation)
    result = {"fit_amplitude": float(parameters[0]), "correlation_length_A": float(parameters[1])}
    if model == "damped_cosine":
        result["fit_wave_number_A_inv"] = float(parameters[2])
    result["fit_offset"] = float(parameters[-1])
    result["fit_rmse"] = float(np.sqrt(sse / n))
    result["fit_aicc"] = aicc(sse, n, len(parameters))
    return result


def raw_curve_files(roots: Sequence[PathLike]) -> List[Path]:
    files: List[Path] = []
    for root in roots:
        found = sorted(Path(root).rglob("*.csv"))
        if not found:
            raise FileNotFoundError(f"No raw-correlation CSVs found in {root}")
        files.extend(found)
    return files


def _normalise(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["field_direction"] = [direction_label(v) for v in result["field_direction"]]
    result["field_intensity"] = pd.to_numeric(result["field_intensity"], errors="raise").round(8)
    result["temperature"] = pd.to_numeric(result["temperature"], errors="raise").round(8)
    return result


def fit_raw_curves(files: Iterable[PathLike], model: str) -> pd.DataFrame:
    """Fit every (condition, dipole variant) curve of the given CSV files."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; choose from {sorted(MODELS)}.")
    rows = []
    for path in files:
        raw = _normalise(pd.read_csv(path))
        missing = sorted(set(KEYS + ["distance_A", "correlation"]) - set(raw.columns))
        if missing:
            raise KeyError(f"Missing raw-correlation columns in {path}: {missing}")
        for key, part in raw.groupby(KEYS, sort=False):
            row = dict(zip(KEYS, key), fit_model=MODEL_NAMES[model])
            row.update(fit_curve(part["distance_A"].to_numpy(float),
                                 part["correlation"].to_numpy(float), model))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(KEYS).reset_index(drop=True)


def read_fit_tables(paths: Sequence[PathLike]) -> pd.DataFrame:
    """Concatenate fit tables (any model), normalizing condition keys."""
    fits = _normalise(pd.concat([pd.read_csv(p) for p in paths], ignore_index=True))
    missing = sorted(set(KEYS + ["correlation_length_A"]) - set(fits.columns))
    if missing:
        raise KeyError(f"Missing correlation-fit columns: {missing}")
    if fits.duplicated(KEYS).any():
        duplicates = fits.loc[fits.duplicated(KEYS, keep=False), KEYS]
        raise ValueError("Duplicate condition/variant rows in correlation fits: "
                         f"{duplicates.head().to_dict(orient='records')}")
    return fits


def compare_models(first: pd.DataFrame, second: pd.DataFrame, names: Tuple[str, str]) -> pd.DataFrame:
    """Per-curve RMSE and AICc of two models; negative ΔAICc favours the second."""
    a, b = names
    comparison = first[KEYS + ["fit_rmse", "fit_aicc"]].merge(
        second[KEYS + ["fit_rmse", "fit_aicc"]], on=KEYS, how="inner", validate="one_to_one",
        suffixes=(f"_{a}", f"_{b}"))
    comparison[f"rmse_delta_{b}_minus_{a}"] = comparison[f"fit_rmse_{b}"] - comparison[f"fit_rmse_{a}"]
    comparison[f"aicc_delta_{b}_minus_{a}"] = comparison[f"fit_aicc_{b}"] - comparison[f"fit_aicc_{a}"]
    comparison["preferred_model"] = np.where(comparison[f"aicc_delta_{b}_minus_{a}"] < 0, b, a)
    return comparison


def correlation_observables(
    fits: pd.DataFrame,
    field_to_mv_per_m: float = FIELD_TO_MV_PER_M,
    max_valid: float = MAX_VALID_CORRELATION_LENGTH,
    *,
    material: str = "",
    provenance=None,
) -> ds.PhaseDiagramData:
    """Observables dataset with ``obs_correlation_length_<variant>`` (Å).

    Lengths above ``max_valid`` (fits pinned at the optimizer cap) are stored
    as missing values, so the dataset keeps every condition and can be merged.
    """
    model = ",".join(sorted(set(fits.get("fit_model", pd.Series(["unknown"])).astype(str))))
    table = None
    columns = {}
    for variant in sorted(set(fits["dipole_variant"])):
        part = fits[fits["dipole_variant"] == variant][KEYS[:3] + ["correlation_length_A"]].copy()
        name = f"obs_correlation_length_{variant}"
        values = part["correlation_length_A"].to_numpy(float)
        part[name] = np.where(values > max_valid, np.nan, values)
        part = part.drop(columns="correlation_length_A")
        table = part if table is None else table.merge(part, on=KEYS[:3], how="outer")
        columns[name] = {"units": "Å", "description": (
            f"dipole correlation length ({variant.replace('_', ' ')}; model {model}); "
            f"values > {max_valid:g} Å are fit-cap hits, stored as missing")}
    table = table.rename(columns={"field_intensity": "field"})
    table["field"] = table["field"] * field_to_mv_per_m
    table["branch"] = "equilibrium"
    return ds.create(table, method="md-correlation", material=material, columns=columns,
                     provenance=provenance or {})
