"""Correlation-function fits, correlation-length observables and the fit command."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.md.correlation import (
    KEYS,
    aicc,
    compare_models,
    correlation_observables,
    exponential,
    fit_curve,
    fit_raw_curves,
    raw_curve_files,
    read_fit_tables,
)

DATA = Path(__file__).resolve().parent / "data" / "correlations"


@pytest.mark.parametrize("model", ["exponential", "damped_cosine"])
def test_fits_match_original_tables(model):
    fits = fit_raw_curves(raw_curve_files([DATA / "raw"]), model)
    reference = read_fit_tables([DATA / f"reference_{model}.csv"])
    merged = fits.merge(reference, on=KEYS, suffixes=("", "_ref"))
    assert len(merged) == len(reference) == 8
    # Fit quality is reproduced tightly. Parameters are compared at 1e-6
    # relative: curve_fit stops within ~1e-8 of the optimum, and different
    # scipy releases stop at slightly different points (2e-7 seen in CI).
    for column in ("fit_rmse", "fit_aicc"):
        np.testing.assert_allclose(merged[column], merged[f"{column}_ref"], rtol=1e-9)
    parameters = ["correlation_length_A", "fit_amplitude", "fit_offset"]
    if model == "damped_cosine":
        parameters.append("fit_wave_number_A_inv")  # often at its lower bound, 0
    for column in parameters:
        np.testing.assert_allclose(merged[column], merged[f"{column}_ref"], rtol=1e-6, atol=1e-9)


def test_exponential_fit_recovers_parameters_and_aicc_convention():
    distance = np.linspace(0.0, 40.0, 41)
    correlation = exponential(distance, 0.8, 6.5, 0.02)
    result = fit_curve(distance, correlation, "exponential")
    assert result["correlation_length_A"] == pytest.approx(6.5, rel=1e-8)
    assert result["fit_offset"] == pytest.approx(0.02, abs=1e-9)
    assert aicc(2.0, 20, 3) == pytest.approx(20 * np.log(0.1) + 6 + 24 / 16)


def test_correlation_observables_mark_cap_hits_missing():
    fits = read_fit_tables([DATA / "reference_ornstein_zernike.csv"])
    fits.loc[0, "correlation_length_A"] = 10_000.0
    data = correlation_observables(fits)
    assert set(data.observables()) == {"correlation_length_with_oxn", "correlation_length_without_oxn"}
    values = np.concatenate([data.observable(o) for o in data.observables()])
    assert np.isnan(values).sum() == 1 and data.units("obs_correlation_length_with_oxn") == "Å"
    # field_intensity (simulation units) × 10 = MV/m; one row per condition.
    conditions = fits[["field_direction", "field_intensity", "temperature"]].drop_duplicates()
    assert len(data.table) == len(conditions)
    np.testing.assert_allclose(sorted(data.table["field"]), sorted(10.0 * conditions["field_intensity"]))
    assert set(data.table["field_direction"]) <= {"001", "011", "111"}


def test_model_comparison_prefers_lower_aicc():
    first = read_fit_tables([DATA / "reference_ornstein_zernike.csv"])
    second = read_fit_tables([DATA / "reference_exponential.csv"])
    comparison = compare_models(first, second, ("ornstein_zernike", "pure_exponential"))
    delta = comparison["aicc_delta_pure_exponential_minus_ornstein_zernike"]
    assert ((delta < 0) == (comparison["preferred_model"] == "pure_exponential")).all()


def run(command, *args):
    result = subprocess.run(
        [sys.executable, "-m", f"fd2bec.thermophase.cli.{command}", *map(str, args)],
        capture_output=True, text=True, env={**__import__("os").environ, "MPLBACKEND": "Agg"})
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_fit_command(tmp_path):
    run("thermophase_md_fit_correlations", "--raw", DATA / "raw", "--model", "exponential",
        "--fits-output", tmp_path / "fits.csv", "--compare-with", DATA / "reference_ornstein_zernike.csv",
        "--compare-output", tmp_path / "comparison.csv", "--observables", tmp_path / "xi",
        "--plot-scaled", tmp_path / "scaled.pdf", "--plot-predictions", tmp_path / "predictions.pdf")
    for name in ("fits.csv", "comparison.csv", "scaled.pdf", "predictions.pdf"):
        assert (tmp_path / name).stat().st_size > 0
    data = ds.read(tmp_path / "xi")
    assert data.method == "md-correlation" and len(data.table) == 4
    run("thermophase_md_fit_correlations", "--fit-tables", DATA / "reference_ornstein_zernike.csv",
        "--observables", tmp_path / "oz")
    assert len(ds.read(tmp_path / "oz").table) == 4
