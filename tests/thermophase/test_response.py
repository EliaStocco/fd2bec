"""Field-derivative responses: analytic checks and the plotting command."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.response import (
    ANGSTROM_SQUARED,
    ELEMENTARY_CHARGE,
    VACUUM_PERMITTIVITY,
    ResponseGrid,
    ResponseSettings,
    differential_susceptibility,
    field_aligned_strain,
    piezoelectric_components,
    response_axes,
    widom_ridge,
)
from fd2bec.thermophase.analysis.critical import finite_field_dielectric_maximum

DATA = Path(__file__).resolve().parent / "data"
TEMPERATURES = np.arange(100.0, 301.0, 10.0)
# Narrow smoothing: the kernel (4σ) must not reach the checked interior, because
# nearest-value padding at the grid edges bends linear fields there.
NARROW = dict(grid_size=101, temperature_sigma=2.0, field_sigma=0.5)
FIELDS = np.arange(0.0, 20.1, 1.0)
DIRECTIONS = {"001": [0, 0, 1], "011": [0, 1, 1], "111": [1, 1, 1]}
STRAIN = ("11", "22", "33", "23", "13", "12")


def linear_dataset(columns_for):
    rows = []
    for label, vector in DIRECTIONS.items():
        n = np.asarray(vector, float) / np.linalg.norm(vector)
        for e in FIELDS:
            for t in TEMPERATURES:
                row = {"temperature": t, "field": e, "field_direction": label, "branch": "equilibrium"}
                row.update(columns_for(n, t, e))
                rows.append(row)
    return pd.DataFrame(rows)


def test_differential_susceptibility_of_a_linear_dielectric():
    slope = 2e-4  # e/Å² per MV/m
    table = linear_dataset(lambda n, t, e: {f"obs_p_{a}": v for a, v in zip("xyz", (0.003 + slope * e) * n)})
    data = ds.create(table, method="linear", columns={"obs_p": {"units": "e/Å^2", "components": list("xyz")}})
    chi = slope * ELEMENTARY_CHARGE / ANGSTROM_SQUARED / 1e6 / VACUUM_PERMITTIVITY
    settings = ResponseSettings(**NARROW)
    for label in DIRECTIONS:
        series = data.select(field_direction=label)
        grids = differential_susceptibility(series, series.observable("p"), settings)
        interior = grids["epsilon_trace_over_3"].values[30:70, 30:70]
        np.testing.assert_allclose(interior, 1 + chi / 3, rtol=1e-9)
        assert np.max(grids["chi_perpendicular"].values[30:70, 30:70]) < 1e-6 * chi


def test_sign_reversed_domains_are_aligned():
    table = linear_dataset(lambda n, t, e: {f"obs_p_{a}": v for a, v in zip(
        "xyz", (0.003 + 2e-4 * e) * n * (-1 if t > 200 else 1))})
    data = ds.create(table, method="flip", columns={"obs_p": {"units": "e/Å^2", "components": list("xyz")}})
    series = data.select(field_direction="011")
    grid = differential_susceptibility(series, series.observable("p"), ResponseSettings(**NARROW))
    assert np.all(grid["epsilon_trace_over_3"].values > 1.0)


def test_piezoelectric_components_recover_a_known_tensor():
    rng = np.random.default_rng(1)
    d = rng.normal(size=(3, 6)) * 1e-6  # strain per MV/m (Voigt, engineering shears)
    def strain(n, t, e):
        voigt = n @ d * e
        voigt[3:] /= 2.0  # store tensor shears
        return {f"obs_strain_{c}": v for c, v in zip(STRAIN, voigt)}
    data = ds.create(linear_dataset(strain), method="linear",
                     columns={"obs_strain": {"units": "1", "components": list(STRAIN)}})
    components = piezoelectric_components(data, ResponseSettings(**NARROW))
    for index, component in enumerate(STRAIN):
        for i in range(3):
            interior = components[component][str(i + 1)].values[30:70, 30:70]
            np.testing.assert_allclose(interior, d[i, index] * 1e6, atol=1e-9 * abs(d).max() * 1e6)


def test_field_aligned_strain_invariants():
    def uniaxial(n, t, e):
        tensor = 0.01 * np.outer(n, n) + 0.002 * (np.eye(3) - np.outer(n, n))
        return {f"obs_strain_{c}": tensor[int(c[0]) - 1, int(c[1]) - 1] for c in STRAIN}
    data = ds.create(linear_dataset(uniaxial).head(len(DIRECTIONS) * 3), method="u",
                     columns={"obs_strain": {"units": "1", "components": list(STRAIN)}})
    aligned = field_aligned_strain(data)
    np.testing.assert_allclose(aligned["strain_parallel"], 0.01)
    np.testing.assert_allclose(aligned["strain_transverse_mean"], 0.002)
    np.testing.assert_allclose(aligned["strain_parallel_transverse_shear"], 0.0, atol=1e-15)
    np.testing.assert_allclose(aligned["strain_transverse_deviatoric"], 0.0, atol=1e-15)


def test_widom_ridge_follows_the_maximum():
    temperature, field = np.linspace(100, 300, 201), np.linspace(0, 20, 41)
    peak = 180.0 + 3.0 * field
    values = np.exp(-((temperature[None, :] - peak[:, None]) / 10.0) ** 2)
    ridge_t, ridge_e = widom_ridge(ResponseGrid(temperature, field, values), sigma=0)
    np.testing.assert_allclose(ridge_t, 180.0 + 3.0 * ridge_e, atol=1.0)


def test_response_axes_are_shared_by_all_directions():
    table = linear_dataset(lambda n, t, e: {"obs_q": t})
    data = ds.create(table, method="q", columns={"obs_q": {"units": "1"}})
    t, e = response_axes(data, ResponseSettings(grid_size=11, field_limits=(-0.5, 20.5)))
    assert t[0] == 100.0 and t[-1] == 300.0 and e[0] == -0.5 and e[-1] == 20.5


def test_finite_field_dielectric_maximum_reports_aligned_polarization():
    rows = []
    for temperature in (100.0, 200.0, 300.0):
        for field in (0.0, 1.0, 2.0):
            row = {"temperature": temperature, "field": field, "field_direction": "001",
                   "branch": "equilibrium"}
            row.update({f"obs_p_{axis}": value for axis, value in zip("xyz", (0.0, 0.0, -0.01 * field))})
            response = 10.0 if (temperature, field) == (200.0, 1.0) else 1.0
            row.update({f"obs_eps_{component}": value for component, value in zip(
                ("xx", "yy", "zz", "xy", "xz", "yz"), (1.0, 1.0, response, 0.0, 0.0, 0.0))})
            rows.append(row)
    data = ds.create(pd.DataFrame(rows), method="peak", columns={
        "obs_p": {"units": "e/Å^2", "components": list("xyz")},
        "obs_eps": {"units": "1", "components": ["xx", "yy", "zz", "xy", "xz", "yz"]},
    })
    peak = finite_field_dielectric_maximum(data, polarization="p", dielectric="eps")
    assert peak.temperature == 200.0 and peak.field == 1.0
    assert peak.dielectric == 10.0 and peak.polarization == 0.01


def run(command, *args):
    result = subprocess.run(
        [sys.executable, "-m", f"fd2bec.thermophase.cli.{command}", *map(str, args)],
        capture_output=True, text=True, env={**__import__("os").environ, "MPLBACKEND": "Agg"})
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.parametrize("response", ["differential-dielectric", "strain", "strain-field-aligned",
                                      "strain-components"])
def test_plot_response_command(tmp_path, response):
    run("thermophase_md_observables", "-i", DATA / "snapshots_iter0.csv", "-o", tmp_path / "obs")
    output = tmp_path / f"{response}.pdf"
    run("thermophase_plot_response", "-i", tmp_path / "obs", "-o", output, "--response", response,
        "--response-grid-size", 60, "--temperature-limits", 65, 305, "--field-limits", -0.5, 20.5)
    assert output.stat().st_size > 0
    plotted = pd.read_csv(f"{output.with_suffix('')}.plotted.csv", dtype={"field_direction": str})
    assert len(plotted) == 135 and plotted.notna().all().all()
