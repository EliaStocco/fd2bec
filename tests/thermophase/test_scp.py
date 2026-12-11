"""Tests of the SCP producer and of free-energy boundaries (any method)."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.boundaries import extract_boundaries
from fd2bec.thermophase.analysis.free_energy import free_energy_boundaries
from fd2bec.thermophase.analysis.grids import GridSettings
from fd2bec.thermophase.scp.results import (
    FIELD_COUPLING_EV,
    add_field_coupling,
    canonical_phase,
    normalize_results,
    read_results,
)
from fd2bec.thermophase.scp.to_dataset import best_solutions, results_to_dataset
from fd2bec.thermophase.synthetic import TOY_TRANSITIONS, toy_dataset, toy_scp_results

TEMPERATURES = tuple(np.arange(80.0, 461.0, 20.0))
FIELDS = (0.0, 2.5, 5.0, 10.0, 15.0, 20.0)


def _row(**values):
    base = {"temperature": 300.0, "field": 0.0, "field_direction": "001", "phase": "T",
            "free_energy": 0.0, "converged": True}
    base.update(values)
    return base


def test_normalization_and_aliases():
    table = pd.DataFrame([_row(field_direction=1, phase="R3m", converged="1"),
                          _row(phase="cubic", converged="false", free_energy=np.nan)])
    result = normalize_results(table)
    assert list(result["field_direction"]) == ["001", "001"]
    assert list(result["phase"]) == ["rhombohedral", "cubic"]
    assert list(result["final_phase"]) == ["rhombohedral", "cubic"]
    assert list(result["converged"]) == [True, False]
    assert result["stable"].all() and set(result["branch"]) == {"equilibrium"}
    assert canonical_phase("M_A") == "monoclinic_MA"
    with pytest.raises(ValueError):
        canonical_phase("hexagonal")


def test_field_intensity_needs_a_factor():
    table = pd.DataFrame([_row()]).drop(columns="field").assign(field_intensity=0.01)
    with pytest.raises(KeyError):
        normalize_results(table)
    assert normalize_results(table, field_to_mv_per_m=500.0)["field"].iloc[0] == pytest.approx(5.0)


@pytest.mark.parametrize("bad", [{"converged": "maybe"}, {"temperature": -1.0}, {"field": -1.0},
                                 {"free_energy": np.nan}, {"branch": "sideways"}])
def test_invalid_rows_are_rejected(bad):
    with pytest.raises(ValueError):
        normalize_results(pd.DataFrame([_row(**bad)]))


def test_missing_columns_are_rejected():
    with pytest.raises(KeyError):
        normalize_results(pd.DataFrame([_row()]).drop(columns="converged"))
    with pytest.raises(KeyError):
        normalize_results(pd.DataFrame([_row(polarization_x=0.1)]))


def test_field_coupling():
    table = normalize_results(pd.DataFrame([_row(field=10.0, field_direction="111", free_energy=1.0,
                                                 volume=64.0, polarization_x=0.02,
                                                 polarization_y=0.02, polarization_z=0.02)]))
    coupled = add_field_coupling(table, energy_scale=1000.0)
    e_dot_p = 10.0 / np.sqrt(3.0) * 0.02 * 3
    expected = 1.0 - e_dot_p * 64.0 * FIELD_COUPLING_EV * 1000.0
    assert coupled["free_energy"].iloc[0] == pytest.approx(expected)
    assert table["free_energy"].iloc[0] == 1.0  # the input is not modified
    # Unit check: 1 MV/m × 1 e/Å² × 1 Å³ = 1e6 V/m × 1e-10 m × e = 1e-4 eV.
    assert FIELD_COUPLING_EV == pytest.approx(1e6 * 1e-10)


def test_best_solutions_counts_the_reached_phase():
    table = normalize_results(pd.DataFrame([
        _row(phase="T", final_phase="T", free_energy=-1.0),
        _row(phase="O", final_phase="T", free_energy=-1.5),   # relaxed into T, lower
        _row(phase="C", free_energy=0.0, stable=False),       # unstable: ignored by default
        _row(phase="R", free_energy=np.nan, converged=False),
    ]))
    best = best_solutions(table)
    assert list(best["final_phase"]) == ["tetragonal"]
    assert best["free_energy"].iloc[0] == -1.5
    assert set(best_solutions(table, require_stable=False)["final_phase"]) == {"tetragonal", "cubic"}


def test_results_to_dataset_and_dropped_conditions():
    table = normalize_results(pd.DataFrame([
        _row(phase="T", free_energy=-1.0, polarization_x=0.0, polarization_y=0.0,
             polarization_z=0.03, volume=64.0),
        _row(phase="C", free_energy=0.5, polarization_x=0.0, polarization_y=0.0,
             polarization_z=0.0, volume=63.0),
        _row(temperature=400.0, phase="C", converged=False, free_energy=np.nan,
             polarization_x=0.0, polarization_y=0.0, polarization_z=0.0, volume=63.0),
    ]))
    data, dropped = results_to_dataset(table, energy_units="meV/f.u.", material="toy")
    assert list(dropped["temperature"]) == [400.0]
    assert data.phases == ["cubic", "tetragonal"]
    row = data.table.iloc[0]
    assert row["free_energy_tetragonal"] == -1.0 and row["free_energy_cubic"] == 0.5
    assert row["obs_free_energy"] == -1.0 and row["obs_free_energy_gap"] == 1.5
    assert row["obs_polarization_z"] == 0.03 and row["obs_volume"] == 64.0
    assert data.columns["free_energy_cubic"]["units"] == "meV/f.u."
    assert data.columns["obs_free_energy"]["units"] == "meV/f.u."


def test_toy_results_round_trip(tmp_path):
    results = toy_scp_results(TEMPERATURES, FIELDS, collapse_every=7)
    results.to_csv(tmp_path / "scp.csv", index=False)
    data, dropped = results_to_dataset(read_results([tmp_path / "scp.csv"]), energy_units="meV/f.u.")
    assert dropped.empty
    assert len(data.table) == len(TEMPERATURES) * len(FIELDS) * 3
    # The equilibrium phase is always found: a collapsed run reaches it too.
    toy = toy_dataset(TEMPERATURES, FIELDS, kind="free_energy")
    merged = data.table.merge(toy.table, on=["temperature", "field", "field_direction"])
    lowest = merged[[c + "_y" for c in data.table if c.startswith(ds.FREE_ENERGY_PREFIX)]].min(axis=1)
    assert np.allclose(merged["obs_free_energy"], lowest)


def test_conditions_where_every_usable_run_failed_are_dropped():
    results = normalize_results(toy_scp_results(TEMPERATURES, FIELDS, failure_every=11))
    data, dropped = results_to_dataset(results, energy_units="meV/f.u.")
    assert not dropped.empty
    assert len(data.table) + len(dropped) == len(TEMPERATURES) * len(FIELDS) * 3
    usable = results[results["converged"] & results["stable"]]
    keys = ["temperature", "field", "field_direction", "branch"]
    assert dropped.merge(usable[keys], on=keys).empty


def _crossing_errors(boundaries, transitions=TOY_TRANSITIONS):
    """Distance in K of crossing vertices from the nearest toy transition line."""
    table = boundaries.table[boundaries.table["boundary_type"] == "free_energy_crossing"]
    assert not table.empty
    lines = np.array([t + s * np.abs(table["field"].to_numpy(float)) for t, s in transitions])
    return np.min(np.abs(lines - table["temperature"].to_numpy(float)), axis=0)


@pytest.mark.parametrize("collapse_every, failure_every", [(0, 0), (7, 0), (0, 13)])
def test_crossings_lie_on_the_toy_transitions(collapse_every, failure_every):
    results = normalize_results(toy_scp_results(TEMPERATURES, FIELDS, collapse_every=collapse_every,
                                                failure_every=failure_every))
    data, _ = results_to_dataset(results, energy_units="meV/f.u.")
    boundaries = free_energy_boundaries(data, GridSettings(grid_size=120))
    # Linear free energies are interpolated exactly, mirrored at |E| (cusp kept).
    assert _crossing_errors(boundaries).max() < 1e-6
    assert set(boundaries.table["field"] < 0) == {True, False}


def test_metastability_limits_follow_the_window():
    window = 3.0
    data, _ = results_to_dataset(normalize_results(toy_scp_results(
        TEMPERATURES, FIELDS, metastability_window=window)), energy_units="meV/f.u.")
    boundaries = free_energy_boundaries(data, GridSettings(grid_size=120), metastability=True)
    spinodal = boundaries.table[boundaries.table["boundary_type"] == "spinodal"]
    assert not spinodal.empty and set(spinodal["phase_b"]) == {"unassigned"}
    # A phase stops existing 3 meV above equilibrium: 30 K from its transition
    # with k = 0.1 meV/K. The 0.5 contour of the existence indicator is within
    # half a triangle of that: half the temperature step (10 K) or half the
    # field step times the largest slope (5 MV/m × 6 K/(MV/m) / 2 = 15 K).
    lines = np.array([t + s * np.abs(spinodal["field"].to_numpy(float)) + d
                      for t, s in TOY_TRANSITIONS for d in (-30.0, 30.0)])
    error = np.min(np.abs(lines - spinodal["temperature"].to_numpy(float)), axis=0)
    assert error.max() <= 15.0 + 1e-6


def test_boundary_kind_dispatch():
    free = toy_dataset(kind="free_energy")
    fractions = toy_dataset(kind="fractions")
    kinds = lambda b: set(b.table["boundary_type"])  # noqa: E731
    assert kinds(extract_boundaries(free, GridSettings(grid_size=60))) == {"free_energy_crossing"}
    assert kinds(extract_boundaries(fractions, GridSettings(grid_size=60))) == {"label_based"}
    assert kinds(extract_boundaries(free, GridSettings(grid_size=60), kind="label")) == {"label_based"}
    with pytest.raises(ValueError):
        extract_boundaries(fractions, kind="free-energy")
    with pytest.raises(ValueError):
        extract_boundaries(free, kind="other")


def test_mirroring_non_equilibrium_free_energies_is_refused():
    data = toy_dataset(kind="free_energy", polarization=False)
    table = data.table.assign(branch="heating")
    heating = ds.create(table, method="test", phases=data.phases, free_energy_units="meV/f.u.")
    with pytest.raises(ValueError):
        free_energy_boundaries(heating)
    assert not free_energy_boundaries(heating, GridSettings(mirror_field=False)).table.empty


def _run(command, *args):
    result = subprocess.run([sys.executable, "-m", f"fd2bec.thermophase.cli.{command}", *map(str, args)],
                            capture_output=True, text=True,
                            env={**__import__("os").environ, "MPLBACKEND": "Agg"})
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_cli_end_to_end(tmp_path):
    results = toy_scp_results(TEMPERATURES, FIELDS)
    results["phase"] = results["phase"].map({"cubic": "C", "tetragonal": "T", "orthorhombic": "O",
                                             "rhombohedral": "R"})
    results["final_phase"] = results["phase"]
    results = results.rename(columns={"field": "field_intensity"})
    results["field_intensity"] /= 100.0
    results.loc[results.index[:4], "converged"] = False
    results.loc[results.index[:4], "free_energy"] = np.nan
    results.to_csv(tmp_path / "scp.csv", index=False)

    output = _run("thermophase_scp_to_dataset", "-i", tmp_path / "scp.csv", "-o", tmp_path / "scp",
                  "--energy-units", "meV/f.u.", "--field-to-mv-per-m", 100, "--material", "toy")
    assert "1 condition(s) without any usable solution" in output
    data = ds.read(tmp_path / "scp")
    assert data.method == "scp" and data.has_free_energies and not data.has_fractions
    assert data.table["field"].max() == pytest.approx(20.0)

    _run("thermophase_boundaries", "-i", tmp_path / "scp", "--grid-size", 80, "--metastability")
    types = set(ds.read_boundaries(tmp_path / "scp").table["boundary_type"])
    assert types == {"free_energy_crossing", "spinodal"}
    figure = tmp_path / "scp.pdf"
    _run("thermophase_plot_phase_diagram", "-i", tmp_path / "scp", "-o", figure, "--grid-size", 80,
         "--metastability")
    assert figure.stat().st_size > 0


def test_phase_present_on_a_single_field_line_is_not_extrapolated():
    """A phase known only at E = 0 (e.g. cubic polarized by any field) keeps its E = 0 values."""
    from fd2bec.thermophase.analysis.free_energy import energy_grids

    data = toy_dataset(TEMPERATURES, FIELDS, ("001",), kind="free_energy", polarization=False)
    table = data.table.copy()
    table.loc[table["field"] > 0, "free_energy_cubic"] = np.nan
    data = ds.create(table, method="test", phases=data.phases, free_energy_units="meV/f.u.")
    temperature, field, grids, _ = energy_grids(data, GridSettings(grid_size=81))
    zero = data.table[data.table["field"] == 0].set_index("temperature")["free_energy_cubic"]
    i = int(np.argmin(np.abs(field - 1.0)))
    finite = np.isfinite(grids["cubic"][i])
    assert finite.any()
    expected = np.interp(temperature[finite], zero.index.to_numpy(float), zero.to_numpy(float))
    assert np.allclose(grids["cubic"][i][finite], expected)
