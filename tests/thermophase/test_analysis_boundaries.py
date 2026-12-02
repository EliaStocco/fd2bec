"""Grids, phase maps and label-based boundaries on synthetic datasets only."""

import numpy as np
import pytest

from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.boundaries import extract_boundaries
from fd2bec.thermophase.analysis.grids import GridSettings, interpolate_fractions
from fd2bec.thermophase.analysis.phase_map import condition_summary, grid_table, phase_map
from fd2bec.thermophase.synthetic import toy_dataset

TWO_PHASES = dict(phases=("cubic", "tetragonal"), transitions=((300.0, 5.0),))
TEMPERATURES = np.arange(200.0, 401.0, 10.0)
FIELDS = np.arange(0.0, 20.1, 2.5)


def two_phase(kind="fractions", width=8.0, directions=("001",)):
    return toy_dataset(TEMPERATURES, FIELDS, directions, kind=kind, width=width, **TWO_PHASES)


def test_grid_fractions_sum_to_one_and_match_conditions_without_smoothing():
    data = two_phase()
    settings = GridSettings(grid_size=21, smooth=False, mirror_field=False,
                            temperature_limits=(200.0, 400.0), field_limits=(0.0, 20.0))
    grid = interpolate_fractions(data, settings)
    np.testing.assert_allclose(np.nansum(grid.fractions, axis=-1)[grid.valid], 1.0)
    # Grid nodes that coincide with conditions reproduce the stored fractions.
    table = data.table
    row = table[(table["temperature"] == 300.0) & (table["field"] == 10.0)].index[0]
    i_t = int(np.argmin(abs(grid.temperature - 300.0)))
    i_e = int(np.argmin(abs(grid.field - 10.0)))
    np.testing.assert_allclose(
        grid.fractions[i_e, i_t], data.fractions().loc[row, grid.phases].to_numpy(), atol=1e-12
    )


def test_smoothing_preserves_unit_sum():
    grid = interpolate_fractions(toy_dataset(directions=("001",), unassigned=0.05), GridSettings(grid_size=60))
    np.testing.assert_allclose(np.nansum(grid.fractions, axis=-1)[grid.valid], 1.0, atol=1e-12)


@pytest.mark.parametrize("mirror", [False, True])
def test_known_straight_boundary_is_recovered(mirror):
    data = two_phase(width=4.0)
    settings = GridSettings(grid_size=200, mirror_field=mirror, smooth_sigma=3.0,
                            temperature_limits=(200.0, 400.0),
                            field_limits=(-20.0 if mirror else 0.0, 20.0))
    boundaries = extract_boundaries(data, settings)
    table = boundaries.table
    assert set(table["boundary_type"]) == {"label_based"}
    assert set(zip(table["phase_a"], table["phase_b"])) == {("cubic", "tetragonal")}
    # T_c(E) = 300 K + 5 K/(MV/m) * |E| (mirrored at negative field). Linear
    # interpolation of a 4 K-wide transition sampled every 10 K, plus smoothing
    # of the |E| kink when mirrored, limits the accuracy: require a median
    # error below 1 K and a maximum below a quarter of the 10 K sampling step.
    expected = 300.0 + 5.0 * np.abs(table["field"].to_numpy())
    error = np.abs(table["temperature"].to_numpy() - expected)
    assert np.median(error) < 1.0 and error.max() < 2.5


def test_mirrored_contour_pieces_are_not_joined():
    """Each polyline must be continuous: no jump longer than a few grid cells."""
    data = toy_dataset(directions=("001",))
    settings = GridSettings(grid_size=120, temperature_limits=(65.0, 470.0), field_limits=(-20.5, 20.5))
    boundaries = extract_boundaries(data, settings)
    cell = np.hypot(405.0 / 119, 41.0 / 119)
    for segment in boundaries.segments():
        steps = np.hypot(np.diff(segment["temperature"]), np.diff(segment["field"]))
        assert steps.max() < 3 * cell


@pytest.mark.parametrize("kind", ["labels", "free_energy"])
def test_boundaries_are_method_agnostic(kind):
    """Labels and free energies (no fractions stored) give identical label-based boundaries.

    (By default free-energy datasets give free-energy crossings: test_scp.py.)
    """
    settings = GridSettings(grid_size=80)
    reference = extract_boundaries(toy_dataset(kind="labels"), settings).table
    other = extract_boundaries(toy_dataset(kind=kind), settings, kind="label").table
    np.testing.assert_allclose(
        other[["temperature", "field"]].to_numpy(), reference[["temperature", "field"]].to_numpy()
    )


def test_heating_branch_refuses_mirroring():
    data = two_phase()
    data.table["branch"] = "heating"
    with pytest.raises(ValueError, match="only valid for equilibrium"):
        interpolate_fractions(data, GridSettings(grid_size=20))
    grid = interpolate_fractions(data, GridSettings(grid_size=20, mirror_field=False))
    assert grid.fractions.shape == (20, 20, 3)  # cubic, tetragonal, unassigned


def test_boundary_dataset_round_trips_with_source(tmp_path):
    data = toy_dataset()
    ds.write(data, tmp_path / "toy")
    boundaries = extract_boundaries(ds.read(tmp_path / "toy"), GridSettings(grid_size=60),
                                    source_path=tmp_path / "toy")
    assert boundaries.meta["source"]["method"] == "synthetic-fractions"
    assert len(boundaries.meta["source"]["sha256"]) == 64
    ds.write_boundaries(boundaries, tmp_path / "toy")
    back = ds.read_boundaries(tmp_path / "toy")
    assert set(back.table["field_direction"]) == {"001", "011", "111"}
    assert back.meta["settings"]["grid"]["grid_size"] == 60


def test_phase_map_and_tables():
    data = toy_dataset(directions=("011",))
    pmap = phase_map(data, GridSettings(grid_size=30))
    assert pmap.dominant.shape == (30, 30)
    assert np.all((pmap.confidence[pmap.grid.valid] > 0) & (pmap.confidence[pmap.grid.valid] <= 1))
    table = grid_table(pmap, field_direction="011")
    assert len(table) == 900 and table["field_direction"].eq("011").all()
    summary = condition_summary(data)
    assert {"dominant_phase", "dominant_fraction", "fraction_cubic"} <= set(summary.columns)


def test_boundaries_do_not_depend_on_row_order():
    """Delaunay triangulations of rectangular grids are ambiguous; a canonical
    point order keeps the interpolation independent of the CSV row order."""
    data = toy_dataset(directions=("011",), seed=4, unassigned=0.05)
    shuffled = ds.PhaseDiagramData(data.table.sample(frac=1.0, random_state=7).reset_index(drop=True),
                                   data.meta)
    settings = GridSettings(grid_size=90)
    np.testing.assert_array_equal(
        extract_boundaries(shuffled, settings).table[["temperature", "field"]].to_numpy(),
        extract_boundaries(data, settings).table[["temperature", "field"]].to_numpy(),
    )
