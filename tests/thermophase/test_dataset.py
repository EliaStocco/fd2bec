"""Tests of the human-readable phase-diagram format (fd2bec.thermophase.dataset)."""

import json

import numpy as np
import pandas as pd
import pytest

from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase import phases
from fd2bec.thermophase.synthetic import toy_dataset


def small_table():
    return pd.DataFrame(
        {
            "temperature": [100.0, 0.1 + 0.2, 300.0],
            "field": [0.0, 1.0 / 3.0, 2.5],
            "field_direction": ["001", "011", "111"],
            "branch": ["equilibrium"] * 3,
            "n_samples": [100, 100, 100],
            "fraction_cubic": [0.0, 0.25, 1.0],
            "fraction_tetragonal": [1.0, 0.75, 0.0],
            "fraction_unassigned": [0.0, 0.0, 0.0],
            "obs_polarization_x": [1e-17, np.nan, 2.0 / 7.0],
            "obs_polarization_y": [0.0, 0.0, 0.0],
            "obs_polarization_z": [0.0125, -1.5e-300, 1e300],
        }
    )


OBS = {"obs_polarization": {"units": "e/Å^2", "components": ["x", "y", "z"]}}


def make(table=None, **kwargs):
    kwargs.setdefault("method", "test")
    kwargs.setdefault("phases", ["cubic", "tetragonal", "unassigned"])
    kwargs.setdefault("columns", OBS)
    return ds.create(small_table() if table is None else table, **kwargs)


# ---------------------------------------------------------------- round trip


def test_round_trip_is_bit_exact(tmp_path):
    data = make()
    ds.write(data, tmp_path / "run")
    back = ds.read(tmp_path / "run")
    pd.testing.assert_frame_equal(back.table, data.table, check_exact=True)
    assert back.meta == data.meta
    # Exact float equality, including values that %.6g-style output would round.
    np.testing.assert_array_equal(
        back.observable("polarization"), data.observable("polarization")
    )


def test_files_are_human_readable(tmp_path):
    csv_path, meta_path = ds.write(make(), tmp_path / "run")
    assert csv_path.name == "run.conditions.csv" and meta_path.name == "run.meta.json"
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("temperature,field,field_direction,branch,field_vector_x")
    # Leading zeros of the direction survive, shortest round-trip floats are used,
    # and a missing value is an empty field.
    assert ",011," in lines[2] and "0.30000000000000004" in lines[2]
    assert ",," in lines[2]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["schema"] == "phase-diagram-dataset/1"
    assert meta["columns"]["obs_polarization"]["units"] == "e/Å^2"


@pytest.mark.parametrize("name", ["run", "run.conditions.csv", "run.meta.json"])
def test_read_accepts_stem_or_either_file(tmp_path, name):
    ds.write(make(), tmp_path / "run")
    assert len(ds.read(tmp_path / name).table) == 3


def test_field_vectors_are_derived_from_direction_labels():
    data = make()
    np.testing.assert_allclose(
        data.table[list(ds.FIELD_VECTOR_COLUMNS)].to_numpy(),
        [[0, 0, 1], [0, 2**-0.5, 2**-0.5], [3**-0.5] * 3],
    )


# ------------------------------------------------------------- validation


def broken(mutate):
    data = make().copy()
    mutate(data)
    return ds.problems(data)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.table.__setitem__("fraction_cubic", [0.0, 0.5, 1.0]), "sum to 1"),
        (lambda d: d.table.__setitem__("field_direction", [1, 11, 111]), "leading zeros"),
        (lambda d: d.meta["columns"]["obs_polarization"].pop("units"), "has no 'units'"),
        (lambda d: d.meta.__setitem__("phases", ["cubic", "tetragonal", "amorphous"]), "Unknown phase"),
        (lambda d: d.meta.__setitem__("schema", "phase-diagram-dataset/2"), "major version 2"),
        (lambda d: d.table.__setitem__("extra", 1.0), "not declared"),
        (lambda d: setattr(d, "table", d.table.drop(columns="obs_polarization_y")),
         "missing from the CSV"),
        (
            lambda d: d.meta["columns"]["obs_polarization"].__setitem__("components", ["x", "y"]),
            "obs_polarization_z' is not declared",
        ),
        (lambda d: d.table.__setitem__("branch", ["equilibrium", "warming", "cooling"]), "'branch'"),
        (lambda d: d.table.__setitem__("field", [0.0, -1.0, 2.5]), "non-negative"),
        (lambda d: d.table.__setitem__("temperature", [100.0, 100.0, 100.0]) or
         d.table.__setitem__("field", [0.0, 0.0, 0.0]) or
         d.table.__setitem__("field_direction", ["001"] * 3), "repeated condition"),
        (lambda d: d.table.__setitem__("field_vector_z", [0.5, 0.5, 0.5]), "unit vectors"),
        (lambda d: setattr(d, "table", d.table.drop(columns="n_samples")) or
         d.meta["columns"].pop("n_samples"), "'n_samples' is required"),
        (lambda d: d.meta["columns"]["temperature"].__setitem__("units", "C"), "units 'K'"),
        (lambda d: d.meta.pop("provenance"), "'provenance'"),
    ],
)
def test_every_rule_is_enforced(mutate, message):
    found = broken(mutate)
    assert any(message in problem for problem in found), found


def test_vector_must_match_direction_label():
    data = make().copy()
    data.table.loc[0, ["field_vector_x", "field_vector_z"]] = [1.0, 0.0]
    assert any("does not match field_direction '001'" in p for p in ds.problems(data))


def test_write_refuses_invalid_and_read_reports_rules(tmp_path):
    data = make().copy()
    data.table["fraction_cubic"] = [0.0, 0.5, 1.0]
    with pytest.raises(ds.DatasetError, match="sum to 1"):
        ds.write(data, tmp_path / "bad")
    ds.write(make(), tmp_path / "run")
    csv_path = tmp_path / "run.conditions.csv"
    csv_path.write_text(csv_path.read_text().replace(",011,", ",11,"), encoding="utf-8")
    # "11" is still text after reading, but it is not a three-index Miller label.
    with pytest.raises(ds.DatasetError, match="three Miller indices"):
        ds.read(tmp_path / "run")


def test_unknown_major_version_is_rejected_on_read(tmp_path):
    _, meta_path = ds.write(make(), tmp_path / "run")
    meta = json.loads(meta_path.read_text())
    meta["schema"] = "phase-diagram-dataset/7"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ds.DatasetError, match="is not 'phase-diagram-dataset/1'"):
        ds.read(tmp_path / "run")


def test_observables_only_dataset_is_valid():
    table = small_table().drop(
        columns=["n_samples", "fraction_cubic", "fraction_tetragonal", "fraction_unassigned"]
    )
    data = ds.create(table, method="md-observables", columns=OBS)
    assert not data.has_phase_information and data.phases == []


# --------------------------------------------------------- phase information


@pytest.mark.parametrize("kind", ["fractions", "labels", "free_energy"])
def test_every_kind_of_phase_information_yields_fractions(kind):
    data = toy_dataset(kind=kind)
    fractions = data.fractions()
    assert list(fractions.columns) == data.phases
    np.testing.assert_allclose(fractions.sum(axis=1), 1.0)


def test_labels_and_free_energies_agree_with_fraction_maximum():
    labels = toy_dataset(kind="labels").fractions()
    energies = toy_dataset(kind="free_energy").fractions()
    fractions = toy_dataset(kind="fractions").fractions().drop(columns="unassigned")
    pd.testing.assert_frame_equal(labels, energies)
    assert (fractions.idxmax(axis=1) == labels.idxmax(axis=1)).all()


def test_noisy_fractions_remain_valid():
    data = toy_dataset(kind="fractions", unassigned=0.1, seed=3)
    assert data.fractions()["unassigned"].between(0, 1).all()


# ----------------------------------------------------------- concat / merge


def test_concat_stacks_iterations_and_rejects_duplicates():
    first = toy_dataset(temperatures=[100.0, 200.0])
    second = toy_dataset(temperatures=[300.0])
    assert len(ds.concat([first, second]).table) == len(first.table) + len(second.table)
    with pytest.raises(ds.DatasetError, match="repeated condition"):
        ds.concat([first, first])


def test_merge_joins_phase_information_and_observables():
    fractions = toy_dataset(polarization=False)
    observables = toy_dataset(polarization=True)
    observables = ds.PhaseDiagramData(
        observables.table.drop(columns=[c for c in observables.table if c.startswith("fraction_")]
                               + ["n_samples"]),
        {**observables.meta, "phases": [],
         "columns": {k: v for k, v in observables.columns.items()
                     if not k.startswith("fraction_") and k != "n_samples"}},
    )
    ds.validate(observables)
    merged = ds.merge([fractions, observables])
    assert merged.has_fractions and "polarization" in merged.observables()
    with pytest.raises(ds.DatasetError, match="same set of conditions"):
        ds.merge([fractions, observables.select(field_direction="001")])
    with pytest.raises(ds.DatasetError, match="more than one dataset carries phase"):
        ds.merge([fractions, fractions])


# --------------------------------------------------------------- boundaries


def boundary_table():
    return pd.DataFrame(
        {
            "segment": [0, 0, 0, 1, 1],
            "vertex": [0, 1, 2, 0, 1],
            "temperature": [400.0, 410.0, 1.0 / 3.0, 280.0, 290.0],
            "field": [0.0, 1.0, 2.0, 0.0, 2.0],
            "field_direction": ["001"] * 5,
            "branch": ["equilibrium"] * 5,
            "phase_a": ["cubic"] * 3 + ["tetragonal"] * 2,
            "phase_b": ["tetragonal"] * 3 + ["orthorhombic"] * 2,
            "boundary_type": ["label_based"] * 5,
        }
    )


def test_boundaries_round_trip(tmp_path):
    data = ds.create_boundaries(boundary_table(), settings={"smooth": True})
    csv_path, meta_path = ds.write_boundaries(data, tmp_path / "run")
    assert csv_path.name == "run.boundaries.csv" and meta_path.name == "run.boundaries.meta.json"
    back = ds.read_boundaries(tmp_path / "run")
    pd.testing.assert_frame_equal(back.table, data.table, check_exact=True)
    assert [len(s) for s in back.segments()] == [3, 2]


def test_empty_boundaries_are_valid(tmp_path):
    data = ds.create_boundaries(pd.DataFrame())
    ds.write_boundaries(data, tmp_path / "none")
    assert ds.read_boundaries(tmp_path / "none").table.empty


@pytest.mark.parametrize(
    "column, value, message",
    [
        ("boundary_type", "guess", "'boundary_type'"),
        ("phase_b", "cubic", "must differ"),
        ("vertex", 5, "numbered 0..n-1"),
        ("phase_a", "liquid", "unknown phase"),
    ],
)
def test_boundary_rules(column, value, message):
    table = boundary_table()
    table.loc[0, column] = value
    with pytest.raises(ds.DatasetError, match=message):
        ds.create_boundaries(table)


# -------------------------------------------------------------------- phases


def test_phase_vocabulary():
    assert phases.ordered(["unassigned", "rhombohedral", "cubic"]) == [
        "cubic", "rhombohedral", "unassigned"
    ]
    assert phases.physical(["unassigned", "cubic"]) == ["cubic"]
    assert set(phases.PHASE_DEFINITIONS) == set(phases.PHASES) == set(phases.SHORT_LABELS)
    with pytest.raises(ValueError, match="Unknown phase"):
        phases.check_phases(["cubic", "monoclinic"])


@pytest.mark.parametrize(
    "label, expected",
    [("001", [0, 0, 1]), ("1-10", [2**-0.5, -(2**-0.5), 0]), ("11", None), ("000", None), ("1", None)],
)
def test_direction_labels_are_three_miller_indices(label, expected):
    vector = ds.direction_vector(label)
    if expected is None:
        assert vector is None
    else:
        np.testing.assert_allclose(vector, expected)


def test_merge_matches_conditions_up_to_last_bit_differences():
    fractions = toy_dataset(polarization=False)
    observables = toy_dataset(polarization=True)
    table = observables.table.drop(columns=[c for c in observables.table if c.startswith("fraction_")]
                                   + ["n_samples"])
    table["field"] = table["field"] * (1 + 1e-15)  # e.g. a different parser or unit conversion
    columns = {k: v for k, v in observables.columns.items() if k.startswith("obs_")}
    merged = ds.merge([fractions, ds.create(table, method="obs", columns=columns)])
    assert list(merged.table.columns[:4]) == list(ds.KEY_COLUMNS)
    assert len(merged.table) == len(fractions.table)
    assert set(merged.table["field"]) == set(fractions.table["field"])  # exact values of the first
    assert "polarization" in merged.observables() and merged.has_fractions
