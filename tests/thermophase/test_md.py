"""MD producer: snapshot reading, lattice and polarization descriptors (analytic tests)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fd2bec.thermophase.md import io as md_io
from fd2bec.thermophase.md.features import derive_features, needs_hencky
from fd2bec.thermophase.md.lattice import (
    add_lattice_invariants,
    hencky_invariants,
    hencky_strain,
    lattice_distortion,
    metric_from_cell,
    smooth_three_value_equality,
)
from fd2bec.thermophase.md.polarization import direction_invariants

DATA = Path(__file__).resolve().parent / "data"


def cells(*rows):
    return pd.DataFrame(rows, columns=["a", "b", "c", "alpha", "beta", "gamma"])


# -------------------------------------------------------------------- lattice


def test_cubic_cells_have_zero_distortion():
    metric = metric_from_cell(cells((4.0, 4.0, 4.0, 90, 90, 90), (40.0, 40.0, 40.0, 90, 90, 90)))
    np.testing.assert_allclose(lattice_distortion(metric), 0.0, atol=1e-15)


@pytest.mark.parametrize("ratio", [1.01, 1.05, 0.97])
def test_tetragonal_distortion_closed_form(ratio):
    metric = metric_from_cell(cells((4.0, 4.0, 4.0 * ratio, 90, 90, 90)))
    np.testing.assert_allclose(lattice_distortion(metric), np.sqrt(6) / 3 * abs(np.log(ratio)))


@pytest.mark.parametrize("alpha", [89.5, 89.9, 90.3])
def test_rhombohedral_distortion_closed_form(alpha):
    cosine = np.cos(np.deg2rad(alpha))
    metric = metric_from_cell(cells((4.0, 4.0, 4.0, alpha, alpha, alpha)))
    expected = abs(np.log(1 + 2 * cosine) - np.log(1 - cosine)) / np.sqrt(6)
    np.testing.assert_allclose(lattice_distortion(metric), expected, rtol=1e-12)


def test_distortion_is_invariant_under_relabelling_the_axes():
    # Swapping a and c also swaps alpha (b–c) and gamma (a–b).
    original = cells((4.0, 4.1, 4.3, 89.0, 90.5, 91.0))
    permuted = cells((4.3, 4.1, 4.0, 91.0, 90.5, 89.0))
    np.testing.assert_allclose(
        lattice_distortion(metric_from_cell(permuted)), lattice_distortion(metric_from_cell(original))
    )


def test_hencky_strain_relative_to_itself_and_to_isotropic_scaling():
    metric = metric_from_cell(cells((4.0, 4.1, 4.3, 89.0, 90.5, 91.0)))
    np.testing.assert_allclose(hencky_strain(metric, metric[0]), 0.0, atol=1e-14)
    scaled = metric * 1.02**2
    invariants = hencky_invariants(hencky_strain(scaled, metric[0]))
    np.testing.assert_allclose(invariants["hencky_volume_strain"], 3 * np.log(1.02) / np.sqrt(3))
    np.testing.assert_allclose(invariants["hencky_deviatoric_norm"], 0.0, atol=1e-14)


def test_equality_scores():
    scores = smooth_three_value_equality(
        np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 2.0], [1.0, 2.0, 3.0]]), 0.005, relative=True
    )
    np.testing.assert_allclose(scores, [2.0, 1.0, 0.0], atol=1e-12)


def test_add_lattice_invariants_columns():
    result = add_lattice_invariants(cells((4.0, 4.0, 4.04, 90, 90, 90)), reference_metric=np.eye(3) * 16)
    for name in ("lattice_anisotropy", "lattice_distortion", "equal_length_score",
                 "equal_angle_score", "hencky_volume_strain", "hencky_deviatoric_norm"):
        assert name in result


# --------------------------------------------------------------- polarization


@pytest.mark.parametrize(
    "vector, q_max", [([0, 0, 2], 1.0), ([0, 1, -1], 0.5), ([1, -1, 1], 1 / 3)]
)
def test_direction_invariants_of_high_symmetry_directions(vector, q_max):
    result = direction_invariants(np.array([vector], dtype=float))
    np.testing.assert_allclose(result["polarization_direction_max"], q_max)


def test_monoclinic_ma_mb_sign_convention():
    result = direction_invariants(np.array([[1.0, 1.0, 2.0], [2.0, 2.0, 1.0], [0.0, 0.0, 0.0]]))
    coordinate = result["polarization_ma_mb_coordinate"]
    assert coordinate[0] > 0 > coordinate[1]  # [uuv], u<v is M_A; u>v is M_B
    assert np.isnan(coordinate[2])  # P = 0 has no direction


# --------------------------------------------------------------------- io


@pytest.mark.parametrize(
    "value, label", [(1, "001"), (11, "011"), ("111", "111"), (1.0, "001"), ("1-10", "1-10")]
)
def test_direction_labels(value, label):
    assert md_io.direction_label(value) == label


def test_direction_label_rejects_garbage():
    with pytest.raises(ValueError):
        md_io.direction_label("x1")


def test_condition_columns_use_mv_per_m():
    snapshots = md_io.read_snapshot_tables([DATA / "snapshots_iter0.csv"])
    conditions = md_io.condition_columns(snapshots)
    assert set(conditions["field_direction"]) == {"001", "011", "111"}
    np.testing.assert_allclose(sorted(conditions["field"].unique()), [0, 5, 10, 15, 20])
    assert (conditions["branch"] == "equilibrium").all()


def test_read_snapshot_tables_keeps_first_schema(tmp_path):
    first = pd.read_csv(DATA / "snapshots_iter1.csv")
    extra = first.assign(source_npz="x")
    extra.to_csv(tmp_path / "b.csv", index=False)
    combined = md_io.read_snapshot_tables([DATA / "snapshots_iter1.csv", tmp_path / "b.csv"])
    assert list(combined.columns) == list(first.columns) and len(combined) == 2 * len(first)
    first.drop(columns="gamma").to_csv(tmp_path / "c.csv", index=False)
    with pytest.raises(ValueError, match="gamma"):
        md_io.read_snapshot_tables([DATA / "snapshots_iter1.csv", tmp_path / "c.csv"])


def test_reduce_columns_preserves_values(tmp_path):
    source = tmp_path / "wide.csv"
    pd.read_csv(DATA / "snapshots_iter1.csv").assign(extra=1).to_csv(source, index=False)
    assert md_io.reduce_columns(source, tmp_path / "narrow.csv") == 80
    narrow = (tmp_path / "narrow.csv").read_text().splitlines()
    assert narrow[0].split(",") == list(md_io.SNAPSHOT_COLUMNS)
    original = (DATA / "snapshots_iter1.csv").read_text().splitlines()
    assert narrow[1] == original[1]  # identical text, not re-formatted floats


# ----------------------------------------------------------------- features


def test_derive_features_on_fixture():
    snapshots = md_io.read_snapshot_tables([DATA / "snapshots_iter0.csv"])
    features = derive_features(snapshots, hencky=True)
    for name in ("polarization_2", "polarization_without_oxn_2", "polarization_with_oxn_2",
                 "lattice_distortion", "polarization_direction_max", "hencky_deviatoric_norm"):
        assert np.isfinite(features[name]).all(), name
    # Without oxidation numbers is the default convention.
    np.testing.assert_array_equal(features["polarization_2"], features["polarization_without_oxn_2"])
    assert needs_hencky(["lattice_distortion", "hencky_volume_strain"])
    assert not needs_hencky(["lattice_distortion"])
