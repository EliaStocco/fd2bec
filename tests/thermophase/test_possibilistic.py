"""Possibilistic memberships to fixed reference clusters."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fd2bec.thermophase.clustering.possibilistic import (
    PossibilisticModel,
    by_condition,
    fit_reference,
    membership_from_distance,
    membership_table,
)

DATA = Path(__file__).resolve().parent / "data"


def two_clusters(seed=0, n=400):
    rng = np.random.default_rng(seed)
    a = rng.normal([0.0, 0.0], [1.0, 0.2], size=(n, 2))  # elongated along x
    b = rng.normal([6.0, 0.0], [0.3, 0.3], size=(n, 2))
    noise = rng.uniform(-3, 9, size=(20, 2))
    x = np.vstack([a, b, noise])
    labels = np.r_[np.zeros(n, int), np.ones(n, int), -np.ones(20, int)]
    return x, labels


def test_membership_formula():
    eta = np.array([2.0])
    for m in (1.5, 2.0, 3.0):
        u = membership_from_distance(np.array([[0.0], [2.0], [1e12]]), eta, m)
        np.testing.assert_allclose(u[:, 0], [1.0, 0.5, 0.0], atol=1e-5)
    with pytest.raises(ValueError):
        membership_from_distance(np.zeros((1, 1)), eta, 1.0)


def test_memberships_are_possibilistic():
    x, labels = two_clusters()
    model = fit_reference(x, labels, features=["x", "y"], names={0: "a", 1: "b"})
    assert model.clusters == [0, 1] and model.names == ["a", "b"]
    # Mahalanobis: mean squared distance of the members is the number of features.
    np.testing.assert_allclose(model.eta, [2.0, 2.0], rtol=1e-6)
    probes = np.array([model.centers[0], model.centers[1], [3.0, 0.0], [3.0, 50.0]])
    u = model.memberships(probes)
    assert np.all((u >= 0) & (u <= 1))
    np.testing.assert_allclose(u[0, 0], 1.0) and np.testing.assert_allclose(u[1, 1], 1.0)
    assert u[3].max() < 1e-3                    # far from both: belongs to neither
    assert abs(u[2].sum() - 1.0) > 0.05         # no sum-to-one constraint


def test_mahalanobis_follows_cluster_shape():
    x, labels = two_clusters()
    model = fit_reference(x, labels, features=["x", "y"])
    along, across = model.memberships(np.array([[1.0, 0.0], [0.0, 1.0]]))[:, 0]
    assert along > 0.5 > across  # 1 unit = 1 sigma along the long axis, 5 sigma across
    euclid = fit_reference(x, labels, features=["x", "y"], metric="euclidean")
    np.testing.assert_allclose(euclid.norms, np.broadcast_to(np.eye(2), (2, 2, 2)))
    assert euclid.eta[0] > euclid.eta[1]  # eta carries the cluster size


def test_scaling_invariance_and_round_trip(tmp_path):
    x, labels = two_clusters()
    plain = fit_reference(x, labels, features=["x", "y"])
    scaled = fit_reference(x, labels, features=["x", "y"], scale_center=np.array([1.0, -2.0]),
                           scale=np.array([3.0, 0.1]))
    probes = np.random.default_rng(1).uniform(-3, 9, size=(50, 2))
    np.testing.assert_allclose(plain.memberships(probes), scaled.memberships(probes), rtol=1e-5)
    loaded = PossibilisticModel.load(scaled.save(tmp_path / "model.json"))
    np.testing.assert_allclose(loaded.memberships(probes), scaled.memberships(probes))


def test_noise_and_excluded_labels_give_no_prototype():
    x, labels = two_clusters()
    model = fit_reference(x, labels, features=["x", "y"], exclude=(-1, 1))
    assert model.clusters == [0]
    with pytest.raises(ValueError, match="No reference cluster"):
        fit_reference(x, labels, features=["x", "y"], exclude=(-1, 0, 1))


def test_by_condition_statistics():
    x, labels = two_clusters(n=50)
    model = fit_reference(x, labels, features=["x", "y"], names={0: "a", 1: "b"})
    table = membership_table(model, x)
    table["temperature"] = np.where(labels == 0, 100.0, 200.0)
    table["field"], table["field_direction"], table["branch"] = 0.0, "001", "equilibrium"
    summary = by_condition(table, model.names)
    assert list(summary["n_snapshots"]) == [50, 70]
    low = summary.iloc[0]
    assert low["membership_a_mean"] > 0.5 > low["membership_b_mean"]
    assert set(table["most_typical"]) == {"a", "b"}


def test_cli(tmp_path):
    snapshots = DATA / "snapshots_iter0.csv"
    settings = {"features": ["polarization_without_oxn_2", "lattice_distortion"]}
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    frame = pd.read_csv(snapshots)
    run = [sys.executable, "-m", "fd2bec.thermophase.cli.thermophase_cluster_train", "-i", snapshots,
           "-o", tmp_path / "hdb", "--settings", tmp_path / "settings.json"]
    subprocess.run(list(map(str, run)), check=True, capture_output=True)
    run = [sys.executable, "-m", "fd2bec.thermophase.cli.thermophase_cluster_possibilistic",
           "-i", snapshots, "-r", tmp_path / "hdb" / "assignments.csv", "-o", tmp_path / "pcm",
           "--settings", tmp_path / "settings.json"]
    result = subprocess.run(list(map(str, run)), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    table = pd.read_csv(tmp_path / "pcm" / "memberships.csv")
    assert len(table) == len(frame)
    u = table.filter(like="membership_").to_numpy()
    assert u.shape[1] >= 1 and np.all((u >= 0) & (u <= 1))
    assert (tmp_path / "pcm" / "memberships_by_condition.csv").stat().st_size > 0
