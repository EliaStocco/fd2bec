"""HDBSCAN on robust-scaled snapshot features: fit, reuse, save.

Faithful port of the original ``train_hdbscan.py``:

* rows are valid when every clustering *and* display feature is finite;
* when training, at most ``analysis_rows`` valid rows are drawn with
  ``DataFrame.sample(random_state=random_state)``;
* features are scaled with ``RobustScaler`` and clustered with
  ``hdbscan.HDBSCAN(prediction_data=True)``; clusters are renumbered by
  descending zero-field temperature (:mod:`.relabel`);
* a saved model labels *all* valid rows of new data with
  ``hdbscan.approximate_predict`` and the saved renumbering.

The fitted model is stored as ``<stem>.joblib`` (binary, needed for
``approximate_predict``) together with ``<stem>.json``, a human-readable
description: features, scaler centre and scale, hyperparameters, cluster
renumbering, training-data hashes and package versions.
"""

import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..md.features import derive_features, needs_hencky
from ..md.io import condition_columns
from ..md.polarization import WITH_OXN_COLUMNS, WITHOUT_OXN_COLUMNS
from ..provenance import file_record, now_iso, package_versions
from .relabel import relabel_by_zero_field_temperature

PathLike = Union[str, Path]

DIPOLE_CONVENTIONS = {"without_oxn": WITHOUT_OXN_COLUMNS, "with_oxn": WITH_OXN_COLUMNS}
MODEL_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "hdbscan", "joblib")


@dataclasses.dataclass(frozen=True)
class ClusteringSettings:
    """Settings of HDBSCAN training (defaults: the original script's defaults)."""

    features: Tuple[str, ...] = ("polarization_2", "lattice_distortion")
    #: Two features stored with each assignment for 2D plots (default: first two features).
    display_features: Optional[Tuple[str, str]] = None
    dipole_convention: str = "without_oxn"
    min_cluster_size: int = 100
    min_samples: int = 100
    cluster_selection_method: str = "eom"
    cluster_selection_epsilon: float = 0.0
    #: Maximum number of training rows (``None`` = all valid rows).
    analysis_rows: Optional[int] = 8000
    random_state: int = 20261023
    #: Hencky reference condition ``(temperature, field_intensity)``; ``None`` = automatic.
    hencky_reference: Tuple[Optional[float], Optional[float]] = (None, None)

    def __post_init__(self):
        if len(self.features) < 2:
            raise ValueError("Clustering needs at least two features.")
        if len(set(self.features)) != len(self.features):
            raise ValueError("Clustering features must not repeat.")
        if self.display_features is not None and len(self.display_features) != 2:
            raise ValueError("display_features must name exactly two features.")
        if self.dipole_convention not in DIPOLE_CONVENTIONS:
            raise ValueError(f"dipole_convention must be one of {sorted(DIPOLE_CONVENTIONS)}.")

    @property
    def display(self) -> Tuple[str, str]:
        return tuple(self.display_features or self.features[:2])

    @property
    def selected(self) -> List[str]:
        return list(dict.fromkeys([*self.features, *self.display]))

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class ClusterModel:
    """A fitted scaler + HDBSCAN model with its cluster renumbering."""

    model: Any
    scaler: Any
    features: List[str]
    #: Original HDBSCAN label → stable label (noise -1 is never remapped).
    old_to_new: Dict[int, int]
    description: Dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class ClusteringResult:
    model: ClusterModel
    #: One row per labelled snapshot (method-internal file).
    assignments: pd.DataFrame
    #: Training/prediction summary, JSON-ready.
    summary: Dict[str, Any]


def snapshot_features(snapshots: pd.DataFrame, settings: ClusteringSettings) -> pd.DataFrame:
    """Derive every feature, using the selected dipole convention."""
    return derive_features(
        snapshots,
        DIPOLE_CONVENTIONS[settings.dipole_convention],
        hencky=needs_hencky(settings.selected),
        hencky_reference=settings.hencky_reference,
    )


def _valid_rows(features: pd.DataFrame, settings: ClusteringSettings) -> pd.DataFrame:
    missing = sorted(set(settings.selected) - set(features.columns))
    if missing:
        raise KeyError(f"Unknown clustering or display feature(s): {missing}")
    valid = np.isfinite(features.loc[:, settings.selected].to_numpy(float)).all(axis=1)
    analysis = features.loc[valid, list(settings.features)].copy()
    if analysis.empty:
        raise ValueError("No valid rows are available for clustering or prediction.")
    return analysis


def _assignments(
    snapshots: pd.DataFrame,
    features: pd.DataFrame,
    analysis: pd.DataFrame,
    scaled: np.ndarray,
    labels: np.ndarray,
    strengths: np.ndarray,
    settings: ClusteringSettings,
    field_to_mv_per_m: float,
) -> pd.DataFrame:
    rows = analysis.index
    table = condition_columns(snapshots.loc[rows], field_to_mv_per_m).reset_index(drop=True)
    table.insert(0, "source_row", rows.to_numpy())
    for name in settings.selected:
        table[name] = features.loc[rows, name].to_numpy(float)
    for index, name in enumerate(settings.features):
        table[f"scaled_{name}"] = scaled[:, index]
    table["cluster"] = labels
    table["membership_strength"] = strengths
    return table


def fit(
    snapshots: pd.DataFrame,
    settings: ClusteringSettings = ClusteringSettings(),
    *,
    field_to_mv_per_m: float = 10.0,
) -> ClusteringResult:
    """Train scaler + HDBSCAN on (a sample of) the valid snapshots."""
    from hdbscan import HDBSCAN
    from sklearn.preprocessing import RobustScaler

    features = snapshot_features(snapshots, settings)
    analysis = _valid_rows(features, settings)
    if settings.analysis_rows is not None and len(analysis) > settings.analysis_rows:
        analysis = analysis.sample(n=settings.analysis_rows, random_state=settings.random_state)
    if len(analysis) < settings.min_cluster_size:
        raise ValueError("Not enough valid rows for the chosen min_cluster_size.")

    scaler = RobustScaler()
    scaled = scaler.fit_transform(analysis)
    model = HDBSCAN(
        min_cluster_size=settings.min_cluster_size,
        min_samples=settings.min_samples,
        cluster_selection_method=settings.cluster_selection_method,
        cluster_selection_epsilon=settings.cluster_selection_epsilon,
        prediction_data=True,  # required by approximate_predict on new data
    )
    raw_labels = model.fit_predict(scaled)
    labels, old_to_new, ranking, reference_field = relabel_by_zero_field_temperature(
        raw_labels,
        snapshots.loc[analysis.index, "temperature"].to_numpy(),
        snapshots.loc[analysis.index, "field_intensity"].to_numpy(),
    )
    cluster_model = ClusterModel(model, scaler, list(settings.features), old_to_new)
    summary = _summary("trained_model", labels, settings, scaled)
    summary["cluster_label_ordering"] = {
        "rule": "descending mean temperature at the smallest |field_intensity|",
        "reference_field_intensity": reference_field,
        "old_to_new": old_to_new,
        "old_label_mean_temperature": dict(ranking),
    }
    summary["n_training_rows"] = int(len(analysis))
    assignments = _assignments(
        snapshots, features, analysis, scaled, labels, model.probabilities_, settings,
        field_to_mv_per_m,
    )
    return ClusteringResult(cluster_model, assignments, summary)


def predict(
    snapshots: pd.DataFrame,
    cluster_model: ClusterModel,
    settings: ClusteringSettings,
    *,
    field_to_mv_per_m: float = 10.0,
) -> ClusteringResult:
    """Label every valid snapshot with a saved model (``approximate_predict``)."""
    from hdbscan import approximate_predict

    if list(cluster_model.features) != list(settings.features):
        raise ValueError(
            "The saved model was trained with different features: "
            f"{cluster_model.features} != {list(settings.features)}"
        )
    features = snapshot_features(snapshots, settings)
    analysis = _valid_rows(features, settings)
    scaled = cluster_model.scaler.transform(analysis)
    raw_labels, strengths = approximate_predict(cluster_model.model, scaled)
    unmapped = sorted({int(x) for x in raw_labels if x != -1} - set(cluster_model.old_to_new))
    if unmapped:
        raise ValueError(f"The model predicted labels absent from its renumbering: {unmapped}")
    labels = np.asarray(
        [cluster_model.old_to_new.get(int(x), int(x)) for x in raw_labels], dtype=int
    )
    summary = _summary("reused_model_prediction", labels, settings, scaled)
    assignments = _assignments(
        snapshots, features, analysis, scaled, labels, strengths, settings, field_to_mv_per_m
    )
    return ClusteringResult(cluster_model, assignments, summary)


def _summary(mode: str, labels: np.ndarray, settings: ClusteringSettings, scaled) -> Dict[str, Any]:
    sizes = pd.Series(labels).value_counts().sort_index()
    return {
        "mode": mode,
        "features": list(settings.features),
        "display_features": list(settings.display),
        "n_assigned_rows": int(len(labels)),
        "n_clusters": int(len(set(labels) - {-1})),
        "noise_fraction": float(np.mean(labels == -1)),
        "cluster_sizes": {int(k): int(v) for k, v in sizes.items()},
        "coordinates": "RobustScaler-transformed features",
    }


def silhouette(scaled: np.ndarray, labels: np.ndarray, max_rows: int = 3000,
               random_state: int = 20261023) -> Optional[float]:
    """Silhouette score of non-noise rows (on at most ``max_rows`` rows), as the original."""
    from sklearn.metrics import silhouette_score

    nonnoise = np.flatnonzero(labels >= 0)
    if len(np.unique(labels[nonnoise])) < 2 or len(nonnoise) <= 2:
        return None
    if len(nonnoise) > max_rows:
        nonnoise = np.random.default_rng(random_state).choice(nonnoise, max_rows, replace=False)
    if len(np.unique(labels[nonnoise])) < 2 or len(nonnoise) <= len(np.unique(labels[nonnoise])):
        return None
    return float(silhouette_score(scaled[nonnoise], labels[nonnoise]))


# ----------------------------------------------------------------------- saving


def model_description(
    cluster_model: ClusterModel,
    settings: ClusteringSettings,
    summary: Dict[str, Any],
    inputs: Sequence[PathLike] = (),
) -> Dict[str, Any]:
    """Human-readable description of a fitted model (everything but the pickled tree)."""
    scaler = cluster_model.scaler
    return {
        "format": "hdbscan-model-description/1",
        "created": now_iso(),
        "files": {"model": "joblib pickle of {'model', 'scaler', 'features', 'old_to_new'}"},
        "features": list(cluster_model.features),
        "scaler": {
            "type": type(scaler).__name__,
            "center": [float(x) for x in getattr(scaler, "center_", [])],
            "scale": [float(x) for x in getattr(scaler, "scale_", [])],
        },
        "hyperparameters": {k: _jsonable(v) for k, v in cluster_model.model.get_params().items()},
        "old_to_new": {str(k): int(v) for k, v in cluster_model.old_to_new.items()},
        "settings": {k: _jsonable(v) for k, v in settings.to_dict().items()},
        "training": summary,
        "inputs": [file_record(path) for path in inputs],
        "versions": package_versions(MODEL_PACKAGES),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return str(value)


def save_model(cluster_model: ClusterModel, stem: PathLike, description: Dict[str, Any]) -> Tuple[Path, Path]:
    """Write ``<stem>.joblib`` and its description ``<stem>.json``."""
    import joblib

    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    joblib_path, json_path = stem.with_suffix(".joblib"), stem.with_suffix(".json")
    joblib.dump(
        {
            "model": cluster_model.model,
            "scaler": cluster_model.scaler,
            "features": list(cluster_model.features),
            "old_to_new": dict(cluster_model.old_to_new),
        },
        joblib_path,
    )
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(description, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return joblib_path, json_path


def load_model(path: PathLike) -> ClusterModel:
    """Load a model saved by :func:`save_model` (or an original-workflow bundle).

    Only load files you trust: joblib files are pickles and can run code.
    """
    import joblib

    path = Path(path)
    bundle = joblib.load(path.with_suffix(".joblib") if path.suffix != ".joblib" else path)
    mapping = bundle.get("old_to_new", bundle.get("cluster_label_mapping"))
    missing = {"model", "scaler", "features"} - set(bundle)
    if missing or mapping is None:
        raise KeyError(f"Saved model is missing keys: {sorted(missing) or ['old_to_new']}")
    description = {}
    json_path = path.with_suffix(".json")
    if json_path.is_file():
        with open(json_path, encoding="utf-8") as handle:
            description = json.load(handle)
    return ClusterModel(
        bundle["model"],
        bundle["scaler"],
        list(bundle["features"]),
        {int(k): int(v) for k, v in mapping.items()},
        description,
    )
