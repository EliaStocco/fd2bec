"""Possibilistic memberships of snapshots to fixed reference clusters.

Possibilistic c-means (PCM; R. Krishnapuram and J. M. Keller, IEEE Trans.
Fuzzy Syst. 1, 98 (1993)) replaces the probabilistic constraint of fuzzy
c-means (memberships of a point add up to 1) by a typicality: the membership
of point x_j in cluster i,

    u_ij = 1 / (1 + (d_ij^2 / eta_i) ** (1 / (m - 1))),

lies in [0, 1] and depends only on the distance d_ij of x_j from prototype i.
A point far from every cluster has small memberships in all of them; a point
between two overlapping clusters can belong to both. eta_i is the squared
distance at which the membership is 1/2; following the paper,

    eta_i = K * sum_j u_ij^m d_ij^2 / sum_j u_ij^m,

computed once from an initial partition and then kept fixed. Here the initial
partition is a crisp one (HDBSCAN labels of reference snapshots), so eta_i is
K times the mean squared distance of the members of cluster i.

Prototypes are *not* re-estimated on the snapshots being labelled: the
reference clusters (e.g. the zero-field phases) are the definition of the
phases, and every other snapshot is scored against them.

Distances (``metric``):

* ``"mahalanobis"`` (default): d^2 = (x - v_i)^T C_i^-1 (x - v_i), with C_i the
  covariance of the members of cluster i. This is the PCM distance with a norm
  matrix per cluster, needed because the clusters are far from spherical
  (q_max is undefined for the cubic phase and spreads over [1/3, 1]). With
  this metric the mean d^2 of the members equals the number of features p, so
  eta_i = K p for every cluster, and the result does not depend on any linear
  scaling of the features.
* ``"euclidean"``: d^2 = |x - v_i|^2 in the given (scaled) coordinates; eta_i
  then carries the size of each cluster.
"""

import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Union

import numpy as np
import pandas as pd

PathLike = Union[str, Path]
METRICS = ("mahalanobis", "euclidean")
FORMAT = "possibilistic-model/1"


@dataclasses.dataclass
class PossibilisticModel:
    """Fixed prototypes, norm matrices and scales of the reference clusters."""

    features: List[str]
    #: Reference cluster labels, one per prototype.
    clusters: List[int]
    #: Name of each cluster (e.g. its phase); column suffix of the memberships.
    names: List[str]
    #: Prototypes, shape (k, p), in scaled coordinates.
    centers: np.ndarray
    #: Inverse norm matrices, shape (k, p, p) (identity for the Euclidean metric).
    norms: np.ndarray
    #: Squared distance of membership 1/2, shape (k,).
    eta: np.ndarray
    #: Fuzzifier m > 1.
    m: float = 2.0
    metric: str = "mahalanobis"
    #: Feature scaling x_scaled = (x - scale_center) / scale; identity when None.
    scale_center: np.ndarray = None
    scale: np.ndarray = None
    info: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def scaled(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.scale_center is None:
            return x
        return (x - self.scale_center) / self.scale

    def squared_distances(self, x: np.ndarray) -> np.ndarray:
        """d_ij^2 of raw (unscaled) features x, shape (n, k)."""
        diff = self.scaled(x)[:, None, :] - self.centers[None, :, :]
        return np.einsum("nki,kij,nkj->nk", diff, self.norms, diff)

    def memberships(self, x: np.ndarray) -> np.ndarray:
        """Possibilistic memberships u_ij in [0, 1] of raw features x, shape (n, k)."""
        return membership_from_distance(self.squared_distances(x), self.eta, self.m)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": FORMAT,
            "features": list(self.features),
            "clusters": [int(c) for c in self.clusters],
            "names": list(self.names),
            "metric": self.metric,
            "m": float(self.m),
            "eta": self.eta.tolist(),
            "centers": self.centers.tolist(),
            "norms": self.norms.tolist(),
            "scale_center": None if self.scale_center is None else self.scale_center.tolist(),
            "scale": None if self.scale is None else self.scale.tolist(),
            "info": self.info,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PossibilisticModel":
        if data.get("format") != FORMAT:
            raise ValueError(f"Not a {FORMAT} description: format={data.get('format')!r}")
        optional = {k: None if data[k] is None else np.asarray(data[k], float)
                    for k in ("scale_center", "scale")}
        return cls(
            features=list(data["features"]), clusters=[int(c) for c in data["clusters"]],
            names=list(data["names"]), centers=np.asarray(data["centers"], float),
            norms=np.asarray(data["norms"], float), eta=np.asarray(data["eta"], float),
            m=float(data["m"]), metric=data["metric"], info=data.get("info", {}), **optional,
        )

    def save(self, path: PathLike) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: PathLike) -> "PossibilisticModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def membership_from_distance(d2: np.ndarray, eta: np.ndarray, m: float) -> np.ndarray:
    """u = 1 / (1 + (d^2 / eta)^(1/(m-1))), elementwise; eta broadcasts over the last axis."""
    if m <= 1:
        raise ValueError("The fuzzifier m must be larger than 1.")
    ratio = np.clip(np.asarray(d2, float), 0.0, None) / np.asarray(eta, float)
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + ratio ** (1.0 / (m - 1.0)))


def fit_reference(
    x: np.ndarray,
    labels: Sequence[int],
    *,
    features: Sequence[str],
    names: Dict[int, str] = None,
    exclude: Sequence[int] = (-1,),
    metric: str = "mahalanobis",
    m: float = 2.0,
    eta_scale: float = 1.0,
    scale_center: np.ndarray = None,
    scale: np.ndarray = None,
    ridge: float = 1e-9,
) -> PossibilisticModel:
    """Prototypes, norm matrices and eta of each reference cluster.

    ``x`` are raw features of the reference snapshots, ``labels`` their crisp
    cluster labels; clusters in ``exclude`` (noise) give no prototype.
    ``ridge`` (relative to the mean variance) keeps covariances invertible.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    if m <= 1 or eta_scale <= 0:
        raise ValueError("Need m > 1 and eta_scale > 0.")
    x = np.asarray(x, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if x.ndim != 2 or len(x) != len(labels) or x.shape[1] != len(features):
        raise ValueError("x must have shape (n, len(features)) and match labels.")
    if scale_center is not None:
        scale_center, scale = np.asarray(scale_center, float), np.asarray(scale, float)
        x = (x - scale_center) / scale
    clusters = sorted(int(c) for c in set(labels) - set(int(e) for e in exclude))
    if not clusters:
        raise ValueError("No reference cluster left after excluding noise.")
    p = x.shape[1]
    centers, norms, eta, sizes = [], [], [], []
    for cluster in clusters:
        members = x[labels == cluster]
        if len(members) <= p:
            raise ValueError(f"Cluster {cluster} has too few members ({len(members)}).")
        center = members.mean(axis=0)
        if metric == "mahalanobis":
            cov = np.cov(members, rowvar=False, bias=True)  # mean d^2 = p exactly
            cov = cov + ridge * np.trace(cov) / p * np.eye(p)
            norm = np.linalg.inv(cov)
        else:
            norm = np.eye(p)
        diff = members - center
        d2 = np.einsum("ni,ij,nj->n", diff, norm, diff)
        centers.append(center)
        norms.append(norm)
        eta.append(eta_scale * d2.mean())  # crisp u = 1 for members
        sizes.append(int(len(members)))
    names = names or {}
    return PossibilisticModel(
        features=list(features), clusters=clusters,
        names=[str(names.get(c, f"cluster_{c}")) for c in clusters],
        centers=np.array(centers), norms=np.array(norms), eta=np.array(eta),
        m=float(m), metric=metric, scale_center=scale_center, scale=scale,
        info={"reference_sizes": dict(zip(map(str, clusters), sizes)),
              "excluded_labels": [int(e) for e in exclude], "eta_scale": float(eta_scale),
              "ridge": float(ridge),
              "eta_rule": "eta_i = eta_scale * mean squared distance of the members of i"},
    )


def membership_table(model: PossibilisticModel, x: np.ndarray) -> pd.DataFrame:
    """One column ``membership_<name>`` per cluster, plus ``typicality`` (largest
    membership) and ``most_typical`` (its cluster name)."""
    u = model.memberships(x)
    table = pd.DataFrame(u, columns=[f"membership_{n}" for n in model.names])
    table["typicality"] = u.max(axis=1)
    table["most_typical"] = np.asarray(model.names)[u.argmax(axis=1)]
    return table


def by_condition(
    table: pd.DataFrame, names: Sequence[str],
    keys: Sequence[str] = ("field_direction", "branch", "field", "temperature"),
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Per condition: number of snapshots, and mean, standard deviation and the
    fraction above ``threshold`` of each membership and of the typicality."""
    columns = [f"membership_{n}" for n in names] + ["typicality"]
    groups = table.groupby(list(keys), sort=True)
    out = groups.size().rename("n_snapshots").to_frame()
    for column in columns:
        values = groups[column]
        out[f"{column}_mean"] = values.mean()
        out[f"{column}_std"] = values.std(ddof=1)
        out[f"{column}_above_{threshold:g}"] = values.apply(lambda s: float((s > threshold).mean()))
    return out.reset_index()
