"""Cluster assignments → phase-diagram dataset (fractions per condition)."""

from typing import Any, Dict, Mapping, Optional, Sequence

import pandas as pd

from .. import dataset as ds
from .. import phases as phase_vocabulary

#: Default cluster → canonical phase mapping of the original workflow
#: (clusters are numbered from hottest to coldest at zero field; -1 is noise).
DEFAULT_CLUSTER_TO_PHASE: Dict[int, str] = {
    -1: phase_vocabulary.UNASSIGNED,
    0: "cubic",
    1: "tetragonal",
    2: "orthorhombic",
    3: "rhombohedral",
}

LEGACY_PHASE_NAMES = {"noise": phase_vocabulary.UNASSIGNED}


def parse_cluster_to_phase(mapping: Mapping[Any, str]) -> Dict[int, str]:
    """Normalize a cluster→phase mapping (JSON keys are strings; 'noise' → 'unassigned')."""
    parsed = {int(key): LEGACY_PHASE_NAMES.get(value, value) for key, value in mapping.items()}
    phase_vocabulary.check_phases(set(parsed.values()))
    return parsed


def phase_counts(
    assignments: pd.DataFrame, cluster_to_phase: Mapping[int, str] = DEFAULT_CLUSTER_TO_PHASE
) -> pd.DataFrame:
    """Count labelled snapshots per condition and phase.

    Every cluster must be mapped (an unmapped cluster is an error, never
    silently dropped). Only conditions with at least one labelled snapshot
    appear.
    """
    phases = assignments["cluster"].map(dict(cluster_to_phase))
    if phases.isna().any():
        unknown = sorted(assignments.loc[phases.isna(), "cluster"].unique().tolist())
        raise ValueError(f"Unmapped cluster labels: {unknown}; extend the cluster→phase mapping.")
    keys = list(ds.KEY_COLUMNS)
    counts = (
        assignments.assign(phase=phases.to_numpy())
        .groupby(keys + ["phase"], observed=True)
        .size()
        .unstack("phase", fill_value=0)
    )
    names = phase_vocabulary.ordered(set(cluster_to_phase.values()))
    return counts.reindex(columns=names, fill_value=0).reset_index()


def assignments_to_dataset(
    assignments: pd.DataFrame,
    cluster_to_phase: Mapping[int, str] = DEFAULT_CLUSTER_TO_PHASE,
    *,
    material: str = "",
    method: str = "md-hdbscan",
    provenance: Optional[dict] = None,
    method_version: Optional[str] = None,
) -> ds.PhaseDiagramData:
    """Build the phase-diagram dataset: fractions = counts / labelled snapshots."""
    counts = phase_counts(assignments, cluster_to_phase)
    names = [c for c in counts.columns if c not in ds.KEY_COLUMNS]
    total = counts[names].sum(axis=1)
    table = counts[list(ds.KEY_COLUMNS)].copy()
    table["n_samples"] = total.to_numpy()
    for name in names:
        table[ds.FRACTION_PREFIX + name] = counts[name].to_numpy(float) / total.to_numpy(float)
    return ds.create(
        table,
        method=method,
        phases=names,
        material=material,
        provenance=provenance or {},
        method_version=method_version,
    )


def cluster_to_phase_record(mapping: Mapping[int, str]) -> Dict[str, str]:
    """JSON-ready form of a mapping (string keys)."""
    return {str(key): value for key, value in sorted(mapping.items())}


def describe(assignments: pd.DataFrame) -> Sequence[str]:
    """Short human-readable summary lines."""
    sizes = assignments["cluster"].value_counts().sort_index()
    return [f"cluster {int(k):>3}: {int(v):>7,} snapshots" for k, v in sizes.items()]
