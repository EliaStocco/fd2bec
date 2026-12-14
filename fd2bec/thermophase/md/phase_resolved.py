"""Observables averaged separately over the snapshots of each phase at each condition.

A condition whose snapshots split between, e.g., tetragonal and orthorhombic
gives one row per phase instead of one blended row. Phases come from the
per-snapshot cluster assignments (``unassigned`` counts as a phase of its
own). A (condition, phase) pair needs at least ``min_snapshots`` snapshots.

Every phase shares the strain reference of the full snapshot set, so strains
of different phases are comparable. The dielectric tensor of a phase comes
from the polarization fluctuations of that phase's snapshots only.

File format: one CSV with the condition keys, a ``phase`` column and the
``obs_*`` columns of :func:`~.observables.condition_observables`, plus a JSON
sidecar with the column declarations. :func:`read` returns one
:class:`~fd2bec.thermophase.dataset.PhaseDiagramData` per phase.
"""

import json
from pathlib import Path
from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd

from .. import dataset as ds
from .. import phases as phase_vocabulary
from .io import FIELD_TO_MV_PER_M, condition_columns
from .observables import condition_observables, observable_declarations, strain_reference

SCHEMA = "phase-resolved-observables/1"
METHOD = "md-observables-phase-resolved"


def snapshot_phases(snapshots: pd.DataFrame, assignments: pd.DataFrame,
                    cluster_to_phase: Mapping[int, str],
                    field_to_mv_per_m: float = FIELD_TO_MV_PER_M) -> np.ndarray:
    """Phase of every snapshot (row order of ``snapshots``) from cluster assignments.

    ``assignments.source_row`` indexes the concatenated snapshot tables; the
    condition columns of both tables are checked against each other.
    """
    if assignments["source_row"].duplicated().any():
        raise ValueError("Cluster assignments contain a snapshot twice.")
    if len(assignments) != len(snapshots):
        raise ValueError(f"{len(assignments)} assignments for {len(snapshots)} snapshots.")
    ordered = assignments.set_index("source_row").reindex(np.arange(len(snapshots)))
    if ordered["cluster"].isna().any():
        raise ValueError("Some snapshots have no cluster assignment.")
    conditions = condition_columns(snapshots, field_to_mv_per_m)
    for column in ("temperature", "field"):
        if not np.allclose(ordered[column].to_numpy(float), conditions[column].to_numpy(float)):
            raise ValueError(f"Assignments and snapshots disagree on {column}.")
    same_direction = (ordered["field_direction"].map(ds.direction_label).to_numpy()
                      == conditions["field_direction"].to_numpy())
    if not same_direction.all():
        raise ValueError("Assignments and snapshots disagree on field_direction.")
    phases = ordered["cluster"].astype(int).map(dict(cluster_to_phase))
    if phases.isna().any():
        missing = sorted(set(ordered["cluster"].astype(int)) - set(cluster_to_phase))
        raise ValueError(f"No phase for cluster(s) {missing}.")
    return phases.to_numpy(object)


def phase_resolved_observables(
    snapshots: pd.DataFrame,
    phases: np.ndarray,
    field_to_mv_per_m: float = FIELD_TO_MV_PER_M,
    min_snapshots: int = 10,
) -> pd.DataFrame:
    """Average every observable per (condition, phase); return the long table."""
    if min_snapshots < 2:
        raise ValueError("min_snapshots must be at least 2 (dielectric fluctuations).")
    phases = np.asarray(phases, dtype=object)
    conditions = condition_columns(snapshots, field_to_mv_per_m)
    reference = strain_reference(snapshots, conditions["field"].to_numpy(float))
    keys = list(ds.KEY_COLUMNS)
    counts = conditions.assign(phase=phases).groupby(keys + ["phase"]).size()
    tables = []
    for phase in phase_vocabulary.ordered(set(phases)):
        in_phase = phases == phase
        sizes = counts.xs(phase, level="phase").rename("n").reset_index()
        keyed = conditions.loc[in_phase, keys].merge(sizes, on=keys, how="left")
        selected = np.flatnonzero(in_phase)[keyed["n"].to_numpy() >= min_snapshots]
        if not len(selected):
            continue
        data = condition_observables(snapshots.iloc[selected], field_to_mv_per_m,
                                     strain_reference_override=reference)
        table = data.table.copy()
        table.insert(len(keys), "phase", phase)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def write(table: pd.DataFrame, stem: ds.PathLike, *, min_snapshots: int,
          provenance: Optional[dict] = None) -> Dict[str, Path]:
    """Write ``<stem>.csv`` and ``<stem>.meta.json``."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = stem.with_suffix(".csv"), stem.with_suffix(".meta.json")
    table.to_csv(csv_path, index=False)
    declared = {name: info for name, info in observable_declarations().items()
                if any(column.startswith(name) for column in table.columns)}
    meta = {
        "schema": SCHEMA,
        "method": METHOD,
        "created": ds.now_iso(),
        "min_snapshots": min_snapshots,
        "phase_column": "phase",
        "note": ("one row per (condition, phase) with at least min_snapshots snapshots of that "
                 "phase; obs_samples is the number of snapshots averaged; strain uses the "
                 "reference of the full snapshot set"),
        "columns": declared,
        "provenance": provenance or {},
    }
    json_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"csv": csv_path, "meta": json_path}


def read(stem: ds.PathLike) -> Dict[str, ds.PhaseDiagramData]:
    """Return ``{phase: dataset}``, each with one row per condition where the phase exists."""
    stem = Path(stem)
    if stem.suffix == ".csv":
        stem = stem.with_suffix("")
    meta = json.loads(stem.with_suffix(".meta.json").read_text(encoding="utf-8"))
    if meta.get("schema") != SCHEMA:
        raise ValueError(f"{stem}: not a {SCHEMA} file.")
    table = ds.read_table(stem.with_suffix(".csv"), string_columns=("field_direction", "branch",
                                                                     "phase"))
    result = {}
    for phase, part in table.groupby("phase", sort=False):
        result[str(phase)] = ds.create(part.drop(columns="phase"), method=METHOD,
                                       columns=meta["columns"],
                                       provenance={"phase": str(phase), "source": str(stem)})
    return result
