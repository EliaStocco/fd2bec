"""Time-contiguous block statistics for snapshot-level phase-diagram data.

Individual MD frames are correlated.  This module therefore groups consecutive
frames of each T--E condition into blocks and resamples *whole blocks*.  A
block carries observables and phase fractions together, preserving their
correlation in every bootstrap replicate.
"""

from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .. import dataset as ds


def _condition_runs(conditions: pd.DataFrame):
    """Yield contiguous condition runs, rejecting repeated non-contiguous keys."""
    keys = list(ds.KEY_COLUMNS)
    missing = set(keys) - set(conditions)
    if missing:
        raise KeyError("Condition table is missing: " + ", ".join(sorted(missing)))
    values = list(conditions[keys].itertuples(index=False, name=None))
    start, seen = 0, set()
    for index in range(1, len(values) + 1):
        if index != len(values) and values[index] == values[start]:
            continue
        key = values[start]
        if key in seen:
            raise ValueError("Snapshots of a condition must be contiguous for block resampling.")
        seen.add(key)
        yield key, np.arange(start, index)
        start = index


def condition_blocks(
    conditions: pd.DataFrame,
    observables: Mapping[str, Sequence[float]],
    phase: Optional[Sequence[str]] = None,
    *,
    block_size: int = 10,
) -> pd.DataFrame:
    """Return means and phase fractions in consecutive blocks per condition.

    ``conditions`` must retain trajectory order.  Observable columns are named
    ``mean_<name>``; phase populations, when supplied, are named
    ``fraction_<phase>``.  A final short block is retained and is weighted by
    its number of snapshots during resampling.
    """
    if block_size < 2:
        raise ValueError("block_size must be at least two snapshots.")
    count = len(conditions)
    arrays = {name: np.asarray(value, dtype=float) for name, value in observables.items()}
    invalid = [name for name, value in arrays.items() if value.ndim != 1 or len(value) != count]
    if invalid:
        raise ValueError("Every observable must be one value per snapshot: " + ", ".join(invalid))
    labels = None if phase is None else np.asarray(phase, dtype=object)
    if labels is not None and (labels.ndim != 1 or len(labels) != count):
        raise ValueError("phase must be one label per snapshot.")
    phase_names = [] if labels is None else sorted(set(labels.tolist()))
    rows = []
    for key, indices in _condition_runs(conditions.reset_index(drop=True)):
        for block, start in enumerate(range(0, len(indices), block_size)):
            index = indices[start:start + block_size]
            row = dict(zip(ds.KEY_COLUMNS, key))
            row["block"] = block
            row["n_samples"] = len(index)
            for name, values in arrays.items():
                row["mean_" + name] = float(np.mean(values[index]))
            if labels is not None:
                for name in phase_names:
                    row[ds.FRACTION_PREFIX + str(name)] = float(np.mean(labels[index] == name))
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_blocks(blocks: pd.DataFrame, n_resamples: int, seed: Optional[int] = None) -> pd.DataFrame:
    """Resample whole condition blocks, keeping all block statistics paired.

    The result has one row per condition and bootstrap replicate.  All
    ``mean_*`` and ``fraction_*`` columns are weighted by the sampled block
    lengths, so a final short block is handled correctly.
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive.")
    required = set(ds.KEY_COLUMNS) | {"block", "n_samples"}
    missing = required - set(blocks)
    if missing:
        raise KeyError("Block table is missing: " + ", ".join(sorted(missing)))
    statistics = [name for name in blocks if name.startswith("mean_") or name.startswith(ds.FRACTION_PREFIX)]
    if not statistics:
        raise ValueError("Block table has no mean_* or fraction_* columns.")
    rng = np.random.default_rng(seed)
    rows = []
    for key, part in blocks.groupby(list(ds.KEY_COLUMNS), sort=False, dropna=False):
        part = part.sort_values("block")
        if len(part) < 2:
            raise ValueError("Each condition needs at least two blocks for a block bootstrap.")
        values = part[statistics].to_numpy(float)
        sizes = part["n_samples"].to_numpy(float)
        for bootstrap in range(n_resamples):
            chosen = rng.integers(0, len(part), size=len(part))
            weight = sizes[chosen]
            row = dict(zip(ds.KEY_COLUMNS, key))
            row["bootstrap"] = bootstrap
            row["n_blocks"] = len(chosen)
            row["n_samples"] = int(weight.sum())
            row.update(zip(statistics, np.average(values[chosen], axis=0, weights=weight)))
            rows.append(row)
    return pd.DataFrame(rows)
