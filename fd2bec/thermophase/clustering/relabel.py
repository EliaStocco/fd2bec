"""Stable cluster numbering: order clusters from hottest to coldest at zero field."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def relabel_by_zero_field_temperature(
    labels: np.ndarray, temperature: np.ndarray, field: np.ndarray
) -> Tuple[np.ndarray, Dict[int, int], List[Tuple[int, float]], float]:
    """Renumber clusters by descending mean temperature at the smallest |field|.

    HDBSCAN cluster numbers are arbitrary. After relabelling, cluster 0 is the
    high-temperature zero-field phase, so numbering (and the cluster→phase
    mapping) is comparable across reruns. A cluster with no samples at the
    smallest field is ranked by its mean temperature over all fields. Noise
    (-1) is unchanged.

    Returns ``(new_labels, old_to_new, ranking, reference_field)``.
    """
    labels = np.asarray(labels, dtype=int)
    field = pd.to_numeric(pd.Series(field), errors="raise").to_numpy(float)
    temperature = pd.to_numeric(pd.Series(temperature), errors="raise").to_numpy(float)
    clusters = sorted(int(label) for label in set(labels) if label != -1)
    if not clusters:
        return labels, {}, [], float("nan")

    reference_field = np.nanmin(np.abs(field))
    tolerance = max(1e-12, abs(reference_field) * 1e-8)
    at_reference = np.isclose(np.abs(field), reference_field, rtol=0.0, atol=tolerance)
    ranking = []
    for cluster in clusters:
        in_cluster = labels == cluster
        temperatures = temperature[in_cluster & at_reference]
        if not len(temperatures):
            temperatures = temperature[in_cluster]
        ranking.append((cluster, float(np.nanmean(temperatures))))
    ranking.sort(key=lambda item: (-item[1], item[0]))
    mapping = {old: new for new, (old, _) in enumerate(ranking)}
    remapped = labels.copy()
    for old, new in mapping.items():
        remapped[labels == old] = new
    return remapped, mapping, ranking, float(reference_field)
