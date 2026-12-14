"""One- versus two-basin evidence from a scalar snapshot order parameter."""

import numpy as np
import pandas as pd

from .. import dataset as ds


def _logsumexp(values):
    maximum = np.max(values, axis=1, keepdims=True)
    return maximum[:, 0] + np.log(np.exp(values - maximum).sum(axis=1))


def _two_gaussian_fit(values):
    """Small deterministic univariate two-Gaussian EM fit (no sklearn dependency)."""
    values = np.asarray(values, dtype=float)
    variance_floor = max(float(np.var(values)) * 1e-6, np.finfo(float).eps)
    best = None
    for quantiles in ((0.25, 0.75), (0.15, 0.85), (0.4, 0.6)):
        means = np.quantile(values, quantiles)
        variances = np.full(2, max(float(np.var(values)), variance_floor))
        weights = np.array([0.5, 0.5])
        previous = -np.inf
        for _ in range(300):
            log_density = (-0.5 * np.log(2.0 * np.pi * variances)[None, :]
                           - 0.5 * (values[:, None] - means[None, :]) ** 2 / variances[None, :]
                           + np.log(weights)[None, :])
            normalizer = _logsumexp(log_density)
            responsibility = np.exp(log_density - normalizer[:, None])
            count = responsibility.sum(axis=0)
            weights = np.maximum(count / len(values), 1e-6)
            weights /= weights.sum()
            means = (responsibility * values[:, None]).sum(axis=0) / count
            variances = (responsibility * (values[:, None] - means[None, :]) ** 2).sum(axis=0) / count
            variances = np.maximum(variances, variance_floor)
            likelihood = float(normalizer.sum())
            if abs(likelihood - previous) < 1e-8 * (1 + abs(likelihood)):
                break
            previous = likelihood
        candidate = (likelihood, weights, means, variances)
        if best is None or candidate[0] > best[0]:
            best = candidate
    return best


def gaussian_basin_evidence(values, minimum_samples=40, minimum_weight=0.1, minimum_separation=2.0):
    """Compare one and two Gaussian basins using BIC and component separation.

    ``bic_gain = BIC(one basin) - BIC(two basins)``: a positive value favours
    two components.  A two-basin result also requires both populations to have
    appreciable weight and their means to be separated by ``minimum_separation``
    pooled standard deviations.  It is evidence of two sampled basins, not a
    proof of a thermodynamic transition.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    result = {"n_samples": len(values), "bic_gain": np.nan, "weight_small": np.nan,
              "separation": np.nan, "two_basin": False}
    if len(values) < minimum_samples or np.ptp(values) == 0:
        return result
    variance = max(float(np.var(values)), np.finfo(float).eps)
    one_loglikelihood = float(np.sum(-0.5 * np.log(2.0 * np.pi * variance)
                                     - 0.5 * (values - values.mean()) ** 2 / variance))
    two_loglikelihood, weights, means, variances = _two_gaussian_fit(values)
    deviations = np.sqrt(variances)
    pooled = np.sqrt(np.average(deviations ** 2, weights=weights))
    separation = abs(means[1] - means[0]) / pooled if pooled > 0 else np.inf
    bic_one = -2.0 * one_loglikelihood + 2 * np.log(len(values))
    bic_two = -2.0 * two_loglikelihood + 5 * np.log(len(values))
    gain = bic_one - bic_two
    result.update({
        "bic_gain": float(gain), "weight_small": float(np.min(weights)),
        "separation": float(separation),
        "two_basin": bool(gain > 0 and np.min(weights) >= minimum_weight and separation >= minimum_separation),
    })
    return result


def condition_basin_evidence(conditions, values, **settings):
    """Evaluate one/two-basin evidence separately at every T--E condition."""
    table = conditions[list(ds.KEY_COLUMNS)].copy()
    table["value"] = np.asarray(values, dtype=float)
    rows = []
    for key, part in table.groupby(list(ds.KEY_COLUMNS), sort=True):
        row = dict(zip(ds.KEY_COLUMNS, key))
        row.update(gaussian_basin_evidence(part["value"].to_numpy(float), **settings))
        rows.append(row)
    return pd.DataFrame(rows)
