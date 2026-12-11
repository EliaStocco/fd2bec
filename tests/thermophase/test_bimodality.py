"""Independent basin evidence should distinguish unimodal and bimodal samples."""

import numpy as np

from fd2bec.thermophase.analysis.bimodality import gaussian_basin_evidence


def test_gaussian_basin_evidence_distinguishes_two_populations():
    rng = np.random.default_rng(4)
    single = rng.normal(0.0, 1.0, 400)
    double = np.r_[rng.normal(-2.5, 0.5, 200), rng.normal(2.5, 0.5, 200)]
    assert not gaussian_basin_evidence(single)["two_basin"]
    result = gaussian_basin_evidence(double)
    assert result["two_basin"]
    assert result["bic_gain"] > 0
