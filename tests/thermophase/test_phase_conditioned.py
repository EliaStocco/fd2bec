"""Phase-conditioned branches do not require condition purity."""

import numpy as np
import pandas as pd

from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.discontinuity import JumpSettings
from fd2bec.thermophase.analysis.phase_conditioned import condition_phase_means, phase_conditioned_jumps


def test_phase_conditioned_branches_recover_step_from_mixed_conditions():
    conditions, values, phases = [], [], []
    for temperature in (280.0, 290.0, 310.0, 320.0):
        for field in (0.5, 1.0, 1.5):
            for phase, value in (("cubic", 0.01), ("tetragonal", 0.04)):
                conditions.extend([{"temperature": temperature, "field": field,
                                   "field_direction": "001", "branch": "equilibrium"}] * 6)
                values.extend([value] * 6)
                phases.extend([phase] * 6)
    means = condition_phase_means(pd.DataFrame(conditions), values, phases)
    boundaries = ds.create_boundaries(pd.DataFrame([
        {"segment": 0, "vertex": vertex, "temperature": 300.0, "field": field,
         "field_direction": "001", "branch": "equilibrium", "phase_a": "cubic",
         "phase_b": "tetragonal", "boundary_type": "label_based"}
        for vertex, field in enumerate((1.0, 1.1))
    ]))
    result = phase_conditioned_jumps(
        means, boundaries, "p", JumpSettings(50, 2, minimum_points=4), minimum_snapshots=5
    )
    np.testing.assert_allclose(result["jump"], [0.03, 0.03])
