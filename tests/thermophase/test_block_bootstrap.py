"""Block statistics preserve trajectory and phase information."""

import numpy as np
import pandas as pd

from fd2bec.thermophase.analysis.block_bootstrap import bootstrap_blocks, condition_blocks


def conditions(n):
    return pd.DataFrame({
        "temperature": [300.0] * n, "field": [1.0] * n,
        "field_direction": ["001"] * n, "branch": ["equilibrium"] * n,
    })


def test_condition_blocks_keep_observable_and_phase_together():
    blocks = condition_blocks(
        conditions(6), {"p_parallel": [0, 0, 1, 1, 2, 2]},
        ["cubic", "cubic", "tetragonal", "tetragonal", "tetragonal", "tetragonal"],
        block_size=2,
    )
    np.testing.assert_allclose(blocks["mean_p_parallel"], [0, 1, 2])
    np.testing.assert_allclose(blocks["fraction_cubic"], [1, 0, 0])
    np.testing.assert_allclose(blocks["fraction_tetragonal"], [0, 1, 1])


def test_bootstrap_resamples_complete_blocks_and_is_reproducible():
    blocks = condition_blocks(
        conditions(8), {"order": np.arange(8.0)}, ["a"] * 8, block_size=2
    )
    first = bootstrap_blocks(blocks, 8, seed=4)
    second = bootstrap_blocks(blocks, 8, seed=4)
    pd.testing.assert_frame_equal(first, second)
    assert np.all((first["mean_order"] >= 0.5) & (first["mean_order"] <= 6.5))


def test_condition_blocks_rejects_noncontiguous_trajectory():
    table = pd.concat([conditions(2), conditions(2)], ignore_index=True)
    table.loc[2:, "temperature"] = 310.0
    table.loc[3, "temperature"] = 300.0
    with np.testing.assert_raises(ValueError):
        condition_blocks(table, {"p": np.arange(4.0)}, block_size=2)


def test_snapshot_phase_checks_and_reorders_source_rows():
    from fd2bec.thermophase.cli.thermophase_snapshot_blocks import snapshot_phase

    assignments = pd.DataFrame({"source_row": [2, 0, 1], "cluster": [1, 0, -1]})
    assert snapshot_phase(assignments, 3, {-1: "unassigned", 0: "cubic", 1: "tetragonal"}).tolist() == [
        "cubic", "unassigned", "tetragonal",
    ]
