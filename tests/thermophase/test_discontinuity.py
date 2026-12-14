"""Local two-sided jump estimates at candidate phase boundaries."""

import numpy as np
import pandas as pd

from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.discontinuity import (
    JumpSettings,
    boundary_jumps,
    bootstrap_boundary_jumps,
    bootstrap_jump_intervals,
    significant_jump_fraction,
    summarize_bootstrap_jumps,
)


def test_boundary_jumps_recovers_a_known_step():
    rows = []
    for temperature in np.arange(250.0, 351.0, 10.0):
        for field in np.arange(0.0, 10.1, 1.0):
            phase = "cubic" if temperature >= 300.0 + 2.0 * field else "tetragonal"
            rows.append({
                "temperature": temperature, "field": field, "field_direction": "001",
                "branch": "equilibrium", "phase_label": phase, "n_samples": 100,
                "obs_order_parameter": (0.01 if phase == "cubic" else 0.04)
                + 1e-4 * temperature + 2e-4 * field,
            })
    data = ds.create(pd.DataFrame(rows), method="step", phases=["cubic", "tetragonal"], columns={
        "obs_order_parameter": {"units": "1"},
    })
    boundary_rows = [
        {
            "segment": 0, "vertex": index, "temperature": 300.0 + 2.0 * field,
            "field": field, "field_direction": "001", "branch": "equilibrium",
            "phase_a": "cubic", "phase_b": "tetragonal", "boundary_type": "label_based",
        }
        for index, field in enumerate(np.arange(1.0, 10.0, 1.0))
    ]
    boundaries = ds.create_boundaries(pd.DataFrame(boundary_rows))
    estimates = boundary_jumps(
        data, boundaries, data.observable("order_parameter"), "order_parameter",
        JumpSettings(temperature_width=25.0, field_width=2.0, minimum_purity=1.0),
    )
    assert len(estimates) == len(boundary_rows)
    np.testing.assert_allclose(estimates["jump"], 0.03, atol=1e-12)
    assert (estimates["z_score"] > 10).all()
    summary = significant_jump_fraction(estimates)
    assert summary.loc[0, "significant_fraction"] == 1.0


def test_jump_cli_resolves_a_field_aligned_vector(tmp_path):
    from fd2bec.thermophase.cli.thermophase_boundary_jumps import observable_values

    table = pd.DataFrame({
        "temperature": [300.0], "field": [1.0], "field_direction": ["001"],
        "branch": ["equilibrium"], "n_samples": [100], "phase_label": ["cubic"],
        "obs_p_x": [0.0], "obs_p_y": [0.0], "obs_p_z": [-0.02],
    })
    data = ds.create(table, method="vector", phases=["cubic"], columns={
        "obs_p": {"units": "1", "components": ["x", "y", "z"]},
    })
    args = type("Arguments", (), {"observable": "p", "component": None, "field_aligned": True})()
    values, name = observable_values(data, args)
    assert name == "p_parallel"
    np.testing.assert_allclose(values, [0.02])


def test_jump_cli_resolves_field_aligned_strain():
    from fd2bec.thermophase.cli.thermophase_boundary_jumps import observable_values

    table = pd.DataFrame({
        "temperature": [300.0], "field": [1.0], "field_direction": ["011"],
        "branch": ["equilibrium"], "n_samples": [100], "phase_label": ["cubic"],
        "obs_strain_11": [0.002], "obs_strain_22": [0.01], "obs_strain_33": [0.01],
        "obs_strain_23": [0.0], "obs_strain_13": [0.0], "obs_strain_12": [0.0],
    })
    data = ds.create(table, method="strain", phases=["cubic"], columns={
        "obs_strain": {"units": "1", "components": ["11", "22", "33", "23", "13", "12"]},
    })
    args = type("Arguments", (), {
        "observable": "strain", "component": None, "field_aligned": False,
        "field_aligned_strain": True,
    })()
    values, name = observable_values(data, args)
    assert name == "strain_parallel"
    np.testing.assert_allclose(values, [0.01])


def test_bootstrap_boundary_jumps_reports_a_persistent_step():
    rows = []
    for phase, temperatures in (("cubic", (310.0, 320.0)), ("tetragonal", (280.0, 290.0))):
        for temperature in temperatures:
            for field in (0.5, 1.0, 1.5):
                rows.append({
                    "temperature": temperature, "field": field, "field_direction": "001",
                    "branch": "equilibrium", "phase_label": phase, "n_samples": 10,
                })
    data = ds.create(pd.DataFrame(rows), method="step", phases=["cubic", "tetragonal"])
    boundaries = ds.create_boundaries(pd.DataFrame([
        {
            "segment": 0, "vertex": vertex, "temperature": 300.0, "field": field,
            "field_direction": "001", "branch": "equilibrium", "phase_a": "cubic",
            "phase_b": "tetragonal", "boundary_type": "label_based",
        }
        for vertex, field in enumerate((1.0, 1.1))
    ]))
    replicas = pd.concat([
        pd.DataFrame(rows).assign(
            bootstrap=bootstrap,
            mean_order=lambda table: np.where(table["phase_label"] == "cubic", 0.01, 0.04),
        ).drop(columns=["phase_label", "n_samples"])
        for bootstrap in range(3)
    ], ignore_index=True)
    estimates = bootstrap_boundary_jumps(
        data, boundaries, replicas, "mean_order", "order",
        JumpSettings(temperature_width=50.0, field_width=2.0, minimum_purity=1.0),
    )
    summary = summarize_bootstrap_jumps(estimates)
    np.testing.assert_allclose(summary["jump_median"], [0.03, 0.03])
    assert summary["interval_excludes_zero"].all()
    direct = bootstrap_jump_intervals(
        data, boundaries, replicas, "mean_order", "order",
        JumpSettings(temperature_width=50.0, field_width=2.0, minimum_purity=1.0),
    )
    pd.testing.assert_frame_equal(summary, direct)
