"""Bootstrap evidence creates a conservative phase-boundary topology."""

import pandas as pd

from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.topology import (
    TopologySettings,
    classify_boundary_support,
    supercritical_endpoints,
)


def test_topology_keeps_only_long_contiguous_supported_run():
    boundary = ds.create_boundaries(pd.DataFrame([
        {
            "segment": 3, "vertex": vertex, "temperature": 280.0 + vertex,
            "field": 2.0, "field_direction": "001", "branch": "equilibrium",
            "phase_a": "cubic", "phase_b": "tetragonal", "boundary_type": "label_based",
        }
        for vertex in range(7)
    ]))
    intervals = pd.DataFrame({
        "segment": [3] * 7, "vertex": range(7), "n_bootstrap": [30] * 7,
        "interval_excludes_zero": [True, True, False, False, True, True, True],
    })
    supported, evidence = classify_boundary_support(
        boundary, intervals, TopologySettings(minimum_bootstrap=20, minimum_vertices=3)
    )
    assert evidence["boundary_status"].tolist() == [
        "crossover_candidate", "crossover_candidate", "crossover_candidate",
        "crossover_candidate", "first_order", "first_order", "first_order",
    ]
    assert len(supported.table) == 3
    assert supported.table["segment"].tolist() == [0, 0, 0]
    assert supported.table["vertex"].tolist() == [0, 1, 2]


def test_topology_marks_missing_intervals_as_insufficient():
    boundary = ds.create_boundaries(pd.DataFrame([
        {
            "segment": 0, "vertex": vertex, "temperature": 280.0 + vertex,
            "field": 2.0, "field_direction": "001", "branch": "equilibrium",
            "phase_a": "cubic", "phase_b": "tetragonal", "boundary_type": "label_based",
        }
        for vertex in range(2)
    ]))
    supported, evidence = classify_boundary_support(boundary, pd.DataFrame(
        {"segment": [0], "vertex": [0], "n_bootstrap": [5], "interval_excludes_zero": [True]}
    ))
    assert supported.table.empty
    assert evidence["boundary_status"].tolist() == ["insufficient_evidence"] * 2


def test_supercritical_endpoint_is_last_supported_field_of_an_unordered_pair():
    boundary = ds.create_boundaries(pd.DataFrame([
        {
            "segment": 0, "vertex": vertex, "temperature": 280.0 - field,
            "field": field, "field_direction": "001", "branch": "equilibrium",
            "phase_a": "tetragonal", "phase_b": "cubic", "boundary_type": "label_based",
        }
        for vertex, field in enumerate((0.0, 1.0, 2.5))
    ]))
    endpoint = supercritical_endpoints(boundary)
    assert endpoint.to_dict("records") == [{
        "field_direction": "001", "branch": "equilibrium", "phase_a": "cubic",
        "phase_b": "tetragonal", "critical_field": 2.5,
    }]
