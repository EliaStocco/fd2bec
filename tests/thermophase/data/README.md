# thermophase test data

## Snapshot fixtures

`snapshots_iter0.csv` and `snapshots_iter1.csv` are deterministic subsets of the
original collective-variable workflow's tables
(`configurable_workflow/data/snapshot_features.iter=0.csv` and `.iter=1.csv`),
cut with `make_fixtures.py` (no random numbers involved):

- iteration 0: all 3 field directions × 5 field intensities × 9 temperatures
  (70, 100, ..., 300 K) × the first 20 snapshots of each condition = 2700 rows;
- iteration 1: the first 20 snapshots of its first 4 conditions = 80 rows.

## Regression references (`reference/`)

Produced by running the **original** scripts (`train_hdbscan.py`,
`boundaries.py`, `phase_diagram.py`, unmodified copies) on the fixtures with
`config/base.json` + `config/polarization_lattice_direction_max.json` and:

| run | overlay |
|---|---|
| `full` | iteration 0, all 2700 rows used for training |
| `sampled` | iteration 0, `train_hdbscan.ANALYSIS_ROWS = 1500` (subsampling path) |
| `reuse` | iterations 0 + 1, `REUSE_MODEL_BUNDLE` = the `full` model (approximate_predict) |

Files: `<run>_assignments.csv` (source_row, cluster, membership_strength from
`training_assignments.csv`), `<run>_conditions.csv` (the original
`phase_diagram_hdbscan_conditions.csv`, field still in `field_intensity` units)
and `<run>_metadata.json` (selected keys of `training_metadata.json`).
Versions used: hdbscan 0.8.44, scikit-learn 1.7.2, numpy/pandas of the `fd2bec`
environment (2026-12-02).
