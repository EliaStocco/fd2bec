# Phase-diagram file format (`phase-diagram-dataset/1`)

Every method that produces a temperature–field phase diagram (MD + clustering,
self-consistent phonons, literature data, ...) writes this format, and every
analysis and plotting command reads only this format. Files are plain text:
CSV for tables, JSON for metadata. `thermophase_validate FILE...` checks
them.

## Phase-diagram dataset

Two files sharing a stem:

- `<stem>.conditions.csv`: one row per thermodynamic condition;
- `<stem>.meta.json`: schema, method, phases, units and provenance.

### CSV rules

- UTF-8, comma-separated, one header row, `.` as decimal point.
- An empty field is a missing value.
- Floats use the shortest representation that reads back exactly (`0.1`,
  `0.30000000000000004`), so a write–read round trip is bit-exact.
- No two rows share (`temperature`, `field`, `field_direction`, `branch`).

### Columns

| Column | Required | Content |
|---|---|---|
| `temperature` | yes | K, positive |
| `field` | yes | field magnitude, MV/m, ≥ 0 |
| `field_direction` | yes | three Miller indices of the cubic parent, as text: `001`, `011`, `111`, `1-10` |
| `field_vector_x`, `field_vector_y`, `field_vector_z` | yes | unit vector of the field; must match `field_direction` |
| `branch` | yes | `equilibrium`, `heating` or `cooling` |
| `n_samples` | with phase information | samples behind the phase information |
| `n_effective` | no | effective number of independent samples |
| `fraction_<phase>` | one family\* | fraction of each declared phase; sums to 1 per row |
| `free_energy_<phase>` | one family\* | free energy per phase (units in the sidecar) |
| `phase_label` | one family\* | one phase name per condition |
| `obs_<name>` | no | scalar observable |
| `obs_<name>_<component>` | no | vector/tensor component (`x`; `xx`; `11`; ...) |
| `obs_<name>[_<component>]_stderr` | no | standard error, when declared |

\* If the sidecar's `phases` list is non-empty, at least one of these three
families must be present. An empty `phases` list means an observables-only
dataset, e.g. MD averages before merging with clustering fractions.

Fractions are what most consumers use. When only labels or free energies are
present, consumers derive one-hot fractions (the label, or the phase of
lowest free energy).

### Phase names

`cubic`, `tetragonal`, `orthorhombic`, `rhombohedral`, `monoclinic_MA`,
`monoclinic_MB`, `monoclinic_MC`, `unassigned` (clustering noise or missing
assignment). Producers map their own labels onto these names. Adding a name is
a schema change (`fd2bec/thermophase/phases.py`).

### Sidecar (`<stem>.meta.json`)

```json
{
  "schema": "phase-diagram-dataset/1",
  "method": "md-hdbscan",
  "method_version": null,
  "created": "2026-12-02T15:00:00+01:00",
  "material": "BaTiO3",
  "phases": ["cubic", "tetragonal", "orthorhombic", "rhombohedral", "unassigned"],
  "columns": {
    "temperature": {"units": "K", "description": "temperature"},
    "field": {"units": "MV/m", "description": "electric-field magnitude"},
    "field_direction": {"dtype": "string"},
    "obs_polarization_with_oxn": {"units": "e/Å^2", "components": ["x", "y", "z"]},
    "obs_dielectric_with_oxn": {"units": "1", "components": ["xx", "yy", "zz", "xy", "xz", "yz"],
                                "symmetric": true}
  },
  "provenance": {"config": {}, "inputs": [{"path": "...", "size": 0, "sha256": "..."}],
                 "versions": {"python": "...", "numpy": "..."}, "fd2bec_commit": "..."}
}
```

Rules: every CSV column is declared in `columns` (a multi-component entry
declares one column per component), every declared column exists, every
non-text column has `units` (`"1"` if dimensionless), `temperature` is in K
and `field` in MV/m. Readers accept any minor version of schema major 1 and
reject other majors.

## Boundary dataset (`phase-diagram-boundaries/1`)

`<stem>.boundaries.csv` + `<stem>.boundaries.meta.json`. One CSV row per
polyline vertex:

| Column | Content |
|---|---|
| `segment` | polyline index |
| `vertex` | 0, 1, ... along the polyline |
| `temperature`, `field` | K and MV/m; `field` is signed (negative values come from mirroring E → −E) |
| `field_direction`, `branch` | as in the dataset |
| `phase_a`, `phase_b` | the two phases on either side |
| `boundary_type` | `label_based`, `free_energy_crossing`, `hysteresis`, `spinodal` or `literature` |

For `spinodal` lines `phase_a` is the phase that stops existing and `phase_b`
is `unassigned` (no solution of `phase_a` beyond the line).

Datasets with `free_energy_<phase>` columns and no fractions are mapped by the
lowest interpolated free energy, and their default boundaries are
`free_energy_crossing` lines (see `SCP.md`).

Segment columns are repeated on every vertex. Boundary types are never merged:
figures draw each type with its own line style. The sidecar records the
source dataset (method, stem, SHA-256) and the extraction settings.

## Writing a new producer

Build a `pandas.DataFrame` with the columns above and call
`fd2bec.thermophase.dataset.create(table, method=..., phases=..., columns=...)`,
then `dataset.write(data, stem)`. Field vectors are derived automatically from
Miller-type `field_direction` labels. `create` validates; `write` refuses
invalid data. `fd2bec.thermophase.synthetic.toy_dataset` shows all three kinds
of phase information.
