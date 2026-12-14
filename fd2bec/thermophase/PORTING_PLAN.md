# Porting plan: collective-variable phase-diagram workflow → `fd2bec.thermophase`

> **How to use this file.** This is an instruction document for whoever
> (person or coding agent) ports the workflow. Read it completely before
> changing anything. Sections marked **DECISION** contain a recommended default;
> the author edits them before work starts. If something here conflicts with
> `AGENTS.md`, `AGENTS.md` wins. If the source code and this plan disagree on
> what the workflow does, the source code is authoritative: report the
> discrepancy instead of guessing.

---

## 1. Goal

Move the temperature–electric-field phase-diagram workflow (HDBSCAN on
collective variables, plus observables over the resulting diagram) into the
incubating subpackage `fd2bec.thermophase`. Organize it so that:

1. **Clustering is only one way of producing a phase diagram.** Other methods
   will produce diagrams too: self-consistent phonons (SCP), literature data,
   other clustering or labelling schemes.
2. **Every method writes the same file format,** the *phase-diagram dataset*
   (§4).
3. **Everything downstream reads only that format.** This covers grids,
   boundaries, uncertainty, active-learning proposals, response functions and
   all plotting, which must know nothing about how the diagram was produced.
4. **`fd2bec/thermophase/` can later be lifted out** as the standalone
   distribution `thermophase` with as few edits as possible.

The port has two stages, in this order:

1. **Faithful port.** Reproduce the existing outputs numerically, now routed
   through the dataset. No scientific changes.
2. **Improvements** (§10). Each one is opt-in or explicitly approved, and each
   is validated against the faithful port.

## 2. Source

- Location (outside this repository, not under version control):
  `/home/stoccoel/Documents/PIEZO/phase-diagram/collective_variable_analysis/configurable_workflow`
- **Never modify, move or delete anything in the source folder.** It is about
  6.5 GB, mostly data and results. Copy only small fixtures (§8).
- Entry point: `run_all.sh`, which runs 21 scripts in sequence for each run.
  A run is `config/base.json` plus overlays, deep-merged, with lists replacing
  lists.
- Inputs are MD snapshot tables (`data/snapshot_features.iter=*.csv`) with
  columns `temperature, field_direction, field_intensity,
  dipole_without_oxn_{x,y,z}, dipole_with_oxn_{x,y,z}, cell_volume, a, b, c,
  alpha, beta, gamma`. There are 100 snapshots per condition and three field
  directions.
- Extra inputs: correlation-fit tables (`data/correlation_fits*.csv`) and a
  template EXTXYZ for the average-lattice structures.
- Third-party dependencies: numpy, pandas, scipy, matplotlib, scikit-learn,
  hdbscan (the standalone package, needed for `approximate_predict`), joblib.

## 3. Architecture: producers → dataset → consumers

```
 method-specific producers            common format             method-agnostic consumers
 ─────────────────────────            ─────────────             ─────────────────────────
 md/          snapshot tables  ─┐
              → condition        │
                observables      ├──►  phase-diagram dataset ──►  analysis/  grids, boundaries,
 clustering/  snapshot features  │     (CSV + JSON pair,            uncertainty, proposals,
              → phase fractions ─┘      §4, validated)              field-derivative responses
 scp/         free energies           ▲                                   │
              per phase ──────────────┤                                   ▼
 literature/  (future) digitized      │                           boundary dataset (§4.3)
              boundaries/labels ──────┘                                   │
                                                                          ▼
                                                                  plotting/  (reads only
                                                                  the two datasets)
```

Rules, enforced by tests (§8):

- **Consumers never import producers.** `analysis/` and `plotting/` must not
  import `md/`, `clustering/` or any future method package. Their only inputs
  are datasets that pass validation.
- **Producers never import `plotting/`.** A method's own diagnostic figures
  (for example HDBSCAN pair plots) live in that method's package and may use
  only `plotting/style.py`.
- **Method-specific intermediate files** (snapshot-level cluster assignments,
  model bundles, correlation fits) stay inside the method's output folder. No
  consumer reads them.
- **Agnosticism test.** Build a dataset synthetically, with no MD and no
  clustering. For example, one-hot fractions from a toy Landau free energy, and
  one "literature" dataset holding only labels. Every analysis and plotting
  command must run on it. This test is what proves agnosticism.

## 4. The common format (human-readable by default)

**Principle.** Every file passed between steps is plain text: it can be
opened in an editor, diffed with git, and read from any language without
fd2bec. That means CSV for tables and JSON for metadata and configuration.
Binary files are allowed only:

- as an **optional export** for very large datasets (§4.5); or
- for **method-internal objects** with no text equivalent, such as the fitted
  HDBSCAN model. Such a file always comes with a JSON description, and no
  consumer ever reads it.

The text files are the defaults, and they are the reference format in tests.

### 4.1 Phase-diagram dataset (condition level)

A dataset is **two files sharing a stem**:

- `<stem>.conditions.csv`: one row per condition. Conditions are
  **scattered**, as active learning produces them, so there is no regular
  grid.
- `<stem>.meta.json`: schema version, method, provenance, phase list, and the
  description and unit of every column.

Readers accept either file path or the bare stem.

CSV format:
- UTF-8, comma separator, `.` decimal point, one header row, no index column;
- an empty field means missing;
- floats are written with Python's shortest round-trip representation
  (`repr`, e.g. `0.1`, not `0.10000000000000001`), so writing and then reading
  a dataset is bit-exact and the numbers stay readable.

| Column(s) | Required | Meaning |
|---|---|---|
| `temperature` | yes | K |
| `field` | yes | field magnitude, MV/m |
| `field_direction` | yes | three Miller indices of the cubic parent, e.g. `001`, `011`, `111`, `1-10`; always text, never an integer, and must match `field_vector` |
| `field_vector_x`, `_y`, `_z` | yes | unit vector of the field |
| `branch` | yes | `equilibrium`, `heating` or `cooling` |
| `n_samples` | with phase information | number of samples behind the phase information (observables record their own counts as observables) |
| `n_effective` | no | effective sample size, if known |
| `fraction_<phase>` | one of the three | fraction per canonical phase (§4.2); sums to 1 per row, including `fraction_unassigned` |
| `free_energy_<phase>` | one of the three | per-phase free energy (SCP-type methods) |
| `phase_label` | one of the three | single label (literature); fractions are then derived as one-hot |
| `obs_<name>` | no | scalar observable |
| `obs_<name>_<component>` | no | vector or tensor component: `_x`, `_y`, `_z`; `_xx`, `_xy`, …; Voigt `_1` … `_6` |
| `obs_<name>[_<component>]_stderr` | no | standard error |

Example sidecar (abridged):

```json
{
  "schema": "phase-diagram-dataset/1",
  "method": "md-hdbscan",
  "method_version": "fd2bec <version>",
  "created": "2026-11-23T12:00:00+01:00",
  "material": "BaTiO3",
  "phases": ["cubic", "tetragonal", "orthorhombic", "rhombohedral", "unassigned"],
  "columns": {
    "temperature": {"units": "K"},
    "field": {"units": "MV/m"},
    "fraction_cubic": {"units": "1"},
    "obs_polarization_without_oxn": {
      "units": "e/Å^2", "components": ["x", "y", "z"],
      "description": "condition mean of dipole/volume, dipoles without oxidation numbers"
    },
    "obs_dielectric": {
      "units": "1", "components": ["xx", "xy", "xz", "yy", "yz", "zz"], "symmetric": true
    }
  },
  "provenance": {
    "config": {},
    "inputs": [{"path": "data/snapshot_features.iter=0.csv", "sha256": "…"}],
    "versions": {"numpy": "…", "hdbscan": "…"},
    "fd2bec_commit": "…"
  }
}
```

Validation rules:
- **CSV and sidecar must agree exactly:**
  - every CSV column is declared in `columns`, and every declared column
    exists;
  - multi-component observables list their components;
  - every physical column has `units`.
- If `phases` is non-empty, at least one of the `fraction_*`, `free_energy_*`
  and `phase_label` column families is present. A dataset with an empty
  `phases` list holds observables only (e.g. MD observables before merging
  with clustering fractions).
- Temperature is in K and field magnitude in MV/m; producers convert.
- No two rows share (temperature, field, field_direction, branch).
- `fraction_*` columns cover exactly the sidecar's `phases`.

Implementation notes (step 1, done): `dataset.py` also provides
`problems()` (all violations as a list), `PhaseDiagramData.fractions()`
(one-hot from labels or lowest free energy when no fractions are stored),
`observable()`, `select()`, and the boundary counterparts
(`create_boundaries`, `write_boundaries`, `read_boundaries`).
`provenance.py` builds the `provenance` block (file hashes, versions, fd2bec
commit with a `+dirty` flag). `synthetic.py` builds toy datasets of all three
kinds from one free-energy model, for the agnosticism tests.

### 4.2 Canonical phase vocabulary (`phases.py`)

- **Fixed names:** `cubic`, `tetragonal`, `orthorhombic`, `rhombohedral`,
  `monoclinic_MA`, `monoclinic_MB`, `monoclinic_MC`, `unassigned`.
- **Extending the list** is a schema change. Record it in `phases.py` with a
  short physical definition.
- **Producers map their own labels to this vocabulary.** For HDBSCAN, the
  cluster→phase mapping is a clustering setting. Noise maps to `unassigned`.
- **Display properties are defined once,** in `phases.py` and
  `plotting/style.py`: colours, display order, short labels (C/T/O/R/…).
  Plotting never sees method-specific labels.

### 4.3 Boundary dataset

Computed by `analysis/` from a phase-diagram dataset, or supplied directly by
a producer (e.g. literature). Again two files sharing a stem:

- `<stem>.boundaries.csv`: one row per polyline vertex. Columns:
  - `segment`, `vertex`, `temperature`, `field`;
  - the segment's `field_direction`, `branch`, `phase_a`, `phase_b`, and
    `boundary_type`, repeated on every row so that each row stands alone.
  - `boundary_type` is one of `label_based`, `free_energy_crossing`,
    `hysteresis`, `spinodal`, `literature`.
- `<stem>.boundaries.meta.json`:
  - `schema = "phase-diagram-boundaries/1"`;
  - the source dataset's stem, method and SHA-256;
  - the extraction settings. These matter because smoothing widths change the
    result.

Boundary types are never merged. Plotting styles them by type.

### 4.4 Other files

Same rule: text first.

| File | Format |
|---|---|
| Snapshot-level cluster assignments | CSV |
| Active-learning proposals | CSV |
| Correlation fits | CSV |
| Average-lattice structures | EXTXYZ |
| Run metadata | JSON |
| Configuration | JSON |

- **Clustering model:** `hdbscan_model.joblib` is binary; it is needed for
  `approximate_predict` on new iterations. It comes with
  `hdbscan_model.json`, which records:
  - the features;
  - the scaler's centre and scale values, as numbers;
  - the hyperparameters;
  - the cluster→phase mapping;
  - the training data hashes and package versions.

  Everything needed to *understand* the model is readable without unpickling
  it.
- **Figures:** each figure command writes, next to its PDF, a CSV of the
  condition-level values it plotted.
  - Gridded (interpolated) values are written only with `--save-grid-data`,
    because they can reach several MB.

### 4.5 Implementation (`dataset.py`)

- **In-memory form:** a small class `PhaseDiagramData`, holding a pandas
  `DataFrame` (the CSV rows) plus a metadata object (the sidecar). pandas is
  already an fd2bec dependency, so **the default format adds no new
  dependency.**
- **Functions:**
  - `create(...)`, `validate(data)`, `write(data, stem)`, `read(path_or_stem)`;
  - `concat(datasets)` for merging iterations of the same method;
  - `merge(datasets)` for joining phase information and observables on the
    same conditions.
  - `read` validates and raises a clear error naming the violated rule;
    `write` refuses an invalid dataset.
- **Compatibility:** reading tolerates unknown extra columns that are
  declared in the sidecar, so newer producers stay readable. An unknown major
  `schema` version is an error.
- **Optional binary form:** for very large datasets, `to_xarray()` and a
  netCDF export (`thermophase_convert --to netcdf`, with `--to text` back).
  These are behind a separate extra, `fd2bec[thermophase-netcdf]` (xarray, plus
  a netCDF engine), and imported lazily.
  - Every command still reads and writes text by default.
  - Tests use text as the reference format.
  - This also keeps xarray's Python-version constraints off the default path.

## 5. Mapping of source files

| Source file | Role | Target |
|---|---|---|
| `workflow_config.py` | overlay JSON, paths, rewriting module globals | `config.py` (no globals rewriting, §6) |
| `lattice_invariants.py` | cell metric, Hencky strain, distortion, direction invariants | `md/lattice.py`, `md/polarization.py` |
| `reduce_species_features.py` | column reduction | `md/io.py` |
| `features.py` (derivation part) | \|P\|ⁿ and lattice features | `md/features.py` |
| `train_hdbscan.py` | scaling, HDBSCAN fit/reuse, relabelling, bundle, diagnostics | `clustering/hdbscan_model.py`, `clustering/diagnostics.py` |
| condition-summary part of `boundaries.py` | per-condition phase counts | `clustering/to_dataset.py` (writes the `fraction_<phase>` columns and `n_samples`) |
| averages in `phase_boundaries_polarization*`, `*_lattice_*`, dielectric | condition means and covariances from snapshots | `md/observables.py` (writes `obs_*` columns into the dataset) |
| `phase_boundaries_dielectric_tensor.py` (computation) | ε from cov(P) | `md/observables.py` (fluctuation formula needs snapshots) |
| `phase_boundaries_differential_dielectric.py`, `phase_boundaries_piezoelectric_{tensor,components}.py`, `phase_boundaries_field_aligned_piezoelectric.py` (computation) | ∂⟨P⟩/∂E, ∂(strain)/∂E, d_iJ, field-aligned decomposition | `analysis/response.py`: works on `obs_polarization` / `obs_strain` from **any** method |
| `fit_*_correlations.py`, `phase_boundaries_correlation_length.py` (input part) | correlation fits | `md/correlation.py` (writes `obs_correlation_length`) |
| `create_average_lattice_extxyz.py` | condition-mean cells → EXTXYZ | `md/structures.py` |
| `phase_boundaries.py`, `phase_diagram.py`, `boundaries.py` (computation) | interpolation, smoothing, pairwise boundaries, dominant phase | `analysis/grids.py`, `analysis/boundaries.py`, `analysis/phase_map.py` |
| `irregular_condition_maps.py` | masked triangulation | `analysis/grids.py` |
| `phase_diagram_uncertainty.py`, `propose_uncertain_conditions.py` | uncertainty from fractions, proposals | `analysis/uncertainty.py`, `analysis/proposals.py` |
| all figure code | drawing | `plotting/` (reads datasets only) |
| `features.py`, `features_by_field_direction_temperature.py`, `cluster.py` (figures) | snapshot-level feature and cluster plots | `clustering/diagnostics.py`: method-specific, not general plotting |
| `plot_scaled_correlation_functions.py`, `plot_correlation_fit_predictions.py` | fit diagnostics | `md/diagnostics.py` |
| `run_all.sh` | orchestration | `thermophase_workflow` (§7) |
| `*.ipynb` | exploration | not ported (§11) |

**Note on the dipole conventions.** `with_oxn` and `without_oxn` are two
observables (`obs_polarization_with_oxn`, `obs_polarization_without_oxn`) in
one dataset, not two datasets.

## 6. Configuration

- **Keep the overlay mechanism:** an ordered list of JSON files, deep-merged,
  with lists replacing lists. The existing runs in `run_all.sh` must stay
  reproducible.
- **Replace the module-globals rewriting** (`configure_module`) with typed,
  frozen dataclasses, one per step, e.g. `ClusteringSettings`,
  `BoundarySettings`, `MapStyle`. Unknown keys are errors.
- **Producer and consumer settings stay separate.**
  - Producer settings are recorded in the dataset's `provenance`.
  - Consumer settings (smoothing, grid size, limits, colours) apply to every
    method identically.
- **Path rules:**
  - output paths are relative to `output_root`;
  - input paths are relative to the directory of the **first** config file.
- **DECISION (config schema).**
  - *Recommended:* a new snake_case schema, with sections `md`, `clustering`,
    `analysis`, `plotting`, plus `thermophase_convert_config` to translate the
    old `scripts.<name>.UPPER_CASE` overlays.
  - *Alternative:* accept the old schema directly.

## 7. Layout and command-line scripts

```
fd2bec/thermophase/
├── __init__.py          # docstring only; no heavy imports
├── README.md            # incubation rules and data-model summary
├── PORTING_PLAN.md      # this file
├── dataset.py           # §4.1, §4.3, §4.5: create, validate, read, write, concat, merge, convert
├── phases.py            # §4.2 canonical vocabulary
├── config.py            # overlay JSON → frozen dataclasses
├── md/                  # PRODUCER: MD snapshot tables → condition observables
│   ├── io.py  lattice.py  polarization.py  features.py
│   ├── observables.py  correlation.py  structures.py  diagnostics.py
├── clustering/          # PRODUCER: snapshot features → phase fractions
│   ├── hdbscan_model.py  relabel.py  to_dataset.py  diagnostics.py
├── analysis/            # CONSUMER: datasets → derived datasets/tables
│   ├── grids.py  boundaries.py  phase_map.py  response.py
│   ├── uncertainty.py  proposals.py
├── plotting/            # CONSUMER: draws datasets on axes; no physics
│   ├── style.py  maps.py  observables.py  uncertainty.py
└── cli/
    └── <one module per command>
```

Command requirements:

- Use fd2bec's scaffolding: the `@cli(prepare_parser, description)` decorator,
  and `add_shared_argument` where an argument already exists.
- Define a module-level `description` string, so `fd2bec-help` lists the
  command.
- Do nothing at import time.
- Every name starts with `thermophase_`, because console-script names are a flat
  namespace shared with fd2bec.

| Command | Kind | Input → output |
|---|---|---|
| `thermophase_md_reduce_features` | producer (MD) | raw CSV → reduced CSV |
| `thermophase_md_observables` | producer (MD) | snapshot CSVs → dataset with `obs_*` columns (creates the dataset or adds to one) |
| `thermophase_md_fit_correlations` | producer (MD) | correlation data → fit tables, adds `obs_correlation_length` (`--model oz\|exponential\|damped_cosine`) |
| `thermophase_md_average_lattice_extxyz` | producer (MD) | snapshot CSVs + template → EXTXYZ per condition |
| `thermophase_cluster_train` | producer (clustering) | snapshot CSVs → model bundle, assignments, diagnostics (method folder) |
| `thermophase_cluster_to_dataset` | producer (clustering) | assignments + snapshot CSVs → dataset with `fraction_<phase>` columns |
| `thermophase_cluster_plot_diagnostics` | producer (clustering) | method folder → feature, cluster and pair plots |
| `thermophase_merge` | dataset tool | datasets of the same conditions (e.g. fractions + observables) → one dataset; refuses mismatched conditions |
| `thermophase_validate` | dataset tool | any dataset → report; exit code ≠ 0 if invalid |
| `thermophase_convert` | dataset tool | text dataset ↔ netCDF (optional extra, §4.5) |
| `thermophase_boundaries` | consumer | dataset → boundary dataset |
| `thermophase_plot_phase_diagram` | consumer | dataset (+ boundary datasets, possibly from several methods) → phase map PDF |
| `thermophase_plot_observable` | consumer | dataset + boundaries → map of any `obs_*` (`--observable NAME [--component …]`) |
| `thermophase_plot_response` | consumer | dataset + boundaries → ∂⟨P⟩/∂E, ∂strain/∂E maps (`--response …`) |
| `thermophase_plot_uncertainty` | consumer | dataset → uncertainty maps |
| `thermophase_propose_conditions` | consumer | dataset → proposal CSV per field direction, PDF |
| `thermophase_workflow` | orchestration | config stack → runs the selected producer and consumer steps |

- `thermophase_plot_phase_diagram` and `thermophase_plot_observable` accept
  **several boundary datasets**. That is how diagrams from different methods
  are compared on one figure (e.g. MD-clustering label-based boundaries over
  SCP free-energy crossings).
- **DECISION (granularity).** *Recommended:* the grouped commands above.
  *Alternative:* one command per source script.

### Tooling changes needed for `thermophase/cli/`

These tools currently scan only `fd2bec/cli/`:

1. `tools/initialize.py`: also scan `fd2bec/thermophase/cli/`, emitting a
   `# --- thermophase ---` group. Then run `./tools/initialize.sh`.
   - This regenerates the pylint section from the locally installed pylint, so
     review the diff of `pyproject.toml`.
2. `fd2bec/cli/fd2bec_help.py`: list commands from both roots.
   - Keep it AST-only: it must never import the scripts.
3. `tools/generate_code_map.py` (`cli_modules`) and its test: include the
   second root.
4. `tools/template.toml`: add the extra
   `thermophase = ["hdbscan", "scikit-learn", "joblib"]` and
   `thermophase-netcdf = ["xarray", "h5netcdf"]` (optional binary export only).
   - Check that hdbscan has wheels for Python 3.9 and the CI versions; it
     needs a compiler otherwise.
5. `.github/workflows/tests.yml`: install `.[dev,thermophase]` and run
   `tests/thermophase`.

## 8. Tests and validation

- **Import boundaries.** Extend `tests/thermophase/test_thermophase_import_boundary.py`:
  - the existing fd2bec ↔ thermophase rules, adding `fd2bec.cli` and
    `fd2bec.cli.parser` to `ALLOWED_FD2BEC_MODULES`;
  - `analysis/` and `plotting/` must not import `md/` or `clustering/`;
  - producers must not import `plotting/`, apart from `plotting/style.py`.
- **Schema tests:**
  - a valid dataset round-trips through CSV + JSON **bit-exactly** (floats,
    string `field_direction` such as `001`, empty fields as missing);
  - the optional netCDF conversion round-trips too (skipped without the extra);
  - every validation rule has a test with a dataset violating it, e.g.
    fractions not summing to 1, an integer `field_direction`, missing units,
    an unknown phase name, an unknown major schema version, a CSV column
    missing from the sidecar's `columns`, a declared column missing from the
    CSV, a tensor observable with an undeclared component.
- **Agnosticism test** (§3): synthetic datasets with no MD and no clustering,
  run through every consumer command.
- **Fixtures:** reduced copies of the snapshot tables in
  `tests/thermophase/data/`, under about 1 MB in total.
  - For example: all three directions, a few fields, about 8 temperatures
    spanning C/T/O/R, and 20 snapshots per condition.
  - Also a small correlation table and a tiny template EXTXYZ.
  - Record how the fixture was cut (script and seed) in
    `tests/thermophase/data/README.md`.
- **Analytic unit tests:**
  - cubic metric → distortion 0;
  - distortion is invariant under axis permutation and rotation;
  - closed-form Hencky values for tetragonal and rhombohedral metrics;
  - direction invariants for [001], [011], [111] give q_max = 1, ½, ⅓;
  - M_A/M_B sign convention;
  - smoothing preserves the sum of the fractions;
  - fluctuation formula on synthetic Gaussian P;
  - d_iJ reconstruction recovers a synthetic tensor exactly;
  - boundary extraction on a synthetic two-phase dataset with a known
    straight boundary.
- **Regression against the original workflow:**
  - Run the original scripts on the fixture (an environment with hdbscan is
    needed; the `fd2bec` pyenv environment lacks it) and store their CSVs.
  - The ported chain (producer → dataset → consumer) must reproduce them:
    `np.allclose` at tight tolerances, and identical cluster labels after
    relabelling.
- **CLI tests:**
  - every command returns 0 on `--help` without the optional dependencies;
  - fixture and synthetic runs with the Agg backend into `tmp_path`;
  - tests needing hdbscan or xarray use `pytest.importorskip`; the default
    text path never needs xarray.
- **Final acceptance:** `thermophase_workflow` on the full `data 0` configuration
  reproduces the numbers in the source folder's `results/` CSVs. Compare CSVs,
  not PDFs.

## 9. Step order

Each step is one commit, with the whole suite green: 570 passed, 3 skipped
before the port, plus the new tests.

0. Tooling (§7 list), the extra, the allowed-list
   additions, and the layering tests (passing trivially on empty packages).
   **Status: done.** Regenerating `pyproject.toml` also registered the
   pre-existing `check_prepared` script, which had never been added.
1. `phases.py` and `dataset.py`, with the schema tests and a synthetic-dataset
   factory in the test helpers. **The format comes first,** because everything
   else depends on it.
   **Status: done** (see the implementation notes in §4).
2. `analysis/grids.py`, `analysis/boundaries.py`, `analysis/phase_map.py`,
   `plotting/maps.py` + `thermophase_boundaries` and
   `thermophase_plot_phase_diagram`, all tested **on synthetic datasets only**.
   **Status: done.** Notes and deviations from the source:
   - Contour pieces are extracted with contourpy (`mpl2014`, corner mask,
     as Matplotlib's `contour`), one polyline per disconnected piece. The
     source used `path.vertices` of Matplotlib ≥ 3.8 paths, which concatenate
     all pieces of a level, so its figures joined separate pieces of the same
     phase pair (e.g. the E > 0 and mirrored E < 0 branches) with spurious
     straight segments. Boundary coordinates were never saved by the source.
   - Conditions are passed to `griddata` sorted by field, then temperature
     (the original's order). On rectangular condition sets the Delaunay
     triangulation is not unique and Qhull picks cell diagonals by input
     order, so without this the interpolated fractions (up to 0.08) and the
     boundaries moved with the CSV row order. With it, the boundary vertices
     of all nine original panels (3 runs × 3 directions, from the saved
     assignments) are identical to the original code's.
   - Mirroring E → -E is refused for `heating`/`cooling` data (a guard; the
     source has only equilibrium data, so results are unchanged).
   - One combined legend (phases, conditions, one entry per boundary source)
     replaces the source's two overlapping legends.
   - Shared argparse groups live in `thermophase/arguments.py`, because every
     module in `thermophase/cli/` is registered as a console script.
   - Each figure writes `<output>.plotted.csv` (per-condition fractions and
     dominant phase); `--save-grid-data` adds `<output>.grid.csv`.
3. `config.py`, `md/io.py`, `md/lattice.py`, `md/polarization.py`,
   `md/features.py`, with the analytic tests and fixtures.
   **Status: done.** `md/io.py` reads snapshot tables (first CSV defines the
   columns), zero-pads `field_direction` (`1 → 001`) and converts
   `field_intensity × 10 → MV/m` (the factor of every original T–E figure).
   `config.py` provides the overlay loader and `settings_from` (unknown keys
   are errors); the conversion of the old overlays comes with step 10.
   Fixtures: `tests/thermophase/data/` (deterministic subsets; see its README).
4. `clustering/` + `thermophase_cluster_train` and `thermophase_cluster_to_dataset`.
   Regression: the clustering dataset fed into step 2's commands reproduces
   the original phase-diagram CSVs.
   **Status: done.** Regression against the original scripts on the
   fixtures (training on all rows, subsampled training, reuse with
   `approximate_predict` on iterations 0 + 1): identical labels, membership
   strengths equal to 1e-16, identical renumbering and per-condition counts.
   On the full iteration-0 data the port and the original script also agree
   exactly with the same libraries. The saved October 2026 results differ at
   one snapshot per run (of 8,000 / 42,000 / 46,800) because they were made
   with hdbscan 0.8.42, scikit-learn 1.6.1 and numpy 1.26 (now 0.8.44, 1.7.2,
   2.2): borderline HDBSCAN assignments depend on library versions, which
   the model description JSON therefore records.
   The model is stored as `hdbscan_model.joblib` + `hdbscan_model.json`;
   `load_model` also reads the original `hdbscan_bundle.joblib` files.
5. `md/observables.py` + `thermophase_md_observables`, `thermophase_merge`,
   `plotting/observables.py`, `thermophase_plot_observable`.
   **Status: done.** One command covers all nine original observable
   figures: `--render smooth` (|P|, lattice maps), `phase-aware` (dielectric,
   one Gouraud triangulation per dominant phase), `direction-families` and
   `monoclinic-families`; `--field-aligned` maps n·ε·n, the transverse
   eigenvalues and |ε|_F. Checked against the original scripts on the full
   iteration-0 data: dielectric tensors and projections to 1e-15 relative;
   drawn arrays of |P|, lattice and direction maps identical to rounding
   (families identical at every grid point); phase-aware triangulations
   identical after sorting conditions (field, temperature) before Delaunay,
   as for the boundaries. Remaining pixel differences are labels/layout.
6. `analysis/response.py` + `thermophase_plot_response`.
   **Status: done.** `--response differential-dielectric | strain |
   strain-field-aligned | strain-components`; the MD producer adds the mean
   Hencky strain `obs_strain` (reference recorded in its column metadata).
   Sampled values at all 360 conditions match the original CSVs to ≤5e-14
   relative (χ, six strain derivatives, field-aligned invariants, d_iJ).
7. `analysis/uncertainty.py`, `analysis/proposals.py` + their commands.
   **Status: done.** `thermophase_plot_uncertainty`, `thermophase_propose_conditions`
   (`--settings` JSON = `ProposalSettings`; `--field-to-mv-per-m 10` also writes
   `field_intensity` in the simulation's input units, as the original did).
   On the saved assignments of all three original runs the 48 proposals are
   identical (T, E, direction, order, tier; scores to 1e-15) and the
   uncertainties agree to 4e-16. File names use three-index directions
   (`..._field_direction_001.csv`, not `_1.csv`). Note: with the default
   `max_triangle_edge = 0.25` (in plot-range units) sparse condition sets,
   e.g. 30 K × 5 MV/m spacing, mask every triangle and yield no candidates.
8. `md/correlation.py`, `md/diagnostics.py` + `thermophase_md_fit_correlations`.
   **Status: done.** Refits of all 936 raw curves reproduce the original
   exponential and damped-cosine tables (ξ, amplitudes, q, AICc to ~2e-16).
   Ornstein–Zernike fits came from an external cluster script
   (`plot_unit_cell_dipole_correlations.py`, not available locally), so
   their tables are read (`--fit-tables`), not refitted. Correlation lengths
   above 1000 Å (fit-cap hits) are stored as missing values; map
   interpolation skips them. Correlation-length maps
   (`thermophase_plot_observable --map-smooth-sigma 2 --colour-quantiles
   0.01 0.99 --mark-clipped --no-conditions`) are bit-identical to the
   original's drawn arrays and colour ranges.
9. `md/structures.py` + `thermophase_md_average_lattice_extxyz`;
   `clustering/diagnostics.py` + `thermophase_cluster_plot_diagnostics`.
   **Status: done.** All 468 original average-lattice structures are
   reproduced (same names, identical cells, positions to 1e-8 Å using one of
   them as template, since the original template no longer exists). The
   EXTXYZ info stores `field_direction` as the integer (as before) plus
   `field_direction_label = "[011]"`, bracketed because EXTXYZ readers parse
   `011` as the integer 11. Diagnostics read the run folder of
   `thermophase_cluster_train` (features from `clustering_summary.json`).
10. `thermophase_workflow`, `thermophase_validate`, `thermophase_convert`,
    converted example configs in `examples/thermophase/`, documentation of the
    format (`fd2bec/thermophase/FORMAT.md`), final acceptance run.
    **Status: done, with two deliberate changes.** `thermophase_validate` and
    `FORMAT.md` are in place. Orchestration is the bash script
    `~/Documents/PIEZO/phase-diagram-thermophase/run.sh` (requested by the
    author) instead of a Python `thermophase_workflow`, so no config
    converter was needed; `thermophase_convert` (netCDF) stays deferred (§12).
    `dataset.merge` matches conditions on temperature and field rounded to 8
    decimals (as the original merged its tables), because producers parse the
    same fields along different routes (e.g. `0.9600000000000002 × 10` vs a
    rounded table value); method-internal CSVs are read back with exact
    (`round_trip`) float parsing.

## 10. Improvements after the faithful port

Each item needs approval. Implement it as an option and compare against the
faithful-port output before making it a default.

1. **Phase naming from symmetry signatures** in `clustering/relabel.py`. Name
   each cluster from its centroid instead of its temperature rank:
   - q_max ≈ 1 → tetragonal; ≈ ½ → orthorhombic; ≈ ⅓ → rhombohedral;
   - |P| ≈ 0 with small distortion → cubic;
   - otherwise `unassigned`.

   Flag unexpected clusters instead of mislabelling them.
2. **Field-aware features:** add P·Ê and |P⊥|. Under a field, the fully cubic
   invariants cannot separate polarization parallel and perpendicular to E.
3. **Physical smoothing widths:** smoothing σ in K and MV/m everywhere. The
   older scripts use grid cells. Interpolate in coordinates scaled by those
   widths.
4. **Effective sample size:** fill `n_effective` from the fitted correlation
   times. Make the uncertainty measures use it, separating real coexistence
   from sampling noise.
5. **Unassigned is not a phase:** exclude `unassigned` from boundary
   extraction by default; report its fraction separately.
6. **Mirroring:** make E → −E mirroring an explicit analysis option, refused
   for `heating`/`cooling` branches.
7. **Domain alignment before fluctuation estimates:** check that ε from
   cov(P) aligns symmetry-equivalent domains, as the differential-χ script
   already does.
8. **Edge bias of field derivatives:** the responses smooth with σ_E = 2.5
   MV/m before differentiating, and `gaussian_filter(mode="nearest")` pads
   the grid edges with constant values; the kernel (4σ = 10 MV/m) spans half
   of a 0–20 MV/m map, so dP/dE and dε/dE are biased low near both field
   edges (≈0.8 % even at the centre for a linear test field), and below
   E = 0 the unmirrored maps are filled with constant values. Options: pad by
   linear extrapolation, mirror odd quantities with a sign change, or
   differentiate a local polynomial fit.
9. **Dipole branch:** verify upstream that dipoles come from unwrapped
   positions on one branch. The supercell quantum, about 6·10⁻⁴ e/Å², is
   about 10 times smaller than the typical |P|.

## 11. Out of scope

- The notebooks. If a notebook's logic is later needed, port its functions
  into the library; never import notebooks.
- `data/`, `results/`, `outputs/`, `active_learning/`, `error.txt`,
  `.ipynb_checkpoints/`.
- **Literature producer.** Only its *format compatibility* is in scope now,
  through the synthetic datasets of §8. (The SCP producer, free-energy
  crossings and metastability limits were added afterwards: see `SCP.md`.)
- Hysteresis boundary extraction. Its `boundary_type` value is reserved in the
  schema, so adding it later needs no format change.

## 12. Open decisions (edit before starting)

- [x] Default file format: CSV + JSON sidecar (implemented in step 1).
- [x] Optional netCDF export: deferred until a dataset becomes too large.
- [ ] Whether figure commands write their plotted condition values as CSV by
      default (recommended: yes).
- [ ] Canonical phase vocabulary (§4.2): add or remove names.
- [ ] Config schema: new snake_case schema with a converter (recommended), or
      the old schema.
- [ ] CLI granularity: grouped commands (recommended), or one per script.
- [ ] Command prefix: `thermophase_` (recommended).
- [x] Matplotlib style: none shipped for now (the source runs use
      `STYLE_PATH: null`); commands accept an optional style file.
- [ ] Which §10 improvements to schedule, and in what order.
- [ ] Fixture contents and size limit.
