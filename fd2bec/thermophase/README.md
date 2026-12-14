# fd2bec.thermophase (experimental, incubating)

*A Python package to reconstruct thermodynamic phase diagrams.*

Builds, compares and plots temperature–electric-field (T–E) phase diagrams
from several methods (molecular dynamics with clustering, self-consistent
phonons, literature data). Every method writes the same human-readable
*phase-diagram dataset* (a CSV table with one row per condition plus a JSON
sidecar with units and provenance). Analysis and plotting read only that
format and never depend on the method that produced it.

This code lives inside fd2bec **temporarily**. Once its API has settled, it
will be split into its own PyPI distribution named `thermophase` (`phasemap`,
the first choice, is taken on PyPI by an unrelated Z2Pack project). Shared code
will then move into a separate core package. See `PORTING_PLAN.md` in this
folder for the design and the port of the existing MD/clustering workflow, and
`RESTRUCTURING_PROPOSAL.md` at the repository root for the packaging plan.

## Commands

| Command | Role |
|---|---|
| `thermophase_cluster_train` | producer: HDBSCAN on MD snapshot features (train or reuse a model) |
| `thermophase_cluster_possibilistic` | possibilistic c-means memberships (each in [0, 1], not summing to 1) of every snapshot to fixed reference clusters, e.g. the zero-field HDBSCAN phases |
| `thermophase_cluster_to_dataset` | producer: cluster assignments → phase fractions dataset |
| `thermophase_cluster_plot_diagnostics` | producer diagnostics: features, clusters, pair plots |
| `thermophase_md_observables` | producer: per-condition MD averages (P, lattice, strain, dielectric tensor) |
| `thermophase_md_fit_correlations` | producer: correlation-function fits, correlation-length dataset |
| `thermophase_md_average_lattice_extxyz` | producer: structures with condition-mean cells |
| `thermophase_scp_to_dataset` | producer: self-consistent-phonon free energies (see `SCP.md`) |
| `thermophase_merge`, `thermophase_validate` | dataset tools |
| `thermophase_boundaries` | consumer: label-based boundaries or free-energy crossings and metastability limits |
| `thermophase_plot_phase_diagram` | consumer: phase maps, boundaries from several methods |
| `thermophase_plot_observable` | consumer: maps of any observable |
| `thermophase_plot_response` | consumer: dielectric and piezoelectric field derivatives |
| `thermophase_plot_uncertainty`, `thermophase_propose_conditions` | consumer: uncertainty, active learning |

The file format is specified in `FORMAT.md`; the port and its validation are
documented in `PORTING_PLAN.md`; the SCP producer in `SCP.md`.

## Why incubate instead of splitting now

The phase boundaries, the data model and which fd2bec helpers thermophase really
needs are still unknown. Splitting now would mean guessing the core API and
paying a semantic-versioning cost each time a guess is wrong. While incubating,
the set of fd2bec modules that thermophase actually imports records what core
must contain.

## Rules that keep the later split cheap

1. **One-way imports, enforced by a test**
   (`tests/thermophase/test_thermophase_import_boundary.py`):
   - `fd2bec.thermophase` may import only from the fd2bec modules listed in
     `ALLOWED_FD2BEC_MODULES` in that test. These are the future-core
     candidates. Adding a module to the list is a deliberate decision: it
     means that module must move to core at split time.
   - No other part of fd2bec may import `fd2bec.thermophase`.
2. **Heavy dependencies stay optional.** hdbscan, scikit-learn and joblib go
   into an `fd2bec[thermophase]` extra; xarray and netCDF, used only for the
   optional binary export, go into `fd2bec[thermophase-netcdf]`. Add them to
   `tools/template.toml` once the first one is needed. Import them lazily,
   never at module level, so plain fd2bec users don't pay for them, and so
   every `--help` works without them.
3. **Not public API until the split.**
   - Treat it as experimental in docstrings and documentation.
   - Avoid publishing an fd2bec release that presents `fd2bec.thermophase` as
     stable; once users import it, moving it requires deprecation shims.
   - CLI scripts live in `fd2bec/thermophase/cli/`, never in `fd2bec/cli/`,
     and are named `thermophase_*`. The tools that discover fd2bec commands
     (`tools/initialize.py`, `fd2bec-help`, `tools/generate_code_map.py`) must
     scan that folder too. At the split, only the module paths in
     `[project.scripts]` change.
4. **Saved data is independent of the package name.** Every saved dataset
   carries a schema identifier in its JSON sidecar (e.g.
   `"schema": "phase-diagram-dataset/1"`), never a package name or a Python
   module path, so files written now remain readable after the split or any
   rename.
5. **Tests live in `tests/thermophase/`,** so they move with the code.

## Design constraints for the data model

The full specification is in `PORTING_PLAN.md` (§4). In short:

- One row per **condition** (conditions are scattered, not on a regular grid),
  with temperature, field magnitude, field direction as a string (`001`), field
  vector and branch (equilibrium/heating/cooling).
- Phase information as fractions over a canonical phase vocabulary, per-phase
  free energies, or single labels; observables as `obs_*` columns with units.
- Keep boundary types distinct and never merge them: label-based, free-energy
  crossings, hysteresis, spinodals, literature.
- Human-readable text (CSV + JSON) by default; binary formats only as optional
  exports or method-internal objects, always with a JSON description.
