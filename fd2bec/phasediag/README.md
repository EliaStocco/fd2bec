# fd2bec.phasediag (experimental, incubating)

Builds and plots temperature–electric-field (T–E) phase diagrams from several
methods (self-consistent phonons, molecular dynamics, clustering, literature
data) using one common data model: an xarray Dataset on a (T, E) grid, with
dimensions for field direction and heating/cooling branch.

This code lives inside fd2bec **temporarily**. Once its API has settled, it
will be split into its own PyPI distribution named `phasediag` (the first
choice, `phasemap`, is taken on PyPI by an unrelated Z2Pack project). Shared
code will then move into a separate core package. See `RESTRUCTURING_PROPOSAL.md` at the
repository root for the full plan.

## Why incubate instead of splitting now

The phase boundaries, the data model and which fd2bec helpers phasediag really
needs are still unknown. Splitting now would mean guessing the core API and
paying a semantic-versioning cost each time a guess is wrong. While incubating,
the set of fd2bec modules that phasediag actually imports records what core
must contain.

## Rules that keep the later split cheap

1. **One-way imports, enforced by a test**
   (`tests/phasediag/test_phasediag_import_boundary.py`):
   - `fd2bec.phasediag` may import only from the fd2bec modules listed in
     `ALLOWED_FD2BEC_MODULES` in that test. These are the future-core
     candidates. Adding a module to the list is a deliberate decision: it
     means that module must move to core at split time.
   - No other part of fd2bec may import `fd2bec.phasediag`.
2. **Heavy dependencies stay optional.** xarray and anything else heavy go into
   an `fd2bec[phasediag]` extra (added to `tools/template.toml` once the first
   such dependency is needed). Import them lazily, never at module level in
   `__init__.py`, so plain fd2bec users don't pay for them. Recent xarray
   releases may require Python ≥ 3.10; check before relying on the 3.9 floor.
3. **Not public API until the split.**
   - Treat it as experimental in docstrings and documentation.
   - Avoid publishing an fd2bec release that presents `fd2bec.phasediag` as
     stable; once users import it, moving it requires deprecation shims.
   - No CLI scripts for now. `tools/initialize.py` registers everything under
     `fd2bec/cli/` as an fd2bec command, and those would have to be renamed at
     the split.
4. **Saved data is independent of the package name.** Datasets written to disk
   carry a schema identifier in their attributes (e.g.
   `attrs["schema"] = "phase-diagram/1"`), never a Python module path, so files
   written now remain readable after the split and the rename.
5. **Tests live in `tests/phasediag/`,** so they move with the code.

## Design constraints for the data model

- Coordinates: temperature `T`, field magnitude `E`, plus dimensions for field
  direction and branch (heating/cooling).
- Keep boundary types distinct and never merge them into one "boundary" array:
  free-energy crossings, label-based boundaries, hysteresis, spinodals.
- One adapter per source (SCP, MD, clustering, literature) writing into the
  common model.
