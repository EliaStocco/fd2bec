# Proposal: splitting fd2bec into core, fd2bec and thermophase

Status: proposal, awaiting approval.

**Update (2026-11-23):** thermophase is first incubated as the subpackage
`fd2bec.thermophase` (branch `thermophase-incubation`) and split out once its API has
settled. Phases B–D below (workspace, core package, PyPI release) wait until
then; phase A (internal cleanup) remains useful but does not block. The
incubation rules are in `fd2bec/thermophase/README.md` and the import boundary is
enforced by `tests/thermophase/test_thermophase_import_boundary.py`.

Method: AST import scan of `fd2bec/`, review of the CLI scaffolding, the
symmetry and tensor code, CI and packaging, and PyPI name lookups
(2026-11-23). Test baseline from the last report: **567 passed, 3 skipped**.

## Key findings

1. **The name `phasemap` is already taken on PyPI.** Z2Pack's "Algorithm for
   calculating phase diagrams" (version 1.0.0) uses it, in the same field. A
   different distribution name is needed, and a different import name too, or
   the two packages would collide on `import phasemap`.
2. **PyPI will reject fd2bec as it is now.** The `mace-polar` extra contains
   `graph-longrange @ git+https://…`, and PyPI does not accept direct-URL
   dependencies.
3. **ASE already requires scipy and matplotlib** (checked in the metadata of
   the installed ase 3.28). A core that needs scipy therefore costs nothing
   beyond "numpy, ase, spglib".

---

## 1. Dependency map

### Internal dependencies of the library modules (CLI scripts left out), and the external packages each one needs

| Module | Uses (internal) | External |
|---|---|---|
| `__init__` (ATOL, SYMPREC, Basis, …; changes the global `spglib.error.OLD_ERROR_HANDLING`) | – | spglib |
| `resources` | – | stdlib |
| `_tensor_definition` | – | numpy |
| `acoustic_sum_rule` | – | numpy |
| `fit_diagnostics` | – | numpy, matplotlib (lazy) |
| `geometry` | – | numpy, ase |
| `io` | – | numpy, ase; spglib and pymatgen (lazy, CIF writers only) |
| `tensor_components` | root | numpy |
| `mathematics` | root | numpy, ase, scipy (`milp`, `linear_sum_assignment`) |
| `linear_system` | mathematics | numpy |
| `tools` | root, tensor_components | numpy, ase, spglib |
| `_tensor_base` | root, _tensor_definition, mathematics, tensor_components, `show` (lazy, inside a method, which breaks the cycle) | numpy |
| `tensor` | _tensor_base, _tensor_definition | numpy, ase |
| `atomic` (AtomicStructure) | root, mathematics, tensor, tools | numpy, ase, spglib, scipy, **pymatgen** (molecular point groups only) |
| `symmetry` | root, atomic, tensor | numpy, ase, **pandas** (`character_table_frame` only) |
| `show` | root, atomic, mathematics, symmetry, tensor_components | numpy, ase, spglib |
| `domain_variants` | symmetry (point-operation naming and group order only), tools (`ase2spglib_dataset`) | numpy, ase, scipy |
| `structure_alignment` | **atomic**, mathematics | numpy, ase |
| `displacements` | root, atomic, tensor | numpy, ase |
| `displacement_cache` | root | numpy, ase |
| `piezoelectric` | root, atomic, linear_system, tensor | numpy, ase, scipy |
| `relaxation`, `preparation_audit` | atomic/tensor, displacements | numpy, ase |
| `cli/__init__` (the `cli()` decorator, `KEYWORDS`, argparse types) | io, resources, **show** | stdlib |
| `cli/parser` | root | stdlib |
| `cli/fd2bec_help` | cli, show | stdlib |
| CLI scripts | everything | also pandas (`dPdR2bec`, `overview`, `space_group_dataset`), mace (lazy), matplotlib (lazy) |

### What the map shows

- **`cli/__init__` imports `show`, and `show` imports `atomic` and
  `symmetry`.** So every CLI, even `split_extxyz`, loads pymatgen, pandas and
  scipy. `show.py` has to be split before the CLI scaffolding can move to core.
- **`KEYWORDS` is defined in `cli/__init__.py`, not in `io`.** Six test or
  example files import it from `fd2bec.cli`.
- **`domain_variants` does not depend on `AtomicStructure` or on the tensor
  stack.** It is much cheaper to move than it looks.
- **`structure_alignment` depends on `AtomicStructure`,** so it can only move
  when `AtomicStructure` does.
- **Polarization unwrapping exists twice, with two different algorithms:**
  - `piezoelectric.unwrap_polarizations` aligns each snapshot to the nearest
    branch of a reference, using each strained cell's own quantum.
  - `build_dataset4dPdR` applies `np.unwrap` sequentially with a single cell.
- **`settings.mplstyle` is not used by any code.** It is only shipped as
  package data.
- **Some declared dependencies are never imported:** `tqdm`,
  `typing-extensions`, and the obsolete `argparse`, `pathlib` and
  `dataclasses` backports.

---

## 2. Proposed split

**Rule applied:** a module goes into core only if it is generic and has at
least two real consumers.

### Into core, phase 1

| Item | Justification |
|---|---|
| `ATOL`, `SYMPREC`, `Basis` → `core.constants` (fd2bec re-exports them; `BEC_NORM_THRESHOLD`, `ASR_TOL`, `float_format` stay in fd2bec) | Every moved module needs the shared tolerances. |
| `resources` | Needed by the CLI scaffolding. |
| `io`: `read`, `write`, `format_atoms`, `read_numeric_data`, `add_extxyz_data`, `write_tensor_extxyz`, `write_structure`, plus **`KEYWORDS`** | The extxyz conventions are shared by fd2bec, thermophase's MD adapter and the i-PI driver output. |
| `io`: espresso writers, symmetry CIF (pymatgen), BEC/piezo `add_*` helpers → **stay in fd2bec** | Single consumer; the CIF writer would pull in pymatgen. |
| `geometry` (frac↔cart) | Generic; fd2bec, SCP and MD analysis all need it. |
| `mathematics`: `wrap`, `find_mapping`, `invert_indices`, `append_one`/`remove_one`, `affine2homogeneous`/`homogeneous2affine` | Generic structure algebra used by the structure and symmetry code. |
| `mathematics`: `block_diag`, `rotate_rank3`, `zero_dipole_fractional_shifts` → **stay in fd2bec** | Each has one consumer (linear system, piezo CLIs, oxidation-number workflow). |
| `tools`: `ase2spglib_dataset`, `symbols2numbers`/`numbers2symbols`, `invert_mapping_to_list`, `shift_first_atom_to_origin` | Generic spglib/ASE helpers. |
| `tools`: `atoms2bec`, `tensor_data_from_atoms`, `tensor_from_atoms` → **move with the tensor stack** | Tied to the Tensor classes. |
| Polarization unwrapping → `core.polarization`, **one function with two modes** (nearest-to-reference and sequential) | Consumers: fd2bec (strain and dPdR), the MD adapter, the SCP driver. Also removes the existing internal duplication. Sequential unwrapping is only valid if consecutive frames change by less than half a quantum, so the function should check that. |
| CLI scaffolding: `cli()` decorator, `RedirectStdout`, argparse types, `git_metadata`, `python_environment`, `read_input_structures`, the help-listing logic | Every package with scripts needs it. The logo and package directory become parameters (today the git metadata is taken from fd2bec's own directory). |
| Shared parser: a **registry mechanism** plus the generic entries (`input_structure`, `output_structure`, `structure_index`, `symprec`, `data_*`) | Generic. The physics entries (`cartesian_amplitude`, `strain_amplitude`, `response_quantity`, `displacement_target`) stay in fd2bec. |
| `show`: generic printers (`print_input_arguments`, `print_scripts`, `print_matrix`, `print_cell`, `print_positions`, `print_structure`, frame helpers) | Used by the scaffolding. Tensor, symmetry and BEC printers go wherever their machinery goes. |
| Symmetry tier 1: point-group utilities from `symmetry.py` (`point_operation_name`, `generated_point_group_order`, generators, Cayley table, character table with pandas made lazy) and **`domain_variants`** | thermophase needs these unconditionally to merge clusters. Cheap: numpy, ase, spglib, scipy. |
| `settings.mplstyle` → **thermophase, not core** | No code consumer today. Move it to core only when a second package actually plots with it. |

### Stays in fd2bec

`linear_system`, `displacements`, `displacement_cache`, `acoustic_sum_rule`,
`piezoelectric` (minus unwrapping), `relaxation`, `preparation_audit`,
`fit_diagnostics`, `symmetrize_bec`, all `cli/*` scripts,
`structures/*.extxyz`, the aims templates and the MACE scripts. The future
`fd2bec[phonons]` subpackage also lives here. **Force-constant symmetrization
is SCP-specific, so by the "two consumers" rule it belongs in
`fd2bec[phonons]`, not in core** (see §5).

### The symmetry and tensor question (tier 2: Tensor, AtomicStructure, symmetrize, symmetry modes)

**Recommendation: put it in core, but as a separate, gated step (phase E),
not in the first release.**

**For moving it to core:**

- thermophase needs projections for its order-parameter diagnostics, and fd2bec
  uses them everywhere, so the "two consumers" rule is met.
- Making thermophase depend on fd2bec for this inverts the layering. thermophase
  would then pull in fd2bec's CLI, pandas and pymatgen dependencies, which is
  exactly what core is meant to prevent.
- Future packages will almost certainly want the same machinery.
- The scipy cost is zero, because ase already requires scipy.

**Against moving it now:**

- It adds a large API surface under semantic versioning.
- pymatgen would come along with it.
- The current per-operation atom mapping (Hungarian assignment, about O(N³)
  per operation) does not scale. Publishing it now would freeze that into a
  public API.

**Conditions for the gate:**

- pymatgen made lazy and moved into a `core[molecules]` extra (only
  non-periodic point groups need it).
- Periodic atom mapping replaced by lattice-index hashing, O(N) per operation.
- The API reviewed while core is still 0.x.

**In the meantime:** thermophase's projection diagnostics sit behind its `fd2bec`
extra. Domain-variant merging does not wait, because it moves in tier 1.

---

## 3. Monorepo layout

```
fd2bec/                          (repository)
├── pyproject.toml               # virtual workspace root, not published:
│                                #   [tool.uv.workspace] members = ["packages/*"]
│                                #   shared ruff/black/pylint/pytest config
├── uv.lock
├── packages/
│   ├── <core>/   pyproject.toml  src/<core>/  tests/
│   ├── fd2bec/   pyproject.toml  src/fd2bec/  tests/   (git mv of today's tree)
│   └── <thermophase>/ pyproject.toml src/<thermophase>/ tests/
├── tools/initialize.{sh,py}     # generalized: generates each package's pyproject.toml + scripts
├── docs/  examples/  notebooks/
└── .github/workflows/{ci.yml, release.yml, mace-polar.yml}
```

- **Per-package pyproject (fd2bec):**
  - `dependencies = ["<core>>=0.1,<0.2", …]`
  - `[tool.uv.sources] <core> = { workspace = true }`
  - extras: `phonons = ["phonopy…", "symfc…"]`, plus `mace-polar` without the
    git URL
- **Per-package pyproject (thermophase):** depends on `<core>` and `xarray`;
  extra `fd2bec = ["fd2bec>=…,<…"]`.
- **Generated pyproject:** `AGENTS.md` says `pyproject.toml` is generated by
  `tools/initialize.sh` and read-only. The proposal is to generalize the
  generator (one template per package) rather than hand-edit any pyproject.
  **This needs approval, because it changes that workflow.**
- **Versioning:** a static version in each template. Release tags are
  `core-v0.1.0`, `fd2bec-v0.1.0`, `<thermophase>-v0.1.0`, and the release job
  checks that the tag matches the pyproject version.
  - Core stays 0.x until the tier-2 API settles. In 0.x the minor version is
    the breaking one, so consumers pin `>=0.1,<0.2`.
- **CI (`ci.yml`):**
  - A matrix over package × Python, running
    `uv sync --package X --extra dev` and the full
    `uv run pytest packages/X/tests`. Today's CI only runs a hand-picked
    subset of test files. The whole suite takes about 50 s, so simply run
    everything on every push rather than add path filters.
  - A **lowest-direct** resolution job, plus a job that installs fd2bec
    against the **published** core. Inside a workspace, tests always run
    against the local core, so declared lower bounds and "fd2bec uses
    unreleased core API" would otherwise never be caught.
  - `mace-polar.yml` stays scoped to fd2bec.
- **Release (`release.yml`):** triggered on `*-v*` tags.
  - `uv build --package X --no-sources`.
  - Install the wheel in a clean environment and run a smoke test.
  - Publish with `pypa/gh-action-pypi-publish` (`id-token: write`), using one
    GitHub environment per package (`pypi-core`, `pypi-fd2bec`, …), each
    registered as a trusted publisher on its PyPI project. Use pending
    publishers for the first upload.
  - Publish to TestPyPI first.
  - Order: core is always tagged and published before any dependent package
    that needs it.

---

## 4. Migration plan

Each step is one commit or PR, and the full suite passes after each.

### Phase A: preparation inside the current single package

- **A0.** Create branch `monorepo` from `develop`, leaving out the uncommitted
  `ToDo.md` and `.vscode` changes. Record the baseline: 567 passed, 3 skipped.
- **A1.** Add safety-net tests:
  - a snapshot of every public name importable from each `fd2bec.*` module
    today, which must stay importable;
  - a check that every console-script entry point resolves and that `--help`
    exits 0.
- **A2.** Clean the packaging metadata through `template.toml`:
  - drop the unused or backport dependencies;
  - resolve the git-URL extra;
  - pin `spglib>=2.5` and remove the global `OLD_ERROR_HANDLING` mutation
    (still to verify that 2.5 is the right floor).
- **A3.** Split `show.py` into generic and tensor/symmetry parts, so
  `cli/__init__` imports only the generic part. Old names stay importable.
- **A4.** Move `KEYWORDS` into `io`, with `fd2bec.cli` re-exporting it.
- **A5.** Make the logo and package directory parameters of `cli()`, and the
  root package a parameter of the help listing.
- **A6.** Merge the two polarization-unwrapping algorithms into
  `fd2bec/polarization.py`. Add regression tests showing identical outputs on
  the existing data.
- **A7.** Split `tools.py` and `mathematics.py` into the generic and the
  specific halves, with re-exports.
- **A8.** Make pymatgen and pandas lazy imports in `atomic` and `symmetry`.
- **A9.** Add lattice-hash atom mapping for periodic structures, keeping
  Hungarian assignment as a fallback. Tests must show identical mappings.

### Phase B: workspace

- **B1.** `git mv` the package to `packages/fd2bec/src/fd2bec` and the tests
  alongside it. Then:
  - generalize `initialize.*`;
  - add the root workspace pyproject and `uv.lock`;
  - update CI, the docs paths and `generate_code_map.py`, which hard-codes
    `fd2bec/`.
- **B2.** Add an empty core skeleton and make fd2bec depend on it through the
  workspace source.

### Phase C: move to core, one module per commit

Order: constants and resources → geometry → generic mathematics → io and
`KEYWORDS` → spglib helpers → polarization → generic show → CLI scaffolding,
generic parser and help listing → point-group utilities and domain variants.

Each commit does the same things:

- `git mv` the file when the whole file moves (so `--follow` history is kept);
- move its tests to core;
- update fd2bec's internal imports to core, so the CLIs never print warnings;
- turn the old fd2bec module into a shim. For moved names, a module-level
  `__getattr__` (which works on 3.9) emits a `DeprecationWarning`; for whole
  modules, a shim module warns at import;
- add a test that the shim warns and still returns the same object.

Constants re-exported from the `fd2bec` root stay silent, because they are
part of fd2bec's own API.

### Phase D: first release

- **D1.** Release candidates on TestPyPI. Install them in a clean environment
  and run the CLI smoke tests.
- **D2.** `core` 0.1.0 on PyPI, then fd2bec.

### Phase E (gated): symmetry tier 2

Tensor, AtomicStructure, symmetrize and symmetry modes move to core, using the
same shim pattern.

### Phase F: thermophase skeleton

- The xarray data model with dimensions `(T, E, field_direction, branch)`.
- Boundaries are kept as separate typed objects or variables: free-energy
  crossing, label-based, hysteresis, spinodal. They are never merged into one
  "boundary" array.

### Phase G: `fd2bec[phonons]` with the SCP code

Shims are removed at fd2bec's next major version.

---

## 5. Risks and open questions

1. **Core name.** These were not registered on PyPI on 2026-11-23:
   `crystalcore`, `ferrocore`, `polarcore`, `fd2bec-core`. Avoid
   `fd2bec-core`, because thermophase and later packages would depend on a
   package named after fd2bec. Reserve the chosen name early. PyPI can also
   refuse names it considers too similar to existing ones.
2. **phasemap name.** It is taken (see Key findings). Decided: **`thermophase`**,
   with the tagline "A Python package to reconstruct thermodynamic phase
   diagrams" (not registered on PyPI on 2026-11-23). It replaces the interim
   name `phasediag`. Reserve `thermophase` on PyPI early.
3. **Python 3.9 reached end of life in October 2025.** Recent xarray, numpy
   and scipy releases require 3.10 or later; the exact cut-offs are not yet
   checked. Suggest `requires-python` per package: thermophase at 3.10 or later,
   core and fd2bec at 3.9 for now. The 3.9-syntax rule in `AGENTS.md` can stay
   as it is.
4. **First fd2bec version on PyPI.** It is 0.0.0 now. Should the first release
   be 0.1.0 or 1.0.0?
5. **Workspace drift.** Local tests can pass against unreleased core code. The
   lowest-direct and published-core CI jobs guard against that. Changes that
   touch both packages need release ordering.
6. **Data-format identifiers.** The sorting-map JSON says
   `"fd2bec sorting map"` and tensors serialize their definitions to JSON.
   Readers must keep accepting the old identifiers. No pickles were found, so
   moving classes won't break caches.
7. **Own scripts and notebooks.** `examples/`, `my_workflows/` and
   `notebooks/` import `fd2bec.*` paths. They will keep working but will print
   deprecation warnings.
8. **History.** Split modules lose per-line `git blame` history; whole-file
   `git mv` moves keep it.

### 9. Force-constant symmetrization for a 10×10×10 supercell (BaTiO3: 5 atoms, so N = 5000)

**Why the current approach doesn't scale:**

- A full force-constant matrix has (3N)² = 2.25·10⁸ entries, about 1.8 GB per
  copy.
- spglib returns 48 × 1000 = 48 000 operations for the supercell, because pure
  translations are included.
- The current matrix-free projector applies all of them on every
  matrix-vector product, about 10¹³ operations, and the mode basis needs one
  product per mode.
- Before that, building the atom maps alone means 48 000 Hungarian
  assignments on 5000×5000 cost matrices.

All of this is infeasible.

**The compact plan is right.** Translational invariance first, then the
remaining operations:

- Store Φ(0κ; lκ′): 15 × 15000 = 2.25·10⁵ entries, about 1.8 MB.
- Then apply only the **factor-group representatives (R|τ) of G/T**.
  "Point-group operations only" is exact only for symmorphic groups. The
  BaTiO3 field-induced subgroups P4mm, Amm2, R3m, Cm and Pm are all
  symmorphic, but generic code must keep τ.
- After applying an operation, translate the first index back into cell 0,
  using O(N) lattice arithmetic.

**How to combine the constraints:**

- Index-permutation symmetry, Φ_αβ(0κ, lκ′) = Φ_βα(0κ′, −lκ), maps entries
  within the compact form.
- The acoustic sum rule is a linear constraint, not a group average.
- Both constraint subspaces are invariant under the (orthogonal) space-group
  action. So their orthogonal projectors commute with the group projector, and
  **P = P_ASR · P_perm · P_G** is the projector onto the intersection. The
  sequential approach is therefore exact, not just an approximation.
- For SCP, it is better to fit directly in a symmetry-adapted basis, ideally
  with a pair cutoff, than to fit everything and symmetrize afterwards.

**Recommendation:**

- Use **symfc**, already planned as a dependency of `fd2bec[phonons]`, which
  works on compact, sparse representations. Benchmark it on 10×10×10 BaTiO3
  before writing a custom implementation (not benchmarked yet).
- Core only needs the O(N) atom mapping (step A9).
- Compute the centroid updates in the **primitive cell of the subgroup**
  (Γ-point modes, about 15 degrees of freedom) and tile them, rather than in
  the supercell.
- Symmetrizing Born charges on the supercell has the same problem. Reduce them
  to the primitive cell first, using the same translational argument.

---

## Decisions needed before starting

- the name of the core package;
- the Python floor for each package;
- the first fd2bec version on PyPI;
- whether `tools/initialize.sh` and `template.toml` may be generalized.
