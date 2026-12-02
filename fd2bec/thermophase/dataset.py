"""The common, human-readable phase-diagram format.

Every method that produces a phase diagram (MD + clustering, self-consistent
phonons, literature data, ...) writes the same two-file dataset, and every
consumer (analysis, plotting) reads only this format:

``<stem>.conditions.csv``
    One row per thermodynamic condition (temperature, field magnitude, field
    direction, branch) with phase information and observables.
``<stem>.meta.json``
    Schema identifier, producing method, phase list, the unit and meaning of
    every CSV column, and provenance.

Boundaries extracted from a dataset are stored the same way
(``<stem>.boundaries.csv`` + ``<stem>.boundaries.meta.json``).

Floats are written with Python's shortest round-trip representation, so a
write followed by a read reproduces every value bit for bit. An empty CSV
field means a missing value.

The schema identifiers (``phase-diagram-dataset/1`` and
``phase-diagram-boundaries/1``) deliberately do not contain a package name, so
files stay readable when the code moves between packages.
"""

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from . import phases as phase_vocabulary
from .provenance import now_iso

PathLike = Union[str, Path]

DATASET_SCHEMA = "phase-diagram-dataset"
BOUNDARY_SCHEMA = "phase-diagram-boundaries"
SCHEMA_MAJOR = 1

CONDITIONS_SUFFIX = ".conditions.csv"
META_SUFFIX = ".meta.json"
BOUNDARIES_SUFFIX = ".boundaries.csv"
BOUNDARIES_META_SUFFIX = ".boundaries.meta.json"

TEMPERATURE_UNITS = "K"
FIELD_UNITS = "MV/m"

BRANCHES = ("equilibrium", "heating", "cooling")
BOUNDARY_TYPES = (
    "label_based",
    "free_energy_crossing",
    "hysteresis",
    "spinodal",
    "literature",
)

#: Columns that identify a condition. Two rows must never share all of them.
KEY_COLUMNS = ("temperature", "field", "field_direction", "branch")
FIELD_VECTOR_COLUMNS = ("field_vector_x", "field_vector_y", "field_vector_z")
CONDITION_COLUMNS = KEY_COLUMNS + FIELD_VECTOR_COLUMNS
STRING_COLUMNS = ("field_direction", "branch", "phase_label")

FRACTION_PREFIX = "fraction_"
FREE_ENERGY_PREFIX = "free_energy_"
OBSERVABLE_PREFIX = "obs_"

#: Tolerance on the sum of the phase fractions of one condition.
FRACTION_SUM_TOLERANCE = 1e-6
#: Tolerance on the norm and the direction of the field unit vector.
VECTOR_TOLERANCE = 1e-6
#: Decimals of temperature (K) and field (MV/m) used to match conditions when
#: merging datasets made by different producers (last-bit float differences
#: from different parsers or unit conversions must not split a condition).
MERGE_DECIMALS = 8

STANDARD_COLUMN_INFO: Dict[str, Dict[str, Any]] = {
    "temperature": {"units": TEMPERATURE_UNITS, "description": "temperature"},
    "field": {"units": FIELD_UNITS, "description": "electric-field magnitude"},
    "field_direction": {
        "dtype": "string",
        "description": "field direction as three Miller indices of the cubic parent, e.g. 001",
    },
    "field_vector_x": {"units": "1", "description": "field unit vector, x component"},
    "field_vector_y": {"units": "1", "description": "field unit vector, y component"},
    "field_vector_z": {"units": "1", "description": "field unit vector, z component"},
    "branch": {"dtype": "string", "description": "equilibrium, heating or cooling"},
    "n_samples": {"units": "1", "description": "number of samples behind the phase information"},
    "n_effective": {"units": "1", "description": "effective number of independent samples"},
    "phase_label": {"dtype": "string", "description": "single phase label per condition"},
}


class DatasetError(ValueError):
    """Raised when a dataset violates the phase-diagram format."""

    def __init__(self, problems: Sequence[str], what: str = "phase-diagram dataset"):
        self.problems = list(problems)
        super().__init__(f"Invalid {what}:\n" + "\n".join(f"  - {p}" for p in self.problems))


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------


def schema_id(name: str = DATASET_SCHEMA, major: int = SCHEMA_MAJOR) -> str:
    return f"{name}/{major}"


def parse_schema(value: Any) -> Tuple[str, int]:
    """Split ``"name/major[.minor]"`` into ``(name, major)``."""
    if not isinstance(value, str):
        raise DatasetError([f"'schema' must be a string such as {schema_id()!r}, got {value!r}"])
    match = re.fullmatch(r"([A-Za-z0-9_-]+)/(\d+)(?:\.\d+)?", value)
    if match is None:
        raise DatasetError([f"'schema' has an unrecognized form: {value!r}"])
    return match.group(1), int(match.group(2))


def direction_vector(label: str) -> Optional[np.ndarray]:
    """Return the unit vector of a Miller-type label such as ``"011"`` or ``"-110"``.

    Returns ``None`` for labels that are not three (optionally negative)
    digits, or that describe the zero vector.
    """
    if not isinstance(label, str) or re.fullmatch(r"(-?\d){3}", label) is None:
        return None
    vector = np.array([int(token) for token in re.findall(r"-?\d", label)], dtype=float)
    norm = np.linalg.norm(vector)
    return None if norm == 0 else vector / norm


def direction_label(value) -> str:
    """Return a three-index label: ``1 → "001"``, ``11 → "011"``, ``"111" → "111"``.

    Simulation tables often store the direction as an integer, which drops
    leading zeros; up to three digits are zero-padded back.
    """
    text = str(value).strip()
    if re.fullmatch(r"\d+\.0", text):  # integers read back as floats
        text = text[:-2]
    if re.fullmatch(r"\d{1,3}", text):
        return text.zfill(3)
    if re.fullmatch(r"(-?\d){3}", text):
        return text
    raise ValueError(f"Cannot interpret field direction {value!r} as three Miller indices.")


def column_bases(name: str, info: Dict[str, Any]) -> List[str]:
    """Return the CSV columns of one declared column (one per component)."""
    components = info.get("components")
    if not components:
        return [name]
    return [f"{name}_{component}" for component in components]


def declared_csv_columns(columns: Dict[str, Dict[str, Any]]) -> List[str]:
    """Return every CSV column implied by the sidecar's ``columns`` declarations."""
    expanded: List[str] = []
    for name, info in columns.items():
        bases = column_bases(name, info)
        expanded.extend(bases)
        if info.get("stderr"):
            expanded.extend(f"{base}_stderr" for base in bases)
    return expanded


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return "" if math.isnan(value) else repr(value)
    if value is pd.NA:
        return ""
    return str(value)


def _stem(path_or_stem: PathLike, suffixes: Sequence[str]) -> Path:
    text = str(path_or_stem)
    for suffix in suffixes:
        if text.endswith(suffix):
            return Path(text[: -len(suffix)])
    return Path(text)


_INTEGER = re.compile(r"[+-]?\d+")


def _parse_column(values: pd.Series) -> pd.Series:
    """Convert a column of CSV text exactly: integers, else Python floats, else text.

    Python's ``float()`` is correctly rounded, so every float written with
    ``repr`` reads back bit for bit, independently of the pandas version.
    Empty fields become missing values.
    """
    present = values[values != ""]
    if present.empty:
        return pd.Series(np.nan, index=values.index, dtype=float)
    if len(present) == len(values) and all(_INTEGER.fullmatch(v) for v in present):
        return values.astype(np.int64)
    try:
        return values.map(lambda v: float(v) if v != "" else np.nan).astype(float)
    except ValueError:
        return values.where(values != "", np.nan)


def read_table(path: PathLike, string_columns: Iterable[str] = ()) -> pd.DataFrame:
    """Read a CSV written by this package, with exact float values.

    ``string_columns`` stay text (e.g. ``field_direction``: ``001`` must not
    become 1); every other column is parsed by :func:`_parse_column`.
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    keep = set(string_columns)
    table = pd.DataFrame(index=raw.index)
    for name in raw.columns:
        column = raw[name]
        table[name] = column.where(column != "", np.nan) if name in keep else _parse_column(column)
    return table


def _read_csv(path: Path, string_columns: Iterable[str]) -> pd.DataFrame:
    return read_table(path, string_columns)


def _write_csv(path: Path, table: pd.DataFrame) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(list(table.columns))
        for row in table.itertuples(index=False, name=None):
            writer.writerow([_format_value(value) for value in row])


def _write_json(path: Path, document: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict):
        raise DatasetError([f"{path} must contain a JSON object"])
    return document


def _is_text_column(series: pd.Series) -> bool:
    return all(isinstance(value, str) for value in series.dropna())


# ----------------------------------------------------------------------------
# Phase-diagram dataset
# ----------------------------------------------------------------------------


@dataclass
class PhaseDiagramData:
    """A phase-diagram dataset in memory: CSV rows plus the JSON sidecar.

    Build instances with :func:`create` or :func:`read`; both validate.
    """

    table: pd.DataFrame
    meta: Dict[str, Any] = field(default_factory=dict)

    # --- metadata ---------------------------------------------------------

    @property
    def method(self) -> str:
        return self.meta["method"]

    @property
    def phases(self) -> List[str]:
        """Declared phases in canonical display order."""
        return phase_vocabulary.ordered(self.meta.get("phases", []))

    @property
    def columns(self) -> Dict[str, Dict[str, Any]]:
        return self.meta["columns"]

    def units(self, name: str) -> Optional[str]:
        return self.columns.get(name, {}).get("units")

    # --- phase information ------------------------------------------------

    @property
    def has_fractions(self) -> bool:
        return any(name.startswith(FRACTION_PREFIX) for name in self.table.columns)

    @property
    def has_free_energies(self) -> bool:
        return any(name.startswith(FREE_ENERGY_PREFIX) for name in self.table.columns)

    @property
    def has_labels(self) -> bool:
        return "phase_label" in self.table.columns

    @property
    def has_phase_information(self) -> bool:
        return self.has_fractions or self.has_free_energies or self.has_labels

    def fractions(self) -> pd.DataFrame:
        """Return phase fractions (columns = phase names, one row per condition).

        Fractions are read directly when present. Otherwise they are one-hot
        encodings of the phase label, or of the phase with the lowest free
        energy.
        """
        phases = self.phases
        if self.has_fractions:
            frame = self.table[[FRACTION_PREFIX + phase for phase in phases]].copy()
            frame.columns = phases
            return frame
        if self.has_labels:
            labels = self.table["phase_label"].fillna(phase_vocabulary.UNASSIGNED)
        elif self.has_free_energies:
            energy_phases = [p for p in phases if FREE_ENERGY_PREFIX + p in self.table]
            energies = self.table[[FREE_ENERGY_PREFIX + p for p in energy_phases]].to_numpy(float)
            labels = pd.Series(
                [
                    energy_phases[int(np.nanargmin(row))]
                    if np.isfinite(row).any()
                    else phase_vocabulary.UNASSIGNED
                    for row in energies
                ],
                index=self.table.index,
            )
        else:
            raise DatasetError(["dataset holds no phase information (observables only)"])
        frame = pd.DataFrame(0.0, index=self.table.index, columns=phases)
        for phase in phases:
            frame.loc[labels == phase, phase] = 1.0
        return frame

    # --- observables ------------------------------------------------------

    def observables(self) -> List[str]:
        """Return declared observable names, without the ``obs_`` prefix."""
        return [
            name[len(OBSERVABLE_PREFIX) :]
            for name in self.columns
            if name.startswith(OBSERVABLE_PREFIX)
        ]

    def components(self, observable: str) -> List[str]:
        """Return the component labels of an observable (empty for scalars)."""
        info = self.columns.get(OBSERVABLE_PREFIX + observable)
        if info is None:
            raise KeyError(f"Unknown observable {observable!r}; available: {self.observables()}")
        return list(info.get("components") or [])

    def observable(self, observable: str, *, stderr: bool = False) -> np.ndarray:
        """Return an observable as ``(n,)`` or ``(n, n_components)`` array."""
        name = OBSERVABLE_PREFIX + observable
        info = self.columns.get(name)
        if info is None:
            raise KeyError(f"Unknown observable {observable!r}; available: {self.observables()}")
        if stderr and not info.get("stderr"):
            raise KeyError(f"Observable {observable!r} has no standard errors.")
        bases = column_bases(name, info)
        columns = [f"{base}_stderr" for base in bases] if stderr else bases
        values = self.table[columns].to_numpy(float)
        return values[:, 0] if not info.get("components") else values

    # --- conditions -------------------------------------------------------

    def field_directions(self) -> List[str]:
        """Return the field-direction labels, sorted."""
        return sorted(self.table["field_direction"].dropna().unique().tolist())

    def branches(self) -> List[str]:
        return [b for b in BRANCHES if b in set(self.table["branch"])]

    def select(
        self, *, field_direction: Optional[str] = None, branch: Optional[str] = None
    ) -> "PhaseDiagramData":
        """Return the rows of one field direction and/or branch (metadata unchanged)."""
        mask = np.ones(len(self.table), dtype=bool)
        if field_direction is not None:
            mask &= (self.table["field_direction"] == field_direction).to_numpy()
        if branch is not None:
            mask &= (self.table["branch"] == branch).to_numpy()
        return PhaseDiagramData(self.table.loc[mask].reset_index(drop=True), dict(self.meta))

    def copy(self) -> "PhaseDiagramData":
        return PhaseDiagramData(self.table.copy(), json.loads(json.dumps(self.meta)))


def problems(data: PhaseDiagramData) -> List[str]:
    """Return every rule ``data`` violates (empty when valid)."""
    found: List[str] = []
    meta, table = data.meta, data.table

    # --- sidecar ----------------------------------------------------------
    for key in ("schema", "method", "created", "material", "phases", "columns", "provenance"):
        if key not in meta:
            found.append(f"sidecar is missing the required key {key!r}")
    if found:
        return found
    try:
        name, major = parse_schema(meta["schema"])
    except DatasetError as error:
        return error.problems
    if name != DATASET_SCHEMA:
        return [f"schema {meta['schema']!r} is not a {DATASET_SCHEMA!r} schema"]
    if major != SCHEMA_MAJOR:
        return [
            f"unsupported schema major version {major} (this code reads version {SCHEMA_MAJOR})"
        ]
    if not isinstance(meta["method"], str) or not meta["method"]:
        found.append("'method' must be a non-empty string")
    if not isinstance(meta["material"], str):
        found.append("'material' must be a string")
    if not isinstance(meta["provenance"], dict):
        found.append("'provenance' must be a JSON object")
    columns = meta["columns"]
    if not isinstance(columns, dict) or not all(isinstance(v, dict) for v in columns.values()):
        return found + ["'columns' must map column names to JSON objects"]
    try:
        declared_phases = phase_vocabulary.check_phases(meta["phases"])
    except (ValueError, TypeError) as error:
        return found + [str(error)]

    # --- column declarations ----------------------------------------------
    for name, info in columns.items():
        components = info.get("components")
        if components is not None and (
            not isinstance(components, list)
            or not components
            or not all(isinstance(c, str) and c for c in components)
            or len(set(components)) != len(components)
        ):
            found.append(f"column {name!r}: 'components' must be a list of distinct names")
        is_text = info.get("dtype") == "string" or name in STRING_COLUMNS
        if not is_text and "units" not in info:
            found.append(f"column {name!r} has no 'units' (use \"1\" for dimensionless)")
    for name, units in (("temperature", TEMPERATURE_UNITS), ("field", FIELD_UNITS)):
        if name in columns and columns[name].get("units") != units:
            found.append(f"column {name!r} must have units {units!r}")

    expected = declared_csv_columns(columns)
    actual = list(table.columns)
    if len(set(actual)) != len(actual):
        found.append("CSV has repeated column names")
    for name in sorted(set(actual) - set(expected)):
        found.append(f"CSV column {name!r} is not declared in the sidecar's 'columns'")
    for name in sorted(set(expected) - set(actual)):
        found.append(f"declared column {name!r} is missing from the CSV")
    for name in CONDITION_COLUMNS:
        if name not in actual:
            found.append(f"required column {name!r} is missing")
    if found:
        return found

    # --- condition columns ------------------------------------------------
    temperature = table["temperature"].to_numpy(float)
    field_magnitude = table["field"].to_numpy(float)
    if not np.all(np.isfinite(temperature)) or np.any(temperature <= 0):
        found.append("'temperature' must be finite and positive")
    if not np.all(np.isfinite(field_magnitude)) or np.any(field_magnitude < 0):
        found.append("'field' must be finite and non-negative (direction goes in field_vector)")

    directions = table["field_direction"]
    if directions.isna().any() or not _is_text_column(directions):
        found.append(
            "'field_direction' must be text such as '001' in every row "
            "(an integer such as 1 loses the leading zeros)"
        )
    branches = table["branch"]
    if branches.isna().any() or not set(branches).issubset(BRANCHES):
        found.append(f"'branch' must be one of {list(BRANCHES)} in every row")

    vectors = table[list(FIELD_VECTOR_COLUMNS)].to_numpy(float)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isfinite(vectors)) or np.any(np.abs(norms - 1.0) > VECTOR_TOLERANCE):
        found.append("field_vector_x/y/z must be finite unit vectors")
    elif not found:
        labels = sorted(set(directions))
        unparsed = [label for label in labels if direction_vector(label) is None]
        if unparsed:
            found.append(
                "field_direction labels must be three Miller indices such as '001', '011' "
                f"or '1-10' (cubic parent axes); got {unparsed}"
            )
        for label in labels:
            reference = direction_vector(label)
            if reference is None:
                continue
            rows = vectors[(directions == label).to_numpy()]
            if np.any(np.abs(rows @ reference - 1.0) > VECTOR_TOLERANCE):
                found.append(f"field_vector does not match field_direction {label!r}")

    if table.duplicated(list(KEY_COLUMNS)).any():
        duplicate = table.loc[table.duplicated(list(KEY_COLUMNS)), list(KEY_COLUMNS)].iloc[0]
        found.append(f"repeated condition {duplicate.to_dict()}")

    # --- phase information ------------------------------------------------
    fraction_phases = [c[len(FRACTION_PREFIX) :] for c in actual if c.startswith(FRACTION_PREFIX)]
    energy_phases = [c[len(FREE_ENERGY_PREFIX) :] for c in actual if c.startswith(FREE_ENERGY_PREFIX)]
    has_phase_info = bool(fraction_phases or energy_phases or "phase_label" in actual)

    if declared_phases and not has_phase_info:
        found.append(
            "'phases' is non-empty but no fraction_*, free_energy_* or phase_label column exists"
        )
    if has_phase_info and not declared_phases:
        found.append("phase information is present but 'phases' is empty")
    if has_phase_info and "n_samples" not in actual:
        found.append("'n_samples' is required when phase information is present")

    for phase in fraction_phases + energy_phases:
        if not phase_vocabulary.is_phase(phase):
            found.append(f"column for unknown phase {phase!r}")
    if fraction_phases and set(fraction_phases) != set(declared_phases):
        found.append(
            f"fraction_* columns cover {sorted(fraction_phases)} "
            f"but 'phases' is {sorted(declared_phases)}"
        )
    if energy_phases and not set(energy_phases).issubset(declared_phases):
        found.append("free_energy_* columns must belong to the declared 'phases'")
    if fraction_phases and not found:
        fractions = table[[FRACTION_PREFIX + p for p in fraction_phases]].to_numpy(float)
        if not np.all(np.isfinite(fractions)):
            found.append("fractions must not be missing")
        elif np.any(fractions < -FRACTION_SUM_TOLERANCE) or np.any(
            fractions > 1 + FRACTION_SUM_TOLERANCE
        ):
            found.append("fractions must lie in [0, 1]")
        elif np.any(np.abs(fractions.sum(axis=1) - 1.0) > FRACTION_SUM_TOLERANCE):
            found.append("fractions of each condition must sum to 1 (include fraction_unassigned)")
    if "phase_label" in actual:
        labels = table["phase_label"].dropna()
        if not _is_text_column(labels) or not set(labels).issubset(declared_phases):
            found.append("'phase_label' values must be declared phase names")

    for name in ("n_samples", "n_effective"):
        if name in actual:
            values = table[name].to_numpy(float)
            present = values[np.isfinite(values)]
            if name == "n_samples" and len(present) != len(values):
                found.append("'n_samples' must not be missing")
            if np.any(present <= 0):
                found.append(f"{name!r} must be positive")
            if name == "n_samples" and np.any(present != np.round(present)):
                found.append("'n_samples' must be an integer")

    for column in actual:
        if column.startswith(OBSERVABLE_PREFIX) or column.startswith(FREE_ENERGY_PREFIX):
            if not pd.api.types.is_numeric_dtype(table[column]):
                found.append(f"column {column!r} must be numeric")
    return found


def validate(data: PhaseDiagramData) -> PhaseDiagramData:
    """Raise :class:`DatasetError` listing every violated rule; return ``data`` if valid."""
    found = problems(data)
    if found:
        raise DatasetError(found)
    return data


def _column_order(table: pd.DataFrame, columns: Dict[str, Dict[str, Any]]) -> List[str]:
    order = [c for c in CONDITION_COLUMNS if c in table]
    order += [c for c in ("n_samples", "n_effective") if c in table]
    for phase in phase_vocabulary.PHASES:
        order += [c for c in (FRACTION_PREFIX + phase,) if c in table]
    for phase in phase_vocabulary.PHASES:
        order += [c for c in (FREE_ENERGY_PREFIX + phase,) if c in table]
    order += [c for c in ("phase_label",) if c in table]
    order += [c for c in declared_csv_columns(columns) if c in table and c not in order]
    order += [c for c in table.columns if c not in order]
    return order


def create(
    table: pd.DataFrame,
    *,
    method: str,
    phases: Sequence[str] = (),
    material: str = "",
    columns: Optional[Dict[str, Dict[str, Any]]] = None,
    provenance: Optional[dict] = None,
    method_version: Optional[str] = None,
    free_energy_units: Optional[str] = None,
    created: Optional[str] = None,
) -> PhaseDiagramData:
    """Build and validate a dataset.

    Standard columns (conditions, ``n_samples``, ``fraction_*``, ...) are
    declared automatically. Observables and any other column must be declared
    in ``columns``, e.g. ``{"obs_polarization": {"units": "e/Å^2",
    "components": ["x", "y", "z"]}}``. Missing ``field_vector_*`` columns are
    derived from Miller-type ``field_direction`` labels.
    """
    table = table.reset_index(drop=True).copy()
    if not all(c in table for c in FIELD_VECTOR_COLUMNS) and "field_direction" in table:
        vectors = [direction_vector(label) for label in table["field_direction"]]
        if all(vector is not None for vector in vectors):
            stacked = np.vstack(vectors) if vectors else np.empty((0, 3))
            for index, name in enumerate(FIELD_VECTOR_COLUMNS):
                table[name] = stacked[:, index]
    if "n_samples" in table and pd.api.types.is_float_dtype(table["n_samples"]):
        values = table["n_samples"].to_numpy(float)
        if np.all(np.isfinite(values)) and np.all(values == np.round(values)):
            table["n_samples"] = values.astype(np.int64)

    declared: Dict[str, Dict[str, Any]] = {}
    for name in table.columns:
        if name in STANDARD_COLUMN_INFO:
            declared[name] = dict(STANDARD_COLUMN_INFO[name])
        elif name.startswith(FRACTION_PREFIX):
            phase = name[len(FRACTION_PREFIX) :]
            declared[name] = {"units": "1", "description": f"fraction of samples in {phase}"}
        elif name.startswith(FREE_ENERGY_PREFIX):
            phase = name[len(FREE_ENERGY_PREFIX) :]
            info = {"description": f"free energy of {phase}"}
            if free_energy_units is not None:
                info["units"] = free_energy_units
            declared[name] = info
    for name, info in (columns or {}).items():
        declared[name] = {**declared.get(name, {}), **info}

    meta = {
        "schema": schema_id(),
        "method": method,
        "method_version": method_version,
        "created": created or now_iso(),
        "material": material,
        "phases": phase_vocabulary.ordered(phases),
        "columns": {},
        "provenance": provenance or {},
    }
    order = _column_order(table, declared)
    table = table[order]
    # Declare columns in CSV order (multi-component columns at their first component).
    for csv_name in order:
        for name, info in declared.items():
            if name not in meta["columns"] and csv_name in declared_csv_columns({name: info}):
                meta["columns"][name] = info
    for name, info in declared.items():
        meta["columns"].setdefault(name, info)
    return validate(PhaseDiagramData(table, meta))


def dataset_stem(path_or_stem: PathLike) -> Path:
    """Return the stem of a dataset given its stem or either of its two files."""
    return _stem(path_or_stem, (CONDITIONS_SUFFIX, META_SUFFIX))


def dataset_paths(path_or_stem: PathLike) -> Tuple[Path, Path]:
    """Return ``(conditions_csv, meta_json)`` for a stem or either file path."""
    stem = _stem(path_or_stem, (CONDITIONS_SUFFIX, META_SUFFIX))
    return Path(str(stem) + CONDITIONS_SUFFIX), Path(str(stem) + META_SUFFIX)


def write(data: PhaseDiagramData, path_or_stem: PathLike) -> Tuple[Path, Path]:
    """Validate and write ``data``; return the CSV and JSON paths."""
    validate(data)
    csv_path, meta_path = dataset_paths(path_or_stem)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(csv_path, data.table)
    _write_json(meta_path, data.meta)
    return csv_path, meta_path


def read(path_or_stem: PathLike) -> PhaseDiagramData:
    """Read and validate a dataset from its stem or either of its two files."""
    csv_path, meta_path = dataset_paths(path_or_stem)
    for path in (csv_path, meta_path):
        if not path.is_file():
            raise FileNotFoundError(f"Phase-diagram dataset file not found: {path}")
    meta = _read_json(meta_path)
    name, major = parse_schema(meta.get("schema"))
    if name != DATASET_SCHEMA or major != SCHEMA_MAJOR:
        raise DatasetError(
            [f"{meta_path}: schema {meta.get('schema')!r} is not {schema_id()!r}"]
        )
    columns = meta.get("columns", {})
    string_columns = set(STRING_COLUMNS) | {
        n for n, info in columns.items() if isinstance(info, dict) and info.get("dtype") == "string"
    }
    table = _read_csv(csv_path, string_columns)
    return validate(PhaseDiagramData(table, meta))


def concat(datasets: Sequence[PhaseDiagramData], *, method: Optional[str] = None) -> PhaseDiagramData:
    """Stack the conditions of several datasets of the same kind (e.g. MD iterations)."""
    datasets = list(datasets)
    if not datasets:
        raise ValueError("concat() needs at least one dataset.")
    first = datasets[0]
    for other in datasets[1:]:
        if other.phases != first.phases:
            raise DatasetError([f"phases differ: {first.phases} vs {other.phases}"])
        if other.columns != first.columns:
            raise DatasetError(["column declarations differ between the datasets"])
    table = pd.concat([d.table for d in datasets], ignore_index=True)
    meta = dict(first.meta)
    meta.update(
        method=method or first.method,
        created=now_iso(),
        provenance={"concatenated": [d.meta.get("provenance", {}) for d in datasets]},
    )
    return validate(PhaseDiagramData(table, meta))


def merge(datasets: Sequence[PhaseDiagramData], *, method: Optional[str] = None) -> PhaseDiagramData:
    """Join datasets describing the *same* conditions (e.g. phase fractions + observables).

    The condition sets must be identical, at most one dataset may carry
    phase information, and no other column may appear in two datasets.
    Conditions are matched on temperature and field rounded to
    :data:`MERGE_DECIMALS` decimals; the merged dataset keeps the exact values
    of the first dataset.
    """
    datasets = list(datasets)
    if not datasets:
        raise ValueError("merge() needs at least one dataset.")
    with_phases = [d for d in datasets if d.has_phase_information]
    if len(with_phases) > 1:
        raise DatasetError(["more than one dataset carries phase information"])

    def keyed(data: PhaseDiagramData) -> pd.DataFrame:
        table = data.table.copy()
        for name in ("temperature", "field"):
            table[f"_{name}_key"] = table[name].round(MERGE_DECIMALS)
        table["_direction_key"] = table["field_direction"]
        table["_branch_key"] = table["branch"]
        rounded = ["_temperature_key", "_field_key", "_direction_key", "_branch_key"]
        if table.duplicated(rounded).any():
            raise DatasetError([f"conditions of {data.method!r} collide after rounding to "
                                f"{MERGE_DECIMALS} decimals"])
        return table.set_index(rounded).sort_index()

    merged = keyed(datasets[0])
    columns = dict(datasets[0].columns)
    for other in datasets[1:]:
        right = keyed(other)
        if not merged.index.equals(right.index):
            raise DatasetError(["the datasets do not describe the same set of conditions"])
        right = right.drop(columns=list(KEY_COLUMNS))
        shared = [c for c in right.columns if c in merged.columns]
        for name in shared:
            if name not in FIELD_VECTOR_COLUMNS + ("n_samples", "n_effective"):
                raise DatasetError([f"column {name!r} appears in more than one dataset"])
            left_values = merged[name].to_numpy(float)
            right_values = right[name].to_numpy(float)
            if not np.allclose(left_values, right_values, rtol=0.0, atol=VECTOR_TOLERANCE,
                               equal_nan=True):
                raise DatasetError([f"column {name!r} differs between the datasets"])
        merged = merged.join(right[[c for c in right.columns if c not in shared]])
        for name, info in other.columns.items():
            columns.setdefault(name, info)

    table = merged.reset_index(drop=True)
    phases = with_phases[0].phases if with_phases else []
    meta = {
        "schema": schema_id(),
        "method": method or "+".join(dict.fromkeys(d.method for d in datasets)),
        "method_version": None,
        "created": now_iso(),
        "material": next((d.meta["material"] for d in datasets if d.meta["material"]), ""),
        "phases": phases,
        "columns": {name: columns[name] for name in columns},
        "provenance": {"merged": [d.meta.get("provenance", {}) for d in datasets]},
    }
    table = table[_column_order(table, meta["columns"])]
    return validate(PhaseDiagramData(table, meta))


# ----------------------------------------------------------------------------
# Boundary dataset
# ----------------------------------------------------------------------------

BOUNDARY_COLUMNS = (
    "segment",
    "vertex",
    "temperature",
    "field",
    "field_direction",
    "branch",
    "phase_a",
    "phase_b",
    "boundary_type",
)
BOUNDARY_SEGMENT_COLUMNS = ("field_direction", "branch", "phase_a", "phase_b", "boundary_type")
BOUNDARY_STRING_COLUMNS = BOUNDARY_SEGMENT_COLUMNS


@dataclass
class BoundaryData:
    """Boundary polylines: one CSV row per vertex, plus a JSON sidecar."""

    table: pd.DataFrame
    meta: Dict[str, Any] = field(default_factory=dict)

    def segments(self) -> List[pd.DataFrame]:
        """Return one table per polyline, vertices in order."""
        return [
            group.sort_values("vertex").reset_index(drop=True)
            for _, group in self.table.groupby("segment", sort=True)
        ]


def boundary_problems(data: BoundaryData) -> List[str]:
    found: List[str] = []
    meta, table = data.meta, data.table
    for key in ("schema", "created", "source", "settings", "columns"):
        if key not in meta:
            found.append(f"sidecar is missing the required key {key!r}")
    if found:
        return found
    try:
        name, major = parse_schema(meta["schema"])
    except DatasetError as error:
        return error.problems
    if name != BOUNDARY_SCHEMA or major != SCHEMA_MAJOR:
        return [f"schema {meta['schema']!r} is not {schema_id(BOUNDARY_SCHEMA)!r}"]
    if list(table.columns) != list(BOUNDARY_COLUMNS):
        return [f"columns must be exactly {list(BOUNDARY_COLUMNS)}, got {list(table.columns)}"]
    if meta["columns"].get("temperature", {}).get("units") != TEMPERATURE_UNITS:
        found.append(f"'temperature' must have units {TEMPERATURE_UNITS!r}")
    if meta["columns"].get("field", {}).get("units") != FIELD_UNITS:
        found.append(f"'field' must have units {FIELD_UNITS!r}")
    if table.empty:
        return found
    for column in BOUNDARY_STRING_COLUMNS:
        if table[column].isna().any() or not _is_text_column(table[column]):
            found.append(f"{column!r} must be text in every row")
    if found:
        return found
    if not set(table["boundary_type"]).issubset(BOUNDARY_TYPES):
        found.append(f"'boundary_type' must be one of {list(BOUNDARY_TYPES)}")
    if not set(table["branch"]).issubset(BRANCHES):
        found.append(f"'branch' must be one of {list(BRANCHES)}")
    phases = set(table["phase_a"]) | set(table["phase_b"])
    unknown = sorted(p for p in phases if not phase_vocabulary.is_phase(p))
    if unknown:
        found.append(f"unknown phase name(s) {unknown}")
    if (table["phase_a"] == table["phase_b"]).any():
        found.append("'phase_a' and 'phase_b' must differ")
    coordinates = table[["temperature", "field"]].to_numpy(float)
    if not np.all(np.isfinite(coordinates)):
        found.append("'temperature' and 'field' must be finite")
    for segment, group in table.groupby("segment"):
        if not np.array_equal(np.sort(group["vertex"].to_numpy()), np.arange(len(group))):
            found.append(f"segment {segment}: vertices must be numbered 0..n-1")
        if len(group) < 2:
            found.append(f"segment {segment}: a polyline needs at least two vertices")
        for column in BOUNDARY_SEGMENT_COLUMNS:
            if group[column].nunique() != 1:
                found.append(f"segment {segment}: {column!r} must be constant along the segment")
    return found


def validate_boundaries(data: BoundaryData) -> BoundaryData:
    found = boundary_problems(data)
    if found:
        raise DatasetError(found, what="boundary dataset")
    return data


def create_boundaries(
    table: pd.DataFrame,
    *,
    source: Optional[Dict[str, Any]] = None,
    settings: Optional[Dict[str, Any]] = None,
    created: Optional[str] = None,
) -> BoundaryData:
    """Build and validate a boundary dataset (``table`` has :data:`BOUNDARY_COLUMNS`)."""
    if table.empty:
        table = pd.DataFrame({name: pd.Series(dtype=object) for name in BOUNDARY_COLUMNS})
    table = table[list(BOUNDARY_COLUMNS)].reset_index(drop=True)
    meta = {
        "schema": schema_id(BOUNDARY_SCHEMA),
        "created": created or now_iso(),
        "source": source or {},
        "settings": settings or {},
        "columns": {
            "segment": {"units": "1", "description": "polyline index"},
            "vertex": {"units": "1", "description": "vertex index along the polyline"},
            "temperature": {"units": TEMPERATURE_UNITS},
            "field": {"units": FIELD_UNITS},
            "field_direction": {"dtype": "string"},
            "branch": {"dtype": "string"},
            "phase_a": {"dtype": "string"},
            "phase_b": {"dtype": "string"},
            "boundary_type": {"dtype": "string", "allowed": list(BOUNDARY_TYPES)},
        },
    }
    return validate_boundaries(BoundaryData(table, meta))


def boundary_paths(path_or_stem: PathLike) -> Tuple[Path, Path]:
    stem = _stem(path_or_stem, (BOUNDARIES_SUFFIX, BOUNDARIES_META_SUFFIX))
    return Path(str(stem) + BOUNDARIES_SUFFIX), Path(str(stem) + BOUNDARIES_META_SUFFIX)


def write_boundaries(data: BoundaryData, path_or_stem: PathLike) -> Tuple[Path, Path]:
    validate_boundaries(data)
    csv_path, meta_path = boundary_paths(path_or_stem)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(csv_path, data.table)
    _write_json(meta_path, data.meta)
    return csv_path, meta_path


def read_boundaries(path_or_stem: PathLike) -> BoundaryData:
    csv_path, meta_path = boundary_paths(path_or_stem)
    for path in (csv_path, meta_path):
        if not path.is_file():
            raise FileNotFoundError(f"Boundary dataset file not found: {path}")
    meta = _read_json(meta_path)
    table = _read_csv(csv_path, BOUNDARY_STRING_COLUMNS)
    return validate_boundaries(BoundaryData(table, meta))


def source_record(data: PhaseDiagramData, path_or_stem: Optional[PathLike] = None) -> dict:
    """Describe the dataset a boundary file was extracted from."""
    from .provenance import file_sha256

    record: Dict[str, Any] = {"method": data.method, "material": data.meta.get("material", "")}
    if path_or_stem is not None:
        csv_path, _ = dataset_paths(path_or_stem)
        record["stem"] = str(_stem(path_or_stem, (CONDITIONS_SUFFIX, META_SUFFIX)))
        if csv_path.is_file():
            record["sha256"] = file_sha256(csv_path)
    return record
