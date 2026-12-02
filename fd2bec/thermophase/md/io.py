"""Reading MD snapshot tables and converting their condition columns.

Snapshot tables have one row per MD snapshot with the columns of
:data:`SNAPSHOT_COLUMNS`. Their field is stored as ``field_intensity`` in the
original workflow's units, which every figure converts to MV/m by
multiplying by :data:`FIELD_TO_MV_PER_M`; the field direction is stored as an
integer (``1``, ``11``, ``111``) that stands for ``001``, ``011``, ``111``.
"""

import csv
import re
from pathlib import Path
from typing import Iterable, List, Sequence, Union

import pandas as pd

PathLike = Union[str, Path]

#: Columns needed by the analysis (the original ``reduce_species_features.py`` list).
SNAPSHOT_COLUMNS = (
    "temperature",
    "field_direction",
    "field_intensity",
    "dipole_without_oxn_x",
    "dipole_without_oxn_y",
    "dipole_without_oxn_z",
    "dipole_with_oxn_x",
    "dipole_with_oxn_y",
    "dipole_with_oxn_z",
    "cell_volume",
    "a",
    "b",
    "c",
    "alpha",
    "beta",
    "gamma",
)

#: ``field_intensity`` × this factor = field in MV/m (the original ``Y_FACTOR``).
FIELD_TO_MV_PER_M = 10.0


def read_snapshot_tables(paths: Sequence[PathLike]) -> pd.DataFrame:
    """Read and concatenate snapshot CSVs, as the original workflow did.

    The first CSV defines the columns. Later CSVs may carry extra provenance
    columns, which are dropped, but must contain every column of the first.
    Rows are renumbered ``0..n-1`` in file order; that index identifies a
    snapshot in cluster assignments.
    """
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("At least one snapshot CSV is required.")
    missing_files = [str(p) for p in paths if not p.is_file()]
    if missing_files:
        raise FileNotFoundError("Snapshot CSV file(s) not found: " + ", ".join(missing_files))
    frames = [pd.read_csv(path) for path in paths]
    columns = list(frames[0].columns)
    missing = {
        str(path): [c for c in columns if c not in frame.columns]
        for path, frame in zip(paths[1:], frames[1:])
        if any(c not in frame.columns for c in columns)
    }
    if missing:
        raise ValueError(
            "Every snapshot CSV must include the columns of the first CSV. "
            f"Missing columns: {missing}"
        )
    combined = pd.concat([frame.loc[:, columns] for frame in frames], ignore_index=True)
    combined.attrs["input_csvs"] = [str(path) for path in paths]
    return combined


def direction_label(value) -> str:
    """Return a three-index label: ``1 → "001"``, ``11 → "011"``, ``"111" → "111"``.

    The original tables store the direction as an integer, which drops leading
    zeros; up to three digits are zero-padded back.
    """
    text = str(value).strip()
    if re.fullmatch(r"\d+\.0", text):  # integers read back as floats
        text = text[:-2]
    if re.fullmatch(r"\d{1,3}", text):
        return text.zfill(3)
    if re.fullmatch(r"(-?\d){3}", text):
        return text
    raise ValueError(f"Cannot interpret field direction {value!r} as three Miller indices.")


def condition_columns(
    snapshots: pd.DataFrame, field_to_mv_per_m: float = FIELD_TO_MV_PER_M
) -> pd.DataFrame:
    """Return the standard condition columns of each snapshot.

    Columns: ``temperature`` (K), ``field`` (MV/m), ``field_direction``
    (three-index text) and ``branch`` (``equilibrium``; MD runs at fixed
    conditions carry no heating/cooling history).
    """
    missing = sorted({"temperature", "field_direction", "field_intensity"} - set(snapshots))
    if missing:
        raise KeyError(f"Snapshot table is missing columns: {missing}")
    labels = {value: direction_label(value) for value in snapshots["field_direction"].unique()}
    return pd.DataFrame(
        {
            "temperature": pd.to_numeric(snapshots["temperature"], errors="raise").astype(float),
            "field": pd.to_numeric(snapshots["field_intensity"], errors="raise").astype(float)
            * field_to_mv_per_m,
            "field_direction": snapshots["field_direction"].map(labels),
            "branch": "equilibrium",
        },
        index=snapshots.index,
    )


def reduce_columns(
    input_path: PathLike, output_path: PathLike, columns: Iterable[str] = SNAPSHOT_COLUMNS
) -> int:
    """Copy only ``columns`` from a CSV, preserving every row and value verbatim.

    Returns the number of rows written.
    """
    input_path, output_path = Path(input_path), Path(output_path)
    columns: List[str] = list(columns)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Output path must differ from the input path.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing = [name for name in columns if name not in set(reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Input CSV is missing required columns: {missing}")
        with output_path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=columns, extrasaction="ignore",
                                    lineterminator="\n")
            writer.writeheader()
            count = 0
            for row in reader:
                writer.writerow(row)
                count += 1
    return count
