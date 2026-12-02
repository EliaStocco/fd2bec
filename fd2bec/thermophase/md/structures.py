"""Structures with condition-mean cells (fixed fractional coordinates).

For every condition, the six cell parameters are averaged over its snapshots
and applied to a template structure, keeping the template's fractional
coordinates and per-atom arrays. Useful as averaged structures for
symmetry analysis or as starting points of new simulations.
"""

from pathlib import Path
from typing import List, Union

import numpy as np
import pandas as pd

from .io import direction_label

PathLike = Union[str, Path]
CELL_COLUMNS = ("a", "b", "c", "alpha", "beta", "gamma")
CONDITION_COLUMNS = ("field_direction", "field_intensity", "temperature")


def condition_mean_cells(snapshots: pd.DataFrame) -> pd.DataFrame:
    """One row per condition with the mean cell parameters (original-workflow keys)."""
    data = snapshots.loc[:, list(CONDITION_COLUMNS + CELL_COLUMNS)].copy()
    data["field_direction"] = [int(direction_label(v)) for v in data["field_direction"]]
    for column in CONDITION_COLUMNS[1:] + CELL_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="raise")
    means = (data.groupby(list(CONDITION_COLUMNS), as_index=False, observed=True)[list(CELL_COLUMNS)]
             .mean().sort_values(list(CONDITION_COLUMNS)).reset_index(drop=True))
    if means[list(CELL_COLUMNS)].isna().any().any():
        raise ValueError("At least one condition has non-finite averaged cell parameters.")
    return means


def _number(value: float) -> str:
    return format(float(value), ".12g")


def structure_name(row: pd.Series) -> str:
    """E.g. ``E011=1.5-T=190K.extxyz`` (field in the snapshot table's units)."""
    direction = direction_label(int(row["field_direction"]))
    return f"E{direction}={_number(row['field_intensity'])}-T={_number(row['temperature'])}K.extxyz"


def write_average_structures(template: PathLike, output: PathLike, means: pd.DataFrame,
                             field_to_mv_per_m: float = 10.0) -> List[Path]:
    """Write one EXTXYZ per condition plus ``average_lattice_conditions.csv``.

    Refuses a non-empty output folder, so existing structures are never overwritten.
    """
    from ase.cell import Cell
    from ase.io import read, write

    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    atoms_template = read(Path(template))
    if not np.all(atoms_template.pbc):
        raise ValueError("The template must be periodic along all three axes.")
    fractional = atoms_template.get_scaled_positions(wrap=False)
    written, manifest = [], []
    for _, row in means.iterrows():
        atoms = atoms_template.copy()
        atoms.set_cell(Cell.fromcellpar([float(row[c]) for c in CELL_COLUMNS]), scale_atoms=False)
        atoms.set_scaled_positions(fractional)
        atoms.pbc = True
        atoms.info.update({
            "field_direction": int(row["field_direction"]),
            # Bracketed so EXTXYZ readers keep it as text ("001" would be read as 1).
            "field_direction_label": f"[{direction_label(int(row['field_direction']))}]",
            "field_intensity": float(row["field_intensity"]),
            "field_MV_per_m": float(row["field_intensity"]) * field_to_mv_per_m,
            "temperature": float(row["temperature"]),
            "cell_average": "snapshot-feature mean",
        })
        name = structure_name(row)
        write(output / name, atoms, format="extxyz")
        written.append(output / name)
        manifest.append({**row.to_dict(), "filename": name})
    pd.DataFrame(manifest).to_csv(output / "average_lattice_conditions.csv", index=False)
    return written
