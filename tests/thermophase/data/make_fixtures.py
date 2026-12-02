"""Cut the small snapshot fixtures from the original workflow's tables.

Usage: python make_fixtures.py SOURCE_DATA_DIR

Writes ``snapshots_iter0.csv`` and ``snapshots_iter1.csv`` next to this file.
Selection is deterministic (no random numbers): the first ``N_SNAPSHOTS`` rows,
in file order, of every selected condition.
"""

import sys
from pathlib import Path

import pandas as pd

N_SNAPSHOTS = 20
ITER0_TEMPERATURES = (70.0, 100.0, 130.0, 160.0, 190.0, 220.0, 250.0, 280.0, 300.0)
ITER1_CONDITIONS = 4  # first conditions of iteration 1, in file order
KEYS = ["field_direction", "field_intensity", "temperature"]


def first_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(KEYS, sort=False, group_keys=False).head(N_SNAPSHOTS)


def main(source: Path) -> None:
    here = Path(__file__).resolve().parent
    iter0 = pd.read_csv(source / "snapshot_features.iter=0.csv")
    iter0 = first_rows(iter0[iter0["temperature"].isin(ITER0_TEMPERATURES)])
    iter0.to_csv(here / "snapshots_iter0.csv", index=False)

    iter1 = pd.read_csv(source / "snapshot_features.iter=1.csv")
    conditions = iter1[KEYS].drop_duplicates().head(ITER1_CONDITIONS)
    iter1 = first_rows(iter1.merge(conditions, on=KEYS))
    iter1.to_csv(here / "snapshots_iter1.csv", index=False)
    print(f"iter0: {len(iter0)} rows; iter1: {len(iter1)} rows")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
