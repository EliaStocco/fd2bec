"""Check a phase-diagram or boundary dataset against the format."""

# Tested by pytest: tests/thermophase/test_validate.py

import argparse
import json
import sys
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.thermophase import dataset as ds

description = (
    "Validate phase-diagram datasets (<stem>.conditions.csv + <stem>.meta.json) or boundary "
    "datasets (<stem>.boundaries.csv + .boundaries.meta.json); list every violated rule and "
    "exit with a non-zero status if any file is invalid."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("paths", nargs="+", type=Path, help="dataset stems or files")
    return parser


def _kind(path: Path) -> str:
    name = str(path)
    if name.endswith((ds.BOUNDARIES_SUFFIX, ds.BOUNDARIES_META_SUFFIX)):
        return "boundaries"
    if Path(name + ds.BOUNDARIES_SUFFIX).is_file() and not Path(name + ds.CONDITIONS_SUFFIX).is_file():
        return "boundaries"
    return "dataset"


def check(path: Path) -> bool:
    kind = _kind(path)
    try:
        if kind == "boundaries":
            data = ds.read_boundaries(path)
            segments = data.table["segment"].nunique() if not data.table.empty else 0
            types = sorted(set(data.table["boundary_type"])) if segments else []
            print(f"VALID boundary dataset {path}: {segments} polylines, types {types}")
        else:
            data = ds.read(path)
            kinds = [name for name, present in (("fractions", data.has_fractions),
                                                ("free energies", data.has_free_energies),
                                                ("labels", data.has_labels)) if present]
            print(f"VALID phase-diagram dataset {path}: method '{data.method}', "
                  f"{len(data.table)} conditions, directions {data.field_directions()}, "
                  f"branches {data.branches()}")
            print(f"    phase information: {', '.join(kinds) or 'none (observables only)'}"
                  + (f"; phases {data.phases}" if data.phases else ""))
            if data.observables():
                print("    observables: " + ", ".join(
                    f"{o} [{data.units('obs_' + o)}]" for o in data.observables()))
        return True
    except ds.DatasetError as error:
        print(f"INVALID {kind} {path}:")
        for problem in error.problems:
            print(f"    - {problem}")
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as error:
        print(f"INVALID {kind} {path}: {error}")
    return False


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    results = [check(path) for path in args.paths]
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
