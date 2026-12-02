"""Turn self-consistent-phonon results into a phase-diagram dataset."""

# Tested by pytest: tests/thermophase/test_scp.py

import argparse
import json
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.provenance import provenance
from fd2bec.thermophase.scp.results import PHASE_ALIASES, add_field_coupling, read_results
from fd2bec.thermophase.scp.to_dataset import results_to_dataset

description = (
    "Read SCP results (one row per condition and starting phase) and write the lowest "
    "free energy of every phase per condition, plus the equilibrium observables, as a "
    "phase-diagram dataset. See fd2bec/thermophase/SCP.md for the input table."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-i", "--input", nargs="+", type=Path, required=True,
                        help="SCP result table(s), CSV")
    parser.add_argument("-o", "--output", type=Path, required=True, help="output dataset stem")
    parser.add_argument("--energy-units", required=True,
                        help="units of the free_energy column, e.g. 'meV/f.u.' or 'eV/cell'")
    parser.add_argument("--field-to-mv-per-m", type=float, default=None,
                        help="factor for a field_intensity column (field_intensity × this = MV/m)")
    parser.add_argument("--include-unstable", action="store_true",
                        help="also use solutions with imaginary modes (stable = false)")
    parser.add_argument("--add-field-coupling", action="store_true",
                        help="free_energy is F at zero-field form: subtract Ω E·P (needs "
                             "volume and polarization columns)")
    parser.add_argument("--energy-scale", type=float, default=1.0,
                        help="eV → free_energy units for --add-field-coupling (1000 for meV)")
    parser.add_argument("--phase-aliases", default=None,
                        help="JSON object (or file) of extra phase-name aliases")
    parser.add_argument("--material", default="")
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    aliases = dict(PHASE_ALIASES)
    if args.phase_aliases:
        path = Path(args.phase_aliases)
        aliases.update(json.loads(path.read_text() if path.is_file() else args.phase_aliases))
    results = read_results(args.input, args.field_to_mv_per_m, aliases)
    print(f"Read {len(results)} SCP solutions ({int(results['converged'].sum())} converged, "
          f"{int((results['converged'] & results['stable']).sum())} converged and stable)")
    if args.add_field_coupling:
        results = add_field_coupling(results, args.energy_scale)
        print("Subtracted the field coupling Ω E·P from the free energies")
    data, dropped = results_to_dataset(
        results,
        energy_units=args.energy_units,
        material=args.material,
        require_stable=not args.include_unstable,
        provenance=provenance(
            config={"energy_units": args.energy_units, "include_unstable": args.include_unstable,
                    "add_field_coupling": args.add_field_coupling,
                    "field_to_mv_per_m": args.field_to_mv_per_m},
            inputs=args.input, packages=("fd2bec", "numpy", "pandas")),
    )
    if len(dropped):
        print(f"Warning: {len(dropped)} condition(s) without any usable solution were left out:")
        print(dropped.to_string(index=False))
    for path in ds.write(data, args.output):
        print(f"Saved: {path}")
    print(f"Conditions: {len(data.table)}; phases: {data.phases}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
