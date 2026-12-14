"""Estimate a finite-field critical point from the sampled dielectric maximum."""

import argparse
import json
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.thermophase import arguments
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.critical import finite_field_dielectric_maximum


description = "Estimate (T_c, E_c, P_c) from the sampled finite-field longitudinal dielectric maximum."


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    arguments.add_input_dataset(parser)
    parser.add_argument("-o", "--output", type=Path, required=True, help="output JSON file")
    parser.add_argument("--polarization", default="polarization_with_oxn",
                        help="vector polarization observable (default: %(default)s)")
    parser.add_argument("--dielectric", default="dielectric_with_oxn",
                        help="symmetric dielectric-tensor observable (default: %(default)s)")
    parser.add_argument("--field-direction", default="001")
    parser.add_argument("--branch", default="equilibrium", choices=ds.BRANCHES)
    parser.add_argument("--field-range", nargs=2, type=float, metavar=("LOW", "HIGH"), default=None,
                        help="finite-field search range in MV/m; endpoints are excluded")
    parser.add_argument("--temperature-range", nargs=2, type=float, metavar=("LOW", "HIGH"), default=None,
                        help="temperature search range in K; endpoints are excluded")
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    data = ds.read(args.input)
    estimate = finite_field_dielectric_maximum(
        data, polarization=args.polarization, dielectric=args.dielectric,
        field_direction=args.field_direction, branch=args.branch,
        field_range=tuple(args.field_range) if args.field_range else None,
        temperature_range=tuple(args.temperature_range) if args.temperature_range else None,
    )
    document = {
        "method": "sampled finite-field maximum of longitudinal dielectric response",
        "temperature_K": estimate.temperature,
        "field_MV_per_m": estimate.field,
        "polarization_e_per_A2": estimate.polarization,
        "longitudinal_dielectric": estimate.dielectric,
        "field_direction": estimate.direction,
        "branch": estimate.branch,
        "condition_index": estimate.condition_index,
        "polarization_observable": args.polarization,
        "dielectric_observable": args.dielectric,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2)
        handle.write("\n")
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
