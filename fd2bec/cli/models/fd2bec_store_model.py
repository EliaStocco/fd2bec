#!/usr/bin/env python3
"""Register an ML model under a short name: files, command, environment, defaults."""

# Tested by pytest: tests/test_model_registry.py

import argparse
import json
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.model_registry import ModelSpec, list_models, registry_root, store_model

description = (
    "Store how to evaluate an ML model so that 'fd2bec_eval_model -m NAME' can run it: "
    "files to keep (copied into the registry), the command template, environment setup "
    "snippets per machine, default parameters and per-atom arrays such as oxidation numbers."
)


def _pairs(values, what):
    result = {}
    for item in values or []:
        if "=" not in item:
            raise SystemExit(f"{what} must be KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        result[key] = value
    return result


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-n", "--name", help="model name, e.g. BaTiO3 (omit with --list)")
    parser.add_argument("--description", default="")
    parser.add_argument("-c", "--command",
                        help="command template with {input}, {output}, {<file key>}, {<default key>}")
    parser.add_argument("-f", "--file", nargs="+", default=[], metavar="KEY=PATH",
                        help="files to copy into the registry, e.g. model=BaTiO3.model")
    parser.add_argument("-d", "--default", nargs="+", default=[], metavar="KEY=VALUE",
                        help="default parameters, e.g. device=cpu")
    parser.add_argument("-s", "--setup", nargs="+", default=[], metavar="NAME=SCRIPT",
                        help="environment setup shell scripts per machine, e.g. default=laptop.sh ada=ada.sh")
    parser.add_argument("--per-atom-array", nargs="+", default=[], metavar="NAME=JSON",
                        help="per-species arrays added before evaluation, e.g. oxn=oxn.json")
    parser.add_argument("--output", nargs="+", default=[], metavar="GENERIC=KEY",
                        help="names of outputs, e.g. energy=MACE_energy forces=MACE_forces")
    parser.add_argument("--registry", type=Path, default=None, help="registry folder (default: %s)"
                        % registry_root())
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list", action="store_true", help="list registered models and exit")
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    if args.list:
        for name in list_models(args.registry):
            print(name)
        return
    if not args.name or not args.command:
        raise SystemExit("--name and --command are required.")
    setups = {k: Path(v).expanduser().read_text() for k, v in _pairs(args.setup, "--setup").items()}
    arrays = {}
    for key, value in _pairs(args.per_atom_array, "--per-atom-array").items():
        path = Path(value).expanduser()
        arrays[key] = json.loads(path.read_text() if path.is_file() else value)
    spec = ModelSpec(name=args.name, command=args.command, description=args.description,
                     defaults=_pairs(args.default, "--default"), setups=setups,
                     per_atom_arrays=arrays, outputs=_pairs(args.output, "--output"))
    folder = store_model(spec, _pairs(args.file, "--file"), args.registry, args.overwrite)
    print(f"Stored model {args.name!r} in {folder}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
