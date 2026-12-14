#!/usr/bin/env python3
"""Evaluate a registered ML model on structures (see fd2bec_store_model)."""

# Tested by pytest: tests/test_model_registry.py

import argparse
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.model_registry import evaluate_files, evaluation_command, load_model, setup_script

description = (
    "Evaluate a model stored with fd2bec_store_model: prepares the environment, adds the "
    "stored per-atom arrays (e.g. oxidation numbers) and runs the stored command."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-i", "--input", type=Path, required=True, help="input structures (extxyz)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="output structures (extxyz)")
    parser.add_argument("-m", "--model", required=True, help="registered model name")
    parser.add_argument("--setup", default=None,
                        help="environment setup to use (default: $FD2BEC_MODEL_SETUP or 'default')")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                        help="override default parameters, e.g. device=cuda")
    parser.add_argument("--registry", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None, help="file for the evaluator output")
    parser.add_argument("--dry-run", action="store_true", help="print the script and exit")
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    spec = load_model(args.model, args.registry)
    overrides = dict(item.split("=", 1) for item in args.set)
    if args.dry_run:
        print(setup_script(spec, args.setup))
        print(evaluation_command(spec, args.input, args.output, overrides))
        return
    evaluate_files(spec, args.input, args.output, setup=args.setup, overrides=overrides, log=args.log)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
