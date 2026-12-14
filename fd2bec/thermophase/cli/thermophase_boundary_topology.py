"""Classify candidate boundary pieces from bootstrap discontinuity intervals."""

import argparse
from pathlib import Path

import pandas as pd

from fd2bec.cli import cli
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.topology import TopologySettings, classify_boundary_support

description = (
    "Retain only candidate boundary pieces with a contiguous, bootstrap-supported "
    "observable discontinuity; mark sampled unsupported pieces as crossover candidates."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("-b", "--boundaries", type=Path, required=True,
                        help="candidate boundary dataset stem or .boundaries.csv")
    parser.add_argument("-i", "--intervals", type=Path, required=True,
                        help="CSV from thermophase_boundary_jumps --bootstrap-blocks")
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="output stem for supported boundary dataset")
    parser.add_argument("--evidence-output", type=Path, default=None,
                        help="CSV of the status assigned to every input vertex")
    parser.add_argument("--minimum-bootstrap", type=int, default=20)
    parser.add_argument("--minimum-vertices", type=int, default=5)
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    boundaries = ds.read_boundaries(args.boundaries)
    intervals = pd.read_csv(args.intervals)
    settings = TopologySettings(args.minimum_bootstrap, args.minimum_vertices)
    supported, evidence = classify_boundary_support(boundaries, intervals, settings)
    paths = ds.write_boundaries(supported, args.output)
    evidence_path = args.evidence_output or args.output.with_name(args.output.name + ".evidence.csv")
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence.to_csv(evidence_path, index=False)
    print(f"Saved: {paths[0]}")
    print(f"Saved: {paths[1]}")
    print(f"Saved: {evidence_path}")
    print(f"Retained {len(supported.segments())} first-order boundary pieces.")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
