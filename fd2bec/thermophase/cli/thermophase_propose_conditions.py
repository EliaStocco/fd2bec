"""Propose new temperature–field conditions where the phase assignment is uncertain."""

# Tested by pytest: tests/thermophase/test_uncertainty.py

import argparse
import json
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.thermophase import arguments
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.analysis.boundaries import extract_boundaries
from fd2bec.thermophase.analysis.proposals import ProposalSettings, propose
from fd2bec.thermophase.config import settings_from
from fd2bec.thermophase.plotting import style
from fd2bec.thermophase.plotting.maps import BoundaryLayer
from fd2bec.thermophase.plotting.uncertainty import uncertainty_figure
from fd2bec.thermophase.provenance import now_iso

description = (
    "Active learning: rank candidate conditions by smoothed phase-assignment uncertainty "
    "and novelty, and write well-separated proposals per field direction."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    arguments.add_input_dataset(parser)
    parser.add_argument("-o", "--output-dir", type=Path, required=True)
    parser.add_argument("--label", default="uncertainty",
                        help="name of the proposal set (subfolder and file prefix)")
    parser.add_argument("--settings", type=Path, default=None,
                        help="JSON object of proposal settings (see ProposalSettings)")
    parser.add_argument("--field-to-mv-per-m", type=float, default=None,
                        help="also write field_intensity = field / this (simulation input units)")
    parser.add_argument("-b", "--boundaries", nargs="+", type=Path, default=[], metavar="STEM")
    parser.add_argument("--no-computed-boundaries", action="store_true")
    parser.add_argument("--branch", default="equilibrium", choices=ds.BRANCHES)
    parser.add_argument("--style", type=Path, default=None, help="Matplotlib style file")
    arguments.add_grid_arguments(parser)
    arguments.add_boundary_arguments(parser)
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    style.use_style(args.style)
    data = ds.read(args.input)
    grid = arguments.grid_settings(args)
    values = json.loads(args.settings.read_text(encoding="utf-8")) if args.settings else {}
    values.setdefault("temperature_limits", grid.temperature_limits)
    values.setdefault("field_limits", grid.field_limits)
    settings = settings_from(ProposalSettings, values, "proposals")
    result = propose(data, settings, args.branch)
    for line in result.shortfalls:
        print(f"Warning: {line} after the uncertainty cutoff and spacing filters.")

    proposals = result.proposals.copy()
    if args.field_to_mv_per_m:
        proposals.insert(4, "field_intensity", proposals["field"] / args.field_to_mv_per_m)
    folder = args.output_dir / args.label
    folder.mkdir(parents=True, exist_ok=True)
    for direction, part in proposals.groupby("field_direction", sort=True):
        path = folder / f"active_learning_{args.label}_suggestions__field_direction_{direction}.csv"
        part.to_csv(path, index=False)
        print(f"Saved {len(part)} proposed conditions: {path}")
    (folder / "proposal_settings.json").write_text(json.dumps(
        {"created": now_iso(), "source": str(args.input), "settings": settings.__dict__,
         "field_units": "MV/m", "field_to_mv_per_m": args.field_to_mv_per_m},
        indent=2, default=list) + "\n", encoding="utf-8")

    layers = [] if args.no_computed_boundaries else [BoundaryLayer(extract_boundaries(
        data, grid, arguments.boundary_settings(args), source_path=args.input, **arguments.boundary_kwargs(args)))]
    layers += [BoundaryLayer(ds.read_boundaries(stem)) for stem in args.boundaries]
    figure = uncertainty_figure(
        result.conditions, f"{settings.column}_smoothed", layers,
        limits=(grid.temperature_limits, grid.field_limits), proposals=proposals,
        branch=args.branch, colorbar_label="Smoothed phase-assignment uncertainty",
        title=(f"Up to {settings.n_points} proposed conditions per field direction "
               f"(smoothed uncertainty $\\geq$ {settings.min_uncertainty:.2f}; "
               f"{len(proposals)} total)"))
    print(f"Saved: {style.save_figure(figure, folder / 'proposed_conditions.pdf')}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
