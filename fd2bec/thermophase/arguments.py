"""Argument groups shared by the ``thermophase_*`` commands.

Kept outside ``thermophase/cli/`` because every module in that folder is
registered as a console script.
"""

import argparse
from pathlib import Path
from typing import Optional, Sequence, Tuple

from .analysis.boundaries import BoundarySettings
from .analysis.grids import GridSettings


def _limit(value: str) -> Optional[float]:
    return None if value.lower() in ("none", "auto") else float(value)


def limits(values: Optional[Sequence[str]]) -> Optional[Tuple[Optional[float], Optional[float]]]:
    """Parse ``[LOW, HIGH]`` where either may be ``none``/``auto``."""
    if values is None:
        return None
    low, high = (_limit(v) for v in values)
    return (low, high)


def add_input_dataset(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        type=Path,
        help="phase-diagram dataset: stem or <stem>.conditions.csv / <stem>.meta.json",
    )


def add_grid_arguments(parser: argparse.ArgumentParser) -> None:
    """Interpolation and smoothing settings (defaults reproduce the original workflow)."""
    default = GridSettings()
    group = parser.add_argument_group("grid interpolation")
    group.add_argument("--grid-size", type=int, default=default.grid_size,
                       help="grid points per axis (default: %(default)s)")
    group.add_argument("--interpolation", choices=("linear", "nearest", "cubic"),
                       default=default.interpolation, help="default: %(default)s")
    group.add_argument("--no-fill-outside-hull", action="store_true",
                       help="leave the outside of the interpolation hull empty")
    group.add_argument("--no-mirror", action="store_true",
                       help="do not mirror conditions to negative field")
    group.add_argument("--no-smooth", action="store_true", help="disable Gaussian smoothing")
    group.add_argument("--smooth-sigma", type=float, default=default.smooth_sigma,
                       help="Gaussian width in grid cells (default: %(default)s)")
    group.add_argument("--temperature-limits", nargs=2, metavar=("LOW", "HIGH"),
                       help="grid/axis temperature limits in K ('none' = data range)")
    group.add_argument("--field-limits", nargs=2, metavar=("LOW", "HIGH"),
                       help="grid/axis field limits in MV/m, signed ('none' = data range)")
    group.add_argument("--exclude-unassigned", action="store_true",
                       help="do not let 'unassigned' compete as a population")


def grid_settings(args: argparse.Namespace) -> GridSettings:
    return GridSettings(
        grid_size=args.grid_size,
        interpolation=args.interpolation,
        fill_outside_hull=not args.no_fill_outside_hull,
        mirror_field=not args.no_mirror,
        smooth=not args.no_smooth,
        smooth_sigma=args.smooth_sigma,
        temperature_limits=limits(args.temperature_limits),
        field_limits=limits(args.field_limits),
        include_unassigned=not args.exclude_unassigned,
    )


def add_boundary_arguments(parser: argparse.ArgumentParser) -> None:
    default = BoundarySettings()
    group = parser.add_argument_group("boundary extraction")
    group.add_argument(
        "--dominance-tolerance",
        type=float,
        default=default.dominance_tolerance,
        help="keep a boundary where min(f_a, f_b) - max(other f) >= -TOL (default: %(default)s)",
    )
    group.add_argument(
        "--boundary-kind",
        choices=("auto", "label", "free-energy"),
        default="auto",
        help="label-based (from fractions) or free-energy crossings; auto uses free energies "
        "when the dataset has them and no fractions (default: %(default)s)",
    )
    group.add_argument(
        "--metastability",
        action="store_true",
        help="also draw where phases stop existing (free-energy data, spinodal type)",
    )


def boundary_settings(args: argparse.Namespace) -> BoundarySettings:
    return BoundarySettings(dominance_tolerance=args.dominance_tolerance)


def boundary_kwargs(args: argparse.Namespace) -> dict:
    """Keyword arguments of :func:`~.analysis.boundaries.extract_boundaries` from the flags."""
    return {"kind": args.boundary_kind, "metastability": args.metastability}
