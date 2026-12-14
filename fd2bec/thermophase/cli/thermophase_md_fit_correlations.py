"""Fit dipole correlation functions and build correlation-length observables."""

# Tested by pytest: tests/thermophase/test_correlation.py

import argparse
from pathlib import Path

from fd2bec.cli import cli
from fd2bec.thermophase import dataset as ds
from fd2bec.thermophase.md.correlation import (
    MAX_VALID_CORRELATION_LENGTH,
    MODEL_NAMES,
    compare_models,
    correlation_observables,
    fit_raw_curves,
    raw_curve_files,
    read_fit_tables,
)
from fd2bec.thermophase.md.io import FIELD_TO_MV_PER_M
from fd2bec.thermophase.provenance import provenance

description = (
    "Fit raw dipole correlation curves (exponential or damped cosine), compare models by "
    "AICc, plot fit diagnostics, and write correlation lengths as an observables dataset "
    "(from new fits or from existing fit tables, e.g. Ornstein-Zernike)."
)


def prepare_args(descr: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument("--raw", nargs="+", type=Path, default=[],
                        help="folders with raw correlation CSVs (searched recursively)")
    parser.add_argument("--model", choices=sorted(MODEL_NAMES), default="exponential")
    parser.add_argument("--fits-output", type=Path, default=None, help="write the new fits (CSV)")
    parser.add_argument("--fit-tables", nargs="+", type=Path, default=[],
                        help="existing fit tables to use instead of fitting")
    parser.add_argument("--compare-with", nargs="+", type=Path, default=[],
                        help="fit tables of another model, compared by AICc with the new fits")
    parser.add_argument("--compare-output", type=Path, default=None)
    parser.add_argument("--observables", type=Path, default=None,
                        help="write correlation lengths as an observables dataset (stem)")
    parser.add_argument("--max-valid", type=float, default=MAX_VALID_CORRELATION_LENGTH,
                        help="lengths above this (Å) are fit-cap hits, stored as missing")
    parser.add_argument("--field-to-mv-per-m", type=float, default=FIELD_TO_MV_PER_M)
    parser.add_argument("--material", default="")
    parser.add_argument("--plot-scaled", type=Path, default=None,
                        help="figure of C/A vs r/ξ (needs --raw)")
    parser.add_argument("--plot-predictions", type=Path, default=None,
                        help="figure of observed vs predicted C(r) for the new fits and "
                             "every --compare-with model (needs --raw)")
    return parser


@cli(prepare_args, description)
def main(args: argparse.Namespace):
    files = raw_curve_files(args.raw) if args.raw else []
    if files and not args.fit_tables:
        print(f"Fitting {len(files)} raw correlation file(s) with model '{args.model}' ... ", end="")
        fits = fit_raw_curves(files, args.model)
        print(f"done ({len(fits)} curves)")
        if args.fits_output is not None:
            args.fits_output.parent.mkdir(parents=True, exist_ok=True)
            fits.to_csv(args.fits_output, index=False)
            print(f"Saved: {args.fits_output}")
    elif args.fit_tables:
        fits = read_fit_tables(args.fit_tables)
        print(f"Read {len(fits)} fits from {len(args.fit_tables)} table(s)")
    else:
        raise SystemExit("Give --raw folders to fit, or --fit-tables to read.")

    others = {}
    if args.compare_with:
        other = read_fit_tables(args.compare_with)
        name = str(other["fit_model"].iloc[0]) if "fit_model" in other else "reference"
        others[name] = other
        if args.compare_output is not None:
            comparison = compare_models(other, fits, (name, str(fits["fit_model"].iloc[0])))
            args.compare_output.parent.mkdir(parents=True, exist_ok=True)
            comparison.to_csv(args.compare_output, index=False)
            wins = (comparison["preferred_model"] != name).sum()
            print(f"Saved: {args.compare_output} ({wins}/{len(comparison)} AICc wins for the new fits)")

    if args.observables is not None:
        data = correlation_observables(
            fits, args.field_to_mv_per_m, args.max_valid, material=args.material,
            provenance=provenance(config={"model": args.model, "max_valid_A": args.max_valid},
                                  inputs=list(args.fit_tables) or [], packages=("fd2bec", "numpy", "scipy")))
        for path in ds.write(data, args.observables):
            print(f"Saved: {path}")

    if args.plot_scaled or args.plot_predictions:
        if not files:
            raise SystemExit("Diagnostic plots need the raw curves (--raw).")
        from fd2bec.thermophase.md.diagnostics import (
            predictions_figure,
            raw_curves,
            scaled_curves_figure,
        )
        from fd2bec.thermophase.plotting.style import save_figure

        curves = raw_curves(files)
        if args.plot_scaled:
            print(f"Saved: {save_figure(scaled_curves_figure(curves, fits, args.max_valid), args.plot_scaled)}")
        if args.plot_predictions:
            models = {**others, str(fits["fit_model"].iloc[0]): fits}
            print(f"Saved: {save_figure(predictions_figure(curves, models, args.max_valid), args.plot_predictions)}")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
