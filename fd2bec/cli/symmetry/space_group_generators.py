"""Show the generators of the space group of a periodic structure."""

# Tested by pytest: tests/test_space_group_generators.py

import argparse

import numpy as np

from fd2bec.cli import cli, read_input_structures
from fd2bec.cli.parser import add_shared_argument
from fd2bec.show import print_point_operation, print_space_group
from fd2bec.space_group_generators import (
    contains_operation,
    format_triplet,
    get_space_group_generators,
    standard_to_input_basis,
)
from fd2bec.tools import ase2spglib_dataset

description = "Show the generators of the space group of a structure (tabulated with gemmi)."


def prepare_args(descr):
    parser = argparse.ArgumentParser(description=descr)
    add_shared_argument(parser, "input_structure")
    add_shared_argument(parser, "symprec")
    return parser


@cli(prepare_args, description)
def main(args):
    atoms = read_input_structures(args.input)
    if not np.all(atoms.get_pbc()):
        raise ValueError("The structure is not fully periodic; no space group is defined.")

    dataset = ase2spglib_dataset(atoms, symprec=args.symprec)
    if dataset is None:
        raise ValueError("spglib could not determine a space group for this structure.")

    print()
    print_space_group(dataset, atoms, args.symprec)

    table = get_space_group_generators(dataset.number)
    if table.hall_number != dataset.hall_number:
        print(
            f"\nWarning: spglib reports Hall number {dataset.hall_number}, while the "
            f"table uses {table.hall_number}; the setting may differ."
        )
    print(f"\nHall symbol: {table.hall_symbol}")
    print(f"Centring vectors (conventional cell): {'; '.join(table.centring)}")

    generators = table.generator_operations()
    print(
        f"\nGenerators ({len(generators)}) in spglib's standardized conventional cell, "
        "x' = R x + t:"
    )
    if not generators:
        print("  None (the space group contains only lattice translations).")
    for index, ((rotation, translation), triplet) in enumerate(
        zip(generators, table.generators), start=1
    ):
        print_point_operation(rotation, translation, label=f"{index}) {triplet} :")

    operations = list(zip(dataset.rotations, dataset.translations))
    centring = table.centring_vectors()[1:]
    print("\nThe same operations in the fractional basis of the input cell:")
    for index, (rotation, translation) in enumerate(
        list(generators) + [(np.eye(3, dtype=int), vector) for vector in centring], start=1
    ):
        kind = "generator" if index <= len(generators) else "centring"
        new_rotation, new_translation = standard_to_input_basis(
            rotation, translation, dataset.transformation_matrix, dataset.origin_shift
        )
        found = contains_operation(operations, new_rotation, new_translation)
        status = "symmetry of the input" if found else "NOT an operation of the input cell"
        print(
            f"  {index:2d}) {kind:9s} {format_triplet(new_rotation, new_translation):30s} {status}"
        )


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
