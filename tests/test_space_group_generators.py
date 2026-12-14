from pathlib import Path

import numpy as np
import pytest
import spglib
from ase import Atoms
from ase.io import read, write

from fd2bec.cli.symmetry import space_group_generators as generators_cli
from fd2bec.space_group_generators import (
    contains_operation,
    format_triplet,
    generate_operations,
    get_space_group_generators,
    parse_triplet,
    same_operation_sets,
    standard_to_input_basis,
)
from fd2bec.tools import ase2spglib_dataset

PROTOTYPES = sorted((Path(__file__).parent / "synthetic" / "sg_prototypes").glob("SG_*.cif"))


@pytest.mark.parametrize(
    "triplet, rotation, translation",
    [
        ("x,y,z", np.eye(3), [0, 0, 0]),
        ("-y,x-y,z+1/3", [[0, -1, 0], [1, -1, 0], [0, 0, 1]], [0, 0, 1 / 3]),
        ("-x+1/4,-y+3/4,-z", -np.eye(3), [0.25, 0.75, 0]),
        ("1/2+y, -x, z", [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], [0.5, 0, 0]),
    ],
)
def test_parse_triplet(triplet, rotation, translation):
    parsed_rotation, parsed_translation = parse_triplet(triplet)
    assert np.array_equal(parsed_rotation, rotation)
    assert np.allclose(parsed_translation, translation)
    assert np.array_equal(parse_triplet(format_triplet(*parse_triplet(triplet)))[0], rotation)


@pytest.mark.parametrize("bad", ["x,y", "x,y,q", "x/2,y,z", "x,,z"])
def test_parse_triplet_rejects_invalid_input(bad):
    with pytest.raises(ValueError):
        parse_triplet(bad)


@pytest.mark.parametrize("number", range(1, 231))
def test_tabulated_generators_reproduce_spglib_database(number):
    table = get_space_group_generators(number)
    generated = generate_operations(table.generator_operations(), table.centring_vectors())
    database = spglib.get_symmetry_from_database(table.hall_number)
    reference = list(zip(database["rotations"], database["translations"]))

    assert spglib.get_spacegroup_type(table.hall_number).number == number
    assert len(generated) == len(reference)
    assert same_operation_sets(generated, reference)


def test_unknown_space_group_number_raises():
    with pytest.raises(ValueError):
        get_space_group_generators(231)


@pytest.mark.parametrize("path", PROTOTYPES, ids=lambda path: path.stem)
def test_generators_are_symmetries_of_the_input_cell(path):
    atoms = read(path)
    dataset = ase2spglib_dataset(atoms, symprec=1e-3)
    table = get_space_group_generators(dataset.number)
    operations = list(zip(dataset.rotations, dataset.translations))

    assert table.hall_number == dataset.hall_number
    for rotation, translation in table.generator_operations():
        mapped = standard_to_input_basis(
            rotation, translation, dataset.transformation_matrix, dataset.origin_shift
        )
        assert contains_operation(operations, *mapped)


def test_space_group_generators_cli(tmp_path, capsys):
    input_path = tmp_path / "cubic.extxyz"
    atoms = Atoms(
        "BaTiO3",
        cell=np.eye(3) * 4.0,
        scaled_positions=[
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ],
        pbc=True,
    )
    write(input_path, atoms)
    args = generators_cli.prepare_args(generators_cli.description).parse_args(
        ["-i", str(input_path)]
    )

    generators_cli.main.__wrapped__(args)

    output = capsys.readouterr().out
    assert "Hall symbol: -P 4 2 3" in output
    assert "Generators (4)" in output
    assert "NOT an operation" not in output
