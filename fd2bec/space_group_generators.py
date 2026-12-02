"""Tabulated generators of the 230 space groups and helpers to use them.

The table in :mod:`fd2bec.space_group_generators_data` is produced by
``tools/download_space_group_generators.py`` with the gemmi library
(https://gemmi.readthedocs.io). For every space-group number it stores the
generators encoded by the Hall symbol of spglib's default setting, which is the
setting of spglib's standardized conventional cell. Operations are written as
coordinate triplets in fractional coordinates of that conventional cell, for
example ``"-y+1/4,x+1/4,z+1/4"`` meaning ``x' = R x + t``.

The generators together with the lattice-centring vectors (and the integer
lattice translations) generate the full space group. They are the Hall-symbol
generators, which are not necessarily the "Generators selected" listed in the
International Tables for Crystallography, Vol. A.
"""

# Tested by pytest: tests/test_space_group_generators.py

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import ArrayLike

Operation = Tuple[np.ndarray, np.ndarray]

_AXES = "xyz"
_TERM = re.compile(r"[+-]?[^+-]+")


@dataclass(frozen=True)
class SpaceGroupGenerators:
    """Generators of one space group in its standardized conventional setting."""

    number: int
    international: str
    hall_number: int
    hall_symbol: str
    generators: Tuple[str, ...]
    centring: Tuple[str, ...]

    def generator_operations(self) -> List[Operation]:
        """Return the generators as ``(rotation, translation)`` pairs."""
        return [parse_triplet(triplet) for triplet in self.generators]

    def centring_vectors(self) -> np.ndarray:
        """Return the lattice-centring vectors, including the null vector."""
        return np.array([parse_vector(vector) for vector in self.centring], dtype=float)


def _parse_fraction(text: str) -> Fraction:
    if text in ("", "+"):
        return Fraction(1)
    if text == "-":
        return Fraction(-1)
    return Fraction(text)


def _parse_component(component: str) -> Tuple[List[int], Fraction]:
    """Parse one triplet component such as ``-x+y+1/3``."""
    row = [0, 0, 0]
    translation = Fraction(0)
    text = component.replace(" ", "").lower()
    if not text:
        raise ValueError("Empty component in symmetry-operation triplet.")
    terms = _TERM.findall(text)
    if "".join(terms) != text:
        raise ValueError(f"Cannot parse triplet component {component!r}.")
    for term in terms:
        if term[-1] in _AXES:
            coefficient = _parse_fraction(term[:-1].rstrip("*"))
            if coefficient.denominator != 1:
                raise ValueError(f"Non-integer rotation coefficient in {component!r}.")
            row[_AXES.index(term[-1])] += int(coefficient)
        else:
            translation += Fraction(term)
    return row, translation


def parse_triplet(triplet: str) -> Operation:
    """Convert a coordinate triplet such as ``"-y,x-y,z+1/3"`` into ``(R, t)``."""
    components = triplet.split(",")
    if len(components) != 3:
        raise ValueError(f"A symmetry-operation triplet needs 3 components: {triplet!r}.")
    rows, translation = zip(*(_parse_component(component) for component in components))
    return np.array(rows, dtype=int), np.array([float(value) for value in translation])


def parse_vector(vector: str) -> np.ndarray:
    """Convert a fractional vector such as ``"0,1/2,1/2"`` into an array."""
    components = vector.split(",")
    if len(components) != 3:
        raise ValueError(f"A fractional vector needs 3 components: {vector!r}.")
    return np.array([float(Fraction(component.strip())) for component in components])


def _format_fraction(value: float, max_denominator: int = 48) -> str:
    fraction = Fraction(float(value)).limit_denominator(max_denominator)
    if not np.isclose(float(fraction), value, atol=1e-6):
        return f"{value:.6g}"
    return str(fraction)


def format_triplet(rotation: ArrayLike, translation: Optional[ArrayLike] = None) -> str:
    """Write ``(R, t)`` as a coordinate triplet (translation reduced to [0, 1))."""
    rotation = np.asarray(rotation, dtype=float)
    translation = np.zeros(3) if translation is None else np.asarray(translation, dtype=float)
    translation = np.mod(translation + 1e-9, 1.0) - 1e-9
    components = []
    for row, shift in zip(rotation, translation):
        text = ""
        for coefficient, axis in zip(row, _AXES):
            if np.isclose(coefficient, 0.0):
                continue
            sign = "-" if coefficient < 0 else "+"
            magnitude = abs(coefficient)
            prefix = "" if np.isclose(magnitude, 1.0) else f"{_format_fraction(magnitude)}*"
            text += f"{sign}{prefix}{axis}"
        if not np.isclose(shift, 0.0, atol=1e-6):
            text += f"{'-' if shift < 0 else '+'}{_format_fraction(abs(shift))}"
        components.append(text.lstrip("+") or "0")
    return ",".join(components)


def format_vector(vector: ArrayLike) -> str:
    """Write a fractional vector as ``"0,1/2,1/2"`` (components reduced to [0, 1))."""
    reduced = np.mod(np.asarray(vector, dtype=float) + 1e-9, 1.0) - 1e-9
    return ",".join(
        "0" if np.isclose(value, 0.0, atol=1e-6) else _format_fraction(value) for value in reduced
    )


def get_space_group_generators(number: int) -> SpaceGroupGenerators:
    """Return the tabulated generators of space group ``number`` (1-230)."""
    # Imported lazily so that the generating tool can run before the table exists.
    from fd2bec.space_group_generators_data import (  # pylint: disable=import-outside-toplevel
        SPACE_GROUP_GENERATORS,
    )

    try:
        entry = SPACE_GROUP_GENERATORS[int(number)]
    except KeyError as error:
        raise ValueError(f"Space-group number must be in 1-230, got {number!r}.") from error
    return SpaceGroupGenerators(number=int(number), **entry)


def _operation_key(rotation: np.ndarray, translation: np.ndarray, decimals: int = 6) -> tuple:
    reduced = np.round(np.mod(np.asarray(translation, dtype=float), 1.0), decimals) % 1.0
    return tuple(np.round(rotation, decimals).ravel()) + tuple(reduced + 0.0)


def generate_operations(
    generators: Iterable[Operation],
    centring: Optional[ArrayLike] = None,
    max_order: int = 1000,
) -> List[Operation]:
    """Generate all operations from generators, modulo integer lattice translations.

    ``centring`` lists additional pure translations (e.g. the centring vectors
    of a conventional cell). Translations of the result are reduced to [0, 1).
    """
    generators = [
        (np.asarray(rotation, dtype=float), np.asarray(translation, dtype=float))
        for rotation, translation in generators
    ]
    if centring is not None:
        generators += [(np.eye(3), np.asarray(vector, dtype=float)) for vector in centring]
    identity = (np.eye(3), np.zeros(3))
    found: Dict[tuple, Operation] = {_operation_key(*identity): identity}
    frontier = [identity]
    while frontier:
        new_frontier = []
        for rotation_1, translation_1 in frontier:
            for rotation_2, translation_2 in generators:
                rotation = rotation_2 @ rotation_1
                translation = np.mod(rotation_2 @ translation_1 + translation_2, 1.0)
                key = _operation_key(rotation, translation)
                if key not in found:
                    found[key] = (rotation, translation)
                    new_frontier.append((rotation, translation))
        if len(found) > max_order:
            raise ValueError("The generated group exceeds max_order; is it finite?")
        frontier = new_frontier
    return list(found.values())


def same_operation_sets(
    first: Sequence[Operation], second: Sequence[Operation], decimals: int = 6
) -> bool:
    """Return whether two operation lists coincide modulo lattice translations."""
    keys_1 = {_operation_key(r, t, decimals) for r, t in first}
    keys_2 = {_operation_key(r, t, decimals) for r, t in second}
    return keys_1 == keys_2


def standard_to_input_basis(
    rotation: ArrayLike,
    translation: ArrayLike,
    transformation_matrix: ArrayLike,
    origin_shift: ArrayLike,
) -> Operation:
    """Express an operation of spglib's standardized cell in the input-cell basis.

    spglib relates fractional coordinates by ``x_s = P x + p``. An operation
    ``x_s' = W_s x_s + w_s`` therefore becomes ``x' = W x + w`` with
    ``W = P^-1 W_s P`` and ``w = P^-1 (W_s p + w_s - p)``.
    """
    matrix = np.asarray(transformation_matrix, dtype=float)
    shift = np.asarray(origin_shift, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    inverse = np.linalg.inv(matrix)
    new_rotation = inverse @ rotation @ matrix
    new_translation = inverse @ (rotation @ shift + np.asarray(translation, dtype=float) - shift)
    return new_rotation, np.mod(new_translation, 1.0)


def contains_operation(
    operations: Sequence[Operation],
    rotation: ArrayLike,
    translation: ArrayLike,
    atol: float = 1e-5,
) -> bool:
    """Return whether ``(rotation, translation)`` is in ``operations`` modulo lattice."""
    rotation = np.asarray(rotation, dtype=float)
    translation = np.asarray(translation, dtype=float)
    for candidate_rotation, candidate_translation in operations:
        if not np.allclose(candidate_rotation, rotation, atol=atol):
            continue
        difference = np.asarray(candidate_translation, dtype=float) - translation
        if np.allclose(difference - np.round(difference), 0.0, atol=atol):
            return True
    return False
