"""Space-group symmetrization of A-SDM force constants, forces and centroids.

The operations are those of the unit cell (spglib). With an applied field
**E**, only operations whose rotation leaves **E** unchanged (R·E = E) are
kept: they form the symmetry group of crystal plus field. For example, a
cubic structure in a field along [001] keeps the 4mm operations, the same as
a tetragonal one, so the two are distinguished only by their cells.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import spglib
from ase import Atoms


@dataclass
class Operation:
    rotation: np.ndarray        # (3, 3) integer, fractional coordinates
    cartesian: np.ndarray       # (3, 3) Cartesian rotation
    permutation: np.ndarray     # (nat,) atom k → permutation[k]
    shift: np.ndarray           # (nat, 3) integer lattice shift of each image
    translation: np.ndarray     # (3,) fractional translation


def operations(unit: Atoms, symprec: float = 1e-3, field: Optional[Sequence[float]] = None,
               tolerance: float = 1e-6) -> List[Operation]:
    """Symmetry operations of ``unit``, optionally only those leaving ``field`` invariant."""
    cell = (unit.cell.array, unit.get_scaled_positions(), unit.numbers)
    data = spglib.get_symmetry(cell, symprec=symprec)
    lattice = unit.cell.array.T  # columns are lattice vectors
    inverse = np.linalg.inv(lattice)
    fractional = unit.get_scaled_positions(wrap=False)
    result = []
    for rotation, translation in zip(data["rotations"], data["translations"]):
        cartesian = lattice @ rotation @ inverse
        if field is not None and np.linalg.norm(field) > 0:
            vector = np.asarray(field, dtype=float)
            if np.linalg.norm(cartesian @ vector - vector) > tolerance * np.linalg.norm(vector):
                continue
        images = fractional @ rotation.T + translation
        permutation = np.empty(len(unit), dtype=int)
        shift = np.empty((len(unit), 3), dtype=int)
        for k, image in enumerate(images):
            difference = image[None, :] - fractional
            nearest = np.round(difference)
            distance = np.linalg.norm((difference - nearest) @ unit.cell.array, axis=1)
            j = int(np.argmin(distance))
            if distance[j] > 10 * symprec or unit.numbers[j] != unit.numbers[k]:
                raise RuntimeError("Symmetry operation does not map the structure onto itself.")
            permutation[k], shift[k] = j, nearest[j].astype(int)
        result.append(Operation(rotation, cartesian, permutation, shift, translation))
    return result


def spacegroup(unit: Atoms, symprec: float = 1e-3) -> str:
    data = spglib.get_symmetry_dataset((unit.cell.array, unit.get_scaled_positions(), unit.numbers),
                                       symprec=symprec)
    return f"{data.international} ({data.number})" if data is not None else "P1 (1)"


def symmetrize_force_constants(phi: np.ndarray, ops: Sequence[Operation]) -> np.ndarray:
    """Average of R C R^T over operations, with atoms and cells permuted."""
    size = np.asarray(phi.shape[:3])
    nat = phi.shape[3]
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in size], indexing="ij"), -1).reshape(-1, 3)
    total = np.zeros_like(phi)
    for op in ops:
        for k in range(nat):
            for kk in range(nat):
                target = (grid @ op.rotation.T + op.shift[kk] - op.shift[k]) % size
                blocks = phi[..., k, :, kk, :].reshape(-1, 3, 3)
                rotated = np.einsum("ab,nbc,dc->nad", op.cartesian, blocks, op.cartesian)
                total[target[:, 0], target[:, 1], target[:, 2], op.permutation[k], :,
                      op.permutation[kk], :] += rotated
    return total / len(ops)


def symmetrize_vectors(values: np.ndarray, ops: Sequence[Operation]) -> np.ndarray:
    """Average a per-atom vector field ``(nat, 3)`` (e.g. mean forces) over operations."""
    total = np.zeros_like(values)
    for op in ops:
        total[op.permutation] += values @ op.cartesian.T
    return total / len(ops)


def symmetrize_positions(unit: Atoms, ops: Sequence[Operation]) -> np.ndarray:
    """Cartesian positions averaged over the images of every atom under ``ops``.

    The image of atom k, ``W x_k + w``, sits on atom ``permutation[k]`` shifted
    by ``shift[k]``; averaging the shifted-back images projects the structure
    onto the symmetric one.
    """
    fractional = unit.get_scaled_positions(wrap=False)
    total = np.zeros_like(fractional)
    for op in ops:
        images = fractional @ op.rotation.T + op.translation - op.shift
        total[op.permutation] += images
    return (total / len(ops)) @ unit.cell.array
