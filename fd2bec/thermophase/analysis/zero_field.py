"""Zero-field domain choice: the E → 0⁺ limit of field-direction-dependent observables.

At E = 0 the field direction n does not select a domain, so <P> sits in
whichever of the symmetry-equivalent domains the MD run chose (e.g. P ∥ [01̄1]
in a run labelled n = [011], giving P·n = 0). The limit E → 0⁺ is the domain
best aligned with n. For every zero-field row this module picks, among the 48
operations of the cubic point group (signed permutations), the one ``g``
maximizing ``(g <P>)·n`` and applies the same ``g`` to every directional
observable of that row:

* vectors (components x, y, z): ``v → g v``;
* symmetric tensors (dielectric xx…, strain 11…): ``T → g T gᵀ``;
* lattice lengths a, b, c: permuted with ``g``;
* lattice angles α (b–c), β (a–c), γ (a–b): permuted, and ``θ → 180° − θ``
  when exactly one of the two axes changes sign.

Scalars (|P|, volume, distortion, correlation lengths, fractions) are
invariant. ``g`` is applied to condition averages, which commutes with
averaging, so fluctuations are not rectified (a cubic <P> ≈ 0 stays ≈ 0).
Rows at non-zero field are returned unchanged.
"""

from itertools import permutations, product
from typing import Optional

import numpy as np

from ..dataset import FIELD_VECTOR_COLUMNS, PhaseDiagramData

TENSOR_INDEX = {"xx": (0, 0), "yy": (1, 1), "zz": (2, 2), "xy": (0, 1), "xz": (0, 2),
                "yz": (1, 2), "11": (0, 0), "22": (1, 1), "33": (2, 2), "23": (1, 2),
                "13": (0, 2), "12": (0, 1)}
LENGTHS = ("a", "b", "c")
ANGLES = ("alpha", "beta", "gamma")  # angle i is between the two axes other than i


def cubic_operations() -> np.ndarray:
    """The 48 signed permutation matrices, identity first."""
    ops = []
    for perm in permutations(range(3)):
        for signs in product((1.0, -1.0), repeat=3):
            g = np.zeros((3, 3))
            g[np.arange(3), perm] = signs
            ops.append(g)
    return np.array(ops)


OPERATIONS = cubic_operations()


def zero_field_rows(data: PhaseDiagramData, tolerance: float = 1e-9) -> np.ndarray:
    return np.abs(data.table["field"].to_numpy(float)) <= tolerance


def best_operations(data: PhaseDiagramData, observable: str) -> np.ndarray:
    """Index into :data:`OPERATIONS` per row (0 = identity at non-zero field)."""
    vectors = data.observable(observable)
    axes = data.table[list(FIELD_VECTOR_COLUMNS)].to_numpy(float)
    scores = np.einsum("gij,rj,ri->rg", OPERATIONS, vectors, axes)
    # Prefer the identity on ties (rounding), then the lowest index.
    best = np.argmax(np.round(scores, 12), axis=1)
    keep = np.isclose(scores[np.arange(len(best)), best], scores[:, 0], rtol=0, atol=1e-12)
    best[keep] = 0
    best[~zero_field_rows(data)] = 0
    return best


def align_zero_field(data: PhaseDiagramData, observable: str = "polarization_with_oxn",
                     operations: Optional[np.ndarray] = None) -> PhaseDiagramData:
    """Return a copy with the zero-field rows mapped to the domain best aligned with n."""
    if data.table.empty or observable not in data.observables():
        return data
    chosen = best_operations(data, observable) if operations is None else operations
    rows = np.flatnonzero(chosen != 0)
    result = data.copy()
    if not len(rows):
        return result
    table = result.table
    g = OPERATIONS[chosen[rows]]  # (n, 3, 3)
    for name in data.observables():
        components = data.components(name)
        if not components:
            continue
        columns = [f"obs_{name}_{c}" for c in components]
        values = table.loc[rows, columns].to_numpy(float)
        if components == ["x", "y", "z"]:
            new = np.einsum("nij,nj->ni", g, values)
        elif all(c in TENSOR_INDEX for c in components):
            tensors = np.zeros((len(rows), 3, 3))
            for k, c in enumerate(components):
                i, j = TENSOR_INDEX[c]
                tensors[:, i, j] = tensors[:, j, i] = values[:, k]
            rotated = np.einsum("nik,nkl,njl->nij", g, tensors, g)
            new = np.column_stack([rotated[:, TENSOR_INDEX[c][0], TENSOR_INDEX[c][1]]
                                   for c in components])
        elif components == list(LENGTHS):
            source = np.argmax(np.abs(g), axis=2)  # new axis i comes from old axis source[i]
            new = np.take_along_axis(values, source, axis=1)
        elif components == list(ANGLES):
            source = np.argmax(np.abs(g), axis=2)
            signs = np.sum(g, axis=2)
            new = np.empty_like(values)
            for i in range(3):
                j, k = [m for m in range(3) if m != i]
                old_j, old_k = source[:, j], source[:, k]
                old_angle = 3 - old_j - old_k  # the third old axis indexes the old angle
                angle = values[np.arange(len(rows)), old_angle]
                flipped = signs[:, j] * signs[:, k] < 0
                new[:, i] = np.where(flipped, 180.0 - angle, angle)
        else:
            continue
        table.loc[rows, columns] = new
    return result
