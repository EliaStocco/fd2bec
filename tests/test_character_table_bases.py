import numpy as np

from fd2bec.symmetry import gamma_irrep_bases


def test_gamma_irrep_bases_find_cartesian_vector_subspaces_for_c4v():
    rotations = np.array(
        [
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
            [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
            [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
            [[1, 0, 0], [0, -1, 0], [0, 0, 1]],
            [[-1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
            [[0, -1, 0], [-1, 0, 0], [0, 0, 1]],
        ]
    )

    result = gamma_irrep_bases(rotations, rotations)

    ranks = [vectors.shape[1] for vectors in result.basis_vectors]
    assert sorted(ranks) == [0, 0, 0, 1, 2]
    assert sorted(result.multiplicities) == [0, 0, 0, 1, 1]

    nonzero_projectors = [
        projector for projector, rank in zip(result.projectors, ranks) if rank
    ]
    assert any(np.allclose(projector, np.diag([0.0, 0.0, 1.0])) for projector in nonzero_projectors)
    assert any(np.allclose(projector, np.diag([1.0, 1.0, 0.0])) for projector in nonzero_projectors)

