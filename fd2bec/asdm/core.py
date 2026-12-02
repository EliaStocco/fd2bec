"""Anharmonic special-displacement method (A-SDM) on a periodic supercell.

Notation
--------
The supercell holds ``N = L1 L2 L3`` copies of a unit cell with ``nat`` atoms.
Force constants are stored per unit cell, ``phi[n1, n2, n3, k, a, k', b] =
C(0 k a, n k' b)`` in eV/Å², so translational symmetry is exact and phonons
are obtained per commensurate wave vector from ``nat × 3`` dynamical matrices
(the same physics as diagonalizing the supercell, at a fraction of the cost).

Mass-weighted displacements ``y = sqrt(M) Δτ`` are built in reciprocal space,
``Y(q) = Σ_ν σ_qν ξ_qν e_qν(q)`` with ``|ξ| = 1`` (random phases, or signs at
self-conjugate wave vectors) and ``Y(-q) = Y(q)*`` so that ``y`` is real. The
amplitudes are fixed at the thermal value (special-displacement property)::

    σ²_qν = (ħω/2) coth(ħω / 2kT) / ω²

so the harmonic energy of every configuration is exactly ``Σ ω²σ²/2``.
Configurations are evaluated in ± pairs: half the force difference removes
the even (cubic) part of the forces and the static force.

Force constants are updated by a least-squares correction in the sampled
directions (:func:`correction_dynamical_matrices`), symmetrized and mixed.
Its fixed point is the self-consistency condition ``⟨F Y†⟩ = −D ⟨Y Y†⟩`` of
the paper; unlike the single-configuration Gaussian estimator (their Eq. 13),
it has no sampling noise for harmonic forces, which matters for small
supercells (few wave vectors). The free energy is (Zacharias et al., PRB 108,
035155, Eq. 10)::

    F = ⟨U⟩ − Σ ω²σ²/2 + Σ_qν [ħω/2 + kT ln(1 − exp(−ħω/kT))]

Units: Å, eV, amu, K; ``ω`` internally in sqrt(eV / (Å² amu)).
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms, units

#: ħω in eV for ω = 1 sqrt(eV/(Å² amu)).
HBAR_OMEGA_EV = units._hbar * np.sqrt(units._e / (1e-20 * units._amu)) / units._e
#: Modes softer than this (eV) are clamped (imaginary or near-zero frequencies).
OMEGA_FLOOR_EV = 1e-3


def grid_vectors(size: Sequence[int]) -> np.ndarray:
    """Integer cell offsets ``(N, 3)`` in C order over ``size``."""
    return np.stack(np.meshgrid(*[np.arange(s) for s in size], indexing="ij"), -1).reshape(-1, 3)


def build_supercell(unit: Atoms, size: Sequence[int], displacement: Optional[np.ndarray] = None) -> Atoms:
    """Supercell with atom index ``cell * nat + k`` (C order over ``size``)."""
    offsets = grid_vectors(size) @ unit.cell.array
    positions = (offsets[:, None, :] + unit.positions[None, :, :]).reshape(-1, 3)
    if displacement is not None:
        positions = positions + displacement.reshape(-1, 3)
    atoms = Atoms(symbols=list(unit.get_chemical_symbols()) * len(offsets), positions=positions,
                  cell=unit.cell.array * np.asarray(size)[:, None], pbc=True)
    return atoms


def to_grid(values: np.ndarray, size: Sequence[int], nat: int) -> np.ndarray:
    """``(N * nat, 3)`` supercell array → ``(L1, L2, L3, nat, 3)``."""
    return np.asarray(values, dtype=float).reshape(*size, nat, 3)


def dynamical_matrices(phi: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """``D(q)`` for every commensurate q, shape ``(L1, L2, L3, 3nat, 3nat)``."""
    size, nat = phi.shape[:3], phi.shape[3]
    n = int(np.prod(size))
    dq = np.fft.ifftn(phi, axes=(0, 1, 2)) * n
    weight = 1.0 / np.sqrt(np.repeat(masses, 3))
    dq = dq.reshape(*size, 3 * nat, 3 * nat) * weight[:, None] * weight[None, :]
    return 0.5 * (dq + np.conj(np.swapaxes(dq, -1, -2)))


def force_constants(dq: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Inverse of :func:`dynamical_matrices` (real part)."""
    size = dq.shape[:3]
    nat = dq.shape[-1] // 3
    weight = np.sqrt(np.repeat(masses, 3))
    c = dq * weight[:, None] * weight[None, :]
    phi = np.fft.fftn(c, axes=(0, 1, 2)) / np.prod(size)
    return np.real(phi).reshape(*size, nat, 3, nat, 3)


def partner_index(size: Sequence[int]) -> np.ndarray:
    """Flat index of −q for every flat q index."""
    grid = grid_vectors(size)
    minus = (-grid) % np.asarray(size)
    return np.ravel_multi_index(minus.T, size)


@dataclass
class Modes:
    """Phonons on the commensurate grid (flat q index)."""

    omega2: np.ndarray          # (Nq, 3nat) eigenvalues of D(q), eV/(Å² amu)
    vectors: np.ndarray         # (Nq, 3nat, 3nat) columns are eigenvectors
    acoustic: np.ndarray        # (Nq, 3nat) bool, the three translations at Γ

    @property
    def omega(self) -> np.ndarray:
        """Frequencies used for amplitudes and free energies (soft modes clamped)."""
        floor = OMEGA_FLOOR_EV / HBAR_OMEGA_EV
        return np.maximum(np.sqrt(np.abs(self.omega2)), floor)

    def n_imaginary(self, tolerance_ev: float = 0.5e-3) -> int:
        """Number of non-acoustic modes with ω² < 0 beyond ``tolerance_ev``."""
        limit = (tolerance_ev / HBAR_OMEGA_EV) ** 2
        return int(np.sum((self.omega2 < -limit) & ~self.acoustic))


def phonon_modes(phi: np.ndarray, masses: np.ndarray) -> Modes:
    size = phi.shape[:3]
    dq = dynamical_matrices(phi, masses).reshape(-1, phi.shape[3] * 3, phi.shape[3] * 3)
    partner = partner_index(size)
    nq, dim = dq.shape[0], dq.shape[1]
    omega2 = np.zeros((nq, dim))
    vectors = np.zeros((nq, dim, dim), dtype=complex)
    acoustic = np.zeros((nq, dim), dtype=bool)
    translation = np.zeros((dim, 3))
    for axis in range(3):
        translation[axis::3, axis] = np.sqrt(masses)
    translation /= np.linalg.norm(translation, axis=0)
    for q in range(nq):
        if partner[q] < q:
            omega2[q], vectors[q] = omega2[partner[q]], np.conj(vectors[partner[q]])
            continue
        matrix = dq[q].real if partner[q] == q else dq[q]
        if q == 0:
            projector = np.eye(dim) - translation @ translation.T
            matrix = projector @ matrix @ projector
        values, vecs = np.linalg.eigh(matrix)
        omega2[q], vectors[q] = values, vecs
        if q == 0:
            overlap = np.sum(np.abs(translation.T @ vecs) ** 2, axis=0)
            acoustic[0, np.argsort(overlap)[-3:]] = True
            omega2[0, acoustic[0]] = 0.0
    return Modes(omega2, vectors, acoustic)


def mode_energy(omega: np.ndarray, temperature: float) -> np.ndarray:
    """Mean energy per mode (ħω/2) coth(ħω/2kT) in eV."""
    hw = omega * HBAR_OMEGA_EV
    if temperature <= 0:
        return hw / 2
    x = hw / (2 * units.kB * temperature)
    return hw / 2 / np.tanh(x)


def amplitudes(modes: Modes, temperature: float) -> np.ndarray:
    """σ²_qν in amu Å² (zero for the acoustic translations)."""
    omega = modes.omega
    sigma2 = mode_energy(omega, temperature) / omega ** 2
    return np.where(modes.acoustic, 0.0, sigma2)


def harmonic_free_energy(modes: Modes, temperature: float) -> float:
    """Σ [ħω/2 + kT ln(1 − e^{−ħω/kT})] over non-acoustic modes (eV)."""
    hw = modes.omega[~modes.acoustic] * HBAR_OMEGA_EV
    if temperature <= 0:
        return float(np.sum(hw / 2))
    kt = units.kB * temperature
    return float(np.sum(hw / 2 + kt * np.log(-np.expm1(-hw / kt))))


def harmonic_potential(modes: Modes, sigma2: np.ndarray) -> float:
    """Σ ω²σ²/2 with the clamped ω used to build the amplitudes (eV)."""
    return float(0.5 * np.sum(np.where(modes.acoustic, 0.0, modes.omega ** 2 * sigma2)))


def special_displacement(modes: Modes, sigma2: np.ndarray, masses: np.ndarray, size: Sequence[int],
                         rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """One configuration: returns ``(Δτ (L1,L2,L3,nat,3) in Å, Y(q) (Nq, 3nat))``."""
    nq, dim = sigma2.shape
    partner = partner_index(size)
    phases = np.zeros((nq, dim), dtype=complex)
    for q in range(nq):
        if partner[q] == q:
            phases[q] = rng.choice((-1.0, 1.0), size=dim)
        elif partner[q] > q:
            phases[q] = np.exp(2j * np.pi * rng.random(dim))
    for q in range(nq):
        if partner[q] < q:
            phases[q] = np.conj(phases[partner[q]])
    coefficients = np.sqrt(sigma2) * phases
    y_q = np.einsum("qij,qj->qi", modes.vectors, coefficients)
    n = int(np.prod(size))
    y = np.fft.ifftn(y_q.reshape(*size, dim), axes=(0, 1, 2)) * np.sqrt(n)
    if np.max(np.abs(y.imag)) > 1e-8 * max(1.0, np.max(np.abs(y.real))):
        raise RuntimeError("Special displacement is not real: inconsistent ±q modes.")
    nat = dim // 3
    displacement = y.real.reshape(*size, nat, 3) / np.sqrt(masses)[:, None]
    return displacement, y_q


def correction_dynamical_matrices(odd_forces: Sequence[np.ndarray], y_qs: Sequence[np.ndarray],
                                  old: np.ndarray, masses: np.ndarray, size: Sequence[int],
                                  project: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                                  max_iterations: int = 300, tolerance: float = 1e-10) -> np.ndarray:
    """Least-squares correction ``ΔD`` with ``ΔD(q) Y_s(q) ≈ −R_s(q)`` for every sample.

    ``R = F(q) + D_old(q) Y(q)`` is the force residual of the current harmonic
    model (``odd_forces`` are the odd parts of ± pairs, eV/Å; ``y_qs`` the
    mass-weighted displacements in q space). ``project`` maps dynamical
    matrices onto the allowed ones (symmetry, Hermiticity, real-space cutoff);
    the fit is solved within that space by conjugate gradients (CGLS), so
    short-ranged, symmetric force constants are determined by few samples.
    For harmonic forces it is exact; with anharmonicity its fixed point is the
    self-consistency condition ``⟨F Y†⟩ = −D ⟨Y Y†⟩``.
    """
    n = int(np.prod(size))
    dim = 3 * len(masses)
    weight = 1.0 / np.sqrt(np.repeat(masses, 3))
    f_q = np.stack([(np.fft.fftn(f.reshape(*size, dim) * weight, axes=(0, 1, 2)) / np.sqrt(n)).reshape(n, dim)
                    for f in odd_forces], axis=-1)                       # (Nq, dim, n_s)
    y = np.stack(list(y_qs), axis=-1)                                     # (Nq, dim, n_s)
    d_old = old.reshape(n, dim, dim)
    target = -(f_q + np.einsum("qij,qjs->qis", d_old, y))
    project = project or (lambda x: x)

    def forward(x):
        return np.einsum("qij,qjs->qis", x, y)

    def adjoint(r):
        return project(np.einsum("qis,qjs->qij", r, np.conj(y)))

    def dot(a, b):
        return float(np.real(np.vdot(a, b)))

    x = np.zeros_like(d_old)
    r = target.copy()
    s = adjoint(r)
    p = s.copy()
    gamma = dot(s, s)
    initial = gamma
    for _ in range(max_iterations):
        if gamma <= tolerance * tolerance * max(initial, 1e-300):
            break
        q = forward(p)
        alpha = gamma / max(dot(q, q), 1e-300)
        x += alpha * p
        r -= alpha * q
        s = adjoint(r)
        gamma_new = dot(s, s)
        p = s + (gamma_new / gamma) * p
        gamma = gamma_new
    return x.reshape(*size, dim, dim)


def cutoff_mask(unit: Atoms, size: Sequence[int], cutoff: float) -> np.ndarray:
    """1 where the minimum-image distance between (0, k) and (n, k') is ≤ cutoff, else 0."""
    nat = len(unit)
    grid = grid_vectors(size)
    super_cell = unit.cell.array * np.asarray(size)[:, None]
    mask = np.zeros((*size, nat, 1, nat, 1))
    images = grid_vectors((3, 3, 3)) - 1
    for k in range(nat):
        for kk in range(nat):
            vector = grid @ unit.cell.array + unit.positions[kk] - unit.positions[k]
            shifted = vector[:, None, :] + (images @ super_cell)[None, :, :]
            distance = np.linalg.norm(shifted, axis=-1).min(axis=1)
            mask[..., k, 0, kk, 0] = (distance <= cutoff).reshape(*size)
    return mask


def mixed(old: np.ndarray, new: np.ndarray, beta: float) -> np.ndarray:
    return beta * new + (1 - beta) * old


def acoustic_sum_rule(phi: np.ndarray) -> np.ndarray:
    """Enforce Σ_{n k'} C(0k, n k') = 0 by correcting the on-site blocks."""
    phi = phi.copy()
    total = phi.sum(axis=(0, 1, 2, 5))  # (nat, 3, 3) summed over cells and k'
    for k in range(phi.shape[3]):
        correction = 0.5 * (total[k] + total[k].T)
        phi[0, 0, 0, k, :, k, :] -= correction
    return phi


def hermitian(phi: np.ndarray) -> np.ndarray:
    """Enforce C(0k a, n k' b) = C(0k' b, −n k a)."""
    size = phi.shape[:3]
    minus = tuple((-np.arange(s)) % s for s in size)
    reversed_ = phi[np.ix_(*minus)]
    return 0.5 * (phi + np.transpose(reversed_, (0, 1, 2, 5, 6, 3, 4)))


def cell_average(values: np.ndarray) -> np.ndarray:
    """Average a ``(L1, L2, L3, nat, 3)`` field over cells → ``(nat, 3)``."""
    return values.mean(axis=(0, 1, 2))


def gamma_stiffness(phi: np.ndarray) -> np.ndarray:
    """Force constants of uniform (q = 0) internal displacements, ``(3nat, 3nat)``."""
    nat = phi.shape[3]
    return phi.sum(axis=(0, 1, 2)).reshape(3 * nat, 3 * nat)


def newton_step(phi: np.ndarray, mean_force: np.ndarray, damping: float = 0.5,
                max_step: float = 0.05) -> np.ndarray:
    """Centroid update Δu = damping · |K|⁻¹ ⟨F⟩ in the space orthogonal to translations (Å)."""
    nat = phi.shape[3]
    stiffness = gamma_stiffness(phi)
    stiffness = 0.5 * (stiffness + stiffness.T)
    values, vectors = np.linalg.eigh(stiffness)
    translation = np.zeros((3 * nat, 3))
    for axis in range(3):
        translation[axis::3, axis] = 1.0
    translation /= np.linalg.norm(translation, axis=0)
    overlap = np.sum((translation.T @ vectors) ** 2, axis=0)
    keep = np.ones(len(values), dtype=bool)
    keep[np.argsort(overlap)[-3:]] = False
    floor = 0.5  # eV/Å², protects nearly flat directions
    inverse = np.where(keep, 1.0 / np.maximum(np.abs(values), floor), 0.0)
    step = vectors @ (inverse * (vectors.T @ mean_force.reshape(-1)))
    step = damping * step.reshape(nat, 3)
    step -= step.mean(axis=0)
    largest = np.max(np.linalg.norm(step, axis=1))
    if largest > max_step:
        step *= max_step / largest
    return step


def finite_difference_force_constants(forces_plus: List[np.ndarray], forces_minus: List[np.ndarray],
                                      delta: float, size: Sequence[int], nat: int) -> np.ndarray:
    """Force constants from ± displacements of each (k, a) in cell 0 of the supercell.

    ``forces_plus[3k + a]`` are supercell forces ``(N*nat, 3)`` after moving
    atom ``k`` of cell 0 by ``+delta`` along ``a``.
    """
    phi = np.zeros((*size, nat, 3, nat, 3))
    for index, (fp, fm) in enumerate(zip(forces_plus, forces_minus)):
        k, a = divmod(index, 3)
        derivative = -(to_grid(fp, size, nat) - to_grid(fm, size, nat)) / (2 * delta)
        # derivative[n, k', b] = C(n k' b, 0 k a) = C(0 k a, n k' b) (C is symmetric)
        phi[:, :, :, k, a, :, :] = derivative
    return hermitian(phi)
