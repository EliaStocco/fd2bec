"""Canonical phase vocabulary shared by every producer and consumer.

Every method that produces a phase diagram maps its own labels (cluster
numbers, literature names, ...) onto these names before writing a dataset.
Consumers (analysis and plotting) only ever see these names.

Extending this vocabulary is a schema change: add the name to ``PHASES`` with
a short physical definition in ``PHASE_DEFINITIONS``.
"""

from typing import Dict, Iterable, List, Tuple

UNASSIGNED = "unassigned"

#: Canonical phase names, in display order (high- to low-symmetry, then unassigned).
PHASES: Tuple[str, ...] = (
    "cubic",
    "tetragonal",
    "orthorhombic",
    "rhombohedral",
    "monoclinic_MA",
    "monoclinic_MB",
    "monoclinic_MC",
    UNASSIGNED,
)

#: Physical definition of each phase, in terms of the polarization direction
#: of a perovskite ferroelectric referred to the cubic parent axes.
PHASE_DEFINITIONS: Dict[str, str] = {
    "cubic": "paraelectric cubic phase, zero mean polarization",
    "tetragonal": "polarization along a cubic <001> axis",
    "orthorhombic": "polarization along a cubic <011> axis",
    "rhombohedral": "polarization along a cubic <111> axis",
    "monoclinic_MA": "polarization along [uuv] with u < v (between <001> and <111>)",
    "monoclinic_MB": "polarization along [uuv] with u > v (between <011> and <111>)",
    "monoclinic_MC": "polarization along [0uv] (between <001> and <011>)",
    UNASSIGNED: "no physical phase assigned (e.g. clustering noise or missing label)",
}

#: Short labels used in figures.
SHORT_LABELS: Dict[str, str] = {
    "cubic": "C",
    "tetragonal": "T",
    "orthorhombic": "O",
    "rhombohedral": "R",
    "monoclinic_MA": "M$_A$",
    "monoclinic_MB": "M$_B$",
    "monoclinic_MC": "M$_C$",
    UNASSIGNED: "?",
}


def is_phase(name: str) -> bool:
    """Return whether ``name`` belongs to the canonical vocabulary."""
    return name in PHASES


def check_phases(names: Iterable[str]) -> List[str]:
    """Return ``names`` as a list, raising ``ValueError`` for unknown or repeated names."""
    names = list(names)
    unknown = [name for name in names if not is_phase(name)]
    if unknown:
        raise ValueError(f"Unknown phase name(s) {unknown}; allowed names are {list(PHASES)}.")
    if len(set(names)) != len(names):
        raise ValueError(f"Phase names must not repeat: {names}.")
    return names


def ordered(names: Iterable[str]) -> List[str]:
    """Return ``names`` sorted in canonical display order."""
    names = check_phases(names)
    return sorted(names, key=PHASES.index)


def physical(names: Iterable[str]) -> List[str]:
    """Return ``names`` without ``unassigned``, in canonical order."""
    return [name for name in ordered(names) if name != UNASSIGNED]
