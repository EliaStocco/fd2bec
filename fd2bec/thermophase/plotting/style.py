"""Shared visual vocabulary: phase colours, boundary styles, labels, style files."""

import re
from pathlib import Path
from typing import Dict, Optional, Union

from .. import phases as phase_vocabulary

#: One colour per canonical phase (the original workflow's C/T/O/R/noise colours).
PHASE_COLOURS: Dict[str, str] = {
    "cubic": "#1f77b4",
    "tetragonal": "#ff7f0e",
    "orthorhombic": "#2ca02c",
    "rhombohedral": "#d62728",
    "monoclinic_MA": "#9467bd",
    "monoclinic_MB": "#8c564b",
    "monoclinic_MC": "#e377c2",
    phase_vocabulary.UNASSIGNED: "#B0B0B0",
}

#: Colours of polarization-direction families (original direction maps).
FAMILY_COLOURS: Dict[str, tuple] = {
    "[001]": (1.0, 0.0, 0.0),
    "[011]": (0.0, 0.6, 0.0),
    "[111]": (0.0, 0.0, 1.0),
    "M_A": (1.0, 0.5, 0.0),
    "M_B": (0.58, 0.2, 0.7),
    "M_C": (0.55, 0.27, 0.07),
}
FAMILY_LABELS: Dict[str, str] = {
    "[001]": "[001]", "[011]": "[011]", "[111]": "[111]",
    "M_A": "$M_A$", "M_B": "$M_B$", "M_C": "$M_C$",
}

#: Line style per boundary type, so different kinds of boundary never look alike.
BOUNDARY_STYLES: Dict[str, Dict[str, object]] = {
    "label_based": {"linestyle": "-"},
    "free_energy_crossing": {"linestyle": "--"},
    "hysteresis": {"linestyle": ":"},
    "spinodal": {"linestyle": "-."},
    "literature": {"linestyle": (0, (5, 2, 1, 2))},
}

#: Colours for successive boundary datasets overlaid on one figure.
SOURCE_COLOURS = ("black", "#7f0000", "#00007f", "#005f00", "#5f005f")

TEMPERATURE_LABEL = "Temperature (K)"
FIELD_LABEL = "Electric field intensity (MV/m)"


def phase_label(phase: str) -> str:
    """Human-readable legend label of a canonical phase."""
    return phase.replace("_", " ")


def direction_label(direction: str) -> str:
    """Return e.g. ``$\\mathbf{E}\\parallel[001]$``; negative indices get an overbar."""
    tokens = re.findall(r"-?\d", direction)
    if len(tokens) != 3:
        return direction
    indices = "".join(rf"\bar{{{t[1]}}}" if t.startswith("-") else t for t in tokens)
    return rf"$\mathbf{{E}}\parallel[{indices}]$"


def use_style(path: Optional[Union[str, Path]]) -> None:
    """Apply a Matplotlib style file, if one is given."""
    if path is None:
        return
    import matplotlib.pyplot as plt

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Matplotlib style file not found: {path}")
    plt.style.use(str(path))


def save_figure(figure, path: Union[str, Path]) -> Path:
    """Save a figure (creating parent folders) and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    return path
