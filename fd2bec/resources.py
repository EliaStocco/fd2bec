"""Process resource measurements (memory usage)."""

import sys
from typing import Optional

try:
    import resource
except ImportError:  # pragma: no cover - not available on Windows
    resource = None


def peak_memory_bytes() -> Optional[int]:
    """Return the peak resident set size of this process in bytes.

    The value is the operating-system high-water mark, so it includes memory
    allocated by NumPy, BLAS/LAPACK and other C extensions, not only Python
    objects. Returns ``None`` when the platform does not provide it.
    """
    if resource is None:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS reports bytes.
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


def format_bytes(value: Optional[int]) -> str:
    """Format a byte count with binary units."""
    if value is None:
        return "unavailable"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.2f} TiB"  # pragma: no cover
