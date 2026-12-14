"""Provenance records written into dataset sidecars and run metadata."""

import hashlib
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Optional, Union

PathLike = Union[str, Path]


def now_iso() -> str:
    """Return the current local time as an ISO-8601 string with UTC offset."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def file_sha256(path: PathLike, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: PathLike) -> Dict[str, Union[str, int]]:
    """Return a JSON-ready record identifying an input file."""
    path = Path(path)
    return {"path": str(path), "size": path.stat().st_size, "sha256": file_sha256(path)}


def package_versions(names: Iterable[str]) -> Dict[str, Optional[str]]:
    """Return installed versions of ``names`` (``None`` when not installed)."""
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover - Python < 3.8
        return {name: None for name in names}

    versions: Dict[str, Optional[str]] = {"python": sys.version.split()[0]}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def git_commit(directory: Optional[PathLike] = None) -> Optional[str]:
    """Return the commit of the Git checkout containing ``directory``, if any.

    A ``+dirty`` suffix marks uncommitted changes, so results can be traced to
    the exact code that produced them.
    """
    directory = Path(directory) if directory is not None else Path(__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{commit}+dirty" if status else commit


def provenance(
    *,
    config: Optional[dict] = None,
    inputs: Iterable[PathLike] = (),
    packages: Iterable[str] = ("fd2bec", "numpy", "pandas", "scipy"),
    extra: Optional[dict] = None,
) -> dict:
    """Return the standard provenance block of a dataset sidecar."""
    record = {
        "config": config or {},
        "inputs": [file_record(path) for path in inputs],
        "versions": package_versions(packages),
        "fd2bec_commit": git_commit(),
    }
    if extra:
        record.update(extra)
    return record
