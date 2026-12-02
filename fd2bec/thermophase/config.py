"""Layered JSON configuration with typed, validated settings.

Configuration files are deep-merged in order: later files override earlier
ones, mappings merge recursively, and lists replace lists (so the list of
input files of a run is always explicit). Relative input paths are resolved
against the directory of the *first* file; outputs go below ``output_root``.

Settings are frozen dataclasses built with :func:`settings_from`, which
rejects unknown keys, so a misspelled option is an error rather than a
silently ignored value.
"""

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Type, TypeVar, Union

PathLike = Union[str, Path]
T = TypeVar("T")


def deep_merge(base: Mapping, overlay: Mapping) -> Dict[str, Any]:
    """Return ``base`` updated recursively by ``overlay`` (lists are replaced)."""
    merged = copy.deepcopy(dict(base))
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


@dataclasses.dataclass
class Config:
    """Merged configuration plus the directory relative paths refer to."""

    data: Dict[str, Any]
    base_dir: Path
    files: Sequence[Path] = ()

    def section(self, *keys: str) -> Dict[str, Any]:
        """Return a nested section (empty if absent), e.g. ``section("clustering")``."""
        node: Any = self.data
        for key in keys:
            node = node.get(key, {}) if isinstance(node, Mapping) else {}
        if not isinstance(node, Mapping):
            raise ValueError(f"Configuration section {'.'.join(keys)} must be a JSON object.")
        return dict(node)

    def input_path(self, value: PathLike) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.base_dir / path

    def input_paths(self, key: str) -> list:
        values = self.data.get(key)
        if not isinstance(values, list) or not values:
            raise ValueError(f"Configuration must contain a non-empty list '{key}'.")
        return [self.input_path(value) for value in values]

    @property
    def output_root(self) -> Path:
        return self.input_path(self.data.get("output_root", "outputs"))

    def output_path(self, value: PathLike) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.output_root / path


def load_config(paths: Sequence[PathLike]) -> Config:
    """Read and merge JSON configuration files in order."""
    files = [Path(p).resolve() for p in paths]
    if not files:
        raise ValueError("At least one configuration file is required.")
    merged: Dict[str, Any] = {}
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with path.open(encoding="utf-8") as handle:
            document = json.load(handle)
        if not isinstance(document, dict):
            raise ValueError(f"Configuration root must be a JSON object: {path}")
        merged = deep_merge(merged, document)
    return Config(merged, files[0].parent, files)


def settings_from(cls: Type[T], mapping: Optional[Mapping], section: str = "") -> T:
    """Build a frozen settings dataclass from a mapping, rejecting unknown keys.

    JSON lists become tuples, since settings dataclasses are frozen (hashable).
    """
    mapping = dict(mapping or {})
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(mapping) - names)
    if unknown:
        where = f" in '{section}'" if section else ""
        raise KeyError(f"Unknown setting(s){where}: {unknown}. Allowed: {sorted(names)}")
    return cls(**{name: _freeze(value) for name, value in mapping.items()})


def _freeze(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value
