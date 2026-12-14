"""Layered JSON configuration."""

import dataclasses
import json
from typing import Optional, Tuple

import pytest

from fd2bec.thermophase.config import deep_merge, load_config, settings_from


def test_deep_merge_replaces_lists_and_merges_mappings():
    merged = deep_merge({"a": [1, 2], "b": {"x": 1, "y": 2}}, {"a": [3], "b": {"y": 5}})
    assert merged == {"a": [3], "b": {"x": 1, "y": 5}}


def test_load_config_paths(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "base.json").write_text(json.dumps({"inputs": ["d/a.csv"], "output_root": "out"}))
    (tmp_path / "sub" / "over.json").write_text(json.dumps({"inputs": ["d/b.csv"]}))
    config = load_config([tmp_path / "base.json", tmp_path / "sub" / "over.json"])
    # Relative to the FIRST file's directory, and lists replaced by the overlay.
    assert config.input_paths("inputs") == [tmp_path / "d" / "b.csv"]
    assert config.output_path("x/y.pdf") == tmp_path / "out" / "x" / "y.pdf"


@dataclasses.dataclass(frozen=True)
class Example:
    size: int = 1
    limits: Optional[Tuple[float, float]] = None


def test_settings_from_rejects_unknown_keys_and_freezes_lists():
    assert settings_from(Example, {"limits": [1, 2]}).limits == (1, 2)
    with pytest.raises(KeyError, match="Unknown setting"):
        settings_from(Example, {"sise": 3}, "clustering")
