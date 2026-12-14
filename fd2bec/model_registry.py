"""A registry of ML models: how to evaluate each one, stored under a short name.

A registered model is a folder ``<registry>/<name>/`` holding ``model.json``
and copies of the files it needs (model weights, keyword files, ...)::

    {
      "name": "BaTiO3",
      "description": "...",
      "command": "python -m ipi.pes.extmace -m {model} -i {input} -o {output} -d {device}",
      "files": {"model": "BaTiO3.model"},
      "defaults": {"device": "cpu"},
      "setups": {"default": "source ~/venv/bin/activate", "ada": "module load ...\\n..."},
      "per_atom_arrays": {"oxn": {"Ba": 2, "Ti": 4, "O": -2}},
      "outputs": {"energy": "MACE_energy", "forces": "MACE_forces"}
    }

``command`` is a template: ``{input}`` and ``{output}`` are the structure
files, every key of ``files`` becomes the absolute path of the stored copy,
and every key of ``defaults`` (overridable at evaluation time) is substituted
too. ``setups`` are shell snippets that prepare the environment (one per
machine, chosen with ``FD2BEC_MODEL_SETUP`` or explicitly; ``default``
otherwise). Before evaluation, every per-atom array of ``per_atom_arrays``
(e.g. oxidation numbers) is added to the input structures. ``outputs`` maps
generic names to the keys the command writes, so callers do not depend on the
evaluator's naming.

The registry root is ``$FD2BEC_MODEL_REGISTRY`` or ``~/.fd2bec/models``.
"""

import json
import os
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
from ase import Atoms
from ase.io import read, write

PathLike = Union[str, Path]
SPEC_FILE = "model.json"
#: Fields substituted in ``command`` besides ``files`` and ``defaults``.
RESERVED_FIELDS = ("input", "output", "model_dir")


def registry_root(root: Optional[PathLike] = None) -> Path:
    """The registry folder (created on demand)."""
    if root is not None:
        return Path(root).expanduser()
    return Path(os.environ.get("FD2BEC_MODEL_REGISTRY", "~/.fd2bec/models")).expanduser()


@dataclass
class ModelSpec:
    """How to evaluate one registered model."""

    name: str
    command: str
    description: str = ""
    files: Dict[str, str] = field(default_factory=dict)
    defaults: Dict[str, str] = field(default_factory=dict)
    setups: Dict[str, str] = field(default_factory=dict)
    per_atom_arrays: Dict[str, Dict[str, float]] = field(default_factory=dict)
    outputs: Dict[str, str] = field(default_factory=dict)
    folder: Optional[Path] = None

    def to_dict(self) -> dict:
        data = {k: getattr(self, k) for k in ("name", "description", "command", "files", "defaults",
                                               "setups", "per_atom_arrays", "outputs")}
        return data

    def file_path(self, key: str) -> Path:
        if self.folder is None:
            raise ValueError("The model is not stored in a registry folder.")
        return (self.folder / self.files[key]).resolve()

    def check(self) -> "ModelSpec":
        """Raise ``ValueError`` if the command uses undefined fields."""
        import string

        names = {n for _, n, _, _ in string.Formatter().parse(self.command) if n}
        known = set(self.files) | set(self.defaults) | set(RESERVED_FIELDS)
        unknown = sorted(names - known)
        if unknown:
            raise ValueError(f"Command fields {unknown} are neither files nor defaults.")
        for required in ("input", "output"):
            if required not in names:
                raise ValueError(f"The command must contain {{{required}}}.")
        clash = sorted((set(self.files) & set(self.defaults)) | (set(self.files) & set(RESERVED_FIELDS)))
        if clash:
            raise ValueError(f"Names used twice: {clash}.")
        return self


def store_model(spec: ModelSpec, sources: Mapping[str, PathLike], root: Optional[PathLike] = None,
                overwrite: bool = False) -> Path:
    """Copy ``sources`` (``{key: path}``) into the registry and write ``model.json``."""
    folder = registry_root(root) / spec.name
    if folder.exists() and not overwrite:
        raise FileExistsError(f"Model {spec.name!r} already exists in {folder.parent}.")
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for key, source in sources.items():
        source = Path(source).expanduser()
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, folder / source.name)
        files[key] = source.name
    spec.files = files
    spec.folder = folder
    spec.check()
    (folder / SPEC_FILE).write_text(json.dumps(spec.to_dict(), indent=2) + "\n")
    return folder


def load_model(name: str, root: Optional[PathLike] = None) -> ModelSpec:
    folder = registry_root(root) / name
    path = folder / SPEC_FILE
    if not path.is_file():
        known = ", ".join(list_models(root)) or "none"
        raise KeyError(f"No model {name!r} in {folder.parent} (registered: {known}).")
    data = json.loads(path.read_text())
    return ModelSpec(folder=folder, **data).check()


def list_models(root: Optional[PathLike] = None) -> List[str]:
    base = registry_root(root)
    return sorted(p.parent.name for p in base.glob(f"*/{SPEC_FILE}")) if base.is_dir() else []


def add_per_atom_arrays(structures: Sequence[Atoms], arrays: Mapping[str, Mapping[str, float]]) -> None:
    """Add per-species arrays (e.g. oxidation numbers) to every structure in place."""
    for name, values in arrays.items():
        for atoms in structures:
            symbols = atoms.get_chemical_symbols()
            missing = sorted(set(symbols) - set(values))
            if missing:
                raise KeyError(f"No {name!r} value for species {missing}.")
            numbers = np.array([values[s] for s in symbols])
            if np.all(numbers == np.round(numbers)):
                numbers = numbers.astype(int)
            atoms.set_array(name, numbers)


def setup_script(spec: ModelSpec, setup: Optional[str] = None) -> str:
    """The shell snippet that prepares the environment."""
    setup = setup or os.environ.get("FD2BEC_MODEL_SETUP") or "default"
    if not spec.setups:
        return ""
    if setup not in spec.setups:
        raise KeyError(f"Model {spec.name!r} has no setup {setup!r} (available: {sorted(spec.setups)}).")
    return spec.setups[setup]


def evaluation_command(spec: ModelSpec, input_path: PathLike, output_path: PathLike,
                       overrides: Optional[Mapping[str, str]] = None) -> str:
    """The evaluation command with every field filled in (shell-quoted)."""
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(spec.defaults))
    if unknown:
        raise KeyError(f"Unknown parameters {unknown}; model {spec.name!r} accepts {sorted(spec.defaults)}.")
    values = {**spec.defaults, **overrides}
    values.update({key: str(spec.file_path(key)) for key in spec.files})
    values.update(input=str(Path(input_path).resolve()), output=str(Path(output_path).resolve()),
                  model_dir=str(spec.folder))
    return spec.command.format(**{k: shlex.quote(str(v)) for k, v in values.items()})


def evaluate_files(spec: ModelSpec, input_path: PathLike, output_path: PathLike, *,
                   setup: Optional[str] = None, overrides: Optional[Mapping[str, str]] = None,
                   log: Optional[PathLike] = None) -> None:
    """Add the per-atom arrays to ``input_path``, run the model, write ``output_path``."""
    structures = read(str(input_path), index=":")
    add_per_atom_arrays(structures, spec.per_atom_arrays)
    with tempfile.TemporaryDirectory(prefix="fd2bec-eval-") as tmp:
        prepared = Path(tmp) / "input.extxyz"
        write(str(prepared), structures, format="extxyz")
        script = "set -e\n" + setup_script(spec, setup) + "\n" + evaluation_command(
            spec, prepared, output_path, overrides) + "\n"
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
        if log is not None:
            Path(log).write_text(result.stdout + result.stderr)
        if result.returncode != 0:
            raise RuntimeError(f"Evaluation of model {spec.name!r} failed:\n{result.stdout[-3000:]}"
                               f"\n{result.stderr[-3000:]}")


def evaluate(spec: ModelSpec, structures: Sequence[Atoms], *, setup: Optional[str] = None,
             overrides: Optional[Mapping[str, str]] = None, workdir: Optional[PathLike] = None,
             log: Optional[PathLike] = None) -> List[Atoms]:
    """Evaluate structures in memory; returns the evaluated structures."""
    with tempfile.TemporaryDirectory(prefix="fd2bec-eval-", dir=workdir) as tmp:
        source, target = Path(tmp) / "in.extxyz", Path(tmp) / "out.extxyz"
        write(str(source), list(structures), format="extxyz")
        evaluate_files(spec, source, target, setup=setup, overrides=overrides, log=log)
        return read(str(target), index=":")


def output_key(spec: ModelSpec, name: str) -> str:
    """The key under which the evaluator stores a generic output (``energy``, ...)."""
    return spec.outputs.get(name, name)
