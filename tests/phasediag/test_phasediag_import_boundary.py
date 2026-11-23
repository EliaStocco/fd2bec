"""Enforce the import boundary between fd2bec and the incubating phasediag.

``fd2bec.phasediag`` will become a separate distribution. To keep that split
cheap, it may use only the fd2bec modules listed below (the future-core
candidates), and nothing else in fd2bec may depend on it.
"""

import ast
import importlib
from pathlib import Path
from typing import Iterator, Set, Tuple

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "fd2bec"
PHASEDIAG_ROOT = PACKAGE_ROOT / "phasediag"

# Adding a module here means it must move to the core package at split time.
ALLOWED_FD2BEC_MODULES = {
    "fd2bec",  # shared constants (ATOL, SYMPREC, Basis)
    "fd2bec.io",
    "fd2bec.geometry",
    "fd2bec.mathematics",
    "fd2bec.tools",
    "fd2bec.symmetry",
    "fd2bec.domain_variants",
    "fd2bec.atomic",
    "fd2bec.tensor",
}


def _module_name(path: Path) -> str:
    parts = path.relative_to(PACKAGE_ROOT.parent).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imported_modules(path: Path) -> Iterator[Tuple[int, str]]:
    """Yield (line, absolute module name) for every import in ``path``."""
    module = _module_name(path)
    package = module if path.name == "__init__.py" else module.rsplit(".", 1)[0]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                target = ".".join(base + ([node.module] if node.module else []))
            else:
                target = node.module
            for alias in node.names:
                # ``from package import submodule`` imports the submodule.
                yield node.lineno, _submodule_or_package(target, alias.name)


def _submodule_or_package(package: str, name: str) -> str:
    """Return ``package.name`` if it is a module of this repository, else ``package``."""
    if package == "fd2bec" or package.startswith("fd2bec."):
        directory = PACKAGE_ROOT.parent.joinpath(*package.split("."))
        if (directory / f"{name}.py").is_file() or (directory / name).is_dir():
            return f"{package}.{name}"
    return package


def _python_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" not in path.parts:
            yield path


def _is_allowed(name: str) -> bool:
    if name == "fd2bec.phasediag" or name.startswith("fd2bec.phasediag."):
        return True
    return name in ALLOWED_FD2BEC_MODULES


def test_phasediag_imports_only_allowed_fd2bec_modules():
    violations: Set[str] = set()
    for path in _python_files(PHASEDIAG_ROOT):
        for line, name in _imported_modules(path):
            if (name == "fd2bec" or name.startswith("fd2bec.")) and not _is_allowed(name):
                violations.add(f"{path.relative_to(PACKAGE_ROOT.parent)}:{line} imports {name}")
    assert not violations, (
        "fd2bec.phasediag imports fd2bec modules outside ALLOWED_FD2BEC_MODULES:\n"
        + "\n".join(sorted(violations))
    )


def test_fd2bec_does_not_import_phasediag():
    violations: Set[str] = set()
    for path in _python_files(PACKAGE_ROOT):
        if PHASEDIAG_ROOT in path.parents:
            continue
        for line, name in _imported_modules(path):
            if name == "fd2bec.phasediag" or name.startswith("fd2bec.phasediag."):
                violations.add(f"{path.relative_to(PACKAGE_ROOT.parent)}:{line} imports {name}")
    assert not violations, "fd2bec must not depend on fd2bec.phasediag:\n" + "\n".join(
        sorted(violations)
    )


def test_phasediag_is_importable():
    importlib.import_module("fd2bec.phasediag")
