#!/usr/bin/env python3
"""List the command-line scripts provided by fd2bec."""

# Tested by pytest: tests/test_fd2bec_help.py

import argparse
import ast
import sys
import tokenize
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from fd2bec.cli import cli
from fd2bec.show import print_scripts

DESCRIPTION = "Search for scripts and their descriptions in 'fd2bec'."
CLI_ROOT = Path(__file__).resolve().parent
# Extra script roots, each listed as one folder. They are scanned with ``ast``
# only (never imported), so fd2bec does not depend on these subpackages.
EXTRA_CLI_ROOTS = {"thermophase": CLI_ROOT.parent / "thermophase" / "cli"}


def script_paths(cli_root: Optional[Path] = None) -> List[Tuple[str, Path]]:
    """Return ``(folder, path)`` for every candidate script, sorted by path.

    With ``cli_root=None``, scan fd2bec's own CLI folder and every extra root.
    """
    roots = [(cli_root or CLI_ROOT, None)]
    if cli_root is None:
        roots.extend((root, label) for label, root in EXTRA_CLI_ROOTS.items())

    found = []
    for root, label in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            relative = path.relative_to(root)
            if path.name == "__init__.py" or "__pycache__" in relative.parts:
                continue
            if label is not None:
                folder = label
            else:
                folder = relative.parts[0] if len(relative.parts) > 1 else "root"
            found.append((folder, path))
    return found


def parse_script(path: Path) -> Optional[ast.Module]:
    """Parse *path* without importing or executing it."""
    try:
        with tokenize.open(str(path)) as source:
            return ast.parse(source.read(), filename=str(path))
    except (OSError, SyntaxError) as error:
        print(f"Warning: could not inspect {path}: {error}", file=sys.stderr)
        return None


def has_main_function(tree: ast.Module) -> bool:
    """Return whether the syntax tree defines a function named ``main``."""
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "main"
        for node in ast.walk(tree)
    )


def read_description(tree: ast.Module) -> Optional[str]:
    """Read the first line of a module-level ``description`` assignment."""
    for node in tree.body:
        value = None
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "description" for target in node.targets
        ):
            value = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "description"
        ):
            value = node.value

        if value is not None:
            try:
                description = ast.literal_eval(value)
            except (ValueError, TypeError, SyntaxError):
                if isinstance(value, ast.JoinedStr):
                    description = "".join(
                        part.value
                        for part in value.values
                        if isinstance(part, ast.Constant) and isinstance(part.value, str)
                    )
                else:
                    return None

            if isinstance(description, str):
                lines = [line.strip() for line in description.splitlines() if line.strip()]
                return lines[0] if lines else None
            return None
    return None


def available_folders(cli_root: Optional[Path] = None) -> List[str]:
    """Return the CLI groups that contain at least one Python file."""
    folders = {folder for folder, _path in script_paths(cli_root) if folder != "root"}
    return sorted(folders, key=str.casefold)


def find_scripts(
    folders: Optional[Iterable[str]] = None, cli_root: Optional[Path] = None
) -> Dict[str, List[Tuple[str, Optional[str]]]]:
    """Find CLI modules with a ``main`` function, grouped by folder."""
    selected = set(folders) if folders else None
    scripts: Dict[str, List[Tuple[str, Optional[str]]]] = {}

    for folder, path in script_paths(cli_root):
        if selected is not None and folder not in selected:
            continue

        tree = parse_script(path)
        if tree is None or not has_main_function(tree):
            continue

        scripts.setdefault(folder, []).append((path.name, read_description(tree)))

    return {
        folder: sorted(entries, key=lambda entry: entry[0].casefold())
        for folder, entries in sorted(scripts.items(), key=lambda item: item[0].casefold())
    }


def prepare_parser(description: Optional[str] = None) -> argparse.ArgumentParser:
    folders = available_folders()
    parser = argparse.ArgumentParser(description=description or DESCRIPTION)
    parser.add_argument(
        "-f",
        "--folders",
        nargs="+",
        choices=folders,
        metavar="FOLDER",
        help="folders to search (available: %(choices)s)",
    )
    parser.add_argument(
        "-s",
        "--show-folders",
        action="store_true",
        help="show only folder names",
    )
    parser.add_argument(
        "-d",
        "--descriptions",
        action="store_true",
        help="show each script's description",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="disable colored output",
    )
    return parser


@cli(prepare_parser=prepare_parser, description=DESCRIPTION)
def main(args: argparse.Namespace) -> int:
    scripts = find_scripts(args.folders)
    roots = [CLI_ROOT, *(root for root in EXTRA_CLI_ROOTS.values() if root.is_dir())]
    print("\n\tLooking for scripts in " + ", ".join(f"'{root}'" for root in roots) + "\n")
    print_scripts(
        scripts,
        show_folders=args.show_folders,
        descriptions=args.descriptions,
        color=not args.no_color and sys.stdout.isatty(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
