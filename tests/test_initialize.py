import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "tools" / "initialize.py"
SPEC = importlib.util.spec_from_file_location("initialize", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
initialize = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(initialize)


def test_defines_main_detects_only_top_level_main(tmp_path):
    command = tmp_path / "command.py"
    command.write_text("def main():\n    pass\n", encoding="utf-8")
    helper = tmp_path / "helper.py"
    helper.write_text("def helper():\n    def main():\n        pass\n", encoding="utf-8")

    assert initialize.defines_main(command)
    assert not initialize.defines_main(helper)


def test_helper_modules_are_not_registered_as_console_scripts():
    output = subprocess.run(
        [sys.executable, str(SCRIPT)], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout

    assert 'fd2bec-help = "fd2bec.cli.fd2bec_help:main"' in output
    assert 'space_group = "fd2bec.cli.symmetry.space_group:main"' in output
    assert "fd2bec.cli.parser:main" not in output
    assert "fd2bec.cli.tools:main" not in output
