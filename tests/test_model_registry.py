"""Tests of the model registry (fd2bec_store_model / fd2bec_eval_model)."""

import json
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from fd2bec import model_registry as registry

EVALUATOR = """
import sys
from ase.io import read, write
structures = read(sys.argv[1], index=":")
for atoms in structures:
    atoms.info["TOY_energy"] = float(atoms.arrays["oxn"].sum()) + float(sys.argv[3])
write(sys.argv[2], structures)
"""


@pytest.fixture
def stored(tmp_path):
    script = tmp_path / "toy_eval.py"
    script.write_text(EVALUATOR)
    spec = registry.ModelSpec(
        name="toy", command=f"{sys.executable} {{script}} {{input}} {{output}} {{offset}}",
        defaults={"offset": "0.5"}, setups={"default": "export TOY=1"},
        per_atom_arrays={"oxn": {"Ba": 2, "Ti": 4, "O": -2}}, outputs={"energy": "TOY_energy"})
    registry.store_model(spec, {"script": script}, tmp_path / "registry")
    return tmp_path / "registry"


def test_store_load_and_evaluate(tmp_path, stored):
    spec = registry.load_model("toy", stored)
    assert registry.list_models(stored) == ["toy"]
    assert spec.file_path("script").is_file()
    atoms = Atoms("BaTiO3", positions=np.zeros((5, 3)), cell=np.eye(3) * 4, pbc=True)
    write(tmp_path / "in.extxyz", [atoms, atoms])
    registry.evaluate_files(spec, tmp_path / "in.extxyz", tmp_path / "out.extxyz", overrides={"offset": "2"})
    result = read(tmp_path / "out.extxyz", index=":")
    assert [a.info[registry.output_key(spec, "energy")] for a in result] == [2.0, 2.0]
    assert list(result[0].arrays["oxn"]) == [2, 4, -2, -2, -2]


def test_errors(tmp_path, stored):
    spec = registry.load_model("toy", stored)
    with pytest.raises(KeyError):
        registry.evaluation_command(spec, "a", "b", overrides={"unknown": "1"})
    with pytest.raises(KeyError):
        registry.load_model("missing", stored)
    with pytest.raises(FileExistsError):
        registry.store_model(registry.ModelSpec(name="toy", command="x {input} {output}"), {}, stored)
    with pytest.raises(ValueError):
        registry.ModelSpec(name="bad", command="x {input} {output} {undefined}").check()
    with pytest.raises(KeyError):
        registry.setup_script(spec, "nowhere")
    assert json.loads((stored / "toy" / "model.json").read_text())["defaults"] == {"offset": "0.5"}
