"""Tests for what importing the package loads."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    ["lume", "lume.variables", "lume.variables.particle_group", "lume.model"],
)
def test_import_does_not_load_beamphysics(module):
    """Importing the package must not load beamphysics.

    Runs in a fresh interpreter because the test session itself imports
    beamphysics.
    """
    code = (
        f"import sys, {module}\n"
        "loaded = [m for m in ('beamphysics', 'pmd_beamphysics') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_particle_group_validation_loads_beamphysics_on_use():
    """Validation works in an interpreter that has not imported beamphysics."""
    code = (
        "import sys\n"
        "from lume.variables import ParticleGroupVariable\n"
        "var = ParticleGroupVariable(name='pg')\n"
        "assert 'beamphysics' not in sys.modules\n"
        "try:\n"
        "    var.validate_value({})\n"
        "except TypeError as exc:\n"
        "    assert 'Value must be of type ParticleGroup' in str(exc)\n"
        "else:\n"
        "    raise AssertionError('no TypeError')\n"
        "from lume.variables.particle_group import ParticleGroup\n"
        "pg = ParticleGroup(data={k: [0] for k in ('x', 'px', 'y', 'py', 'z', 'pz', 't')}"
        " | {'status': [1], 'weight': [1], 'species': 'electron'})\n"
        "var.validate_value(pg)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
