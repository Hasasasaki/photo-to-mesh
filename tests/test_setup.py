"""Exercise setup's real shell control flow without contacting GitHub or installing packages."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def setup(tmp_path):
    shutil.copy(Path(__file__).resolve().parents[1] / "setup.sh", tmp_path)
    (tmp_path / "routeC_feedforward" / "Hunyuan3D-2.1").mkdir(parents=True)
    bin_dir = tmp_path / ".venv" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "activate").write_text('export PATH="$PWD/.venv/bin:$PATH"\n')
    for command in ("git", "uv", "python"):
        stub = bin_dir / command
        stub.write_text(
            """#!/bin/bash
echo "${0##*/} $*"
case "${0##*/} $*" in
    "git "*" checkout "*) step=pin ;;
    "uv pip install "*) step=install ;;
    "uv pip check") step=check ;;
    "python -") step=imports ;;
    *) exit 0 ;;
esac
if [[ "$step" = "$FAIL_AT" ]]; then exit 42; fi
"""
        )
        stub.chmod(0o755)

    def run(*args, fail_at=""):
        return subprocess.run(
            ["bash", "setup.sh", *args],
            cwd=tmp_path,
            env={"PATH": os.defpath, "HOME": str(tmp_path), "FAIL_AT": fail_at},
            capture_output=True,
            text=True,
            check=False,
        )

    return run


@pytest.mark.parametrize("fail_at", ["pin", "install", "check", "imports"])
def test_shape_setup_stops_on_failure(setup, fail_at):
    result = setup("routeC", fail_at=fail_at)
    assert result.returncode == 42, result
    assert "DONE" not in result.stdout


def test_shape_setup_skips_texture_build(setup):
    result = setup("routeC")
    assert result.returncode == 0, result
    assert ".[shape]" in result.stdout
    assert "texture" not in result.stdout
    assert "DONE" in result.stdout


@pytest.mark.parametrize("key", ["single", "mini-turbo", "mv", "mv-turbo"])
def test_prefetch_uses_runtime_loader(setup, key):
    target = "hunyuan-shape" if key == "single" else f"hunyuan-{key}"
    result = setup("download", target)
    assert result.returncode == 0, result
    assert f"python src/shape_models.py --download {key}\n" in result.stdout
