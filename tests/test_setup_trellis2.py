"""Exercise the optional installer's shell decisions without a GPU, packages or network."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def worker_setup(tmp_path):
    stage = Path("scripts/setup_trellis2.sh")
    (tmp_path / stage.parent).mkdir()
    shutil.copy(Path(__file__).resolve().parents[1] / stage, tmp_path / stage)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    worker = tmp_path / ".venv-trellis2/bin"
    worker.mkdir(parents=True)
    for cmd in ("git", "uv", "c++", "nvcc", "uname", "python"):
        path = (worker if cmd == "python" else bin_dir) / cmd
        path.write_text(
            """#!/bin/bash
case "${0##*/}" in
    uname) if [ "$1" = -s ]; then echo Linux; else echo x86_64; fi ;;
    nvcc) echo "Cuda compilation tools, release $CUDA, V$CUDA.0" ;;
    git) if [ "$1" = init ]; then mkdir -p "$3/.git"; fi ;;
    python) if [ "$1" = "-" ]; then cat; fi ;;
    uv)
        echo "$*"
        if [[ $* = *--no-build-isolation* && $FAIL_BUILD = yes ]]; then exit 42; fi ;;
esac
"""
        )
        path.chmod(0o755)

    def run(cuda, fail_build="no"):
        return subprocess.run(
            ["bash", str(stage)],
            cwd=tmp_path,
            env={
                "PATH": f"{bin_dir}:{os.defpath}",
                "CUDA": cuda,
                "VIRTUAL_ENV": str(tmp_path / ".venv"),
                "FAIL_BUILD": fail_build,
            },
            check=False,
            text=True,
            capture_output=True,
        )

    return run


@pytest.mark.parametrize(("cuda", "torch"), [("12.4", "2.6.0"), ("12.6", "2.8.0"), ("12.8", "2.8.0")])
def test_isolated_trellis_install(worker_setup, tmp_path, cuda, torch):
    result = worker_setup(cuda)
    assert result.returncode == 0, result
    assert f"cu{cuda.replace('.', '')} torch=={torch}" in result.stdout
    calls = [line for line in result.stdout.splitlines() if line.startswith("pip ")]
    assert calls and all(f"--python {tmp_path}/.venv-trellis2/bin/python" in line for line in calls)
    assert "FlexiDualGridVaeDecoder" in result.stdout
    assert "Trellis2ImageTo3DPipeline" in result.stdout


def test_unsupported_cuda_fails_before_install(worker_setup):
    result = worker_setup("11.8")
    assert result.returncode != 0
    assert "CUDA_HOME" in result.stderr
    assert "pip install" not in result.stdout


def test_failed_extension_stops_trellis_setup(worker_setup):
    result = worker_setup("12.8", fail_build="yes")
    assert result.returncode == 42, result
    assert "checks passed" not in result.stdout
