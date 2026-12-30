"""Shape backends shared by setup, CLI, and the local GUI."""
from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

ENGINE = Path(__file__).resolve().parents[1] / "routeC_feedforward"


@dataclass(frozen=True)
class ShapeModel:
    label: str
    repo: str
    revision: str
    folder: str
    turbo: bool = False
    multiview: bool = False

    @property
    def weights(self):
        return "model.fp16.ckpt" if self.repo == "tencent/Hunyuan3D-2.1" else "model.fp16.safetensors"


_MV = "3a761b539b29fe4ff64714813aa9560fd66f5de0"
HUNYUAN_MODELS = {
    "single": ShapeModel("Hunyuan3D 2.1", "tencent/Hunyuan3D-2.1",
                         "0b94677654c57bb9a6b6845cd7b704ccf551d327", "hunyuan3d-dit-v2-1"),
    "mini-turbo": ShapeModel("Hunyuan3D 2mini Turbo", "tencent/Hunyuan3D-2mini",
                             "f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6", "hunyuan3d-dit-v2-mini-turbo", turbo=True),
    "mv": ShapeModel("Hunyuan3D 2mv", "tencent/Hunyuan3D-2mv", _MV, "hunyuan3d-dit-v2-mv", multiview=True),
    "mv-turbo": ShapeModel("Hunyuan3D 2mv Turbo", "tencent/Hunyuan3D-2mv", _MV,
                           "hunyuan3d-dit-v2-mv-turbo", turbo=True, multiview=True),
}


@dataclass(frozen=True)
class TrellisPreset:
    label: str
    resolution: int
    multiview: bool = False


TRELLIS_PRESETS = {
    "trellis2-512": TrellisPreset("TRELLIS.2 · 512", 512),
    "trellis2": TrellisPreset("TRELLIS.2 · 1024 cascade", 1024),
}
MODELS = {**HUNYUAN_MODELS, **TRELLIS_PRESETS}


def is_trellis(key):
    return key in TRELLIS_PRESETS


def trellis_command(key):
    python = ENGINE.parent / ".venv-trellis2" / "bin" / "python"
    if not os.access(python, os.X_OK) or not (ENGINE / "TRELLIS.2" / "trellis2").is_dir():
        raise RuntimeError("TRELLIS.2 needs a separate installation. Run ./setup.sh trellis2 or select Hunyuan3D.")
    return [str(python), "-I", str(ENGINE / "trellis_worker.py"), "--resolution", str(TRELLIS_PRESETS[key].resolution)]


def _run_trellis(key, *args):
    # Keep the two PyTorch / Transformers stacks in separate interpreters.
    # Child diagnostics stay in the server log instead of leaking to the browser.
    result = subprocess.run([*trellis_command(key), *args], check=False)
    if result.returncode:
        messages = {
            10: "TRELLIS.2 needs a CUDA GPU. Check the NVIDIA driver and the separate installation.",
            11: "Request access to facebook/dinov3-vitl16-pretrain-lvd1689m, then run .venv/bin/hf auth login.",
            12: "TRELLIS.2 ran out of GPU memory. Try the 512 preset or Hunyuan3D 2mini Turbo.",
            13: "TRELLIS.2 found no opaque foreground. Check your mask or try another photo.",
        }
        raise RuntimeError(messages.get(result.returncode, "TRELLIS.2 failed. Check the terminal for details."))


def _trellis_mesh(key, image, seed):
    import numpy as np
    import trimesh

    with tempfile.TemporaryDirectory(prefix="photo-to-mesh-") as directory:
        photo = Path(directory) / "input.png"
        output = Path(directory) / "shape.npz"
        image.convert("RGBA").save(photo)
        _run_trellis(key, "--input", str(photo), "--output", str(output), "--seed", str(int(seed or 0)))
        with np.load(output, allow_pickle=False) as data:
            if "vertices" not in data or "faces" not in data:
                raise ValueError("Incomplete TRELLIS.2 output.")
            vertices, faces = data["vertices"], data["faces"]
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in "iu"
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("TRELLIS.2 returned empty or invalid geometry. Check the input mask and retry.")
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def checkpoint(model: ShapeModel) -> Path:
    """Reuse Hunyuan's cache offline. Fetch only the selected format if either file is missing."""
    root = Path(os.environ.get("HY3DGEN_MODELS", "~/.cache/hy3dgen")).expanduser() / model.repo
    folder = root / model.folder
    names = ("config.yaml", model.weights)
    if not all((folder / name).is_file() and (folder / name).stat().st_size for name in names):
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=model.repo, revision=model.revision, local_dir=str(root),
                          allow_patterns=[f"{model.folder}/{name}" for name in names])
        for name in names:
            if not (folder / name).is_file() or not (folder / name).stat().st_size:
                raise FileNotFoundError(f"Missing or empty model file: {folder / name}")
    return folder


def load_pipeline(model: ShapeModel):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Hunyuan generation requires an NVIDIA GPU and CUDA-enabled PyTorch.")
    engine = ENGINE / "Hunyuan3D-2.1" / "hy3dshape"
    if not engine.is_dir():
        raise RuntimeError("Hunyuan engine missing. Run ./setup.sh core and ./setup.sh routeC.")
    for path in (engine, ENGINE):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    safetensors = model.weights.endswith(".safetensors")
    if safetensors:
        import hy3dgen_compat  # noqa: F401  2.0 checkpoints use hy3dgen.shapegen.* targets

    folder = checkpoint(model)
    weights = str(folder / model.weights)
    # Only mmap this large 2.1 file while loading. Leave SAM and file-like loads untouched.
    original_load = torch.load

    def load(f, *args, **kwargs):
        if isinstance(f, str) and f == weights:
            kwargs.setdefault("mmap", True)
        return original_load(f, *args, **kwargs)

    with patch.object(torch, "load", load):
        return Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
            ckpt_path=weights, config_path=str(folder / "config.yaml"), device="cuda",
            dtype=torch.float16, use_safetensors=safetensors,
        )


# Gradio runs all generation and unload events in the same, serialized queue.
# Keep one pipeline warm. Evict it before allocating a different model.
_pipes = {}


def clear_models():
    _pipes.clear()
    if "torch" not in sys.modules:
        return
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate(key, image, steps, resolution, guidance, seed, low_memory=False):
    model = MODELS[key]
    if model.multiview != isinstance(image, dict):
        raise ValueError("Select a model that matches the input views.")
    if is_trellis(key):
        if _pipes:
            clear_models()
        return _trellis_mesh(key, image, seed)

    import torch

    if key not in _pipes:
        if _pipes:
            clear_models()
        _pipes[key] = load_pipeline(model)
    try:
        result = _pipes[key](
            image=image, num_inference_steps=5 if model.turbo else int(steps),
            octree_resolution=int(resolution), guidance_scale=5.0 if model.turbo else float(guidance),
            generator=torch.Generator(device="cuda").manual_seed(int(seed or 0)), output_type="trimesh",
            num_chunks=2000 if low_memory else 8000,
        )
        if not result or result[0] is None:
            raise ValueError("No surface was found. Try a clearer mask or a higher octree resolution.")
        return result[0]
    finally:
        if low_memory:
            clear_models()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download a shape checkpoint to the runtime cache.")
    parser.add_argument("--download", choices=MODELS, required=True)
    key = parser.parse_args().download
    if is_trellis(key):
        try:
            _run_trellis(key, "--download")
        except RuntimeError as exc:
            parser.error(str(exc))
    else:
        print(checkpoint(HUNYUAN_MODELS[key]))
