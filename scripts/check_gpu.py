"""Run one real shape generation, then verify all three file formats and units."""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.shape_models import MODELS, is_trellis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="single")
    parser.add_argument("--front", type=Path, required=True)
    for name in ("left", "back", "right"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--background", choices=["rembg auto", "none", "SAM 3 prompt"], default="rembg auto")
    parser.add_argument("--prompt", default="the object")
    parser.add_argument("--low-memory", action="store_true",
                        help="use smaller Hunyuan3D chunks (TRELLIS.2 always uses low VRAM mode)")
    args = parser.parse_args()
    trellis = is_trellis(args.model)
    paths = [args.front, args.left, args.back, args.right]
    if not MODELS[args.model].multiview:
        if any(paths[1:]):
            parser.error("Extra views require --model mv or --model mv-turbo.")
        paths = paths[:1]
    import torch

    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required. For CPU checks, see CONTRIBUTING.md.")
    import app

    photos = []
    for path in paths:
        if path:
            with Image.open(path) as im:
                photos.append(ImageOps.exif_transpose(im).convert("RGBA"))
        else:
            photos.append(None)
    if trellis:
        print(f"{MODELS[args.model].label} · shape only · GPU statistics come from the worker", flush=True)
    else:
        print(f"{args.model} on {torch.cuda.get_device_name(0)} with torch {torch.__version__}")
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        app.SAVE = Path(folder)
        _, _, files, info, state = app.generate(
            photos, args.background, args.prompt, args.low_memory, args.model, 20, 256, 7.5, 42,
            True, False, 0, "mm", "tallest", "mm"
        )
        if len(files) != 1 or Path(files[0]).suffix != ".glb":
            raise ValueError("Expected only a preview GLB before setting scale.")
        print(info)
        _, files, _ = app.resize(state, True, False, 25, "cm", "tallest", "in")
        expected = {".glb": 0.25, ".stl": 250, ".obj": 250 / 25.4}
        for file in files:
            mesh = trimesh.load(file, force="mesh")
            if mesh.is_empty or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
                raise ValueError(f"Invalid geometry in {file}")
            if not np.isclose(max(mesh.extents), expected.pop(Path(file).suffix), rtol=1e-4):
                raise ValueError(f"Incorrect scale in {file}")
        if expected:
            raise ValueError(f"Missing formats {list(expected)}")
    summary = f"PASS · {time.monotonic() - start:.1f} s including setup and downloads"
    if not trellis:
        peak = torch.cuda.max_memory_allocated() / 1024**3
        summary += f" · peak PyTorch allocation {peak:.2f} GiB"
    print(summary)


if __name__ == "__main__":
    main()
