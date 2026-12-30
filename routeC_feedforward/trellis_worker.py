"""Isolated TRELLIS.2 geometry worker. Run with .venv-trellis2/bin/python."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ENGINE = Path(__file__).resolve().parent / "TRELLIS.2"
TRELLIS = "microsoft/TRELLIS.2-4B"
DECODER = "microsoft/TRELLIS-image-large"
DINO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
REVISIONS = {
    TRELLIS: "af44b45f2e35a493886929c6d786e563ec68364d",
    DECODER: "25e0d31ffbebe4b5a97464dd851910efc3002d96",
    DINO: "ea8dc2863c51be0a264bab82070e3e8836b02d51",
}


def prepare_input(image: Image.Image) -> Image.Image:
    """Square foreground crop on black, using the caller's alpha even for fully opaque images."""
    rgba = image.convert("RGBA")
    rgba.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    bounds = rgba.getchannel("A").point(lambda alpha: 255 if alpha > 204 else 0).getbbox()
    if bounds is None:
        raise ValueError("No opaque foreground. Check the mask.")
    left, top, right, bottom = bounds
    side = max(right - left, bottom - top)
    if min(right - left, bottom - top) < 2:
        raise ValueError("Foreground is too small. Check the mask.")
    x, y = (left + right - side) // 2, (top + bottom - side) // 2
    crop = rgba.crop((x, y, x + side, y + side))
    rgb = Image.new("RGB", crop.size, "black")
    rgb.paste(crop, mask=crop.getchannel("A"))
    return rgb


def download(resolution: int):
    from huggingface_hub import hf_hub_download, snapshot_download

    # Check the gated encoder first, before downloading multi-GB shape weights.
    encoder = snapshot_download(DINO, revision=REVISIONS[DINO], allow_patterns=["config.json", "model.safetensors"])
    for name in ("config.json", "model.safetensors"):
        if not (Path(encoder) / name).is_file():
            raise FileNotFoundError(f"Missing {name} from {DINO}")
    config = hf_hub_download(TRELLIS, "pipeline.json", revision=REVISIONS[TRELLIS])
    args = json.loads(Path(config).read_text())["args"]
    keys = ["sparse_structure_decoder", "sparse_structure_flow_model", "shape_slat_decoder",
            "shape_slat_flow_model_512"]
    if resolution == 1024:
        keys.append("shape_slat_flow_model_1024")
    paths = {}
    for key in keys:
        # The sparse decoder lives in the earlier TRELLIS repository.
        repo = DECODER if key == "sparse_structure_decoder" else TRELLIS
        stem = args["models"][key].removeprefix(f"{repo}/")
        for ext in (".json", ".safetensors"):
            path = hf_hub_download(repo, stem + ext, revision=REVISIONS[repo])
            paths[key] = path.removesuffix(ext)
    return args, paths, encoder


def build_pipeline(args, paths, encoder):
    from trellis2 import models
    from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, samplers

    # Upstream from_pretrained() loads both texture flows and its own gated
    # background remover. Build only the stages needed for the supplied mask.
    structure = args["sparse_structure_sampler"]
    shape = args["shape_slat_sampler"]
    pipe = Trellis2ImageTo3DPipeline(
        models={k: models.from_pretrained(path) for k, path in paths.items()},
        image_cond_model=DinoV3FeatureExtractor(model_name=encoder),
        sparse_structure_sampler=samplers.FlowEulerGuidanceIntervalSampler(**structure["args"]),
        sparse_structure_sampler_params=structure["params"],
        shape_slat_sampler=samplers.FlowEulerGuidanceIntervalSampler(**shape["args"]),
        shape_slat_sampler_params=shape["params"],
        shape_slat_normalization=args["shape_slat_normalization"],
        rembg_model=None,
        low_vram=True,
    )
    pipe.cuda()
    return pipe


def sample(pipe, rgb, resolution):
    """Follow the pinned upstream 512 or 1024_cascade path up to the shape decoder."""
    cond = pipe.get_cond([rgb], 512)
    detail = pipe.get_cond([rgb], 1024) if resolution == 1024 else None
    coords = pipe.sample_sparse_structure(cond, 32)
    if not len(coords):
        raise ValueError("No foreground structure found.")
    coarse = pipe.models["shape_slat_flow_model_512"]
    if resolution == 512:
        shape = pipe.sample_shape_slat(cond, coarse, coords)
    else:
        shape, resolution = pipe.sample_shape_slat_cascade(
            cond, detail, coarse, pipe.models["shape_slat_flow_model_1024"], 512, 1024, coords
        )
    meshes, _ = pipe.decode_shape_slat(shape, resolution)
    return meshes[0]


def write_geometry(output, vertices, faces):
    # Match Microsoft's O-Voxel GLB export. This rotation preserves winding.
    vertices = vertices[:, [0, 2, 1]]
    vertices[:, 2] *= -1
    np.savez(output, vertices=vertices, faces=faces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, choices=(512, 1024), required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.download and (not args.input or not args.output):
        parser.error("Supply --input and --output, or --download.")
    from huggingface_hub.errors import GatedRepoError

    if not args.download:
        os.environ.update(ATTN_BACKEND="xformers", SPARSE_ATTN_BACKEND="xformers", SPARSE_CONV_BACKEND="flex_gemm")
        sys.path.insert(0, str(ENGINE))
        import torch

        if not torch.cuda.is_available():
            sys.exit(10)
        print(f"TRELLIS.2 · {torch.cuda.get_device_name(0)} · torch {torch.__version__}", flush=True)
        with Image.open(args.input) as photo:
            try:
                rgb = prepare_input(photo)
            except ValueError:
                sys.exit(13)

    try:
        components = download(args.resolution)
    except GatedRepoError:
        print(f"Request access to {DINO} and sign in with hf auth login.", file=sys.stderr)
        sys.exit(11)
    if args.download:
        print("TRELLIS.2 shape files cached.")
        return

    try:
        with torch.no_grad():
            pipe = build_pipeline(*components)
            torch.manual_seed(args.seed)
            mesh = sample(pipe, rgb, args.resolution)
            vertices = mesh.vertices.float().cpu().numpy()
            faces = mesh.faces.int().cpu().numpy()
    except torch.cuda.OutOfMemoryError:
        sys.exit(12)
    write_geometry(args.output, vertices, faces)
    print(f"TRELLIS.2 peak PyTorch allocation {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
