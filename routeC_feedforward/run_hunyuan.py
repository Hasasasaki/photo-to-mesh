"""Route C — generate a normalized GLB from one image.

Hunyuan3D supports optional PBR texturing after ./setup.sh texture.
TRELLIS.2 generates geometry only. Supply a transparent PNG or a mask
to isolate the object before generation.

    python routeC_feedforward/run_hunyuan.py --image object.png --no-texture
    python routeC_feedforward/run_hunyuan.py --image photo.jpg --mask mask.png \
        --model mini-turbo --repair --out data/output/mesh_C.glb
    python routeC_feedforward/run_hunyuan.py --image cutout.png --model trellis2
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import shape_models
from src.mesh_health import mesh_report, prepare_mesh


def prep_image(image_path: Path, mask_path: Path | None) -> Image.Image:
    """Combine source alpha and a pixel-aligned SAM mask before rotating both."""
    with Image.open(image_path) as source:
        image = source.convert("RGBA")
    if mask_path:
        with Image.open(mask_path) as mask:
            alpha = mask.convert("L").resize(image.size, Image.Resampling.NEAREST)
        image.putalpha(ImageChops.multiply(image.getchannel("A"), alpha))
    if not image.getchannel("A").getbbox():
        raise ValueError("The input is fully transparent. Check the image alpha and mask.")
    return ImageOps.exif_transpose(image)


def texture(shape: Path, image: Image.Image, views: int, resolution: int) -> Path:
    """Run the optional paint stage in the temporary shape directory."""
    paint_root = shape_models.ENGINE / "Hunyuan3D-2.1" / "hy3dpaint"
    sys.path.insert(0, str(paint_root))
    from utils.torchvision_fix import apply_fix

    apply_fix()
    from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

    config = Hunyuan3DPaintConfig(max_num_view=views, resolution=resolution)
    config.multiview_cfg_path = str(paint_root / "cfgs" / "hunyuan-paint-pbr.yaml")
    config.realesrgan_ckpt_path = str(paint_root / "ckpt" / "RealESRGAN_x4plus.pth")
    paint = Hunyuan3DPaintPipeline(config)
    # The pinned engine returns the OBJ path even when GLB conversion fails.
    obj = paint(str(shape), image_path=image, save_glb=True)
    glb = Path(obj).with_suffix(".glb")
    with glb.open("rb") as stream:
        if stream.read(4) != b"glTF":
            raise ValueError("Texture stage produced an invalid GLB.")
    return glb


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a normalized GLB from a single photo.")
    ap.add_argument("--image", type=Path, required=True, help="photo or transparent PNG")
    ap.add_argument("--mask", type=Path, help="optional mask aligned to the stored pixels, white keeps the object")
    ap.add_argument("--out", type=Path, default=Path("data/output/mesh_C.glb"))
    ap.add_argument(
        "--model",
        choices=[key for key, m in shape_models.MODELS.items() if not m.multiview],
        default="single",
        help="single (default), mini-turbo, trellis2 (1024 cascade) or trellis2-512 (512)",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-largest", action="store_true", help="keep only the part with the most triangles")
    ap.add_argument("--repair", action="store_true", help="clean triangles, fix winding and patch small holes")
    hy = ap.add_argument_group("Hunyuan3D only")
    hy.add_argument("--steps", type=int, default=50, help="diffusion steps (Turbo uses 5)")
    hy.add_argument("--octree-resolution", type=int, default=384, help="shape detail, e.g. 128, 256 or 384")
    hy.add_argument("--guidance", type=float, default=5.0, help="guidance scale (Turbo uses 5)")
    hy.add_argument(
        "--low-memory", action="store_true", help="use smaller chunks and release the model after inference"
    )
    hy.add_argument("--no-texture", action="store_true", help="shape only (skip the PBR texture stage)")
    hy.add_argument("--views", type=int, default=6, help="texture multiview count")
    hy.add_argument("--res", type=int, default=512, help="texture resolution")
    args = ap.parse_args()
    trellis = shape_models.is_trellis(args.model)
    if args.out.suffix.lower() != ".glb":
        ap.error("--out must be a .glb file")
    if not trellis and (args.steps <= 0 or args.octree_resolution <= 0):
        ap.error("--steps and --octree-resolution must be positive")
    try:
        image = prep_image(args.image, args.mask)
    except (OSError, ValueError) as error:
        ap.error(str(error))

    if trellis:
        print(
            f"{shape_models.MODELS[args.model].label} · shape only · built-in sampling and low VRAM mode. "
            "Hunyuan3D options are ignored.",
            flush=True,
        )
        if image.getchannel("A").getextrema()[0] == 255:
            print("Using the full image. For object isolation, supply a transparent PNG or --mask.", file=sys.stderr)

    mesh = shape_models.generate(
        args.model, image, args.steps, args.octree_resolution, args.guidance, args.seed, low_memory=args.low_memory
    )
    mesh = prepare_mesh(mesh, keep_largest=args.keep_largest, repair=args.repair)
    print(mesh_report(mesh))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent.resolve()) as workspace:
        result = Path(workspace) / "shape.glb"
        mesh.export(result)
        if not trellis and not args.no_texture:
            if not args.low_memory:
                shape_models.clear_models()
            try:
                result = texture(result, image, args.views, args.res)
            except Exception as error:  # noqa: BLE001  preserve the shape on any optional engine failure
                print(
                    f"[warn] Texture stage failed ({error}). Saving shape only. See ./setup.sh texture.",
                    file=sys.stderr,
                )
        result.replace(args.out)
    print(f"Mesh -> {args.out}")


if __name__ == "__main__":
    main()
