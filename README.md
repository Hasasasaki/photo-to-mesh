# photo-to-mesh

[![CI](https://github.com/Hasasasaki/photo-to-mesh/actions/workflows/ci.yml/badge.svg)](https://github.com/Hasasasaki/photo-to-mesh/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11-blue.svg)

Turn one photo or up to four views of an object into a 3D mesh on your own GPU.
Preview the mask, generate a shape, then enter one known measurement to scale
the result. Download an **STL in millimetres**, **GLB in metres** or **OBJ in
your chosen unit**.

<p align="center">
  <img src="assets/hero.gif" width="320" alt="Turntable of a 3D mesh of a spray bottle reconstructed from multiple photos">
  <br>
  <em>A few phone photos → a 3D mesh (Hunyuan3D multi-view), object isolated with SAM 3.</em>
</p>

## Quickstart

Use Linux with an NVIDIA GPU and a compatible driver. The installer creates
a Python 3.11 environment with `uv` and installs PyTorch 2.11 with CUDA 12.8.
The default shape workflow does not compile CUDA extensions.

```bash
git clone https://github.com/Hasasasaki/photo-to-mesh && cd photo-to-mesh
./setup.sh core
./setup.sh routeC
./run_gui.sh
```

Open [localhost:7860](http://127.0.0.1:7860). Upload a photo, click **Preview
mask** to check the cutout, then **Generate mesh**. The default `rembg auto`
mode needs no account and preserves existing PNG transparency. First use
downloads the selected model and any required background remover.

Upgrading from an earlier checkout? Run both setup stages again. If your old
environment uses another Python version or contains conflicting texture packages,
move `.venv` aside first. Your cached shape weights can be reused.

## Choose a model

| Tab | Model | Steps | Shape download | Prefetch with `./setup.sh download` |
|---|---|---:|---:|---|
| Single image | [2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) (default) | 50 | 7.4 GB | `hunyuan-shape` |
| Single image | [2mini Turbo](https://huggingface.co/tencent/Hunyuan3D-2mini/tree/main/hunyuan3d-dit-v2-mini-turbo) | 5 | 3.8 GB | `hunyuan-mini-turbo` |
| Single image | [TRELLIS.2 512](#trellis2-single-image-experimental) | 12 per stage | 7.5 GB | `trellis2-512` |
| Single image | [TRELLIS.2 1024 cascade](#trellis2-single-image-experimental) | 12 per stage | 10.1 GB | `trellis2` |
| Multi-view | [2mv](https://huggingface.co/tencent/Hunyuan3D-2mv) (default) | 50 | 4.9 GB | `hunyuan-mv` |
| Multi-view | [2mv Turbo](https://huggingface.co/tencent/Hunyuan3D-2mv/tree/main/hunyuan3d-dit-v2-mv-turbo) | 5 | 4.9 GB | `hunyuan-mv-turbo` |

Try Turbo for a quick preview. It uses five diffusion steps and guidance 5.
Compare the standard model on the same photos before choosing the final shape.
The step count alone does not predict end-to-end speed or mesh quality.

- For multi-view, use **front, left (90° clockwise), back, right (270°)**.
  Leave missing slots empty. Nearly identical views give the model less useful information.
- The standard Hunyuan models start at 50 steps and guidance 7.5 in the GUI. Adjust
  **Generation settings** to change the seed or octree resolution (128–512).
- **Save GPU memory** releases SAM before shape generation, decodes smaller
  chunks and frees the shape model after use. This can slow repeated runs.
  Switching models also frees the previous shape pipeline. **Unload GPU models**
  releases cached models without removing your last mesh.
- The earlier standard workflow was tested on an RTX 5090 with 32 GB VRAM.
  The new presets need GPU validation. Checkpoint sizes above are disk sizes.
  [Report your GPU results](https://github.com/Hasasasaki/photo-to-mesh/issues/new?template=gpu_report.yml).

### TRELLIS.2 single image (experimental)

[Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2) is an optional
geometry-only alternative for fine details. Start with **512**. The **1024
cascade** refines the coarse shape in a second pass. These are voxel grid
resolutions. Compare both against Hunyuan on your own photos before choosing
a model. This integration has not yet been benchmarked on a GPU.

**Requirements** — Linux x86-64, an NVIDIA GPU with at least 24 GB VRAM
per the [model card](https://huggingface.co/microsoft/TRELLIS.2-4B), a C++
compiler, and a CUDA toolkit with `nvcc` (12.4, 12.6 or 12.8, with 12.8 for
Blackwell). Set `CUDA_HOME` if you have multiple toolkits installed. Request
access to the [DINOv3 encoder](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
on Hugging Face. The other GUI models work without this access.

After the quickstart setup, stop the GUI and run the following from the repo root
with the approved Hugging Face account.

```bash
.venv/bin/hf auth login
./setup.sh trellis2
./setup.sh download trellis2-512  # optional, otherwise fetched on first use
./run_gui.sh
```

Select a TRELLIS.2 preset in **Single image**. Check the mask first. The
worker crops to the opaque foreground and composites it on black. It uses
the selected seed and the model's own sampling schedule. Multi-view and PBR
texturing remain Hunyuan features. Inspect thin features and disconnected
parts with **Keep largest part** turned off before trying repairs.

The installer compiles CUDA extensions in `.venv-trellis2`. It runs separately
from the default setup and `./setup.sh all`. Each generation starts a fresh
process with model offloading enabled, then frees the GPU memory on exit.
This trades repeated load time for compatibility with Hunyuan's dependencies.
Both resolutions share cached weights, including the DINOv3 encoder. Moving
from 512 to 1024 downloads about 2.6 GB more. The texture models and the
upstream background remover are skipped.

For a prepared cutout, the existing CLI also supports these presets.

```bash
.venv/bin/python routeC_feedforward/run_hunyuan.py --model trellis2 \
    --image cutout.png --seed 42 --out data/output/trellis.glb
```

### Scaling, cleanup and downloads

1. Measure one real dimension. For example, enter `25`, choose `cm` and
   select `tallest` if the known dimension is the longest bounding-box side.
   Use X, Y or Z to specify a different axis.
2. Inspect the XYZ dimensions and mesh report. **Keep largest part** selects
   the component with the most triangles. Turn it off for separate parts or
   hollow objects with an internal shell.
3. Optionally tick **Repair mesh** to merge coincident vertices, remove
   duplicate and degenerate triangles, fix winding and fill small holes.
   This can close intentional openings bounded by three or four edges.
4. Click **Apply cleanup & resize without regenerating**. Each change starts
   from this tab's original mesh. Untick repair and apply again to undo it.

With size zero, only a normalized GLB preview is available. A 25 cm measurement
gives 0.25 along the selected axis in GLB and 250 in STL. OBJ supports mm, cm
and inches. Every export gets a new folder in `data/output/mesh_*/`. Old exports
remain on disk until you remove them. Each browser session has separate resize state.

**Before printing**, inspect the mesh in a slicer. The report checks edge closure,
part count and winding. Wall thickness, self-intersections and the accuracy of
unseen geometry still need inspection. The model infers hidden surfaces, and
a single reference measurement scales the whole shape uniformly.

## SAM 3 access (gated weights)

Use **SAM 3 prompt** to isolate an object by name, for example “the blue mug”.
Request access on the [facebook/sam3](https://huggingface.co/facebook/sam3)
model page, then run `.venv/bin/hf auth login`. Weights download on first use.
For an authorized alternative checkpoint, set `SAM3_HF_REPO` and optionally
`SAM3_CKPT` (default `sam3.pt`). Only load checkpoints from sources you trust.

The GUI falls back to automatic removal if SAM 3 cannot load. Select
`none` for a prepared cutout or to keep the entire frame. **Preview mask**
runs the selected background removal without loading a shape checkpoint.

## CLI

```bash
source .venv/bin/activate
python routeC_feedforward/run_hunyuan.py \
    --image data/images/object.png --no-texture --repair --keep-largest \
    --out data/output/mesh.glb
```

The CLI writes a normalized GLB. Add `--model mini-turbo` for a preview,
`--low-memory` for smaller decode chunks, or `--mask data/masks/object.png`
for a pixel-aligned mask (white keeps the object). Without a mask, it
preserves the input alpha. Use the GUI to impose a measurement.

For the optional turntable renderer, install ffmpeg and run `./setup.sh routeA`,
then `python src/turntable.py data/output/mesh.glb --out data/output/mesh_turntable`.

## How it works — Hunyuan3D

**Hunyuan3D is a generative 3D model.** It was trained
on `(image → 3D asset)` pairs and learns a prior `P(shape | image)`. Given a photo,
a flow-matching **DiT** denoises a 3D latent conditioned on image tokens. A VAE
decodes it to an occupancy/SDF field, and marching cubes extracts the surface. The
unseen sides of the object are **plausibly invented** from the learned prior.

```
                         ┌─────────────────────────────────────────────┐
  photo(s) ──► mask  ──► │  CORE: Hunyuan3D  (generative image → mesh)  │ ──► .glb / .stl
              (mask)     │   • Single image   (Hunyuan3D-2.1)           │
                         │   • Multi-view 1-4 (Hunyuan3D-2mv)           │
                         └─────────────────────────────────────────────┘
  many photos ─► SAM 3 ─► VGGT poses+pointmap ─► Open3D mesh  (Route A)  ──► .obj   (reconstruction)
                                              └─► 2D Gaussian Splatting  (Route B)  ──► .ply
```

The multi-view models use per-view embeddings without estimating camera poses.
For geometry based on many overlapping photos, try the experimental routes below.

## Experimental routes (photogrammetric reconstruction)

> ⚠️ Implemented but **not yet validated end-to-end** — treat these as working
> starting points, and please report results. The same applies to the Hunyuan
> PBR **texture stage** (needs the `custom_rasterizer` CUDA build).

Run `./setup.sh routeA` to add VGGT and Open3D after core. Route B includes
Route A and also requires a CUDA toolkit with `nvcc`. Use `./setup.sh texture`
after Route C for experimental PBR texturing, which also requires that toolkit.
Omit `--no-texture` in the CLI to try it. If painting fails, the CLI keeps the
untextured GLB and prints a warning.

```bash
source .venv/bin/activate
# Route A — VGGT point map -> Open3D mesh
python src/mask_sam3.py --images data/images --out data/masks --prompt "the mug"
python src/pose_vggt.py  --images data/images --masks data/masks --scene data/output/scene
python routeA_photogrammetry/mesh_from_pointmap.py --scene data/output/scene --out data/output/mesh_A.obj

# Route B — VGGT poses -> 2D Gaussian Splatting -> TSDF mesh (needs ./setup.sh routeB)
routeB_2dgs/run_2dgs.sh data/output/scene data/output/2dgs
```

**VGGT** estimates camera poses. `run_pipeline.sh` drives the whole thing (video → frames → masks → routes).

## Troubleshooting

- **Setup** checks dependency consistency and required imports at each stage.
  Use `CUDA_INDEX` to select another PyTorch wheel index if your driver requires it.
  A custom index can select a different, untested PyTorch version.
- **Hunyuan shape downloads** use `~/.cache/hy3dgen` or `HY3DGEN_MODELS`. Prefetch with
  `./setup.sh download hunyuan-shape` or another name from the table.
  New shape downloads use the revisions in [shape_models.py](src/shape_models.py).
  An existing config and nonempty checkpoint are reused as-is.
- **Out of memory** — try 2mini Turbo, a lower octree resolution, **Save GPU
  memory** and `rembg auto`. The shape model still needs to fit in VRAM.
- **Remote GPU** — the GUI listens on loopback by default. Forward port 7860
  over SSH, e.g. `ssh -L 7860:127.0.0.1:7860 user@host`. Only set
  `GRADIO_SERVER_NAME` to a different interface if you intend to expose the service.
- **GPU smoke test** — run `.venv/bin/python scripts/check_gpu.py --front photo.jpg`
  from the repo root. See [CONTRIBUTING.md](CONTRIBUTING.md) for all presets.

## Validation

CI covers mask routing, setup failures, model selection, mesh repair, file units
and separate browser sessions with fixture geometry. The TRELLIS.2 tests cover the process boundary and geometry transfer using fixtures. CI does not run CUDA inference.
Routes A/B, PBR texture and the separate [Space demo](space/DEPLOY.md) are experimental.

## Contributing

GPU compatibility reports, bug fixes, and route validation are all welcome —
see [CONTRIBUTING.md](CONTRIBUTING.md). Lint and tests run in CI (`ruff`,
`shellcheck`, `pytest`).

## License

This project's **code** is released under the **MIT License** (see `LICENSE`).

The **models it downloads at runtime keep their own licenses** — review them before
any commercial or redistribution use:
- **Hunyuan3D-2.1 / 2mini / 2mv** — Tencent Hunyuan Community License (has usage
  restrictions; not a permissive OSS license).
- **TRELLIS.2** — [Microsoft model card](https://huggingface.co/microsoft/TRELLIS.2-4B), [sparse decoder](https://huggingface.co/microsoft/TRELLIS-image-large) and [DINOv3 terms](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m).
- **SAM 3** — Meta's SAM license (gated download, research-oriented terms).
- **VGGT** — see its repository for terms.

No model weights are included in this repo.

## Acknowledgements

Built on [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), [Hunyuan3D](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1),
[SAM 3](https://github.com/facebookresearch/sam3),
[VGGT](https://github.com/facebookresearch/vggt),
[2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting), and
[Gradio](https://www.gradio.app/).
