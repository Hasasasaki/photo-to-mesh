"""Local single- and multi-view shape generation GUI. Run ./run_gui.sh."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Gradio reads this variable at import time. Avoid a shared, root-owned /tmp/gradio.
_gtmp = os.environ.get("GRADIO_TEMP_DIR") or str(Path.home() / ".cache" / "photo-to-mesh" / "gradio")
try:
    Path(_gtmp).mkdir(parents=True, exist_ok=True)
except OSError:
    _gtmp = tempfile.mkdtemp(prefix="photo-to-mesh-gradio-")
os.environ["GRADIO_TEMP_DIR"] = _gtmp
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import numpy as np
from PIL import Image, ImageOps

from src import shape_models
from src.mesh_export import export_mesh

SAVE = Path(__file__).resolve().parent / "data" / "output"
VIEWS = ("front", "left", "back", "right")
_SAM = None


def sam3_mask(image: Image.Image, prompt: str) -> Image.Image:
    global _SAM
    import torch

    if _SAM is None:
        from sam3.model.sam3_image_processor import Sam3Processor

        from src.common import build_sam3
        _SAM = Sam3Processor(build_sam3())
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = _SAM.set_image(image)
        result = _SAM.set_text_prompt(state=state, prompt=prompt)
    scores = result["scores"].float().cpu().numpy().reshape(-1)
    if len(scores) == 0 or scores.max() < 0.3:
        gr.Warning("No confident SAM 3 match. Keeping the full image. Try a more specific prompt.")
        return Image.new("L", image.size, 255)
    mask = result["masks"][int(scores.argmax())].float().cpu().numpy()
    if mask.ndim == 3:
        mask = mask[0]
    return Image.fromarray((mask > 0.5).astype(np.uint8) * 255).resize(image.size, Image.NEAREST)


def prep_rgba(image, bg_mode, prompt):
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    if bg_mode == "SAM 3 prompt":
        try:
            rgba.putalpha(sam3_mask(rgba.convert("RGB"), prompt))
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            gr.Warning(f"SAM 3 unavailable ({type(exc).__name__}). Using automatic background removal.")
            bg_mode = "rembg auto"
    if bg_mode == "rembg auto" and rgba.getchannel("A").getextrema()[0] == 255:
        from rembg import remove
        rgba = remove(rgba.convert("RGB")).convert("RGBA")
    alpha = rgba.getchannel("A")
    bounds = alpha.getbbox()
    if not bounds or bounds[2] - bounds[0] < 2 or bounds[3] - bounds[1] < 2:
        raise gr.Error("The mask is empty or too narrow. Try another image or background mode.")
    preview = Image.composite(rgba.convert("RGB"), Image.new("RGB", rgba.size, "white"), alpha)
    return rgba, preview


def unload():
    global _SAM
    _SAM = None
    shape_models.clear_models()


def prepare_views(images, bg_mode, prompt, low_memory):
    single = len(images) == 1
    raw = {name: im for name, im in zip(VIEWS, images) if im is not None}
    if not raw:
        raise gr.Error("Upload an image first." if single else "Provide at least one view.")
    if low_memory:
        unload()
    inputs, previews = {}, []
    try:
        for name, image in raw.items():
            inputs[name], preview = prep_rgba(image, bg_mode, prompt)
            previews.append(preview)
    finally:
        if low_memory and _SAM is not None:
            unload()
    if single:
        return inputs["front"], previews[0]
    return inputs, previews


def resize(state, keep_largest, repair, real_size, size_unit, axis, obj_unit):
    if state is None:
        raise gr.Error("Generate a mesh first.")
    raw, description = state
    try:
        glb, files, info = export_mesh(raw, SAVE, keep_largest=keep_largest, repair=repair,
                                       real_size=real_size, size_unit=size_unit, axis=axis, obj_unit=obj_unit)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return glb, files, f"{description}\n\n{info}"


def generate(images, bg_mode, prompt, low_memory, key, steps, resolution, guidance, seed, *export_options):
    if key not in shape_models.MODELS or shape_models.MODELS[key].multiview != (len(images) == 4):
        raise gr.Error("Choose a model for this tab.")
    try:
        if shape_models.is_trellis(key):
            shape_models.trellis_command(key)  # Fail before any mask download if setup is missing.
            low_memory = True  # Free both Hunyuan and SAM before the worker starts.
        prepared, preview = prepare_views(images, bg_mode, prompt, low_memory)
        raw = shape_models.generate(key, prepared, steps, resolution, guidance, seed, low_memory)
    except (RuntimeError, ValueError, ImportError, OSError) as exc:
        raise gr.Error(str(exc)) from exc
    description = shape_models.MODELS[key].label
    if isinstance(prepared, dict):
        description += " · " + ", ".join(prepared)
    state = (raw, description)
    return preview, *resize(state, *export_options), state


def _sampling_controls(key):
    trellis = shape_models.is_trellis(key)
    turbo = not trellis and shape_models.MODELS[key].turbo
    return (
        gr.update(visible=not trellis, value=5 if turbo else 50, interactive=not turbo),
        gr.update(visible=not trellis, value=5.0 if turbo else 7.5, interactive=not turbo),
        gr.update(visible=not trellis),
        gr.update(visible=not trellis),
        gr.update(visible=trellis),
    )


# GPU models are shared by the process, but each browser tab owns its source mesh.
# One queue prevents a second request from unloading a model during inference.
_GPU = {"concurrency_id": "gpu", "concurrency_limit": 1}


def _tab(multi):
    name = "mv" if multi else "single"
    state = gr.State(None)
    models = [(m.label, k) for k, m in shape_models.MODELS.items() if m.multiview == multi]
    with gr.Row():
        with gr.Column():
            if multi:
                gr.Markdown("Use 1–4 views, in clockwise order. Leave unused slots empty.")
                with gr.Row():
                    inputs = [_image("Front"), _image("Left · 90°")]
                with gr.Row():
                    inputs += [_image("Back"), _image("Right · 270°")]
            else:
                inputs = [_image("Photo or transparent PNG")]
            model = gr.Radio(models, value=name, label="Shape model", info="Turbo uses five steps for a quick preview.")
            trellis_note = gr.Markdown(
                "**Experimental geometry only** · Linux, 24 GB NVIDIA GPU and "
                "[DINOv3 access](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m). "
                "Run `./setup.sh trellis2` once. Each run frees its GPU memory on exit.",
                visible=False,
            )
            bg = gr.Radio(["rembg auto", "SAM 3 prompt", "none"], value="rembg auto",
                          label="Background removal", info="Auto keeps existing transparency.")
            prompt = gr.Textbox(value="the object", label="SAM 3 prompt", visible=False)
            bg.change(lambda mode: gr.update(visible=mode == "SAM 3 prompt"), bg, prompt, queue=False, api_name=False)
            low = gr.Checkbox(label="Save GPU memory", info="Decode in smaller batches and unload models after use.")
            with gr.Accordion("Generation settings", open=False):
                steps = gr.Slider(5, 100, value=50, step=5, label="Diffusion steps")
                guidance = gr.Slider(1, 15, value=7.5, step=0.5, label="Guidance")
                resolution = gr.Slider(128, 512, value=384, step=64, label="Octree resolution")
                seed = gr.Number(value=42, label="Seed", precision=0)
            model.change(_sampling_controls, model, [steps, guidance, resolution, low, trellis_note], queue=False, api_name=False)
            with gr.Row():
                preview_btn = gr.Button("Preview mask")
                generate_btn = gr.Button("Generate mesh", variant="primary")
        with gr.Column():
            viewer = gr.Model3D(label="Mesh · drag to orbit", height=350)
            if multi:
                masked = gr.Gallery(label="Masked inputs", columns=4, height=150, interactive=False)
            else:
                masked = gr.Image(label="Masked input", height=150, interactive=False)
            with gr.Row():
                keep = gr.Checkbox(value=True, label="Keep largest part")
                repair = gr.Checkbox(label="Repair mesh", info="May close intentional 3- or 4-edge holes.")
            with gr.Row():
                size = gr.Number(value=0, minimum=0, label="Real size · 0 for preview")
                unit = gr.Dropdown(["mm", "cm", "in"], value="mm", label="Unit")
                axis = gr.Dropdown(["tallest", "X", "Y", "Z"], value="tallest", label="Axis")
            obj = gr.Dropdown(["mm", "cm", "in"], value="mm", label="OBJ unit")
            again = gr.Button("Apply cleanup & resize without regenerating")
            info = gr.Markdown()
            downloads = gr.File(label="Download · GLB (m), STL (mm), OBJ", file_count="multiple", interactive=False)

    def preview_fn(*values):
        return prepare_views(values[:len(inputs)], *values[len(inputs):])[1]

    def generate_fn(*values):
        return generate(values[:len(inputs)], *values[len(inputs):])

    masks = [*inputs, bg, prompt, low]
    options = [keep, repair, size, unit, axis, obj]
    outputs = [viewer, downloads, info]
    preview_btn.click(preview_fn, masks, masked, api_name=f"preview_{name}", **_GPU)
    generate_btn.click(generate_fn, [*masks, model, steps, resolution, guidance, seed, *options],
                       [masked, *outputs, state], api_name=f"gen_{name}", **_GPU)
    again.click(resize, [state, *options], outputs, api_name=f"resize_{name}")


def _image(label):
    return gr.Image(label=label, type="pil", image_mode="RGBA", format="png", height=220)


with gr.Blocks(title="photo-to-mesh") as demo:
    gr.Markdown("# photo-to-mesh\nPreview the mask, generate a shape, then enter one measurement to set its scale.")
    with gr.Tabs():
        with gr.Tab("Single image"):
            _tab(False)
        with gr.Tab("Multi-view"):
            _tab(True)
    release = gr.Button("Unload GPU models", size="sm")
    release.click(unload, api_name=False, **_GPU)

if __name__ == "__main__":
    demo.queue().launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=7860, inbrowser=False)
