"""Exercise real Gradio state, image preprocessing and export with CPU geometry."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PIL import Image

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gradio_client import Client, handle_file

import app
from src.mesh_export import export_mesh


@pytest.fixture
def transparent():
    image = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    image.paste((45, 125, 80, 255), (6, 6, 26, 26))
    return image


@pytest.mark.parametrize("mode", ["none", "rembg auto"])
def test_existing_alpha_and_preview(transparent, mode):
    image, preview = app.prep_rgba(transparent, mode, "")
    assert image.getchannel("A").tobytes() == transparent.getchannel("A").tobytes()
    assert preview.getpixel((0, 0)) == (255, 255, 255)
    assert preview.getpixel((15, 15)) == (45, 125, 80)


def test_sam_fallback_and_empty_mask(transparent, monkeypatch):
    def unavailable(*args):
        raise OSError("Access denied")

    monkeypatch.setattr(app, "sam3_mask", unavailable)
    monkeypatch.setitem(sys.modules, "rembg", SimpleNamespace(remove=lambda image: transparent))
    with pytest.warns(UserWarning, match="SAM 3 unavailable"):
        rgba, _ = app.prep_rgba(transparent.convert("RGB"), "SAM 3 prompt", "")
    assert rgba.getchannel("A").getbbox() == (6, 6, 26, 26)
    with pytest.raises(app.gr.Error, match="empty"):
        app.prep_rgba(Image.new("RGBA", (8, 8)), "none", "")


def test_repair_can_be_undone_on_resize(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "SAVE", tmp_path)
    box = trimesh.creation.box()
    box.update_faces(np.arange(11))
    state = (box, "single")
    _, first, info = app.resize(state, True, True, 0, "mm", "tallest", "mm")
    assert len(first) == 1 and "watertight" in info
    before = Path(first[0]).read_bytes()
    _, second, info = app.resize(state, True, False, 1, "in", "X", "cm")
    assert len(second) == 3 and "open or non-manifold" in info
    assert first[0] != second[0] and Path(first[0]).read_bytes() == before
    assert len(box.faces) == 11


@pytest.mark.parametrize("invalid", [-1, float("nan"), float("inf")])
def test_invalid_measurements_do_not_export(tmp_path, invalid):
    with pytest.raises(ValueError, match="measurement"):
        export_mesh(trimesh.creation.box(), tmp_path, real_size=invalid)
    assert not list(tmp_path.iterdir())


def test_two_clients_keep_separate_models_and_scale(tmp_path, monkeypatch, transparent):
    """Use actual upload/download and session handling. Only shape inference is replaced."""
    calls = []

    def fixture_model(key, image, *_):
        calls.append(key)
        if key == "mv-turbo":
            assert list(image) == ["front", "right"]
            image = image["front"]
        assert image.getchannel("A").getbbox() == (6, 6, 26, 26)
        return trimesh.creation.box(extents=[1, 2, 3] if key == "single" else [4, 1, 1])

    monkeypatch.setattr(app.shape_models, "generate", fixture_model)
    monkeypatch.setattr(app, "SAVE", tmp_path)
    photo = tmp_path / "source.png"
    transparent.save(photo)
    try:
        _, url, _ = app.demo.queue().launch(server_name="127.0.0.1", prevent_thread_lock=True, quiet=True)
        alice, bob = Client(url, verbose=False), Client(url, verbose=False)
        image = handle_file(str(photo))
        masks = ("none", "", False)
        options = (True, False, 25, "cm", "tallest", "in")
        alice.predict(image, *masks, api_name="/preview_single")
        assert not calls
        alice.predict(image, *masks, "single", 50, 384, 7.5, 42, *options, api_name="/gen_single")
        bob.predict(image, *masks, "mini-turbo", 5, 256, 5, 42, *options, api_name="/gen_single")
        alice.predict(image, None, None, image, *masks, "mv-turbo", 5, 256, 5, 42, *options, api_name="/gen_mv")
        _, files, info = alice.predict(*options, api_name="/resize_single")
        assert calls == ["single", "mini-turbo", "mv-turbo"]
        assert "2.1" in info
        assert [Path(f).suffix for f in files] == [".glb", ".stl", ".obj"]
        for file, size in zip(files, [0.25, 250, 250 / 25.4], strict=True):
            mesh = trimesh.load(file, force="mesh")
            np.testing.assert_allclose(mesh.extents, np.array([1, 2, 3]) * size / 3, rtol=1e-5)
    finally:
        app.demo.close()
