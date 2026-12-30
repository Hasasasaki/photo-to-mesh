"""Check the optional shape worker without CUDA, private downloads or a TRELLIS checkout."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from routeC_feedforward import trellis_worker as worker
from src import shape_models as shapes


def test_square_crop_preserves_alpha_and_centers_on_black():
    image = Image.new("RGBA", (20, 10), (255, 255, 255, 0))
    image.paste((255, 0, 0, 255), (7, 1, 11, 9))
    image.putpixel((8, 6), (0, 200, 0, 128))
    crop = worker.prepare_input(image)
    assert crop.mode == "RGB" and crop.size == (8, 8)
    assert crop.getpixel((0, 0)) == (0, 0, 0)
    assert crop.getpixel((2, 0)) == (255, 0, 0)
    assert crop.getpixel((3, 5)) == (0, 100, 0)
    assert worker.prepare_input(image.convert("RGB")).size == (20, 20)
    with pytest.raises(ValueError, match="foreground"):
        worker.prepare_input(Image.new("RGBA", (64, 64)))


@pytest.mark.parametrize("resolution", [512, 1024])
def test_shape_downloads_only_pinned_stages(tmp_path, monkeypatch, resolution):
    import huggingface_hub as hub

    stages = {
        "sparse_structure_decoder": f"{worker.DECODER}/ckpts/decoder",
        "sparse_structure_flow_model": "ckpts/structure",
        "shape_slat_decoder": "ckpts/mesh",
        "shape_slat_flow_model_512": "ckpts/low",
        "shape_slat_flow_model_1024": "ckpts/high",
        "tex_slat_decoder": "ckpts/texture",
    }
    (tmp_path / "pipeline.json").write_text(json.dumps({"args": {"models": stages}}))
    for name in ("config.json", "model.safetensors"):
        (tmp_path / name).touch()
    snap = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(hub, "snapshot_download", snap)
    files = []

    def download(repo, filename, revision):
        assert snap.called and revision == worker.REVISIONS[repo]
        assert repo == (worker.DECODER if filename.startswith("ckpts/decoder.") else worker.TRELLIS)
        files.append(filename)
        return str(tmp_path / filename)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    _, paths, _ = worker.download(resolution)
    snap.assert_called_once_with(worker.DINO, revision=worker.REVISIONS[worker.DINO],
                                 allow_patterns=["config.json", "model.safetensors"])
    assert set(paths) == set(list(stages)[:4 if resolution == 512 else 5])
    assert len(files) == 1 + len(paths) * 2
    assert not any("texture" in name for name in files)


@pytest.mark.parametrize("resolution", [512, 1024])
def test_geometry_only_sampling(resolution):
    pipe = Mock()
    pipe.models = {"shape_slat_flow_model_512": "low", "shape_slat_flow_model_1024": "high"}
    pipe.get_cond.side_effect = ["cond512", "cond1024"]
    coords = [[0, 1, 2, 3]]
    pipe.sample_sparse_structure.return_value = coords
    pipe.sample_shape_slat.return_value = "latent"
    pipe.sample_shape_slat_cascade.return_value = ("latent", 1024)
    pipe.decode_shape_slat.return_value = (["mesh"], None)
    assert worker.sample(pipe, "rgb", resolution) == "mesh"
    pipe.sample_sparse_structure.assert_called_once_with("cond512", 32)
    if resolution == 512:
        pipe.get_cond.assert_called_once_with(["rgb"], 512)
        pipe.sample_shape_slat.assert_called_once_with("cond512", "low", coords)
        pipe.sample_shape_slat_cascade.assert_not_called()
    else:
        assert pipe.get_cond.call_args_list == [call(["rgb"], 512), call(["rgb"], 1024)]
        pipe.sample_shape_slat_cascade.assert_called_once_with("cond512", "cond1024", "low", "high", 512, 1024, coords)
        pipe.sample_shape_slat.assert_not_called()
    pipe.decode_shape_slat.assert_called_once_with("latent", resolution)
    pipe.sample_tex_slat.assert_not_called()


def test_missing_install_does_not_run_mask_or_download(monkeypatch, tmp_path):
    import app

    monkeypatch.setattr(shapes, "ENGINE", tmp_path / "engine")
    preview = Mock()
    monkeypatch.setattr(app, "prepare_views", preview)
    with pytest.raises(app.gr.Error, match="setup.sh trellis2"):
        app.generate([Image.new("RGB", (10, 10))], "rembg auto", "", False, "trellis2", 50, 384, 7.5, 0)
    preview.assert_not_called()
    with pytest.raises(ValueError, match="views"):
        shapes.generate("trellis2", {"front": object()}, 50, 384, 7.5, 0)


@pytest.mark.parametrize(("code", "hint"), [(10, "CUDA"), (11, "dinov3"), (12, "memory"), (13, "mask"), (1, "terminal")])
def test_worker_failure_is_actionable(monkeypatch, code, hint):
    monkeypatch.setattr(shapes, "trellis_command", lambda key: ["worker"])
    monkeypatch.setattr(shapes.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=code))
    with pytest.raises(RuntimeError, match=hint):
        shapes._run_trellis("trellis2")


@pytest.mark.parametrize("key", ["trellis2", "trellis2-512"])
def test_worker_process_through_gui_export(monkeypatch, tmp_path, key):
    """Exercise the actual interpreter boundary, PNG input, NPZ output and cleanup."""
    import app

    engine = tmp_path / "engine"
    (engine / "TRELLIS.2/trellis2").mkdir(parents=True)
    python = tmp_path / ".venv-trellis2/bin/python"
    python.parent.mkdir(parents=True)
    python.touch(mode=0o755)
    monkeypatch.setattr(shapes, "ENGINE", engine)
    monkeypatch.setattr(app, "SAVE", tmp_path / "exports")
    monkeypatch.setattr(app, "_SAM", object())
    monkeypatch.setattr(shapes, "_pipes", {"single": object()})
    script = engine / "trellis_worker.py"
    script.write_text("""
import sys, numpy as np
from PIL import Image
from pathlib import Path
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
assert sys.flags.isolated and args["--seed"] == "7"
assert Image.open(args["--input"]).getpixel((0, 0))[3] == 0
Path(__file__).with_suffix(".txt").write_text(args["--input"])
np.savez(args["--output"], vertices=[[0, 0, 0], [1, 0, 0], [0, 2, 0]], faces=[[0, 1, 2]])
""")
    command = shapes.trellis_command(key)
    assert command == [str(python), "-I", str(script), "--resolution", "1024" if key == "trellis2" else "512"]
    monkeypatch.setattr(shapes, "trellis_command", lambda key: [sys.executable, *command[1:]])
    image = Image.new("RGBA", (8, 8), "white")
    image.putpixel((0, 0), (0, 0, 0, 0))
    _, _, files, info, _ = app.generate(
        [image], "none", "", False, key, 50, 384, 7.5, 7, True, False, 25, "cm", "tallest", "mm"
    )
    assert not shapes._pipes and app._SAM is None
    assert not Path(script.with_suffix(".txt").read_text()).exists()
    assert "TRELLIS.2" in info and "open or non-manifold" in info
    assert len(files) == 3
    np.testing.assert_allclose(trimesh.load(files[1]).extents, [125, 250, 0])


def test_export_rotation_preserves_winding_and_dimensions(tmp_path):
    mesh = trimesh.creation.box(extents=(1, 2, 3))
    worker.write_geometry(tmp_path / "shape.npz", mesh.vertices, mesh.faces)
    with np.load(tmp_path / "shape.npz", allow_pickle=False) as data:
        result = trimesh.Trimesh(data["vertices"], data["faces"], process=False)
    assert result.is_volume
    np.testing.assert_allclose(result.extents, [1, 3, 2])
    np.testing.assert_allclose(result.vertices[:, 2], -mesh.vertices[:, 1])


def test_malformed_worker_mesh_is_rejected(monkeypatch):
    def invalid(key, *args):
        dest = args[args.index("--output") + 1]
        np.savez(dest, vertices=np.zeros((3, 3)), faces=[[0, 1, 100]])

    monkeypatch.setattr(shapes, "_run_trellis", invalid)
    with pytest.raises(ValueError, match="invalid geometry"):
        shapes.generate("trellis2", Image.new("RGBA", (4, 4)), 50, 384, 7.5, 0)


def test_switching_back_restores_sampling_controls():
    import app

    for key in shapes.TRELLIS_PRESETS:
        *knobs, note = app._sampling_controls(key)
        assert note["visible"] and not any(knob["visible"] for knob in knobs)
    steps, guidance, resolution, memory, note = app._sampling_controls("single")
    assert not note["visible"] and resolution["visible"] and memory["visible"]
    assert steps["interactive"] and guidance["interactive"]
    assert app._sampling_controls("mini-turbo")[0]["value"] == 5
