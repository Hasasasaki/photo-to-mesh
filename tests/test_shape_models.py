"""Exercise the real checkpoint selection and pipeline calls without torch or network access."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import shape_models as shapes


@pytest.fixture
def hub(monkeypatch, tmp_path):
    monkeypatch.setenv("HY3DGEN_MODELS", str(tmp_path))
    download = Mock()
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    return download


@pytest.mark.parametrize(
    ("key", "repo", "folder", "extension"),
    [
        ("single", "Hunyuan3D-2.1", "v2-1", "ckpt"),
        ("mini-turbo", "Hunyuan3D-2mini", "v2-mini-turbo", "safetensors"),
        ("mv", "Hunyuan3D-2mv", "v2-mv", "safetensors"),
        ("mv-turbo", "Hunyuan3D-2mv", "v2-mv-turbo", "safetensors"),
    ],
)
def test_fetch_one_format_and_reuse_cache(hub, tmp_path, key, repo, folder, extension):
    model = shapes.MODELS[key]
    directory = tmp_path / "tencent" / repo
    subfolder = f"hunyuan3d-dit-{folder}"
    expected = [f"{subfolder}/config.yaml", f"{subfolder}/model.fp16.{extension}"]

    def fetch(**kwargs):
        for name in kwargs["allow_patterns"]:
            path = Path(kwargs["local_dir"]) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"cached")

    hub.side_effect = fetch
    assert len(model.revision) == 40
    assert shapes.checkpoint(model) == directory / subfolder
    assert shapes.checkpoint(model) == directory / subfolder
    hub.assert_called_once_with(
        repo_id=f"tencent/{repo}", revision=model.revision, local_dir=str(directory), allow_patterns=expected
    )


def test_incomplete_download_is_retried_and_rejected(hub, tmp_path):
    model = shapes.MODELS["single"]
    folder = tmp_path / model.repo / model.folder
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text("model: {}")
    (folder / model.weights).touch()
    with pytest.raises(FileNotFoundError, match="model.fp16.ckpt"):
        shapes.checkpoint(model)
    hub.assert_called_once()


@pytest.fixture
def torch(monkeypatch):
    cuda = SimpleNamespace(is_available=Mock(return_value=True), empty_cache=Mock())
    stub = SimpleNamespace(cuda=cuda, load=Mock(), float16=object(), Generator=Mock())
    monkeypatch.setitem(sys.modules, "torch", stub)
    monkeypatch.setattr(shapes, "_pipes", {})
    return stub


@pytest.mark.parametrize("key", shapes.HUNYUAN_MODELS)
def test_engine_loads_weights_and_yaml_in_correct_order(key, torch, tmp_path, monkeypatch):
    model = shapes.MODELS[key]
    monkeypatch.setattr(shapes, "ENGINE", tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    (tmp_path / "Hunyuan3D-2.1" / "hy3dshape").mkdir(parents=True)
    monkeypatch.setattr(shapes, "checkpoint", lambda _: tmp_path)
    monkeypatch.setitem(sys.modules, "hy3dgen_compat", SimpleNamespace())
    original = torch.load
    pipeline = object()

    # Match the upstream signature. Both arguments are strings, so swapping them
    # would otherwise only fail when attempting to parse a checkpoint as YAML.
    def from_single_file(ckpt_path, config_path, *, device, dtype, use_safetensors):
        assert ckpt_path == str(tmp_path / model.weights)
        assert config_path == str(tmp_path / "config.yaml")
        assert device == "cuda" and dtype is torch.float16
        assert use_safetensors == (key != "single")
        if not use_safetensors:
            torch.load(ckpt_path, map_location="cpu", weights_only=True)
            original.assert_called_once_with(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
            torch.load("other.ckpt")
            original.assert_called_with("other.ckpt")
        return pipeline

    engine = SimpleNamespace(from_single_file=from_single_file)
    monkeypatch.setitem(sys.modules, "hy3dshape.pipelines", SimpleNamespace(Hunyuan3DDiTFlowMatchingPipeline=engine))
    assert shapes.load_pipeline(model) is pipeline
    assert torch.load is original


def test_no_cuda_fails_before_download(torch, hub):
    torch.cuda.is_available.return_value = False
    with pytest.raises(RuntimeError, match="CUDA"):
        shapes.load_pipeline(shapes.MODELS["single"])
    hub.assert_not_called()


@pytest.mark.parametrize(
    ("key", "multi", "steps", "scale"),
    [("single", False, 35, 7.5), ("mini-turbo", False, 5, 5.0), ("mv", True, 35, 7.5), ("mv-turbo", True, 5, 5.0)],
)
def test_generate_forwards_valid_inputs_and_enforces_turbo_settings(key, multi, steps, scale, torch, monkeypatch):
    photo = Image.new("RGBA", (10, 10))
    views = {"front": photo, "right": photo}
    mesh = object()
    pipeline = Mock(return_value=[mesh])
    load = Mock(return_value=pipeline)
    monkeypatch.setattr(shapes, "load_pipeline", load)
    with pytest.raises(ValueError, match="views"):
        shapes.generate(key, photo if multi else views, 35, 256, 7.5, 42)
    load.assert_not_called()

    image = views if multi else photo
    assert shapes.generate(key, image, 35, 256, 7.5, 42) is mesh
    load.assert_called_once_with(shapes.MODELS[key])
    torch.Generator.assert_called_once_with(device="cuda")
    torch.Generator.return_value.manual_seed.assert_called_once_with(42)
    pipeline.assert_called_once_with(
        image=image,
        num_inference_steps=steps,
        octree_resolution=256,
        guidance_scale=scale,
        generator=torch.Generator.return_value.manual_seed.return_value,
        output_type="trimesh",
        num_chunks=8000,
    )


def test_reuse_until_model_switch_then_evict_before_loading(torch, monkeypatch):
    loaded = []

    def load(model):
        assert not shapes._pipes
        assert torch.cuda.empty_cache.call_count == len(loaded)
        loaded.append(model)
        return Mock(return_value=[object()])

    monkeypatch.setattr(shapes, "load_pipeline", load)
    for key in ("single", "single", "mini-turbo"):
        shapes.generate(key, Image.new("RGBA", (10, 10)), 50, 384, 7.5, 42)
    assert loaded == [shapes.MODELS["single"], shapes.MODELS["mini-turbo"]]
    assert list(shapes._pipes) == ["mini-turbo"]


def test_low_memory_evicts_after_success_and_missing_surface(torch, monkeypatch):
    pipeline = Mock(side_effect=[[object()], [None]])
    monkeypatch.setattr(shapes, "load_pipeline", lambda _: pipeline)
    args = ("single", Image.new("RGBA", (10, 10)), 50, 384, 7.5, None)
    shapes.generate(*args, low_memory=True)
    assert not shapes._pipes
    assert pipeline.call_args.kwargs["num_chunks"] == 2000
    torch.Generator.return_value.manual_seed.assert_called_once_with(0)
    with pytest.raises(ValueError, match="surface"):
        shapes.generate(*args, low_memory=True)
    assert not shapes._pipes
    assert torch.cuda.empty_cache.call_count == 2
