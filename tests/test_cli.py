"""Exercise the Route C CLI with tiny meshes in place of GPU inference."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "routeC_feedforward"))
import run_hunyuan as cli


def test_mask_intersects_alpha_before_exif_rotation(tmp_path):
    image = Image.new("RGBA", (3, 2), (255, 0, 0, 255))
    image.putpixel((1, 0), (0, 0, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # rotate 90 degrees clockwise
    source = tmp_path / "source.png"
    image.save(source, exif=exif)
    mask = Image.new("L", image.size, 255)
    mask.putpixel((0, 0), 0)
    mask.save(tmp_path / "mask.png")
    result = cli.prep_image(source, tmp_path / "mask.png")
    assert result.size == (2, 3)
    alpha = result.getchannel("A")
    assert alpha.getpixel((1, 0)) == 0
    assert alpha.getpixel((1, 1)) == 0
    assert alpha.getpixel((1, 2)) == 255


def test_empty_or_missing_mask_cannot_silently_include_the_background(tmp_path):
    source, mask = tmp_path / "source.png", tmp_path / "mask.png"
    Image.new("RGB", (4, 4)).save(source)
    with pytest.raises(FileNotFoundError):
        cli.prep_image(source, mask)
    Image.new("L", (4, 4), 0).save(mask)
    with pytest.raises(ValueError, match="transparent"):
        cli.prep_image(source, mask)


@pytest.fixture
def photo(tmp_path):
    source = tmp_path / "source.png"
    image = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    image.putpixel((0, 0), (0, 0, 0, 0))
    image.save(source)
    return source


def test_turbo_shape_only_roundtrip(monkeypatch, photo, tmp_path):
    out = tmp_path / "results" / "out.glb"
    generate = Mock(return_value=trimesh.creation.box())
    monkeypatch.setattr(cli.shape_models, "generate", generate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_hunyuan.py",
            "--image",
            str(photo),
            "--out",
            str(out),
            "--no-texture",
            "--model",
            "mini-turbo",
            "--low-memory",
            "--seed",
            "26",
            "--octree-resolution",
            "256",
            "--keep-largest",
            "--repair",
        ],
    )
    cli.main()
    image = generate.call_args.args[1]
    generate.assert_called_once_with("mini-turbo", image, 50, 256, 5.0, 26, low_memory=True)
    assert image.mode == "RGBA"
    assert image.getchannel("A").getextrema() == (0, 255)
    assert list(out.parent.iterdir()) == [out]
    assert trimesh.load(out, force="mesh").is_volume


@pytest.mark.parametrize("conversion_succeeds", [True, False])
def test_texture_keeps_real_glb_even_when_engine_returns_obj(monkeypatch, photo, tmp_path, conversion_succeeds):
    out = tmp_path / "results" / "out.glb"
    generate = Mock(return_value=trimesh.creation.box())
    monkeypatch.setattr(cli.shape_models, "generate", generate)
    monkeypatch.setattr(cli.shape_models, "clear_models", Mock())
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["run_hunyuan.py", "--image", str(photo), "--out", str(out)])

    def paint(shape, image_path, save_glb):
        obj = Path(shape).with_name("textured_mesh.obj")
        obj.write_text("# OBJ")
        if conversion_succeeds:
            trimesh.creation.box(extents=[2, 2, 2]).export(obj.with_suffix(".glb"))
        return str(obj)

    engine = SimpleNamespace(Hunyuan3DPaintConfig=SimpleNamespace, Hunyuan3DPaintPipeline=lambda config: paint)
    monkeypatch.setitem(sys.modules, "textureGenPipeline", engine)
    monkeypatch.setitem(sys.modules, "utils.torchvision_fix", SimpleNamespace(apply_fix=lambda: None))
    cli.main()
    assert generate.call_args.args[0] == "single"
    assert list(out.parent.iterdir()) == [out]
    assert trimesh.load(out, force="mesh").volume == pytest.approx(8 if conversion_succeeds else 1)


@pytest.mark.parametrize("key", ["trellis2", "trellis2-512"])
def test_trellis_cli_always_skips_paint(key, monkeypatch, photo, tmp_path, capsys):
    out = tmp_path / "results" / "out.glb"
    generate = Mock(return_value=trimesh.creation.box())
    paint = Mock()
    monkeypatch.setattr(cli.shape_models, "generate", generate)
    monkeypatch.setattr(cli, "texture", paint)
    monkeypatch.setattr(
        sys, "argv", ["run_hunyuan.py", "--image", str(photo), "--out", str(out), "--model", key, "--seed", "7"]
    )
    cli.main()
    assert generate.call_args.args[0] == key
    assert generate.call_args.args[1].getchannel("A").getextrema() == (0, 255)
    assert generate.call_args.args[5] == 7
    paint.assert_not_called()
    assert trimesh.load(out, force="mesh").is_volume
    status = capsys.readouterr().out
    assert "shape only" in status and "Hunyuan3D options are ignored" in status


@pytest.mark.parametrize("key", ["single", "trellis2", "trellis2-512"])
def test_gpu_checker_reports_parent_memory_only_for_hunyuan(key, monkeypatch, photo, capsys):
    import app
    from scripts import check_gpu

    cuda = Mock()
    cuda.is_available.return_value = True
    cuda.max_memory_allocated.return_value = 3 * 1024**3
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, __version__="test"))
    monkeypatch.setattr(app, "SAVE", photo.parent)
    monkeypatch.setattr(app.shape_models, "trellis_command", Mock())
    monkeypatch.setattr(app.shape_models, "generate", Mock(return_value=trimesh.creation.box()))
    monkeypatch.setattr(sys, "argv", ["check_gpu.py", "--model", key, "--front", str(photo), "--background", "none"])
    check_gpu.main()
    output = capsys.readouterr().out
    assert "PASS" in output
    if key == "single":
        assert "peak PyTorch allocation 3.00 GiB" in output
    else:
        cuda.reset_peak_memory_stats.assert_not_called()
        cuda.max_memory_allocated.assert_not_called()
        assert "peak PyTorch allocation" not in output
