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
