"""Small synthetic fixtures only; no live dataset access."""
from pathlib import Path
import numpy as np
from PIL import Image
import pytest

from utils.image_ops import apply_preset, normalize_adjustments
from services import photo_studio as studio


def test_neutral_and_saturation():
    im = Image.new("RGB", (16, 16), (190, 40, 75))
    assert apply_preset(im, {"engine_version": 2}).tobytes() == im.tobytes()
    gray = np.asarray(apply_preset(im, {"engine_version": 2, "saturation": -1}))
    assert np.array_equal(gray[:, :, 0], gray[:, :, 1])
    assert np.array_equal(gray[:, :, 1], gray[:, :, 2])
    with pytest.raises(ValueError):
        normalize_adjustments({"brightness": float("nan")}, 2)


def test_legacy_default():
    im = Image.new("RGB", (10, 10), (100, 120, 150))
    assert apply_preset(im, {"warmth": .2}).tobytes() == apply_preset(im, {"warmth": .2, "engine_version": 1}).tobytes()


def test_export_pair_and_preview(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    image = root / "a.png"
    Image.new("RGBA", (24, 18), (100, 150, 200, 80)).save(image)
    caption = root / "a.txt"
    caption.write_bytes(b"blue hair, portrait\n")
    original = image.read_bytes()
    dst = root / "_batch_adjust_out"
    plan = studio.plan_export(root, dst, {"cfg": {"engine_version": 2, "brightness": .2}})
    assert not dst.exists()
    row = plan["rows"][0]
    studio.export_one(row, plan["cfg"], root, dst)
    out = row[4]
    assert out.with_suffix(".txt").read_bytes() == caption.read_bytes()
    assert image.read_bytes() == original
    with Image.open(out) as exported:
        buf, _ = studio.preview(image, plan["cfg"], 0)
        with Image.open(buf) as preview:
            assert exported.tobytes() == preview.tobytes()
        assert exported.getchannel("A").getextrema() == (80, 80)
    assert studio.scan(root) == ["a.png"]
    with pytest.raises(FileExistsError):
        studio.export_one(row, plan["cfg"], root, dst)
    assert out.exists()


def test_changed_source_and_unsafe_output(tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    src = root / "x.png"
    Image.new("RGB", (4, 4)).save(src)
    with pytest.raises(ValueError):
        studio.plan_export(root, root, {"cfg": {}})
    dst = tmp_path / "out"
    plan = studio.plan_export(root, dst, {"cfg": {}})
    src.write_bytes(b"changed")
    with pytest.raises(ValueError):
        studio.export_one(plan["rows"][0], plan["cfg"], root, dst)
    assert not dst.exists()
