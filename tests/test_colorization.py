import hashlib
import io
import json

import cv2
import numpy as np
import pytest
from PIL import Image

from flowers_upscale import colorization
from flowers_upscale.cli import main


def gray_scan(path):
    rows = np.linspace(40, 200, 271, dtype=np.uint8)
    pixels = np.repeat(rows[:, None], 151, axis=1)
    Image.fromarray(pixels).save(path)
    return pixels


def test_download_is_explicit_verified_and_never_overwrites(tmp_path, monkeypatch):
    payload = b"simulated network response"
    model = tmp_path / "models" / "test.onnx"
    monkeypatch.setattr(colorization, "urlopen", lambda *a, **kw: io.BytesIO(payload))
    with pytest.raises(ValueError, match="SHA-256"):
        colorization.download_model(model)
    assert not model.exists()
    monkeypatch.setattr(colorization, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    colorization.download_model(model)
    assert model.read_bytes() == payload
    monkeypatch.setattr(colorization, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    colorization.download_model(model)
    model.write_bytes(b"another file")
    with pytest.raises(ValueError):
        colorization.download_model(model)
    assert model.read_bytes() == b"another file"


def test_classic_tones_preserve_geometry_and_protected_pixels(tmp_path, monkeypatch):
    monkeypatch.setattr(colorization, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    source = tmp_path / "old photo.png"
    original = gray_scan(source)
    tints = []
    for era in colorization.PALETTES:
        out = tmp_path / era
        assert main(["restore", str(source), "--out", str(out), "--profile", "vintage",
                     "--engine", "classic", "--era", era, "--long-edge", "271",
                     "--protect-box", "5", "6", "20", "260"]) == 0
        assert not (out / "pass1").exists()
        assert main(["resume", str(out)]) == 0
        report = json.loads((out / "report.json").read_text())
        assert report["parameters"]["engine"] == "classic"
        rgb = np.array(Image.open(out / "final.png"))
        assert rgb.shape == (271, 151, 3)
        assert np.all(rgb[6:260, 5:20] == original[6:260, 5:20, None])
        tints.append(rgb.tobytes())
    assert len(set(tints)) == len(colorization.PALETTES)


def test_bad_or_missing_model_does_not_start_job(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    gray_scan(source)
    model = tmp_path / "missing.onnx"
    out = tmp_path / "out"
    monkeypatch.setattr(colorization, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    args = ["restore", str(source), "--profile", "colorize", "--out", str(out),
            "--engine", "local-ai", "--model", str(model)]
    assert main(args) == 2
    model.write_bytes(b"wrong")
    assert main(args) == 2
    assert not out.exists()
    assert main(["restore", str(source), "--engine", "classic", "--out", str(out)]) == 2


def test_local_color_keeps_lightness_and_checks_master(tmp_path, monkeypatch):
    source = tmp_path / "photo.png"
    pixels = gray_scan(source)
    out = tmp_path / "print"

    def synthetic_chroma(image, model):
        ab = np.zeros((256, 256, 2), np.float32)
        ab[:, :, 0] = np.linspace(-12, 12, 256)
        return ab

    monkeypatch.setattr(colorization, "predict_chroma", synthetic_chroma)
    assert main(["restore", str(source), "--out", str(out), "--engine", "local-ai",
                 "--profile", "colorize", "--long-edge", "271"]) == 0
    master = out / "color-master.png"
    rgb = np.array(Image.open(master))
    light = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
    expected = cv2.cvtColor(cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGB), cv2.COLOR_RGB2LAB)[:, :, 0]
    assert np.max(np.abs(light.astype(int) - expected)) <= 2
    assert rgb[128, 0, 0] < rgb[128, -1, 0]
    master.write_bytes(b"changed")
    assert main(["resume", str(out)]) == 2
    assert not (out / "final.png").exists()


@pytest.mark.skipif(not colorization.MODEL_PATH.is_file(), reason="optional local DDColor weights")
def test_ddcolor_cpu_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(colorization, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    source, out = tmp_path / "scan.png", tmp_path / "local"
    gray_scan(source)
    assert main(["restore", str(source), "--profile", "colorize", "--engine", "local-ai",
                 "--out", str(out), "--long-edge", "271"]) == 0
    assert main(["resume", str(out)]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["model"]["sha256"] == colorization.MODEL_SHA256
    rgb = np.array(Image.open(out / "final.png"))
    assert rgb.shape == (271, 151, 3)
    assert np.any(rgb[:, :, 0] != rgb[:, :, 2])
