"""Offline print toning and DDColor inference, with an explicit model download."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image

from .core import digest

MODEL_PATH = Path("models/ddcolor.onnx")
MODEL_URL = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/ddcolor.onnx"
MODEL_SHA256 = "dd6156f056d0690891ef35f9ee87176d4d976ab19bbd36e57d18e841e064d797"
ENGINES = ("classic", "local-ai", "external")

# Chroma multiplier, followed by CIELAB (a*, b*) shifts in shadows, midtones and highlights.
PALETTES = {
    "hand-tinted": (.67, (1, 2), (4, 9), (1, 4)),
    "1970s": (.78, (-3, 4), (5, 12), (1, 8)),
    "1980s": (.92, (1, -5), (5, 6), (3, 3)),
    "1990s": (.96, (-2, -6), (3, 5), (1, 3)),
    "2000s": (1.04, (-1, -4), (1, 2), (0, -1)),
}


def verify_model(path: Path) -> None:
    if not path.is_file():
        raise ValueError(f"DDColor missing at {path}. Run ultimate-ai-upscaler download-model first")
    if digest(path) != MODEL_SHA256:
        raise ValueError(f"DDColor SHA-256 mismatch at {path}. Use the documented ONNX release")


def download_model(path: Path) -> None:
    """Only this command accesses the network. Never replace a local model."""
    if path.exists() or path.is_symlink():
        verify_model(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        part = Path(folder) / "ddcolor.onnx.part"
        with urlopen(MODEL_URL, timeout=120) as response, part.open("xb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
        verify_model(part)
        path.hardlink_to(part)


def predict_chroma(image: Image.Image, model: Path) -> np.ndarray:
    """Predict 256² Lab color channels from neutral RGB in NCHW order."""
    verify_model(model)
    gray = image.convert("L").resize((256, 256), Image.Resampling.LANCZOS)
    neutral = cv2.cvtColor(np.asarray(gray), cv2.COLOR_GRAY2RGB)
    try:
        net = cv2.dnn.readNetFromONNX(str(model))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setInput(cv2.dnn.blobFromImage(neutral, scalefactor=1 / 255.0))
        output = net.forward()
    except cv2.error as exc:
        raise ValueError(f"DDColor inference failed with OpenCV {cv2.__version__}: {exc}") from exc
    if output.shape != (1, 2, 256, 256) or not np.isfinite(output).all():
        raise ValueError("invalid DDColor output, expected two finite 256x256 Lab channels")
    return np.ascontiguousarray(output[0].transpose(1, 2, 0))


def colorize(image: Image.Image, era: str | None, model: Path | None) -> Image.Image:
    """Keep native lightness. With no model, use the scan's own chroma and a print tint."""
    chroma = predict_chroma(image, model) if model is not None else None
    palette = PALETTES.get(era) if era else None
    if model is None and not palette:
        palette = (1., (0, 1), (2, 5), (0, 2))
    result = Image.new("RGB", image.size)
    # Only expand a strip of the chroma field at a time, even for 8K masters.
    if chroma is not None:
        x = ((np.arange(image.width, dtype=np.float32) + .5) * 256 / image.width) - .5
    for top in range(0, image.height, 128):
        bottom = min(top + 128, image.height)
        strip = image.crop((0, top, image.width, bottom))
        lab = cv2.cvtColor(np.asarray(strip, np.float32) / 255, cv2.COLOR_RGB2LAB)
        if chroma is not None:
            y = ((np.arange(top, bottom, dtype=np.float32) + .5) * 256 / image.height) - .5
            lab[:, :, 1:] = cv2.remap(chroma, *np.meshgrid(x, y), cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE)
        if palette:
            saturation, shadows, mids, lights = palette
            for i in range(2):
                shift = np.interp(lab[:, :, 0], [0, 20, 50, 85, 100],
                                  [0, shadows[i], mids[i], lights[i], 0])
                lab[:, :, i + 1] = saturation * lab[:, :, i + 1] + shift
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        result.paste(Image.fromarray(np.uint8(np.clip(np.rint(rgb * 255), 0, 255))), (0, top))
    return result
