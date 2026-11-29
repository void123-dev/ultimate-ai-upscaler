"""Image IO, registration and overlap blending."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

SUPPORTED = {"BMP", "PNG", "JPEG"}


def read_image(path: Path) -> tuple[Image.Image, str, str]:
    try:
        handle = Image.open(path)
    except Exception as exc:
        raise ValueError(f"open: cannot read {path}: {exc}") from exc
    try:
        fmt, mode = handle.format, handle.mode
        if fmt not in SUPPORTED:
            raise ValueError(f"unsupported format {fmt}; expected BMP, PNG or JPEG")
        handle.load()  # Force complete decode, including truncated-file errors.
        image = ImageOps.exif_transpose(handle).convert("RGB")
        return image, fmt, mode
    except Exception as exc:
        raise ValueError(f"decode: cannot read {path}: {exc}") from exc
    finally:
        handle.close()


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def grid_boxes(width: int, height: int) -> list[list[int]]:
    result = []
    xs = [round(i * width / 3) for i in range(4)]
    ys = [round(i * height / 3) for i in range(4)]
    for row in range(3):
        for col in range(3):
            x0, x1 = xs[col], xs[col + 1]
            y0, y1 = ys[row], ys[row + 1]
            dx, dy = math.ceil((x1 - x0) * .2), math.ceil((y1 - y0) * .2)
            result.append([max(0, x0 - dx), max(0, y0 - dy), min(width, x1 + dx), min(height, y1 + dy)])
    return result


def resize_long_edge(image: Image.Image, target: int) -> Image.Image:
    width, height = image.size
    scale = target / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def register(reference: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """Map candidate coordinates onto reference with a bounded similarity transform."""
    height, width = reference.shape[:2]
    if candidate.shape[:2] != (height, width):
        return None, {"reason": "AI dimensions changed", "actual_size": list(candidate.shape[1::-1])}
    if np.array_equal(reference, candidate):
        return candidate, {"method": "identical", "inliers": None}
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    can_gray = cv2.cvtColor(candidate, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=2500)
    kp_ref, des_ref = orb.detectAndCompute(ref_gray, None)
    kp_can, des_can = orb.detectAndCompute(can_gray, None)
    if des_ref is None or des_can is None:
        return None, {"reason": "insufficient keypoints"}
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des_can, des_ref, k=2)
    good = [pair[0] for pair in pairs
            if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
    if len(good) < 12:
        return None, {"reason": "too few unambiguous matches", "matches": len(good)}
    src = np.float32([kp_can[m.queryIdx].pt for m in good])
    dst = np.float32([kp_ref[m.trainIdx].pt for m in good])
    matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=5000, confidence=.995)
    if matrix is None or mask is None:
        return None, {"reason": "similarity estimation failed"}
    inliers = int(mask.sum())
    scale = float(math.hypot(matrix[0, 0], matrix[0, 1]))
    angle = float(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])))
    shift = float(math.hypot(matrix[0, 2], matrix[1, 2]))
    if inliers < 10 or inliers / len(good) < .6 or not .97 <= scale <= 1.03 or abs(angle) > 2 or shift > .08 * max(width, height):
        return None, {"reason": "weak or excessive transform", "matches": len(good), "inliers": inliers,
                      "scale": scale, "angle": angle, "shift": shift}
    warped = cv2.warpAffine(candidate, matrix, (width, height), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT_101)
    return warped, {"method": "ORB similarity", "matches": len(good), "inliers": inliers,
                    "scale": scale, "angle": angle, "shift": shift, "matrix": matrix.tolist()}


def color_match(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    # Limit global per-channel adjustment to prevent local content from changing tone.
    ref = reference.astype(np.float32)
    can = candidate.astype(np.float32)
    rm, cm = ref.mean((0, 1)), can.mean((0, 1))
    rs, cs = ref.std((0, 1)), can.std((0, 1))
    gain = np.clip(rs / np.maximum(cs, 1), .9, 1.1)
    offset = np.clip(rm - cm * gain, -12, 12)
    return np.uint8(np.clip(can * gain + offset, 0, 255))


def feather(width: int, height: int, box: list[int], canvas: tuple[int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    edge = max(1, round(min(width, height) * .12))
    wx, wy = np.ones(width, np.float32), np.ones(height, np.float32)
    if x0 > 0:
        wx[:edge] = np.linspace(0, 1, edge)
    if x1 < canvas[0]:
        wx[-edge:] = np.minimum(wx[-edge:], np.linspace(1, 0, edge))
    if y0 > 0:
        wy[:edge] = np.linspace(0, 1, edge)
    if y1 < canvas[1]:
        wy[-edge:] = np.minimum(wy[-edge:], np.linspace(1, 0, edge))
    return wy[:, None] * wx[None, :]


def blend(base: Image.Image, accepted: list[tuple[list[int], Image.Image]],
          preserved: list[list[int]] | None = None) -> Image.Image:
    base_array = np.asarray(base.convert("RGB"), dtype=np.float32)
    accum = np.zeros_like(base_array)
    weight = np.zeros(base_array.shape[:2], np.float32)
    for box, image in accepted:
        x0, y0, x1, y1 = box
        patch = np.asarray(image.convert("RGB"), dtype=np.float32)
        mask = feather(x1 - x0, y1 - y0, box, base.size)
        accum[y0:y1, x0:x1] += patch * mask[:, :, None]
        weight[y0:y1, x0:x1] += mask
    result = base_array.copy()
    valid = weight > 0
    result[valid] = accum[valid] / weight[valid, None]
    for x0, y0, x1, y1 in preserved or []:
        result[y0:y1, x0:x1] = base_array[y0:y1, x0:x1]
    return Image.fromarray(np.uint8(np.clip(result, 0, 255)), "RGB")
