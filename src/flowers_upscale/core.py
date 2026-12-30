"""Image IO, registration and overlap blending."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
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
    payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    handle = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(handle.name)
    try:
        with handle:
            handle.write(payload.encode("utf-8"))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def grid_boxes(width: int, height: int) -> list[list[int]]:
    if min(width, height) < 3:
        raise ValueError("a 3x3 grid needs at least 3 pixels on each axis")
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


def scaled_size(size: tuple[int, int], target: int) -> tuple[int, int]:
    width, height = size
    scale = target / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def resize_long_edge(image: Image.Image, target: int) -> Image.Image:
    return image.resize(scaled_size(image.size, target), Image.Resampling.LANCZOS)


def register(reference: np.ndarray, candidate: np.ndarray, *,
             fallback: bool = False) -> tuple[np.ndarray | None, dict]:
    """Map candidate coordinates onto reference with a bounded similarity transform."""
    height, width = reference.shape[:2]
    if candidate.shape[:2] != (height, width):
        return None, {"reason": "AI dimensions changed", "actual_size": list(candidate.shape[1::-1])}
    if np.array_equal(reference, candidate):
        return candidate, {"method": "identical", "inliers": None}
    if min(width, height) <= 62:  # ORB excludes a 31-pixel border on either side.
        return None, {"reason": "insufficient keypoints"}
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    can_gray = cv2.cvtColor(candidate, cv2.COLOR_RGB2GRAY)
    matrix, info = _orb_transform(ref_gray, can_gray)
    if matrix is None and fallback and min(width, height) >= 128:
        previous = info
        matrix, info = _sift_transform(ref_gray, can_gray)
        info["orb_rejection"] = previous
    if matrix is None:
        return None, info
    warped = cv2.warpAffine(candidate, matrix, (width, height), dst=reference.copy(),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    return warped, info


def _orb_transform(ref_gray: np.ndarray, can_gray: np.ndarray) -> tuple[np.ndarray | None, dict]:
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
    return _fit_transform(src, dst, ref_gray.shape, "ORB")


def _sift_transform(reference: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """Try mutual SIFT correspondences at print scale on soft or faded scans."""
    size = reference.shape[::-1]
    work = scaled_size(size, min(800, max(size)))
    sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=.015)

    def features(image: np.ndarray):
        small = Image.fromarray(image).resize(work, Image.Resampling.LANCZOS)
        return sift.detectAndCompute(np.asarray(small), None)

    kr, dr = features(reference)
    kc, dc = features(candidate)
    if dr is None or dc is None or min(len(dr), len(dc)) < 20:
        return None, {"reason": "insufficient SIFT keypoints"}

    def matches(first: np.ndarray, second: np.ndarray) -> dict:
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(first, second, k=2)
        return {m.queryIdx: m.trainIdx for m, n in pairs if m.distance < .60 * n.distance}

    forward, reverse = matches(dc, dr), matches(dr, dc)
    # SIFT sometimes describes the same point at multiple orientations.
    points = {kc[i].pt: kr[j].pt for i, j in forward.items() if reverse.get(j) == i}
    if len(points) < 20:
        return None, {"reason": "too few mutual SIFT matches", "matches": len(points)}
    matrix, info = _fit_transform(np.float32(list(points)), np.float32(list(points.values())),
                                  work[::-1], "SIFT")
    if matrix is not None:
        # Map pixel centers between the analysis raster and the working master.
        sx, sy = np.divide(size, work)
        scale = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]])
        matrix = (scale @ np.vstack([matrix, [0, 0, 1]]) @ np.linalg.inv(scale))[:2]
        info.update(matrix=matrix.tolist(), analysis_size=list(work),
                    shift=float(np.linalg.norm(matrix[:, 2])))
    return matrix, info


def _fit_transform(src: np.ndarray, dst: np.ndarray, shape: tuple[int, int],
                   method: str) -> tuple[np.ndarray | None, dict]:
    height, width = shape
    minimum, area = (20, .1) if method == "SIFT" else (10, .02)
    matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=5000, confidence=.995)
    if matrix is None or mask is None:
        return None, {"reason": "similarity estimation failed"}
    inliers = int(mask.sum())
    scale = float(math.hypot(matrix[0, 0], matrix[0, 1]))
    angle = float(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])))
    shift = float(math.hypot(matrix[0, 2], matrix[1, 2]))
    if (inliers < minimum or inliers / len(src) < .6 or not .97 <= scale <= 1.03
            or abs(angle) > 2 or shift > .08 * max(width, height)):
        return None, {"reason": "weak or excessive transform", "matches": len(src), "inliers": inliers,
                      "scale": scale, "angle": angle, "shift": shift}
    # A single detailed logo or corner cannot anchor the entire fragment.
    hull = cv2.convexHull(dst[mask.ravel() != 0])
    coverage = cv2.contourArea(hull) / (width * height)
    if coverage < area:
        return None, {"reason": "matches too localized", "inliers": inliers, "coverage": coverage}
    return matrix, {"method": method + " similarity", "matches": len(src), "inliers": inliers,
                    "scale": scale, "angle": angle, "shift": shift, "matrix": matrix.tolist(),
                    "coverage": coverage}


def registration_mask(shape: tuple[int, int], info: dict) -> np.ndarray:
    """Exclude output pixels whose interpolation would sample outside the edit."""
    if "matrix" not in info:
        return np.ones(shape, bool)
    filled = np.full(shape, 255, np.uint8)
    return cv2.warpAffine(filled, np.asarray(info["matrix"]), shape[::-1]) == 255


def color_match(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    # Limit global per-channel adjustment to prevent local content from changing tone.
    if np.array_equal(reference, candidate):
        return candidate
    ref = reference.astype(np.float32)
    can = candidate.astype(np.float32)
    rm, cm = ref.mean((0, 1)), can.mean((0, 1))
    rs, cs = ref.std((0, 1)), can.std((0, 1))
    gain = np.clip(np.divide(rs, cs, out=np.ones_like(rs), where=cs >= 1), .9, 1.1)
    offset = np.clip(rm - cm * gain, -12, 12)
    return np.uint8(np.rint(np.clip(can * gain + offset, 0, 255)))


def _ramps(width: int, height: int, box: list[int], canvas: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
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
    return wx, wy


def feather(width: int, height: int, box: list[int], canvas: tuple[int, int]) -> np.ndarray:
    wx, wy = _ramps(width, height, box, canvas)
    return wy[:, None] * wx[None, :]


def blend(base: Image.Image, accepted: list[tuple[list[int], Image.Image]],
          preserved: list[list[int]] | None = None) -> Image.Image:
    # Keep working buffers proportional to one strip, even on an 8192² master.
    result = base.copy() if base.mode == "RGB" else base.convert("RGB")
    patches = []
    for box, image in accepted:
        x0, y0, x1, y1 = box
        if image.size != (x1 - x0, y1 - y0):
            raise ValueError("patch size does not match its box")
        patches.append((box, image, *_ramps(*image.size, box, base.size)))
    for top in range(0, base.height, 128):
        bottom = min(top + 128, base.height)
        active = [entry for entry in patches if entry[0][1] < bottom and entry[0][3] > top]
        if not active:
            continue
        weight = np.zeros((bottom - top, base.width), np.float32)
        accum = np.zeros((*weight.shape, 3), np.float32)
        for (x0, y0, x1, y1), image, wx, wy in active:
            start, stop = max(top, y0), min(bottom, y1)
            rows = slice(start - top, stop - top)
            patch = image.crop((0, start - y0, image.width, stop - y0))
            mask = wy[start - y0:stop - y0, None] * wx
            accum[rows, x0:x1] += np.asarray(patch.convert("RGB")) * mask[..., None]
            weight[rows, x0:x1] += mask
        # Below unit coverage the previous master supplies the missing weight.
        # Dividing by weight alone would cancel a lone ROI's feather entirely.
        strip = np.asarray(result.crop((0, top, base.width, bottom)))
        accum += strip * np.maximum(1 - weight, 0)[..., None]
        accum /= np.maximum(weight, 1)[..., None]
        result.paste(Image.fromarray(np.rint(accum).astype(np.uint8)), (0, top))
    for x0, y0, x1, y1 in preserved or []:
        result.paste(base.crop((x0, y0, x1, y1)), (x0, y0))
    return result
