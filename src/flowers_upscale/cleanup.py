"""Conservative, reviewable scan cleanup in oriented source coordinates."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        if image.size != size:
            raise ValueError(f"mask must match oriented source size {size}")
        return np.uint8(np.asarray(image.convert("L")) > 0) * 255


def checked_box(box: list[int], size: tuple[int, int]) -> list[int]:
    left, top, right, bottom = box
    if not (0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]):
        raise ValueError(f"box outside source {size}: {box}")
    return box


def _ridges(gray: np.ndarray, median: np.ndarray) -> np.ndarray:
    """Connect faint, interrupted strokes only when both flanks agree."""
    padded = cv2.copyMakeBorder(gray, 3, 3, 3, 3, cv2.BORDER_REFLECT)
    ridges = np.zeros_like(gray)
    for a, b in ((padded[3:-3, :-6], padded[3:-3, 6:]),
                 (padded[:-6, 3:-3], padded[6:, 3:-3])):
        bright = cv2.subtract(gray, cv2.max(a, b))
        dark = cv2.subtract(cv2.min(a, b), gray)
        strong = (cv2.max(bright, dark) >= 16) & (cv2.absdiff(a, b) < 20)
        ridges[strong] = 255
    supported = np.zeros_like(gray)
    for signal in (cv2.subtract(gray, median), cv2.subtract(median, gray)):
        ridge = cv2.bitwise_and(ridges, np.uint8(signal >= 15) * 255)
        # A one-pixel tolerance accommodates rasterized diagonals and short gaps.
        thick = cv2.dilate(ridge, np.ones((3, 3), np.uint8))
        for angle in np.arange(0, np.pi, np.pi / 16):
            dx, dy = round(8 * np.cos(angle)), round(8 * np.sin(angle))
            kernel = np.zeros((17, 17), np.uint8)
            cv2.line(kernel, (8-dx, 8-dy), (8+dx, 8+dy), 1)
            line = cv2.morphologyEx(thick, cv2.MORPH_OPEN, kernel,
                                    borderType=cv2.BORDER_CONSTANT, borderValue=0)
            supported |= line & ridge
    return supported


def detect_defects(image: Image.Image, archival: bool = False) -> tuple[np.ndarray, dict]:
    """Find small outliers and thin ridges. Natural edges are poor repair targets."""
    gray = np.asarray(image.convert("L"))
    median = cv2.medianBlur(gray, 5 if archival else 9)
    residual = cv2.absdiff(gray, median)
    # Texture in the de-spotted neighborhood raises the detection threshold.
    local = cv2.blur(cv2.absdiff(median, cv2.blur(median, (5, 5))), (7, 7))
    threshold = cv2.addWeighted(local, 4, local, 0, 60 if archival else 34)
    points = cv2.compare(residual, threshold, cv2.CMP_GT)
    if not archival:
        points |= _ridges(gray, median)
    contrast = cv2.morphologyEx(median, cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
    result = np.zeros_like(gray)
    counts = {"spots": 0, "scratches": 0}
    # Connected components let us discard large structures without painting
    # their interiors or erasing fine features enclosed by a contour.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(points)
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if x <= 0 or y <= 0 or x + w >= gray.shape[1] or y + h >= gray.shape[0]:
            continue
        region = np.s_[y:y+h, x:x+w]
        if max(w, h) <= (3 if archival else 7) and area <= (5 if archival else 28):
            if area < .4 * w * h or contrast[y + h//2, x + w//2] > (24 if archival else 42):
                continue
            kind = "spots"
        elif not archival and max(w, h) >= 12 and area <= 5 * max(w, h):
            # Reject corners, branching strokes and one-sided object edges.
            row, col = np.nonzero(labels[region] == i)
            coords = np.column_stack((col, row)).astype(np.float32)
            if min(cv2.minAreaRect(coords)[1]) > 3.5:
                continue
            dx, dy = (3, 0) if h >= w else (0, 3)
            yy, xx = row + y, col + x
            if x < dx or y < dy or x + w + dx > gray.shape[1] or y + h + dy > gray.shape[0]:
                continue
            sides = (gray[yy-dy, xx-dx].astype(int) - gray[yy+dy, xx+dx])
            if np.median(np.abs(sides)) > 18:
                continue
            kind = "scratches"
        else:
            continue
        result[region][labels[region] == i] = 255
        counts[kind] += 1
    return result, counts


def clean_pixels(image: Image.Image, mask: np.ndarray) -> Image.Image:
    """Repair marked pixels only. Leave all other RGB values bit-exact."""
    if not mask.any():
        return image.copy()
    if mask.all():
        raise ValueError("repair mask covers the entire image, no surrounding pixels available")
    original = np.asarray(image)
    repaired = cv2.inpaint(original, mask, 3, cv2.INPAINT_TELEA)
    repaired[mask == 0] = original[mask == 0]
    return Image.fromarray(repaired)


def paper_quad(image: Image.Image) -> list[int] | None:
    """Suggest an inner print on a bright margin. Abstain on partial borders."""
    gray = np.asarray(image.convert("L"))
    if min(image.size) < 32:
        return None
    for edge in (gray[0], gray[-1], gray[:, 0], gray[:, -1]):
        if np.mean(edge > 205) < .95:
            return None
    inside = cv2.morphologyEx(np.uint8(gray < 195), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    outline = max(contours, key=cv2.contourArea)
    quad = cv2.approxPolyDP(outline, .012 * cv2.arcLength(outline, True), True)
    if len(quad) != 4 or not cv2.isContourConvex(quad):
        return None
    if cv2.contourArea(quad) < .55 * image.width * image.height:
        return None
    points = quad.reshape(4, 2)
    points = np.roll(points, -np.argmin(points.sum(axis=1)), axis=0)
    if points[1, 0] < points[3, 0]:
        points = points[[0, 3, 2, 1]]
    # Require a nearly axis-aligned photographic print, with blank paper outside.
    x, y = points.T
    if (min(x) < 1 or min(y) < 1 or max(x) >= image.width - 1 or max(y) >= image.height - 1
            or max(abs(x[0]-x[3]), abs(x[1]-x[2])) > .12 * image.width
            or max(abs(y[0]-y[1]), abs(y[3]-y[2])) > .12 * image.height):
        return None
    outside = np.ones(gray.shape, np.uint8)
    cv2.fillConvexPoly(outside, points, 0)
    if np.mean(gray[outside > 0] < 195) > .03:
        return None
    return (points + np.sign(points.mean(0) - points).astype(int)).ravel().tolist()


def rectify(image: Image.Image, corners: list[int] | None, *, mask: bool = False) -> Image.Image:
    if corners is None:
        return image.copy()
    quad = np.float32(corners).reshape(4, 2)
    if (not cv2.isContourConvex(quad) or cv2.contourArea(quad, oriented=True) <= 0
            or np.any(quad < 0) or np.any(quad >= image.size)):
        raise ValueError("crop corners must be inside the photo in TL TR BR BL order")
    sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    width, height = (round(float(n)) + 1 for n in (sides[:2] + sides[2:]) / 2)
    if min(width, height) < 3:
        raise ValueError("crop is too small")
    target = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    matrix = cv2.getPerspectiveTransform(quad, target)
    return Image.fromarray(cv2.warpPerspective(np.asarray(image), matrix, (width, height),
                                               flags=cv2.INTER_NEAREST if mask else cv2.INTER_CUBIC,
                                               borderMode=cv2.BORDER_REPLICATE))
