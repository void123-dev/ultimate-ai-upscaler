"""Guarded compositing of a supplied AI restoration candidate."""
from __future__ import annotations

from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image

from .core import digest, read_image, register, registration_mask, resize_long_edge, save_json


def restore_ai(source: Path, candidate: Path, out: Path, boxes: list[list[int]],
               long_edge: int = 8192, prompt_file: Path | None = None,
               editor: str = "external file", strength: float = .7,
               defects_json: Path | None = None,
               protect_boxes: list[list[int]] | None = None,
               tone_match: bool = False,
               feather_px: int | None = None,
               protect_mask: Path | None = None) -> dict:
    """Accept an AI image only after registration; preserve pixels outside boxes."""
    source, candidate = source.resolve(strict=True), candidate.resolve(strict=True)
    out = out.parent.resolve() / out.name
    preview = out.with_name(out.stem + "-preview.png")
    mask_preview = out.with_name(out.stem + "-mask.png") if defects_json else None
    for path in (out, preview, mask_preview, out.with_suffix(".json")):
        if path and (path.is_symlink() or path.exists()):
            raise ValueError(f"output must be a new file: {path}")
    if out.suffix.lower() != ".png":
        raise ValueError("output filename must end in .png")
    if long_edge < 1:
        raise ValueError("long edge must be positive")
    if not 0 < strength <= 1:
        raise ValueError("strength must be greater than 0 and at most 1")
    if prompt_file is not None and not prompt_file.is_file():
        raise ValueError(f"prompt file missing: {prompt_file}")
    if feather_px is not None and not 1 <= feather_px <= 200:
        raise ValueError("feather pixels must be between 1 and 200")
    original, source_format, source_mode = read_image(source)
    edited, candidate_format, candidate_mode = read_image(candidate)
    if not boxes:
        raise ValueError("provide at least one --allow-box to limit AI changes")
    for box in boxes:
        if len(box) != 4 or not all(isinstance(v, int) for v in box):
            raise ValueError("each allow box needs four integer coordinates")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= original.width and 0 <= y0 < y1 <= original.height):
            raise ValueError(f"allow box outside source: {box}")
    for box in protect_boxes or []:
        if len(box) != 4 or not all(isinstance(v, int) for v in box):
            raise ValueError("each protect box needs four integer coordinates")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= original.width and 0 <= y0 < y1 <= original.height):
            raise ValueError(f"protect box outside source: {box}")
    source_ratio = original.width / original.height
    candidate_ratio = edited.width / edited.height
    if abs(candidate_ratio / source_ratio - 1) > .01:
        raise ValueError("AI candidate changed aspect ratio by more than 1%")
    if edited.width < original.width or edited.height < original.height:
        raise ValueError("AI candidate is smaller than original")
    reference = np.asarray(original.resize(edited.size, Image.Resampling.LANCZOS))
    aligned, registration = register(reference, np.asarray(edited), fallback=True)
    if aligned is None:
        raise ValueError(f"AI candidate rejected: {registration['reason']}")
    # Define the selection once, in the photographer's source coordinates.
    selection = np.zeros((original.height, original.width), np.uint8)
    for x0, y0, x1, y1 in boxes:
        selection[y0:y1, x0:x1] = 1
    for x0, y0, x1, y1 in protect_boxes or []:
        selection[y0:y1, x0:x1] = 0
    if protect_mask is not None:
        with Image.open(protect_mask) as supplied:
            supplied.load()
            if supplied.size != original.size:
                raise ValueError("protect mask must match original image dimensions")
            protected = np.asarray(supplied.convert("L")) > 0
        selection[protected] = 0
    defect_count = None
    if defects_json is not None:
        marks = json.loads(defects_json.read_text(encoding="utf-8"))
        if not isinstance(marks, dict):
            raise ValueError("defects JSON must be an object")
        circles, lines = marks.get("circles", []), marks.get("lines", [])
        if not isinstance(circles, list) or not isinstance(lines, list) or not circles and not lines:
            raise ValueError("defects JSON needs nonempty circles or lines lists")
        if len(circles) + len(lines) > 200:
            raise ValueError("too many defect marks")
        small_mask = np.zeros((original.height, original.width), np.uint8)
        for item in circles:
            if (not isinstance(item, list) or len(item) != 3
                    or not all(isinstance(v, int) for v in item)):
                raise ValueError("circle must be [x, y, radius] in original pixels")
            x, y, radius = item
            if not (0 <= x < original.width and 0 <= y < original.height and 1 <= radius <= 20):
                raise ValueError(f"invalid defect circle: {item}")
            cv2.circle(small_mask, (x, y), radius, 1, -1)
        for item in lines:
            if (not isinstance(item, list) or len(item) != 5
                    or not all(isinstance(v, int) for v in item)):
                raise ValueError("line must be [x0, y0, x1, y1, width] in original pixels")
            x0, y0, x1, y1, width = item
            if not (0 <= x0 < original.width and 0 <= x1 < original.width
                    and 0 <= y0 < original.height and 0 <= y1 < original.height
                    and 1 <= width <= 20):
                raise ValueError(f"invalid defect line: {item}")
            cv2.line(small_mask, (x0, y0), (x1, y1), 1, width)
        selection &= small_mask
        defect_count = len(circles) + len(lines)
    mask = cv2.resize(selection, edited.size, interpolation=cv2.INTER_NEAREST_EXACT)
    mask &= registration_mask(mask.shape, registration)
    if not np.any(mask):
        raise ValueError("no valid editable pixels inside the allowed boxes")
    base = reference.copy()
    if tone_match:
        # Match broad tonal distribution while retaining all original geometry and marks.
        reference_pixels = reference[mask > 0]
        candidate_pixels = aligned[mask > 0]
        if len(reference_pixels) < 100:
            raise ValueError("tone matching needs a larger allowed area")
        quantiles = [5, 20, 50, 80, 95]
        for channel in range(3):
            source_levels = np.percentile(reference_pixels[:, channel], quantiles)
            edited_levels = np.percentile(candidate_pixels[:, channel], quantiles)
            xp = np.r_[0, source_levels, 255]
            fp = np.r_[0, edited_levels, 255]
            base[:, :, channel] = np.uint8(np.clip(
                np.interp(reference[:, :, channel], xp, fp), 0, 255))
    # Feather both tone and detail corrections inside the permitted region.
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    fade = feather_px or (2 if defects_json is not None else max(2, round(min(edited.size) * .01)))
    weight = np.clip(distance / fade, 0, 1)[:, :, None]
    corrected = cv2.addWeighted(base, 1 - strength, aligned, strength, 0)
    delta = (corrected.astype(np.float32) - reference) * weight
    result = resize_long_edge(original, long_edge)
    # Resample only the correction, then clip it to the original selection.
    # This avoids double-resampling untouched pixels and Lanczos bleed into ink.
    allowed = Image.fromarray(selection).resize(result.size, Image.Resampling.NEAREST)
    if registration.get("matrix"):
        allowed = Image.fromarray(cv2.bitwise_and(
            np.asarray(allowed), cv2.resize(mask, result.size, interpolation=cv2.INTER_NEAREST_EXACT)))
    for channel in range(3):
        change = Image.fromarray(delta[:, :, channel]).resize(result.size, Image.Resampling.LANCZOS)
        for top in range(0, result.height, 128):
            box = (0, top, result.width, min(top + 128, result.height))
            strip = np.array(result.crop(box))
            correction = np.asarray(change.crop(box)) * np.asarray(allowed.crop(box))
            strip[:, :, channel] = np.clip(np.rint(strip[:, :, channel] + correction), 0, 255)
            result.paste(Image.fromarray(strip), box)
        del change
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        result.save(stream, "PNG")
    with Image.open(out) as checked:
        checked.load()
        if checked.format != "PNG" or checked.size != result.size:
            raise ValueError("exported PNG failed reopen or dimension check")
    small = result.copy()
    small.thumbnail((1200, 1200))
    small.save(preview, "PNG")
    if mask_preview is not None:
        overlay = reference.copy()
        overlay[mask > 0] = (overlay[mask > 0] * .5 + np.array([127, 0, 0])).astype(np.uint8)
        Image.fromarray(overlay, "RGB").save(mask_preview, "PNG")
    report = {
        "method": "guarded AI candidate plus Lanczos export",
        "editor": editor,
        "ai_provenance": "supplied candidate; generative details require visual review",
        "source": str(source), "source_sha256": digest(source),
        "source_format": source_format, "source_mode": source_mode,
        "source_size": list(original.size),
        "candidate": str(candidate), "candidate_sha256": digest(candidate),
        "candidate_format": candidate_format, "candidate_mode": candidate_mode,
        "actual_ai_size": list(edited.size), "registration": registration,
        "allow_boxes_source_pixels": boxes,
        "protect_boxes_source_pixels": protect_boxes or [],
        "protect_mask": str(protect_mask) if protect_mask else None,
        "protect_mask_sha256": digest(protect_mask) if protect_mask else None,
        "defects_json": str(defects_json) if defects_json else None,
        "defects_json_sha256": digest(defects_json) if defects_json else None,
        "defect_marks": defect_count,
        "edited_native_pixels": int(np.count_nonzero(mask)),
        "mask_preview": str(mask_preview) if mask_preview else None,
        "strength": strength,
        "tone_match": tone_match,
        "feather_px": fade,
        "protected_pixels": "outside the selection, including protected areas, use the resized source unchanged",
        "prompt": prompt_file.read_text(encoding="utf-8").strip() if prompt_file else None,
        "output": str(out), "output_size": list(checked.size),
        "output_bytes": out.stat().st_size, "output_sha256": digest(out),
        "preview": str(preview),
    }
    save_json(out.with_suffix(".json"), report)
    return report
