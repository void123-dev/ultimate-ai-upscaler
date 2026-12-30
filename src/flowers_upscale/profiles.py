"""Restoration plans, editor instructions and profile-specific pixel policies."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .cleanup import checked_box, clean_pixels, detect_defects, paper_quad, read_mask, rectify
from .colorization import MODEL_PATH, MODEL_SHA256, MODEL_URL, colorize
from .core import color_match, digest, read_image, resize_long_edge, scaled_size

LOCAL = ("archival", "cleanup")
COLOR = ("colorize", "vintage")
PROFILES = (*LOCAL, "reconstruct", "portrait", *COLOR)
ERAS = {
    "hand-tinted": "Subtle hand-tinted print, soft muted pigments and restrained saturation.",
    "1970s": "Warm, gently faded 1970s consumer color film with subdued earth tones.",
    "1980s": "1980s photographic print, modest contrast and slightly warm flash colors.",
    "1990s": "Late 1990s studio color negative print, natural skin and soft neutral shadows.",
    "2000s": "Early 2000s studio lab print with clean whites and moderate saturation.",
}


def editor_prompt(profile: str, role: str, era: str | None, board: bool) -> str:
    first = ("Image 1 shows the complete original on the left and additional portraits on the right. "
             "Use those only for stable proportions, never copy age, pose, lighting or clothing. "
             if board else "Image 1 is the complete original photograph. ")
    task = {
        "portrait": "Restore the portrait conservatively. Retain facial asymmetry, age, gaze, "
                    "expression, bone structure, hairline and natural skin texture. No beautification.",
        "reconstruct": "Reconstruct only missing or damaged material from nearby surviving contours. "
                       "Do not invent identifiable details or text where evidence is missing.",
        "colorize": "Apply plausible natural colors with restrained saturation, retaining luminance.",
        "vintage": "Colorize this photograph in a vintage palette. " + ERAS.get(era, ""),
    }[profile]
    region = {
        "face": "Repair the face only. Keep eye, nose, jaw and mouth landmarks fixed.",
        "clothing": "Repair clothing only. Match existing folds, seams and fabric.",
        "background": "Repair the background only. Keep depth of field and existing objects.",
        "damage": "Repair the marked crop without altering intact features.",
        "whole": "Preserve all people, objects, clothing and background geometry.",
    }[role]
    tone = "" if profile in COLOR else " Keep the source color palette."
    return (first + "Edit only image 2. Return its exact crop, aspect ratio, geometry and perspective. "
            "Preserve lighting, grain, natural texture and focus. Avoid halos, repeated patterns, "
            "invented features, excessive sharpening or added text. " + task + " " + region + tone)


def _board(source: Image.Image, references: list[Path]) -> Image.Image:
    board = Image.new("RGB", (1600, 1200), "#252525")
    draw = ImageDraw.Draw(board)
    for index, path in enumerate([None, *references]):
        photo = read_image(path)[0] if path else source
        rows = len(references)
        width, height = (750, 1200 // rows) if index else (850, 1200)
        left, top = (850, (index - 1) * height) if index else (0, 0)
        fitted = ImageOps.contain(photo, (width - 12, height - 32), Image.Resampling.LANCZOS)
        board.paste(fitted, (left + (width - fitted.width) // 2, top + 24))
        draw.text((left + 10, top + 4), f"Reference {index}" if index else "Original", fill="white")
    return board


def working_size(size: tuple[int, int]) -> tuple[int, int]:
    """Keep context on small scans and avoid enlarging by more than 4x."""
    return scaled_size(size, min(1024, 4 * max(size))) if max(size) < 768 else size


def context_box(box: list[int], size: tuple[int, int]) -> list[int]:
    """Give small edits enough surrounding detail to register the submitted crop."""
    result = list(box)
    for axis, limit in enumerate(size):
        span = box[axis + 2] - box[axis]
        width = min(limit, max(256, span))
        result[axis] = max(0, min(limit - width, box[axis] - (width - span) // 2))
        result[axis + 2] = result[axis] + width
    return result


def prepare_profile(source: Path, out: Path, profile: str, long_edge: int, *,
                    regions: list[tuple[str, list[int]]], references: list[Path],
                    era: str | None, protect_boxes: list[list[int]], protect_mask: Path | None,
                    auto_crop: bool, quad: list[int] | None, engine: str | None = None,
                    model: Path | None = None) -> dict:
    if long_edge < 1 or profile not in PROFILES:
        raise ValueError("invalid profile or long edge")
    if references and (profile != "portrait" or len(references) > 4):
        raise ValueError("use up to four references with the portrait profile")
    if era and profile != "vintage":
        raise ValueError("--era requires --profile vintage")
    if profile == "vintage":
        era = era or "hand-tinted"
    if engine and profile not in COLOR:
        raise ValueError("--engine is only for colorize and vintage")
    if model is not None and engine != "local-ai":
        raise ValueError("--model requires --engine local-ai")
    engine = engine or ("opencv" if profile in LOCAL else "external")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("choose an empty directory for each restoration")
    original, fmt, mode = read_image(source)
    if min(original.size) < 3:
        raise ValueError("restoration needs at least 3 pixels on each axis")
    roles = {"portrait": {"face", "clothing", "background"}, "reconstruct": {"damage"}}
    for i, (role, box) in enumerate(regions):
        if role not in roles.get(profile, set()):
            raise ValueError(f"{role} region is incompatible with {profile}")
        x, y, r, b = checked_box(box, original.size)
        for _, (x0, y0, x1, y1) in regions[:i]:
            if x < x1 and x0 < r and y < y1 and y0 < b:
                raise ValueError("use non-overlapping restoration regions")
    if not regions and profile not in LOCAL:
        regions = [("whole", [0, 0, *original.size])]
    if auto_crop:
        quad = paper_quad(original)
    cropped = rectify(original, quad)
    protected = (read_mask(protect_mask, original.size) if protect_mask
                 else np.zeros((original.height, original.width), np.uint8))
    for box in protect_boxes:
        x, y, r, b = checked_box(box, original.size)
        protected[y:b, x:r] = 255
    board = _board(original, references) if references else None
    plan = {
        "schema": 2, "mode": "restoration", "status": "awaiting_review" if profile in LOCAL else "awaiting_edits",
        "source": str(source), "source_sha256": digest(source), "source_size": list(original.size),
        "source_format": fmt, "source_mode": mode, "directory": str(out),
        "parameters": {"profile": profile, "engine": engine, "long_edge": long_edge, "era": era,
                       "auto_crop": auto_crop, "crop_quad": quad, "regions": regions,
                       "protect_boxes": protect_boxes},
        "crop_size": list(cropped.size), "passes": {}, "files": {},
        "references": [{"path": str(p), "sha256": digest(p)} for p in references],
    }
    colored = None
    if engine in ("classic", "local-ai"):
        weights = (model or MODEL_PATH) if engine == "local-ai" else None
        colored = colorize(original, era, weights)
        colored.paste(original, (0, 0), Image.fromarray(protected))
        plan["status"] = "awaiting_color_review"
        plan["opencv_version"] = cv2.__version__
        if weights is not None:
            plan["model"] = {"name": "DDColor", "sha256": MODEL_SHA256, "url": MODEL_URL,
                             "input_size": [256, 256], "device": "CPU"}
    out.mkdir(parents=True, exist_ok=True)

    def save(image: Image.Image, name: str) -> None:
        image.save(out / name, "PNG")
        plan["files"][name] = digest(out / name)

    save(Image.fromarray(protected), "protected.png")
    if colored is not None:
        save(colored, "color-master.png")
        sample = rectify(colored, quad)
        sample.thumbnail((1200, 1200))
        save(sample, "color-preview.png")
    if auto_crop or quad:
        cropped.thumbnail((1200, 1200))
        save(cropped, "crop-preview.png")
    if board is not None:
        save(board, "references.png")
    if profile in LOCAL:
        mask, counts = detect_defects(original, archival=profile == "archival")
        mask[protected != 0] = 0
        save(Image.fromarray(mask), "defects.png")
        overlay = np.array(original)
        overlay[mask != 0] = (255, 40, 35)
        overlay[protected != 0] = overlay[protected != 0] // 2 + [0, 85, 120]
        save(Image.fromarray(overlay), "review.png")
        plan["detected_before_protection"] = counts
        plan["marked_pixels"] = int(np.count_nonzero(mask))
    return plan


def prepare_targets(plan: dict) -> tuple[Image.Image, list[list[int]]]:
    source = read_image(Path(plan["source"]))[0]
    working = tuple(plan.get("working_size", working_size(source.size)))
    plan["working_size"] = list(working)
    target = source.resize(working, Image.Resampling.LANCZOS)
    boxes = []
    for _, box in plan["parameters"]["regions"]:
        boxes.append([round(v * working[i % 2] / source.size[i % 2]) for i, v in enumerate(box)])
    return target, boxes


def profile_pixels(reference: np.ndarray, aligned: np.ndarray, profile: str,
                   role: str, registration: dict) -> np.ndarray:
    """Check coarse portrait structure and preserve luminance during tinting."""
    if profile == "portrait" and role in ("face", "whole") and not np.array_equal(reference, aligned):
        def structure(image: np.ndarray) -> np.ndarray:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            if role == "whole":
                h, w = gray.shape
                gray = gray[h//6:5*h//6, w//5:4*w//5]
            return cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)

        left, right = structure(reference), structure(aligned)
        if min(left.std(), right.std()) < 3:
            raise ValueError("insufficient portrait structure for comparison")
        score = float(cv2.matchTemplate(left, right, cv2.TM_CCOEFF_NORMED)[0, 0])
        registration["structure_correlation"] = score
        if not np.isfinite(score) or score < .85:
            raise ValueError("portrait structure changed too much")
    if profile in COLOR:
        if np.array_equal(reference, aligned):
            return reference.copy()
        color = cv2.cvtColor(aligned, cv2.COLOR_RGB2YCrCb)
        color[:, :, 0] = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
        return cv2.cvtColor(color, cv2.COLOR_YCrCb2RGB)
    return color_match(reference, aligned)


def finish_profile(plan: dict, out: Path, edited: Image.Image | None, repair_mask: Path | None) -> None:
    params = plan["parameters"]
    source = read_image(Path(plan["source"]))[0]
    protected = read_mask(out / "protected.png", source.size)
    if plan["status"] == "awaiting_color_review":
        edited = read_image(out / "color-master.png")[0]
        if edited.size != source.size:
            raise ValueError("color master size changed")
    elif edited is None:
        mask_path = repair_mask or out / "defects.png"
        if mask_path.resolve() in {out / name for name in ("applied-mask.png", "final.png",
                                                            "preview.png", "report.json", "manifest.json")}:
            raise ValueError("keep the reviewed mask separate from restoration outputs")
        mask = read_mask(mask_path, source.size)
        mask[protected != 0] = 0
        fraction = np.count_nonzero(mask) / mask.size
        if repair_mask is None and fraction > .015:
            raise ValueError("dense detections, review defects.png and resume with --repair-mask PATH")
        edited = clean_pixels(source, mask)
        plan["repair_mask_sha256"] = digest(mask_path)
        plan["repaired_pixels"] = int(np.count_nonzero(mask))
        Image.fromarray(mask).save(out / "applied-mask.png")
        protected = cv2.bitwise_not(mask)
    else:
        # Limit resampling to accepted regions even when a small photo was enlarged.
        permitted = np.zeros_like(protected)
        for step, (_, (x, y, r, b)) in zip(plan["passes"]["1"]["steps"], params["regions"]):
            if step["state"] == "accepted" and step["registration"]["method"] != "identical":
                permitted[y:b, x:r] = 255
        protected[permitted == 0] = 255
    # Apply protection before cropping, then again after resampling to stop bleed.
    protection = Image.fromarray(protected)
    edited.paste(source.resize(edited.size, Image.Resampling.LANCZOS), (0, 0),
                 protection.resize(edited.size, Image.Resampling.NEAREST))
    quad = params["crop_quad"]
    if quad:
        quad_scaled = [round(v * (edited.size[i % 2] - 1) / (source.size[i % 2] - 1))
                       for i, v in enumerate(quad)]
        edited = rectify(edited, quad_scaled)
    size = scaled_size(tuple(plan["crop_size"]), params["long_edge"])
    result = edited.resize(size, Image.Resampling.LANCZOS)
    if protected.any():
        baseline = rectify(source, quad).resize(size, Image.Resampling.LANCZOS)
        lock = rectify(protection, quad, mask=True).resize(size, Image.Resampling.NEAREST)
        result.paste(baseline, (0, 0), lock)
        del baseline, lock
    result.save(out / "final.png", "PNG")
    result.thumbnail((1200, 1200))
    result.save(out / "preview.png", "PNG")
    with Image.open(out / "final.png") as verified:
        verified.load()
        if verified.size != size or verified.format != "PNG":
            raise ValueError("invalid restoration export")
    engine = params.get("engine", "opencv" if params["profile"] in LOCAL else "external")
    provenance = {"opencv": "local OpenCV", "classic": "local print toning, no AI",
                  "local-ai": "local DDColor ONNX", "external": "unverified external editor"}
    plan.update(status="complete", final_size=list(size), final_sha256=digest(out / "final.png"),
                final_png_bytes=(out / "final.png").stat().st_size,
                ai_provenance=provenance[engine])
