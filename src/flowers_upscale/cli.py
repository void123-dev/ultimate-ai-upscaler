"""Command line interface for the explicit file-exchange workflow."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .core import (blend, color_match, digest, grid_boxes, read_image, register,
                   resize_long_edge, save_json)
from .restoration import restore_ai


def prompt(kind: str) -> str:
    text = (
        "Input image 1 is the complete original photograph; input image 2 is the target fragment. "
        "Edit only image 2. Return that fragment with exactly its original crop, pixel dimensions, "
        "and geometry. Preserve its colors, illumination, contours, perspective, natural texture, "
        "and depth of field. Do not invent detail or change objects outside the fragment. "
    )
    if kind == "flowers":
        text += ("For flowers and plants, preserve the shape and positions of every petal and leaf. "
                 "Avoid invented veins, repeated patterns, halos, and excessive sharpening.")
    elif kind == "portrait":
        text += ("For this historical portrait, preserve the person's identity, facial proportions, "
                 "expression, hair, clothing, original sepia tone, paper edges, and any visible "
                 "handwriting. Do not guess missing letters or invent facial detail; avoid plastic "
                 "skin, halos, repeated texture, and excessive sharpening.")
    return text


def preview(image: Image.Image, path: Path, boxes: list[list[int]] | None = None) -> None:
    canvas = image.copy()
    if boxes:
        draw = ImageDraw.Draw(canvas)
        for index, box in enumerate(boxes):
            draw.rectangle(box, outline="red", width=max(1, max(image.size) // 1000))
            draw.text((box[0] + 2, box[1] + 2), str(index), fill="yellow")
    canvas.thumbnail((1200, 1200))
    canvas.save(path, "PNG")


def step_records(base: Image.Image, out: Path, pass_num: int, boxes: list[list[int]],
                 original: Path, kind: str) -> list[dict]:
    folder = out / f"pass{pass_num}"
    (folder / "targets").mkdir(parents=True, exist_ok=True)
    (folder / "ai").mkdir(exist_ok=True)
    (folder / "accepted").mkdir(exist_ok=True)
    records = []
    for index, box in enumerate(boxes):
        name = f"p{pass_num}_{index:02d}.png"
        target = folder / "targets" / name
        base.crop(tuple(box)).save(target, "PNG")
        request = folder / "targets" / f"p{pass_num}_{index:02d}.txt"
        request.write_text(prompt(kind) + "\n", encoding="utf-8")
        records.append({"id": f"p{pass_num}_{index:02d}", "box": box,
                        "reference_image_1": str(original), "target_image_2": str(target),
                        "target_sha256": digest(target), "prompt_file": str(request),
                        "prompt": prompt(kind), "expected_ai": str(folder / "ai" / name),
                        "state": "pending", "attempts": 0})
    return records


def validated_roi(path: Path, size: tuple[int, int]) -> list[list[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    areas = data.get("rois")
    if not isinstance(areas, list) or not 4 <= len(areas) <= 8:
        raise ValueError("ROI JSON must contain 4–8 boxes under 'rois'")
    result = []
    for box in areas:
        if not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, int) for v in box):
            raise ValueError("each ROI must be [x0, y0, x1, y1] with integer pixels")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
            raise ValueError(f"ROI {box} lies outside master {size}")
        result.append(box)
    return result


def verify(manifest: dict, out: Path) -> Path:
    source = Path(manifest["source"])
    if not source.is_file() or digest(source) != manifest["source_sha256"]:
        raise ValueError("original file missing or SHA-256 differs from manifest")
    for pass_data in manifest["passes"].values():
        for item in pass_data["steps"]:
            target = Path(item["target_image_2"])
            if not target.is_file() or digest(target) != item["target_sha256"]:
                raise ValueError(f"prepared target changed: {target}")
            if item.get("ai_sha256"):
                submitted = Path(item["expected_ai"])
                if not submitted.is_file() or digest(submitted) != item["ai_sha256"]:
                    raise ValueError(f"submitted AI fragment changed: {submitted}")
            if item["state"] == "accepted":
                accepted = Path(item["accepted_file"])
                if not accepted.is_file() or digest(accepted) != item["accepted_sha256"]:
                    raise ValueError(f"accepted fragment changed: {accepted}")
    if manifest.get("master1_sha256") and digest(out / "master-pass1.png") != manifest["master1_sha256"]:
        raise ValueError("first-pass master changed")
    return source


def run(path: Path, out: Path, passes: int, long_edge: int, kind: str) -> None:
    if passes != 2 or long_edge < 1:
        raise ValueError("this workflow requires --passes 2 and positive --long-edge")
    source = path.resolve(strict=True)
    image, fmt, mode = read_image(source)
    out = out.resolve()
    if out == source or source.is_relative_to(out):
        raise ValueError("output directory must not contain the original")
    manifest_file = out / "manifest.json"
    if manifest_file.exists():
        old = json.loads(manifest_file.read_text(encoding="utf-8"))
        if (old["source"] != str(source) or old["source_sha256"] != digest(source)
                or old["parameters"] != {"passes": passes, "long_edge": long_edge, "kind": kind}):
            raise ValueError("existing output has another original or parameters")
        verify(old, out)
        print(f"Existing run is verified. Continue: python -m flowers_upscale resume '{out}'")
        return
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    boxes = grid_boxes(*image.size)
    records = step_records(image, out, 1, boxes, source, kind)
    preview(image, out / "preview-original.png", boxes)
    manifest = {"schema": 1, "mode": "file-exchange", "ai_processed": False,
                "source": str(source), "source_sha256": digest(source),
                "source_format": fmt, "source_mode": mode, "source_size": list(image.size),
                "parameters": {"passes": passes, "long_edge": long_edge, "kind": kind},
                "status": "awaiting_pass1", "passes": {"1": {"steps": records}}}
    save_json(manifest_file, manifest)
    print(f"Prepared 9 targets in {out / 'pass1/targets'}")
    print(f"Put edited fragments in {out / 'pass1/ai'} as p1_00.png through p1_08.png")
    print(f"Continue: python -m flowers_upscale resume '{out}'")


def process_pass(manifest: dict, out: Path, number: int, base: Image.Image) -> Image.Image | None:
    steps = manifest["passes"][str(number)]["steps"]
    missing = [Path(s["expected_ai"]).name for s in steps if not Path(s["expected_ai"]).is_file()]
    if missing:
        print(f"Pass {number}: waiting for {', '.join(missing)} in {out / f'pass{number}/ai'}")
        return None
    accepted = []
    for item in steps:
        if item["state"] != "pending":
            if item["state"] == "accepted":
                accepted.append((item["box"], Image.open(item["accepted_file"]).convert("RGB")))
            continue
        box = item["box"]
        ai_file = Path(item["expected_ai"])
        try:
            ai_image, fmt, mode = read_image(ai_file)
            item["actual_ai_size"] = list(ai_image.size)
            item["actual_ai_format"] = fmt
            item["ai_sha256"] = digest(ai_file)
            ref = np.asarray(base.crop(tuple(box)).convert("RGB"))
            aligned, info = register(ref, np.asarray(ai_image))
            item["registration"] = info
            if aligned is None:
                item["state"] = "preserved_previous"
                item["reason"] = info["reason"]
                continue
            adjusted = color_match(ref, aligned)
            accepted_image = Image.fromarray(adjusted, "RGB")
            accepted_path = out / f"pass{number}" / "accepted" / (item["id"] + ".png")
            accepted_image.save(accepted_path, "PNG")
            item["accepted_file"] = str(accepted_path)
            item["accepted_sha256"] = digest(accepted_path)
            item["state"] = "accepted"
            accepted.append((box, accepted_image))
        except ValueError as exc:
            item["state"] = "preserved_previous"
            item["reason"] = str(exc)
    preserved = [s["box"] for s in steps if s["state"] == "preserved_previous"]
    result = blend(base, accepted, preserved)
    master = out / f"master-pass{number}.png"
    result.save(master, "PNG")
    preview(result, out / f"preview-pass{number}.png")
    report = {"pass": number, "master": str(master), "size": list(result.size),
              "preserved_previous_boxes": preserved,
              "steps": [{k: s.get(k) for k in ("id", "box", "state", "actual_ai_size", "reason", "registration")}
                        for s in steps]}
    save_json(out / f"report-pass{number}.json", report)
    return result


def resume(out: Path, roi_json: Path | None = None) -> None:
    out = out.resolve(strict=True)
    manifest_file = out / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    source = verify(manifest, out)
    image, _, _ = read_image(source)
    if manifest["status"] == "awaiting_pass1":
        first = process_pass(manifest, out, 1, image)
        if first is None:
            return
        (out / "intermediate").mkdir(exist_ok=True)
        first.save(out / "intermediate" / "pass1-assembled.png", "PNG")
        master = resize_long_edge(first, manifest["parameters"]["long_edge"])
        master.save(out / "master-pass1.png", "PNG")
        first_report_path = out / "report-pass1.json"
        first_report = json.loads(first_report_path.read_text(encoding="utf-8"))
        first_report["size"] = list(master.size)
        first_report["assembled_size"] = list(first.size)
        save_json(first_report_path, first_report)
        manifest["master1_sha256"] = digest(out / "master-pass1.png")
        preview(master, out / "preview-pass1.png")
        manifest["status"] = "awaiting_roi"
        save_json(manifest_file, manifest)
        print(f"Pass 1 complete: {out / 'master-pass1.png'}")
    if manifest["status"] == "awaiting_roi":
        master, _, _ = read_image(out / "master-pass1.png")
        if roi_json is None:
            print(f"Mark 4–8 areas on {out / 'master-pass1.png'} (preview: {out / 'preview-pass1.png'}).")
            print("ROI JSON: {\"rois\": [[x0,y0,x1,y1], ...]} in master pixels")
            print(f"Continue: python -m flowers_upscale resume '{out}' --roi-json '/path/to/roi.json'")
            return
        boxes = validated_roi(roi_json, master.size)
        manifest["roi_sha256"] = digest(roi_json)
        manifest["roi_boxes"] = boxes
        manifest["passes"]["2"] = {"steps": step_records(master, out, 2, boxes, source,
                                                          manifest["parameters"]["kind"])}
        preview(master, out / "preview-roi.png", boxes)
        manifest["status"] = "awaiting_pass2"
        save_json(manifest_file, manifest)
        print(f"Put edited fragments in {out / 'pass2/ai'} as p2_00.png through p2_{len(boxes)-1:02d}.png")
        print(f"Continue: python -m flowers_upscale resume '{out}'")
        return
    if roi_json is not None and manifest.get("roi_sha256") != digest(roi_json):
        raise ValueError("ROI JSON differs from selected ROI in manifest")
    if manifest["status"] == "awaiting_pass2":
        master, _, _ = read_image(out / "master-pass1.png")
        second = process_pass(manifest, out, 2, master)
        if second is None:
            return
        final_path = out / "final.png"
        second.save(final_path, "PNG")
        reopened, _, _ = read_image(final_path)
        if reopened.size != second.size:
            raise ValueError("exported PNG dimensions differ")
        manifest["final_size"] = list(reopened.size)
        manifest["final_png_bytes"] = final_path.stat().st_size
        # File exchange does not attest that submitted images came from an AI editor.
        manifest["status"] = "complete"
        save_json(manifest_file, manifest)
        save_json(out / "report.json", {"mode": "file-exchange", "ai_provenance": "unverified",
                  "final_png": str(final_path), "final_size": manifest["final_size"],
                  "final_png_bytes": manifest["final_png_bytes"],
                  "passes": {n: json.loads((out / f"report-pass{n}.json").read_text()) for n in (1, 2)}})
        print(f"Verified lossless PNG: {final_path} ({reopened.width}x{reopened.height})")
    elif manifest["status"] == "complete":
        print(f"Already complete: {out / 'final.png'}")


def retry(out: Path, pass_number: int, index: int) -> None:
    """Reopen one defective fragment, with no more than two submissions."""
    out = out.resolve(strict=True)
    path = out / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    verify(manifest, out)
    if str(pass_number) not in manifest["passes"]:
        raise ValueError(f"pass {pass_number} has not been prepared")
    if pass_number == 1 and manifest["status"] not in {"awaiting_pass1", "awaiting_roi"}:
        raise ValueError("pass 1 cannot be retried after ROI selection; start a new run")
    steps = manifest["passes"][str(pass_number)]["steps"]
    if not 0 <= index < len(steps):
        raise ValueError(f"index must be between 0 and {len(steps)-1}")
    step = steps[index]
    if step["attempts"] >= 2:
        raise ValueError("maximum of two targeted retries reached")
    step["attempts"] += 1
    ai = Path(step["expected_ai"])
    if ai.exists():
        archive = out / f"pass{pass_number}" / "attempts"
        archive.mkdir(exist_ok=True)
        ai.replace(archive / f"{step['id']}_attempt{step['attempts']}.png")
    archive = out / f"pass{pass_number}" / "attempts"
    archive.mkdir(exist_ok=True)
    stale = (["master-pass1.png", "preview-pass1.png", "report-pass1.json"]
             if pass_number == 1 else
             ["master-pass2.png", "preview-pass2.png", "report-pass2.json", "final.png", "report.json"])
    for name in stale:
        old = out / name
        if old.exists():
            old.replace(archive / f"{step['id']}_attempt{step['attempts']}_{name}")
    step["state"] = "pending"
    for key in ("reason", "registration", "actual_ai_size", "actual_ai_format", "ai_sha256"):
        step.pop(key, None)
    if pass_number == 1:
        manifest["status"] = "awaiting_pass1"
        manifest.pop("master1_sha256", None)
    else:
        manifest["status"] = "awaiting_pass2"
    save_json(path, manifest)
    print(f"Submit the revised fragment as {ai}; then: python -m flowers_upscale resume '{out}'")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m flowers_upscale")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="fully decode a BMP, PNG, or JPEG")
    inspect.add_argument("path", type=Path)
    run_parser = sub.add_parser("run", help="prepare a two-pass file-exchange run")
    run_parser.add_argument("path", type=Path)
    run_parser.add_argument("--passes", type=int, default=2)
    run_parser.add_argument("--long-edge", type=int, default=8192)
    run_parser.add_argument("--out", required=True, type=Path)
    run_parser.add_argument("--kind", choices=["flowers", "portrait", "general"], default="flowers")
    resume_parser = sub.add_parser("resume", help="verify and continue a run")
    resume_parser.add_argument("out", type=Path)
    resume_parser.add_argument("--roi-json", type=Path)
    retry_parser = sub.add_parser("retry", help="retry one defective fragment at most twice")
    retry_parser.add_argument("out", type=Path)
    retry_parser.add_argument("--pass", dest="pass_number", type=int, choices=[1, 2], required=True)
    retry_parser.add_argument("--index", type=int, required=True)
    restoration_parser = sub.add_parser("restore-ai", help="validate and apply an AI restoration candidate")
    restoration_parser.add_argument("source", type=Path)
    restoration_parser.add_argument("candidate", type=Path)
    restoration_parser.add_argument("--out", required=True, type=Path)
    restoration_parser.add_argument("--long-edge", type=int, default=8192)
    restoration_parser.add_argument("--allow-box", nargs=4, type=int, action="append", required=True,
                                    metavar=("X0", "Y0", "X1", "Y1"))
    restoration_parser.add_argument("--protect-box", nargs=4, type=int, action="append",
                                    metavar=("X0", "Y0", "X1", "Y1"))
    restoration_parser.add_argument("--protect-mask", type=Path,
                                    help="grayscale mask in original pixels; nonzero pixels stay original")
    restoration_parser.add_argument("--prompt-file", type=Path)
    restoration_parser.add_argument("--editor", default="external file")
    restoration_parser.add_argument("--strength", type=float, default=.7)
    restoration_parser.add_argument("--tone-match", action="store_true",
                                    help="match source tones to AI candidate while preserving source geometry")
    restoration_parser.add_argument("--feather-px", type=int)
    restoration_parser.add_argument("--defects-json", type=Path,
                                    help="apply AI pixels only to marked circles and lines")
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            image, fmt, mode = read_image(args.path)
            print(f"format={fmt} width={image.width} height={image.height} mode={mode}")
        elif args.command == "run":
            run(args.path, args.out, args.passes, args.long_edge, args.kind)
        elif args.command == "retry":
            retry(args.out, args.pass_number, args.index)
        elif args.command == "restore-ai":
            report = restore_ai(args.source, args.candidate, args.out, args.allow_box,
                                args.long_edge, args.prompt_file, args.editor, args.strength,
                                args.defects_json, args.protect_box, args.tone_match,
                                args.feather_px, args.protect_mask)
            print(f"Verified AI restoration alternative: {report['output']} ({report['output_size'][0]}x{report['output_size'][1]})")
        else:
            resume(args.out, args.roi_json)
        return 0
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
