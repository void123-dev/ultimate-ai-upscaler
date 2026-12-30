"""Command line interface for the explicit file-exchange workflow."""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .core import (blend, color_match, digest, grid_boxes, read_image, register,
                   registration_mask, resize_long_edge, save_json)
from .restoration import restore_ai
from .colorization import ENGINES, MODEL_PATH, download_model
from .profiles import (ERAS, LOCAL, PROFILES, context_box, editor_prompt, finish_profile, prepare_profile,
                       prepare_targets, profile_pixels, working_size)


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
                 original: Path, kind: str, plan: dict | None = None) -> list[dict]:
    folder = out / f"pass{pass_num}"
    (folder / "targets").mkdir(parents=True, exist_ok=True)
    (folder / "ai").mkdir(exist_ok=True)
    (folder / "accepted").mkdir(exist_ok=True)
    records = []
    for index, box in enumerate(boxes):
        name = f"p{pass_num}_{index:02d}.png"
        target = folder / "targets" / name
        context = context_box(box, base.size) if plan else box
        base.crop(tuple(context)).save(target, "PNG")
        request = folder / "targets" / f"p{pass_num}_{index:02d}.txt"
        instructions = prompt(kind)
        if plan:
            params = plan["parameters"]
            role = params["regions"][index][0]
            instructions = editor_prompt(kind, role, params["era"], bool(plan["references"]))
            if context != box:
                limits = [v - context[i % 2] for i, v in enumerate(box)]
                instructions += (f" Change only image-2 pixels inside {limits} "
                                 "(left, top, right exclusive, bottom exclusive). Keep all surrounding context.")
        request.write_text(instructions + "\n", encoding="utf-8")
        records.append({"id": f"p{pass_num}_{index:02d}", "box": box,
                        "reference_image_1": str(original), "target_image_2": str(target),
                        "target_sha256": digest(target), "prompt_file": str(request),
                        "prompt": instructions, "expected_ai": str(folder / "ai" / name),
                        "state": "pending", "attempts": 0})
        if plan:
            records[-1]["role"] = role
            records[-1]["context_box"] = context
    return records


def validated_roi(path: Path, size: tuple[int, int]) -> list[list[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    areas = data.get("rois") if isinstance(data, dict) else None
    if not isinstance(areas, list) or not 4 <= len(areas) <= 8:
        raise ValueError("ROI JSON must contain 4–8 boxes under 'rois'")
    result = []
    for box in areas:
        if not isinstance(box, list) or len(box) != 4 or not all(type(v) is int for v in box):
            raise ValueError("each ROI must be [x0, y0, x1, y1] with integer pixels")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
            raise ValueError(f"ROI {box} lies outside master {size}")
        result.append(box)
    return result


def save_manifest(path: Path, manifest: dict) -> None:
    """Detect accidental edits to run parameters, coordinates and saved state."""
    manifest.pop("state_sha256", None)
    manifest["state_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    save_json(path, manifest)


def verify(manifest: dict, out: Path) -> Path:
    if not isinstance(manifest, dict):
        raise ValueError("expected a run manifest")
    if manifest["schema"] == 2 or "state_sha256" in manifest:
        state = manifest.copy()
        checksum = state.pop("state_sha256", None)
        if checksum != hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest():
            raise ValueError("manifest changed since the last checkpoint")
    elif manifest["schema"] != 1:
        raise ValueError("unsupported manifest schema")
    # Run-owned outputs may be recreated after interruption. Never follow an
    # alias to another file when writing a master, target, preview or report.
    for path in out.rglob("*"):
        if path.is_symlink() or (path.is_file() and path.stat().st_nlink > 1):
            raise ValueError(f"linked file or directory inside run: {path}")
    source = Path(manifest["source"])
    if not source.is_file() or digest(source) != manifest["source_sha256"]:
        raise ValueError("original file missing or SHA-256 differs from manifest")
    first_input = source
    if manifest["mode"] == "restoration":
        if manifest["directory"] != str(out):
            raise ValueError("restoration belongs to another directory")
        for name, checksum in manifest["files"].items():
            if Path(name).name != name or digest(out / name) != checksum:
                raise ValueError(f"changed restoration input: {name}")
        for reference in manifest["references"]:
            if digest(Path(reference["path"])) != reference["sha256"]:
                raise ValueError("portrait reference changed")
        if manifest["references"]:
            first_input = out / "references.png"
    for number, pass_data in manifest["passes"].items():
        folder = out / f"pass{number}"
        for index, item in enumerate(pass_data["steps"]):
            name = f"p{number}_{index:02d}"
            if item["id"] != name or item["reference_image_1"] != str(first_input):
                raise ValueError("fragment belongs to another run")
            for key, expected in (("target_image_2", folder / "targets" / f"{name}.png"),
                                  ("prompt_file", folder / "targets" / f"{name}.txt"),
                                  ("expected_ai", folder / "ai" / f"{name}.png"),
                                  ("accepted_file", folder / "accepted" / f"{name}.png")):
                if key == "accepted_file" and item["state"] != "accepted":
                    continue
                if Path(item[key]) != expected:
                    raise ValueError(f"unexpected run path: {expected}")
            if Path(item["prompt_file"]).read_text(encoding="utf-8").rstrip() != item["prompt"].rstrip():
                raise ValueError(f"prepared prompt changed: {name}")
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
    if manifest["status"] == "complete":
        final = out / "final.png"
        if not final.is_file() or final.stat().st_size != manifest["final_png_bytes"] or (
                "final_sha256" in manifest and digest(final) != manifest["final_sha256"]):
            raise ValueError("final PNG missing or changed")
    return source


def run(path: Path, out: Path, passes: int, long_edge: int, kind: str,
        strategy: str = "auto") -> None:
    if passes != 2 or long_edge < 1:
        raise ValueError("this workflow requires --passes 2 and positive --long-edge")
    source = path.resolve(strict=True)
    image, fmt, mode = read_image(source)
    out = out.resolve()
    if out == source or source.is_relative_to(out):
        raise ValueError("output directory must not contain the original")
    manifest_file = out / "manifest.json"
    params = {"passes": passes, "long_edge": long_edge, "kind": kind}
    if manifest_file.exists():
        old = json.loads(manifest_file.read_text(encoding="utf-8"))
        if "strategy" in old["parameters"] or strategy == "whole":
            params["strategy"] = strategy
        if (old["source"] != str(source) or old["source_sha256"] != digest(source)
                or old["parameters"] != params):
            raise ValueError("existing output has another original or parameters")
        verify(old, out)
        print(f"Existing run is verified. Continue: python -m flowers_upscale resume {shlex.quote(str(out))}")
        return
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    whole = strategy == "whole" or (strategy == "auto" and min(image.size) < 384)
    working = image.resize(working_size(image.size), Image.Resampling.LANCZOS) if whole else image
    boxes = [[0, 0, *working.size]] if whole else grid_boxes(*image.size)
    records = step_records(working, out, 1, boxes, source, kind)
    preview(working, out / "preview-original.png", boxes)
    manifest = {"schema": 2, "mode": "file-exchange", "ai_processed": False,
                "source": str(source), "source_sha256": digest(source),
                "source_format": fmt, "source_mode": mode, "source_size": list(image.size),
                "parameters": {**params, "strategy": strategy}, "working_size": list(working.size),
                "strategy_used": "whole" if whole else "grid",
                "status": "awaiting_pass1", "passes": {"1": {"steps": records}}}
    save_manifest(manifest_file, manifest)
    print(f"Prepared {len(records)} target(s) in {out / 'pass1/targets'}")
    print(f"Put edits in {out / 'pass1/ai'}: " + ", ".join(s["id"] + ".png" for s in records))
    print(f"Continue: python -m flowers_upscale resume {shlex.quote(str(out))}")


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
        item["ai_sha256"] = digest(ai_file)
        try:
            ai_image, fmt, _ = read_image(ai_file)
            item["actual_ai_size"] = list(ai_image.size)
            item["actual_ai_format"] = fmt
            context = item.get("context_box", box)
            ref = np.asarray(base.crop(tuple(context)).convert("RGB"))
            if "role" in item and ai_image.size != ref.shape[1::-1]:
                ratio = ai_image.width * ref.shape[0] / (ai_image.height * ref.shape[1])
                if abs(ratio - 1) > .01:
                    raise ValueError("restoration changed the aspect ratio")
                ai_image = ai_image.resize(ref.shape[1::-1], Image.Resampling.LANCZOS)
            aligned, info = register(ref, np.asarray(ai_image), fallback="role" in item)
            item["registration"] = info
            if aligned is None:
                item["state"] = "preserved_previous"
                item["reason"] = info["reason"]
                continue
            valid = registration_mask(ref.shape[:2], info) if "matrix" in info else None
            if context != box:
                x, y, r, b = [v - context[i % 2] for i, v in enumerate(box)]
                ref, aligned = ref[y:b, x:r], aligned[y:b, x:r]
                if valid is not None:
                    valid = valid[y:b, x:r]
            if "role" in item:
                adjusted = profile_pixels(ref, aligned, manifest["parameters"]["profile"], item["role"], info)
            else:
                adjusted = color_match(ref, aligned)
            if valid is not None:
                adjusted[~valid] = ref[~valid]
                info["uncovered_pixels"] = int((~valid).sum())
            accepted_image = Image.fromarray(adjusted)
            accepted_path = out / f"pass{number}" / "accepted" / (item["id"] + ".png")
            accepted_image.save(accepted_path, "PNG")
            item["accepted_file"] = str(accepted_path)
            item["accepted_sha256"] = digest(accepted_path)
            item["state"] = "accepted"
            accepted.append((box, accepted_image))
        except ValueError as exc:
            item["state"] = "preserved_previous"
            item["reason"] = str(exc)
        finally:
            if item["state"] != "pending":
                save_manifest(out / "manifest.json", manifest)
    preserved = [s["box"] for s in steps if s["state"] == "preserved_previous"]
    result = blend(base, accepted, preserved)
    if manifest["mode"] == "restoration":
        return result
    master = out / f"master-pass{number}.png"
    if number == 2:
        result.save(master, "PNG")
        preview(result, out / "preview-pass2.png")
    report = {"pass": number, "master": str(master), "size": list(result.size),
              "preserved_previous_boxes": preserved,
              "steps": [{k: s.get(k) for k in ("id", "box", "state", "actual_ai_size", "reason", "registration")}
                        for s in steps]}
    save_json(out / f"report-pass{number}.json", report)
    return result


def start_restoration(args: argparse.Namespace) -> None:
    out = args.out.resolve()
    source = args.path.resolve(strict=True)
    regions = [(role, box) for role in ("face", "clothing", "background", "damage")
               for box in getattr(args, role + "_box")]
    plan = prepare_profile(source, out, args.profile, args.long_edge,
                           regions=regions, references=[p.resolve(strict=True) for p in args.reference],
                           era=args.era, protect_boxes=args.protect_box, protect_mask=args.protect_mask,
                           auto_crop=args.auto_crop, quad=args.crop_quad,
                           engine=args.engine, model=args.model)
    if args.auto_crop and not plan["parameters"]["crop_quad"]:
        print("No confident paper border found. Kept the entire image.")
    if plan["parameters"]["crop_quad"]:
        print(f"Check the proposed crop in {out / 'crop-preview.png'}")
    if plan["status"] == "awaiting_color_review":
        print(f"Review {out / 'color-preview.png'} before export ({args.engine}).")
    elif args.profile in LOCAL:
        print(f"Review {out / 'review.png'} ({plan['marked_pixels']} marked pixels). "
              "Use --repair-mask PATH on resume to replace the proposed mask.")
    else:
        target, boxes = prepare_targets(plan)
        first = out / "references.png" if args.reference else source
        steps = step_records(target, out, 1, boxes, first, args.profile, plan)
        plan["passes"]["1"] = {"steps": steps}
        preview(target, out / "regions.png", boxes)
        print(f"External editor: send {first} first, then each target and its prompt.")
        for item in steps:
            print(f"{item['role']}: {item['target_image_2']} -> {item['expected_ai']}")
    save_manifest(out / "manifest.json", plan)
    print(f"Continue: python -m flowers_upscale resume {shlex.quote(str(out))}")


def resume(out: Path, roi_json: Path | None = None, repair_mask: Path | None = None) -> None:
    out = out.resolve(strict=True)
    manifest_file = out / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    source = verify(manifest, out)
    if repair_mask is not None and manifest["status"] != "awaiting_review":
        raise ValueError("--repair-mask is only for pending local restorations")
    if manifest["mode"] == "restoration":
        if roi_json is not None:
            raise ValueError("--roi-json is only for two-pass runs")
        if manifest["status"] == "complete":
            print(f"Already complete: {out / 'final.png'}")
            return
        edited = None
        if manifest["status"] == "awaiting_edits":
            base, _ = prepare_targets(manifest)
            edited = process_pass(manifest, out, 1, base)
            if edited is None:
                return
            for step in manifest["passes"]["1"]["steps"]:
                if step["state"] == "preserved_previous":
                    print(f"Kept previous pixels for {step['id']}: {step['reason']}")
        elif manifest["status"] not in ("awaiting_review", "awaiting_color_review"):
            raise ValueError("unknown restoration state")
        finish_profile(manifest, out, edited, repair_mask)
        report = {k: v for k, v in manifest.items() if k != "state_sha256"}
        report["final_png"] = str(out / "final.png")
        save_json(out / "report.json", report)
        save_manifest(manifest_file, manifest)
        print(f"Verified {out / 'final.png'} ({manifest['final_size']})")
        return
    if manifest["status"] == "awaiting_pass1":
        original, _, _ = read_image(source)
        whole = manifest.get("strategy_used") == "whole"
        image = original.resize(tuple(manifest["working_size"]), Image.Resampling.LANCZOS) if whole else original
        first = process_pass(manifest, out, 1, image)
        if first is None:
            return
        if whole:
            step = manifest["passes"]["1"]["steps"][0]
            if step["state"] != "accepted" or step["registration"]["method"] == "identical":
                first = original
        (out / "intermediate").mkdir(exist_ok=True)
        first.save(out / "intermediate" / "pass1-assembled.png", "PNG")
        master = resize_long_edge(first, manifest["parameters"]["long_edge"])
        master.save(out / "master-pass1.png", "PNG")
        first_report_path = out / "report-pass1.json"
        first_report = json.loads(first_report_path.read_text(encoding="utf-8"))
        first_report["size"] = list(master.size)
        first_report["assembled_size"] = list(first.size)
        first_report["strategy"] = manifest.get("strategy_used", "grid")
        first_report["working_size"] = list(image.size)
        save_json(first_report_path, first_report)
        manifest["master1_sha256"] = digest(out / "master-pass1.png")
        preview(master, out / "preview-pass1.png")
        manifest["status"] = "awaiting_roi"
        save_manifest(manifest_file, manifest)
        print(f"Pass 1 complete: {out / 'master-pass1.png'}")
    if manifest["status"] == "awaiting_roi":
        if roi_json is None:
            print(f"Mark 4–8 areas on {out / 'master-pass1.png'} (preview: {out / 'preview-pass1.png'}).")
            print("ROI JSON: {\"rois\": [[x0,y0,x1,y1], ...]} in master pixels")
            print(f"Continue: python -m flowers_upscale resume {shlex.quote(str(out))} --roi-json '/path/to/roi.json'")
            return
        master, _, _ = read_image(out / "master-pass1.png")
        boxes = validated_roi(roi_json, master.size)
        manifest["roi_sha256"] = digest(roi_json)
        manifest["roi_boxes"] = boxes
        manifest["passes"]["2"] = {"steps": step_records(master, out, 2, boxes, source,
                                                          manifest["parameters"]["kind"])}
        preview(master, out / "preview-roi.png", boxes)
        manifest["status"] = "awaiting_pass2"
        save_manifest(manifest_file, manifest)
        print(f"Put edited fragments in {out / 'pass2/ai'} as p2_00.png through p2_{len(boxes)-1:02d}.png")
        print(f"Continue: python -m flowers_upscale resume {shlex.quote(str(out))}")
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
        with Image.open(final_path) as reopened:
            reopened.load()
            if reopened.format != "PNG" or reopened.size != second.size:
                raise ValueError("exported PNG format or dimensions differ")
        manifest["final_size"] = list(reopened.size)
        manifest["final_png_bytes"] = final_path.stat().st_size
        manifest["final_sha256"] = digest(final_path)
        # File exchange does not attest that submitted images came from an AI editor.
        manifest["status"] = "complete"
        save_json(out / "report.json", {"mode": "file-exchange", "ai_provenance": "unverified",
                  "final_png": str(final_path), "final_size": manifest["final_size"],
                  "final_sha256": manifest["final_sha256"],
                  "final_png_bytes": manifest["final_png_bytes"],
                  "passes": {n: json.loads((out / f"report-pass{n}.json").read_text()) for n in (1, 2)}})
        save_manifest(manifest_file, manifest)
        print(f"Verified lossless PNG: {final_path} ({reopened.width}x{reopened.height})")
    elif manifest["status"] == "complete":
        print(f"Already complete: {out / 'final.png'}")


def retry(out: Path, pass_number: int, index: int) -> None:
    """Reopen one defective fragment for up to two additional submissions."""
    out = out.resolve(strict=True)
    path = out / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    verify(manifest, out)
    if str(pass_number) not in manifest["passes"]:
        raise ValueError(f"pass {pass_number} has not been prepared")
    restoration = manifest["mode"] == "restoration"
    if not restoration and pass_number == 1 and manifest["status"] not in {"awaiting_pass1", "awaiting_roi"}:
        raise ValueError("pass 1 cannot be retried after ROI selection; start a new run")
    steps = manifest["passes"][str(pass_number)]["steps"]
    if not 0 <= index < len(steps):
        raise ValueError(f"index must be between 0 and {len(steps)-1}")
    step = steps[index]
    if step["state"] == "pending":
        raise ValueError("fragment is already pending, submit it and resume first")
    if step["attempts"] >= 2:
        raise ValueError("maximum of two targeted retries reached")
    step["attempts"] += 1
    ai = Path(step["expected_ai"])
    archive = out / f"pass{pass_number}" / "attempts"
    archive.mkdir(exist_ok=True)
    prefix = f"{step['id']}_attempt{step['attempts']}"
    if ai.exists():
        ai.replace(archive / f"{prefix}.png")
    if step["state"] == "accepted":
        Path(step["accepted_file"]).replace(archive / f"{prefix}_accepted.png")
    stale = (["master-pass1.png", "preview-pass1.png", "report-pass1.json", "intermediate/pass1-assembled.png"]
             if pass_number == 1 else
             ["master-pass2.png", "preview-pass2.png", "report-pass2.json", "final.png", "report.json"])
    if restoration:
        stale = ["preview.png", "final.png", "report.json"]
    for name in stale:
        old = out / name
        if old.exists():
            old.replace(archive / f"{prefix}_{old.name}")
    step["state"] = "pending"
    for key in ("reason", "registration", "actual_ai_size", "actual_ai_format", "ai_sha256",
                "accepted_file", "accepted_sha256"):
        step.pop(key, None)
    if restoration:
        manifest["status"] = "awaiting_edits"
        for key in ("final_sha256", "final_size", "final_png_bytes", "ai_provenance"):
            manifest.pop(key, None)
    elif pass_number == 1:
        manifest["status"] = "awaiting_pass1"
        manifest.pop("master1_sha256", None)
    else:
        manifest["status"] = "awaiting_pass2"
        for key in ("final_sha256", "final_size", "final_png_bytes"):
            manifest.pop(key, None)
    save_manifest(path, manifest)
    print(f"Submit the revised fragment as {ai}; then: python -m flowers_upscale resume {shlex.quote(str(out))}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ultimate AI upscaler — offline restoration and file exchange")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="fully decode a BMP, PNG, or JPEG")
    inspect.add_argument("path", type=Path)
    run_parser = sub.add_parser("run", help="prepare a two-pass file-exchange run")
    run_parser.add_argument("path", type=Path)
    run_parser.add_argument("--passes", type=int, default=2)
    run_parser.add_argument("--long-edge", type=int, default=8192)
    run_parser.add_argument("--out", required=True, type=Path)
    run_parser.add_argument("--kind", choices=["flowers", "portrait", "general"], default="flowers")
    run_parser.add_argument("--strategy", choices=["auto", "grid", "whole"], default="auto",
                            help="auto keeps scans with a short edge under 384 px in one piece")
    resume_parser = sub.add_parser("resume", help="verify and continue a run")
    resume_parser.add_argument("out", type=Path)
    resume_parser.add_argument("--roi-json", type=Path)
    resume_parser.add_argument("--repair-mask", type=Path, help="override local detections with a source-sized mask")
    fetch = sub.add_parser("download-model", help="download and verify DDColor weights once (935 MiB)")
    fetch.add_argument("--model", type=Path, default=MODEL_PATH, help="path to the ONNX file")
    restore = sub.add_parser("restore", help="prepare local cleanup, colorization or external restoration")
    restore.add_argument("path", type=Path)
    restore.add_argument("--out", required=True, type=Path)
    restore.add_argument("--profile", choices=PROFILES, default="archival")
    restore.add_argument("--long-edge", type=int, default=8192)
    restore.add_argument("--reference", type=Path, action="append", default=[],
                         help="portrait of the same person, repeat up to four times")
    restore.add_argument("--era", choices=ERAS, help="palette for vintage")
    restore.add_argument("--engine", choices=ENGINES, help="colorize/vintage backend (default: external)")
    restore.add_argument("--model", type=Path, help="local DDColor weights (default: models/ddcolor.onnx)")
    restore.add_argument("--protect-mask", type=Path, help="nonzero source pixels stay protected")
    for role in ("face", "clothing", "background", "damage", "protect"):
        restore.add_argument(f"--{role}-box", type=int, nargs=4, action="append", default=[],
                             metavar=("X0", "Y0", "X1", "Y1"), help="oriented source pixels")
    crop = restore.add_mutually_exclusive_group()
    crop.add_argument("--auto-crop", action="store_true", help="detect an intact light paper border")
    crop.add_argument("--crop-quad", type=int, nargs=8, help="corner pixel pairs in TL TR BR BL order")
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
                                    help="match tones inside the selection, leaving protected pixels intact")
    restoration_parser.add_argument("--feather-px", type=int)
    restoration_parser.add_argument("--defects-json", type=Path,
                                    help="apply AI pixels only to marked circles and lines")
    args = parser.parse_args(argv)
    try:
        if args.command == "download-model":
            download_model(args.model)
            print(f"Verified DDColor: {args.model.resolve()}")
        elif args.command == "inspect":
            image, fmt, mode = read_image(args.path)
            print(f"format={fmt} width={image.width} height={image.height} mode={mode}")
        elif args.command == "run":
            run(args.path, args.out, args.passes, args.long_edge, args.kind, args.strategy)
        elif args.command == "restore":
            start_restoration(args)
        elif args.command == "retry":
            retry(args.out, args.pass_number, args.index)
        elif args.command == "restore-ai":
            report = restore_ai(args.source, args.candidate, args.out, args.allow_box,
                                args.long_edge, args.prompt_file, args.editor, args.strength,
                                args.defects_json, args.protect_box, args.tone_match,
                                args.feather_px, args.protect_mask)
            print(f"Verified AI restoration alternative: {report['output']} ({report['output_size'][0]}x{report['output_size'][1]})")
        else:
            resume(args.out, args.roi_json, args.repair_mask)
        return 0
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
