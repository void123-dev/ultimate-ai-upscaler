import json
import shutil

import cv2
import numpy as np
from PIL import Image

from flowers_upscale.cli import main
from flowers_upscale.core import grid_boxes, read_image, register
from flowers_upscale.restoration import restore_ai


def synthetic(path, size=(96, 12)):
    pixels = np.zeros((size[1], size[0], 3), np.uint8)
    for y in range(size[1]):
        for x in range(size[0]):
            pixels[y, x] = ((x * 31 + y * 17) % 256, (x * 7 + y * 53) % 256, (x * 13 + y * 29) % 256)
    Image.fromarray(pixels).save(path, "BMP")


def test_inspect_and_grid(tmp_path, capsys):
    bmp = tmp_path / "synthetic photo.bmp"
    synthetic(bmp)
    assert main(["inspect", str(bmp)]) == 0
    assert "format=BMP width=96 height=12 mode=RGB" in capsys.readouterr().out
    boxes = grid_boxes(96, 12)
    assert len(boxes) == 9
    assert boxes[0][2] > 32 and boxes[0][3] > 4
    assert boxes[4][0] < 32 and boxes[4][2] > 64


def test_similarity_known_shift_and_rejection():
    rng = np.random.default_rng(7)
    ref = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    # Add repeatable high-contrast structure for ORB.
    for y in range(20, 245, 30):
        for x in range(20, 245, 30):
            cv2.circle(ref, (x, y), 6, (255, 255, 255), 2)
    shifted = cv2.warpAffine(ref, np.float32([[1, 0, 4], [0, 1, -3]]), (256, 256))
    aligned, info = register(ref, shifted)
    assert aligned is not None, info
    assert info["method"] == "ORB similarity"
    assert abs(info["matrix"][0][2] + 4) < 1.5
    rejected, reason = register(ref, np.full_like(ref, 127))
    assert rejected is None
    assert reason["reason"]


def test_file_exchange_resume_and_export(tmp_path):
    bmp = tmp_path / "synthetic photo.bmp"
    out = tmp_path / "run"
    synthetic(bmp)
    assert main(["run", str(bmp), "--passes", "2", "--long-edge", "8192", "--out", str(out)]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert len(manifest["passes"]["1"]["steps"]) == 9
    assert main(["resume", str(out)]) == 0


    for target in sorted((out / "pass1/targets").glob("*.png")):
        shutil.copyfile(target, out / "pass1/ai" / target.name)
    # An unmatchable edit must preserve the earlier master pixels.
    Image.new("RGB", Image.open(out / "pass1/targets/p1_00.png").size, (127, 127, 127)).save(
        out / "pass1/ai/p1_00.png"
    )
    assert main(["resume", str(out)]) == 0
    first_report = json.loads((out / "report-pass1.json").read_text())
    assert first_report["steps"][0]["state"] == "preserved_previous"
    box = first_report["steps"][0]["box"]
    assert np.array_equal(
        np.asarray(Image.open(bmp).convert("RGB").crop(tuple(box))),
        np.asarray(Image.open(out / "intermediate/pass1-assembled.png").crop(tuple(box))),
    )
    assert Image.open(out / "master-pass1.png").size == (8192, 1024)
    roi = tmp_path / "roi.json"
    roi.write_text(json.dumps({"rois": [[0, 0, 2048, 512], [2048, 0, 4096, 512],
                                        [4096, 512, 6144, 1024], [6144, 512, 8192, 1024]]}))
    assert main(["resume", str(out), "--roi-json", str(roi)]) == 0
    for target in sorted((out / "pass2/targets").glob("*.png")):
        shutil.copyfile(target, out / "pass2/ai" / target.name)
    assert main(["resume", str(out)]) == 0
    final, fmt, _ = read_image(out / "final.png")
    assert fmt == "PNG" and final.size == (8192, 1024)
    report = json.loads((out / "report.json").read_text())
    assert report["ai_provenance"] == "unverified"
    assert report["final_png_bytes"] > 0
    assert len(report["passes"]["1"]["steps"]) == 9
    assert main(["resume", str(out)]) == 0


def test_restore_ai_preserves_outside_allowed_box(tmp_path):
    rng = np.random.default_rng(19)
    original = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    for y in range(20, 245, 30):
        for x in range(20, 245, 30):
            cv2.circle(original, (x, y), 5, (255, 255, 255), 2)
    candidate = original.copy()
    candidate[110:125, 110:125] = 90
    source, ai, output = (tmp_path / name for name in ("source.bmp", "candidate.png", "restored.png"))
    Image.fromarray(original).save(source)
    Image.fromarray(candidate).save(ai)
    report = restore_ai(source, ai, output, [[95, 95, 140, 140]], long_edge=256)
    result = np.asarray(Image.open(output).convert("RGB"))
    assert report["actual_ai_size"] == [256, 256]
    assert report["output_size"] == [256, 256]
    assert np.array_equal(result[:90], original[:90])
    assert np.array_equal(result[:, :90], original[:, :90])
    assert not np.array_equal(result[110:125, 110:125], original[110:125, 110:125])
    marks = tmp_path / "marks.json"
    marks.write_text(json.dumps({"circles": [[116, 116, 3]], "lines": []}))
    spot_output = tmp_path / "spots.png"
    spot_report = restore_ai(source, ai, spot_output, [[95, 95, 140, 140]],
                             long_edge=256, defects_json=marks, strength=1)
    spot_result = np.asarray(Image.open(spot_output).convert("RGB"))
    assert spot_report["defect_marks"] == 1
    assert np.array_equal(spot_result[110, 110], original[110, 110])
    assert not np.array_equal(spot_result[116, 116], original[116, 116])
    protect = tmp_path / "protect.png"
    protected_pixels = np.zeros((256, 256), np.uint8)
    protected_pixels[112:120, 112:120] = 255
    Image.fromarray(protected_pixels).save(protect)
    protected_output = tmp_path / "protected.png"
    restore_ai(source, ai, protected_output, [[95, 95, 140, 140]],
               long_edge=256, protect_mask=protect, strength=1)
    protected_result = np.asarray(Image.open(protected_output).convert("RGB"))
    assert np.array_equal(protected_result[116, 116], original[116, 116])
