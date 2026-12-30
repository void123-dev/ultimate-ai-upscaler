import json
import shutil

import cv2
import numpy as np
import pytest
from PIL import Image

from flowers_upscale.cli import main
from flowers_upscale.core import blend, color_match, grid_boxes, read_image, register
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
    assert np.array_equal(aligned[:, -2:], ref[:, -2:])
    rejected, reason = register(ref, np.full_like(ref, 127))
    assert rejected is None
    assert reason["reason"]


def test_file_exchange_resume_and_export(tmp_path):
    bmp = tmp_path / "synthetic photo.bmp"
    out = tmp_path / "run"
    synthetic(bmp)
    assert main(["run", str(bmp), "--passes", "2", "--strategy", "grid",
                 "--long-edge", "8192", "--out", str(out)]) == 0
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
    with (out / "final.png").open("r+b") as stream:
        stream.write(b"broken")
    assert main(["resume", str(out)]) == 2


def test_isolated_feather_overlap_and_rounding():
    base = Image.new("RGB", (200, 200), (0, 0, 0))
    patch = Image.new("RGB", (100, 100), (240, 240, 240))
    first = ([40, 65, 140, 165], patch)
    second = ([60, 65, 160, 165], Image.new("RGB", (100, 100), (80, 80, 80)))
    mixed = np.asarray(blend(base, [first, second]))
    assert np.all(np.diff(mixed[128, 40:52, 0].astype(int)) > 0)
    assert np.all(mixed[127:130, 95] == 160)
    assert np.all(mixed[:, :40] == 0)
    flat = np.full((100, 100, 3), 235, np.uint8)
    assert np.array_equal(color_match(flat, flat), flat)
    assert np.all(color_match(flat, flat - 5) == flat)


def test_localized_matches_and_tiny_edit_are_rejected():
    ref = np.zeros((512, 512, 3), np.uint8)
    ref[80:120, 90:130] = np.random.default_rng(12).integers(0, 255, (40, 40, 3))
    edited = ref.copy()
    edited[300:, :] = 200
    assert register(ref, edited)[0] is None
    assert register(ref[:1], edited[-1:])[0] is None


def test_manifest_and_retry_guards(tmp_path):
    source, out = tmp_path / "source.bmp", tmp_path / "run"
    synthetic(source)
    assert main(["run", str(source), "--long-edge", "96", "--out", str(out)]) == 0
    path = out / "manifest.json"
    original = path.read_bytes()
    manifest = json.loads(original)
    manifest["parameters"]["long_edge"] = 1234
    path.write_text(json.dumps(manifest))
    resume = ["resume", str(out)]
    assert main(resume) == 2
    path.write_bytes(original)
    prompt = out / "pass1/targets/p1_00.txt"
    text = prompt.read_text()
    prompt.write_text("unrelated")
    assert main(resume) == 2
    prompt.write_text(text)
    retry = ["retry", str(out), "--pass", "1", "--index", "0"]
    assert main(retry) == 2
    for target in (out / "pass1/targets").glob("*.png"):
        shutil.copyfile(target, out / "pass1/ai" / target.name)
    assert main(resume) == 0
    for _ in range(2):
        assert main(retry) == 0
        assert not (out / "pass1/accepted/p1_00.png").exists()
        shutil.copyfile(out / "pass1/targets/p1_00.png", out / "pass1/ai/p1_00.png")
        assert main(resume) == 0
    assert main(retry) == 2


def test_restore_sidecar_cannot_overwrite_source(tmp_path):
    source = tmp_path / "photo-preview.png"
    Image.new("RGB", (96, 96), "white").save(source)
    before = source.read_bytes()
    with pytest.raises(ValueError, match="new file"):
        restore_ai(source, source, tmp_path / "photo.png", [[0, 0, 96, 96]], 96)
    assert source.read_bytes() == before
    assert not (tmp_path / "photo.png").exists()


def test_tone_match_and_resampling_respect_protected_pixels(tmp_path):
    source, ai, output = (tmp_path / name for name in ("source.png", "edit.png", "out.png"))
    pixels = np.random.default_rng(10).integers(20, 220, (256, 256, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    image.save(source)
    large = image.resize((512, 512), Image.Resampling.LANCZOS)
    Image.fromarray(np.minimum(np.asarray(large, dtype=int) + 12, 255).astype(np.uint8)).save(ai)
    restore_ai(source, ai, output, [[30, 30, 220, 220]], long_edge=768,
               protect_boxes=[[100, 100, 115, 115]], tone_match=True, feather_px=1)
    result = np.asarray(Image.open(output))
    baseline = np.asarray(image.resize((768, 768), Image.Resampling.LANCZOS))
    assert np.array_equal(result[:90], baseline[:90])
    assert np.array_equal(result[300:345, 300:345], baseline[300:345, 300:345])
    assert result[150:255, 150:255].mean() > baseline[150:255, 150:255].mean() + 5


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
