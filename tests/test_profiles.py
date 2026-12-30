import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from flowers_upscale.cleanup import detect_defects, paper_quad, rectify
from flowers_upscale.cli import main
from flowers_upscale.core import register
from flowers_upscale.profiles import profile_pixels


def load_plan(out):
    return json.loads((out / "manifest.json").read_text())


def textured_source(tmp_path, size=360):
    source = tmp_path / "photo scan.png"
    gray = np.random.default_rng(44).integers(30, 220, (size, size), np.uint8)
    Image.fromarray(gray).save(source)
    return source


def test_soft_scan_sift_fallback_maps_shift_to_full_resolution():
    rng = np.random.default_rng(2)
    pixels = np.full((430, 600, 3), 120, np.uint8)
    for x, y in rng.integers(10, [590, 420], (190, 2)):
        cv2.circle(pixels, (x, y), int(rng.integers(3, 10)), (145, 145, 145), -1)
    blurred = cv2.GaussianBlur(pixels, (11, 11), 2)
    source = np.array(Image.fromarray(blurred).resize((1200, 860)))
    shifted = cv2.warpAffine(source, np.float32([[1, 0, 8], [0, 1, -10]]),
                             (1200, 860), borderMode=cv2.BORDER_REPLICATE)
    aligned, info = register(source, shifted, fallback=True)
    assert aligned is not None, info
    assert info["method"] == "SIFT similarity"
    assert np.allclose(np.array(info["matrix"])[:, 2], [-8, 10], atol=.5)
    assert register(source, np.full_like(source, 120), fallback=True)[0] is None


def test_damage_box_uses_context_but_only_inserts_requested_pixels(tmp_path):
    source = textured_source(tmp_path, 800)
    out = tmp_path / "detail"
    assert main(["restore", str(source), "--profile", "reconstruct", "--out", str(out),
                 "--damage-box", "100", "100", "130", "130", "--long-edge", "800"]) == 0
    step = load_plan(out)["passes"]["1"]["steps"][0]
    target = np.array(Image.open(step["target_image_2"]))
    assert target.shape[:2] == (256, 256)
    target[85:145, 85:145] = 60
    Image.fromarray(target).save(step["expected_ai"])
    assert main(["resume", str(out)]) == 0
    original = np.array(Image.open(source))
    output = np.asarray(Image.open(out / "final.png").convert("L"))
    assert output[110:120, 110:120].mean() < 80
    assert np.array_equal(original[90:100], output[90:100])


def test_detection_separates_faint_scratches_from_print_edges():
    pixels = np.full((225, 300, 3), 245, np.uint8)
    pixels[10:-10, 10:-10] = 128
    pixels[70, 80] = 245
    pixels[95, 105] = 9
    cv2.line(pixels, (130, 50), (175, 160), (151, 151, 151), 1)
    pixels[85, 135:150] = 128
    photo = Image.fromarray(pixels)
    conservative, _ = detect_defects(photo, archival=True)
    assert np.count_nonzero(conservative) == 2
    mask, counts = detect_defects(photo)
    assert counts["spots"] == 2 and counts["scratches"] >= 1
    assert mask[70, 80] and mask[95, 105]
    assert np.count_nonzero(mask[:, 130:176]) >= 95
    assert not np.any(mask[:25]) and not np.any(mask[-25:])
    assert not np.any(mask[:, :25]) and not np.any(mask[:, -25:])


@pytest.mark.parametrize("profile", ["cleanup", "archival"])
def test_local_review_protection_crop_and_completion(tmp_path, profile):
    source = tmp_path / "scan.png"
    out = tmp_path / "result"
    pixels = np.full((160, 180, 3), 255, np.uint8)
    pixels[10:-10, 10:-10] = 110
    pixels[40, 40] = 0
    pixels[60, 60] = 240
    Image.fromarray(pixels).save(source)
    before = source.read_bytes()
    assert main(["restore", str(source), "--profile", profile, "--auto-crop",
                 "--protect-box", "35", "35", "45", "45", "--long-edge", "158",
                 "--out", str(out)]) == 0
    assert (out / "review.png").exists() and not (out / "final.png").exists()
    assert load_plan(out)["marked_pixels"] == 1
    assert main(["resume", str(out)]) == 0
    result = np.asarray(Image.open(out / "final.png"))
    assert result.shape == (138, 158, 3)
    assert result[29, 29, 0] == 0
    assert abs(int(result[49, 49, 0]) - 110) <= 4
    assert source.read_bytes() == before
    assert main(["resume", str(out)]) == 0
    assert load_plan(out)["repaired_pixels"] == 1


def test_reviewed_mask_cannot_override_protection(tmp_path):
    source = textured_source(tmp_path, 140)
    out = tmp_path / "out"
    mask = np.zeros((140, 140), np.uint8)
    mask[25:30, 25:30] = 255
    Image.fromarray(mask).save(tmp_path / "lock.png")
    mask[70:75, 70:75] = 255
    marks = tmp_path / "marks.png"
    Image.fromarray(mask).save(marks)
    assert main(["restore", str(source), "--protect-mask", str(tmp_path / "lock.png"),
                 "--out", str(out), "--long-edge", "280"]) == 0
    assert main(["resume", str(out), "--repair-mask", str(marks)]) == 0
    baseline = np.asarray(Image.open(source).convert("RGB").resize((280, 280), Image.Resampling.LANCZOS))
    result = np.asarray(Image.open(out / "final.png"))
    changed = np.any(result != baseline, axis=2)
    assert changed[140:150, 140:150].any()
    changed[140:150, 140:150] = False
    assert not changed.any()
    assert load_plan(out)["repaired_pixels"] == 25


def test_crop_abstains_and_supports_manual_perspective():
    photo = Image.new("RGB", (180, 160), "white")
    assert paper_quad(photo) is None
    assert rectify(photo, [12, 5, 140, 5, 140, 135, 12, 135]).size == (129, 131)
    with pytest.raises(ValueError):
        rectify(photo, [0, 0, 120, 90, 0, 90, 120, 0])


def test_small_scan_keeps_context_and_large_scan_uses_grid(tmp_path):
    for edge, targets in ((177, 1), (900, 9)):
        source = textured_source(tmp_path, edge)
        out = tmp_path / f"run-{edge}"
        assert main(["run", str(source), "--out", str(out), "--long-edge", "512"]) == 0
        plan = load_plan(out)
        assert len(plan["passes"]["1"]["steps"]) == targets
        if targets == 1:
            assert plan["working_size"] == [708, 708]
            target = out / "pass1/targets/p1_00.png"
            (out / "pass1/ai/p1_00.png").write_bytes(target.read_bytes())
            assert main(["resume", str(out)]) == 0
            expected = Image.open(source).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            assert np.array_equal(np.asarray(Image.open(out / "master-pass1.png")), np.asarray(expected))


@pytest.mark.parametrize("profile", ["colorize", "vintage"])
def test_color_exchange_retains_lightness_and_protected_pixels(tmp_path, profile):
    source = textured_source(tmp_path)
    out = tmp_path / "print"
    args = ["restore", str(source), "--profile", profile, "--out", str(out),
            "--long-edge", "360", "--protect-box", "10", "10", "80", "90"]
    if profile == "vintage":
        args.extend(["--era", "1980s"])
    assert main(args) == 0
    step = load_plan(out)["passes"]["1"]["steps"][0]
    if profile == "vintage":
        assert "1980s" in step["prompt"]
    pixels = np.asarray(Image.open(step["target_image_2"])).astype(int)
    tinted = np.clip(pixels + [16, -5, -12], 0, 255).astype(np.uint8)
    Image.fromarray(tinted).save(step["expected_ai"])
    assert main(["resume", str(out)]) == 0
    assert load_plan(out)["passes"]["1"]["steps"][0]["state"] == "accepted"
    final = np.asarray(Image.open(out / "final.png"))
    gray = np.asarray(Image.open(source))
    assert np.array_equal(final[10:90, 10:80, 0], gray[10:90, 10:80])
    assert final[110:, :, 0].mean() > final[110:, :, 2].mean() + 15
    # Compare to the clean working target, since the tiny scan was enlarged first.
    expected = np.asarray(Image.open(step["target_image_2"]).resize((360, 360), Image.Resampling.LANCZOS))
    assert np.mean(np.abs(cv2.cvtColor(final[100:], cv2.COLOR_RGB2GRAY).astype(int)
                          - expected[100:, :, 0])) < 2


def test_portrait_inputs_partition_and_drift_guard(tmp_path):
    source = textured_source(tmp_path)
    other = tmp_path / "older.png"
    Image.new("RGB", (64, 72), "gray").save(other)
    out = tmp_path / "portrait"
    assert main(["restore", str(source), "--profile", "portrait", "--out", str(out),
                 "--reference", str(other), "--long-edge", "360",
                 "--face-box", "50", "0", "250", "160",
                 "--clothing-box", "0", "180", "250", "360",
                 "--background-box", "260", "0", "360", "360"]) == 0
    steps = load_plan(out)["passes"]["1"]["steps"]
    assert [s["role"] for s in steps] == ["face", "clothing", "background"]
    for step in steps:
        assert Path(step["reference_image_1"]) == out / "references.png"
        target = Image.open(step["target_image_2"])
        target.save(step["expected_ai"])
    before = other.read_bytes()
    other.write_bytes(b"changed")
    assert main(["resume", str(out)]) == 2
    other.write_bytes(before)
    assert main(["resume", str(out)]) == 0
    assert np.array_equal(np.asarray(Image.open(out / "final.png").convert("L")), np.asarray(Image.open(source)))
    ref = np.asarray(Image.open(source).convert("RGB"))
    with pytest.raises(ValueError, match="structure"):
        profile_pixels(ref, 255 - ref, "portrait", "face", {})


def test_reconstruct_rejection_and_retry(tmp_path):
    source = textured_source(tmp_path)
    out = tmp_path / "repair"
    assert main(["restore", str(source), "--profile", "reconstruct", "--out", str(out),
                 "--damage-box", "30", "30", "310", "310", "--long-edge", "360"]) == 0
    step = load_plan(out)["passes"]["1"]["steps"][0]
    Image.new("RGB", (130, 450), "black").save(step["expected_ai"])
    assert main(["resume", str(out)]) == 0
    assert load_plan(out)["passes"]["1"]["steps"][0]["state"] == "preserved_previous"
    assert main(["retry", str(out), "--pass", "1", "--index", "0"]) == 0
    assert not (out / "final.png").exists()
    target = np.array(Image.open(step["target_image_2"]))
    target[270:390, 270:390] = 70
    Image.fromarray(target).save(step["expected_ai"])
    assert main(["resume", str(out)]) == 0
    assert load_plan(out)["passes"]["1"]["steps"][0]["state"] == "accepted"
    result = np.asarray(Image.open(out / "final.png").convert("L"))
    assert np.array_equal(result[:30], np.asarray(Image.open(source))[:30])
    assert result[135:150, 135:150].mean() < 90
