# flowers-upscale

Auditable, two-pass photo reconstruction using a **file-exchange editor**. This project does not call an AI API or claim AI provenance. A separate editor must accept **two images in order** (whole original, target fragment) and write a PNG with the target's original geometry. Prompts, coordinates, source hashes, submitted dimensions, accepted crops, previews, and reports are saved in the run directory.

## Install on Ubuntu WSL2

```bash
cd /home/vagrant/content-creating/media/photos/openai-upsacler
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pip check
.venv/bin/python -m pytest
```

The app requires Pillow, NumPy and opencv-python-headless; pytest is used for tests. No SDK, service account or key is required for file exchange. Do not commit source photographs, run folders or secrets.

The checked environment used Python 3.14.4, Pillow 13.0.0, NumPy 2.5.5, opencv-python-headless 5.1.0.95, and pytest 9.2.0. Exact direct dependency versions are recorded in `requirements-tested.txt`. `pip check` and all three tests passed with these versions.

## Inspect and prepare

```bash
.venv/bin/python -m flowers_upscale inspect '/mnt/c/Users/you/Pictures/014.bmp'
.venv/bin/python -m flowers_upscale run '/mnt/c/Users/you/Pictures/014.bmp' --passes 2 --long-edge 8192 --out './runs/014'
```

`inspect` decodes the complete BMP, PNG or JPEG and prints format, width, height and source color mode. Decode failures identify the stage. Quote paths with spaces. The original is read only and never overwritten. The run prepares `pass1/targets/p1_00.png` through `p1_08.png` with 20% overlaps and matching `.txt` prompts. For each request, send image 1 from `reference_image_1` in `manifest.json`, then image 2 from `target_image_2`. Save the editor's output as `pass1/ai/p1_00.png` through `p1_08.png`. Test the editor on one fragment before submitting the batch. Fragment dimensions must stay unchanged.

```bash
.venv/bin/python -m flowers_upscale resume './runs/014'
```

The first pass writes `master-pass1.png` at 8192 pixels on its long edge and `preview-pass1.png`. If meaningful regions cannot be chosen automatically, mark 4–8 ROIs yourself using **master pixel coordinates**. No object recognition is claimed.

```json
{"rois": [[100, 200, 1100, 1200], [1400, 300, 2400, 1300], [2700, 500, 3700, 1500], [4000, 700, 5000, 1700]]}
```

```bash
.venv/bin/python -m flowers_upscale resume './runs/014' --roi-json './roi.json'
```

The command prepares `pass2/targets/p2_00.png` through `p2_03.png`. Submit the same original as image 1 and each target as image 2. Save outputs in `pass2/ai/` using the corresponding names, then run:

```bash
.venv/bin/python -m flowers_upscale resume './runs/014'
```

Review `master-pass1.png`, `master-pass2.png`, `preview-roi.png`, and `final.png`; open full masters at 100% to inspect overlaps and important details. `report.json` records actual AI fragment dimensions, export size and regions where earlier pixels were preserved. The result has unverified AI provenance; unchanged target copies are suitable only for pipeline testing. Re-running `run` with the same output checks the original hash and parameters; `resume` checks source and prepared-target hashes.

For a defective accepted or preserved region, submit at most two targeted retries:

```bash
.venv/bin/python -m flowers_upscale retry './runs/014' --pass 2 --index 0
# Replace pass2/ai/p2_00.png, then:
.venv/bin/python -m flowers_upscale resume './runs/014'
```

A first-pass retry is allowed before ROI selection. Earlier outputs are retained or archived, and the new submission is checked against the saved original and prepared targets. If the editor changes crop dimensions or registration is weak, the previous master pixels are kept and the reason is reported. Registration uses a bounded OpenCV similarity transform and global color/exposure matching; overlap weights are normalized and feathered at internal crop boundaries.

## AI restoration alternative for archival photos

Upscaling alone cannot remove scanner dust or scratches. `restore-ai` accepts an image made by a separate AI editor, checks its aspect ratio and OpenCV registration, and blends it only inside explicit boxes. Pixels outside those boxes come from the original. The result is a **generative interpretation**, so review identity, writing, and important details at 100%. The command does not invoke an AI service itself.

Processed files are grouped by source stem under `sources/upscaled/016/`, `sources/upscaled/046/`, and `sources/upscaled/056/`. Each folder contains its AI candidate, exact prompt, final PNGs, previews, and reports. The following commands reproduce the guarded exports; coordinates refer to the original BMP pixels:

```bash
.venv/bin/python -m flowers_upscale restore-ai sources/046.bmp sources/upscaled/046/046.png --out sources/upscaled/046/046-ai-restored-v2-8192.png --allow-box 30 185 600 785 --strength 0.7 --prompt-file sources/upscaled/046/046-prompt.txt --editor built-in-imagegen
.venv/bin/python -m flowers_upscale restore-ai sources/056.bmp sources/upscaled/056/056.png --out sources/upscaled/056/056-ai-restored-v2-8192.png --allow-box 55 90 650 850 --strength 0.7 --prompt-file sources/upscaled/056/056-prompt.txt --editor built-in-imagegen
```

Use new output filenames if regenerating: the command refuses to overwrite an existing file. Each export has a preview and JSON report with source and candidate hashes, actual AI dimensions, registration data, protected coordinates, output size, and the exact prompt. The earlier `*-upscaled-8192.png` files remain deterministic Lanczos versions for comparison.

For archival use, the narrower `--defects-json` option is preferable: it applies AI pixels only to circles and lines marking specific blemishes, within `--allow-box`. The format uses original-image pixels:

```json
{"circles": [[82, 313, 5]], "lines": [[440, 357, 448, 374, 3]]}
```

The supplied masks are `046/046-defects.json` and `056/056-defects.json`. Their guarded outputs are `046-ai-spots-8192.png` and `056-ai-spots-8192.png` in the matching folders; the corresponding `*-mask.png` files show changed areas in red. The broader `*-ai-restored-8192.png` versions smooth much more of the face and should be treated as interpretive previews, not archival replacements.

```bash
.venv/bin/python -m flowers_upscale restore-ai sources/046.bmp sources/upscaled/046/046.png --out sources/upscaled/046/046-ai-spots-v2-8192.png --allow-box 30 185 600 785 --defects-json sources/upscaled/046/046-defects.json --strength 1 --prompt-file sources/upscaled/046/046-prompt.txt
```

For photographs with handwritten marks, `--protect-mask` accepts a grayscale PNG at the original image dimensions. Nonzero mask pixels remain sourced from the original. The restoration of `016.bmp` uses `016/016-ink-protect.png` to retain purple handwriting while reducing the forehead defect and correcting faded sepia tones. Optional `--tone-match` adjusts the original's broad tones to an AI candidate; `--feather-px` controls the transition inside allowed areas.

```bash
.venv/bin/python -m flowers_upscale restore-ai sources/016.bmp sources/upscaled/016/016.png --out sources/upscaled/016/016-ai-restored-v2-8192.png --allow-box 8 60 825 1280 --protect-mask sources/upscaled/016/016-ink-protect.png --feather-px 6 --strength 1 --prompt-file sources/upscaled/016/016-prompt.txt --editor built-in-imagegen
```
