# Photo restoration

Use `restore` to prepare a job and `resume` to finish it. Choose a new empty directory per version. Every example uses the installed `ultimate-ai-upscaler` command. The same arguments work after `python -m flowers_upscale`.

## Review local repairs

```bash
ultimate-ai-upscaler restore sources/scan.bmp --profile cleanup --out runs/scan --protect-box 30 60 150 95 --auto-crop
```

Open `review.png` at 100%. Red marks proposed repairs and blue shows protected regions. The default `archival` profile selects small, isolated, high-contrast spots. `cleanup` also tests longer narrow strokes for similar pixels on both sides. These are visual heuristics. Ink, eyes, stitching and film grain can resemble damage.

- To accept the proposal, run `ultimate-ai-upscaler resume runs/scan`.
- To adjust it, copy `defects.png` to `reviewed.png`. Paint unwanted repairs black and defects white. Run `ultimate-ai-upscaler resume runs/scan --repair-mask reviewed.png`. Any nonzero value selects a pixel. Leave the original proposal in place for verification.
- If detections cover more than 1.5% of the source, review the mask and explicitly supply it with `--repair-mask`. For large holes use reconstruction with context.

OpenCV Telea inpainting uses a three-pixel neighborhood. The job saves the actual selection in `applied-mask.png`. No external editor is involved. The default long edge is 8192 pixels. Set `--long-edge` to the original long edge for a native-size repair without cropping.

## Protect details and remove borders

All coordinates refer to the original after EXIF orientation, before enlargement or cropping. Boxes use left, top, right exclusive and bottom exclusive. Repeat `--protect-box` or use a source-sized grayscale `--protect-mask`. Nonzero pixels stay sourced from the original, even if a reviewed mask selects them. Protected pixels are still visible to an external editor if you share the image.

`--auto-crop` looks for a rectangular print surrounded on all four sides by bright paper. It leaves uncertain borders in place. Inspect `crop-preview.png` before continuing. If needed, start a new job with four corner pixel pairs in clockwise order from the top left.

```bash
ultimate-ai-upscaler restore sources/scan.bmp --out runs/straight --crop-quad 8 10 720 5 730 940 5 950
```

The crop is applied at export. Manual corners must be inside the image. Cropping and perspective correction resample the photograph. They cannot recover missing material.

## Use a separate editor

Choose coordinates that match your own image. Supply non-overlapping boxes for independent edits. Omitting them requests a whole-frame edit.

```bash
ultimate-ai-upscaler restore sources/portrait.jpg --profile portrait --out runs/portrait --reference sources/later.jpg --face-box 180 60 520 410 --clothing-box 80 430 620 800 --background-box 0 0 75 800
ultimate-ai-upscaler restore sources/torn.bmp --profile reconstruct --damage-box 110 190 290 350 --out runs/torn
```

1. Inspect `regions.png`. The manifest gives the paths for each task. Send image 1 first. It is the complete original or, with up to four `--reference` options, a board with the entire original on the left and supporting portraits on the right.
2. Send image 2 from `pass1/targets/p1_00.png` and use the matching text file. Small regions include surrounding context for alignment. Only the selected rectangle is eligible for insertion.
3. Save the editor's result as `pass1/ai/p1_00.png`. Keep the framing and aspect ratio. Repeat for the other listed tasks, then run `ultimate-ai-upscaler resume runs/portrait` or use the corresponding job directory.
4. Check `final.png` and the states under `passes` in `report.json`. For a bad edit, run `ultimate-ai-upscaler retry runs/portrait --pass 1 --index 0` before replacing the submission. Resume again. Two retries are available per task.

The restoration profiles normalize a returned crop to the working dimensions if its aspect ratio differs by at most 1%. OpenCV tries ORB first, then mutual SIFT matches on a reduced image when necessary. The fallback requires at least 20 inliers, a 60% inlier ratio and coverage of at least 10% of the frame. Registration checks geometry only. The portrait profile additionally compares coarse brightness structure inside the face box or central area of a whole portrait. It cannot identify a person or verify historical details. Examine facial features manually.

## Make a color version

Use a cleaned master as input for a second job. Pick an engine for either `colorize` or `vintage`.

| Engine | What supplies color | Network access |
| --- | --- | --- |
| `classic` | Deterministic shadow, midtone and highlight tones. Keeps existing color and adds a print tint. Cannot distinguish objects. | None |
| `local-ai` | A pinned [DDColor](https://github.com/piddnad/DDColor) model running on the CPU via OpenCV DNN | One explicit weights download |
| `external` (default) | A separate editor selected by the user | Depends on the editor |

### Local engines

```bash
ultimate-ai-upscaler download-model
ultimate-ai-upscaler restore runs/scan/final.png --profile vintage --engine local-ai --era 1980s --out runs/tinted
ultimate-ai-upscaler resume runs/tinted
```

The default path is `models/ddcolor.onnx` relative to the current directory. Pass `--model /path/to/ddcolor.onnx` to both `download-model` and `restore` to share it across working directories. The CLI checks the SHA-256 of this [specific ONNX export](https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/ddcolor.onnx) before loading it. A missing or incompatible file stops the job. No model is fetched during restoration. OpenCV 5.1.0 was tested on CPU. Older builds may not support all the model's ONNX operations.

If Python cannot reach GitHub, download the file separately on a connected machine. On Linux, run these commands from the repository root with a fresh model directory. The final command checks the existing file without downloading it again.

```bash
mkdir -p models
curl -fL --output models/ddcolor.onnx.part https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/ddcolor.onnx
echo 'dd6156f056d0690891ef35f9ee87176d4d976ab19bbd36e57d18e841e064d797  models/ddcolor.onnx.part' | sha256sum --check - && mv -n models/ddcolor.onnx.part models/ddcolor.onnx
ultimate-ai-upscaler download-model
```

DDColor predicts two color channels from a neutral 256 × 256 input. The CLI interpolates those channels over the original lightness in CIELAB, then applies the selected vintage tint if requested. Print toning and neural colorization can both change the perceived brightness slightly through gamut clipping and rounding. The model cannot recover true historical colors or new spatial detail.

To try the same palette without a model, use `--engine classic` with a fresh output directory. Inspect `color-preview.png` before resuming. `color-master.png` stores the full uncropped color result with protected pixels restored. The export checks its hash, applies the selected crop and scales to the requested long edge. No model is needed for this final step.

### External editor

```bash
ultimate-ai-upscaler restore runs/scan/final.png --profile vintage --engine external --era 1980s --out runs/print
# Submit the two images and prompt, then place the result in runs/print/pass1/ai/p1_00.png.
ultimate-ai-upscaler resume runs/print
```

Use `colorize` for natural colors. With `vintage`, choose `hand-tinted` (default), `1970s`, `1980s`, `1990s` or `2000s`. The era guides the editor's palette. After alignment the CLI transfers chroma while retaining the working photograph's luminance, subject to RGB clipping and rounding. Colors and reconstructed details are interpretations.
