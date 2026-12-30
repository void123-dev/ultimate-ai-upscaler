# Ultimate AI upscaler

Clean dust and scratches, colorize scans offline with DDColor, prepare portraits for an external editor or upscale a photo in two passes. The CLI saves masks, prompts, accepted edits, previews and reports alongside the finished PNG.

**Your photos stay local when using the offline engines.** Only the explicit model download needs network access. No API key is required. External workflows ask you to share the **entire original** along with each crop and any portrait references you select.

## Install

From the repository root on Linux or Ubuntu WSL2, use Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pip check
ultimate-ai-upscaler --help
```

The existing `python -m flowers_upscale` entry point also works. When upgrading an environment with the old `flowers-upscale` distribution, uninstall that distribution before installing this one. Both provide the same Python module.

## Try it without an editor

```bash
ultimate-ai-upscaler inspect tests/fixtures/synthetic.bmp
python -m pytest -q
```

The tests use synthetic data, including a two-pass file exchange with unchanged crops and a rejected edit. They verify the 8192-pixel export without requiring private photos or a network connection. The fixture is deliberately tiny and unsuitable for judging visual quality.

## Restore a scan

Start with a new output folder and review the proposed changes before resuming.

```bash
ultimate-ai-upscaler restore sources/photo.jpg --profile cleanup --auto-crop --out runs/clean
# Open runs/clean/review.png, then apply the marked repairs.
ultimate-ai-upscaler resume runs/clean
```

| Profile | Processing | Intended use |
| --- | --- | --- |
| `archival` (default) | Local | Conservative removal of isolated high-contrast specks |
| `cleanup` | Local | Dust, small spots and thin scratches |
| `reconstruct` | External edit | Missing material in specified regions |
| `portrait` | External edit | Reference portraits and separate face, clothing or backdrop repairs |
| `colorize` | Classic, local AI or external | Natural color prediction or simple print toning |
| `vintage` | Classic, local AI or external | Hand tinting or a chosen decade's palette |

Read the [restoration guide](docs/restoration.md) for mask review, manual perspective correction, reference photos, color transfer and retries. All profiles write `final.png`, `preview.png` and `report.json`. A rejected external edit preserves the corresponding source region. Check the report before interpreting an export as a successful repair.

## Colorize offline

Run these commands from the same directory. The first command downloads and checks the [DDColor ONNX weights](https://github.com/facefusion/facefusion-assets/releases/tag/models-3.0.0) once (about 935 MiB). Subsequent jobs can run offline.

```bash
ultimate-ai-upscaler download-model
ultimate-ai-upscaler restore sources/photo.jpg --profile vintage --era 1980s --engine local-ai --out runs/print
# Review runs/print/color-preview.png before export.
ultimate-ai-upscaler resume runs/print
```

Use `--profile colorize --engine local-ai` for the model's natural palette. With `--engine classic` you can skip the download and apply a deterministic tint to the scan. Omitting `--engine` keeps the 0.2 file-exchange workflow for both color profiles. See the [engine comparison](docs/restoration.md#make-a-color-version) for model paths and limitations.

## Upscale in two passes

### 1. Prepare the first pass

```bash
photo='/mnt/c/Users/you/Pictures/014.bmp'
run_dir='runs/014'
ultimate-ai-upscaler inspect "$photo"
ultimate-ai-upscaler run "$photo" --kind portrait --passes 2 --long-edge 8192 --out "$run_dir"
```

Use an empty directory per run. Keep originals in `sources/` and photo-specific results in `sources/upscaled/<stem>/` or use `runs/<stem>/` for working files. The CLI decodes BMP, JPEG and PNG, applies EXIF orientation and works in 8-bit RGB. Alpha, original metadata and higher bit depth are not preserved.

Choose `general`, `portrait` or `flowers` for the prompt. With the default `--strategy auto`, a short edge below 384 pixels selects a single whole-frame target. For whole frames with a long edge below 768 pixels, Lanczos enlarges the working target to at most 1024 pixels and at most 4×. Larger photos use nine cells, each expanded by 20% of its width and height on **each** side and clipped to the photograph. Force either layout with `--strategy grid` or `--strategy whole`. Pass 2 still uses manual regions.

### 2. Exchange files with the editor

Start with `p1_00`. Use the matching prompt in `pass1/targets/p1_00.txt` and provide the following inputs in order.

1. The complete source photograph identified by `reference_image_1` in `manifest.json`.
2. The matching `pass1/targets/p1_00.png` identified by `target_image_2`.

Check that the editor returns the same framing and pixel dimensions. Save the result as `pass1/ai/p1_00.png`. For the grid, repeat through `p1_08.png`, then run the following command.

```bash
ultimate-ai-upscaler resume "$run_dir"
```

The CLI lists missing files until all submissions are present. It assembles accepted crops at source resolution and resizes the master with Lanczos to the requested long edge. The export dimensions alone do not establish the amount of recovered detail.

### 3. Select important details

Review `preview-pass1.png` and open `master-pass1.png` at 100%. Mark 4–8 regions of interest manually. Save a JSON object like this one in `runs/014/roi.json`, adapting the coordinates to your master.

```json
{"rois": [[100, 200, 1100, 1200], [1400, 300, 2400, 1300], [2700, 500, 3700, 1500], [4000, 700, 5000, 1700]]}
```

Each box is `[left, top, right, bottom]` in full master pixels from the upper left. Right and bottom are exclusive. Array order determines the filenames.

```bash
ultimate-ai-upscaler resume "$run_dir" --roi-json "$run_dir/roi.json"
```

Check `preview-roi.png`. Use the same whole original as input 1 and each new `pass2/targets/` crop as input 2. For the example above, place `p2_00.png` through `p2_03.png` in `pass2/ai/`.

```bash
ultimate-ai-upscaler resume "$run_dir"
```

### 4. Review and retry

Inspect `master-pass2.png` and `final.png` at 100%, particularly at overlaps, faces and handwritten text. The CLI reopens the PNG and records dimensions, byte count, checksum, registration results and retained regions in `report.json`. It cannot verify the provenance of submitted edits.

OpenCV fits a bounded similarity transform with ORB and RANSAC. Weak, excessively localized or incorrectly sized edits retain the previous pixels. Rejected boxes take precedence over overlapping edits. Accepted regions use limited color correction and feathered weights. The previous master fills areas where the total weight is below one.

To replace an evaluated fragment, request a retry **before** changing the submission.

```bash
ultimate-ai-upscaler retry "$run_dir" --pass 2 --index 0
# Save the revised p2_00.png in pass2/ai/ before resuming.
ultimate-ai-upscaler resume "$run_dir"
```

Each fragment allows two retries. Previous submissions and affected outputs move to the pass's `attempts/` folder. Retry pass 1 before selecting regions. Keep the original and run directory in place. Manifests contain absolute paths and checksums. New runs checkpoint each evaluated fragment. Checksums detect accidental changes and do not authenticate files from other people.

## Restore selected defects

For a full-frame candidate already produced by an editor, use `restore-ai`. It requires a candidate at least as large on both axes, with the same framing and at most 1% aspect ratio drift. Use a fresh output name. Adjust these example boxes to the oriented original's pixel coordinates.

```bash
ultimate-ai-upscaler restore-ai sources/photo.jpg sources/upscaled/photo/edit.png \
  --out sources/upscaled/photo/restored.png --allow-box 30 185 600 785 \
  --protect-box 50 215 140 280 --strength 0.7
```

For precise repairs, add `--defects-json marks.json` with circles `[x, y, radius]` and lines `[x0, y0, x1, y1, width]`.

```json
{"circles": [[82, 313, 5]], "lines": [[440, 357, 448, 374, 3]]}
```

Use `--protect-mask` for a source-sized grayscale image where nonzero pixels are protected. Protection takes precedence over allowed boxes and defect marks, including with `--tone-match`. The latter now adjusts tones only inside the selection. Use `--feather-px` for the transition width in candidate pixels. Save the editor's instructions with `--prompt-file` and its name with `--editor`.

## Development

Code lives in `src/flowers_upscale/`. Run `python -m pytest -q` for the suite. The direct versions tested locally on Python 3.14 are in `requirements-tested.txt`. CI builds and installs the wheel before running tests on Python 3.10 and 3.14.

Keep private scans, prompts, manifests, reports and credentials out of Git. Use synthetic examples for pull requests. Never treat reconstructed faces, text or colors as authenticated historical evidence.

## License

The project code is available under the [MIT License](LICENSE). Third-party libraries and separately downloaded weights retain their own terms. The [DDColor project](https://github.com/piddnad/DDColor) and the [ONNX distributor's model metadata](https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/frame_colorizer/core.py) identify DDColor as Apache-2.0. Weights are excluded from Git and the Python distribution.
