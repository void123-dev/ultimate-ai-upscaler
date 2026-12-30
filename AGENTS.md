# Repository Guidelines

## Project Structure & Module Organization

Ultimate AI upscaler is a Python 3.10+ CLI. The distribution and console command are `ultimate-ai-upscaler`, with the import package `flowers_upscale` in `src/flowers_upscale/`.

- `cli.py` handles commands, file exchange, manifests, checkpoints and retries.
- `core.py` handles decoding, grid targets, registration, resizing and blending.
- `cleanup.py` detects defects, performs inpainting and corrects perspective.
- `profiles.py` defines restoration profiles, reference boards, edit selection and export.
- `colorization.py` handles classic palettes, DDColor inference and verified weight downloads.
- `restoration.py` provides guarded compositing of externally edited images.

Tests live in `tests/`; documentation lives in `README.md` and `docs/`. Keep each private photo's results under `sources/upscaled/<stem>/`.

## Build, Test, and Development Commands

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
.venv/bin/python -m flowers_upscale --help
```

CI builds a wheel and tests the installed package on Python 3.10 and 3.14. DDColor inference uses optional weights at `models/ddcolor.onnx`. Only the explicit `download-model` command may download them.

## Coding Style & Processing Contracts

Use four spaces, type hints for public functions and `snake_case` Python names. Keep image algorithms separate from CLI parsing. Follow nearby code. The project has no configured formatter.

Preserve source files, protection masks, coordinate spaces, manifest compatibility and checksum validation. Reject poorly aligned edits and preserve the corresponding previous pixels. Keep review and resume steps explicit. Record actual editor dimensions and distinguish local processing, external submissions and interpolation. Generated details and historical colors require visual review.

## Testing Guidelines

Use pytest with synthetic inputs and `tmp_path`. Add focused regression tests for processing or state-machine changes. Test names begin with `test_`. Preserve offline test execution. The real DDColor test skips when weights are absent. Report checks run and skips accurately.

## Commit & Pull Request Guidelines

Use short imperative commit subjects and focused PRs targeting `main`. Explain behavior, tests and limitations. Refer to [CONTRIBUTING.md](CONTRIBUTING.md) for the contributor workflow. Update user documentation when CLI behavior changes.

## Privacy & Configuration

Keep photos, run directories, prompts, reports, model weights, local configuration and credentials out of Git. Use synthetic examples and respect model licenses. Never embed secrets or introduce automatic network access during offline restoration.
