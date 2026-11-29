# Repository Guidelines

## Project Structure & Module Organization

The Python package lives in `src/flowers_upscale/`. `cli.py` handles commands and run manifests; `core.py` handles image decoding, registration, resizing, and blending; `restoration.py` validates and composites AI candidates. Tests live in `tests/`, with a small synthetic BMP in `tests/fixtures/`. The ignored `sources/` directory holds originals; group each processed image's outputs under its own `sources/upscaled/<stem>/` folder, such as `sources/upscaled/016/`.

## Build, Test, and Development Commands

From the repository root, create a virtual environment with `python3 -m venv .venv`, then install the project and test dependencies with `.venv/bin/python -m pip install -e '.[test]'`. Run `.venv/bin/python -m pip check` to verify installed dependencies and `.venv/bin/python -m pytest -q` to run the test suite. Inspect an image with `.venv/bin/python -m flowers_upscale inspect 'path with spaces.bmp'`. See `README.md` for the two-pass `run`, `resume`, and `retry` workflow.

## Coding Style & Naming Conventions

Use four spaces for Python indentation, type hints for public functions, and `snake_case` for modules, functions, and variables. Keep image-processing logic separate from command-line parsing. Name test files `test_*.py` and run outputs by source stem, such as `046-run/`. No formatter or linter is configured; follow the style of nearby code.

## Testing Guidelines

Tests use pytest and the synthetic BMP fixture. Cover image decoding, nine overlapping grid crops, registration acceptance and rejection, resume behavior, and 8192-pixel PNG export. Use unchanged fragments only as pipeline test inputs; do not describe them as AI results. Add a focused test when fixing a processing or manifest bug. No coverage threshold is configured.

## Commit & Pull Request Guidelines

There is no Git history yet to establish a commit convention. Use short imperative subjects, such as `Validate submitted fragment hashes`. Pull requests should state the behavior changed, commands run, and any image-quality limitations. Include small before-and-after crops for visual changes, but do not commit private source photographs or full-resolution outputs.

## Security & Configuration

Keep credentials in environment variables, never in source files. The current file-exchange mode requires no API key. Before adding a service integration, document its required variable names without storing values. Respect `.gitignore` for `.venv/`, caches, `sources/`, and run artifacts.
