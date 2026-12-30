# Contributing to Ultimate AI upscaler

Contributions to image processing, restoration workflows, documentation and test coverage are welcome. The project uses Python 3.10+, Pillow, NumPy and OpenCV.

## Set up a development environment

Fork the repository on GitHub, clone your fork and create a branch from `main`.

```bash
git clone https://github.com/your-username/ultimate-ai-upscaler.git
cd ultimate-ai-upscaler
git switch -c fix/short-description
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pip check
```

On Ubuntu or Ubuntu WSL2, install the `python3` and `python3-venv` system packages if needed. Exact direct dependency versions verified with the project are listed in `requirements-tested.txt`.

## Find the right module

| Path | Responsibility |
| --- | --- |
| `src/flowers_upscale/cli.py` | Commands, run manifests, resume and retry |
| `src/flowers_upscale/core.py` | Image IO, geometric registration, resizing and overlap blending |
| `src/flowers_upscale/cleanup.py` | Defect detection, inpainting and paper correction |
| `src/flowers_upscale/profiles.py` | Restoration profiles, external edit tasks and export |
| `src/flowers_upscale/colorization.py` | Local palettes, model verification and DDColor |
| `src/flowers_upscale/restoration.py` | Selective compositing of external candidates |
| `tests/` | Automated regression and workflow tests |
| `docs/restoration.md` | Detailed photo restoration instructions |

Use PEP 8 conventions, four-space indentation, descriptive names and type hints for public functions. Keep processing logic reusable and separate from argument parsing. Preserve the coordinate conventions and existing run manifests when changing the CLI.

## Test your changes

```bash
python -m pip check
python -m pytest -q
ultimate-ai-upscaler inspect tests/fixtures/synthetic.bmp
python -m pip wheel --no-deps --wheel-dir dist .
```

For processing changes, use reproducible synthetic images and test both successful and rejected edits where applicable. Verify that protected areas remain sourced from the original and test resume behavior after failures. The suite exercises unchanged test fragments, registration, restoration masks, 8192-pixel export and colorization.

The normal suite runs offline. To exercise actual DDColor inference locally, explicitly install the verified weights first.

```bash
ultimate-ai-upscaler download-model
python -m pytest -q tests/test_colorization.py
```

This optional download is about 935 MiB. The real inference test skips without the weights. CI installs the built wheel and tests Python 3.10 and 3.14 without the model or a private AI account.

## Report an issue or open a pull request

For a bug report, include the package version, Python and dependency versions, OS, CLI arguments with private paths redacted, expected behavior and observed output. A synthetic example that reproduces the problem is ideal.

Keep commits focused and use imperative subjects. For example, `Fix registration for faded scans`. Open a PR against `main` and describe the change, commands run, relevant results and any image-quality limitations. Link an issue when relevant. Wait for CI and review before merging.

Update [README.md](README.md) or [the restoration guide](docs/restoration.md) when public CLI behavior changes. Keep [AGENTS.md](AGENTS.md) current when module responsibilities or contributor commands change.

## Privacy and licensing

Use synthetic, public-domain or appropriately licensed samples for contributions. Private photos, model weights, generated results, prompts, manifests, reports and credentials belong in ignored local directories. Check staged files before committing. Clearly label AI reconstructions and estimated historical colors in visual examples.

Project code is distributed under the [MIT License](LICENSE). Review the terms of third-party models and assets before including them. Model weights are downloaded separately and retain their own terms.
