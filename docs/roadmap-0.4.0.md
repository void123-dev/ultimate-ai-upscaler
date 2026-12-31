# Ultimate AI upscaler 0.4.0 — implementation handoff

**Status:** proposed release plan. Implementation has not started.

**Baseline:** version 0.3.0, GitHub `main` at documentation merge `1e08a30` (PR #1). Repository: [void123-dev/ultimate-ai-upscaler](https://github.com/void123-dev/ultimate-ai-upscaler).

## 1. Objective

Expand offline restoration beyond the existing cleanup and DDColor colorization. Add local neural super-resolution, masked reconstruction of missing material and optional face restoration. Retain the established external-editor workflow and make local and external stages composable. The project should continue to support modest CPU-only Ubuntu/WSL2 installations, with clearly documented performance and memory limits for each optional model.

Priority is the faithful restoration of family archive photographs. Treat heavily damaged facial features and missing objects as interpretive reconstruction. A plausible result can still differ from the historical original.

## 2. What already exists

Read [AGENTS.md](../AGENTS.md), [README.md](../README.md), [CONTRIBUTING.md](../CONTRIBUTING.md) and the [restoration guide](restoration.md) before changing the code.

| Component | Current responsibility |
| --- | --- |
| `cli.py` | `inspect`, `run`, `restore`, `resume`, `retry`, `restore-ai`, `download-model`; checksummed manifests, checkpoints and file exchange |
| `core.py` | Image decoding, adaptive grid/whole targets, bounded ORB similarity registration with optional SIFT fallback, feathered blending, Lanczos export |
| `cleanup.py` | Defect masks, OpenCV inpainting, frame detection and perspective correction |
| `profiles.py` | Archival, cleanup, reconstruct, portrait, colorize and vintage profiles; protection masks, manual regions, reference boards and validated exports |
| `colorization.py` | Classic palettes and pinned offline DDColor ONNX (256 × 256 chroma prediction on CPU) |
| `restoration.py` | Selective, registered compositing of external candidates |

The current two-pass upscale requires a separate editor. Its 8192-pixel export uses Lanczos. Current reconstruction and portrait profiles prepare external tasks; local generative inpainting, neural super-resolution and local face restoration are the major gaps. The current color engines already operate as documented.

The existing test suite contains 26 tests when the optional DDColor weights are installed. CI installs the package from its wheel on Python 3.10 and 3.14, using synthetic fixtures and no downloaded model weights.

## 3. Release scope and sequence

Do the tasks in order. Each task should be a focused change with regression tests and documentation where behavior changes. Keep the default installation light. The model choices below are candidates to evaluate, not selected dependencies or claims of compatibility.

### P0 — Shared local model support

- Define a small reusable model registry and loader covering purpose, identifier, release/version, source URL, SHA-256, license, expected input/output, supported device and required runtime.
- Evaluate official upstream releases, redistribution/use terms and compatibility with the project's MIT license. Prefer a documented, supported ONNX export and the existing OpenCV DNN runtime when feasible. An optional alternative runtime may be justified by verified compatibility. Keep restrictive or unclear models out of the default distribution.
- Shortlist Real-ESRGAN for super-resolution, LaMa-family models for masked reconstruction, and CodeFormer or GFPGAN for faces. Review their actual weights, licenses and runtime requirements before choosing one for each capability. Keep the choice replaceable; the release is defined by working capabilities.
- Extend the explicit `download-model` command while preserving the current DDColor invocation. Verify hashes before inference, reject corrupted weights and never perform implicit downloads.
- Provide actionable reporting for missing models, unsupported environments and insufficient resources. Optional weights and runtime extras must remain outside the core wheel where appropriate.

Acceptance: the existing DDColor workflow still works, a new model can be registered without changing the pipeline's core, and unit tests cover valid, missing and altered weights and failed loading.

### P1 — Local neural super-resolution

- Add an optional local engine for `run` using an actual pretrained super-resolution model. Prefer a supported native scale such as 2× or 4×. Retain the current external-editor path and default.
- Use overlap-aware tiles with bounded memory for large images. Keep aspect ratio and record the true model scale, native inference output and any subsequent Lanczos scaling to the requested long edge (default 8192).
- Keep the existing manual ROI second pass accessible, including when the first pass uses local inference. Define how local detail processing and external second-pass edits are selected explicitly; a local-only job must be able to finish without waiting for an external editor.
- Avoid hallucinated textures, over-sharpening and seam artifacts. Compare with the existing Lanczos baseline and retain reviewable previews.

Acceptance: a real CPU inference test using verified optional weights on a synthetic image, deterministic tests for tile coordinates and seam blending, validated lossless PNG dimensions, byte-for-byte unchanged source, and the ability to finish or resume a local job without network access.

### P2 — Local reconstruction with a mask

- Extend `restore --profile reconstruct` with an explicit local model engine. Use the existing reviewed mask / protection and region concepts rather than creating a parallel coordinate system. Treat nonzero repair-mask pixels as eligible for edits, then subtract protected regions. Keep context around the selected area.
- Normalize only as required by the model, preserve the crop geometry and blend repairs with smooth transitions. Protected regions take precedence even after resampling and export.
- Save the proposed repair mask, local model candidate, accepted edit, preview, model identifier and parameters. Keep a review step before final export. Large tears and missing shoulders or backdrop are intended use cases.
- On an unsuccessful edit, report the failure and preserve previous pixels. Keep external reconstruction available through the existing file-exchange mode.

Acceptance: repair a synthetic masked hole, test the mask boundaries and protected area precedence, reject incompatible model outputs, and demonstrate a real optional-model CPU inference run. A large missing area must be clearly identified as reconstructed.

### P3 — Local face restoration

- Extend the portrait profile with an optional local face restoration engine. Start with explicitly marked face regions and conservative strength/fidelity settings to avoid changing identity. Add automatic face detection only if useful, with manually selected boxes as a reliable fallback.
- Process faces independently and blend into the existing master while preserving skin texture, expression, hair, clothing and background. Use the existing geometric validation and coarse structure checks where appropriate.
- Require model-specific strength controls and document the trade-off between visual detail and fidelity. Treat changes to eye, nose, mouth and jaw geometry as reasons for user review or rejection.
- Keep the current multi-reference portrait workflow available to an external editor. Local reference-guided identity reconstruction and age transformation are research/stretch tasks, not prerequisites for shipping 0.4.0. Document them as external or experimental unless a compatible local approach is actually demonstrated.

Acceptance: a real optional-model inference test and synthetic tests for crop mapping, strength limits, protected pixels and rejected edits. A whole-face replacement or identity claim must never follow solely from a numerical similarity score.

### P4 — Local and external stage composition

- Keep the existing `classic`, `local-ai` and `external` color engines. Extend engine selection coherently to reconstruction, portrait and upscaling.
- A hybrid job should explicitly select an engine for each stage, for example local masked repair and super-resolution followed by an external ROI edit. Reuse the current manifests, prompt files, review states and retry limits. Do not contact a remote editor automatically; use the prepared two-image file exchange.
- Preserve provenance per stage, including the input checksum, model ID/version/hash, device, parameters, actual image sizes, accepted/rejected regions and export method.
- Do not impose a universal new orchestration framework. A small composition layer or sequential use of verified job outputs is sufficient if the user can review stages and resume reliably.

Acceptance: complete a local-plus-external workflow with synthetic submissions, reject changed inputs or model parameters on resume, and keep v0.3.0 file-exchange and colorization manifests usable.

### Optional deployment support for 0.4.0 and later

- Keep the documented Python virtual environment (`.venv`) as the primary development and execution environment, including on CPU-only Ubuntu/WSL2. Continue to verify wheel installation and the offline test suite in CI.
- Revisit Docker during model selection if a supported inference runtime requires tightly coupled system libraries, PyTorch and CUDA versions, or if repeatable deployment to dedicated GPU servers becomes necessary. Evaluate native installation and measured inference requirements before adding container support.
- If justified, provide Docker as an optional deployment method with pinned, compatible runtime dependencies and documented CPU/GPU and host driver requirements. Verify real inference on the supported configuration and preserve the native CLI commands and manifest compatibility.
- Mount original photos read-only, persist model weights and job outputs in host directories, and ensure generated files remain writable by the host user. Keep model downloads explicit and offline processing available inside the container.

Docker support is a deployment enhancement for 0.4.0 or a later release. Reassess its priority when the local models and target hardware are known. It is outside the mandatory 0.4.0 release criteria.

## 4. Proposed CLI contract

The following commands describe the intended interface, not executable features of v0.3.0. Confirm names and options against the implementation before documenting them as released.

```bash
ultimate-ai-upscaler download-model --help
ultimate-ai-upscaler run sources/photo.bmp --engine local-ai --passes 2 --long-edge 8192 --out runs/upscale
ultimate-ai-upscaler restore sources/photo.bmp --profile reconstruct --engine local-ai --out runs/repair
ultimate-ai-upscaler restore sources/photo.bmp --profile portrait --engine local-ai --out runs/portrait
ultimate-ai-upscaler restore runs/repair/final.png --profile vintage --engine local-ai --era 1980s --out runs/color
ultimate-ai-upscaler resume runs/color
```

Design the mask, face-region, model and strength options during P0–P3. Existing CLI options, default workflow, manifest semantics and the `python -m flowers_upscale` entry point must continue to work. Existing model hashes must remain versioned. Use a new manifest schema with backward reading if the state format must change.

## 5. Quality, privacy and measurement

- Keep model weights, private scans, run artifacts and local configuration ignored by Git. Group private photo outputs under `sources/upscaled/<stem>/` with a new directory for each variant. Use synthetic or appropriately licensed public fixtures for anything shared.
- Offline processing must not send images, references or credentials over the network. Explicit model downloads are the only new network access required; external editing remains user-controlled.
- Benchmark each selected model independently on its supported device. Record model dimensions, runtime, peak memory, actual scale and output quality at native size and 100%. Do not claim parity with cloud models without a matched comparison.
- Test small portraits (around 177 × 269 px), high-resolution scans, partial image loss and faint scratches. Use comparison crops with identical framing, include a Lanczos/OpenCV baseline, and inspect preserved regions. Synthetic bench images and mocked model outputs must be identified as such.
- Use bounded-memory tile processing, actionable failures and repeatable settings. A successful PNG export alone is insufficient evidence that a model recovered useful detail.

## 6. Verification and release criteria

Each implementation task must preserve the existing test suite. Add focused tests for model registry/download validation, CPU inference (optional when weights are absent), native scale and tile blending, masks, face region geometry, external fallback, state transitions, retries, and compatibility with prior manifests. CI must remain offline with no model downloads and continue to build/install the wheel on Python 3.10 and 3.14.

Run from the repository root:

```bash
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
.venv/bin/python -m pip wheel --no-deps --wheel-dir dist .
.venv/bin/python -m flowers_upscale --help
```

Run at least one real, documented inference smoke test per new local capability before marking it complete. If a candidate cannot run in the target environment, report the concrete blocker and select another compatible candidate, or clearly defer the capability for discussion with the maintainer. Report skipped tests and resource limitations honestly.

Update README.md, docs/restoration.md, AGENTS.md, CONTRIBUTING.md and requirements-tested.txt as applicable. Update the package version to 0.4.0 only when the release scope is complete and verified. Prepare a focused PR for each milestone or a reviewed release PR, depending on size. Publication and merge require the maintainer's instruction.

## 7. Handoff to a fresh agent

Suggested initial prompt:

> You are working on Ultimate AI upscaler. Read AGENTS.md and docs/roadmap-0.4.0.md, inspect the current repository and implement 0.4.0 in priority order. Start with model compatibility and licensing research in P0, then implement and test each accepted local capability. Keep existing external workflows and prior manifests compatible. Use synthetic fixtures, preserve original photos and avoid implicit downloads. Report model choices, actual inference results, resource requirements and any blocked requirements. Keep the documentation and progress notes current.

### Progress checklist

- [ ] P0: select and validate compatible models; shared model support.
- [ ] P1: local super-resolution and adaptive tiles.
- [ ] P2: local masked reconstruction.
- [ ] P3: local face restoration.
- [ ] P4: verified composition of local and external stages.
- [ ] Full regression suite, optional real-model smoke tests, wheel and CI.
- [ ] Final documentation, dependency records and version 0.4.0.
