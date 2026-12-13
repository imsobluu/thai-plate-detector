# Agent guide

## Commands

### Fast iteration
- **PREFER** Python 3.12 inside a local `.venv` with `requirements.txt` installed.
- Run `python -m unittest -q` after each edit.

### Full verification gate
- **ALWAYS** verify all twelve shipped model digests before finishing:
  - Linux: `sha256sum -c SHA256SUMS`
  - macOS: `shasum -a 256 -c SHA256SUMS`
- **ALWAYS** run `python -m unittest -q` (with `pycocotools==2.0.11` and `onnx==1.23.2` installed when changing evaluators, complexity tools, or VRP training/quantization scripts so optional suites execute rather than skipping).
- **ALWAYS** verify static complexity reports after graph or weight changes:
  - `python training/complexity.py --check benchmarks/complexity.json`
  - `python training/complexity.py --family vrp --check benchmarks/vrp-complexity.json`
- For detector, preprocessing, or weight changes, evaluate all four CMU exports (`benchmark.py --split valid` and `accuracy.py` across `256`/`320` × `int8`/`fp32`) and all eight VRP exports (`vrp_eval.py /path/to/test.zip`, plus `vrp_curves.py` when curves change), preserving the CMU 320 INT8 default.
- When editing `docs/MODEL_CARD.md`, validate YAML frontmatter and `model-index` entries across all 12 exports with `huggingface_hub.ModelCard` and confirm zero relative file paths and direct `https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/...` model download URLs.
- **AVOID** using `--split test` (or VRP `test.zip`) to tune confidence thresholds or hyperparameters.

## Repository layout

- `detect.py` — Standalone CPU-only inference module (`session`, `overlap`, `detect`) and CLI supporting `family="cmu"` (`256`, `320`) and `family="vrp"` (`256`, `320`, `480`, `640`) across `int8` and `fp32` (12 exports total, derived from 6 trained checkpoints). Depends only on `requirements.txt`, `models/*.onnx`, and `SHA256SUMS`.
- `benchmark.py` — Single-split ZIP evaluation and latency CLI. Imports `detect.py`.
- `accuracy.py` — COCO box AP/AR and fixed-cutoff precision/recall/F1 evaluator for CMU v1. Imports `benchmark.py` and `detect.py`. Requires `pycocotools==2.0.11` (keep `pycocotools` out of `requirements.txt`).
- `vrp_eval.py` — Evaluates all eight VRP exports on the pinned VRP COCO test archive via `external.py` and `detect.py`.
- `vrp_curves.py` — Computes IoU `≥ 0.50` precision–recall curves and descriptive multi-cutoff sweeps across all eight VRP exports (`benchmarks/vrp-curves.json`), cross-checking exact `0.05` counts against `benchmarks/vrp-test.json`.
- `external.py`, `audit.py`, `sensitivity.py` — External COCO/YOLO evaluation (`external.json`), split-overlap and geometry audit (`audit.json`), and AU overlap exclusion sensitivity (`sensitivity.json`).
- `compare_reference.py`, `run_reference.sh`, `summarize_reference.py`, `plot_reference.py` — Shared 52-image CMU validation container benchmark across all 12 exports and one external RT-DETRv2 FP32 reference (`benchmarks/reference.json`, `docs/REFERENCE.md`, `docs/reference.svg`).
- `compare.py`, `transfer.py`, `run_comparison.sh`, `run_transfer.sh`, `summarize_comparison.py`, `plot_comparison.py` — Two-pass capped Docker comparison and VRP transfer runs for the four CMU exports plus two Open Image Models YOLOv9-T baselines (`benchmarks/comparison.json`, `benchmarks/transfer.json`, `docs/comparison.svg`, `docs/recall.svg`).
- `test_*.py` — `unittest` suites: `test_detect.py` (all 12 ONNX sessions + synthetic letterbox/NMS), `test_accuracy.py`, `test_compare.py`, `test_complexity.py`, `test_external.py`, `test_reference.py`, `test_reports.py`, `test_vrp_training.py`.
- `models/` & `SHA256SUMS` — Twelve shipped ONNX exports: four CMU exports (`plate-{256,320}-{int8,fp32}.onnx`) and eight VRP exports (`vrp-{256,320,480,640}-{int8,fp32}.onnx`) verified against a single `SHA256SUMS` manifest.
- `benchmarks/` — Committed JSON evaluation and provenance reports (`accuracy.json`, `audit.json`, `comparison.json`, `complexity.json`, `environment.json`, `external.json`, `packaging.json`, `precision.json`, `reference.json`, `results.json`, `sensitivity.json`, `transfer.json`, `vrp-complexity.json`, `vrp-curves.json`, `vrp-packaging.json`, `vrp-test.json`).
- `training/` — Isolated training, quantization, complexity, environment, and packaging tools (`train.py`, `train_vrp.py`, `quantize_vrp.py`, `complexity.py`, `environment.py`, `package.py`, `requirements.txt`) plus epoch logs (`256.csv`, `320.csv`, `vrp-{256,320,480,640}.csv`). Keep completely decoupled from runtime inference.
- `README.md` — GitHub technical repository overview (no YAML frontmatter; relative repo links).
- `docs/` — Hugging Face model card (`MODEL_CARD.md`, uploaded verbatim as HF `README.md`), benchmark reports (`BENCHMARKS.md`, `REFERENCE.md`), and SVG figures (`overview.svg`, `vrp-pr.svg`, `reference.svg`, `comparison.svg`, `recall.svg`).
- `ARCHITECTURE.md`, `CONTRIBUTING.md`, `AGENTS.md`, `CLAUDE.md` (`@AGENTS.md`) — System architecture, contributor contract, and coding-agent guide.
- `requirements.txt` — Pinned CPU inference dependencies (`numpy`, `onnxruntime`, `Pillow`).

Keep imports acyclic. `benchmark.py` and `test_detect.py` depend on `detect.py`. `accuracy.py` depends on `benchmark.py` and `detect.py`. `detect.py` depends only on `models/` and `SHA256SUMS`. **NEVER** import `training/` or CUDA/PyTorch/Ultralytics dependencies into inference code or `requirements.txt`.

## Hard invariants

1. **Runtime isolation:** Keep CPU inference (`detect.py`, `benchmark.py`, `requirements.txt`) completely decoupled from `training/`, CUDA, PyTorch, Ultralytics, `onnx`, and `pycocotools`.
2. **Digest & ORT determinism:** `detect.session()` must verify `SHA256SUMS` before creating an `InferenceSession` and enforce single-threaded CPU execution (`CPUExecutionProvider`, `intra_op = inter_op = 1`, `ORT_SEQUENTIAL`, `allow_spinning = 0`). **ALWAYS** regenerate `SHA256SUMS` across all 12 files whenever any `models/*.onnx` file changes.
3. **Preprocessing & output contract:** **NEVER** silently change input layout (`float32` NCHW `[1, 3, S, S]` scaled by `1/255`), centered RGB `(114, 114, 114)` bilinear letterboxing, `output0` shape/finiteness validation (`N = 1344, 2100, 4725, 8400` for `S = 256, 320, 480, 640`), zero-area box filtering, IoU `0.45` NMS, default `3`-box cap (`max_detections` `1..100` in Python), label ID `0`, or the EXIF boundary (CLI applies `ImageOps.exif_transpose`; Python `detect()` expects an already oriented `PIL.Image`). Check both wide and tall images across all 12 exports (all four CMU and all eight VRP exports).
4. **Dataset, calibration & reporting discipline:** Keep `test` splits strictly out of training, INT8 calibration, and threshold tuning. Document dataset source, license, and calibration split for any new training data or weights. Report full evaluation splits separately from exploratory subgroups, state training-split overlap explicitly (in-domain vs. transfer/zero-shot), separate timing protocols (using `benchmarks/reference.json` for unified 12-export + RT-DETRv2 latency/RSS), include exact sample sizes and exact 95% Clopper-Pearson recall CIs for small splits, describe confidence cutoffs empirically without claiming unproven causes, and never fabricate unmeasured results.
5. **Dual-host parity:** `.gitattributes` stores `*.onnx` as regular Git binary blobs for GitHub; Hugging Face mirrors require Git LFS/Xet for all files `> 10 MiB`, covering all six FP32 exports (`models/*-fp32.onnx`). Keep `README.md` (GitHub, no YAML frontmatter, relative links) and `docs/MODEL_CARD.md` (Hugging Face `README.md`, validated HF YAML frontmatter with `onnx` tag and `model-index` entries for all 12 exports, direct `https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/...` model download URLs, zero relative file paths, preserved anchors) synchronized whenever weights, benchmarks, CLI options, or limitations change.
6. **VRP training & quantization staging paths:** Keep `training/train_vrp.py` (`prepare`, `train`) writing to `--work-dir runs/vrp` (dataset in `runs/vrp/vrp`, raw FP32 exports in `runs/vrp/outputs`) and `training/quantize_vrp.py quantize` reading `--vrp-dir runs/vrp/vrp --fp32-dir runs/vrp/outputs` into a staging directory (`--output-dir runs/vrp-staged/models --sha256sums runs/vrp-staged/SHA256SUMS`). Use `--verify-vrp-packaging benchmarks/vrp-packaging.json` only when verifying original pre-packaging VRP exports.

## Repo hygiene & anti-leakage

**NEVER** commit `runs/`, `data/`, `.venv/`, `.env*`, `.cache/`, source or private images (`*.jpg`, `*.jpeg`, `*.png`, `*.webp`), dataset archives (`*.zip`), raw checkpoints (`*.pt`), third-party baseline binaries (`*.ort` or external `*.onnx`), credentials, personal emails, or personal home paths. Run these checks before committing and investigate any matches:

```sh
git diff --cached --check
git diff --cached --name-status | grep -iE '\.(jpe?g|png|webp|zip|pt|ort)$|(^|[[:space:]])(\.env|runs/|data/|\.venv/)' || true
git diff --cached | grep -nE '/(Users|home)/|[A-Za-z]:\\Users\\|gh[pousr]_|github_pat_|hf_[[:alnum:]]{20}|sk-|AIza|BEGIN .* PRIVATE KEY|[B]earer ' || true
```
