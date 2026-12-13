# Agent guide

## Commands

### Fast iteration
- **PREFER** Python 3.12 inside a local `.venv` with `requirements.txt` installed.
- Run `python -m unittest -q` after each edit.

### Full verification gate
- **ALWAYS** verify shipped model digests before finishing:
  - Linux: `sha256sum -c SHA256SUMS`
  - macOS: `shasum -a 256 -c SHA256SUMS`
- **ALWAYS** run `python -m unittest -q` (with `pycocotools==2.0.11` installed when changing `accuracy.py` or evaluation helpers so `test_accuracy.py` runs).
- For detector, preprocessing, or weight changes, run [evaluation](README.md#evaluation-and-training) (`benchmark.py --split valid` and `accuracy.py`) across **all four CMU exports** (`256` and `320`, both `int8` and `fp32`).
- **AVOID** using `--split test` to tune confidence thresholds or hyperparameters.

- Run `python vrp_eval.py /path/to/test.zip` on the VRP test archive for VRP weight or preprocessing changes. Check all eight VRP files, preserve the CMU default and keep private evidence outside Git.

## Repository layout

- `detect.py` — Standalone CPU-only inference module (`session`, `overlap`, `detect`) and CLI. Depends only on `requirements.txt`, `models/*.onnx`, and `SHA256SUMS`.
- `benchmark.py` — Single-split ZIP evaluation and latency CLI. Imports `detect.py`.
- `accuracy.py` — COCO box AP/AR and fixed-cutoff precision/recall/F1 evaluator. Imports `benchmark.py` and `detect.py`. Install `pycocotools==2.0.11` to run it and `test_accuracy.py`; keep `pycocotools` out of `requirements.txt`.
- `vrp_eval.py` evaluates VRP exports via `external.py` and `detect.py`.
- `external.py` applies the accuracy protocol to external archives and reports confidence intervals and AP by size. `audit.py` checks overlap and geometry. Store only anonymous aggregate reports in `benchmarks/`.
- `test_detect.py` — `unittest` suite checking all four ONNX sessions and synthetic letterbox/NMS behavior. Imports `detect.py`.
- `test_accuracy.py` — Optional `unittest` suite for `accuracy.py` metrics (skipped unless `pycocotools` is installed).
- `models/` & `SHA256SUMS` — Four CMU ONNX exports (`plate-{256,320}-{int8,fp32}.onnx`) and eight VRP exports (`vrp-{256,320,480,640}-{int8,fp32}.onnx`) share the SHA-256 manifest.
- `benchmarks/` — Committed evaluation reports (`accuracy.json` for COCO and fixed-cutoff metrics, `precision.json` for container timings and peak RSS, `results.json` for earlier INT8 single/paired trials and validation cutoff sweeps).
- `training/` — CUDA fine-tuning and static INT8 QDQ pipeline (`train.py`) plus epoch metrics (`256.csv`, `320.csv`).
- `README.md` — GitHub developer README (no YAML frontmatter; relative repo links).
- `docs/MODEL_CARD.md` — Hugging Face model card (uploaded verbatim as HF `README.md`), with HF-compliant YAML frontmatter (`onnx` tag) and absolute GitHub URLs for dual-host link parity.
- `ARCHITECTURE.md`, `CONTRIBUTING.md`, `AGENTS.md`, `CLAUDE.md` (`@AGENTS.md`) — System architecture, contributor contract, and coding-agent guide.
- `requirements.txt` — Pinned CPU inference dependencies (`numpy`, `onnxruntime`, `Pillow`).

[Comparison protocol](docs/BENCHMARKS.md) covers the capped Docker runs. `compare.py` and `transfer.py` share the detection adapters. `summarize_comparison.py` pools timing pairs and `plot_comparison.py` renders the two SVGs from the published JSON. Keep all dataset archives and baseline weights outside the repository.

[Training tools](training/) include `complexity.py` for graph analysis, `environment.py` for version capture and `package.py` for metadata and SHA-256 verification. These tools stay separate from runtime inference.

Keep imports acyclic. `benchmark.py` and `test_detect.py` depend on `detect.py`. `accuracy.py` depends on `benchmark.py` and `detect.py`. `detect.py` depends only on `models/` and `SHA256SUMS`. **NEVER** import `training/` or CUDA/PyTorch/Ultralytics dependencies into inference code or `requirements.txt`.

## Hard invariants

1. **Runtime isolation:** Keep CPU inference (`detect.py`, `benchmark.py`, `requirements.txt`) completely decoupled from training, CUDA, and `pycocotools`.
2. **Digest & ORT determinism:** `detect.session()` must verify `SHA256SUMS` before creating an `InferenceSession` and enforce single-threaded CPU execution (`CPUExecutionProvider`, `intra_op = inter_op = 1`, `ORT_SEQUENTIAL`, `allow_spinning = 0`). **ALWAYS** regenerate `SHA256SUMS` whenever any `models/*.onnx` file changes.
3. **Preprocessing & output contract:** **NEVER** silently change input layout (`float32` NCHW `[1, 3, S, S]` scaled by `1/255`), centered RGB `(114, 114, 114)` bilinear letterboxing, `output0` shape/finiteness validation, zero-area box filtering, IoU `0.45` NMS, default `3`-box cap (`max_detections` `1..100` in Python), label ID `0`, or the EXIF boundary (CLI applies `ImageOps.exif_transpose`; Python `detect()` expects an already oriented `PIL.Image`). Check both wide and tall images across all four CMU exports (`256`/`320` × `int8`/`fp32`).
4. **Dataset, calibration & reporting discipline:** Keep the `test` split strictly out of training, INT8 calibration, and threshold tuning. Document dataset source, license, and calibration split for any new training data or weights. Report full evaluation splits separately from exploratory subgroups, include exact sample sizes and exact 95% Clopper-Pearson recall CIs for small splits, and describe confidence cutoffs empirically without claiming unproven causes.
5. **Dual-host parity:** `.gitattributes` stores `*.onnx` as regular Git binary blobs for GitHub; Hugging Face mirrors require Git LFS/Xet for files `> 10 MiB` (`models/plate-*-fp32.onnx`). Keep `README.md` (GitHub, no YAML frontmatter, relative links) and `docs/MODEL_CARD.md` (Hugging Face `README.md`, compliant YAML frontmatter with `onnx` tag, absolute GitHub URLs) synchronized whenever weights, benchmarks, CLI options, or limitations change.

## Repo hygiene & anti-leakage

**NEVER** commit `runs/`, `data/`, `.venv/`, `.env*`, `.cache/`, source or private images (`*.jpg`, `*.jpeg`, `*.png`, `*.webp`), dataset archives (`*.zip`), raw checkpoints (`*.pt`), credentials, personal emails, or personal home paths. Run these checks before committing and investigate any matches:

```sh
git diff --cached --check
git diff --cached --name-status | grep -iE '\.(jpe?g|png|webp|zip|pt)$|(^|[[:space:]])(\.env|runs/|data/|\.venv/)' || true
git diff --cached | grep -nE '/(Users|home)/|[A-Za-z]:\\Users\\|gh[pousr]_|github_pat_|hf_[[:alnum:]]{20}|sk-|AIza|BEGIN .* PRIVATE KEY|[B]earer ' || true
```
