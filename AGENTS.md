# Agent guide

## Commands

### Fast iteration
- **PREFER** Python 3.12 inside a local `.venv` with `requirements.txt` installed.
- Run `python -m unittest -q` after each edit.

### Full verification gate
- **ALWAYS** verify shipped model digests before finishing:
  - Linux: `sha256sum -c SHA256SUMS`
  - macOS: `shasum -a 256 -c SHA256SUMS`
- **ALWAYS** run `python -m unittest -q`.
- For detector, preprocessing, or weight changes, run [evaluation](README.md#evaluation-and-training) (`benchmark.py --split valid`) across **all four exports** (`256` and `320`, both `int8` and `fp32`).
- **AVOID** using `--split test` to tune confidence thresholds or hyperparameters.

## Repository layout

- `detect.py` — Standalone CPU-only inference module (`session`, `overlap`, `detect`) and CLI. Depends only on `requirements.txt`, `models/*.onnx`, and `SHA256SUMS`.
- `benchmark.py` — Single-split ZIP evaluation and latency CLI. Imports `detect.py`.
- `accuracy.py` imports `benchmark.py` and `detect.py`. Install `pycocotools==2.0.11` to run it and `test_accuracy.py`. Keep this dependency out of inference.
- `test_detect.py` — `unittest` suite checking all four ONNX sessions and synthetic letterbox/NMS behavior. Imports `detect.py`.
- `models/` & `SHA256SUMS` — Four shipped ONNX exports (`plate-{256,320}-{int8,fp32}.onnx`) and their SHA-256 manifest.
- `benchmarks/` — Committed evaluation reports (`accuracy.json` for COCO and fixed-cutoff metrics, `precision.json` for timings, `results.json` for earlier INT8 single/paired trials and validation cutoff sweeps).
- `training/` — CUDA fine-tuning and static INT8 QDQ pipeline (`train.py`) plus epoch metrics (`256.csv`, `320.csv`).
- `requirements.txt` — Pinned CPU inference dependencies (`numpy`, `onnxruntime`, `Pillow`).

Keep dependencies strictly acyclic: `benchmark.py` and `test_detect.py` depend on `detect.py`; `detect.py` depends only on `models/` and `SHA256SUMS`. **NEVER** import `training/` or CUDA/PyTorch/Ultralytics dependencies into inference code or `requirements.txt`.

## Hard invariants

1. **Runtime isolation:** Keep CPU inference (`detect.py`, `benchmark.py`, `requirements.txt`) completely decoupled from training and CUDA.
2. **Digest & ORT determinism:** `detect.session()` must verify `SHA256SUMS` before creating an `InferenceSession` and enforce single-threaded CPU execution (`CPUExecutionProvider`, `intra_op = inter_op = 1`, `ORT_SEQUENTIAL`, `allow_spinning = 0`). **ALWAYS** regenerate `SHA256SUMS` whenever any `models/*.onnx` file changes.
3. **Preprocessing & output contract:** **NEVER** silently change input layout (`float32` NCHW `[1, 3, S, S]` scaled by `1/255`), centered RGB `(114, 114, 114)` bilinear letterboxing, `output0` shape/finiteness validation, zero-area box filtering, IoU `0.45` NMS, default 3-box cap, label ID `0`, or the EXIF boundary (CLI applies `ImageOps.exif_transpose`; Python `detect()` expects an already oriented `PIL.Image`). Check both wide and tall images across all four exports (`256`/`320` × `int8`/`fp32`).
4. **Dataset & calibration boundaries:** Keep the `test` split out of training and INT8 calibration. Document dataset source, license, and calibration split for any new training data or weights.
5. **Dual-host parity:** `.gitattributes` stores `*.onnx` as regular Git binary blobs for GitHub; Hugging Face mirrors require Git LFS/Xet for files >10 MiB (`models/plate-*-fp32.onnx`) and must mirror linked docs, reports, and `SHA256SUMS` so relative links resolve.

## Repo hygiene & anti-leakage

**NEVER** commit `runs/`, `data/`, `.venv/`, `.env*`, `.cache/`, source or private images (`*.jpg`, `*.jpeg`, `*.png`, `*.webp`), dataset archives (`*.zip`), raw checkpoints (`*.pt`), credentials, or personal home paths. Run these checks before committing and investigate any matches:

```sh
git diff --cached --check
git diff --cached --name-status | grep -iE '\.(jpe?g|png|webp|zip|pt)$|(^|[[:space:]])(\.env|runs/|data/|\.venv/)' || true
git diff --cached | grep -nE '/(Users|home)/|[A-Za-z]:\\Users\\|gh[pousr]_|github_pat_|hf_[[:alnum:]]{20}|sk-|AIza|BEGIN .* PRIVATE KEY|[B]earer ' || true
```
