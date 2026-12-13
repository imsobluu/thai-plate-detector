# Agent guide

## Commands

### Fast iteration
- **PREFER** Python 3.12 inside a local `.venv` with `requirements.txt` installed.
- Run `python -m unittest discover -s tests -t . -q` after each edit.

### Full verification gate
- **ALWAYS** verify all 12 shipped model digests before finishing:
  - Linux: `sha256sum -c SHA256SUMS`
  - macOS: `shasum -a 256 -c SHA256SUMS`
- **ALWAYS** run `python -m unittest discover -s tests -t . -q` (with `pycocotools==2.0.11` and `onnx==1.23.2` installed when changing evaluators, complexity tools, or VRP training/quantization scripts so optional suites execute rather than skipping).
- **ALWAYS** verify static complexity reports after graph or weight changes:
  - `python training/complexity.py --check benchmarks/results/complexity.json`
  - `python training/complexity.py --family vrp --check benchmarks/results/vrp-complexity.json`
- **ALWAYS** verify generated documentation consistency, links, HF Model Card frontmatter, and checksum parity:
  - `python scripts/generate_docs.py --check`
  - `python scripts/validate_docs.py --require-hf --check-checksums`
- For detector, preprocessing, or weight changes, evaluate all four CMU exports (`python -m evaluation benchmark ... --split valid` and `python -m evaluation accuracy ...`) and all eight VRP exports (`python -m evaluation vrp-eval /path/to/test.zip`, plus `vrp-curves` when operating curves change), preserving the `plate-320-int8` default.
- **AVOID** using `--split test` (or VRP `test.zip`) to tune confidence thresholds or hyperparameters.

## Repository layout

- `detect.py` — Standalone CPU-only inference module (`session`, `overlap`, `detect`) and CLI supporting `family="cmu"` (`256`, `320`) and `family="vrp"` (`256`, `320`, `480`, `640`) across `int8` and `fp32` (12 exports total from 6 trained checkpoints). Depends only on `requirements.txt`, `models/*.onnx`, and `SHA256SUMS`.
- `evaluation/` — Unified evaluation package and CLI (`python -m evaluation`): `accuracy.py`, `audit.py`, `benchmark.py`, `compare.py`, `compare_reference.py`, `external.py`, `sensitivity.py`, `summarize_comparison.py`, `summarize_reference.py`, `transfer.py`, `vrp_curves.py`, `vrp_eval.py`, container scripts (`run_reference.sh`, `run_comparison.sh`, `run_transfer.sh`), and `evaluation/plots/` (`plot_comparison.py`, `plot_reference.py`, `plot_vrp_charts.py`).
- `tests/` — `unittest` suites (`test_detect.py`, `test_accuracy.py`, `test_compare.py`, `test_complexity.py`, `test_evaluation_cli.py`, `test_external.py`, `test_reference.py`, `test_reports.py`, `test_vrp_curves.py`, `test_vrp_training.py`).
- `models/` & `SHA256SUMS` — 12 shipped ONNX exports (`plate-{256,320}-{int8,fp32}.onnx`, `vrp-{256,320,480,640}-{int8,fp32}.onnx`) verified against a single `SHA256SUMS` manifest.
- `benchmarks/results/` — Active committed JSON evaluation and provenance reports (`accuracy.json`, `audit.json`, `complexity.json`, `environment.json`, `external.json`, `packaging.json`, `reference.json`, `vrp-complexity.json`, `vrp-curves.json`, `vrp-packaging.json`, `vrp-test.json`).
- `benchmarks/historical/` — Historical CMU baseline, latency, and cutoff-sweep JSON reports (`comparison.json`, `precision.json`, `results.json`, `sensitivity.json`, `transfer.json`).
- `scripts/` — Deterministic documentation generator (`generate_docs.py` supporting `--check`) and documentation/link/HF-card/checksum validator (`validate_docs.py`).
- `training/` — Isolated training, quantization, complexity, environment, and packaging tools (`train.py`, `train_vrp.py`, `quantize_vrp.py`, `complexity.py`, `environment.py`, `package.py`, `requirements.txt`) plus epoch CSV logs (`256.csv`, `320.csv`, `vrp-{256,320,480,640}.csv`). Keep completely decoupled from runtime inference.
- `docs/` — Hugging Face model card (`MODEL_CARD.md`, uploaded verbatim as HF `README.md`), full benchmark reference (`BENCHMARKS.md`), shared CMU-52 timing & RT-DETR report (`REFERENCE.md`), and SVG figures (`overview.svg`, `vrp-pr.svg`, `reference.svg`, `comparison.svg`, `recall.svg`).
- `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `AGENTS.md`, `CLAUDE.md` (`@AGENTS.md`) — GitHub overview, architecture, contributor contract, and coding-agent guide.
- `.github/workflows/ci.yml` — Automated CI verifying checksums, unit tests, static complexity, docs consistency, and links.
- `requirements.txt` — Pinned CPU inference dependencies (`numpy`, `onnxruntime`, `Pillow`).

Keep imports acyclic. `evaluation/` and `tests/` may depend on `detect.py`; `detect.py` depends only on `models/` and `SHA256SUMS`; `scripts/` depends only on stdlib + `PyYAML` (plus optional `huggingface_hub` in `validate_docs.py`). **NEVER** import `training/` or CUDA/PyTorch/Ultralytics dependencies into inference code or `requirements.txt`.

## Hard invariants

1. **Runtime isolation:** Keep CPU inference (`detect.py`, `requirements.txt`) completely decoupled from `training/`, CUDA, PyTorch, Ultralytics, `onnx`, and `pycocotools`.
2. **Digest & ORT determinism:** `detect.session()` must verify `SHA256SUMS` before creating an `InferenceSession` and enforce single-threaded CPU execution (`CPUExecutionProvider`, `intra_op = inter_op = 1`, `ORT_SEQUENTIAL`, `allow_spinning = 0`). **ALWAYS** regenerate `SHA256SUMS` across all 12 files whenever any `models/*.onnx` file changes.
3. **Preprocessing & output contract:** **NEVER** silently change input layout (`float32` NCHW `[1, 3, S, S]` scaled by `1/255`), centered RGB `(114, 114, 114)` bilinear letterboxing, `output0` shape/finiteness validation (`N = 1344, 2100, 4725, 8400` for `S = 256, 320, 480, 640`), zero-area box filtering, IoU `0.45` NMS, default `3`-box cap (`max_detections` `1..100` in Python), label ID `0`, or the EXIF boundary (CLI applies `ImageOps.exif_transpose`; Python `detect()` expects an already oriented `PIL.Image`). Check both wide and tall images across all 12 exports.
4. **Generated docs & dual-host parity:** **NEVER** hand-edit `<!-- BEGIN GENERATED: ... -->` blocks or `docs/MODEL_CARD.md` YAML frontmatter (`model-index`). Regenerate them via `python scripts/generate_docs.py` whenever benchmark JSONs change, and verify with `python scripts/generate_docs.py --check` and `python scripts/validate_docs.py --require-hf --check-checksums`. Preserve `README.md` without YAML frontmatter, preserve `CLAUDE.md` (`@AGENTS.md`), and keep `docs/MODEL_CARD.md` free of relative file paths with direct Hugging Face `resolve/main/models/...` download URLs for all 12 exports. `.gitattributes` keeps `*.onnx` as regular Git binary blobs for GitHub; Hugging Face mirrors store all six FP32 exports (`> 10 MiB`) via Git LFS/Xet.
5. **Dataset, calibration & reporting discipline:** Keep `test` splits strictly out of training, INT8 calibration, and threshold tuning. Document dataset source, license, and calibration split for any new training data or weights. Report full evaluation splits separately from exploratory subgroups, state training-split overlap explicitly (in-domain vs. transfer/zero-shot), keep timing protocols separate (using `benchmarks/results/reference.json` for unified 12-export + RT-DETRv2 latency/RSS), include exact sample sizes and exact 95% Clopper-Pearson recall CIs for small splits, keep public docs free of private/unpublished field evaluations, and never fabricate unmeasured results.
6. **VRP training & quantization staging paths:** Keep `training/train_vrp.py` (`prepare`, `train`) writing to `--work-dir runs/vrp` (dataset in `runs/vrp/vrp`, raw FP32 exports in `runs/vrp/outputs`) and `training/quantize_vrp.py quantize` reading `--vrp-dir runs/vrp/vrp --fp32-dir runs/vrp/outputs` into a staging directory (`--output-dir runs/vrp-staged/models --sha256sums runs/vrp-staged/SHA256SUMS`). Use `--verify-vrp-packaging benchmarks/results/vrp-packaging.json` only when verifying original pre-packaging VRP exports.

## Repo hygiene & anti-leakage

**NEVER** commit `runs/`, `data/`, `.venv/`, `.env*`, `.cache/`, source or private images (`*.jpg`, `*.jpeg`, `*.png`, `*.webp`), dataset archives (`*.zip`), raw checkpoints (`*.pt`), third-party baseline binaries (`*.ort` or external `*.onnx`), private/unpublished evaluation reports, credentials, personal emails, or personal home paths. Run these checks before committing and investigate any matches:

```sh
git diff --cached --check
git diff --cached --name-status | grep -iE '\.(jpe?g|png|webp|zip|pt|ort)$|(^|[[:space:]])(\.env|runs/|data/|\.venv/)' || true
git diff --cached | grep -nE '/(Users|home)/|[A-Za-z]:\\Users\\|gh[pousr]_|github_pat_|hf_[[:alnum:]]{20}|sk-|AIza|BEGIN .* PRIVATE KEY|[B]earer ' || true
```
