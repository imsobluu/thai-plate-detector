# Contributing

## Scope

Open an issue before changing the model I/O contract, quantization recipe, or training dataset. Small fixes, documentation updates, and tests can go straight to a pull request.

## Prerequisites and verification

- **CPU inference and tests:** Python 3.12 with [`requirements.txt`](requirements.txt) installed (see [Quickstart](README.md#quickstart)).
- **Evaluator and metadata coverage:** Install `pycocotools==2.0.11` and `onnx==1.23.2` before running `unittest` so optional accuracy, complexity, and VRP training/quantization tests execute rather than skipping. When editing [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), validate YAML frontmatter and `model-index` entries with `PyYAML` and `huggingface_hub`.
- **Training (`training/train.py`, `training/train_vrp.py`):** Requires a separate CUDA environment with [`training/requirements.txt`](training/requirements.txt) (PyTorch, inference dependencies, Ultralytics `8.4.165`, PyYAML, and ONNX `1.23.2`). CPU quantization and metadata stamping (`training/quantize_vrp.py`, `training/package.py`) require the inference dependencies plus `onnx==1.23.2`.

Run local verification before opening a pull request:

```sh
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python -m unittest -q
python training/complexity.py --check benchmarks/complexity.json
python training/complexity.py --family vrp --check benchmarks/vrp-complexity.json
```

Follow [`docs/REFERENCE.md`](docs/REFERENCE.md) for shared 12-export + RT-DETRv2 timing runs and [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for two-pass YOLOv9-T comparisons and external overlap audits.

Run the staged-diff privacy and hygiene checks in [`AGENTS.md`](AGENTS.md) before committing. Follow [Detection accuracy](README.md#detection-accuracy) to regenerate evaluation reports for a release.

## Model weights, benchmarks, and documentation

- **Verification across all 12 exports:** When updating weights or preprocessing, regenerate [`SHA256SUMS`](SHA256SUMS) across all twelve `models/*.onnx` files (`shasum -a 256 models/*.onnx > SHA256SUMS`), evaluate all four CMU exports (`256`/`320` × `int8`/`fp32`) on `--split valid`, run [`vrp_eval.py`](vrp_eval.py) (and [`vrp_curves.py`](vrp_curves.py) when operating curves change) across all eight VRP exports (`256`/`320`/`480`/`640` × `int8`/`fp32`) against the VRP COCO test archive, and verify `benchmarks/vrp-test.json` and `benchmarks/vrp-packaging.json` against model digests. Never tune thresholds or hyperparameters on `test` splits.
- **VRP rebuild staging paths:** Run `training/train_vrp.py prepare` and `training/train_vrp.py train` with `--work-dir runs/vrp`, then run `training/quantize_vrp.py quantize --vrp-dir runs/vrp/vrp --fp32-dir runs/vrp/outputs --output-dir runs/vrp-staged/models --sha256sums runs/vrp-staged/SHA256SUMS`. Pass `--verify-vrp-packaging benchmarks/vrp-packaging.json` only when verifying original pre-packaging VRP exports.
- **Fixtures and privacy:** Use synthetic fixtures in unit tests (`test_detect.py`, `test_accuracy.py`, `test_compare.py`, `test_complexity.py`, `test_external.py`, `test_reference.py`, `test_vrp_training.py`). Never commit or attach private images, dataset archives, third-party baseline weights, or raw `.pt` checkpoints.
- **Dual-host documentation parity:** Whenever weights, metrics, CLI flags, or limitations change, update both [`README.md`](README.md) (GitHub technical repository overview; no YAML frontmatter, relative links) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) (Hugging Face Hub model card uploaded verbatim as HF `README.md`; validated HF YAML frontmatter with the `onnx` tag and `model-index` evaluation entries for all 12 exports, direct `https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/...` download links, zero relative file paths, and functional anchors). Keep all six FP32 exports (`models/*-fp32.onnx`, each `> 10 MiB`) tracked via Git LFS/Xet on Hugging Face mirrors.
- **Reporting discipline:** Report exact sample counts and exact 95% Clopper-Pearson binomial confidence intervals for small-sample recall, keep full external dataset results separate from exploratory subgroups, state training-split overlap explicitly (in-domain vs. transfer/zero-shot), keep timing protocols separate (using `benchmarks/reference.json` for unified latency and peak RSS across all 12 exports), and describe empirical cutoff behavior without claiming unverified causes.

## AI-assisted contributions and licensing

Read [`AGENTS.md`](AGENTS.md) and [`ARCHITECTURE.md`](ARCHITECTURE.md) before making changes, including for AI-assisted work. Keep pull request descriptions accurate to the commands actually run, any skipped checks, and any changes in latency or detection counts.

All contributions are licensed under [GNU AGPL v3](LICENSE) (consistent with Ultralytics YOLOv8n).
