# Contributing

## Scope

Open an issue before changing the model I/O contract, quantization recipe, or training dataset. Small fixes, documentation updates, and tests can go straight to a pull request.

## Prerequisites and verification

- **CPU inference and tests:** Python 3.12 with [`requirements.txt`](requirements.txt) installed (see [Quickstart](README.md#quickstart)).
- **Evaluator, complexity, and docs validation coverage:** Install `pycocotools==2.0.11`, `onnx==1.23.2`, `PyYAML`, and `huggingface_hub` so optional unit tests execute rather than skipping and documentation checks run completely.
- **Training (`training/train.py`, `training/train_vrp.py`):** Requires a separate CUDA environment with [`training/requirements.txt`](training/requirements.txt) (PyTorch `2.14.1`, inference dependencies, Ultralytics `8.4.165`, PyYAML, and ONNX `1.23.2`). CPU quantization and metadata stamping (`training/quantize_vrp.py`, `training/package.py`) require the inference dependencies plus `onnx==1.23.2`.

Run local verification (mirroring [`.github/workflows/ci.yml`](.github/workflows/ci.yml)) before opening a pull request:

```sh
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python -m unittest discover -s tests -t . -q
python training/complexity.py --check benchmarks/results/complexity.json
python training/complexity.py --family vrp --check benchmarks/results/vrp-complexity.json
python scripts/generate_docs.py --check
python scripts/validate_docs.py --require-hf --check-checksums
```

Follow [`docs/REFERENCE.md`](docs/REFERENCE.md) for shared 12-export + RT-DETRv2 timing runs and [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for evaluation suites, overlap audits, and historical baselines. Run the staged-diff privacy and hygiene checks in [`AGENTS.md`](AGENTS.md) before committing.

## Model weights, benchmarks, and documentation

- **Verification across all 12 exports:** When updating weights or preprocessing, regenerate [`SHA256SUMS`](SHA256SUMS) across all 12 `models/*.onnx` files (`shasum -a 256 models/*.onnx > SHA256SUMS`), evaluate all four CMU exports (`python -m evaluation benchmark ... --split valid` and `python -m evaluation accuracy ...`) and all eight VRP exports (`python -m evaluation vrp-eval /path/to/test.zip`, plus `vrp-curves` when curves change), and verify `benchmarks/results/vrp-test.json` and `benchmarks/results/vrp-packaging.json` against model digests. Never tune thresholds or hyperparameters on `test` splits.
- **VRP rebuild staging paths:** Run `training/train_vrp.py prepare` and `training/train_vrp.py train` with `--work-dir runs/vrp`, then run `training/quantize_vrp.py quantize --vrp-dir runs/vrp/vrp --fp32-dir runs/vrp/outputs --output-dir runs/vrp-staged/models --sha256sums runs/vrp-staged/SHA256SUMS`. Pass `--verify-vrp-packaging benchmarks/results/vrp-packaging.json` only when verifying original pre-packaging VRP exports.
- **Fixtures and privacy:** Use synthetic fixtures in unit tests under [`tests/`](tests/). Never commit or attach private images, dataset archives, private/unpublished field evaluations, third-party baseline weights, or raw `.pt` checkpoints.
- **Generated documentation & dual-host parity:** Never hand-edit `<!-- BEGIN GENERATED: ... -->` blocks or the YAML `model-index` in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). Update the committed JSON reports under [`benchmarks/results/`](benchmarks/results/) (or [`benchmarks/historical/`](benchmarks/historical/)), run `python scripts/generate_docs.py`, and verify with `python scripts/generate_docs.py --check` and `python scripts/validate_docs.py --require-hf --check-checksums`. Keep [`README.md`](README.md) free of YAML frontmatter, preserve [`CLAUDE.md`](CLAUDE.md), keep `docs/MODEL_CARD.md` free of relative file paths with direct `https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/...` download links, and keep all six FP32 exports (`> 10 MiB`) tracked via Git LFS/Xet on Hugging Face mirrors.
- **Reporting discipline:** Report exact sample counts and exact 95% Clopper-Pearson binomial confidence intervals for small-sample recall, keep full external dataset results separate from exploratory subgroups, state training-split overlap explicitly (in-domain vs. transfer/zero-shot), keep timing protocols separate (using `benchmarks/results/reference.json` for unified latency and peak RSS across all 12 exports), and describe empirical cutoff behavior without claiming unverified causes.

## AI-assisted contributions and licensing

Read [`AGENTS.md`](AGENTS.md) and [`ARCHITECTURE.md`](ARCHITECTURE.md) before making changes, including for AI-assisted work. Keep pull request descriptions accurate to the commands actually run, any skipped checks, and any changes in latency or detection counts.

All contributions are licensed under [GNU AGPL v3](LICENSE) (consistent with Ultralytics YOLOv8n).
