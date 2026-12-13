# Contributing

## Scope

Open an issue before changing the model I/O contract, quantization recipe, or training dataset. Small fixes, documentation updates, and tests can go straight to a pull request.

## Prerequisites and verification

- **CPU inference and tests:** Python 3.12 with `requirements.txt` installed (see [Quickstart](README.md#quickstart)).
- **Evaluator coverage:** Install `pycocotools==2.0.11` and `onnx==1.23.2` before running `unittest` so `test_accuracy.py` executes rather than skipping.
- **Training (`training/train.py`):** Requires a separate CUDA environment with PyTorch, the inference dependencies, Ultralytics `8.4.165`, PyYAML, and ONNX `1.23.2`.

Run local verification before opening a PR:

```sh
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python -m unittest -q
```

Run `python training/complexity.py --check benchmarks/complexity.json` after graph changes. Follow [the comparison protocol](docs/BENCHMARKS.md) for new measurements.

Run the staged-diff privacy and hygiene checks in [AGENTS.md](AGENTS.md) before committing. Follow [Detection accuracy](README.md#detection-accuracy) to regenerate metrics for a release.

## Model weights, benchmarks, and documentation

- Run [vrp_eval.py](vrp_eval.py) with the VRP COCO test ZIP after VRP weight changes. Verify the [test report](benchmarks/vrp-test.json) against each model digest. Regenerate the full manifest with `shasum -a 256 models/*.onnx > SHA256SUMS` after packaging.
- Use synthetic fixtures in `test_detect.py` and `test_accuracy.py`; never commit or attach private images, dataset archives, or raw `.pt` checkpoints.
- When updating weights or preprocessing, regenerate [SHA256SUMS](SHA256SUMS), evaluate all four CMU exports (`256`/`320` × `int8`/`fp32`) on `--split valid` (never tune thresholds on `--split test`), and document data provenance, redistribution terms, and calibration split details.
- **Dual-host documentation parity:** Whenever weights, metrics, CLI flags, or limitations change, update both [README.md](README.md) (GitHub developer launchpad; no YAML frontmatter, relative links) and [docs/MODEL_CARD.md](docs/MODEL_CARD.md) (Hugging Face Hub model card uploaded as HF `README.md`; HF-compliant YAML frontmatter including the `onnx` tag and absolute GitHub URLs).
- **Reporting discipline:** Report exact sample counts and exact 95% Clopper-Pearson binomial confidence intervals for small-sample recall, keep full external dataset results separate from exploratory subgroups, and describe empirical cutoff behavior without claiming unverified causes.

## AI-assisted contributions and licensing

Read [AGENTS.md](AGENTS.md) and [ARCHITECTURE.md](ARCHITECTURE.md) before making changes, including for AI-assisted work. Keep PR descriptions accurate to the commands actually run, any skipped checks, and any changes in latency or detection counts.

All contributions are licensed under [GNU AGPL v3](LICENSE) (consistent with Ultralytics YOLOv8n).
