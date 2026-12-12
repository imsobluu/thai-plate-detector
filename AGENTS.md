# Agent guide

## Fast iteration
PREFER Python 3.12 and a local virtual environment. Run `python -m unittest -q` after each change.

## Full verification
ALWAYS run `shasum -a 256 -c SHA256SUMS` and `python -m unittest -q`. For detector changes, run [evaluation](README.md#evaluation-and-training) for both sizes. AVOID using the test set to select thresholds.

## Boundaries
1. The benchmark imports detect.py. Keep the runtime independent of training and CUDA.
2. NEVER change tensor order, scale, label IDs or NMS silently. Check wide and tall images.
3. Keep the test split out of calibration. Document new data sources and licenses.
4. NEVER commit source photos, real identifiers, private paths, credentials or raw checkpoints. Check staged changes with `git diff --cached --check` and `git diff --cached | grep -nE '/(Users|home)/|gh[pousr]_|hf_[[:alnum:]]{20}|[B]earer '`. Investigate matches before publishing.
