#!/bin/sh
set -eu
# Run from the checkout root. Supply an absolute directory containing cmu.zip,
# coco128.zip and the two pinned end-to-end ONNX baselines (256/384.onnx).
data=${1:?supply a benchmark data directory}
out=${2:?supply a new output directory}
mkdir "$out"
run() {
  docker run --rm --network none --cpus=0.5 --memory=512m --memory-swap=512m \
    -v "$PWD:/repo:ro" -v "$data:/data:ro" -w /repo \
    --entrypoint python "${IMAGE:-plate-comparison}" -B -m evaluation compare "$@"
}
for m in 320-int8 320-fp32 256-int8 256-fp32 256-v9 384-v9; do
  run "$m" --full > "$out/$m.1.json"
done
for m in 384-v9 256-v9 256-fp32 256-int8 320-fp32 320-int8; do
  run "$m" > "$out/$m.2.json"
done
python -m evaluation summarize-comparison "$out" "$data/cmu.zip"
