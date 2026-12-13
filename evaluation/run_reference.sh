#!/bin/sh
set -eu
# Run from checkout root. Use absolute paths for both input files.
archive=${1:?CMU v1 ZIP}
reference=${2:?portable model.ort}
out=${3:?output directory}
mkdir -p "$out"
for key in rtdetr cmu-256-int8 vrp-256-int8 cmu-320-int8 vrp-320-int8 vrp-480-int8 vrp-640-int8 cmu-256-fp32 vrp-256-fp32 cmu-320-fp32 vrp-320-fp32 vrp-480-fp32 vrp-640-fp32; do
  docker run --rm --read-only --cap-drop ALL --network none --cpus=0.5 --memory=512m --memory-swap=512m \
    -v "$PWD:/repo:ro" -v "$archive:/cmu.zip:ro" -v "$reference:/reference.ort:ro" -w /repo \
    --entrypoint python "${IMAGE:-plate-comparison}" -B -m evaluation compare-reference "$key" /cmu.zip > "$out/$key.json"
done
