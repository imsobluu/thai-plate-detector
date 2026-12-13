#!/bin/sh
# Run from the checkout root. Supply absolute paths to the pinned test ZIP and
# portable RT-DETR FP32 graph. The third argument must be a new directory.
# VRP_WORKERS=6 reproduces the parallel run. Each worker needs 0.5 CPU / 512 MiB.
set -eu
archive=${1:?absolute path to VRP test archive}
reference=${2:?absolute path to portable RT-DETR ORT graph}
out=${3:?new directory for predictions}
workers=${VRP_WORKERS:-1}
case "$workers" in 1|2|3|4|5|6) ;; *) echo "Expected 1 to 6 workers" >&2; exit 2 ;; esac
test -f "$archive" && test -f "$reference" || exit 2
mkdir "$out"
run() {
  docker run --rm --read-only --cap-drop ALL --network none \
    --cpus=0.5 --memory=512m --memory-swap=512m \
    -v "$PWD:/repo:ro" -v "$archive:/vrp.zip:ro" -v "$reference:/reference.ort:ro" \
    -w /repo --entrypoint python "${IMAGE:-plate-comparison}" \
    -B -m evaluation vrp-reference "$@" > "$out/$1-$2.jsonl"
}
pids=""
i=0
while [ "$i" -lt "$workers" ]; do
  run rtdetr "$i" "$workers" &
  pids="$pids $!"
  i=$((i + 1))
done
failed=0
for size in 320 480 256 640; do run "$size" 0 1 || failed=1; done
for pid in $pids; do wait "$pid" || failed=1; done
test "$failed" -eq 0
python -m evaluation summarize-vrp-reference "$archive" "$out"
