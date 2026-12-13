#!/bin/sh
set -eu
data=${1:?supply an absolute data directory}
out=${2:?supply a new output directory}
mkdir "$out"
for m in 320-int8 320-fp32 256-int8 256-fp32 256-v9 384-v9; do
  docker run --rm --network none --cpus=0.5 --memory=512m --memory-swap=512m \
    -v "$PWD:/repo:ro" -v "$data:/data:ro" -w /repo \
    --entrypoint python "${IMAGE:-plate-comparison}" -B -m evaluation transfer "$m" > "$out/$m.json"
done
python - "$out" <<'PY'
from pathlib import Path
import sys, json
print(json.dumps({p.stem: json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("*.json"))},indent=2))
PY
