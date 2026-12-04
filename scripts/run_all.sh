#!/usr/bin/env bash
# =============================================================================
#  HRSC-2016 bow-stern recognition - full reproduction in one command
# -----------------------------------------------------------------------------
#  Usage:
#      bash scripts/run_all.sh                 # prepare -> train -> detect/eval -> tables
#      SKIP_TRAIN=1 bash scripts/run_all.sh    # reuse existing checkpoints
#      SKIP_PREPARE=1 SKIP_TRAIN=1 bash scripts/run_all.sh
#
#  Every stage reads configs/default.yaml; nothing is hard-coded here except the
#  (backbone, seed) loop, which mirrors the paper's 4 x 3 design.
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
CONFIG="${CONFIG:-configs/default.yaml}"
BACKBONES="${BACKBONES:-n s m l}"
SEEDS="${SEEDS:-0 1 2}"
SKIP_PREPARE="${SKIP_PREPARE:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"

echo "== 0. environment =="
"$PYTHON" - <<'PY'
import sys
print("python", sys.version.split()[0])
for name in ("torch", "cv2", "sklearn", "numpy"):
    try:
        module = __import__(name)
        print(name, getattr(module, "__version__", "?"))
    except Exception as exc:  # noqa: BLE001
        print(name, "MISSING:", exc)
PY

if [[ "$SKIP_PREPARE" != "1" ]]; then
  echo "== 1. prepare HRSC-2016 (YOLO labels + bow GT) =="
  "$PYTHON" data/prepare_hrsc.py --config "$CONFIG" --run-id main
fi

if [[ "$SKIP_TRAIN" != "1" ]]; then
  echo "== 2. train YOLOv5 n/s/m/l x seeds 0/1/2 =="
  "$PYTHON" detect/train_yolo.py --config "$CONFIG" --run-id main \
      --backbones $BACKBONES --seeds $SEEDS
fi

echo "== 3. detect + geometry + evaluate =="
for backbone in $BACKBONES; do
  for seed in $SEEDS; do
    name="${backbone}_seed${seed}"
    weights="runs/train/main/yolo/${name}/weights/best.pt"
    if [[ ! -f "$weights" ]]; then
      echo "skip ${name}: no checkpoint at ${weights}"
      continue
    fi
    "$PYTHON" detect/infer_yolo.py --config "$CONFIG" --run-id "$name" \
        --weights "$weights" --split test
    "$PYTHON" eval/evaluate.py --config "$CONFIG" --run-id "$name" \
        --detections "runs/detect/${name}/detections_test.json" --split test
  done
done

echo "== 4. Table 3 (ablation), Table 4 (backbones), sensitivity, figures =="
"$PYTHON" eval/ablation.py --config "$CONFIG" --run-id main \
    --result runs/evaluate/s_seed0/result_test.json \
    --weights runs/train/main/yolo/s_seed0/weights/best.pt
"$PYTHON" eval/backbone_study.py --config "$CONFIG" --run-id main --root runs/evaluate
"$PYTHON" eval/sensitivity.py --config "$CONFIG" --run-id main \
    --detections runs/detect/s_seed0/detections_test.json --split test
"$PYTHON" eval/visualize.py --config "$CONFIG" --run-id main \
    --predictions runs/evaluate/s_seed0/predictions_test.json

echo "== done: see runs/ =="
