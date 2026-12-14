set -e
cd "$(dirname "$0")"
EXP1_DIR="${EXP1_OUTPUT_DIR:-results/experiment1}"
EXP2_DIR="${OUTPUT_DIR:-results/experiment2}"
DATASETS=(swat wadi psm smap msl smd hai gait)
for ds in "${DATASETS[@]}"; do
  ckpt="$EXP1_DIR/checkpoints/$ds/checkpoint.pt"
  if [ ! -f "$ckpt" ]; then
    echo "ERROR: missing checkpoint for $ds at $ckpt -- run run_train.sh first." >&2
    exit 1
  fi
  echo "=== Experiment 2: $ds ==="
  python scripts/run_experiment2.py --dataset "$ds" --checkpoint "$ckpt" --output-dir "$EXP2_DIR"
done
