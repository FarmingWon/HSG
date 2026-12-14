set -e
cd "$(dirname "$0")"

OUT_ROOT="results"
if [ -d "/workspace/outputs" ]; then
  OUT_ROOT="/workspace/outputs"
fi

echo "=== Experiment 1 (all datasets) ==="
OUTPUT_DIR="$OUT_ROOT/experiment1" bash run_train.sh

echo "=== Experiment 2 (all datasets) ==="
EXP1_OUTPUT_DIR="$OUT_ROOT/experiment1" OUTPUT_DIR="$OUT_ROOT/experiment2" bash run_inference.sh

echo "All experiments passed."
