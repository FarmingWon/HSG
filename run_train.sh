set -e
cd "$(dirname "$0")"
DATASETS=(swat wadi psm smap msl smd hai gait)
for ds in "${DATASETS[@]}"; do
  echo "=== Experiment 1: $ds ==="
  python scripts/run_experiment1.py --dataset "$ds" --output-dir "${OUTPUT_DIR:-results/experiment1}"
done
