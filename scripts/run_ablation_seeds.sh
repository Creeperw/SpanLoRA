#!/usr/bin/env bash
set -euo pipefail

recipe=${1:?usage: scripts/run_ablation_seeds.sh <config> <data-dir> [backend] [output-root]}
data_dir=${2:?usage: scripts/run_ablation_seeds.sh <config> <data-dir> [backend] [output-root]}
backend=${3:-vllm}
output_root=${4:-runs/ablations}

if [[ ! -f "$recipe" ]]; then
  recipe="configs/ablations/${recipe}.json"
fi
[[ -f "$recipe" ]] || { echo "config not found: $recipe" >&2; exit 2; }
name=$(basename "$recipe" .json)

for seed in 42 65 121 18 605; do
  python -m twinbasis.run \
    --config "$recipe" \
    --data "$data_dir" \
    --seed "$seed" \
    --backend "$backend" \
    --output "${output_root}/${name}/${seed}"
done
