#!/usr/bin/env bash
set -euo pipefail

recipe=${1:?usage: scripts/run_seeds.sh <recipe> <data-dir> [backend] [output-root]}
data_dir=${2:?usage: scripts/run_seeds.sh <recipe> <data-dir> [backend] [output-root]}
backend=${3:-vllm}
output_root=${4:-runs}

case "$recipe" in
  qwen15b_rank8|qwen15b_rank16|llama3b_rank8|llama3b_rank16) ;;
  *) echo "unknown recipe: $recipe" >&2; exit 2 ;;
esac

for seed in 42 65 121 18 605; do
  python -m twinbasis.run \
    --config "configs/${recipe}.json" \
    --data "$data_dir" \
    --seed "$seed" \
    --backend "$backend" \
    --output "${output_root}/${recipe}/${seed}"
done
