#!/usr/bin/env bash
set -euo pipefail
data=$1
out=$2
mkdir -p "$out"
export ZINTL_MANIFEST_SHA256="${ZINTL_MANIFEST_SHA256:-$(sha256sum "$data/partition_manifest.json" | cut -d' ' -f1)}"
for model in mace mpnn weighted equivariant motif; do
  script=(train.py --model "$model")
  if [[ $model == mace ]]; then script=(mace_run.py); fi
  python "${script[@]}" --data "$data" --out "$out/$model" --device cpu --seed 42 --epochs 4 --batch 16 --threads 1 --cutoff 5
done
