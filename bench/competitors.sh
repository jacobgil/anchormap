#!/usr/bin/env bash
# All competitors on all benchmark datasets (one process per dataset and method; failures logged, not fatal).
cd "$(dirname "$0")/.."
for d in pbmc3k mammoth scurve swissroll mnist fmnist cifar10 hierarchy; do
  for m in pca umap umap0 pacmap tsne dreams trimap; do
    timeout 1800 ./run.sh python bench/run.py --data $d --methods $m || echo "FAILED $d $m"
  done
done
