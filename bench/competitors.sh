#!/usr/bin/env bash
# The benchmark: install the 14 other methods, then run every method on every dataset (one process per
# dataset and method, seed 0, every library at its defaults; failures are logged, not fatal).
#   bash bench/competitors.sh install     # into the current Python environment
#   bash bench/competitors.sh run         # maps + raw metrics into runs/ (BENCH_RUNS overrides)
# cuML and TorchDR need their own environments (RAPIDS pins its own NumPy): see bench/gpu_baselines.py.
set -u
cd "$(dirname "$0")/.."
case "${1:-run}" in
install)
  pip install "anchormap[gpu]" umap-learn==0.5.6 faiss-cpu==1.16.0 pacmap==0.8.0 trimap==1.1.4
  pip install --no-deps phate==1.0.11 graphtools==1.5.3 pygsp==0.5.1 tasklogger==1.2.0 Deprecated==1.2.14 wrapt==1.16.0 \
      s_gd2==1.8.1 future==1.0.0 scprep==1.2.3 umato==1.0.0 zadu==0.5.4 hdbscan==0.8.40
  # DREAMS ships its own openTSNE build (openTSNE 1.0.2, also used for the t-SNE baseline), branch tp of berenslab/DREAMS
  pip install cython && pip install --no-build-isolation "git+https://github.com/berenslab/DREAMS.git@tp"
  # NCVis+ at the benchmarked commit (C++/Cython build: needs a compiler)
  pip install "git+https://github.com/SeanPedersen/ncvis-plus@e2d6af1"
  pip install meridian-embed==0.31.1
  # GPU baselines, separate environments:  pip install cuml-cu12==26.10.0   |   pip install torchdr==0.5
  ;;
run)
  for d in $(cat bench/datasets180.txt); do
    for m in anchormap tsne dreams umap pacmap localmap trimap phate umato pca ncvisplus meridian; do
      RESULTS=results.csv timeout 3600 python bench/run.py --data "$d" --methods "$m" --seeds 0 --skip-done || echo "FAILED $d $m"
    done
  done
  echo "cuML / TorchDR: python bench/gpu_baselines.py cuml|torchdr <datasets>, then bench/run.py --methods pre:cuml_umap ..."
  ;;
esac
