# Benchmark

Every number on the [project page](https://jacobgil.github.io/anchormap/) and in the README comes from this folder.
180 public datasets (images, text and LLM embeddings, single-cell RNA, tabular data, synthetic shapes), 14 methods, each
library at its defaults, one run per dataset (seed 0), and all maps scored by the same code. The 180 are the 71 of the
earlier benchmark (`datasets71.txt`) and 109 added since.

The `anchormap` rows were produced with the development version of AnchorMap that follows 0.2.0. It is not on PyPI
yet, so `pip install anchormap` (0.2.0) gives somewhat different numbers.

- `results/scores.csv`: one row per dataset and method, the 7 scores below. `anchormap` is AnchorMap at its defaults
  (GPU engine).
- `results/timing_warm.csv`: warm timings in seconds (see Speed).

## The scores

Local, how well each point keeps its neighbours:

| column | meaning |
|---|---|
| `lcmc_raw` | LCMC at k = 10: the share of each point's 10 nearest neighbours (in the raw data) that are also among its 10 nearest on the map, minus the share expected by chance. 5,000 fixed query points. |
| `knn10` | 10-NN recall: the share of each point's 10 nearest data neighbours found among its 10 nearest on the map. |
| `trust` | Trustworthiness (k = 10, Venna and Kaski 2001): penalises map neighbours that are not data neighbours. |
| `cont` | Continuity (k = 10): penalises data neighbours that end up far apart on the map. |

Global, how well the overall layout follows the data:

| column | meaning |
|---|---|
| `spearman` | Spearman correlation between data distances and map distances, over 2 million fixed random pairs. |
| `demap` | DEMaP (Moon et al. 2019): Spearman correlation between distances along the data (shortest paths on the 10-NN graph) and map distances. |
| `centroid_spearman` | Class-centre order: Spearman correlation between the distances of class means in the data and on the map. Only datasets with real classes. |

Pair-based scores use the same fixed 10,000-point subsamples for every method (two, averaged, when a dataset has
more than 10,000 points).

## Ranks

```
python bench/ranks180.py                 # reads results/scores.csv
```

For each dataset and score, the 14 methods are ranked 1 (best) to 14, and the ranks are averaged over the 179 datasets
on which every method finished. Local
is the mean over the four local scores, global over the three global ones, overall over all seven.

## Reproduce

Install the methods (CUDA GPU for AnchorMap's GPU engine, cuML and TorchDR):

```
bash bench/competitors.sh install
```

Datasets download on first use (`bench/data.py`); the text and image embedding datasets are built once with
`python bench/prep_embed.py` (needs `transformers` and `datasets`).

Run one method on one dataset (map saved as `runs/<data>_<method>.npy`, raw metrics appended to `runs/results.csv`):

```
python bench/run.py --data mnist --methods anchormap
```

Run everything, then score and export:

```
bash bench/competitors.sh run
python bench/score_final.py --data 180 --methods '*'       # runs/final_scores.csv
python bench/score_tc.py anchormap tsne umap ...          # runs/tc_scores.csv (trust, continuity)
OURS=anchormap python bench/export_scores.py              # results/scores.csv
python bench/ranks180.py
```

`BENCH_RUNS=/some/folder` puts maps and score files elsewhere. The 180 datasets are listed in `datasets180.txt`; the loaders are in `data.py` and, for names starting with `d2_`,
`data_d2.py`.

## Speed

`python bench/timing.py main <datasets>`: for each dataset and method, one warm-up run in the same process (compilation,
CUDA context, caches), then the best of the timed runs. GPU: one NVIDIA RTX 5070 Ti. CPU: 4 threads for AnchorMap, 6 for the other methods. Times include the
neighbour search and moving the data to the GPU.

## Methods

AnchorMap; openTSNE (t-SNE); DREAMS (berenslab/DREAMS, branch `tp`); UMAP; PaCMAP and LocalMAP (`pacmap`); TriMap;
PHATE; UMATO; PCA; NCVis+ (SeanPedersen/ncvis-plus, commit `e2d6af1`); cuML UMAP and cuML
t-SNE; TorchDR UMAP. Versions are pinned in `competitors.sh`.
