# AnchorMap

**Keep local neighbourhoods. Preserve more of the global layout.** [Project page and interactive demo](https://jacobgil.github.io/anchormap/)

Across 71 datasets at default settings, AnchorMap scored 0.71 on distance rank correlation, against 0.50 for t-SNE and
0.45 for UMAP. Dimensionality reduction for 2-D and 3-D maps, fast on GPU or CPU.

By Jacob Gildenblat and Jens Pahnke.

![A 3-D mammoth skeleton, its AnchorMap and its UMAP](docs/images/mammoth.png)

<sub>Left: the original 3-D points. Middle: AnchorMap. Right: UMAP. Colour is position along the body in the original data.</sub>

```bash
pip install anchormap            # or: uv add anchormap
pip install "anchormap[gpu]"     # adds PyTorch for the GPU engine
```

```python
from anchormap import AnchorMap

Y = AnchorMap().fit_transform(X)                  # X: (n_samples, n_features) -> (n_samples, 2)
Y3 = AnchorMap(n_components=3).fit_transform(X)   # 3-D
```

## Why

t-SNE and UMAP keep each point next to its neighbours, but the space between clusters carries little meaning. Two
clusters side by side on the map can be far apart in the data, so you can't reason from where things sit.

AnchorMap keeps both: neighbourhoods as sharp as t-SNE, and a layout you can read like PCA.

<img src="docs/images/local_vs_global.png" width="640" alt="Local against global structure, mean of 71 datasets">

<sub>Mean over 71 public datasets, every method at its defaults. Local: LCMC, the share of each point's 10 nearest
neighbours kept. Global: Spearman correlation of pairwise distances, data against map. The two AnchorMap points are
the GPU and CPU engines.</sub>

**Can you trust which groups look close?** Below, lines run from CD4 T cells to every other cell type (PBMC 3k), coloured
by true distance in the data. Under each map, the lines are sorted by their length on the map. On a faithful map the
colours come out in order.

![Group distances on AnchorMap, t-SNE and UMAP](docs/images/group_distances.png)

## Benchmark

71 public datasets (images, text and LLM embeddings, single-cell RNA, tabular data, synthetic shapes), seed 0, every
library at its defaults, all maps scored by the same code (`bench/score_final.py`). Means over the datasets:

| method | LCMC | trustworthiness | continuity | distance Spearman | DEMaP | class-centre Spearman |
|---|---|---|---|---|---|---|
| **AnchorMap (GPU)** | **0.473** | 0.953 | 0.957 | 0.706 | 0.705 | 0.827 |
| AnchorMap (CPU) | 0.468 | 0.952 | 0.956 | **0.718** | **0.706** | **0.849** |
| t-SNE (openTSNE) | 0.470 | **0.962** | 0.959 | 0.501 | 0.589 | 0.685 |
| DREAMS | 0.455 | 0.961 | 0.957 | 0.617 | 0.629 | 0.808 |
| UMAP | 0.329 | 0.938 | **0.962** | 0.446 | 0.586 | 0.585 |
| PaCMAP | 0.303 | 0.932 | 0.955 | 0.519 | 0.593 | 0.732 |
| PCA | 0.122 | 0.824 | 0.937 | 0.695 | 0.628 | 0.812 |

Speed, MNIST (70,000 points), warm: AnchorMap 1.6 s on a GPU (RTX 5070 Ti) and 14 s on 6 CPU cores; openTSNE 58 s,
UMAP 26 s, PaCMAP 24 s, cuML t-SNE 1.2 s and cuML UMAP 1.4 s (GPU).

The [project page](https://jacobgil.github.io/anchormap/) has the full tables, an 18-dataset gallery and the ablations.

## How it works

AnchorMap is t-SNE at its core (FFT-accelerated repulsion, openTSNE's optimiser, mixed t-SNE and UMAP-style neighbour
weights) with global terms on top:

1. **Micro-centres.** E-means places about 1,000 micro-centres in the data. They are the skeleton the global terms
   measure against.
2. **Point-level global term (LMC).** Each step, map distances from 65,000 sampled points to 64 random landmarks are
   pushed to correlate with the data distances. The target is straight-line or geodesic (along the neighbour graph);
   a short measured test per dataset picks one.
3. **Cluster-level terms (MiCS).** Sixteen e-means clusterings of the micro-centres, from 8 to 256 clusters: the
   distances between cluster means follow the data, clusters move rigidly toward the data's layout, and on the GPU
   small learned classifiers per clustering keep clusters separable.
4. **Fade out.** The global terms fade over the last fifth of the run, so the final map gets t-SNE's local detail on
   top of the layout it already has.

The GPU engine is PyTorch with Triton kernels; the CPU engine is C++ with OpenMP. Both run the same algorithm.

## Parameters

| parameter | default | meaning |
|---|---|---|
| `preset` | `'default'` | `'default'`, `'global'` (strongest global structure), `'local'` (plain t-SNE objective) |
| `n_components` | 2 | 2 or 3 |
| `device` | `'auto'` | `'cuda'`, `'cpu'` or `'auto'` (GPU when PyTorch with CUDA and Triton is available) |
| `perplexity`, `n_neighbors` | 30, 90 | neighbourhood scale and neighbours per point |
| `global_weight` | 7 | point-level global term (0 = off) |
| `global_fade` | 0.2 | share of the run over which the global terms fade out |
| `global_target` | `'test'` | `'test'`, `'auto'`, `'euclidean'` or `'geodesic'` |
| `cluster_weight`, `rigid`, `heads` | 1, 1, 1 | cluster-level terms (0 = off; heads are GPU only) |
| `n_iter`, `early_iters` | 500, 250 | main and early-exaggeration iterations |
| `random_state` | 0 | the CPU engine is deterministic for a given seed and thread count |

## Platforms

Wheels for Linux (x86-64, ARM64), macOS (Apple silicon, Intel) and Windows (x86-64), Python 3.9 to 3.13. The CPU
engine works everywhere. The GPU engine needs PyTorch with CUDA and Triton (tested on Linux).

## Synthesises ideas from earlier work

- **t-SNE**: L. van der Maaten and G. Hinton, *Visualizing data using t-SNE*, JMLR 2008.
- **FIt-SNE**: G. Linderman et al., *Nature Methods* 2019.
- **openTSNE**, whose optimiser and FFT repulsion we follow: P. Poličar, M. Stražar and B. Zupan, *Journal of
  Statistical Software* 2024.
- **UMAP**: L. McInnes, J. Healy and J. Melville, 2018.

Our earlier work:

- **LMC and MiCS**: J. Gildenblat and J. Pahnke,
  [*Dimensionality reduction with strong global structure preservation*](https://doi.org/10.1007/s10044-025-01585-9),
  Pattern Analysis and Applications 29, 38 (2026).

## Citation

```bibtex
@article{gildenblat2026dimensionality,
  title   = {Dimensionality reduction with strong global structure preservation},
  author  = {Gildenblat, Jacob and Pahnke, Jens},
  journal = {Pattern Analysis and Applications},
  volume  = {29},
  number  = {1},
  pages   = {38},
  year    = {2026},
  doi     = {10.1007/s10044-025-01585-9}
}
```

## License

BSD-3-Clause. The vendored pocketfft header is BSD-3-Clause as well (`anchormap/_native/POCKETFFT_LICENSE.md`).
