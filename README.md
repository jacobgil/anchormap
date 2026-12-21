# AnchorMap

**Keep local neighbourhoods. Preserve more of the global layout.** [Project page and interactive demo](https://jacobgil.github.io/anchormap/)

Across 71 public datasets at default settings, AnchorMap ranks first of 15 methods: first on global structure, and
second only to t-SNE on local structure. Dimensionality reduction for 2-D and 3-D maps, fast on GPU or CPU.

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
library at its defaults, all maps scored by the same code. Means over the datasets, and the average rank among the 15
methods (1 is best; local: LCMC, 10-NN recall, trustworthiness, continuity; global: distance Spearman, DEMaP,
class-centre order):

| method | LCMC | 10-NN recall | trust | continuity | distance Spearman | DEMaP | class-centre order | rank: all / local / global |
|---|---|---|---|---|---|---|---|---|
| **AnchorMap** | **0.483** | **0.477** | 0.958 | 0.960 | **0.770** | **0.722** | 0.838 | **3.97** / 4.12 / **3.77** |
| MERIDIAN | 0.412 | 0.425 | 0.952 | **0.967** | 0.632 | 0.692 | 0.808 | 4.98 / 4.61 / 5.48 |
| NCVis+ | 0.418 | 0.433 | 0.960 | 0.959 | 0.743 | 0.698 | **0.845** | 5.01 / 5.85 / 3.88 |
| DREAMS | 0.455 | 0.463 | 0.961 | 0.957 | 0.617 | 0.629 | 0.808 | 5.57 / 4.68 / 6.76 |
| t-SNE (openTSNE) | 0.470 | 0.471 | **0.962** | 0.959 | 0.501 | 0.589 | 0.685 | 6.25 / **3.32** / 10.16 |
| UMAP | 0.329 | 0.354 | 0.938 | 0.962 | 0.446 | 0.586 | 0.585 | 9.52 / 8.50 / 10.89 |
| PaCMAP | 0.303 | 0.328 | 0.932 | 0.955 | 0.519 | 0.593 | 0.732 | 10.00 / 10.38 / 9.48 |
| PCA | 0.122 | 0.132 | 0.824 | 0.937 | 0.695 | 0.628 | 0.812 | 10.25 / 13.86 / 5.45 |

The GPU and CPU engines run the same recipe; their means agree to the third decimal (the table shows the GPU engine).
All scores, the scripts and the commands to reproduce them are in [`bench/`](bench/README.md).

Speed, warm (the second fit in a process), median over 10 datasets of 1,440 to 100,000 points: AnchorMap 0.29 s on a GPU
(RTX 5070 Ti; cuML UMAP 0.34 s, cuML t-SNE 0.61 s, MERIDIAN 1.67 s) and 2.4 s on 6 CPU cores (MERIDIAN 1.7 s, NCVis+
1.9 s, UMAP 12 s, openTSNE 38 s). MNIST (70,000 points): 0.84 s on the GPU, 7.6 s on the CPU.

The [project page](https://jacobgil.github.io/anchormap/) has the full tables, an 18-dataset gallery and the ablations.

## How it works

AnchorMap is t-SNE at its core, plus anchors that hold the large-scale layout:

1. **Neighbour graph.** 90 nearest neighbours per point; the attraction weights mix t-SNE perplexity weights and
   UMAP-style weights over the closest 15, half and half.
2. **t-SNE forces.** Attraction along the graph, repulsion between all pairs through an FFT grid (exact pairs for small
   data), openTSNE's optimiser.
3. **Groups.** E-means places about 1,000 micro-centres in the data and gathers them into groups of four sizes, which take
   turns during the run. 80% of a point's global pull is the mean over its group, so patches move together; the
   few points far outside the bulk of the map follow their own pull instead, so they do not drift away. The
   cluster-level term groups the micro-centres at 16 scales.
4. **Anchors.** Each step, map distances from half the points to 64 random landmarks are pulled toward the
   data distances (straight-line, with a small share measured along the data; more for a rolled-up sheet); the same holds for the means of the micro-centre clusters (MiCS).
5. **Ramp in, then hold.** The anchors are off for the first 25 iterations while clusters form, ramp in over the next
   50, and stay on to the end of the 375 iterations.
6. **Local refinement.** The finished map is refined in small overlapping windows. Points that are far apart in the data
   repel each other more, which clears false neighbours.

Each part was tested by removing it on the 71 datasets. Every one improves at least one measure; some are trade-offs: the
groups protect neighbourhoods at some cost in global distances, and the distances along the data improve geodesic structure
at some cost in straight-line distances. The GPU engine is PyTorch with Triton
kernels and CUDA graphs; the CPU engine is C++ with OpenMP.

## Parameters

| parameter | default | meaning |
|---|---|---|
| `preset` | `'default'` | `'default'`, `'global'` (strongest global structure), `'local'` (plain t-SNE objective) |
| `n_components` | 2 | 2 or 3 |
| `device` | `'auto'` | `'cuda'`, `'cpu'` or `'auto'` (GPU when PyTorch with CUDA and Triton is available) |
| `perplexity`, `n_neighbors` | 30, 90 | neighbourhood scale and neighbours per point |
| `global_weight` | 12 | strength of the anchors (21 in the `'global'` preset, 0 = off) |
| `global_fade` | 0 | optional fade of the anchors over the end of the run |
| `global_target` | `'sheet'` | `'sheet'`, `'euclidean'`, `'geodesic'`, `'test'` or `'auto'` |
| `cluster_weight` | 0.5 | cluster-level anchors (0 = off) |
| `rigid`, `heads` | 0, 0 | optional rigid cluster moves and MiCS heads (heads are GPU only) |
| `n_iter`, `early_iters` | 350, 100 | main and early-exaggeration iterations |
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
