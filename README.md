# AnchorMap

**Keep local neighbourhoods. Preserve more of the global layout.** [Project page and interactive demo](https://jacobgil.github.io/anchormap/)

Across 180 public datasets at default settings, AnchorMap ranks first of 15 methods and moves the Pareto frontier of
dimensionality reduction: on average it keeps more of the neighbours and more of the distances than any other method.
Dimensionality reduction for 2-D and 3-D maps, fast on GPU or CPU.

[Watch the film](https://jacobgil.github.io/mapping-high-dimensional-data/) (7 min) on the history of these methods, from PCA to AnchorMap.

By Jacob Gildenblat and Jens Pahnke.

![A 3-D mammoth skeleton, its AnchorMap and its UMAP](docs/images/mammoth.png)

<sub>Left: the original 3-D points. Middle: AnchorMap. Right: UMAP. Colour is position along the body in the original data.</sub>

```bash
pip install anchormap            # or: uv add anchormap
pip install "anchormap[gpu]"     # adds PyTorch, for the GPU fits listed under Platforms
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

<img src="docs/images/local_vs_global.png" width="640" alt="Local against global structure, mean of 179 datasets">

<sub>Mean over 179 of 180 public datasets, every method at its defaults, one run each. Local: LCMC, the share of each
point's 10 nearest neighbours kept. Global: Spearman correlation of pairwise distances, data against map.</sub>

**Can you trust which groups look close?** Below, lines run from CD4 T cells to every other cell type (PBMC 3k), coloured
by true distance in the data. Under each map, the lines are sorted by their length on the map. On a faithful map the
colours come out in order.

![Group distances on AnchorMap, t-SNE and UMAP](docs/images/group_distances.png)

## Benchmark

180 public datasets (images, text and LLM embeddings, single-cell RNA, tabular data, synthetic shapes). One run per
dataset (seed 0), every library at its defaults, all maps scored by the same code. Means over the 179 datasets on which
every method finished, and the average rank among the 15 methods (1 is best; local: LCMC, 10-NN recall,
trustworthiness, continuity; global: distance Spearman, DEMaP, class-centre order):

| method | LCMC | 10-NN recall | trust | continuity | distance Spearman | DEMaP | class-centre order | rank: all / local / global |
|---|---|---|---|---|---|---|---|---|
| **AnchorMap** | **0.481** | **0.464** | **0.960** | 0.954 | **0.779** | **0.749** | **0.842** | **3.12** / **3.02** / **3.26** |
| MERIDIAN | 0.463 | 0.447 | 0.955 | 0.957 | 0.774 | 0.742 | 0.831 | 3.53 / 3.54 / 3.50 |
| NCVis+ | 0.379 | 0.391 | 0.956 | 0.951 | 0.739 | 0.704 | 0.837 | 5.44 / 6.28 / 4.31 |
| DREAMS | 0.415 | 0.418 | 0.957 | 0.948 | 0.613 | 0.625 | 0.802 | 6.23 / 5.34 / 7.41 |
| t-SNE (openTSNE) | 0.428 | 0.424 | 0.959 | 0.949 | 0.502 | 0.581 | 0.687 | 7.02 / 4.26 / 10.69 |
| UMAP | 0.280 | 0.303 | 0.925 | 0.958 | 0.478 | 0.614 | 0.633 | 9.10 / 8.10 / 10.44 |
| PaCMAP | 0.256 | 0.276 | 0.917 | 0.947 | 0.526 | 0.595 | 0.721 | 10.15 / 10.36 / 9.87 |
| PCA | 0.099 | 0.110 | 0.813 | 0.930 | 0.690 | 0.629 | 0.816 | 10.41 / 13.80 / 5.88 |

Bold marks the best of the 15 methods; the highest continuity, 0.960, belongs to TorchDR UMAP, which is not listed here.
AnchorMap's default settings were chosen on 71 of the 180 datasets. All scores, the
scripts and the commands to reproduce them are in [`bench/`](bench/README.md).
Versions: AnchorMap 0.5.0, openTSNE 1.0.2 (t-SNE), umap-learn 0.5.6, pacmap 0.8.0 (PaCMAP and LocalMAP), trimap 1.1.4, phate 1.0.11, umato 1.0.0, DREAMS (branch tp), NCVis+ (commit e2d6af1), MERIDIAN 0.31.1, cuML 26.10.0 (UMAP and t-SNE), TorchDR 0.5 (UMAP), scikit-learn 1.4.2 (PCA).

Speed, warm (the second fit in a process), median over 10 datasets of 1,440 to 100,000 points: AnchorMap 0.17 s on a GPU
(RTX 5070 Ti; cuML UMAP 0.34 s, MERIDIAN 0.46 s, cuML t-SNE 0.61 s) and 2.9 s on 4 CPU threads (on 4 or 6 threads: NCVis+ 1.9 s,
MERIDIAN 6.8 s, UMAP 12 s, openTSNE 38 s). MNIST (70,000 points): 0.59 s on the GPU, 9.6 s on the CPU. The first GPU
fit of a new process takes 0.39 s from the start of Python to the finished map, without loading PyTorch. During a fit of a million points (50
columns) the process holds up to 3.0 GB of GPU memory in 2-D and 2.0 GB in 3-D (version 0.4.0: about 7.6 and 6.9 GB).

The [project page](https://jacobgil.github.io/anchormap/) has the full tables and a 17-dataset gallery.

## How it works

AnchorMap is t-SNE at its core, plus anchors that hold the large-scale layout:

1. **Neighbour graph.** 90 nearest neighbours per point (about 180 from 20,000 points); the attraction weights mix t-SNE perplexity weights and
   UMAP-style weights over the closest 15, about half and half.
2. **t-SNE forces.** Attraction along the graph, repulsion between all pairs through an FFT grid (exact pairs for small
   data), openTSNE's optimiser. Above 5,000 points a weak long-range pull along the graph joins in after 30% of the main
   iterations (full strength from 10,000 points).
3. **Groups.** E-means places about 1,000 micro-centres in the data and gathers them into groups of four sizes, which take
   turns during the run. 70% of a point's global pull is the mean over its group, so patches move together; the
   few points far outside the bulk of the map follow their own pull instead, so they do not drift away. The
   cluster-level term groups the micro-centres at 16 scales.
4. **Anchors.** Each step, map distances from half the points (all of them in small datasets) to 64 random landmarks are pulled toward the
   data distances (straight-line, with a small share measured along the data; more for a rolled-up sheet); the same holds for the means of the micro-centre clusters (MiCS).
5. **Ramp in, then hold.** The anchors are off for the first 25 iterations while clusters form, ramp in over the next
   50 while the exaggerated attraction fades, and stay on to the end of the 375 iterations.
6. **Local refinement.** The finished map is refined in small overlapping windows. Points that are far apart in the data
   repel each other more, which clears false neighbours. A last step then moves points so that each has more of its data
   neighbours nearby, at neighbourhood sizes from 1 to 120; a weak pull on 64 landmarks keeps it from disturbing the layout.

The parts were tested by changing them one at a time, on 71 of the datasets; the
[project page](https://jacobgil.github.io/anchormap/) has the table. Some parts are trade-offs: without the anchors the
map ranks higher on neighbour recall and much lower on global distances. On the GPU, 2-D and 3-D fits run on a CUDA library of the package's own (Linux on x86-64, no PyTorch needed); the few settings it does not take run on PyTorch with Triton kernels and CUDA graphs. The CPU engine is C++ with OpenMP.

## Parameters

| parameter | default | meaning |
|---|---|---|
| `preset` | `'default'` | `'default'`, `'global'` (strongest global structure), `'local'` (plain t-SNE objective) |
| `n_components` | 2 | 2 or 3 |
| `device` | `'auto'` | `'cuda'`, `'cpu'` or `'auto'` (the GPU when an engine for it is available) |
| `perplexity`, `n_neighbors` | 30, 90 | neighbourhood scale and neighbours per point (2-D maps: rising to about 60, 180 between 5,000 and 20,000 points) |
| `global_weight` | 12 | strength of the anchors (21 in the `'global'` preset, 0 = off) |
| `global_fade` | 0 | optional fade of the anchors over the end of the run |
| `global_target` | `'sheet'` | `'sheet'`, `'euclidean'`, `'geodesic'`, `'test'` or `'auto'` |
| `cluster_weight` | 0.5 | cluster-level anchors (0 = off) |
| `rigid`, `heads` | 0, 0 | optional rigid cluster moves and MiCS heads (heads are GPU only) |
| `n_iter`, `early_iters` | 350, 25 | main and early-exaggeration iterations |
| `random_state` | 0 | the CPU engine repeats a map exactly for a given seed and thread count; on the GPU the same seed can give a slightly different map, which may also come out mirrored or rotated, so use the CPU engine when you need an identical map every time |

## New data

```python
model = AnchorMap().fit(X)                       # model.embedding_ is the map of X
Y_new = model.transform(X_new)                   # positions of new rows; the fitted map does not move
Y_new, novelty = model.transform(X_new, return_novelty=True)
```

Each new row gets its nearest fitted points (with the preparation, PCA and neighbour weights of the fit), starts at
their weighted mean position and is then settled by the map's own attraction and repulsion against the fitted points,
which stay where they are. Last, the row is placed at the local scale of the map: in dense clusters the fitted points
lie much closer together than the kernel of the forces is wide, and the forces alone would leave the row at the mean
of its neighbours, between the groups they sit in.

- **2-D maps**: the row goes to the densest spot of its closest neighbours' positions and is refined the way `fit`
  polishes its own points.
- **3-D maps**, which `fit` does not polish: the row starts at that densest spot instead of the mean, the forces
  then settle it, and it is moved to the densest spot again only where the map is denser than the forces can
  resolve.

New rows do not act on each other, so a row lands in the same place whatever else is in the batch, and nothing is
random. A row that equals a fitted row gets that row's position: `model.transform(X)` returns `model.embedding_`. A
fitted model can be pickled; it keeps the fitted rows in the reduced form its neighbour search used (on the GPU engine
at most 256 numbers per row, so about 1 GB for a million rows of wide data).

Two limits:

- **Rows unlike the fitted data are still placed**, beside their nearest fitted points. `novelty` tells them apart: it
  is a row's mean distance to its 15 nearest fitted points, divided by the same distance for those points among the
  fitted data. It is about 1 for rows like the fitted data and grows the less a row resembles them. Compare it with
  the scores of rows you know to be ordinary before trusting where a row sits.
- **New data must be prepared like the fitted data**: the same columns in the same order, the same scaling,
  normalisation or upstream model. `transform` only repeats what `fit` did itself.

## Platforms

Wheels for Linux (x86-64, ARM64), macOS (Apple silicon, Intel) and Windows (x86-64), Python 3.9 to 3.13. The CPU
engine works everywhere. On Linux x86-64 the package brings its own CUDA library for 2-D and 3-D fits
(NVIDIA driver, first GPU, as many rows as its memory holds, and up to 16,384 columns; GPUs of the Turing, Ampere, Ada, Hopper and RTX 50 generations, of which
only the last has been run). It takes the default and `'global'` presets and changed neighbour, iteration, exaggeration, anchor and
`polish` settings (up to 240 neighbours per point, 32 local neighbours and 16 to 1,024 centres). The `'local'` preset, `global_weight=0`, another
`global_target`, `rigid`, `heads`, `snap_threshold`, `denoise` and another `pca_dim`, and the GPU on other systems, need PyTorch with CUDA and
Triton (tested on Linux).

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
