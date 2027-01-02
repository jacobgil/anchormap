# Changelog

## 0.5.2

### Changed

- **The built-in CUDA library takes most changed settings,** without PyTorch or Triton: the `'global'` preset, `perplexity`, `n_neighbors`
  (up to 240), `local_neighbors` (up to 32), `local_mix`, `n_iter` (100 or more), `early_iters`, both exaggerations, `global_weight` above 0,
  `global_fade`, `cluster_weight`, `n_centers` (16 to 1,024) and `polish=False`. These GPU fits ran on the PyTorch / Triton engine before, so
  their maps change a little. The `'local'` preset, `late_exaggeration='auto'`, `global_weight=0`, other values of `global_target`, `rigid`, `heads`,
  `snap_threshold`, `denoise` and another `pca_dim` still go there.

### Fixed

- On Macs with Apple silicon, a CPU fit could show `RuntimeWarning: invalid value encountered in matmul` although all numbers were finite and
  the map was right. The result is now checked itself, and a warning comes only when it holds a value that is not finite. Maps do not change.

## 0.5.1

### Changed

- **Default fits of more than 1,000,000 rows run on the built-in CUDA library,** without PyTorch or Triton; GPU memory is now the limit. The neighbour
  search stays exact. Maps of more than 1,000,000 rows change where the PyTorch / Triton engine, with its approximate search, made them before.
  On an RTX 5070 Ti, 2,000,000 x 50 (made-up data) takes 37 s and 5.3 GB in 2-D, and 52 s and 3.1 GB in 3-D; 4,000,000 x 50 takes 193 s and 5.3 GB in 3-D. The time of the search grows with the
  square of the number of rows: 5 s, 26 s and 104 s for 1, 2 and 4 million.
- **A fit that leaves a usable GPU idle now says so.** With `device='auto'`, a fit the built-in CUDA library does not take (too many rows or
  columns, or settings away from the defaults) ran on the CPU without a word when PyTorch or Triton was not installed. It now gives a warning
  with the reason and what to install. With `device='cuda'` the error names the same reason.

## 0.5.0

### Changed

- **2-D maps change.** A fit gives a different map than 0.4.0 does with the same `random_state`; keep the fitted model, or 0.4.0,
  where a map has to stay as it is. Perplexity and neighbours per point (30 and 90) rise to 60 and 180 between 5,000 and 20,000 points, unless
  they are given. Learning rate and local refinement follow the number of points in the same range, exaggeration ends over
  50 iterations instead of at once, and larger inputs get a weak long-range pull along the neighbour graph. The local refinement
  has a finer second stage on larger inputs and a last step that raises neighbour recall at sizes from 1 to 120. While that step still
  moves points far, a weak extra pull draws in close neighbours the layout left far apart. A weak global term, on the distances to 64
  landmark points, keeps the step from moving single points against the layout of the whole; it is strongest up to 5,000 points. Both
  engines do this.
  3-D maps and the `'local'` preset keep their settings.
- **New CUDA library for 2-D and 3-D fits at default settings.** On Linux x86-64 with an NVIDIA GPU, these fits and `transform` on 2-D and 3-D
  maps run on a library of the package's own. It needs the NVIDIA driver, not PyTorch or Triton; a GPU machine without PyTorch now uses the
  GPU for these fits, where it used the CPU before. API and defaults are the same, and `info_['engine']` says which engine ran
  (`'cuda'`, `'triton'` or `'cpu'`). These go to the PyTorch / Triton engine as before, without any setting: the presets
  `'global'` and `'local'`, any setting away from its default, more than 1,000,000 rows or 16,384 columns, `transform` with more than 240
  neighbours per row, a process in which PyTorch works on another GPU than the first or that was forked after a GPU fit, and
  machines where the library cannot start. `ANCHORMAP_CUDA_LIBRARY=0` switches it off. It has machine code for these NVIDIA generations:
  Turing (sm75), Ampere (sm80, sm86), Ada (sm89), Hopper (sm90) and Blackwell (sm120, the GeForce RTX 50 series); only sm120 has been run
  on real hardware. Any other GPU goes to the PyTorch / Triton engine, or to the CPU where PyTorch is not installed.
  The library contains parts of NVIDIA's CUB (licence included in the package). `tools/build_cuda.sh` makes the GPU code. Maps of the two
  GPU engines differ for the same seed, and neither repeats a map bit by bit.
- **GPU memory.** With the CUDA library, a default fit of 1,000,000 x 50 (made-up data) holds 3.0 GB in 2-D and 2.0 GB in 3-D, where 0.4.0
  holds about 7.6 and 6.9 GB on the same input (whole process, 10^9 bytes). Fits on the PyTorch / Triton engine need more in 2-D than in 0.4.0,
  because of the longer neighbour lists.
- The PyTorch / Triton engine's main loop, neighbour search and setup have new kernels and take less time. The CPU engine does more work
  than before; its kernels are faster in turn, so that a fit takes about as long as it did.
- `transform` places new rows with the new last step of the refinement as well, without its global term, which acts in `fit` only.
- The first GPU fit of a process loads libraries in background threads.
- The package carries compiled GPU kernels for Triton 3.3.0 with PyTorch 2.7 (NVIDIA architectures sm75, 80, 86, 89, 90 and 120; only sm120
  has been run). With these versions the very first fit on a machine no longer waits for Triton to compile them; only two small
  kernels of the neighbour weights are still compiled then (under half a second). With any other version,
  or if a kernel is missing, Triton compiles as before. `tools/build_kernels.py` makes the files.

### Fixed

- `float64` and wide integer input is centred before it is converted to `float32`. Values far from zero (for example 1e8 plus small
  differences) lost their differences before.
- Very small or very large values (beyond 1e-9 or 1e9) are rescaled; they crashed the CPU engine or gave errors.
- Input whose rows are all identical raises a `ValueError`; it crashed the CPU engine.
- GPU engine, 2-D maps: partway through a fit, groups placed away from their data neighbours move to them. The grid of the repulsion
  could keep its old box for a few iterations after that, and points outside it distorted the repulsion of all others, so that now and
  then a map came out at about twice its scale with damaged neighbourhoods. The box now follows at once, and a point outside it counts
  as one on its border. 0.4.0 is not affected with its default number of iterations; it can be with other values of `n_iter` or
  `early_iters`.
- GPU engine: a fit that ends with an error frees the memory of its CUDA graphs; before, PyTorch kept it reserved.

## 0.4.0

### New

- **`transform` for new data.** `AnchorMap().fit(X)` keeps what is needed to place further rows on the fitted map:
  `model.transform(X_new)` returns their positions, on 2-D and 3-D maps, on the GPU and the CPU engine. The fitted
  map does not move, a row's position does not depend on the rest of the batch, nothing is random, and a row that
  equals a fitted row gets that row's position (`model.transform(X)` returns `model.embedding_`). Fitted models can
  be pickled. Calling `transform` before `fit` raises `NotFittedError`.
- **Novelty score.** `model.transform(X_new, return_novelty=True)` also returns, per row, its mean distance to its
  15 nearest fitted points divided by the same distance for those points among the fitted data: about 1 for rows
  like the fitted data, larger the less a row resembles them. Rows unlike the fitted data are still placed, beside
  their nearest fitted points; the score is how to tell.

### Fixed

- **3-D maps of large inputs lost their local structure in 0.3.0.** With `n_components=3`, above 30,000 rows on the
  GPU engine and above 5,000 rows on the CPU engine, the repulsion was computed on a grid coarser than the kernel
  it has to resolve, and neighbour recall dropped sharply at exactly those sizes. 2-D maps and smaller 3-D inputs
  were not affected. The grid now carries only the far part of the sums and the near part is summed exactly. If you
  made 3-D maps of inputs above these sizes with 0.3.0, fit them again.
- **Very wide 2-D maps, GPU engine.** The 2-D repulsion grid has a largest size; on a map wider than about 590 map
  units its cells grow past the size the last iterations ask for, and the repulsion between neighbouring points was
  computed with a large error (median 27 to 65 % on synthetic maps 700 to 920 units wide, about 5 % now). Ordinary
  data does not get there at default settings: it took 300,000 or more rows without any structure and
  `late_exaggeration` of 0.3 or less, and on those maps neighbour recall changed by less than 0.004. The GPU engine
  now uses the near/far split there. The CPU engine already used it on such maps because it was cheaper, and now
  uses it whenever its grid is capped. Maps below that width are computed as before (CPU: bit for bit).

### Changed

- CPU engine, 3-D: the repulsion is summed over all pairs up to 10,000 rows (was 5,000), which is exact and faster
  than the grid at those sizes.
- 3-D fits above the sizes named under "Fixed" take longer than in 0.3.0, because the near part of the repulsion is
  now computed.
- The wheel builds run the `transform` tests as well.
