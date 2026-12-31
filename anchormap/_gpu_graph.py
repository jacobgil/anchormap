"""CUDA-graph runner for the main iteration loop (removes the host launch overhead that dominates small inputs).

GraphRunner(key, fn): the first call for a key runs fn eagerly (compiles kernels, creates FFT plans); the second
captures fn into a CUDA graph and replays it; later calls only replay. fn must read and write only tensors that stay
at fixed addresses (static buffers), and all its scalars must come from device tensors."""
import time

import torch

from anchormap import _coldstart


class GraphRunner:
    def __init__(self):
        self.g = {}
        self.made = []                   # every graph, also one whose recording failed
        self.seen = set()
        self.pool = torch.cuda.graph_pool_handle()
        self.n_capt = 0
        self.t_capt = 0.0
        self.stream = None

    def __call__(self, key, fn):
        e = self.g.get(key)
        if e is not None:
            e.replay()
            return
        if key not in self.seen:
            self.seen.add(key)
            fn()
            return
        t0 = time.perf_counter()
        _coldstart.wait()                # nothing else may use the GPU from this process during a capture
        g = torch.cuda.CUDAGraph(); self.made.append(g)
        # capture_begin / capture_end on a side stream (what torch.cuda.graph does, without its per-capture
        # gc.collect() and empty_cache(), which cost ~25 ms each here)
        if self.stream is None:
            self.stream = torch.cuda.Stream()
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        with torch.cuda.stream(self.stream):
            g.capture_begin(pool=self.pool)
            try:
                fn()
            finally:
                g.capture_end()
        cur.wait_stream(self.stream)
        self.g[key] = g
        self.n_capt += 1
        g.replay()
        self.t_capt += time.perf_counter() - t0

    def close(self):
        """Free the graphs and give their memory back. PyTorch keeps the pool of a freed graph reserved until empty_cache(), later graphs
        have pools of their own, and while a graph is recorded nothing can be given back: without this call the pools of all fits of a
        process add up."""
        torch.cuda.synchronize()
        for g in self.made:
            g.reset()
        self.g.clear(); self.made.clear(); self.pool = None
        torch.cuda.empty_cache()
