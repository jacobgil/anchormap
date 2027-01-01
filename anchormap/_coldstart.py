"""The first fit of a process. Some one-off work of the libraries (Triton hashes its own files; cuBLAS, cuSOLVER and PyTorch's sorting
and selection kernels are loaded on first use) runs in background threads while the engine is imported and the fit begins.

No effect on the map: the threads use their own random generator and tensors, and what fails or is not finished there the fit does
itself. CUDA graphs must not be recorded while another thread issues work, so the recorder calls wait() first (_gpu_graph.py)."""
import threading

_threads = None


def _hash():
    from triton.compiler.compiler import triton_key
    triton_key()                      # cached by Triton; the hashing releases the interpreter lock


def _libraries():
    import torch
    with torch.no_grad():
        g = torch.Generator('cuda'); g.manual_seed(0)
        a = torch.eye(64, device='cuda') + 0.1; h = a.half(); i = torch.arange(64, device='cuda')
        a @ a; h @ h; a.double() @ a.double()
        torch.linalg.eigh(a.double()); torch.linalg.solve(a, a[:, :2]); torch.cdist(a, a)
        a.sort(1); h.topk(3, 1); a.topk(3, 1); a.quantile(0.5); a.median(); a.cumsum(0); (a > 0).nonzero()
        torch.multinomial(a[0], 3, generator=g); torch.randperm(99, generator=g, device='cuda'); torch.randn(8, generator=g, device='cuda')
        torch.bincount(i); torch.unique(i, return_inverse=True); torch.fft.irfft2(torch.fft.rfft2(a))


def _quiet(work):
    try:
        work()
    except Exception:
        pass


def start():
    """Start the threads (first call of the process only)."""
    global _threads
    if _threads is None:
        _threads = [threading.Thread(target=_quiet, args=(w,), daemon=True, name='anchormap-coldstart') for w in (_hash, _libraries)]
        for t in _threads:
            t.start()


def wait():
    """Return when no thread of start() is running."""
    for t in _threads or ():
        t.join()
