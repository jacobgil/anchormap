"""AnchorMap: fast 2-D embeddings that keep both local neighbourhoods and the global layout.

    from anchormap import AnchorMap
    Y = AnchorMap().fit_transform(X)          # GPU when available, else CPU
"""
import os as _os
import sys as _sys

if _sys.platform == 'darwin':
    # macOS wheels carry LLVM's OpenMP runtime, and faiss-cpu (and PyTorch) ship their own copy; two copies in one
    # process abort with "OMP: Error #15" unless this is set. They are not used concurrently here.
    _os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

from anchormap._api import AnchorMap, NotFittedError
from anchormap._params import PRESETS

__version__ = "0.5.0"
__all__ = ['AnchorMap', 'NotFittedError', 'PRESETS', 'embed']


def embed(X, **params):
    """2-D embedding of X (n_samples x n_features) with AnchorMap(**params)."""
    return AnchorMap(**params).fit_transform(X)
