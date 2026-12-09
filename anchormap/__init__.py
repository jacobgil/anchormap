"""AnchorMap: fast 2-D embeddings that keep both local neighbourhoods and the global layout.

    from anchormap import AnchorMap
    Y = AnchorMap().fit_transform(X)          # GPU when available, else CPU
"""
from anchormap._api import AnchorMap
from anchormap._params import PRESETS

__version__ = "0.1.0"
__all__ = ['AnchorMap', 'PRESETS', 'embed']


def embed(X, **params):
    """2-D embedding of X (n_samples x n_features) with AnchorMap(**params)."""
    return AnchorMap(**params).fit_transform(X)
