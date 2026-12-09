import os
METHODS = [('AnchorMap', os.environ.get('OURS', 'anchormap-q')), ('t-SNE', 'tsne'), ('UMAP', 'umap'), ('PaCMAP', 'pacmap'),
           ('DREAMS', 'dreams'), ('PCA', 'pca')]
