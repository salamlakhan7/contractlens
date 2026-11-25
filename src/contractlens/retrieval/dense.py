import os
import numpy as np


def cached_embeddings(embedder, texts, cache_path, show_progress=True):
    """Embed texts once and reuse the saved vectors on later runs."""
    if os.path.exists(cache_path):
        vecs = np.load(cache_path)
        if vecs.shape[0] == len(texts):
            return vecs
    vecs = embedder.encode(texts, show_progress=show_progress)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.save(cache_path, vecs)
    return vecs