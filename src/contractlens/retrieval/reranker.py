import numpy as np
from sentence_transformers import CrossEncoder

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self, name=DEFAULT_RERANKER, max_length=256):
        self.name = name
        try:
            self.model = CrossEncoder(name, max_length=max_length)
        except TypeError:
            self.model = CrossEncoder(name)

    def score(self, pairs, batch_size=32, show_progress=False):
        out = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=show_progress)
        return np.asarray(out, dtype=float).reshape(-1)