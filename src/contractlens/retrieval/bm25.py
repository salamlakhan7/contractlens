import re
import numpy as np
from rank_bm25 import BM25Okapi

STOP = set(
    "a an and are as at be but by can do does for from has have how if in is it "
    "its of on or that the this to what when which who will with any".split()
)


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class BM25Index:
    """BM25 over all chunks (stable IDF); callers slice scores per contract."""

    def __init__(self, texts):
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def scores(self, query):
        return np.asarray(self.bm25.get_scores(tokenize(query)))