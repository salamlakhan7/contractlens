import numpy as np


def rank_positions(scores):
    """1-based rank of each item (1 = highest score)."""
    order = np.argsort(-scores, kind="stable")
    pos = np.empty(len(scores), dtype=int)
    pos[order] = np.arange(1, len(scores) + 1)
    return pos


def rrf(score_lists, k=60):
    """Reciprocal Rank Fusion: sum of 1 / (k + rank) over each ranking."""
    total = np.zeros(len(score_lists[0]))
    for s in score_lists:
        total += 1.0 / (k + rank_positions(s))
    return total