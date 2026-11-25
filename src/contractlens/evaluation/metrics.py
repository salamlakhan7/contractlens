import numpy as np


def is_hit(chunk, answers, frac=0.5, cap=200):
    """Chunk is a hit if it overlaps a gold span by >= min(frac*span, cap) characters."""
    for a in answers:
        span = a["end"] - a["start"]
        if span <= 0:
            continue
        ov = min(chunk["end"], a["end"]) - max(chunk["start"], a["start"])
        if ov >= min(frac * span, cap):
            return True
    return False


def first_hit_rank(ranked_chunks, answers):
    """1-based rank of the first hit; len+1 if there is none."""
    for r, c in enumerate(ranked_chunks, start=1):
        if is_hit(c, answers):
            return r
    return len(ranked_chunks) + 1


def rank_metrics(ranks, ks=(1, 3, 5)):
    ranks = np.asarray(ranks, dtype=float)
    out = {f"Recall@{k}": (ranks <= k).astype(float) for k in ks}
    out["MRR@10"] = np.where(ranks <= 10, 1.0 / ranks, 0.0)
    return out


def bootstrap_ci(values, groups, n_boot=2000, seed=0):
    """Mean with 95% CI, resampling whole groups (contracts), not single questions."""
    values = np.asarray(values, dtype=float)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    sums = np.bincount(inv, weights=values)
    cnts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return values.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)