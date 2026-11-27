import numpy as np
import pytest
from contractlens.retrieval.hybrid import rank_positions, rrf
from contractlens.retrieval.bm25 import tokenize


def test_rank_positions():
    assert list(rank_positions(np.array([0.1, 0.9, 0.5]))) == [3, 1, 2]


def test_rrf_single_list_matches_formula():
    out = rrf([np.array([0.9, 0.1])], k=60)
    assert out == pytest.approx([1 / 61, 1 / 62])


def test_rrf_rewards_agreement():
    a = np.array([3.0, 2.0, 1.0])
    b = np.array([3.0, 1.0, 2.0])
    assert int(np.argmax(rrf([a, b]))) == 0


def test_bm25_tokenizer_drops_stopwords_and_punctuation():
    assert tokenize("The Cap on Liability, if any!") == ["cap", "liability"]