import numpy as np
from contractlens.evaluation.metrics import is_hit, first_hit_rank, rank_metrics, bootstrap_ci


def ans(start, end):
    return [{"start": start, "end": end}]


def test_is_hit_needs_half_of_a_short_answer():
    assert is_hit({"start": 0, "end": 100}, ans(50, 150))        # overlap 50 of a 100-char span
    assert not is_hit({"start": 0, "end": 99}, ans(50, 150))     # overlap 49


def test_is_hit_caps_requirement_at_200_chars():
    assert is_hit({"start": 0, "end": 200}, ans(0, 1000))
    assert not is_hit({"start": 0, "end": 199}, ans(0, 1000))


def test_empty_span_never_hits():
    assert not is_hit({"start": 0, "end": 100}, ans(10, 10))


def test_first_hit_rank():
    miss, hit = {"start": 500, "end": 600}, {"start": 0, "end": 100}
    assert first_hit_rank([miss, hit, miss], ans(0, 100)) == 2
    assert first_hit_rank([miss, miss], ans(0, 100)) == 3


def test_rank_metrics():
    m = rank_metrics([1, 3, 6, 11])
    assert list(m["Recall@1"]) == [1, 0, 0, 0]
    assert list(m["Recall@5"]) == [1, 1, 0, 0]
    assert np.allclose(m["MRR@10"], [1, 1 / 3, 1 / 6, 0])


def test_bootstrap_ci_constant_values():
    mean, lo, hi = bootstrap_ci([1, 1, 1, 1], ["a", "a", "b", "b"], n_boot=200)
    assert mean == 1 and lo == 1 and hi == 1