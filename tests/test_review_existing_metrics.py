"""Targeted estimator checks for the standalone historical-results audit."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("review_existing_metrics", Path(__file__).parents[1]/"scripts/review_existing_metrics.py")
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def test_sign_test_does_not_claim_significance_from_three_same_sign_seeds():
    assert review.exact_sign_p([-1, -2, -3]) == .25
    assert review.exact_sign_p([1, 2, 3]) == .25
    assert review.exact_sign_p([-1, 0, -3]) == .5
    assert review.exact_sign_p([0, 0]) == 1
    assert review.exact_sign_p([1, -2, -3]) == 1


def test_effective_count_distinguishes_uniform_and_concentrated_selectors():
    h, effective, inverse, maximum = review.entropy_stats(np.array([[.25]*4, [1.,0,0,0]]))
    assert h == pytest.approx([np.log(4),0])
    assert effective == pytest.approx([4,1])
    assert inverse == pytest.approx([4,1])
    assert maximum == pytest.approx([.25,1])
