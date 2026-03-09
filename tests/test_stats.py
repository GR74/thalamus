"""Tests for statistical analysis modules."""

import numpy as np
import pandas as pd

from src.stats.permutation import permutation_test_paired, PermutationResult
from src.stats.bootstrap import bootstrap_ci, BootstrapCI


def test_permutation_test_significant():
    rng = np.random.default_rng(42)
    a = rng.normal(5, 1, 20)
    b = rng.normal(0, 1, 20)
    result = permutation_test_paired(a, b, n_permutations=1000)
    assert isinstance(result, PermutationResult)
    assert result.p_value < 0.05
    assert result.significant


def test_permutation_test_not_significant():
    rng = np.random.default_rng(42)
    a = rng.normal(0, 1, 20)
    b = rng.normal(0, 1, 20)
    result = permutation_test_paired(a, b, n_permutations=1000)
    assert isinstance(result, PermutationResult)
    # With same distribution, p should be high (but not guaranteed)
    assert result.p_value > 0.01


def test_bootstrap_ci():
    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    ci = bootstrap_ci(data, np.mean, n_bootstrap=1000)
    assert isinstance(ci, BootstrapCI)
    assert ci.ci_low < ci.estimate < ci.ci_high
    assert ci.confidence_level == 0.95
    assert 2.0 < ci.estimate < 4.0


def test_bootstrap_ci_narrow_for_constant():
    data = np.array([5.0, 5.0, 5.0, 5.0, 5.0])
    ci = bootstrap_ci(data, np.mean, n_bootstrap=1000)
    assert ci.ci_low == 5.0
    assert ci.ci_high == 5.0
