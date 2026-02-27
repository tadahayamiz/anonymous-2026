import numpy as np

from path_ssl_stability.eval.graph_metrics import partition_flip_rate


def test_partition_flip_rate_permutation_invariant():
    # Same partition up to label permutation -> flip_rate = 0
    a = np.array([0, 0, 1, 1, 2, 2])
    b = np.array([1, 1, 2, 2, 0, 0])
    fr = partition_flip_rate(a, b)
    assert fr == 0.0


def test_partition_flip_rate_partial_mismatch():
    # One item changes cluster membership
    a = np.array([0, 0, 1, 1])
    b = np.array([0, 1, 1, 1])
    fr = partition_flip_rate(a, b)
    assert 0.0 < fr < 1.0
    # best match should be 3/4 correct
    assert np.isclose(fr, 0.25)


def test_partition_flip_rate_different_num_clusters():
    # Different number of clusters should still work via padding
    a = np.array([0, 0, 1, 1, 2, 2])
    b = np.array([0, 0, 0, 1, 1, 1])
    fr = partition_flip_rate(a, b)
    assert 0.0 <= fr <= 1.0
