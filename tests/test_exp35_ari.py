import numpy as np

from path_ssl_stability.metrics.partition import adjusted_rand_index


def test_adjusted_rand_index_label_permutation_invariant() -> None:
    # 3 clusters, perfectly matching partition but permuted labels
    a = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    b = np.array([2, 2, 0, 0, 1, 1], dtype=np.int64)
    ari = adjusted_rand_index(a, b, K=3)
    assert ari == 1.0


def test_adjusted_rand_index_random_is_near_zero() -> None:
    rng = np.random.default_rng(0)
    n = 200
    K = 5
    a = rng.integers(0, K, size=n, dtype=np.int64)
    b = rng.integers(0, K, size=n, dtype=np.int64)
    ari = adjusted_rand_index(a, b, K=K)
    # Not asserting exact value; just sanity-range.
    assert -0.2 <= ari <= 0.2
