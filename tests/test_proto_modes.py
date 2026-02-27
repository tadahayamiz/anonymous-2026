import numpy as np


def test_cluster_top_m_by_centroid_basic():
    from path_ssl_stability.eval.graph_metrics import cluster_top_m_by_centroid

    # Two clusters in 2D
    X = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.8, 0.2],
            [0.0, 1.0],
            [0.1, 0.9],
            [0.2, 0.8],
        ],
        dtype=np.float32,
    )
    labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    protos = cluster_top_m_by_centroid(X=X, labels=labels, top_m=2)
    assert set(protos.keys()) == {0, 1}
    assert len(protos[0]) == 2
    assert len(protos[1]) == 2
    # Prototypes must belong to their clusters
    assert all(labels[i] == 0 for i in protos[0])
    assert all(labels[i] == 1 for i in protos[1])


def test_cluster_medoid_approx_returns_member():
    from path_ssl_stability.eval.graph_metrics import cluster_medoid_approx

    X = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ],
        dtype=np.float32,
    )
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    med = cluster_medoid_approx(X=X, labels=labels, candidates_L=2)
    assert set(med.keys()) == {0, 1}
    assert labels[med[0]] == 0
    assert labels[med[1]] == 1


def test_medoid_approx_deterministic_tie_break():
    from path_ssl_stability.eval.graph_metrics import cluster_medoid_approx

    # Perfectly symmetric cluster; tie should be broken by smallest node id
    X = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )
    labels = np.array([0, 0, 0], dtype=np.int64)
    med = cluster_medoid_approx(X=X, labels=labels, candidates_L=3)
    assert med[0] == 0
