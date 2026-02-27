import numpy as np

from path_ssl_stability.eval.graph_metrics import (
    edge_overlap_ratio,
    knn_edges,
    node_jaccard_topk,
    normalized_mutual_information,
)


def test_node_jaccard_topk_basic():
    knn_a = np.array(
        [
            [1, 2],
            [0, 2],
            [0, 1],
        ],
        dtype=np.int64,
    )
    knn_b = np.array(
        [
            [2, 1],  # same set
            [2, 0],  # same set
            [1, 0],  # same set
        ],
        dtype=np.int64,
    )
    j = node_jaccard_topk(knn_a, knn_b)
    assert j.shape == (3,)
    assert np.allclose(j, 1.0)


def test_knn_edges_and_overlap_mutual():
    # 0<->1 mutual, 0->2 not mutual, 1->2 mutual if both contain
    knn_a = np.array(
        [
            [1, 2],
            [0, 2],
            [1, 0],
        ],
        dtype=np.int64,
    )
    knn_b = np.array(
        [
            [1, 2],
            [0, 2],
            [0, 1],
        ],
        dtype=np.int64,
    )

    ea = knn_edges(knn_a, mode="mutual")
    eb = knn_edges(knn_b, mode="mutual")

    # Both should at least include undirected (0,1)
    assert (ea[:, 0] <= ea[:, 1]).all()
    assert (eb[:, 0] <= eb[:, 1]).all()

    assert ((ea == np.array([0, 1])).all(axis=1)).any()
    assert ((eb == np.array([0, 1])).all(axis=1)).any()

    # Overlap ratio in [0,1]
    r = edge_overlap_ratio(ea, eb)
    assert 0.0 <= r <= 1.0


def test_normalized_mutual_information_sanity():
    a = [0, 0, 1, 1]
    b = [1, 1, 0, 0]
    nmi = normalized_mutual_information(a, b)
    # Perfect agreement up to label permutation => NMI == 1
    assert np.isclose(nmi, 1.0)

    c = [0, 1, 0, 1]
    nmi2 = normalized_mutual_information(a, c)
    assert 0.0 <= nmi2 <= 1.0
