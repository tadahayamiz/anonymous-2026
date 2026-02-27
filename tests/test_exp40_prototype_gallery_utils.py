import numpy as np


from experiments.exp40_exemplars.main import (
    _cluster_top_m_by_intra_degree,
    _edges_undirected_from_knn,
    _prototype_turnover,
)


def test_edges_undirected_from_knn_dedup_and_order() -> None:
    # 0 connected to 1,2; 1 connected to 0,2; 2 connected to 0,1
    knn = np.asarray([[1, 2], [0, 2], [0, 1]], dtype=np.int64)
    edges = _edges_undirected_from_knn(knn)
    # Expect undirected unique edges: (0,1),(0,2),(1,2)
    assert edges.shape == (3, 2)
    assert set(map(tuple, edges.tolist())) == {(0, 1), (0, 2), (1, 2)}


def test_cluster_top_m_by_intra_degree_picks_high_degree_then_low_id() -> None:
    # Two clusters: {0,1,2} and {3,4}
    labels = np.asarray([0, 0, 0, 1, 1], dtype=np.int64)
    # In cluster 0: edges (0,1),(1,2) -> node 1 degree=2, 0 degree=1, 2 degree=1
    # In cluster 1: edge (3,4) -> both degree=1
    edges = np.asarray([[0, 1], [1, 2], [3, 4]], dtype=np.int64)
    top = _cluster_top_m_by_intra_degree(edges_undirected=edges, labels=labels, top_m=2)
    assert top[0] == [1, 0]  # node 1 first, then tie between 0 and 2 -> lower id
    assert top[1] == [3, 4]


def test_prototype_turnover_is_set_based() -> None:
    a = {0: [1, 2], 1: [3]}
    b = {7: [2, 4]}
    t = _prototype_turnover(proto_a=a, proto_b=b)
    # set_a={1,2,3}, set_b={2,4} -> survival=1/3, turnover=2/3
    assert abs(t["survival"] - (1.0 / 3.0)) < 1e-6
    assert abs(t["turnover"] - (2.0 / 3.0)) < 1e-6
