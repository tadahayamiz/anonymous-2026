import numpy as np


from path_ssl_stability.eval.graph_metrics import (
    cluster_top_m_by_intra_degree,
    gallery_set_from_prototypes,
    jaccard_index,
)


def test_jaccard_index_symmetry_and_edges() -> None:
    a = {1, 2, 3}
    b = {3, 4}
    assert jaccard_index(a, b) == jaccard_index(b, a)
    assert jaccard_index(set(), set()) == 1.0
    assert jaccard_index({1}, set()) == 0.0


def test_cluster_top_m_by_intra_degree_basic() -> None:
    # Two clusters: {0,1,2} and {3,4}
    labels = np.asarray([0, 0, 0, 1, 1], dtype=np.int64)
    # Undirected edges within clusters
    edges = np.asarray(
        [
            [0, 1],
            [1, 2],
            [0, 2],
            [3, 4],
        ],
        dtype=np.int64,
    )

    protos = cluster_top_m_by_intra_degree(edges_undirected=edges, labels=labels, top_m=1)
    # For cluster 0, node 0/1/2 all have degree 2, deterministic tie-break picks smallest id.
    assert protos[0] == [0]
    # For cluster 1, both nodes have degree 1, picks smallest id.
    assert protos[1] == [3]

    gal = gallery_set_from_prototypes(protos)
    assert gal == {0, 3}


def test_cluster_top_m_handles_small_cluster() -> None:
    labels = np.asarray([0, 0, 1], dtype=np.int64)
    edges = np.asarray([[0, 1]], dtype=np.int64)
    protos = cluster_top_m_by_intra_degree(edges_undirected=edges, labels=labels, top_m=5)
    assert set(protos[0]) == {0, 1}
    assert set(protos[1]) == {2}
