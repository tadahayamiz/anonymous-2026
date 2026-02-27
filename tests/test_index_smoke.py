import numpy as np

from path_ssl_stability.artifacts import ArtifactStore
from path_ssl_stability.index import ensure_knn_index, IndexStore


def test_knn_index_roundtrip(tmp_path):
    store = ArtifactStore(tmp_path)

    # (N,D) embeddings
    X = np.random.randn(20, 8).astype(np.float32)

    ref1 = ensure_knn_index(
        artifact_store=store,
        feat_id="feat_dummy",
        X=X,
        k=5,
        metric="cosine",
        backend="bruteforce",
        cache_policy="use",
        manifest={"hello": "world"},
    )

    st = IndexStore(store)
    knn = st.load_knn(ref1.index_id)
    assert knn.shape == (20, 5)

    # Second call should reuse
    ref2 = ensure_knn_index(
        artifact_store=store,
        feat_id="feat_dummy",
        X=np.random.randn(20, 8).astype(np.float32),
        k=5,
        metric="cosine",
        backend="bruteforce",
        cache_policy="use",
    )
    assert ref1.index_id == ref2.index_id
