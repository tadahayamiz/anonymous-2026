import torch
from pathlib import Path
from path_ssl_stability.artifacts import ArtifactStore
from path_ssl_stability.features import ArtifactFeatureStore

def test_feature_store_roundtrip(tmp_path):
    store = ArtifactStore(tmp_path)
    feat_store = ArtifactFeatureStore(store)

    feat_id = "test_feat"
    split = "train"

    dummy = dict(
        X=torch.randn(10, 32),
        y=torch.randint(0, 2, (10,))
    )

    feat_store.set(feat_id, split, dummy)

    loaded = feat_store.get(feat_id, split)

    assert loaded is not None
    assert loaded.X.shape == (10, 32)


import json

def test_manifest_written(tmp_path):
    store = ArtifactStore(tmp_path)
    feat_store = ArtifactFeatureStore(store)

    feat_id = "test_feat"
    manifest = {"feat_id": feat_id, "hello": "world"}

    feat_store.write_manifest(feat_id, manifest)

    manifest_path = store.feat_dir(feat_id) / "manifest.json"
    assert manifest_path.exists()

    got = json.loads(manifest_path.read_text())
    assert got["feat_id"] == feat_id

