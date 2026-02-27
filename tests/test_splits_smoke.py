import torch
from path_ssl_stability.artifacts import ArtifactStore
from path_ssl_stability.splits import ensure_split_indices

def test_split_indices_roundtrip(tmp_path):
    store = ArtifactStore(tmp_path)

    split_spec = dict(dataset_id="pcam_v1", img_size=96, indices_seed=0, n_samples=10)

    def builder(split_id, split_dir):
        return {"train": torch.arange(10), "query": torch.arange(5)}

    ref1 = ensure_split_indices(
        artifact_store=store, split_spec=split_spec, builder=builder, cache_policy="use"
    )
    ref2 = ensure_split_indices(
        artifact_store=store, split_spec=split_spec, builder=lambda sid, sdir: {"train": torch.arange(999)}, cache_policy="use"
    )

    assert ref1.split_id == ref2.split_id

    obj = torch.load(str(ref1.indices_path), map_location="cpu")
    assert torch.equal(obj["train"], torch.arange(10))
    assert torch.equal(obj["query"], torch.arange(5))
