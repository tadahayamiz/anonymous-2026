import json

from path_ssl_stability.artifacts import ArtifactStore
from path_ssl_stability.eval import ensure_eval


def test_eval_roundtrip(tmp_path):
    store = ArtifactStore(root_dir=str(tmp_path))

    index_ids = {
        "ckptA": {"10": "index_aaa", "20": "index_bbb"},
        "ckptB": {"10": "index_ccc", "20": "index_ddd"},
    }
    query_set_id = "pcam_v1:split_xxx:val"
    eval_cfg = {"split": "val", "ks": [10, 20], "pair_mode": "consecutive"}
    metrics = {"pairs": [{"a": "ckptA", "b": "ckptB", "by_k": {"10": {"jaccard": 0.1}}}]}

    ref1 = ensure_eval(
        artifact_store=store,
        index_ids=index_ids,
        query_set_id=query_set_id,
        eval_cfg=eval_cfg,
        metrics=metrics,
        cache_policy="use",
    )

    # second call with same spec should reuse
    ref2 = ensure_eval(
        artifact_store=store,
        index_ids=index_ids,
        query_set_id=query_set_id,
        eval_cfg=eval_cfg,
        metrics={"pairs": []},
        cache_policy="use",
    )

    assert ref1.eval_id == ref2.eval_id
    assert ref1.manifest_path.exists()
    assert ref1.metrics_path.exists()

    man = json.loads(ref1.manifest_path.read_text())
    assert man["eval_id"] == ref1.eval_id
    assert man["query_set_id"] == query_set_id
