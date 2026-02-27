import json

from path_ssl_stability.artifacts import ArtifactStore
from path_ssl_stability.eval import ensure_eval, write_exemplars


def test_write_exemplars_roundtrip(tmp_path):
    store = ArtifactStore(tmp_path)

    # Create a minimal eval artifact
    eval_ref = ensure_eval(
        artifact_store=store,
        index_ids={"ckpt": {"10": "index_x"}},
        query_set_id="pcam:split:train",
        eval_cfg={"ks": [10]},
        metrics={"ok": True},
        cache_policy="refresh",
    )

    exemplars = {"eval_id": eval_ref.eval_id, "query_indices": [0, 1], "neighbors": {}}
    ex_ref = write_exemplars(
        artifact_store=store,
        eval_id=eval_ref.eval_id,
        exemplars=exemplars,
        cache_policy="refresh",
    )

    assert ex_ref.exemplars_path is not None
    assert ex_ref.exemplars_path.exists()
    got = json.loads(ex_ref.exemplars_path.read_text())
    assert got["eval_id"] == eval_ref.eval_id
