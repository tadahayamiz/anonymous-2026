from path_ssl_stability.ids import make_split_id, make_feat_id

def test_split_id_deterministic():
    spec1 = dict(dataset_id="pcam_v1", img_size=96, indices_seed=0, n_samples=1000)
    spec2 = dict(n_samples=1000, indices_seed=0, img_size=96, dataset_id="pcam_v1")

    id1 = make_split_id(**spec1)
    id2 = make_split_id(**spec2)
    assert id1 == id2

def test_feat_id_deterministic():
    spec1 = dict(
        dataset_id="pcam_v1",
        split_id="abc123",
        pretrain_id="runA",
        ckpt_name="step_200.pt",
        layer="stage4",
        dtype="fp16",
    )
    spec2 = dict(
        dtype="fp16",
        layer="stage4",
        ckpt_name="step_200.pt",
        pretrain_id="runA",
        split_id="abc123",
        dataset_id="pcam_v1",
    )

    id1 = make_feat_id(**spec1)
    id2 = make_feat_id(**spec2)

    assert id1 == id2
