from __future__ import annotations

from pathlib import Path


def test_feature_extraction_ignores_projector_shape_mismatch(tmp_path: Path) -> None:
    """Ensure exp20-style feature extraction loads encoder only.

    SimSiam/BT/DINO may use different projector/head dims.
    Feature extraction for retrieval should not depend on those shapes.
    """

    # 1) Train a tiny SimSiam model on toy data to create a checkpoint
    from experiments.exp10_ssl_pretrain.main import run

    cfg = {
        "seed": 0,
        "num_threads": 1,
        "output_root": str(tmp_path / "results"),
        "exp_name": "exp10_ssl_pretrain",
        "run_name": "simsiam_resnet",
        "append_timestamp": False,
        "dataset": {"kind": "toy", "data_root": "."},
        "train": {
            "img_size": 96,
            "batch_size": 8,
            "num_workers": 0,
            "epochs": 1,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "amp": False,
        },
        "checkpoint": {"save_last": True},
        "write_done_file": True,
        "ssl": {"method": "simsiam"},
        # Use small dims to increase chance of mismatch with exp20 defaults.
        "model": {
            "backbone": "resnet18",
            "imagenet_pretrained": False,
            "proj_hidden_dim": 64,
            "proj_out_dim": 64,
            "pred_hidden_dim": 32,
        },
    }
    run(cfg)

    run_dir = Path(cfg["output_root"]) / cfg["exp_name"] / cfg["run_name"]
    ckpt_path = run_dir / "ckpts" / "last.pt"
    assert ckpt_path.exists()

    # 2) Extract features from the encoder only (should not depend on projector shape)
    from torch.utils.data import DataLoader

    from path_ssl_stability.data.data import ToyPatchDataset
    from path_ssl_stability.eval.features import extract_features_multilayer_from_ckpt

    ds = ToyPatchDataset(length=16, img_size=96, seed=123)
    loaders = {"train": DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)}

    out = extract_features_multilayer_from_ckpt(
        ckpt_path=ckpt_path,
        loaders=loaders,
        device="cpu",
        layers=["stage4"],
        dtype="fp32",
    )
    assert "stage4" in out
    assert "train" in out["stage4"]
    X = out["stage4"]["train"].X
    assert X.shape[0] == 16
    assert X.shape[1] > 0
