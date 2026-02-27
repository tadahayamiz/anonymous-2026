from __future__ import annotations

from pathlib import Path

import torch

from path_ssl_stability.utils import TrainState, save_checkpoint


def test_save_checkpoint_can_omit_optimizer(tmp_path: Path) -> None:
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    # Run one step to populate optimizer state
    x = torch.randn(8, 4)
    y = model(x).sum()
    y.backward()
    opt.step()

    ckpt_path = tmp_path / "ckpt.pt"
    state = TrainState(epoch=0, step=1, seen_samples=8)

    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=None,
        state=state,
        extra={"note": "no_opt"},
        save_optimizer=False,
    )

    obj = torch.load(str(ckpt_path), map_location="cpu")
    assert "model" in obj
    assert "optimizer" not in obj
    assert obj["state"]["step"] == 1
