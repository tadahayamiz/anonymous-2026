from __future__ import annotations


def _collect_first(loader, n: int = 20):
    out = []
    for batch in loader:
        # batch = (idx, py_r, np_r, torch_r)
        idx, py_r, np_r, th_r = batch
        for i in range(idx.shape[0]):
            out.append((int(idx[i]), float(py_r[i]), float(np_r[i]), float(th_r[i])))
            if len(out) >= n:
                return out
    return out


def test_dataloader_shuffle_order_is_reproducible_across_builds() -> None:
    """Two DataLoaders built with the same seed should yield the same shuffled order.

    This is the most common source of "same config but different convergence" in SSL.
    We validate both single-worker and multi-worker loaders.
    """

    import random
    import numpy as np
    import torch
    from torch.utils.data import Dataset, DataLoader

    from path_ssl_stability.data.data import _make_torch_generator, _seed_worker
    from path_ssl_stability.utils import set_seed

    class ToyIdxDataset(Dataset):
        def __init__(self, n: int = 64):
            self.n = n

        def __len__(self):
            return self.n

        def __getitem__(self, idx: int):
            # Exercise all RNG streams; if worker seeding drifts, these drift.
            return (
                idx,
                random.random(),
                float(np.random.rand()),
                float(torch.rand(1).item()),
            )

    ds = ToyIdxDataset(128)

    for num_workers in (0, 2):
        set_seed(123)
        g1 = _make_torch_generator(123)
        l1 = DataLoader(
            ds,
            batch_size=8,
            shuffle=True,
            num_workers=num_workers,
            worker_init_fn=_seed_worker if num_workers > 0 else None,
            generator=g1,
            drop_last=False,
        )
        a = _collect_first(l1, n=40)

        set_seed(123)
        g2 = _make_torch_generator(123)
        l2 = DataLoader(
            ds,
            batch_size=8,
            shuffle=True,
            num_workers=num_workers,
            worker_init_fn=_seed_worker if num_workers > 0 else None,
            generator=g2,
            drop_last=False,
        )
        b = _collect_first(l2, n=40)

        assert a == b, f"shuffle order / RNG drifted for num_workers={num_workers}"
