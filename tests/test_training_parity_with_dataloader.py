from __future__ import annotations


def test_bt_parity_with_dataloader_and_stochastic_views() -> None:
    """Builder refactor should not change training given identical batches.

    This extends the existing multi-step parity test by introducing a DataLoader
    and stochastic two-crop views. We make the stochasticity reproducible via
    the loader generator + worker_init_fn.
    """

    import torch
    from torch.utils.data import Dataset, DataLoader

    from path_ssl_stability.data.data import _make_torch_generator, _seed_worker
    from path_ssl_stability.models.models import ResNet18EncoderWithProjector
    from path_ssl_stability.models.factory import build_ssl_components
    from path_ssl_stability.ssl import BarlowTwinsLoss
    from path_ssl_stability.utils import set_seed

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    device = torch.device("cpu")

    class RandomNoiseTwoCrop:
        def __init__(self, strength: float = 0.05):
            self.strength = float(strength)

        def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # stochastic but should be reproducible given fixed RNG stream
            n1 = torch.randn_like(x) * self.strength
            n2 = torch.randn_like(x) * self.strength
            return x + n1, x + n2

    class ToyImageDataset(Dataset):
        def __init__(self, n: int = 64, size: int = 32, transform=None):
            self.n = n
            self.size = size
            self.transform = transform
            # Deterministic base images
            g = torch.Generator().manual_seed(777)
            self.base = torch.randn(n, 3, size, size, generator=g)

        def __len__(self):
            return self.n

        def __getitem__(self, idx: int):
            x = self.base[idx]
            if self.transform is None:
                return x, x
            return self.transform(x)

    # Build a reproducible loader and *materialize* a few batches.
    ds = ToyImageDataset(n=80, size=32, transform=RandomNoiseTwoCrop(0.05))

    def get_batches(seed: int, num_workers: int):
        set_seed(seed)
        g = _make_torch_generator(seed)
        loader = DataLoader(
            ds,
            batch_size=8,
            shuffle=True,
            num_workers=num_workers,
            worker_init_fn=_seed_worker if num_workers > 0 else None,
            generator=g,
            drop_last=True,
        )
        batches = []
        for i, (x1, x2) in enumerate(loader):
            batches.append((x1.to(device), x2.to(device)))
            if i >= 4:
                break
        return batches

    # Ensure loader stochasticity is reproducible (single- and multi-worker).
    for nw in (0, 2):
        b1 = get_batches(seed=42, num_workers=nw)
        b2 = get_batches(seed=42, num_workers=nw)
        assert len(b1) == len(b2)
        for (x1a, x2a), (x1b, x2b) in zip(b1, b2):
            assert torch.allclose(x1a, x1b, atol=0, rtol=0)
            assert torch.allclose(x2a, x2b, atol=0, rtol=0)

    # Train direct vs factory on the same materialized batches.
    batches = get_batches(seed=101, num_workers=2)

    set_seed(999)
    m_direct = ResNet18EncoderWithProjector(proj_hidden_dim=128, proj_out_dim=64).to(device)
    loss_direct = BarlowTwinsLoss(lambda_offdiag=0.005).to(device)
    opt_direct = torch.optim.AdamW(m_direct.parameters(), lr=0.05, weight_decay=1e-6)

    set_seed(999)
    cfg = {
        "ssl": {"method": "bt", "lambda_offdiag": 0.005},
        "model": {"backbone": "resnet18", "proj_hidden_dim": 128, "proj_out_dim": 64},
    }
    built = build_ssl_components(cfg)
    m_factory = built.model.to(device)
    loss_factory = built.loss.to(device)
    opt_factory = torch.optim.AdamW(m_factory.parameters(), lr=0.05, weight_decay=1e-6)

    m_direct.train(); m_factory.train()
    for x1, x2 in batches:
        _h1, z1 = m_direct(x1)
        _h2, z2 = m_direct(x2)
        ld = loss_direct(z1, z2)

        _h1f, z1f = m_factory(x1)
        _h2f, z2f = m_factory(x2)
        lf = loss_factory(z1f, z2f)

        assert torch.allclose(ld, lf, atol=0, rtol=0)

        opt_direct.zero_grad(set_to_none=True)
        opt_factory.zero_grad(set_to_none=True)
        ld.backward(); lf.backward()
        opt_direct.step(); opt_factory.step()

    sd_d = m_direct.state_dict()
    sd_f = m_factory.state_dict()
    assert sd_d.keys() == sd_f.keys()
    for k in sd_d.keys():
        assert torch.allclose(sd_d[k], sd_f[k], atol=0, rtol=0), f"param mismatch: {k}"
