from __future__ import annotations


def test_aug_policy_bt_canonical_defaults() -> None:
    """exp12 builder path should resolve BT augmentation to canonical defaults.

    This test is torchvision-free; it only validates the numeric policy.
    """
    from path_ssl_stability.data.aug_policy import (
        BT_CANONICAL_COLOR_JITTER,
        BT_CANONICAL_GAUSSIAN_BLUR,
        resolve_aug_name,
        resolve_bt_params,
    )

    cfg = {"ssl": {"method": "bt"}, "aug": "auto"}
    assert resolve_aug_name(cfg, method="bt") == "bt"
    cj, gb = resolve_bt_params(cfg)
    assert cj == BT_CANONICAL_COLOR_JITTER
    assert gb == BT_CANONICAL_GAUSSIAN_BLUR


def test_bt_resnet_factory_matches_direct_model_one_step() -> None:
    """BT-ResNet components built via factory should match direct construction.

    We verify:
      - forward outputs match at init (given the same seed)
      - BT loss matches
      - a single optimizer step leads to identical parameters

    This is a lightweight proxy for "builder refactor does not change BT".
    """
    import torch

    from path_ssl_stability.models.models import ResNet18EncoderWithProjector
    from path_ssl_stability.models.factory import build_ssl_components
    from path_ssl_stability.ssl import BarlowTwinsLoss
    from path_ssl_stability.utils import set_seed

    # Keep CPU runs deterministic and avoid rare thread deadlocks in minimal CI.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    device = torch.device("cpu")
    set_seed(123)

    # Direct (exp10-style)
    m_direct = ResNet18EncoderWithProjector(proj_hidden_dim=2048, proj_out_dim=256).to(device)
    loss_direct = BarlowTwinsLoss(lambda_offdiag=0.005).to(device)
    opt_direct = torch.optim.AdamW(m_direct.parameters(), lr=0.2, weight_decay=1e-6)

    # Factory (exp12-style)
    set_seed(123)
    cfg = {
        "ssl": {"method": "bt", "lambda_offdiag": 0.005},
        "model": {"backbone": "resnet18", "proj_hidden_dim": 2048, "proj_out_dim": 256},
    }
    built = build_ssl_components(cfg)
    m_factory = built.model.to(device)
    loss_factory = built.loss.to(device)
    opt_factory = torch.optim.AdamW(m_factory.parameters(), lr=0.2, weight_decay=1e-6)

    # Same synthetic batch
    x1 = torch.randn(4, 3, 64, 64, device=device)
    x2 = torch.randn(4, 3, 64, 64, device=device)

    m_direct.train()
    m_factory.train()

    _h1, z1 = m_direct(x1)
    _h2, z2 = m_direct(x2)
    ld = loss_direct(z1, z2)

    _h1f, z1f = m_factory(x1)
    _h2f, z2f = m_factory(x2)
    lf = loss_factory(z1f, z2f)

    assert torch.allclose(z1, z1f, atol=0, rtol=0)
    assert torch.allclose(z2, z2f, atol=0, rtol=0)
    assert torch.allclose(ld, lf, atol=0, rtol=0)

    # One identical optimizer step
    opt_direct.zero_grad(set_to_none=True)
    opt_factory.zero_grad(set_to_none=True)
    ld.backward()
    lf.backward()
    opt_direct.step()
    opt_factory.step()

    sd_d = m_direct.state_dict()
    sd_f = m_factory.state_dict()
    assert sd_d.keys() == sd_f.keys()
    for k in sd_d.keys():
        assert torch.allclose(sd_d[k], sd_f[k], atol=0, rtol=0), f"param mismatch: {k}"


def test_bt_resnet_factory_matches_direct_model_multi_step() -> None:
    """A few training steps should remain identical (CPU, AMP off).

    This catches accidental differences in optimizer usage or loss scaling logic
    introduced by the builder refactor.
    """
    import torch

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
    set_seed(999)

    m_direct = ResNet18EncoderWithProjector(proj_hidden_dim=2048, proj_out_dim=256).to(device)
    loss_direct = BarlowTwinsLoss(lambda_offdiag=0.005).to(device)
    opt_direct = torch.optim.AdamW(m_direct.parameters(), lr=0.05, weight_decay=1e-6)

    set_seed(999)
    cfg = {
        "ssl": {"method": "bt", "lambda_offdiag": 0.005},
        "model": {"backbone": "resnet18", "proj_hidden_dim": 2048, "proj_out_dim": 256},
    }
    built = build_ssl_components(cfg)
    m_factory = built.model.to(device)
    loss_factory = built.loss.to(device)
    opt_factory = torch.optim.AdamW(m_factory.parameters(), lr=0.05, weight_decay=1e-6)

    m_direct.train()
    m_factory.train()

    # Deterministic synthetic batches (fixed ahead of time)
    batches = []
    g = torch.Generator().manual_seed(2024)
    for _ in range(5):
        x1 = torch.randn(4, 3, 64, 64, generator=g, device=device)
        x2 = torch.randn(4, 3, 64, 64, generator=g, device=device)
        batches.append((x1, x2))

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
        ld.backward()
        lf.backward()
        opt_direct.step()
        opt_factory.step()

    sd_d = m_direct.state_dict()
    sd_f = m_factory.state_dict()
    assert sd_d.keys() == sd_f.keys()
    for k in sd_d.keys():
        assert torch.allclose(sd_d[k], sd_f[k], atol=0, rtol=0), f"param mismatch: {k}"
