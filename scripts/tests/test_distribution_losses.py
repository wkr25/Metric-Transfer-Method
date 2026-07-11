from __future__ import annotations

import torch

from metric_transfer.losses import (
    frechet_distance_from_features,
    polynomial_mmd2,
    rbf_mmd2,
)


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(16, 8, requires_grad=True)
    y = torch.randn(16, 8)

    losses = {
        "fd": frechet_distance_from_features(x, y),
        "kid": polynomial_mmd2(x, y),
        "mmd": rbf_mmd2(x, y),
    }
    total = sum(losses.values())
    total.backward()

    for name, value in losses.items():
        print(name, float(value.detach()))
    print("grad_norm", float(x.grad.norm()))
    assert torch.isfinite(total)
    assert x.grad is not None and torch.isfinite(x.grad).all()


if __name__ == "__main__":
    main()

