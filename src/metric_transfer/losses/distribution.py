from __future__ import annotations

from typing import Sequence

import torch


def _as_2d(features: torch.Tensor) -> torch.Tensor:
    if features.ndim < 2:
        raise ValueError(f"features must have at least 2 dimensions, got {tuple(features.shape)}")
    if features.ndim == 2:
        return features
    return features.flatten(start_dim=1)


def covariance(features: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    """Unbiased covariance matrix for a feature batch."""
    x = _as_2d(features).float()
    if x.shape[0] <= 1:
        cov = x.new_zeros((x.shape[1], x.shape[1]))
    else:
        centered = x - x.mean(dim=0, keepdim=True)
        cov = centered.T @ centered / float(x.shape[0] - 1)
    if eps > 0:
        cov = cov + torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype) * eps
    return cov


def _matrix_sqrt_psd(matrix: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    matrix = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = torch.linalg.eigh(matrix.float())
    eigvals = eigvals.clamp_min(eps).sqrt()
    return (eigvecs * eigvals.unsqueeze(0)) @ eigvecs.T


def frechet_distance_to_stats(
    features: torch.Tensor,
    target_mean: torch.Tensor,
    target_cov: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Differentiable Frechet distance from batch features to frozen target stats."""
    x = _as_2d(features).float()
    target_mean = target_mean.to(device=x.device, dtype=torch.float32).flatten()
    target_cov = target_cov.to(device=x.device, dtype=torch.float32)

    pred_mean = x.mean(dim=0)
    pred_cov = covariance(x, eps=eps)
    target_cov = 0.5 * (target_cov + target_cov.T) + torch.eye(
        target_cov.shape[0], device=x.device, dtype=torch.float32
    ) * eps

    sqrt_pred_cov = _matrix_sqrt_psd(pred_cov, eps=eps)
    middle = sqrt_pred_cov @ target_cov @ sqrt_pred_cov
    covmean = _matrix_sqrt_psd(middle, eps=eps)

    mean_term = torch.sum((pred_mean - target_mean) ** 2)
    trace_term = torch.trace(pred_cov + target_cov - 2.0 * covmean)
    return mean_term + trace_term.clamp_min(0.0)


def frechet_distance_from_features(
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float = 1e-6,
    detach_target: bool = True,
) -> torch.Tensor:
    target = _as_2d(y).float()
    if detach_target:
        target = target.detach()
    return frechet_distance_to_stats(_as_2d(x), target.mean(dim=0), covariance(target, eps=eps), eps=eps)


def _off_diagonal_sum(matrix: torch.Tensor) -> torch.Tensor:
    return matrix.sum() - torch.diagonal(matrix).sum()


def polynomial_mmd2(
    x: torch.Tensor,
    y: torch.Tensor,
    degree: int = 3,
    gamma: float | None = None,
    coef0: float = 1.0,
    unbiased: bool = True,
    detach_target: bool = True,
) -> torch.Tensor:
    """KID-style polynomial-kernel MMD^2."""
    x = _as_2d(x).float()
    y = _as_2d(y).float()
    if detach_target:
        y = y.detach()
    if gamma is None:
        gamma = 1.0 / max(1, x.shape[1])

    k_xx = (gamma * (x @ x.T) + coef0).pow(degree)
    k_yy = (gamma * (y @ y.T) + coef0).pow(degree)
    k_xy = (gamma * (x @ y.T) + coef0).pow(degree)

    if unbiased and x.shape[0] > 1 and y.shape[0] > 1:
        xx = _off_diagonal_sum(k_xx) / (x.shape[0] * (x.shape[0] - 1))
        yy = _off_diagonal_sum(k_yy) / (y.shape[0] * (y.shape[0] - 1))
    else:
        xx = k_xx.mean()
        yy = k_yy.mean()
    return xx + yy - 2.0 * k_xy.mean()


def _pairwise_sq_dists(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x_norm = (x * x).sum(dim=1, keepdim=True)
    y_norm = (y * y).sum(dim=1, keepdim=True).T
    return (x_norm + y_norm - 2.0 * (x @ y.T)).clamp_min(0.0)


def rbf_mmd2(
    x: torch.Tensor,
    y: torch.Tensor,
    sigmas: Sequence[float] | torch.Tensor = (1.0, 2.0, 4.0, 8.0, 16.0),
    unbiased: bool = True,
    detach_target: bool = True,
) -> torch.Tensor:
    x = _as_2d(x).float()
    y = _as_2d(y).float()
    if detach_target:
        y = y.detach()

    if isinstance(sigmas, torch.Tensor):
        sigma_values = sigmas.to(device=x.device, dtype=torch.float32).flatten()
    else:
        sigma_values = torch.tensor(list(sigmas), device=x.device, dtype=torch.float32)

    d_xx = _pairwise_sq_dists(x, x)
    d_yy = _pairwise_sq_dists(y, y)
    d_xy = _pairwise_sq_dists(x, y)

    k_xx = x.new_zeros(d_xx.shape)
    k_yy = x.new_zeros(d_yy.shape)
    k_xy = x.new_zeros(d_xy.shape)
    for sigma in sigma_values:
        gamma = 1.0 / (2.0 * sigma.square().clamp_min(1e-12))
        k_xx = k_xx + torch.exp(-gamma * d_xx)
        k_yy = k_yy + torch.exp(-gamma * d_yy)
        k_xy = k_xy + torch.exp(-gamma * d_xy)

    if unbiased and x.shape[0] > 1 and y.shape[0] > 1:
        xx = _off_diagonal_sum(k_xx) / (x.shape[0] * (x.shape[0] - 1))
        yy = _off_diagonal_sum(k_yy) / (y.shape[0] * (y.shape[0] - 1))
    else:
        xx = k_xx.mean()
        yy = k_yy.mean()
    return xx + yy - 2.0 * k_xy.mean()
