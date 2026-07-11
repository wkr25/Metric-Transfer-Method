from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from .distribution import frechet_distance_to_stats, polynomial_mmd2, rbf_mmd2


@dataclass(frozen=True)
class FeatureStats:
    mean: torch.Tensor
    cov: torch.Tensor | None = None
    features: torch.Tensor | None = None


def load_feature_stats(path: str | Path) -> FeatureStats:
    path = Path(path)
    if path.suffix == ".pt":
        obj = torch.load(path, map_location="cpu")
    elif path.suffix == ".npz":
        import numpy as np

        obj_np = np.load(path)
        obj = {key: torch.from_numpy(obj_np[key]) for key in obj_np.files}
    else:
        raise ValueError(f"Unsupported stats file: {path}")

    mean = obj.get("mean", obj.get("mu", None))
    cov = obj.get("cov", obj.get("sigma", None))
    features = obj.get("features", obj.get("feats", None))
    if mean is None and features is not None:
        mean = features.float().mean(dim=0)
    if mean is None:
        raise ValueError(f"Stats file must contain mean/mu or features/feats: {path}")
    return FeatureStats(mean=mean.float(), cov=None if cov is None else cov.float(), features=features)


class FrozenFeatureDistributionLoss(nn.Module):
    """Apply a frozen image encoder, then compute FD/KID/MMD in feature space."""

    def __init__(
        self,
        feature_extractor: nn.Module,
        loss_type: str,
        stats_path: str | Path,
        weight: float = 1.0,
        normalize_features: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.feature_extractor = feature_extractor.eval()
        self.loss_type = loss_type
        self.weight = float(weight)
        self.normalize_features = bool(normalize_features)
        self.eps = float(eps)

        for param in self.feature_extractor.parameters():
            param.requires_grad_(False)

        stats = load_feature_stats(stats_path)
        self.register_buffer("target_mean", stats.mean.float())
        if stats.cov is not None:
            self.register_buffer("target_cov", stats.cov.float())
        else:
            self.target_cov = None
        if stats.features is not None:
            self.register_buffer("target_features", stats.features.float())
        else:
            self.target_features = None

    def _features(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.feature_extractor(images)
        if isinstance(feats, (tuple, list)):
            feats = feats[0]
        feats = feats.flatten(start_dim=1).float()
        if self.normalize_features:
            feats = torch.nn.functional.normalize(feats, dim=1)
        return feats

    def forward(self, generated_images: torch.Tensor) -> torch.Tensor:
        feats = self._features(generated_images)
        if self.loss_type in {"fd", "frechet", "feature_fd"}:
            if self.target_cov is None:
                raise RuntimeError("FD loss requires target covariance stats.")
            loss = frechet_distance_to_stats(feats, self.target_mean, self.target_cov, eps=self.eps)
        elif self.loss_type in {"kid", "polynomial_mmd"}:
            if self.target_features is None:
                raise RuntimeError("KID loss requires target feature samples.")
            loss = polynomial_mmd2(feats, self.target_features.to(feats.device), detach_target=True)
        elif self.loss_type in {"mmd", "rbf_mmd"}:
            if self.target_features is None:
                raise RuntimeError("MMD loss requires target feature samples.")
            loss = rbf_mmd2(feats, self.target_features.to(feats.device), detach_target=True)
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")
        return loss * self.weight

