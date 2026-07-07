import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _make_norm_tensors(mean, std, device):
    mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return mean_t, std_t


def preprocess_images(x: torch.Tensor, mean_t: torch.Tensor, std_t: torch.Tensor, target_size: int):
    if x.shape[-2] != target_size or x.shape[-1] != target_size:
        x = F.interpolate(
            x,
            size=(target_size, target_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
    return (x - mean_t) / std_t


class TorchvisionInceptionFeatures(nn.Module):
    """Torchvision InceptionV3 feature wrapper.

    This is not guaranteed to match the repo's original TF/JIT FID Inception
    weights. Use stats computed by this package with this encoder.
    """

    def __init__(self, device: str = "cuda"):
        super().__init__()
        from torchvision.models import Inception_V3_Weights, inception_v3

        weights = Inception_V3_Weights.DEFAULT
        model = inception_v3(weights=weights, aux_logits=True, transform_input=False)
        model.fc = nn.Identity()
        model.eval().requires_grad_(False)
        self.model = model.to(device)
        mean_t, std_t = _make_norm_tensors(IMAGENET_MEAN, IMAGENET_STD, device)
        self.register_buffer("mean", mean_t)
        self.register_buffer("std", std_t)
        self.feat_dim = 2048
        self.target_size = 299

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = preprocess_images(x, self.mean, self.std, self.target_size)
        out = self.model(x)
        if isinstance(out, tuple):
            out = out[0]
        return out


class TimmImageFeatures(nn.Module):
    """Frozen timm image feature wrapper.

    ViT-like models return CLS or average patch token features. CNN-like models
    return spatial-average features.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        target_size: Optional[int] = None,
        pool_type: str = "cls",
    ):
        super().__init__()
        import timm
        from timm.data import resolve_data_config

        self.model_name = model_name
        self.pool_type = pool_type
        kwargs = dict(pretrained=True, num_classes=0)
        try:
            model = timm.create_model(model_name, dynamic_img_size=True, dynamic_img_pad=True, **kwargs)
        except TypeError:
            model = timm.create_model(model_name, **kwargs)
        model.eval().requires_grad_(False)
        self.model = model.to(device)
        self.num_prefix_tokens = getattr(model, "num_prefix_tokens", 0)
        self.has_attn_pool = hasattr(model, "attn_pool") and model.attn_pool is not None
        self.feat_dim = int(model.num_features)

        data_cfg = resolve_data_config(model.pretrained_cfg)
        native_size = int(data_cfg["input_size"][-1])
        self.target_size = int(target_size or native_size)
        mean_t, std_t = _make_norm_tensors(data_cfg["mean"], data_cfg["std"], device)
        self.register_buffer("mean", mean_t)
        self.register_buffer("std", std_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = preprocess_images(x, self.mean, self.std, self.target_size)
        feats = self.model.forward_features(x)
        if feats.ndim == 4:
            return feats.mean(dim=(2, 3))

        patch_tokens = feats[:, self.num_prefix_tokens :]
        mean_token = patch_tokens.mean(dim=1)
        if self.pool_type == "avg":
            return mean_token
        if self.num_prefix_tokens > 0:
            return feats[:, 0]
        if self.has_attn_pool:
            pool = getattr(self.model, "pool", None) or getattr(self.model, "_pool", None)
            if pool is not None:
                return pool(feats)
        return mean_token


@dataclass
class EncoderSpec:
    key: str
    kind: str
    model_name: str
    target_size: Optional[int]
    pool_type: str


DEFAULT_DINO_MODEL = "vit_base_patch14_dinov2.lvd142m"
DEFAULT_CLIP_MODEL = "vit_large_patch14_clip_224.openai"


def build_encoder(
    key: str,
    device: str = "cuda",
    dino_model: str = DEFAULT_DINO_MODEL,
    clip_model: str = DEFAULT_CLIP_MODEL,
    dino_target_size: Optional[int] = 224,
    clip_target_size: Optional[int] = 224,
    dino_pool_type: str = "cls",
    clip_pool_type: str = "cls",
) -> Tuple[nn.Module, EncoderSpec]:
    key = key.lower()
    if key == "inception":
        enc = TorchvisionInceptionFeatures(device=device)
        return enc, EncoderSpec("inception", "torchvision_inception", "torchvision_inception_v3", 299, "pool")
    if key == "dino":
        enc = TimmImageFeatures(
            dino_model,
            device=device,
            target_size=dino_target_size,
            pool_type=dino_pool_type,
        )
        return enc, EncoderSpec("dino", "timm", dino_model, enc.target_size, dino_pool_type)
    if key == "clip":
        enc = TimmImageFeatures(
            clip_model,
            device=device,
            target_size=clip_target_size,
            pool_type=clip_pool_type,
        )
        return enc, EncoderSpec("clip", "timm", clip_model, enc.target_size, clip_pool_type)
    raise ValueError(f"Unknown encoder key: {key}")


def feature_stats_from_feats(feats: torch.Tensor):
    feats_d = feats.double()
    n = feats_d.shape[0]
    if n < 2:
        raise ValueError("Need at least two features to compute covariance")
    mu = feats_d.mean(dim=0)
    centered = feats_d - mu
    sigma = centered.T @ centered / (n - 1)
    return mu, sigma


def precompute_sigma_sqrt(sigma: torch.Tensor) -> torch.Tensor:
    sigma = sigma.double()
    sigma = 0.5 * (sigma + sigma.T)
    eigvals, eigvecs = torch.linalg.eigh(sigma)
    eigvals = eigvals.clamp_min(0)
    return eigvecs @ torch.diag(eigvals.sqrt()) @ eigvecs.T


def frechet_loss_from_features(
    current_feats: torch.Tensor,
    mu_ref: torch.Tensor,
    sigma_ref: torch.Tensor,
    sigma_ref_sqrt: Optional[torch.Tensor] = None,
    context_feats: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Differentiable Frechet loss.

    `current_feats` carries gradients. `context_feats` is detached population
    context, typically generated-feature queue entries.
    """
    if context_feats is not None and context_feats.numel() > 0:
        all_feats = torch.cat([context_feats.detach().to(current_feats.device), current_feats], dim=0)
    else:
        all_feats = current_feats
    mu, sigma = feature_stats_from_feats(all_feats)
    mu_ref = mu_ref.to(device=current_feats.device, dtype=torch.float64)
    sigma_ref = sigma_ref.to(device=current_feats.device, dtype=torch.float64)
    diff = mu - mu_ref
    mean_term = diff.dot(diff)
    if sigma_ref_sqrt is not None:
        srs = sigma_ref_sqrt.to(device=current_feats.device, dtype=torch.float64)
        mat = srs @ sigma @ srs
        mat = 0.5 * (mat + mat.T)
        vals = torch.linalg.eigvalsh(mat).clamp_min(0)
        tr_covmean = torch.sqrt(vals).sum()
    else:
        prod = sigma @ sigma_ref
        vals = torch.linalg.eigvals(prod).real.clamp_min(0)
        tr_covmean = torch.sqrt(vals).sum()
    trace_term = torch.diagonal(sigma).sum() + torch.diagonal(sigma_ref).sum() - 2.0 * tr_covmean
    return (mean_term + trace_term).float()

