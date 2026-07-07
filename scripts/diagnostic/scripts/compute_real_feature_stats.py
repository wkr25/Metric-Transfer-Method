import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import ImageFolder
from torchvision.transforms import ToTensor
from tqdm import tqdm

from metric_encoders import build_encoder, feature_stats_from_feats


class TensorImageFolder(ImageFolder):
    def __init__(self, root):
        super().__init__(root=root, transform=ToTensor())


def build_subset_indices(dataset: ImageFolder, max_images: int | None, balanced_per_class: int | None, seed: int):
    rng = random.Random(seed)
    if balanced_per_class is not None and balanced_per_class > 0:
        by_class = {}
        for idx, (_, label) in enumerate(dataset.samples):
            by_class.setdefault(label, []).append(idx)
        selected = []
        for label in sorted(by_class):
            indices = by_class[label]
            rng.shuffle(indices)
            selected.extend(indices[:balanced_per_class])
        rng.shuffle(selected)
        return selected
    indices = list(range(len(dataset)))
    if max_images is not None and max_images > 0 and max_images < len(indices):
        rng.shuffle(indices)
        indices = indices[:max_images]
    return indices


@torch.no_grad()
def extract_features(dataset, encoder, batch_size, num_workers, device, max_batches=None):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    chunks = []
    for bi, (images, _) in enumerate(tqdm(loader, desc="extract features")):
        if max_batches is not None and bi >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        feats = encoder(images)
        chunks.append(feats.detach().float().cpu())
    return torch.cat(chunks, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, help="ImageFolder root, e.g. ImageNet train directory")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--models", nargs="+", default=["inception", "dino", "clip"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-images", type=int, default=0, help="0 means all images")
    parser.add_argument("--balanced-per-class", type=int, default=0, help="e.g. 5 for ImageNet balanced 5k")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dino-model", default="vit_base_patch14_dinov2.lvd142m")
    parser.add_argument("--clip-model", default="vit_large_patch14_clip_224.openai")
    parser.add_argument("--dino-target-size", type=int, default=224)
    parser.add_argument("--clip-target-size", type=int, default=224)
    parser.add_argument("--dino-pool-type", default="cls", choices=["cls", "avg"])
    parser.add_argument("--clip-pool-type", default="cls", choices=["cls", "avg"])
    parser.add_argument("--save-feats", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = TensorImageFolder(args.data_root)
    max_images = args.max_images if args.max_images > 0 else None
    balanced = args.balanced_per_class if args.balanced_per_class > 0 else None
    indices = build_subset_indices(dataset, max_images, balanced, args.seed)
    subset = Subset(dataset, indices)

    index_path = out_dir / "selected_indices.json"
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump({"data_root": args.data_root, "n": len(indices), "indices": indices}, f)

    for key in args.models:
        encoder, spec = build_encoder(
            key,
            device=args.device,
            dino_model=args.dino_model,
            clip_model=args.clip_model,
            dino_target_size=args.dino_target_size,
            clip_target_size=args.clip_target_size,
            dino_pool_type=args.dino_pool_type,
            clip_pool_type=args.clip_pool_type,
        )
        encoder.eval().requires_grad_(False)
        feats = extract_features(subset, encoder, args.batch_size, args.num_workers, args.device)
        mu, sigma = feature_stats_from_feats(feats)
        payload = {
            "mu": mu.cpu().numpy(),
            "sigma": sigma.cpu().numpy(),
            "n": np.array([feats.shape[0]], dtype=np.int64),
            "model_key": np.array([key]),
            "model_name": np.array([spec.model_name]),
            "pool_type": np.array([spec.pool_type]),
            "target_size": np.array([spec.target_size if spec.target_size is not None else -1], dtype=np.int64),
        }
        if args.save_feats:
            payload["feats"] = feats.numpy()
        out_path = out_dir / f"{key}_stats.npz"
        np.savez(out_path, **payload)
        print(f"[saved] {out_path} n={feats.shape[0]} dim={feats.shape[1]}")
        del encoder, feats
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

