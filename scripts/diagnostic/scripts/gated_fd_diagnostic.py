import argparse
import json
import math
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ToTensor
from tqdm import tqdm

from metric_encoders import (
    build_encoder,
    frechet_loss_from_features,
    precompute_sigma_sqrt,
)


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class ImageDirDataset(Dataset):
    def __init__(self, root):
        self.root = Path(root)
        self.paths = sorted(p for p in self.root.rglob("*") if p.suffix.lower() in IMG_EXTS)
        if not self.paths:
            raise FileNotFoundError(f"No images found under {self.root}")
        self.to_tensor = ToTensor()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        return self.to_tensor(img), str(path)


class FeatureQueue:
    def __init__(self, size, feat_dim, device):
        self.size = int(size)
        self.feat_dim = int(feat_dim)
        self.device = device
        self.ptr = 0
        self.count = 0
        if self.size > 0:
            self.feats = torch.empty(self.size, self.feat_dim, dtype=torch.float32, device=device)
        else:
            self.feats = torch.empty(0, self.feat_dim, dtype=torch.float32, device=device)

    def context(self):
        if self.count == 0:
            return None
        return self.feats[: self.count].detach()

    @torch.no_grad()
    def enqueue(self, feats):
        if self.size <= 0:
            return
        feats = feats.detach().float().to(self.device)
        n = feats.shape[0]
        if n >= self.size:
            self.feats.copy_(feats[-self.size :])
            self.ptr = 0
            self.count = self.size
            return
        end = self.ptr + n
        if end <= self.size:
            self.feats[self.ptr:end] = feats
        else:
            first = self.size - self.ptr
            self.feats[self.ptr:] = feats[:first]
            self.feats[: end - self.size] = feats[first:]
        self.ptr = end % self.size
        self.count = min(self.size, self.count + n)


def load_stats(path, device):
    data = np.load(path)
    if "mu" not in data or "sigma" not in data:
        if "feats" in data:
            feats = torch.tensor(data["feats"], dtype=torch.float64, device=device)
            mu = feats.mean(dim=0)
            centered = feats - mu
            sigma = centered.T @ centered / (feats.shape[0] - 1)
        else:
            raise KeyError(f"{path} must contain mu/sigma or feats")
    else:
        mu = torch.tensor(data["mu"], dtype=torch.float64, device=device)
        sigma = torch.tensor(data["sigma"], dtype=torch.float64, device=device)
    sigma_sqrt = precompute_sigma_sqrt(sigma)
    return mu, sigma, sigma_sqrt


def per_sample_cos(a, b, eps=1e-12):
    a = a.flatten(1).float()
    b = b.flatten(1).float()
    a = a / a.norm(dim=1, keepdim=True).clamp_min(eps)
    b = b / b.norm(dim=1, keepdim=True).clamp_min(eps)
    return (a * b).sum(dim=1)


def summarize_cos(cos_values):
    c = cos_values.detach().float().cpu()
    return {
        "mean": float(c.mean().item()),
        "std": float(c.std(unbiased=False).item()),
        "min": float(c.min().item()),
        "max": float(c.max().item()),
        "pos_frac": float((c > 0).float().mean().item()),
    }


def percentile(values, q, default=0.0):
    if len(values) == 0:
        return float(default)
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def sigmoid_scalar(x):
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@torch.no_grad()
def fill_queues(loader, encoders, queues, device, max_images):
    filled = 0
    for images, _ in tqdm(loader, desc="queue init"):
        images = images.to(device, non_blocking=True)
        for key, enc in encoders.items():
            feats = enc(images)
            queues[key].enqueue(feats)
        filled += images.shape[0]
        if max_images > 0 and filled >= max_images:
            break
    return filled


def grad_for_encoder(images, encoder, queue, stats):
    mu_ref, sigma_ref, sigma_sqrt = stats
    feats = encoder(images)
    loss = frechet_loss_from_features(
        current_feats=feats,
        mu_ref=mu_ref,
        sigma_ref=sigma_ref,
        sigma_ref_sqrt=sigma_sqrt,
        context_feats=queue.context(),
    )
    grad = torch.autograd.grad(loss, images, retain_graph=False, create_graph=False)[0].detach()
    return loss.detach(), grad, feats.detach()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen-image-dir", required=True)
    parser.add_argument("--stats-inception", required=True)
    parser.add_argument("--stats-dino", required=True)
    parser.add_argument("--stats-clip", required=True)
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--out-summary", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=100)
    parser.add_argument("--queue-size", type=int, default=1024)
    parser.add_argument("--queue-init-images", type=int, default=1024)
    parser.add_argument("--rho-percentile", type=float, default=80.0)
    parser.add_argument("--tau-min", type=float, default=0.01)
    parser.add_argument("--fd-weight", type=float, default=0.2)
    parser.add_argument("--null-buffer-size", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--dino-model", default="vit_base_patch14_dinov2.lvd142m")
    parser.add_argument("--clip-model", default="vit_large_patch14_clip_224.openai")
    parser.add_argument("--dino-target-size", type=int, default=224)
    parser.add_argument("--clip-target-size", type=int, default=224)
    parser.add_argument("--dino-pool-type", default="cls", choices=["cls", "avg"])
    parser.add_argument("--clip-pool-type", default="cls", choices=["cls", "avg"])
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    dataset = ImageDirDataset(args.gen_image_dir)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    encoders = {}
    specs = {}
    for key in ("inception", "dino", "clip"):
        enc, spec = build_encoder(
            key,
            device=args.device,
            dino_model=args.dino_model,
            clip_model=args.clip_model,
            dino_target_size=args.dino_target_size,
            clip_target_size=args.clip_target_size,
            dino_pool_type=args.dino_pool_type,
            clip_pool_type=args.clip_pool_type,
        )
        enc.eval().requires_grad_(False)
        encoders[key] = enc
        specs[key] = spec.__dict__

    stats = {
        "inception": load_stats(args.stats_inception, device),
        "dino": load_stats(args.stats_dino, device),
        "clip": load_stats(args.stats_clip, device),
    }

    queues = {}
    for key, enc in encoders.items():
        queues[key] = FeatureQueue(args.queue_size, enc.feat_dim, device)

    if args.queue_size > 0 and args.queue_init_images > 0:
        init_loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False,
        )
        fill_queues(init_loader, encoders, queues, device, args.queue_init_images)

    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_summary = Path(args.out_summary)
    out_summary.parent.mkdir(parents=True, exist_ok=True)

    null_buffer = deque(maxlen=args.null_buffer_size)
    rows = []

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for step, (images, paths) in enumerate(tqdm(loader, desc="diagnostic")):
            if args.max_batches > 0 and step >= args.max_batches:
                break
            images = images.to(device, non_blocking=True).detach().requires_grad_(True)

            losses = {}
            grads = {}
            new_feats = {}
            for key in ("inception", "dino", "clip"):
                loss, grad, feats = grad_for_encoder(images, encoders[key], queues[key], stats[key])
                losses[key] = float(loss.item())
                grads[key] = grad
                new_feats[key] = feats

            cos_id = per_sample_cos(grads["inception"], grads["dino"])
            cos_ic = per_sample_cos(grads["inception"], grads["clip"])
            agreement_samples = 0.5 * (cos_id + cos_ic)
            agreement = float(agreement_samples.mean().item())

            bsz = images.shape[0]
            perm_d = torch.randperm(bsz, device=device)
            perm_c = torch.randperm(bsz, device=device)
            null_id = per_sample_cos(grads["inception"], grads["dino"][perm_d])
            null_ic = per_sample_cos(grads["inception"], grads["clip"][perm_c])
            null_agreement_samples = 0.5 * (null_id + null_ic)
            null_agreement = float(null_agreement_samples.mean().item())
            null_buffer.append(null_agreement)

            null_p50 = percentile(null_buffer, 50)
            null_p80 = percentile(null_buffer, args.rho_percentile)
            null_p90 = percentile(null_buffer, 90)
            tau = max(null_p90 - null_p50, args.tau_min)
            rho = null_p80
            gate = sigmoid_scalar((agreement - rho) / tau)
            effective_fd_weight = args.fd_weight * gate

            row = {
                "step": step,
                "num_images_total": len(dataset),
                "loss_inception_fd": losses["inception"],
                "loss_dino_fd": losses["dino"],
                "loss_clip_fd": losses["clip"],
                "cos_inception_dino": summarize_cos(cos_id),
                "cos_inception_clip": summarize_cos(cos_ic),
                "agreement_mean": agreement,
                "agreement_std": float(agreement_samples.detach().float().cpu().std(unbiased=False).item()),
                "null_agreement_mean": null_agreement,
                "null_p50": null_p50,
                "null_p80": rho,
                "null_p90": null_p90,
                "rho_percentile": args.rho_percentile,
                "tau": tau,
                "gate": gate,
                "fd_weight": args.fd_weight,
                "effective_fd_weight": effective_fd_weight,
                "grad_norm_inception": float(grads["inception"].flatten(1).norm(dim=1).mean().item()),
                "grad_norm_dino": float(grads["dino"].flatten(1).norm(dim=1).mean().item()),
                "grad_norm_clip": float(grads["clip"].flatten(1).norm(dim=1).mean().item()),
            }
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
            f.flush()
            rows.append(row)

            for key in ("inception", "dino", "clip"):
                queues[key].enqueue(new_feats[key])

            del images, grads, new_feats
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if rows:
        def arr(name):
            return np.asarray([r[name] for r in rows], dtype=np.float64)

        summary = {
            "num_steps": len(rows),
            "num_images_total": len(dataset),
            "encoders": specs,
            "rho_percentile": args.rho_percentile,
            "fd_weight": args.fd_weight,
            "gate_mean": float(arr("gate").mean()),
            "gate_std": float(arr("gate").std()),
            "gate_p10": float(np.percentile(arr("gate"), 10)),
            "gate_p50": float(np.percentile(arr("gate"), 50)),
            "gate_p90": float(np.percentile(arr("gate"), 90)),
            "effective_fd_weight_mean": float(arr("effective_fd_weight").mean()),
            "agreement_mean": float(arr("agreement_mean").mean()),
            "agreement_p50": float(np.percentile(arr("agreement_mean"), 50)),
            "agreement_p90": float(np.percentile(arr("agreement_mean"), 90)),
            "null_agreement_mean": float(arr("null_agreement_mean").mean()),
            "null_agreement_p80_global": float(np.percentile(arr("null_agreement_mean"), args.rho_percentile)),
            "cos_id_mean": float(np.mean([r["cos_inception_dino"]["mean"] for r in rows])),
            "cos_ic_mean": float(np.mean([r["cos_inception_clip"]["mean"] for r in rows])),
            "cos_id_pos_frac_mean": float(np.mean([r["cos_inception_dino"]["pos_frac"] for r in rows])),
            "cos_ic_pos_frac_mean": float(np.mean([r["cos_inception_clip"]["pos_frac"] for r in rows])),
        }
    else:
        summary = {"num_steps": 0, "error": "no rows written"}

    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=True)
    print(f"[saved] {out_jsonl}")
    print(f"[saved] {out_summary}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

