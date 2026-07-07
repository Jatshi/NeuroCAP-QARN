"""Public three-stage NeuroCAP-QARN training pipeline.

The implementation is intentionally conservative: it exposes the full training
control flow while using the standard objectives described by the method:
cross-entropy for classification, VAE reconstruction plus KL
regularization, and conditional latent negative log-likelihood.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split


NUM_CLASSES = 5
SPEC_SHAPE = (1, 64, 87)
EEG_SHAPE = (3, 256)


@dataclass
class ReleaseConfig:
    root: Path
    dataset_root: Path
    metadata_csv: Path
    output_dir: Path
    checkpoint: Path
    seed: int = 42
    batch_size: int = 32
    num_workers: int = 0
    device: str = "cpu"


def load_config(path: Path, root: Path) -> ReleaseConfig:
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    def resolve(value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else root / p

    return ReleaseConfig(
        root=root,
        dataset_root=resolve(raw["dataset_root"]),
        metadata_csv=resolve(raw["metadata_csv"]),
        output_dir=resolve(raw.get("output_dir", "outputs/public_run")),
        checkpoint=resolve(raw.get("checkpoint", "checkpoints/neurocap_main/model.pt")),
        seed=int(raw.get("seed", 42)),
        batch_size=int(raw.get("batch_size", 32)),
        num_workers=int(raw.get("num_workers", 0)),
        device=str(raw.get("device", "cpu")),
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _read_label(row: dict[str, str]) -> int:
    for key in ("label", "class_id", "target"):
        if key in row and row[key] != "":
            return int(row[key])
    raise KeyError("metadata_csv must include label, class_id, or target")


class PublicNeurocapDataset(Dataset):
    """Dataset adapter for release users.

    Expected metadata columns:
    - `spec_path`: `.npy` or `.npz` spectrogram tensor.
    - `label` or `class_id`: integer in `[0, 4]`.
    - optional `eeg_path`: `.npy` or `.npz` EEG tensor for Stage 2/3.

    If a tensor is absent in an `.npz`, the first array in the file is used.
    """

    def __init__(self, metadata_csv: Path, dataset_root: Path, require_eeg: bool = False):
        if not metadata_csv.exists():
            raise FileNotFoundError(metadata_csv)
        self.dataset_root = dataset_root
        self.require_eeg = require_eeg
        with metadata_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if not self.rows:
            raise ValueError(f"empty metadata_csv: {metadata_csv}")

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else self.dataset_root / p

    @staticmethod
    def _load_array(path: Path, preferred_key: str) -> np.ndarray:
        if not path.exists():
            raise FileNotFoundError(path)
        if path.suffix.lower() == ".npy":
            return np.load(path)
        if path.suffix.lower() == ".npz":
            data = np.load(path)
            if preferred_key in data:
                return data[preferred_key]
            return data[data.files[0]]
        raise ValueError(f"unsupported tensor file: {path}")

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        if "spec_path" not in row or row["spec_path"] == "":
            raise KeyError("metadata_csv must include spec_path")
        spec = self._load_array(self._resolve(row["spec_path"]), "spec").astype("float32")
        if spec.ndim == 2:
            spec = spec[None, :, :]
        if spec.shape != SPEC_SHAPE:
            spec = np.resize(spec, SPEC_SHAPE).astype("float32")

        out = {
            "spec": torch.from_numpy(spec),
            "label": torch.tensor(_read_label(row), dtype=torch.long),
        }
        eeg_value = row.get("eeg_path", "")
        if eeg_value:
            eeg = self._load_array(self._resolve(eeg_value), "eeg").astype("float32")
            if eeg.shape != EEG_SHAPE:
                eeg = np.resize(eeg, EEG_SHAPE).astype("float32")
            out["eeg"] = torch.from_numpy(eeg)
        elif self.require_eeg:
            raise KeyError("metadata_csv must include eeg_path for this stage")
        else:
            out["eeg"] = torch.zeros(EEG_SHAPE, dtype=torch.float32)
        return out


def make_loaders(cfg: ReleaseConfig, require_eeg: bool) -> tuple[DataLoader, DataLoader]:
    ds = PublicNeurocapDataset(cfg.metadata_csv, cfg.dataset_root, require_eeg=require_eeg)
    n_val = max(1, int(round(len(ds) * 0.1)))
    n_train = max(1, len(ds) - n_val)
    if n_train + n_val > len(ds):
        n_train, n_val = len(ds), 0
    generator = torch.Generator().manual_seed(cfg.seed)
    if n_val:
        train_ds, val_ds = random_split(ds, [n_train, n_val], generator=generator)
    else:
        train_ds, val_ds = ds, ds
    train = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    return train, val


class AcousticBackbone(nn.Module):
    def __init__(self, variant: str = "deformable", num_classes: int = NUM_CLASSES, feature_dim: int = 128):
        super().__init__()
        channels = {"resnet10": 48, "dilated": 56, "deformable": 64}.get(variant, 64)
        dilation = 2 if variant == "dilated" else 1
        self.variant = variant
        self.encoder = nn.Sequential(
            nn.Conv2d(1, channels, 5, stride=2, padding=2),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels * 2, 3, stride=2, padding=dilation, dilation=dilation),
            nn.BatchNorm2d(channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels * 2, channels * 4, 3, stride=2, padding=1),
            nn.BatchNorm2d(channels * 4),
            nn.ReLU(inplace=True),
        )
        self.time_proj = nn.Conv1d(channels * 4, feature_dim, 1)
        self.norm = nn.LayerNorm(feature_dim)
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.encoder(spec)
        x = x.mean(dim=2)
        seq = self.time_proj(x)
        glob = seq.mean(dim=-1)
        logits = self.head(self.norm(glob))
        return logits, glob, seq


class EEGVAE(nn.Module):
    def __init__(self, latent_dim: int = 64):
        super().__init__()
        flat_dim = int(np.prod(EEG_SHAPE))
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(flat_dim, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU())
        self.mu = nn.Linear(128, latent_dim)
        self.logvar = nn.Linear(128, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 128), nn.ReLU(), nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, flat_dim))

    def encode(self, eeg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(eeg)
        return self.mu(h), self.logvar(h).clamp(-8.0, 8.0)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            eps = torch.randn_like(mu)
            return mu + eps * torch.exp(0.5 * logvar)
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z).view(-1, *EEG_SHAPE)

    def forward(self, eeg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(eeg)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar, z


class ConditionalLatentModel(nn.Module):
    def __init__(self, audio_dim: int = 128, latent_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(audio_dim, 128), nn.ReLU(), nn.Linear(128, latent_dim * 2))

    def forward(self, audio_global: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = self.net(audio_global).chunk(2, dim=-1)
        return mu, logvar.clamp(-8.0, 8.0)


class QARNFusion(nn.Module):
    def __init__(self, feature_dim: int = 128, latent_dim: int = 64, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.neuro_proj = nn.Sequential(nn.Linear(latent_dim, feature_dim), nn.ReLU())
        self.sound_head = nn.Linear(feature_dim, num_classes)
        self.neuro_head = nn.Linear(feature_dim, num_classes)
        self.gate = nn.Sequential(nn.Linear(feature_dim * 2, feature_dim), nn.ReLU(), nn.Linear(feature_dim, 1), nn.Sigmoid())
        self.residual = nn.Linear(feature_dim, num_classes)

    def forward(self, audio_global: torch.Tensor, z_neuro: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        neuro = self.neuro_proj(z_neuro)
        sound_logits = self.sound_head(audio_global)
        neuro_logits = self.neuro_head(neuro)
        gate = self.gate(torch.cat([audio_global, neuro], dim=-1))
        fused_logits = sound_logits + gate * self.residual(neuro)
        return fused_logits, sound_logits, neuro_logits, gate


class NeurocapQARN(nn.Module):
    def __init__(self, backbone: str = "deformable"):
        super().__init__()
        self.acoustic = AcousticBackbone(backbone)
        self.vae = EEGVAE()
        self.conditional = ConditionalLatentModel()
        self.fusion = QARNFusion()

    def forward(self, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        acoustic_logits, audio_global, _ = self.acoustic(spec)
        z_mu, _ = self.conditional(audio_global)
        fused, sound, neuro, gate = self.fusion(audio_global, z_mu)
        return fused, sound, neuro, gate


def ce_accuracy(logits: torch.Tensor, label: torch.Tensor) -> tuple[torch.Tensor, int]:
    loss = F.cross_entropy(logits, label)
    correct = int((logits.argmax(dim=1) == label).sum().item())
    return loss, correct


def write_log(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_stage1(cfg: ReleaseConfig, backbone: str, epochs: int, lr: float, dry_run: bool = False) -> int:
    print("Stage 1: acoustic backbone training")
    print(f"  metadata_csv: {cfg.metadata_csv}")
    print(f"  output_dir: {cfg.output_dir}")
    if dry_run:
        print(f"  metadata_csv_exists: {cfg.metadata_csv.exists()}")
        print("  status: dry run complete")
        return 0
    set_seed(cfg.seed)
    device = choose_device(cfg.device)
    train_loader, _ = make_loaders(cfg, require_eeg=False)
    model = AcousticBackbone(backbone).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rows: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = correct = 0
        loss_sum = 0.0
        for batch in train_loader:
            spec = batch["spec"].to(device)
            label = batch["label"].to(device)
            logits, _, _ = model(spec)
            loss, corr = ce_accuracy(logits, label)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += label.numel()
            correct += corr
            loss_sum += float(loss.item()) * label.numel()
        rows.append({"epoch": epoch, "loss": loss_sum / max(total, 1), "accuracy": correct / max(total, 1)})
    out = cfg.output_dir / "stage1_backbone"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "backbone": backbone}, out / f"{backbone}.pt")
    write_log(out / "train_log.csv", rows)
    print(f"  checkpoint: {out / f'{backbone}.pt'}")
    return 0


def train_stage2(cfg: ReleaseConfig, backbone: str, epochs: int, lr: float, dry_run: bool = False) -> int:
    print("Stage 2: EEG VAE and conditional latent training")
    if dry_run:
        print(f"  metadata_csv_exists: {cfg.metadata_csv.exists()}")
        print("  status: dry run complete")
        return 0
    set_seed(cfg.seed)
    device = choose_device(cfg.device)
    train_loader, _ = make_loaders(cfg, require_eeg=True)
    acoustic = AcousticBackbone(backbone).to(device)
    stage1 = cfg.output_dir / "stage1_backbone" / f"{backbone}.pt"
    if stage1.exists():
        acoustic.load_state_dict(torch.load(stage1, map_location=device)["model"])
    acoustic.eval()
    for p in acoustic.parameters():
        p.requires_grad = False
    vae = EEGVAE().to(device)
    cond = ConditionalLatentModel().to(device)
    opt = torch.optim.AdamW(list(vae.parameters()) + list(cond.parameters()), lr=lr, weight_decay=1e-4)
    rows: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        total = 0
        recon_sum = kl_sum = nll_sum = 0.0
        for batch in train_loader:
            spec = batch["spec"].to(device)
            eeg = batch["eeg"].to(device)
            with torch.no_grad():
                _, audio_global, _ = acoustic(spec)
            recon, z_mu, z_logvar, z = vae(eeg)
            pred_mu, pred_logvar = cond(audio_global)
            recon_loss = F.mse_loss(recon, eeg)
            kl = -0.5 * torch.mean(1.0 + z_logvar - z_mu.pow(2) - z_logvar.exp())
            nll = 0.5 * torch.mean(pred_logvar + (z.detach() - pred_mu).pow(2) / pred_logvar.exp())
            loss = recon_loss + kl + nll
            opt.zero_grad()
            loss.backward()
            opt.step()
            bs = eeg.size(0)
            total += bs
            recon_sum += float(recon_loss.item()) * bs
            kl_sum += float(kl.item()) * bs
            nll_sum += float(nll.item()) * bs
        rows.append({"epoch": epoch, "reconstruction": recon_sum / max(total, 1), "kl": kl_sum / max(total, 1), "latent_nll": nll_sum / max(total, 1)})
    out = cfg.output_dir / "stage2_neuro_generator"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"vae": vae.state_dict(), "conditional": cond.state_dict(), "backbone": backbone}, out / "neuro_generator.pt")
    write_log(out / "train_log.csv", rows)
    print(f"  checkpoint: {out / 'neuro_generator.pt'}")
    return 0


def train_stage3(cfg: ReleaseConfig, backbone: str, epochs: int, lr: float, dry_run: bool = False) -> int:
    print("Stage 3: QARN fusion training")
    if dry_run:
        print(f"  metadata_csv_exists: {cfg.metadata_csv.exists()}")
        print("  status: dry run complete")
        return 0
    set_seed(cfg.seed)
    device = choose_device(cfg.device)
    train_loader, _ = make_loaders(cfg, require_eeg=False)
    model = NeurocapQARN(backbone).to(device)
    stage1 = cfg.output_dir / "stage1_backbone" / f"{backbone}.pt"
    stage2 = cfg.output_dir / "stage2_neuro_generator" / "neuro_generator.pt"
    if stage1.exists():
        model.acoustic.load_state_dict(torch.load(stage1, map_location=device)["model"])
    if stage2.exists():
        payload = torch.load(stage2, map_location=device)
        model.vae.load_state_dict(payload["vae"])
        model.conditional.load_state_dict(payload["conditional"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rows: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        total = correct = 0
        loss_sum = 0.0
        for batch in train_loader:
            spec = batch["spec"].to(device)
            label = batch["label"].to(device)
            fused, sound, neuro, _ = model(spec)
            loss_main, corr = ce_accuracy(fused, label)
            loss_sound = F.cross_entropy(sound, label)
            loss_neuro = F.cross_entropy(neuro, label)
            loss = loss_main + 0.25 * loss_sound + 0.25 * loss_neuro
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += label.numel()
            correct += corr
            loss_sum += float(loss.item()) * label.numel()
        rows.append({"epoch": epoch, "loss": loss_sum / max(total, 1), "accuracy": correct / max(total, 1)})
    out = cfg.output_dir / "stage3_qarn"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "backbone": backbone}, out / "model.pt")
    write_log(out / "train_log.csv", rows)
    print(f"  checkpoint: {out / 'model.pt'}")
    return 0


def train_all(cfg: ReleaseConfig, backbone: str, epochs: int, lr: float, dry_run: bool = False) -> int:
    for fn in (train_stage1, train_stage2, train_stage3):
        code = fn(cfg, backbone=backbone, epochs=epochs, lr=lr, dry_run=dry_run)
        if code:
            return code
    return 0


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/public_train_eval.example.json")
    parser.add_argument("--backbone", default="deformable", choices=["deformable", "resnet10", "dilated"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dry-run", action="store_true")
    return parser
