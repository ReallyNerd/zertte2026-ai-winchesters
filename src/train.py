# FILE: src/train.py
"""End-to-end training pipeline for the ZhylyPulse acoustic leak classifier."""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from src.audio.dsp import add_urban_noise, audio_to_logmel, bandpass_filter
from src.config import CLASSES, N_MELS, N_SAMPLES, PATHS, SR
from src.models.classifier import SUPPORTED_BACKBONES, ZhylyPulseCNN

logger = logging.getLogger(__name__)

AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".flac", ".ogg", ".mp3")
DEFAULT_RAW_DIR: Path = Path("data/raw")
DEFAULT_CKPT_PATH: Path = Path("models/zhylypulse_best.pt")


def resolve_contract_path(key_candidates: Sequence[str], default: Path) -> Path:
    """Resolve a path from ``src.config.PATHS`` with a deterministic fallback."""
    if isinstance(PATHS, dict):
        for key in key_candidates:
            if key in PATHS and PATHS[key]:
                return Path(PATHS[key])
    return default


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    """Automatically select the fastest available compute device (cuda -> mps -> cpu)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_waveform(audio_path: Path, target_sr: int = SR, n_samples: int = N_SAMPLES) -> np.ndarray:
    """Load an audio file as mono float32 resampled and padded/cropped to ``n_samples``."""
    try:
        y, file_sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1, dtype=np.float32)
        if file_sr != target_sr:
            y = librosa.resample(y, orig_sr=file_sr, target_sr=target_sr)
    except Exception:
        y, _ = librosa.load(str(audio_path), sr=target_sr, mono=True)

    y = np.asarray(y, dtype=np.float32)
    if y.shape[0] < n_samples:
        y = np.pad(y, (0, n_samples - y.shape[0]), mode="constant")
    elif y.shape[0] > n_samples:
        y = y[:n_samples]
    return y


def _scan_class_dir(base_dir: Path) -> list[tuple[Path, int]]:
    """Scan ``base_dir/<ClassName>`` folders matching ``CLASSES``."""
    samples: list[tuple[Path, int]] = []
    class_lookup = {name.lower(): idx for idx, name in enumerate(CLASSES)}

    if not base_dir.exists():
        return samples

    for child in sorted(base_dir.iterdir()):
        if not child.is_dir():
            continue
        label_idx = class_lookup.get(child.name.lower())
        if label_idx is None:
            continue
        for audio_file in sorted(child.rglob("*")):
            if audio_file.is_file() and audio_file.suffix.lower() in AUDIO_EXTENSIONS:
                samples.append((audio_file, label_idx))
    return samples


def load_data_splits(
    raw_dir: Path,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Load train, validation, and test ``(path, label)`` splits deterministically.

    Supports pre-split layouts (``raw_dir/{train,val,test}/<Class>``) as well as
    a flat layout (``raw_dir/<Class>``) split stratified 70/15/15 by default.
    """
    train_dir = raw_dir / "train"
    val_dir = raw_dir / "val"
    test_dir = raw_dir / "test"

    if train_dir.is_dir() and val_dir.is_dir() and test_dir.is_dir():
        train_samples = _scan_class_dir(train_dir)
        val_samples = _scan_class_dir(val_dir)
        test_samples = _scan_class_dir(test_dir)
        if train_samples and val_samples and test_samples:
            return train_samples, val_samples, test_samples

    all_samples = _scan_class_dir(raw_dir)
    if not all_samples:
        raise FileNotFoundError(
            f"No audio files found under '{raw_dir}' for classes {CLASSES}."
        )

    labels = [label for _, label in all_samples]
    indices = list(range(len(all_samples)))
    can_stratify = all(labels.count(c) >= 3 for c in set(labels))

    holdout_ratio = val_ratio + test_ratio
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=holdout_ratio,
        random_state=seed,
        stratify=labels if can_stratify else None,
    )

    temp_labels = [labels[i] for i in temp_idx]
    can_stratify_temp = all(temp_labels.count(c) >= 2 for c in set(temp_labels))
    relative_test = test_ratio / holdout_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test,
        random_state=seed,
        stratify=temp_labels if can_stratify_temp else None,
    )

    train_samples = [all_samples[i] for i in train_idx]
    val_samples = [all_samples[i] for i in val_idx]
    test_samples = [all_samples[i] for i in test_idx]
    return train_samples, val_samples, test_samples


class PipeLeakDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset converting pipe acoustic clips into ``(1, 64, 126)`` Log-Mel tensors."""

    def __init__(
        self,
        samples: Sequence[tuple[Path, int]],
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.samples: list[tuple[Path, int]] = list(samples)
        self.augment: bool = augment
        self.seed: int = seed

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_waveform_augment(
        self,
        y: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if rng.random() < 0.5:
            shift = int(rng.integers(-SR // 4, SR // 4))
            y = np.roll(y, shift)
        if rng.random() < 0.5:
            gain = float(rng.uniform(0.8, 1.2))
            y = y * gain
        if rng.random() < 0.5:
            snr_db = float(rng.uniform(0.0, 20.0))
            y = add_urban_noise(y, snr_db=snr_db, rng=rng)
        return y.astype(np.float32)

    def _apply_spec_augment(
        self,
        mel: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        augmented = mel.copy()
        n_mels, n_frames = augmented.shape
        if rng.random() < 0.5:
            f_width = int(rng.integers(2, min(9, n_mels)))
            f_start = int(rng.integers(0, max(1, n_mels - f_width)))
            augmented[f_start : f_start + f_width, :] = 0.0
        if rng.random() < 0.5:
            t_width = int(rng.integers(4, min(17, n_frames)))
            t_start = int(rng.integers(0, max(1, n_frames - t_width)))
            augmented[:, t_start : t_start + t_width] = 0.0
        return augmented

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[index]
        y = load_waveform(path, target_sr=SR, n_samples=N_SAMPLES)

        rng = np.random.default_rng(
            None if self.augment else (self.seed + index)
        )
        if self.augment:
            y = self._apply_waveform_augment(y, rng)

        y_filtered = bandpass_filter(y, SR)
        logmel = audio_to_logmel(y_filtered, SR).astype(np.float32)

        if self.augment:
            logmel = self._apply_spec_augment(logmel, rng)

        tensor = torch.from_numpy(logmel).unsqueeze(0)
        target = torch.tensor(label, dtype=torch.long)
        return tensor, target


def run_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    """Run one training or evaluation epoch and return loss, accuracy, and Macro-F1."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1)
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    acc = float(accuracy_score(y_true, y_pred)) if y_true else 0.0
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if y_true else 0.0
    return {"loss": avg_loss, "accuracy": acc, "macro_f1": macro_f1}


def parse_args() -> argparse.Namespace:
    """Parse training CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Train ZhylyPulseCNN acoustic pipe leak classifier."
    )
    parser.add_argument("--epochs", type=int, default=18, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW learning rate.")
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet18",
        choices=list(SUPPORTED_BACKBONES),
        help="CNN backbone architecture.",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Initialize backbone from ImageNet weights (auto-falls back offline).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=resolve_contract_path(("raw", "raw_dir", "data_raw"), DEFAULT_RAW_DIR),
        help="Path to raw audio dataset directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=resolve_contract_path(("model", "model_ckpt", "best_model"), DEFAULT_CKPT_PATH),
        help="Output path for the best checkpoint.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=6,
        help="Early stopping patience (epochs without val Macro-F1 improvement).",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes.")
    return parser.parse_args()


def train(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full ZhylyPulse training workflow and persist the best checkpoint."""
    set_global_seed(args.seed)
    device = select_device()
    logger.info("Training ZhylyPulseCNN (%s) on device: %s", args.backbone, device)

    train_samples, val_samples, test_samples = load_data_splits(
        raw_dir=args.data_dir,
        seed=args.seed,
    )
    logger.info(
        "Dataset splits — train: %d | val: %d | test: %d",
        len(train_samples),
        len(val_samples),
        len(test_samples),
    )

    train_ds = PipeLeakDataset(train_samples, augment=True, seed=args.seed)
    val_ds = PipeLeakDataset(val_samples, augment=False, seed=args.seed)

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = ZhylyPulseCNN(
        num_classes=len(CLASSES),
        backbone=args.backbone,
        pretrained=args.pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_f1: float = -1.0
    epochs_without_improvement: int = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            "Epoch %02d/%02d | lr=%.2e | train_loss=%.4f | train_acc=%.4f | "
            "val_loss=%.4f | val_acc=%.4f | val_f1=%.4f",
            epoch,
            args.epochs,
            current_lr,
            train_metrics["loss"],
            train_metrics["accuracy"],
            val_metrics["loss"],
            val_metrics["accuracy"],
            val_metrics["macro_f1"],
        )

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_metrics["loss"],
                "train_acc": train_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["accuracy"],
                "val_f1": val_metrics["macro_f1"],
            }
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0
            checkpoint: dict[str, Any] = {
                "model_state_dict": model.state_dict(),
                "classes": list(CLASSES),
                "backbone": args.backbone,
                "val_f1": float(best_val_f1),
                "sr": int(SR),
                "n_mels": int(N_MELS),
            }
            torch.save(checkpoint, output_path)
            logger.info(
                "Saved improved checkpoint to '%s' (val_f1=%.4f).",
                output_path,
                best_val_f1,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                logger.info(
                    "Early stopping triggered after %d epochs without val Macro-F1 improvement.",
                    args.patience,
                )
                break

    logger.info("Training complete. Best validation Macro-F1: %.4f", best_val_f1)
    return {"best_val_f1": best_val_f1, "checkpoint_path": str(output_path), "history": history}


def main() -> None:
    """CLI entry point for model training."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()