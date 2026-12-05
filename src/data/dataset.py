# FILE: src/data/dataset.py
"""PyTorch Dataset and stratified DataLoader factory for ZhylyPulse."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy import signal
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from src.audio.dsp import add_urban_noise, audio_to_logmel
from src.config import CLASSES, N_MELS, N_SAMPLES, SR

_EXPECTED_FRAMES = 126


def _load_fixed_wav(filepath: str | Path, target_sr: int = SR, n_samples: int = N_SAMPLES) -> np.ndarray:
    """Load a WAV file as a mono float32 array of exact length ``n_samples``."""
    audio, orig_sr = sf.read(str(filepath), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1, dtype=np.float32)

    if orig_sr != target_sr:
        gcd = int(np.gcd(int(orig_sr), int(target_sr)))
        audio = signal.resample_poly(
            audio.astype(np.float64),
            int(target_sr) // gcd,
            int(orig_sr) // gcd,
        ).astype(np.float32)

    if audio.shape[0] < n_samples:
        audio = np.pad(audio, (0, n_samples - audio.shape[0]), mode="constant").astype(np.float32)
    elif audio.shape[0] > n_samples:
        audio = audio[:n_samples].astype(np.float32, copy=False)

    return audio


def _enforce_mel_shape(mel: np.ndarray, n_mels: int = N_MELS, n_frames: int = _EXPECTED_FRAMES) -> np.ndarray:
    """Ensure a log-mel spectrogram matches exact shape ``(n_mels, n_frames)``."""
    out = np.asarray(mel, dtype=np.float32)
    if out.shape[0] != n_mels:
        raise ValueError(f"Expected {n_mels} mel bins, got {out.shape[0]}.")

    cur_frames = out.shape[1]
    if cur_frames < n_frames:
        pad_width = n_frames - cur_frames
        out = np.pad(out, ((0, 0), (0, pad_width)), mode="edge")
    elif cur_frames > n_frames:
        out = out[:, :n_frames]
    return out


def _apply_spec_augment(
    mel: np.ndarray,
    rng: np.random.Generator,
    num_freq_masks: int = 2,
    max_freq_mask: int = 8,
    num_time_masks: int = 2,
    max_time_mask: int = 16,
) -> np.ndarray:
    """Apply SpecAugment frequency and time masking to a 2D log-mel spectrogram."""
    augmented = mel.copy()
    n_mels, n_frames = augmented.shape
    fill_value = float(np.mean(augmented))

    for _ in range(num_freq_masks):
        f_width = int(rng.integers(0, min(max_freq_mask, n_mels) + 1))
        if f_width > 0:
            f0 = int(rng.integers(0, n_mels - f_width + 1))
            augmented[f0 : f0 + f_width, :] = fill_value

    for _ in range(num_time_masks):
        t_width = int(rng.integers(0, min(max_time_mask, n_frames) + 1))
        if t_width > 0:
            t0 = int(rng.integers(0, n_frames - t_width + 1))
            augmented[:, t0 : t0 + t_width] = fill_value

    return augmented


class PipeAcousticDataset(Dataset[tuple[torch.FloatTensor, int]]):
    """PyTorch Dataset returning normalized log-mel tensors for pipe acoustics.

    During training, applies stochastic time-roll, random urban traffic noise
    injection via ``src.audio.dsp.add_urban_noise``, and SpecAugment frequency
    and time masking.
    """

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        is_train: bool = True,
        snr_range: tuple[float, float] = (-5.0, 20.0),
        noise_prob: float = 0.75,
        spec_augment_prob: float = 0.80,
    ) -> None:
        """Initialize the dataset from a manifest DataFrame.

        Args:
            manifest_df: DataFrame containing ``filepath`` and ``label`` (or ``class_name``).
            is_train: Enables waveform and SpecAugment data augmentation when True.
            snr_range: ``(min_snr_db, max_snr_db)`` range for random urban noise injection.
            noise_prob: Probability of injecting additional urban noise during training.
            spec_augment_prob: Probability of applying SpecAugment during training.
        """
        if "filepath" not in manifest_df.columns:
            raise ValueError("manifest_df must contain a 'filepath' column.")

        self.manifest_df = manifest_df.reset_index(drop=True).copy()
        if "label" not in self.manifest_df.columns:
            if "class_name" not in self.manifest_df.columns:
                raise ValueError("manifest_df must contain either 'label' or 'class_name'.")
            class_to_idx = {name: idx for idx, name in enumerate(CLASSES)}
            self.manifest_df["label"] = self.manifest_df["class_name"].map(class_to_idx)

        self.filepaths: list[str] = self.manifest_df["filepath"].astype(str).tolist()
        self.labels: list[int] = self.manifest_df["label"].astype(int).tolist()
        self.is_train = bool(is_train)
        self.snr_range = (float(snr_range[0]), float(snr_range[1]))
        self.noise_prob = float(noise_prob)
        self.spec_augment_prob = float(spec_augment_prob)

    def __len__(self) -> int:
        """Return total number of audio clips in the dataset."""
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> tuple[torch.FloatTensor, int]:
        """Load one clip, convert to ``(1, 64, 126)`` log-mel tensor, and return label."""
        waveform = _load_fixed_wav(self.filepaths[idx], target_sr=SR, n_samples=N_SAMPLES)
        label = int(self.labels[idx])

        if self.is_train:
            rng = np.random.default_rng()

            # Circular time shift preserves stationary and periodic leak physics
            shift = int(rng.integers(0, N_SAMPLES))
            waveform = np.roll(waveform, shift)

            # Random gain jitter
            gain = float(rng.uniform(0.75, 1.25))
            waveform = np.clip(waveform * gain, -1.0, 1.0).astype(np.float32)

            if rng.random() < self.noise_prob:
                snr_db = float(rng.uniform(self.snr_range[0], self.snr_range[1]))
                waveform = add_urban_noise(waveform, snr_db=snr_db, rng=rng)

            mel = audio_to_logmel(waveform, SR)
            mel = _enforce_mel_shape(mel, n_mels=N_MELS, n_frames=_EXPECTED_FRAMES)

            if rng.random() < self.spec_augment_prob:
                mel = _apply_spec_augment(mel, rng=rng)
        else:
            mel = audio_to_logmel(waveform, SR)
            mel = _enforce_mel_shape(mel, n_mels=N_MELS, n_frames=_EXPECTED_FRAMES)

        tensor = torch.from_numpy(np.ascontiguousarray(mel, dtype=np.float32)).unsqueeze(0)
        return tensor, label


def get_dataloaders(
    manifest_path: str | Path,
    batch_size: int = 32,
    seed: int = 42,
    num_workers: int = 0,
    snr_range: tuple[float, float] = (-5.0, 20.0),
) -> tuple[DataLoader[tuple[torch.FloatTensor, int]], DataLoader[tuple[torch.FloatTensor, int]], DataLoader[tuple[torch.FloatTensor, int]]]:
    """Create stratified train/val/test (70/15/15) PyTorch DataLoaders.

    Args:
        manifest_path: Path to ``data/processed/manifest.csv``.
        batch_size: Mini-batch size for all loaders.
        seed: Random seed controlling the stratified split and training shuffle.
        num_workers: Number of DataLoader worker processes.
        snr_range: SNR range in dB passed to the training ``PipeAcousticDataset``.

    Returns:
        Tuple of ``(train_loader, val_loader, test_loader)``.
    """
    df = pd.read_csv(manifest_path)
    if "label" not in df.columns:
        class_to_idx = {name: idx for idx, name in enumerate(CLASSES)}
        df["label"] = df["class_name"].map(class_to_idx)
    df["label"] = df["label"].astype(int)

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["label"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=seed,
    )

    train_ds = PipeAcousticDataset(train_df, is_train=True, snr_range=snr_range)
    val_ds = PipeAcousticDataset(val_df, is_train=False)
    test_ds = PipeAcousticDataset(test_df, is_train=False)

    generator = torch.Generator()
    generator.manual_seed(seed)

    drop_last_train = len(train_ds) > batch_size and (len(train_ds) % batch_size == 1)
    pin_memory = torch.cuda.is_available()

    train_loader: DataLoader[tuple[torch.FloatTensor, int]] = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last_train,
        generator=generator,
    )
    val_loader: DataLoader[tuple[torch.FloatTensor, int]] = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    test_loader: DataLoader[tuple[torch.FloatTensor, int]] = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, val_loader, test_loader