# FILE: src/evaluate.py
"""Comprehensive evaluation, SNR robustness, localization, and latency benchmarking."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.audio.dsp import add_urban_noise, audio_to_logmel, bandpass_filter
from src.audio.localization import gcc_phat_localize
from src.config import CLASSES, N_SAMPLES, PIPE_VELOCITIES, SR
from src.models.classifier import ZhylyPulseCNN, load_model
from src.train import (
    DEFAULT_CKPT_PATH,
    DEFAULT_RAW_DIR,
    load_data_splits,
    load_waveform,
    resolve_contract_path,
    select_device,
)

logger = logging.getLogger(__name__)

SNR_LEVELS_DB: list[int] = [-5, 0, 5, 10, 15, 20]
DEFAULT_METRICS_PATH: Path = Path("artifacts/metrics.json")
DEFAULT_ARTIFACTS_DIR: Path = Path("artifacts")

DARK_BG: str = "#0B1120"
PANEL_BG: str = "#111827"
GRID_COLOR: str = "#1F2937"
TEXT_PRIMARY: str = "#F8FAFC"
TEXT_SECONDARY: str = "#94A3B8"
ACCENT_CYAN: str = "#38BDF8"
ACCENT_EMERALD: str = "#34D399"


def _resolve_pipe_velocity() -> float:
    """Extract a default steel district-heating pipe acoustic wave velocity (m/s)."""
    if isinstance(PIPE_VELOCITIES, dict) and PIPE_VELOCITIES:
        for key in ("steel", "Steel", "cast_iron", "Cast_Iron"):
            if key in PIPE_VELOCITIES:
                return float(PIPE_VELOCITIES[key])
        return float(next(iter(PIPE_VELOCITIES.values())))
    return 1250.0


def _fractional_delay(signal: np.ndarray, delay_s: float, sr: int) -> np.ndarray:
    """Apply a sub-sample time delay in seconds using frequency-domain phase shifting."""
    n = signal.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spectrum = np.fft.rfft(signal)
    phase_shift = np.exp(-2j * np.pi * freqs * delay_s)
    delayed = np.fft.irfft(spectrum * phase_shift, n=n)
    return delayed.astype(np.float32)


@torch.no_grad()
def evaluate_waveforms(
    model: ZhylyPulseCNN,
    waveforms: Sequence[np.ndarray],
    labels: Sequence[int],
    device: torch.device,
    batch_size: int = 32,
    snr_db: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate classifier accuracy, Macro-F1, per-class F1, and confusion matrix."""
    model.eval()
    rng = np.random.default_rng(seed)

    features: list[np.ndarray] = []
    for y in waveforms:
        clip = y.copy()
        if snr_db is not None:
            clip = add_urban_noise(clip, snr_db=float(snr_db), rng=rng)
        clip = bandpass_filter(clip, SR)
        mel = audio_to_logmel(clip, SR).astype(np.float32)
        features.append(mel)

    x_all = torch.from_numpy(np.stack(features, axis=0)).unsqueeze(1)
    y_pred: list[int] = []
    for start in range(0, x_all.shape[0], batch_size):
        batch = x_all[start : start + batch_size].to(device)
        logits = model(batch)
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    y_true = [int(lbl) for lbl in labels]
    class_indices = list(range(len(CLASSES)))

    overall_acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=class_indices, average="macro", zero_division=0))
    per_class_scores = f1_score(
        y_true,
        y_pred,
        labels=class_indices,
        average=None,
        zero_division=0,
    )
    per_class_f1 = {
        cls_name: float(score) for cls_name, score in zip(CLASSES, per_class_scores)
    }
    cm = confusion_matrix(y_true, y_pred, labels=class_indices)

    return {
        "accuracy": overall_acc,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
    }


def benchmark_snr_robustness(
    model: ZhylyPulseCNN,
    waveforms: Sequence[np.ndarray],
    labels: Sequence[int],
    device: torch.device,
    batch_size: int = 32,
    snr_levels: Sequence[int] = SNR_LEVELS_DB,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Benchmark test accuracy and Macro-F1 across urban noise SNR levels."""
    results: dict[str, dict[str, float]] = {}
    for snr_db in snr_levels:
        metrics = evaluate_waveforms(
            model=model,
            waveforms=waveforms,
            labels=labels,
            device=device,
            batch_size=batch_size,
            snr_db=float(snr_db),
            seed=seed + int(snr_db) + 100,
        )
        results[str(snr_db)] = {
            "snr_db": float(snr_db),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
        }
        logger.info(
            "SNR %+3d dB | acc=%.4f | macro_f1=%.4f",
            snr_db,
            metrics["accuracy"],
            metrics["macro_f1"],
        )
    return results


def benchmark_localization(
    num_trials: int = 50,
    snr_db: float = 5.0,
    pipe_length_m: float = 100.0,
    velocity_mps: float | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate GCC-PHAT leak localization accuracy across random pipe positions."""
    rng = np.random.default_rng(seed)
    wave_velocity = velocity_mps if velocity_mps is not None else _resolve_pipe_velocity()
    max_delay_samples = int(np.ceil((pipe_length_m / wave_velocity) * SR)) + 256
    total_len = N_SAMPLES + 2 * max_delay_samples

    abs_errors: list[float] = []
    confidences: list[float] = []
    psrs: list[float] = []

    for _ in range(num_trials):
        true_dist_m = float(rng.uniform(0.1 * pipe_length_m, 0.9 * pipe_length_m))
        t_a = true_dist_m / wave_velocity
        t_b = (pipe_length_m - true_dist_m) / wave_velocity

        source = rng.standard_normal(total_len).astype(np.float32)
        source = bandpass_filter(source, SR)
        source = source / (float(np.std(source)) + 1e-8)

        sig_a_full = _fractional_delay(source, t_a, SR)
        sig_b_full = _fractional_delay(source, t_b, SR)

        start = max_delay_samples
        end = start + N_SAMPLES
        sig_a = add_urban_noise(sig_a_full[start:end], snr_db=snr_db, rng=rng)
        sig_b = add_urban_noise(sig_b_full[start:end], snr_db=snr_db, rng=rng)

        sig_a = bandpass_filter(sig_a, SR)
        sig_b = bandpass_filter(sig_b, SR)

        loc = gcc_phat_localize(
            sig_a=sig_a,
            sig_b=sig_b,
            sr=SR,
            length_m=pipe_length_m,
            velocity_mps=wave_velocity,
        )
        est_dist_m = float(loc["distance_m"])
        abs_errors.append(abs(est_dist_m - true_dist_m))
        confidences.append(float(loc["confidence"]))
        psrs.append(float(loc["psr"]))

    errors_arr = np.asarray(abs_errors, dtype=np.float64)
    mae_m = float(np.mean(errors_arr))
    rmse_m = float(np.sqrt(np.mean(errors_arr**2)))
    median_err_m = float(np.median(errors_arr))

    logger.info(
        "Localization (%d trials @ %.1f dB SNR, L=%.0fm, v=%.0fm/s) | "
        "MAE=%.3fm | RMSE=%.3fm | Median=%.3fm",
        num_trials,
        snr_db,
        pipe_length_m,
        wave_velocity,
        mae_m,
        rmse_m,
        median_err_m,
    )
    return {
        "num_trials": float(num_trials),
        "snr_db": float(snr_db),
        "pipe_length_m": float(pipe_length_m),
        "velocity_mps": float(wave_velocity),
        "mae_m": mae_m,
        "rmse_m": rmse_m,
        "median_error_m": median_err_m,
        "mean_confidence": float(np.mean(confidences)),
        "mean_psr": float(np.mean(psrs)),
    }


@torch.no_grad()
def benchmark_cpu_latency(
    ckpt_path: Path,
    num_runs: int = 50,
    warmup_runs: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Measure average CPU inference latency (ms) per 2-second audio clip."""
    cpu_model = load_model(ckpt_path, device="cpu")
    cpu_model.eval()
    rng = np.random.default_rng(seed)

    sample_clips = [
        rng.standard_normal(N_SAMPLES).astype(np.float32)
        for _ in range(num_runs + warmup_runs)
    ]

    for clip in sample_clips[:warmup_runs]:
        mel = audio_to_logmel(bandpass_filter(clip, SR), SR)
        tensor = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0)
        _ = cpu_model(tensor)

    e2e_latencies_ms: list[float] = []
    model_latencies_ms: list[float] = []

    for clip in sample_clips[warmup_runs:]:
        t0 = time.perf_counter()
        filtered = bandpass_filter(clip, SR)
        mel = audio_to_logmel(filtered, SR)
        tensor = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0)
        t_model_start = time.perf_counter()
        _ = cpu_model(tensor)
        t1 = time.perf_counter()

        e2e_latencies_ms.append((t1 - t0) * 1000.0)
        model_latencies_ms.append((t1 - t_model_start) * 1000.0)

    e2e_arr = np.asarray(e2e_latencies_ms, dtype=np.float64)
    model_arr = np.asarray(model_latencies_ms, dtype=np.float64)

    logger.info(
        "CPU Latency (%d runs) | End-to-End=%.2f ms (p95=%.2f ms) | "
        "Model-Only=%.2f ms",
        num_runs,
        float(np.mean(e2e_arr)),
        float(np.percentile(e2e_arr, 95)),
        float(np.mean(model_arr)),
    )
    return {
        "num_runs": float(num_runs),
        "avg_ms": float(np.mean(e2e_arr)),
        "std_ms": float(np.std(e2e_arr)),
        "p95_ms": float(np.percentile(e2e_arr, 95)),
        "model_only_avg_ms": float(np.mean(model_arr)),
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    output_path: Path,
) -> None:
    """Export a publication-ready dark-theme normalized confusion matrix PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums > 0,
    )

    display_labels = [name.replace("_", "\n") for name in class_names]

    fig, ax = plt.subplots(figsize=(8.5, 7.2), dpi=300)
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(PANEL_BG)

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="mako" if "mako" in plt.colormaps() else "viridis", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=TEXT_SECONDARY, labelcolor=TEXT_SECONDARY)
    cbar.outline.set_edgecolor(GRID_COLOR)
    cbar.set_label("Recall (Row-Normalized)", color=TEXT_PRIMARY, fontsize=10, labelpad=8)

    ax.set_xticks(np.arange(len(display_labels)))
    ax.set_yticks(np.arange(len(display_labels)))
    ax.set_xticklabels(display_labels, color=TEXT_PRIMARY, fontsize=9.5, fontweight="medium")
    ax.set_yticklabels(display_labels, color=TEXT_PRIMARY, fontsize=9.5, fontweight="medium")

    ax.set_xlabel("Predicted Class", color=TEXT_PRIMARY, fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Class", color=TEXT_PRIMARY, fontsize=11, fontweight="bold", labelpad=10)
    ax.set_title(
        "ZhylyPulse — Acoustic Pipe Leak Confusion Matrix",
        color=TEXT_PRIMARY,
        fontsize=13,
        fontweight="bold",
        pad=14,
    )

    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)
        spine.set_linewidth(1.0)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm_norm[i, j] * 100.0
            count = int(cm[i, j])
            txt_color = "#0B1120" if cm_norm[i, j] > 0.58 else TEXT_PRIMARY
            ax.text(
                j,
                i,
                f"{pct:.1f}%\n({count})",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9.5,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, facecolor=DARK_BG)
    plt.close(fig)


def plot_snr_robustness(
    snr_results: dict[str, dict[str, float]],
    output_path: Path,
) -> None:
    """Export a publication-ready dark-theme SNR robustness curve PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(snr_results.values(), key=lambda item: item["snr_db"])
    snrs = [item["snr_db"] for item in ordered]
    accs = [item["accuracy"] * 100.0 for item in ordered]
    f1s = [item["macro_f1"] * 100.0 for item in ordered]

    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=300)
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(PANEL_BG)

    ax.plot(
        snrs,
        accs,
        marker="o",
        linewidth=2.6,
        markersize=7.5,
        color=ACCENT_CYAN,
        label="Overall Accuracy (%)",
    )
    ax.plot(
        snrs,
        f1s,
        marker="s",
        linewidth=2.6,
        markersize=7.0,
        linestyle="--",
        color=ACCENT_EMERALD,
        label="Macro-F1 (%)",
    )

    ax.fill_between(snrs, f1s, accs, color=ACCENT_CYAN, alpha=0.08)

    for x_val, acc_val, f1_val in zip(snrs, accs, f1s):
        ax.annotate(
            f"{acc_val:.1f}%",
            xy=(x_val, acc_val),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color=ACCENT_CYAN,
            fontsize=8.5,
            fontweight="bold",
        )
        ax.annotate(
            f"{f1_val:.1f}%",
            xy=(x_val, f1_val),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            color=ACCENT_EMERALD,
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xticks(snrs)
    ax.set_xticklabels([f"{int(s):+d} dB" for s in snrs], color=TEXT_PRIMARY, fontsize=9.5)
    ax.tick_params(axis="y", colors=TEXT_SECONDARY, labelsize=9.5)
    ax.set_ylim(0.0, 108.0)

    ax.grid(True, linestyle=":", linewidth=0.8, color=GRID_COLOR, alpha=0.9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_edgecolor(GRID_COLOR)

    ax.set_xlabel("Urban Noise Signal-to-Noise Ratio (SNR)", color=TEXT_PRIMARY, fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Performance Score (%)", color=TEXT_PRIMARY, fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(
        "ZhylyPulse — Classification Robustness Under Almaty Urban Noise",
        color=TEXT_PRIMARY,
        fontsize=13,
        fontweight="bold",
        pad=14,
    )

    legend = ax.legend(
        loc="lower right",
        frameon=True,
        facecolor=DARK_BG,
        edgecolor=GRID_COLOR,
        labelcolor=TEXT_PRIMARY,
        fontsize=9.5,
    )
    legend.get_frame().set_alpha(0.92)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, facecolor=DARK_BG)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse evaluation CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate ZhylyPulseCNN and export metrics and presentation charts."
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=resolve_contract_path(("model", "model_ckpt", "best_model"), DEFAULT_CKPT_PATH),
        help="Path to trained model checkpoint.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=resolve_contract_path(("raw", "raw_dir", "data_raw"), DEFAULT_RAW_DIR),
        help="Path to raw audio dataset directory.",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=resolve_contract_path(("metrics", "metrics_json"), DEFAULT_METRICS_PATH),
        help="Output path for artifacts/metrics.json.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=resolve_contract_path(("artifacts", "artifacts_dir"), DEFAULT_ARTIFACTS_DIR),
        help="Directory for exported PNG charts.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Evaluation batch size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed matching train split.")
    return parser.parse_args()


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Run full test evaluation, robustness, localization, and latency benchmarks."""
    device = select_device()
    model = load_model(args.ckpt, device=device)

    _, _, test_samples = load_data_splits(raw_dir=args.data_dir, seed=args.seed)
    logger.info("Loaded %d test samples from '%s'.", len(test_samples), args.data_dir)

    test_waveforms = [load_waveform(path, target_sr=SR, n_samples=N_SAMPLES) for path, _ in test_samples]
    test_labels = [label for _, label in test_samples]

    clean_metrics = evaluate_waveforms(
        model=model,
        waveforms=test_waveforms,
        labels=test_labels,
        device=device,
        batch_size=args.batch_size,
        snr_db=None,
        seed=args.seed,
    )
    logger.info(
        "Clean Test Set | Accuracy=%.4f | Macro-F1=%.4f",
        clean_metrics["accuracy"],
        clean_metrics["macro_f1"],
    )

    snr_benchmark = benchmark_snr_robustness(
        model=model,
        waveforms=test_waveforms,
        labels=test_labels,
        device=device,
        batch_size=args.batch_size,
        snr_levels=SNR_LEVELS_DB,
        seed=args.seed,
    )

    localization_benchmark = benchmark_localization(
        num_trials=50,
        snr_db=5.0,
        pipe_length_m=100.0,
        seed=args.seed,
    )

    cpu_latency_benchmark = benchmark_cpu_latency(
        ckpt_path=args.ckpt,
        num_runs=50,
        seed=args.seed,
    )

    metrics_payload: dict[str, Any] = {
        "checkpoint": str(args.ckpt),
        "backbone": model.backbone_name,
        "classes": list(CLASSES),
        "num_test_samples": len(test_samples),
        "test_metrics": clean_metrics,
        "snr_robustness": snr_benchmark,
        "localization_benchmark": localization_benchmark,
        "cpu_latency_ms": cpu_latency_benchmark,
    }

    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics_payload, fp, indent=2)
    logger.info("Saved evaluation metrics to '%s'.", metrics_path)

    artifacts_dir = Path(args.artifacts_dir)
    cm_path = artifacts_dir / "confusion_matrix.png"
    snr_path = artifacts_dir / "snr_robustness.png"

    plot_confusion_matrix(
        cm=np.asarray(clean_metrics["confusion_matrix"], dtype=np.int64),
        class_names=CLASSES,
        output_path=cm_path,
    )
    plot_snr_robustness(
        snr_results=snr_benchmark,
        output_path=snr_path,
    )
    logger.info("Exported charts to '%s' and '%s'.", cm_path, snr_path)

    return metrics_payload


def main() -> None:
    """CLI entry point for model evaluation and benchmarking."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()