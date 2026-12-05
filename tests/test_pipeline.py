# FILE: tests/test_pipeline.py
"""End-to-end pytest verification suite for the ZhylyPulse acoustic leak pipeline."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy.io import wavfile
from scipy.signal import resample

from src.analytics.almaty_impact import estimate_leak_impact
from src.audio.dsp import add_urban_noise, audio_to_logmel, bandpass_filter
from src.audio.localization import gcc_phat_localize
from src.config import CLASSES, N_MELS, N_SAMPLES, SR
from src.models.classifier import ZhylyPulseCNN, load_model
from src.models.gradcam import SpectrogramGradCAM

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
EXPECTED_MEL_FRAMES: int = 126
EXPECTED_MEL_SHAPE: tuple[int, int] = (N_MELS, EXPECTED_MEL_FRAMES)
CHECKPOINT_PATH: Path = PROJECT_ROOT / "models" / "zhylypulse_best.pt"
DEMO_SAMPLES_DIR: Path = PROJECT_ROOT / "data" / "demo_samples"
DEMO_METADATA_PATH: Path = DEMO_SAMPLES_DIR / "metadata.json"
REQUIRED_CHECKPOINT_KEYS: set[str] = {
    "model_state_dict",
    "classes",
    "backbone",
    "val_f1",
    "sr",
    "n_mels",
}
REQUIRED_LOCALIZATION_KEYS: set[str] = {
    "distance_m",
    "delay_s",
    "psr",
    "confidence",
    "cc_curve",
    "lags_s",
}
REQUIRED_IMPACT_KEYS: set[str] = {
    "flow_l_min",
    "loss_m3_day",
    "cost_kzt_day",
    "excavation_saved_kzt",
    "severity",
}
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google_api_key", re.compile(r"AIza")),
    ("openai_or_sk_key", re.compile(r"(?<![A-Za-z0-9_])sk-")),
    ("github_pat", re.compile(r"ghp_")),
    ("hardcoded_password", re.compile(r"\bpassword\s*=", re.IGNORECASE)),
)


def _fractional_delay(signal: np.ndarray, delay_s: float, sr: int) -> np.ndarray:
    """Shift a 1D signal forward in time by ``delay_s`` seconds using FFT phase rotation.

    Args:
        signal: Input 1D waveform array.
        delay_s: Delay duration in seconds (positive delays arrival time).
        sr: Sampling rate in Hz.

    Returns:
        Time-shifted float32 waveform of the same length as ``signal``.
    """
    n = signal.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    spectrum = np.fft.rfft(signal.astype(np.float64))
    phase_shift = np.exp(-2j * np.pi * freqs * delay_s)
    shifted = np.fft.irfft(spectrum * phase_shift, n=n)
    return shifted.astype(np.float32)


def _load_wav_mono(wav_path: Path) -> tuple[int, np.ndarray]:
    """Load a WAV file into a mono float32 waveform normalized to [-1.0, 1.0].

    Args:
        wav_path: Filesystem path to the target WAV audio file.

    Returns:
        Tuple of ``(sample_rate, mono_float32_audio)``.
    """
    try:
        import soundfile as sf  # type: ignore[import-untyped]

        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        audio_arr = np.asarray(audio, dtype=np.float32)
    except ImportError:
        sr, raw = wavfile.read(str(wav_path))
        raw_arr = np.asarray(raw)
        if np.issubdtype(raw_arr.dtype, np.integer):
            max_val = float(np.iinfo(raw_arr.dtype).max)
            audio_arr = (raw_arr.astype(np.float32)) / max_val
        else:
            audio_arr = raw_arr.astype(np.float32)

    if audio_arr.ndim > 1:
        audio_arr = audio_arr.mean(axis=1).astype(np.float32)
    return int(sr), audio_arr


def _prepare_fixed_length_audio(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample and pad/crop a waveform to match ``(SR, N_SAMPLES)``.

    Args:
        audio: Mono 1D audio waveform.
        orig_sr: Original sampling rate of ``audio``.

    Returns:
        Float32 waveform of length ``N_SAMPLES`` at sample rate ``SR``.
    """
    y = audio.astype(np.float32)
    if orig_sr != SR and y.size > 0:
        target_len = max(1, int(round(y.shape[0] * (SR / float(orig_sr)))))
        y = np.asarray(resample(y, target_len), dtype=np.float32)

    if y.shape[0] < N_SAMPLES:
        y = np.pad(y, (0, N_SAMPLES - y.shape[0]), mode="constant")
    elif y.shape[0] > N_SAMPLES:
        y = y[:N_SAMPLES]
    return y.astype(np.float32)


def _resolve_target_layer(model: nn.Module) -> nn.Module:
    """Resolve the final convolutional feature layer for Grad-CAM visualization.

    Args:
        model: Classifier neural network instance.

    Returns:
        Target ``nn.Module`` suitable for hooking activations and gradients.

    Raises:
        RuntimeError: If no convolutional layer can be found in ``model``.
    """
    getter = getattr(model, "get_target_layer", None)
    if callable(getter):
        layer = getter()
        if isinstance(layer, nn.Module):
            return layer

    for container in (model, getattr(model, "backbone", None), getattr(model, "encoder", None)):
        if isinstance(container, nn.Module) and hasattr(container, "layer4"):
            layer4 = getattr(container, "layer4")
            if isinstance(layer4, nn.Sequential) and len(layer4) > 0:
                return layer4[-1]

    conv_layers = [module for module in model.modules() if isinstance(module, nn.Conv2d)]
    if not conv_layers:
        raise RuntimeError("No nn.Conv2d layer found in ZhylyPulseCNN for Grad-CAM.")
    return conv_layers[-1]


def _extract_wav_paths(metadata: Any, base_dir: Path) -> list[Path]:
    """Recursively collect all referenced ``.wav`` file paths from parsed metadata JSON.

    Args:
        metadata: Deserialized JSON content from ``metadata.json``.
        base_dir: Directory containing ``metadata.json`` for relative path resolution.

    Returns:
        Deduplicated, order-preserving list of resolved WAV file paths.
    """
    collected: list[Path] = []
    seen: set[Path] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, str) and node.lower().endswith(".wav"):
            raw_path = Path(node)
            if raw_path.is_absolute():
                resolved = raw_path
            elif (base_dir / raw_path).exists():
                resolved = base_dir / raw_path
            elif (PROJECT_ROOT / raw_path).exists():
                resolved = PROJECT_ROOT / raw_path
            else:
                resolved = base_dir / raw_path
            if resolved not in seen:
                seen.add(resolved)
                collected.append(resolved)

    _walk(metadata)
    return collected


def test_dsp_shapes_and_finite() -> None:
    """Verify bandpass_filter and audio_to_logmel shapes, dtype, and finiteness across edge signals."""
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, float(N_SAMPLES) / float(SR), N_SAMPLES, endpoint=False, dtype=np.float32)

    test_signals: dict[str, np.ndarray] = {
        "synthetic_leak": (
            0.4 * np.sin(2.0 * np.pi * 650.0 * t)
            + 0.25 * rng.standard_normal(N_SAMPLES)
        ).astype(np.float32),
        "silence_zeros": np.zeros(N_SAMPLES, dtype=np.float32),
        "clipped_noise": np.clip(rng.normal(0.0, 8.0, size=N_SAMPLES), -1.0, 1.0).astype(
            np.float32
        ),
        "clipped_dc_rail": np.ones(N_SAMPLES, dtype=np.float32),
    }

    for name, signal in test_signals.items():
        filtered = bandpass_filter(signal, SR)
        assert isinstance(filtered, np.ndarray), f"bandpass_filter must return ndarray ({name})"
        assert filtered.shape == (N_SAMPLES,), f"Unexpected filtered shape for {name}: {filtered.shape}"
        assert np.all(np.isfinite(filtered)), f"Non-finite values in bandpass output for {name}"

        mel = audio_to_logmel(filtered, SR)
        assert isinstance(mel, np.ndarray), f"audio_to_logmel must return ndarray ({name})"
        assert mel.shape == EXPECTED_MEL_SHAPE, (
            f"Expected mel shape {EXPECTED_MEL_SHAPE} for {name}, got {mel.shape}"
        )
        assert mel.dtype == np.float32, f"Expected float32 mel output for {name}, got {mel.dtype}"
        assert np.all(np.isfinite(mel)), f"NaN or Inf found in mel spectrogram for {name}"

    noisy = add_urban_noise(test_signals["synthetic_leak"], snr_db=5.0, rng=np.random.default_rng(7))
    assert noisy.shape == (N_SAMPLES,)
    assert np.all(np.isfinite(noisy))


@pytest.mark.parametrize("true_distance_m", [15.0, 30.0, 50.0, 75.0, 85.0])
@pytest.mark.parametrize("snr_db", [None, 5.0])
def test_gcc_phat_accuracy_clean_and_noisy(
    true_distance_m: float,
    snr_db: float | None,
) -> None:
    """Verify GCC-PHAT localization error stays below 1.0 m across clean and +5 dB SNR conditions."""
    length_m = 100.0
    velocity_mps = 1250.0
    seed_base = int(true_distance_m * 100) + (0 if snr_db is None else int(snr_db * 10))
    rng_src = np.random.default_rng(seed_base + 1)

    pad_len = N_SAMPLES * 2
    raw_source = rng_src.standard_normal(pad_len).astype(np.float32)
    bandlimited_source = bandpass_filter(raw_source, SR).astype(np.float32)

    delay_a_s = true_distance_m / velocity_mps
    delay_b_s = (length_m - true_distance_m) / velocity_mps

    full_a = _fractional_delay(bandlimited_source, delay_a_s, SR)
    full_b = _fractional_delay(bandlimited_source, delay_b_s, SR)

    start_idx = N_SAMPLES // 2
    end_idx = start_idx + N_SAMPLES
    sig_a = full_a[start_idx:end_idx].copy()
    sig_b = full_b[start_idx:end_idx].copy()

    if snr_db is not None:
        sig_a = add_urban_noise(sig_a, snr_db=snr_db, rng=np.random.default_rng(seed_base + 101))
        sig_b = add_urban_noise(sig_b, snr_db=snr_db, rng=np.random.default_rng(seed_base + 202))

    result = gcc_phat_localize(
        sig_a=sig_a,
        sig_b=sig_b,
        sr=SR,
        length_m=length_m,
        velocity_mps=velocity_mps,
    )

    assert isinstance(result, dict)
    assert REQUIRED_LOCALIZATION_KEYS.issubset(result.keys())

    estimated_distance_m = float(result["distance_m"])
    abs_error_m = abs(estimated_distance_m - true_distance_m)
    assert np.isfinite(estimated_distance_m)
    assert np.isfinite(float(result["delay_s"]))
    assert np.isfinite(float(result["psr"]))
    assert np.isfinite(float(result["confidence"]))
    assert abs_error_m < 1.0, (
        f"Localization error {abs_error_m:.3f} m exceeded 1.0 m "
        f"(true={true_distance_m} m, est={estimated_distance_m:.3f} m, snr_db={snr_db})"
    )


def test_cnn_forward_and_checkpoint() -> None:
    """Verify ZhylyPulseCNN forward pass probabilities and optional trained checkpoint inference."""
    device = torch.device("cpu")
    model = ZhylyPulseCNN(
        num_classes=len(CLASSES),
        backbone="resnet18",
        pretrained=False,
    ).to(device)
    model.eval()

    torch.manual_seed(0)
    batch = torch.randn(2, 1, N_MELS, EXPECTED_MEL_FRAMES, dtype=torch.float32, device=device)
    with torch.no_grad():
        logits = model(batch)

    assert logits.shape == (2, len(CLASSES))
    assert torch.all(torch.isfinite(logits))

    probs = torch.softmax(logits, dim=1)
    prob_sums = probs.sum(dim=1)
    assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-5)
    assert float(probs.min().item()) >= 0.0
    assert float(probs.max().item()) <= 1.0

    if CHECKPOINT_PATH.exists():
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        assert isinstance(checkpoint, dict)
        assert REQUIRED_CHECKPOINT_KEYS.issubset(checkpoint.keys())
        assert list(checkpoint["classes"]) == list(CLASSES)
        assert int(checkpoint["sr"]) == SR
        assert int(checkpoint["n_mels"]) == N_MELS

        loaded = load_model(CHECKPOINT_PATH, device)
        ckpt_model = loaded[0] if isinstance(loaded, tuple) else loaded
        assert isinstance(ckpt_model, nn.Module)
        ckpt_model.eval()

        demo_wavs: list[Path] = []
        if DEMO_METADATA_PATH.exists():
            metadata = json.loads(DEMO_METADATA_PATH.read_text(encoding="utf-8"))
            demo_wavs = [p for p in _extract_wav_paths(metadata, DEMO_SAMPLES_DIR) if p.exists()]
        if not demo_wavs and DEMO_SAMPLES_DIR.exists():
            demo_wavs = sorted(DEMO_SAMPLES_DIR.rglob("*.wav"))

        for wav_path in demo_wavs:
            wav_sr, audio = _load_wav_mono(wav_path)
            fixed_audio = _prepare_fixed_length_audio(audio, wav_sr)
            filtered = bandpass_filter(fixed_audio, SR)
            mel = audio_to_logmel(filtered, SR)
            input_tensor = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(device)

            with torch.no_grad():
                demo_logits = ckpt_model(input_tensor)

            assert demo_logits.shape == (1, len(CLASSES))
            assert torch.all(torch.isfinite(demo_logits))
            demo_probs = torch.softmax(demo_logits, dim=1)
            assert torch.allclose(demo_probs.sum(dim=1), torch.ones(1, device=device), atol=1e-5)


def test_gradcam_valid_heatmap() -> None:
    """Verify SpectrogramGradCAM generates a finite (64, 126) heatmap normalized within [0.0, 1.0]."""
    torch.manual_seed(123)
    model = ZhylyPulseCNN(
        num_classes=len(CLASSES),
        backbone="resnet18",
        pretrained=False,
    )
    model.eval()

    target_layer = _resolve_target_layer(model)
    gradcam = SpectrogramGradCAM(model, target_layer)
    input_tensor = torch.randn(1, 1, N_MELS, EXPECTED_MEL_FRAMES, dtype=torch.float32)

    heatmap = gradcam.generate(input_tensor, class_idx=1)

    assert isinstance(heatmap, np.ndarray)
    assert heatmap.shape == EXPECTED_MEL_SHAPE, (
        f"Expected Grad-CAM shape {EXPECTED_MEL_SHAPE}, got {heatmap.shape}"
    )
    assert np.all(np.isfinite(heatmap)), "Grad-CAM heatmap contains NaN or Inf values."
    assert float(np.min(heatmap)) >= 0.0, f"Grad-CAM minimum below 0.0: {float(np.min(heatmap))}"
    assert float(np.max(heatmap)) <= 1.0, f"Grad-CAM maximum above 1.0: {float(np.max(heatmap))}"


def test_almaty_impact_sanity() -> None:
    """Verify economic and hydraulic impact ordering across leak severity classes."""
    pressure_bar = 6.0
    days = 30

    results: dict[str, dict[str, Any]] = {}
    for leak_class in CLASSES:
        impact = estimate_leak_impact(leak_class, pressure_bar=pressure_bar, days=days)
        assert isinstance(impact, dict)
        assert REQUIRED_IMPACT_KEYS.issubset(impact.keys())
        results[leak_class] = impact

    no_leak = results["No_Leak"]
    gasket = results["Gasket_Leak"]
    orifice = results["Orifice_Leak"]

    assert float(no_leak["cost_kzt_day"]) == 0.0
    assert float(no_leak["flow_l_min"]) == 0.0
    assert float(no_leak["loss_m3_day"]) == 0.0

    assert float(gasket["cost_kzt_day"]) > 0.0
    assert float(orifice["cost_kzt_day"]) > float(gasket["cost_kzt_day"])
    assert float(orifice["flow_l_min"]) > float(gasket["flow_l_min"]) > 0.0

    for active_class in CLASSES[1:]:
        assert float(results[active_class]["cost_kzt_day"]) > 0.0
        assert float(results[active_class]["loss_m3_day"]) > 0.0
        assert float(results[active_class]["excavation_saved_kzt"]) >= 0.0


def test_no_hardcoded_secrets() -> None:
    """Scan all Python files in src/ and app.py to ensure zero hardcoded API keys or passwords."""
    files_to_scan: list[Path] = []
    src_dir = PROJECT_ROOT / "src"
    if src_dir.exists():
        files_to_scan.extend(sorted(src_dir.rglob("*.py")))

    app_py = PROJECT_ROOT / "app.py"
    if app_py.exists():
        files_to_scan.append(app_py)

    assert len(files_to_scan) > 0, "No Python source files found in src/ or app.py to scan."

    violations: list[str] = []
    for file_path in files_to_scan:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        rel_path = file_path.relative_to(PROJECT_ROOT)
        for line_num, line in enumerate(content.splitlines(), start=1):
            for pattern_name, regex in SECRET_PATTERNS:
                if regex.search(line):
                    violations.append(f"{rel_path}:{line_num} matched {pattern_name}")

    assert not violations, "Potential hardcoded secrets detected:\n" + "\n".join(violations)


def test_demo_samples_exist_and_loadable() -> None:
    """Verify data/demo_samples/metadata.json exists and every referenced WAV file loads cleanly."""
    assert DEMO_METADATA_PATH.exists(), f"Missing demo metadata file: {DEMO_METADATA_PATH}"

    raw_text = DEMO_METADATA_PATH.read_text(encoding="utf-8")
    metadata = json.loads(raw_text)
    assert metadata, "data/demo_samples/metadata.json must not be empty."

    wav_paths = _extract_wav_paths(metadata, DEMO_SAMPLES_DIR)
    assert len(wav_paths) > 0, "No WAV files were referenced in data/demo_samples/metadata.json."

    for wav_path in wav_paths:
        assert wav_path.exists(), f"Referenced demo WAV file does not exist: {wav_path}"
        sr, audio = _load_wav_mono(wav_path)
        assert sr > 0, f"Invalid sample rate {sr} in {wav_path}"
        assert audio.size > 0, f"Empty audio waveform in {wav_path}"
        assert np.all(np.isfinite(audio)), f"Non-finite samples detected in {wav_path}"