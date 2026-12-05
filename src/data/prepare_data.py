# FILE: src/data/prepare_data.py
"""Data preparation pipeline for ZhylyPulse acoustic pipe leak detection.

Supports two seamless acquisition modes:
1. Real dataset mode: recursively scans ``data/raw/`` for labeled ``.wav`` files
   (compatible with the Aghashahi et al. Water Distribution Acoustic Dataset)
   and slices recordings into fixed 2.0-second windows.
2. Physics-informed acoustic simulator mode: fallback or class-balance
   augmentation synthesizing realistic pipe vibration signatures for all five
   classes with urban traffic noise, spectral jitter, and intra-class variance.

Also generates two-sensor demonstration scenarios in ``data/demo_samples/`` with
known ground-truth leak distances via sub-sample fractional delay.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal

from src.audio.dsp import add_urban_noise
from src.config import (
    CLASSES,
    DURATION,
    HIGHCUT,
    LOWCUT,
    N_SAMPLES,
    PATHS,
    PIPE_VELOCITIES,
    SR,
)

LOGGER = logging.getLogger(__name__)

_CLASS_KEYWORD_PATTERNS: dict[str, re.Pattern[str]] = {
    "No_Leak": re.compile(
        r"(?:^|[\s_\-/\\])(?:no[_\-\s]?leak|non[_\-\s]?leak|normal|healthy|background|nl)(?:$|[\s_\-/\\0-9])",
        re.IGNORECASE,
    ),
    "Circumferential_Crack": re.compile(
        r"(?:^|[\s_\-/\\])(?:circumferential(?:[_\-\s]?crack)?|cc)(?:$|[\s_\-/\\0-9])",
        re.IGNORECASE,
    ),
    "Longitudinal_Crack": re.compile(
        r"(?:^|[\s_\-/\\])(?:longitudinal(?:[_\-\s]?crack)?|lc)(?:$|[\s_\-/\\0-9])",
        re.IGNORECASE,
    ),
    "Gasket_Leak": re.compile(
        r"(?:^|[\s_\-/\\])(?:gasket(?:[_\-\s]?leak)?|gl)(?:$|[\s_\-/\\0-9])",
        re.IGNORECASE,
    ),
    "Orifice_Leak": re.compile(
        r"(?:^|[\s_\-/\\])(?:orifice(?:[_\-\s]?leak)?|ol)(?:$|[\s_\-/\\0-9])",
        re.IGNORECASE,
    ),
}

_DEMO_SCENARIOS: dict[str, dict[str, Any]] = {
    "No_Leak": {
        "d_true_m": None,
        "pressure_bar": 4.2,
        "pipe_diameter_mm": 300.0,
        "sensor_snr_db": 16.0,
    },
    "Circumferential_Crack": {
        "d_true_m": 27.5,
        "pressure_bar": 4.8,
        "pipe_diameter_mm": 250.0,
        "sensor_snr_db": 15.0,
    },
    "Longitudinal_Crack": {
        "d_true_m": 63.0,
        "pressure_bar": 5.5,
        "pipe_diameter_mm": 350.0,
        "sensor_snr_db": 14.5,
    },
    "Gasket_Leak": {
        "d_true_m": 41.5,
        "pressure_bar": 3.6,
        "pipe_diameter_mm": 200.0,
        "sensor_snr_db": 15.5,
    },
    "Orifice_Leak": {
        "d_true_m": 76.0,
        "pressure_bar": 6.2,
        "pipe_diameter_mm": 400.0,
        "sensor_snr_db": 14.0,
    },
}


def _resolve_config_path(keys: tuple[str, ...], fallback: str) -> Path:
    """Resolve a path from ``src.config.PATHS`` with a safe fallback."""
    if isinstance(PATHS, dict):
        for key in keys:
            if key in PATHS and PATHS[key] is not None:
                return Path(PATHS[key])
    else:
        for key in keys:
            value = getattr(PATHS, key, None)
            if value is not None:
                return Path(value)
    return Path(fallback)


def _get_steel_velocity() -> float:
    """Retrieve acoustic wave velocity for steel pipes from ``PIPE_VELOCITIES``."""
    if isinstance(PIPE_VELOCITIES, dict):
        for key, value in PIPE_VELOCITIES.items():
            key_lower = str(key).lower()
            if "steel" in key_lower or "сталь" in key_lower:
                return float(value)
    return 1250.0


def apply_fractional_delay(sig: np.ndarray, delay_samples: float) -> np.ndarray:
    """Apply an exact sub-sample time delay via zero-padded FFT phase shifting.

    Positive ``delay_samples`` shifts the waveform forward in time (later
    arrival at the sensor). Zero-padding prevents circular wrap-around.

    Args:
        sig: 1D input signal array.
        delay_samples: Delay in samples (may be fractional and positive or negative).

    Returns:
        Time-shifted 1D ``float32`` signal with the same length as ``sig``.
    """
    x = np.asarray(sig, dtype=np.float64)
    n = x.shape[0]
    if n == 0 or abs(delay_samples) < 1e-12:
        return x.astype(np.float32, copy=True)

    pad_len = int(np.ceil(abs(delay_samples))) + 64
    n_fft = 1 << int(np.ceil(np.log2(max(n + pad_len, 2))))
    spectrum = np.fft.rfft(x, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft)
    phase_shift = np.exp(-2j * np.pi * freqs * float(delay_samples))
    delayed = np.fft.irfft(spectrum * phase_shift, n=n_fft)[:n]
    return delayed.astype(np.float32)


def _sos_bandpass(
    sig: np.ndarray,
    low_hz: float,
    high_hz: float,
    sr: int = SR,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter using SOS stability."""
    nyquist = 0.5 * sr
    low = float(np.clip(low_hz, 5.0, nyquist - 20.0))
    high = float(np.clip(high_hz, low + 10.0, nyquist - 5.0))
    sos = signal.butter(order, [low / nyquist, high / nyquist], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, sig.astype(np.float64)).astype(np.float32)


def _sos_lowpass(sig: np.ndarray, cutoff_hz: float, sr: int = SR, order: int = 4) -> np.ndarray:
    """Apply a zero-phase Butterworth lowpass filter."""
    nyquist = 0.5 * sr
    cutoff = float(np.clip(cutoff_hz, 1.0, nyquist - 5.0))
    sos = signal.butter(order, cutoff / nyquist, btype="lowpass", output="sos")
    return signal.sosfiltfilt(sos, sig.astype(np.float64)).astype(np.float32)


def _pink_noise(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Generate unit-RMS 1/f pink noise via frequency-domain spectral shaping."""
    white = rng.standard_normal(n_samples)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / SR)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 10.0))
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n_samples)
    rms = float(np.sqrt(np.mean(pink**2)) + 1e-8)
    return (pink / rms).astype(np.float32)


def _normalize_rms(sig: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    """Scale signal to a target RMS amplitude safely."""
    rms = float(np.sqrt(np.mean(sig.astype(np.float64) ** 2)))
    if rms < 1e-8:
        return np.zeros_like(sig, dtype=np.float32)
    return (sig * (target_rms / rms)).astype(np.float32)


def _apply_pipe_transfer_function(
    sig: np.ndarray,
    pipe_diameter_mm: float,
    rng: np.random.Generator,
    sr: int = SR,
) -> np.ndarray:
    """Apply realistic pipe-wall coupling and soil-damping spectral coloring."""
    n = sig.shape[0]
    spec = np.fft.rfft(sig.astype(np.float64))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)

    # Mild random spectral tilt representing backfill damping and sensor coupling
    tilt_db_per_khz = float(rng.uniform(-2.5, 2.0))
    tilt_gain = 10.0 ** ((tilt_db_per_khz * (freqs / 1000.0)) / 20.0)

    # Diameter-dependent structural mode coloring (larger pipes -> lower modes)
    diameter_scale = 250.0 / max(pipe_diameter_mm, 80.0)
    response = tilt_gain.copy()
    n_modes = int(rng.integers(2, 4))
    for _ in range(n_modes):
        f0 = float(rng.uniform(220.0, 2400.0)) * np.clip(diameter_scale, 0.55, 1.55)
        bw = float(rng.uniform(70.0, 260.0))
        gain_db = float(rng.uniform(-4.0, 4.5))
        bump = np.exp(-0.5 * ((freqs - f0) / bw) ** 2)
        response *= 10.0 ** ((gain_db * bump) / 20.0)

    shaped = np.fft.irfft(spec * response, n=n)
    return shaped.astype(np.float32)


def _add_micro_bursts(
    n_samples: int,
    low_hz: float,
    high_hz: float,
    count_range: tuple[int, int],
    strength: float,
    rng: np.random.Generator,
    sr: int = SR,
) -> np.ndarray:
    """Synthesize stochastic short-duration turbulent cavitation micro-bursts."""
    burst_track = np.zeros(n_samples, dtype=np.float32)
    n_bursts = int(rng.integers(count_range[0], count_range[1] + 1))
    if n_bursts <= 0:
        return burst_track

    carrier = _sos_bandpass(rng.standard_normal(n_samples).astype(np.float32), low_hz, high_hz, sr=sr)
    carrier = _normalize_rms(carrier, target_rms=1.0)
    for _ in range(n_bursts):
        dur = int(rng.uniform(0.015, 0.095) * sr)
        if dur >= n_samples:
            continue
        start = int(rng.integers(0, n_samples - dur))
        window = signal.windows.tukey(dur, alpha=0.6).astype(np.float32)
        amp = float(rng.uniform(0.4, 1.2) * strength)
        burst_track[start : start + dur] += amp * window * carrier[start : start + dur]
    return burst_track


def _synthesize_base_flow(
    n_samples: int,
    pressure_bar: float,
    rng: np.random.Generator,
    sr: int = SR,
) -> np.ndarray:
    """Synthesize steady laminar/turbulent pipe flow hum and 50 Hz pump harmonics."""
    t = np.arange(n_samples, dtype=np.float64) / sr
    pink = _pink_noise(n_samples, rng)
    flow_low = float(rng.uniform(55.0, 95.0))
    flow_high = float(rng.uniform(220.0, 340.0))
    flow_hum = _sos_bandpass(pink, flow_low, flow_high, sr=sr, order=3)
    flow_hum = _normalize_rms(flow_hum, target_rms=0.06 + 0.008 * pressure_bar)

    # Subtle 50 Hz Kazakhstan grid / municipal pump harmonics with phase drift
    hum_amp = float(rng.uniform(0.004, 0.020))
    phase_base = float(rng.uniform(0.0, 2.0 * np.pi))
    f_grid = float(rng.uniform(49.5, 50.5))
    pump_hum = (
        hum_amp * np.sin(2.0 * np.pi * f_grid * t + phase_base)
        + 0.45 * hum_amp * np.sin(2.0 * np.pi * (2.0 * f_grid) * t + phase_base + 0.7)
        + 0.20 * hum_amp * np.sin(2.0 * np.pi * (3.0 * f_grid) * t + phase_base + 1.4)
    ).astype(np.float32)

    # Gentle broadband pipe background
    broad_bg = _sos_bandpass(
        rng.standard_normal(n_samples).astype(np.float32),
        LOWCUT,
        HIGHCUT,
        sr=sr,
        order=2,
    )
    broad_bg = _normalize_rms(broad_bg, target_rms=float(rng.uniform(0.008, 0.025)))
    return (flow_hum + pump_hum + broad_bg).astype(np.float32)


def synthesize_pipe_signal(
    class_name: str,
    rng: np.random.Generator,
    n_samples: int = N_SAMPLES,
    sr: int = SR,
    pressure_bar: float | None = None,
    pipe_diameter_mm: float | None = None,
    add_noise: bool = True,
    snr_range: tuple[float, float] = (-2.0, 20.0),
) -> tuple[np.ndarray, float]:
    """Synthesize a physics-informed acoustic pipe vibration waveform.

    Generates class-specific spectral and temporal mechanics with realistic
    intra-class variance (diameter, pressure, turbulence, harmonic resonance,
    micro-bursts, spectral jitter) and optional urban traffic noise.

    Args:
        class_name: Target acoustic class name from ``src.config.CLASSES``.
        rng: NumPy random number generator for reproducibility.
        n_samples: Output sample count (default 32000 for 2.0 s at 16 kHz).
        sr: Sampling rate in Hz.
        pressure_bar: Optional pipe operating pressure in bar.
        pipe_diameter_mm: Optional pipe inner diameter in mm.
        add_noise: Whether to inject realistic urban background noise.
        snr_range: Min/max SNR (dB) used when ``add_noise`` is True.

    Returns:
        Tuple of ``(waveform_float32, applied_snr_db)``.
    """
    if class_name not in CLASSES:
        raise ValueError(f"Unknown class_name '{class_name}'. Expected one of {CLASSES}.")

    pressure = float(pressure_bar if pressure_bar is not None else rng.uniform(2.0, 7.8))
    diameter = float(pipe_diameter_mm if pipe_diameter_mm is not None else rng.uniform(100.0, 600.0))
    t = np.arange(n_samples, dtype=np.float64) / sr

    # Pressure slightly lifts frequency centroids; larger diameters pull modes downward
    p_shift = 0.88 + 0.04 * pressure
    d_shift = np.clip((260.0 / diameter) ** 0.25, 0.82, 1.22)

    base_flow = _synthesize_base_flow(n_samples, pressure, rng, sr=sr)

    if class_name == "No_Leak":
        sig = base_flow.copy()
        # Occasional gentle flow/valve surge so No_Leak is not trivially stationary
        if rng.random() < 0.35:
            surge_env = 1.0 + float(rng.uniform(0.10, 0.35)) * np.sin(
                2.0 * np.pi * float(rng.uniform(0.3, 1.8)) * t + float(rng.uniform(0.0, 2.0 * np.pi))
            )
            sig = (sig * surge_env.astype(np.float32)).astype(np.float32)
        if rng.random() < 0.25:
            sig += _add_micro_bursts(
                n_samples,
                low_hz=120.0,
                high_hz=750.0,
                count_range=(1, 2),
                strength=float(rng.uniform(0.02, 0.06)),
                rng=rng,
                sr=sr,
            )

    elif class_name == "Circumferential_Crack":
        # Strong narrowband structural resonance peaks (400-1200 Hz) + modulated flow hiss
        leak_comp = np.zeros(n_samples, dtype=np.float32)
        n_peaks = int(rng.integers(2, 5))
        exciter = rng.standard_normal(n_samples).astype(np.float32)
        base_f0 = float(rng.uniform(410.0, 780.0)) * d_shift
        for idx in range(n_peaks):
            center_hz = float(
                np.clip(
                    base_f0 * (1.0 + 0.38 * idx + float(rng.uniform(-0.08, 0.12))) * p_shift,
                    380.0,
                    1280.0,
                )
            )
            bw_hz = float(rng.uniform(35.0, 105.0))
            mode = _sos_bandpass(exciter, center_hz - 0.5 * bw_hz, center_hz + 0.5 * bw_hz, sr=sr, order=4)
            # Slow structural modulation + subtle pitch wobble
            mod_hz = float(rng.uniform(0.6, 3.2))
            mod_env = (
                1.0
                + float(rng.uniform(0.15, 0.40))
                * np.sin(2.0 * np.pi * mod_hz * t + float(rng.uniform(0.0, 2.0 * np.pi)))
            ).astype(np.float32)
            weight = float(rng.uniform(0.55, 1.15)) / (1.0 + 0.22 * idx)
            leak_comp += weight * _normalize_rms(mode, target_rms=0.10) * mod_env

        # Modulated flow hiss overlapping slightly into mid-band
        hiss_low = float(rng.uniform(380.0, 620.0))
        hiss_high = float(rng.uniform(1150.0, 1750.0))
        hiss = _sos_bandpass(rng.standard_normal(n_samples).astype(np.float32), hiss_low, hiss_high, sr=sr, order=3)
        turb_env = _sos_lowpass(rng.standard_normal(n_samples).astype(np.float32), cutoff_hz=float(rng.uniform(2.0, 6.0)), sr=sr)
        turb_env = 1.0 + 0.35 * (turb_env / (float(np.std(turb_env)) + 1e-8))
        hiss = _normalize_rms(hiss, target_rms=float(rng.uniform(0.04, 0.10))) * np.clip(turb_env, 0.35, 1.75)

        sig = base_flow + leak_comp + hiss.astype(np.float32)

    elif class_name == "Longitudinal_Crack":
        # Wider mid-frequency turbulent band (700-2200 Hz) + irregular pressure fluctuations
        low_edge = float(np.clip(rng.uniform(620.0, 920.0) * d_shift, 550.0, 1050.0))
        high_edge = float(np.clip(rng.uniform(1750.0, 2350.0) * p_shift, 1600.0, 2600.0))
        raw_turb = rng.standard_normal(n_samples).astype(np.float32)
        mid_band = _sos_bandpass(raw_turb, low_edge, high_edge, sr=sr, order=4)

        # Irregular non-periodic pressure fluctuation envelope
        fluct = _sos_lowpass(
            rng.standard_normal(n_samples).astype(np.float32),
            cutoff_hz=float(rng.uniform(1.2, 5.5)),
            sr=sr,
            order=3,
        )
        fluct = fluct / (float(np.std(fluct)) + 1e-8)
        fluct_env = np.clip(1.0 + float(rng.uniform(0.30, 0.60)) * fluct, 0.25, 2.2).astype(np.float32)
        mid_band = _normalize_rms(mid_band, target_rms=float(rng.uniform(0.11, 0.20))) * fluct_env

        # Secondary resonant seam harmonic + stochastic turbulence micro-bursts
        seam_f = float(rng.uniform(950.0, 1850.0))
        seam_mode = _sos_bandpass(
            rng.standard_normal(n_samples).astype(np.float32),
            seam_f - 140.0,
            seam_f + 140.0,
            sr=sr,
            order=3,
        )
        seam_mode = _normalize_rms(seam_mode, target_rms=float(rng.uniform(0.03, 0.08)))
        bursts = _add_micro_bursts(
            n_samples,
            low_hz=800.0,
            high_hz=2500.0,
            count_range=(2, 6),
            strength=float(rng.uniform(0.05, 0.14)),
            rng=rng,
            sr=sr,
        )
        sig = base_flow + mid_band + seam_mode + bursts

    elif class_name == "Gasket_Leak":
        # Rhythmic low-mid frequency pulsation/flutter (150-650 Hz, 4-12 Hz AM) + soft leak noise
        carrier_low = float(rng.uniform(140.0, 240.0))
        carrier_high = float(rng.uniform(520.0, 720.0))
        carrier = _sos_bandpass(
            _pink_noise(n_samples, rng),
            carrier_low,
            carrier_high,
            sr=sr,
            order=4,
        )
        carrier = _normalize_rms(carrier, target_rms=float(rng.uniform(0.11, 0.19)))

        # Elastomer gasket flutter with slight FM rate wobble
        flutter_hz = float(rng.uniform(4.0, 12.0))
        fm_wobble = float(rng.uniform(0.15, 0.65)) * np.sin(
            2.0 * np.pi * float(rng.uniform(0.4, 1.5)) * t + float(rng.uniform(0.0, 2.0 * np.pi))
        )
        inst_phase = 2.0 * np.pi * np.cumsum(np.full(n_samples, flutter_hz / sr) + fm_wobble / sr)
        phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
        mod_depth = float(rng.uniform(0.45, 0.82))
        # Slightly asymmetric pulse shape from periodic gasket lip opening
        pulse = 0.5 * (1.0 + np.sin(inst_phase + phase0)) + 0.18 * np.sin(2.0 * (inst_phase + phase0))
        flutter_env = np.clip((1.0 - mod_depth) + mod_depth * pulse, 0.12, 1.65).astype(np.float32)

        # Soft broadband leak hiss synchronized weakly with the gasket opening
        soft_hiss = _sos_bandpass(
            rng.standard_normal(n_samples).astype(np.float32),
            float(rng.uniform(450.0, 700.0)),
            float(rng.uniform(1250.0, 1950.0)),
            sr=sr,
            order=3,
        )
        soft_hiss = _normalize_rms(soft_hiss, target_rms=float(rng.uniform(0.03, 0.08))) * (
            0.65 + 0.35 * flutter_env
        )
        sig = base_flow + carrier * flutter_env + soft_hiss

    else:  # Orifice_Leak
        # Intense high-frequency turbulent jet hiss (1800-3800 Hz) + sharp broadband energy
        jet_low = float(np.clip(rng.uniform(1650.0, 2150.0) * (0.95 + 0.02 * pressure), 1550.0, 2350.0))
        jet_high = float(np.clip(rng.uniform(3350.0, 3920.0), jet_low + 750.0, 3960.0))
        jet_hiss = _sos_bandpass(
            rng.standard_normal(n_samples).astype(np.float32),
            jet_low,
            jet_high,
            sr=sr,
            order=4,
        )
        jet_hiss = _normalize_rms(jet_hiss, target_rms=float(rng.uniform(0.14, 0.24)))

        # Sharp broadband turbulent jet energy extending down into upper-mid band
        broad_jet = _sos_bandpass(
            rng.standard_normal(n_samples).astype(np.float32),
            float(rng.uniform(900.0, 1400.0)),
            3950.0,
            sr=sr,
            order=3,
        )
        broad_jet = _normalize_rms(broad_jet, target_rms=float(rng.uniform(0.06, 0.13)))

        # High-frequency turbulent pressure jitter + micro-cavitation bursts
        hf_env = _sos_lowpass(
            rng.standard_normal(n_samples).astype(np.float32),
            cutoff_hz=float(rng.uniform(3.0, 10.0)),
            sr=sr,
            order=2,
        )
        hf_env = np.clip(1.0 + 0.22 * (hf_env / (float(np.std(hf_env)) + 1e-8)), 0.55, 1.55).astype(np.float32)
        cav_bursts = _add_micro_bursts(
            n_samples,
            low_hz=2000.0,
            high_hz=3900.0,
            count_range=(2, 5),
            strength=float(rng.uniform(0.05, 0.12)),
            rng=rng,
            sr=sr,
        )
        sig = base_flow + (jet_hiss + broad_jet) * hf_env + cav_bursts

    # Pipe wall transfer function coloring + band-limiting to sensor bandwidth
    sig = _apply_pipe_transfer_function(sig, pipe_diameter_mm=diameter, rng=rng, sr=sr)
    sig = _sos_bandpass(sig, LOWCUT, HIGHCUT, sr=sr, order=4)

    # Normalize before noise injection so SNR is physically meaningful across classes
    sig = _normalize_rms(sig, target_rms=0.12)

    applied_snr = float("inf")
    if add_noise:
        applied_snr = float(rng.uniform(snr_range[0], snr_range[1]))
        sig = add_urban_noise(sig, snr_db=applied_snr, rng=rng)

    # Random amplitude scaling prevents classifier reliance on raw loudness
    peak = float(np.max(np.abs(sig)) + 1e-8)
    target_peak = float(rng.uniform(0.25, 0.90))
    sig = np.clip(sig * (target_peak / peak), -0.98, 0.98).astype(np.float32)
    return sig, applied_snr


def _infer_class_from_path(wav_path: Path, raw_root: Path) -> str | None:
    """Infer canonical class name from relative subfolder/filename keywords."""
    rel_path = str(wav_path.relative_to(raw_root))
    for class_name in CLASSES:
        if _CLASS_KEYWORD_PATTERNS[class_name].search(rel_path):
            return class_name
    return None


def _load_wav_mono_resampled(wav_path: Path, target_sr: int = SR) -> np.ndarray:
    """Load a WAV file as mono float32 resampled to ``target_sr``."""
    audio, orig_sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    if orig_sr != target_sr:
        gcd = int(np.gcd(int(orig_sr), int(target_sr)))
        up = int(target_sr) // gcd
        down = int(orig_sr) // gcd
        audio = signal.resample_poly(audio.astype(np.float64), up, down).astype(np.float32)
    return audio


def _slice_audio_windows(
    audio: np.ndarray,
    window_samples: int = N_SAMPLES,
    hop_samples: int | None = None,
    min_rms: float = 1e-5,
) -> list[np.ndarray]:
    """Slice a waveform into fixed-length windows, padding short clips once."""
    hop = hop_samples if hop_samples is not None else window_samples
    n = audio.shape[0]
    if n < window_samples:
        if n < window_samples // 2:
            return []
        padded = np.pad(audio, (0, window_samples - n), mode="reflect").astype(np.float32)
        rms = float(np.sqrt(np.mean(padded**2)))
        return [padded] if rms >= min_rms else []

    windows: list[np.ndarray] = []
    for start in range(0, n - window_samples + 1, hop):
        chunk = audio[start : start + window_samples].astype(np.float32, copy=True)
        rms = float(np.sqrt(np.mean(chunk**2)))
        if rms >= min_rms:
            windows.append(chunk)
    return windows


def _collect_real_dataset(
    raw_dir: Path,
    clips_dir: Path,
    samples_per_class: int,
    rng: np.random.Generator,
) -> dict[str, list[dict[str, Any]]]:
    """Scan ``raw_dir`` recursively for WAVs, slice into 2.0 s clips, and save."""
    records_by_class: dict[str, list[dict[str, Any]]] = {cls: [] for cls in CLASSES}
    if not raw_dir.exists():
        return records_by_class

    wav_files = sorted(raw_dir.rglob("*.wav"))
    if not wav_files:
        return records_by_class

    grouped_files: dict[str, list[Path]] = {cls: [] for cls in CLASSES}
    for wav_path in wav_files:
        inferred = _infer_class_from_path(wav_path, raw_dir)
        if inferred is not None:
            grouped_files[inferred].append(wav_path)

    for class_idx, class_name in enumerate(CLASSES):
        files = grouped_files[class_name]
        if not files:
            continue

        rng.shuffle(files)
        class_dir = clips_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        clip_counter = 0

        for wav_path in files:
            if clip_counter >= samples_per_class:
                break
            try:
                audio = _load_wav_mono_resampled(wav_path, target_sr=SR)
            except Exception as exc:
                LOGGER.warning("Skipping unreadable WAV %s: %s", wav_path, exc)
                continue

            windows = _slice_audio_windows(audio, window_samples=N_SAMPLES)
            for chunk in windows:
                if clip_counter >= samples_per_class:
                    break
                out_path = class_dir / f"real_{class_name.lower()}_{clip_counter:05d}.wav"
                sf.write(str(out_path), chunk, SR, subtype="FLOAT")
                records_by_class[class_name].append(
                    {
                        "filepath": out_path.as_posix(),
                        "label": class_idx,
                        "class_name": class_name,
                        "source": "real",
                        "snr_db": np.nan,
                    }
                )
                clip_counter += 1

    return records_by_class


def prepare_dataset(
    samples_per_class: int = 300,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    seed: int = 42,
    augment_missing: bool = True,
) -> Path:
    """Prepare the ZhylyPulse training manifest in real or physics-simulated mode.

    When ``data/raw/`` contains labeled ``.wav`` files, extracts 2.0-second clips
    and optionally tops up under-represented classes with simulated samples.
    When ``data/raw/`` is empty, generates the full balanced dataset via the
    physics-informed acoustic simulator.

    Args:
        samples_per_class: Target number of 2.0 s clips per acoustic class.
        raw_dir: Directory containing optional real WAV files.
        processed_dir: Output directory for sliced/simulated clips and ``manifest.csv``.
        seed: Random seed for deterministic generation.
        augment_missing: Whether to fill class deficits with simulated waveforms.

    Returns:
        Path to the generated ``manifest.csv`` file.
    """
    raw_path = raw_dir if raw_dir is not None else _resolve_config_path(("raw_data", "raw_dir", "raw"), "data/raw")
    proc_path = (
        processed_dir
        if processed_dir is not None
        else _resolve_config_path(("processed_data", "processed_dir", "processed"), "data/processed")
    )
    clips_dir = proc_path / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    records_by_class = _collect_real_dataset(
        raw_dir=raw_path,
        clips_dir=clips_dir,
        samples_per_class=samples_per_class,
        rng=rng,
    )

    total_real = sum(len(items) for items in records_by_class.values())
    if total_real > 0:
        LOGGER.info("Real dataset mode active: extracted %d clips from %s.", total_real, raw_path)
    else:
        LOGGER.info("No labeled WAV files found in %s; activating physics-informed simulator mode.", raw_path)

    all_records: list[dict[str, Any]] = []
    for class_idx, class_name in enumerate(CLASSES):
        existing = records_by_class[class_name]
        all_records.extend(existing)

        deficit = samples_per_class - len(existing)
        if deficit > 0 and (total_real == 0 or augment_missing):
            class_dir = clips_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for sim_idx in range(deficit):
                waveform, snr_db = synthesize_pipe_signal(
                    class_name=class_name,
                    rng=rng,
                    n_samples=N_SAMPLES,
                    sr=SR,
                    add_noise=True,
                    snr_range=(-2.0, 20.0),
                )
                out_path = class_dir / f"sim_{class_name.lower()}_{sim_idx:05d}.wav"
                sf.write(str(out_path), waveform, SR, subtype="FLOAT")
                all_records.append(
                    {
                        "filepath": out_path.as_posix(),
                        "label": class_idx,
                        "class_name": class_name,
                        "source": "simulated",
                        "snr_db": round(snr_db, 2),
                    }
                )

    manifest_df = pd.DataFrame(all_records)
    manifest_df = manifest_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    manifest_path = proc_path / "manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    LOGGER.info("Saved manifest with %d total samples to %s.", len(manifest_df), manifest_path)
    return manifest_path


def generate_demo_samples(
    demo_dir: Path | None = None,
    pipe_length_m: float = 100.0,
    seed: int = 101,
) -> Path:
    """Generate five two-sensor demo scenarios (one per class) with known TDOA.

    Creates ``<class>_sensor_a.wav`` and ``<class>_sensor_b.wav`` on a 100 m
    steel pipe using ``apply_fractional_delay`` for exact sub-sample propagation
    delays plus independent light urban background noise, along with
    ``data/demo_samples/metadata.json``.

    Args:
        demo_dir: Output directory (defaults to ``data/demo_samples/``).
        pipe_length_m: Distance between Sensor A (0 m) and Sensor B (L m).
        seed: Random seed for reproducible demo generation.

    Returns:
        Path to ``metadata.json``.
    """
    out_dir = (
        demo_dir
        if demo_dir is not None
        else _resolve_config_path(("demo_samples", "demo_dir", "demo"), "data/demo_samples")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    velocity_mps = _get_steel_velocity()
    max_prop_samples = int(np.ceil((pipe_length_m / velocity_mps) * SR))
    pad_samples = max_prop_samples + 512
    long_len = N_SAMPLES + pad_samples

    rng = np.random.default_rng(seed)
    metadata: dict[str, Any] = {
        "sr": SR,
        "duration_s": DURATION,
        "n_samples": N_SAMPLES,
        "pipe_material": "steel",
        "pipe_length_m": float(pipe_length_m),
        "velocity_mps": float(velocity_mps),
        "scenarios": [],
    }

    for class_idx, class_name in enumerate(CLASSES):
        spec = _DEMO_SCENARIOS[class_name]
        d_true_m: float | None = spec["d_true_m"]
        pressure_bar = float(spec["pressure_bar"])
        pipe_diameter_mm = float(spec["pipe_diameter_mm"])
        sensor_snr_db = float(spec["sensor_snr_db"])

        sensor_a_path = out_dir / f"{class_name}_sensor_a.wav"
        sensor_b_path = out_dir / f"{class_name}_sensor_b.wav"

        if d_true_m is None:
            # No localized leak source: independent ambient flow + light noise at each sensor
            sig_a, _ = synthesize_pipe_signal(
                class_name=class_name,
                rng=rng,
                n_samples=N_SAMPLES,
                sr=SR,
                pressure_bar=pressure_bar,
                pipe_diameter_mm=pipe_diameter_mm,
                add_noise=True,
                snr_range=(sensor_snr_db - 1.0, sensor_snr_db + 1.0),
            )
            sig_b, _ = synthesize_pipe_signal(
                class_name=class_name,
                rng=rng,
                n_samples=N_SAMPLES,
                sr=SR,
                pressure_bar=pressure_bar,
                pipe_diameter_mm=pipe_diameter_mm,
                add_noise=True,
                snr_range=(sensor_snr_db - 1.0, sensor_snr_db + 1.0),
            )
            expected_delay_s: float | None = None
        else:
            # Generate clean extended leak source, propagate to both sensors with exact TDOA
            source_long, _ = synthesize_pipe_signal(
                class_name=class_name,
                rng=rng,
                n_samples=long_len,
                sr=SR,
                pressure_bar=pressure_bar,
                pipe_diameter_mm=pipe_diameter_mm,
                add_noise=False,
            )

            dist_a = float(d_true_m)
            dist_b = float(pipe_length_m - d_true_m)
            delay_a_samples = (dist_a / velocity_mps) * SR
            delay_b_samples = (dist_b / velocity_mps) * SR

            # Distance-dependent exponential attenuation along steel pipe wall
            alpha = 0.0045
            atten_a = float(np.exp(-alpha * dist_a))
            atten_b = float(np.exp(-alpha * dist_b))

            delayed_a = apply_fractional_delay(source_long, delay_a_samples) * atten_a
            delayed_b = apply_fractional_delay(source_long, delay_b_samples) * atten_b

            # Crop steady-state interior window free of edge transients
            sig_a_clean = delayed_a[pad_samples : pad_samples + N_SAMPLES]
            sig_b_clean = delayed_b[pad_samples : pad_samples + N_SAMPLES]

            # Independent light background noise at Sensor A and Sensor B
            sig_a = add_urban_noise(sig_a_clean, snr_db=sensor_snr_db, rng=rng)
            sig_b = add_urban_noise(sig_b_clean, snr_db=sensor_snr_db, rng=rng)

            # Jointly normalize to avoid clipping while preserving relative attenuation
            joint_peak = float(max(np.max(np.abs(sig_a)), np.max(np.abs(sig_b))) + 1e-8)
            scale = 0.85 / joint_peak
            sig_a = np.clip(sig_a * scale, -0.98, 0.98).astype(np.float32)
            sig_b = np.clip(sig_b * scale, -0.98, 0.98).astype(np.float32)
            expected_delay_s = float((dist_a - dist_b) / velocity_mps)

        sf.write(str(sensor_a_path), sig_a, SR, subtype="FLOAT")
        sf.write(str(sensor_b_path), sig_b, SR, subtype="FLOAT")

        metadata["scenarios"].append(
            {
                "class_name": class_name,
                "label": class_idx,
                "sensor_a_file": sensor_a_path.name,
                "sensor_b_file": sensor_b_path.name,
                "sensor_a_path": sensor_a_path.as_posix(),
                "sensor_b_path": sensor_b_path.as_posix(),
                "d_true_m": d_true_m,
                "expected_delay_s": round(expected_delay_s, 6) if expected_delay_s is not None else None,
                "pipe_length_m": float(pipe_length_m),
                "velocity_mps": float(velocity_mps),
                "pressure_bar": pressure_bar,
                "pipe_diameter_mm": pipe_diameter_mm,
                "sensor_snr_db": sensor_snr_db,
            }
        )

    metadata_path = out_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    LOGGER.info("Generated %d two-sensor demo scenarios in %s.", len(CLASSES), out_dir)
    return metadata_path


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset preparation and demo generation."""
    parser = argparse.ArgumentParser(
        description="Prepare ZhylyPulse acoustic pipe leak dataset and two-sensor demo samples."
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=300,
        help="Target number of 2.0s samples per class (default: 300).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible data preparation (default: 42).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional override for raw WAV dataset directory (default: data/raw/).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Optional override for processed dataset output directory (default: data/processed/).",
    )
    parser.add_argument(
        "--demo-dir",
        type=Path,
        default=None,
        help="Optional override for two-sensor demo samples directory (default: data/demo_samples/).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = _parse_args()
    prepare_dataset(
        samples_per_class=args.samples_per_class,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        seed=args.seed,
    )
    generate_demo_samples(demo_dir=args.demo_dir, seed=args.seed + 59)