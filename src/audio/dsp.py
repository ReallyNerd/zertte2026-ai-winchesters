# FILE: src/audio/dsp.py
"""Digital signal processing, urban noise synthesis, and log-Mel extraction."""

from __future__ import annotations

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

from src.config import (
    HIGHCUT,
    HOP_LENGTH,
    LOWCUT,
    MEL_FRAMES,
    N_FFT,
    N_MELS,
    N_SAMPLES,
    SR,
)


def bandpass_filter(
    y: np.ndarray,
    sr: int = SR,
    lowcut: float = LOWCUT,
    highcut: float = HIGHCUT,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter to a 1D audio signal.

    Args:
        y: Input 1D audio waveform.
        sr: Sampling rate in Hz.
        lowcut: Lower cutoff frequency in Hz.
        highcut: Upper cutoff frequency in Hz.
        order: Butterworth filter order.

    Returns:
        Zero-phase bandpass-filtered float32 waveform of the same length as ``y``.
    """
    signal = np.asarray(y, dtype=np.float64).reshape(-1)
    if signal.size == 0:
        return np.empty(0, dtype=np.float32)

    nyquist = 0.5 * float(sr)
    if not (0.0 < lowcut < highcut < nyquist):
        raise ValueError(
            f"Invalid bandpass bounds ({lowcut}, {highcut}) for sr={sr} (Nyquist={nyquist})."
        )

    sos = butter(
        N=order,
        Wn=[lowcut / nyquist, highcut / nyquist],
        btype="bandpass",
        output="sos",
    )
    min_padlen = 3 * (2 * sos.shape[0] + 1)
    if signal.size <= min_padlen:
        return signal.astype(np.float32)

    filtered = sosfiltfilt(sos, signal)
    return np.ascontiguousarray(filtered, dtype=np.float32)


def generate_urban_noise(
    n_samples: int,
    sr: int = SR,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize realistic Almaty urban road traffic background noise.

    Combines 1/f pink ambient noise, 60-250 Hz engine rumble with low-frequency
    amplitude modulation, and occasional damped impulsive road events.

    Args:
        n_samples: Number of samples to generate.
        sr: Sampling rate in Hz.
        rng: Optional NumPy random generator for reproducibility.

    Returns:
        Unit-RMS float32 noise array of shape ``(n_samples,)``.
    """
    if n_samples <= 0:
        return np.empty(0, dtype=np.float32)

    generator = rng if rng is not None else np.random.default_rng()

    # 1. Pink (1/f) ambient urban spectrum
    white = generator.standard_normal(n_samples)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(sr))
    spectrum = np.fft.rfft(white)
    pink_weights = np.zeros_like(freqs, dtype=np.float64)
    nonzero = freqs > 0.0
    pink_weights[nonzero] = 1.0 / np.sqrt(freqs[nonzero])
    pink = np.fft.irfft(spectrum * pink_weights, n=n_samples)
    pink /= float(np.sqrt(np.mean(pink**2))) + 1e-12

    # 2. Low-frequency engine rumble (60-250 Hz) with slow traffic modulation
    rumble_raw = generator.standard_normal(n_samples)
    rumble_high = min(250.0, 0.45 * float(sr))
    rumble_low = min(60.0, 0.5 * rumble_high)
    rumble = bandpass_filter(
        rumble_raw,
        sr=sr,
        lowcut=rumble_low,
        highcut=rumble_high,
        order=4,
    ).astype(np.float64)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    mod_freq = float(generator.uniform(1.5, 5.0))
    mod_phase = float(generator.uniform(0.0, 2.0 * np.pi))
    engine_carrier_freq = float(generator.uniform(75.0, 140.0))
    engine_tone = 0.25 * np.sin(2.0 * np.pi * engine_carrier_freq * t + mod_phase)
    envelope = 0.75 + 0.25 * np.sin(2.0 * np.pi * mod_freq * t + mod_phase)
    rumble = (rumble + engine_tone) * envelope
    rumble /= float(np.sqrt(np.mean(rumble**2))) + 1e-12

    # 3. Occasional road impulses (manhole clanks, tire slaps, suspension bumps)
    impulses = np.zeros(n_samples, dtype=np.float64)
    duration_s = float(n_samples) / float(sr)
    n_impulses = int(generator.poisson(max(0.5, 0.75 * duration_s)))
    for _ in range(n_impulses):
        start_idx = int(generator.integers(0, n_samples))
        decay_samples = max(8, int(generator.uniform(0.015, 0.06) * sr))
        end_idx = min(n_samples, start_idx + decay_samples)
        seg_len = end_idx - start_idx
        tau = float(generator.uniform(0.004, 0.018)) * float(sr)
        local_t = np.arange(seg_len, dtype=np.float64)
        burst = generator.standard_normal(seg_len) * np.exp(-local_t / max(tau, 1.0))
        amp = float(generator.uniform(1.5, 4.0))
        impulses[start_idx:end_idx] += amp * burst

    combined = 0.55 * pink + 0.45 * rumble + 0.35 * impulses
    rms = float(np.sqrt(np.mean(combined**2)))
    if rms > 1e-12:
        combined /= rms

    return np.ascontiguousarray(combined, dtype=np.float32)


def add_urban_noise(
    y: np.ndarray,
    snr_db: float,
    rng: np.random.Generator | None = None,
    noise: np.ndarray | None = None,
) -> np.ndarray:
    """Mix urban noise into a clean signal at an exact RMS signal-to-noise ratio.

    Args:
        y: Clean 1D input waveform.
        snr_db: Target SNR in decibels. Values >= 50 return an unmodified copy.
        rng: Optional NumPy random generator for reproducibility.
        noise: Optional pre-generated noise array. If None, synthetic urban noise is used.

    Returns:
        Noisy float32 waveform of the same shape as ``y``.
    """
    signal = np.asarray(y, dtype=np.float32).reshape(-1)
    if snr_db >= 50.0 or signal.size == 0:
        return signal.copy()

    generator = rng if rng is not None else np.random.default_rng()
    n_samples = signal.shape[0]

    if noise is None:
        noise_arr = generate_urban_noise(n_samples=n_samples, sr=SR, rng=generator)
    else:
        raw_noise = np.asarray(noise, dtype=np.float32).reshape(-1)
        if raw_noise.size == 0:
            return signal.copy()
        if raw_noise.size < n_samples:
            reps = int(np.ceil(n_samples / raw_noise.size))
            noise_arr = np.tile(raw_noise, reps)[:n_samples]
        elif raw_noise.size > n_samples:
            max_offset = raw_noise.size - n_samples
            offset = int(generator.integers(0, max_offset + 1))
            noise_arr = raw_noise[offset : offset + n_samples]
        else:
            noise_arr = raw_noise

    sig_rms = float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))
    noise_rms = float(np.sqrt(np.mean(noise_arr.astype(np.float64) ** 2)))
    if sig_rms < 1e-12 or noise_rms < 1e-12:
        return signal.copy()

    target_noise_rms = sig_rms / (10.0 ** (float(snr_db) / 20.0))
    scale = target_noise_rms / noise_rms
    mixed = signal.astype(np.float64) + noise_arr.astype(np.float64) * scale
    return np.ascontiguousarray(mixed, dtype=np.float32)


def audio_to_logmel(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Convert raw audio into a normalized log-Mel spectrogram of shape (64, 126).

    Applies mono conversion, resampling (if needed), pad/trim to ``N_SAMPLES``,
    zero-phase bandpass filtering, Mel spectrogram extraction, dB scaling, and
    per-sample z-score standardization.

    Args:
        y: Input audio waveform (1D mono or 2D multi-channel).
        sr: Sampling rate of ``y`` in Hz.

    Returns:
        Standardized float32 log-Mel spectrogram with exact shape ``(64, 126)``.
    """
    signal = np.asarray(y, dtype=np.float32)
    if signal.ndim > 1:
        axis_to_avg = 0 if signal.shape[0] <= signal.shape[-1] else -1
        signal = np.mean(signal, axis=axis_to_avg, dtype=np.float32)
    signal = signal.reshape(-1)

    if sr != SR:
        signal = librosa.resample(signal, orig_sr=sr, target_sr=SR).astype(np.float32)
    effective_sr = SR

    if signal.shape[0] < N_SAMPLES:
        pad_width = N_SAMPLES - signal.shape[0]
        signal = np.pad(signal, (0, pad_width), mode="constant", constant_values=0.0)
    elif signal.shape[0] > N_SAMPLES:
        signal = signal[:N_SAMPLES]

    filtered = bandpass_filter(
        signal,
        sr=effective_sr,
        lowcut=LOWCUT,
        highcut=HIGHCUT,
        order=4,
    )

    mel_power = librosa.feature.melspectrogram(
        y=filtered,
        sr=effective_sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=LOWCUT,
        fmax=HIGHCUT,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel_power, ref=np.max)

    mean = float(np.mean(log_mel))
    std = float(np.std(log_mel))
    normalized = (log_mel - mean) / (std + 1e-6)

    if normalized.shape[1] < MEL_FRAMES:
        pad_frames = MEL_FRAMES - normalized.shape[1]
        normalized = np.pad(normalized, ((0, 0), (0, pad_frames)), mode="edge")
    elif normalized.shape[1] > MEL_FRAMES:
        normalized = normalized[:, :MEL_FRAMES]

    if normalized.shape != (N_MELS, MEL_FRAMES):
        raise RuntimeError(
            f"Expected log-Mel shape ({N_MELS}, {MEL_FRAMES}), got {normalized.shape}."
        )

    return np.ascontiguousarray(normalized, dtype=np.float32)