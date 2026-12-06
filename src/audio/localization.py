import numpy as np
from src.config import SR
from src.audio.dsp import bandpass_filter


def apply_fractional_delay(sig: np.ndarray, delay_s: float, sr: int = SR) -> np.ndarray:
    n = len(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    phase_shift = np.exp(-2j * np.pi * freqs * delay_s)
    return np.fft.irfft(np.fft.rfft(sig) * phase_shift, n=n).astype(sig.dtype)


def gcc_phat_localize(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    sr: int = SR,
    length_m: float = 100.0,
    velocity_mps: float = 1250.0,
) -> dict:
    a = bandpass_filter(sig_a, sr=sr)
    b = bandpass_filter(sig_b, sr=sr)
    n = len(a) + len(b)
    nfft = 1 << (n - 1).bit_length()

    SIG_A = np.fft.rfft(a, n=nfft)
    SIG_B = np.fft.rfft(b, n=nfft)
    R = SIG_B * np.conj(SIG_A)
    R /= np.abs(R) + 1e-10
    cc = np.fft.irfft(R, n=nfft)

    max_shift = nfft // 2
    cc = np.concatenate((cc[-max_shift:], cc[:max_shift]))
    lags = np.arange(-max_shift, max_shift) / float(sr)

    max_tau = length_m / velocity_mps
    valid_mask = np.abs(lags) <= max_tau
    valid_indices = np.where(valid_mask)[0]
    valid_cc = cc[valid_indices]

    rel_idx = int(np.argmax(valid_cc))
    peak_idx = int(valid_indices[rel_idx])

    if 0 < peak_idx < len(cc) - 1:
        y0, y1, y2 = cc[peak_idx - 1], cc[peak_idx], cc[peak_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
    else:
        delta = 0.0

    delay_s = float(lags[peak_idx] + delta / float(sr))
    distance_m = float(np.clip((length_m - velocity_mps * delay_s) / 2.0, 0.0, length_m))

    sidelobe = valid_cc.copy()
    lo = max(0, rel_idx - 5)
    hi = min(len(sidelobe), rel_idx + 6)
    sidelobe[lo:hi] = 0.0
    std_side = float(np.std(sidelobe)) + 1e-10
    psr = float((valid_cc[rel_idx] - np.mean(sidelobe)) / std_side)
    confidence = float(np.clip((psr - 3.0) / 12.0, 0.0, 1.0))

    step = max(1, len(valid_cc) // 400)
    if step > 1:
        idx = np.arange(0, len(valid_cc), step)
        peak_window = np.arange(max(0, rel_idx - 3), min(len(valid_cc), rel_idx + 4))
        idx = np.unique(np.concatenate([idx, peak_window]))
    else:
        idx = np.arange(len(valid_cc))
    return {
        "distance_m": distance_m,
        "delay_s": delay_s,
        "psr": psr,
        "confidence": confidence,
        "cc_curve": valid_cc[idx].astype(np.float32),
        "lags_s": lags[valid_indices][idx].astype(np.float32),
    }
