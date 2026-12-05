# FILE: src/config.py
"""Project-wide configuration constants and paths for ZhylyPulse."""

from __future__ import annotations

from pathlib import Path

SR: int = 16000
DURATION: float = 2.0
N_SAMPLES: int = 32000

LOWCUT: float = 50.0
HIGHCUT: float = 4000.0
BANDPASS: tuple[float, float] = (LOWCUT, HIGHCUT)

N_MELS: int = 64
N_FFT: int = 1024
HOP_LENGTH: int = 256
MEL_FRAMES: int = 126

CLASSES: list[str] = [
    "No_Leak",
    "Circumferential_Crack",
    "Longitudinal_Crack",
    "Gasket_Leak",
    "Orifice_Leak",
]

CLASS_RU: dict[str, str] = {
    "No_Leak": "Норма",
    "Circumferential_Crack": "Кольцевая трещина",
    "Longitudinal_Crack": "Продольная трещина",
    "Gasket_Leak": "Износ прокладки",
    "Orifice_Leak": "Свищ",
}

PIPE_VELOCITIES: dict[str, float] = {
    "Сталь (теплосеть Алматы)": 1250.0,
    "Чугун (водопровод)": 1100.0,
    "ПНД / ПВХ": 480.0,
}

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

PATHS: dict[str, Path] = {
    "root": PROJECT_ROOT,
    "models_dir": PROJECT_ROOT / "models",
    "best_model": PROJECT_ROOT / "models" / "zhylypulse_best.pt",
    "artifacts_dir": PROJECT_ROOT / "artifacts",
    "metrics": PROJECT_ROOT / "artifacts" / "metrics.json",
    "data_dir": PROJECT_ROOT / "data",
    "demo_samples": PROJECT_ROOT / "data" / "demo_samples",
    "raw_data": PROJECT_ROOT / "data" / "raw",
}