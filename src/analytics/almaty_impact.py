# FILE: src/analytics/almaty_impact.py
"""Almaty district heating pipeline corridors and Torricelli leak impact analytics."""

from __future__ import annotations

import math
from typing import TypedDict


class CorridorSegment(TypedDict):
    """Typed specification of a monitored Almaty pipeline corridor."""

    id: str
    street: str
    district: str
    sensor_a: tuple[float, float]
    sensor_b: tuple[float, float]
    pipe_material: str
    length_m: float
    pressure_bar: float
    default_class: str
    estimated_leak_distance_m: float | None


class LeakImpactResult(TypedDict):
    """Typed financial and hydraulic impact estimate for a detected pipe leak."""

    flow_l_min: float
    loss_m3_day: float
    cost_kzt_day: float
    excavation_saved_kzt: float
    severity: str


# Hydraulic and economic constants calibrated for Almaty district heating networks
DISCHARGE_COEFF: float = 0.62
HOT_WATER_DENSITY_KG_M3: float = 975.0
BAR_TO_PASCAL: float = 100_000.0
ALMATY_THERMAL_WATER_COST_KZT_M3: float = 1_850.0
TARGETED_EXCAVATION_M2: float = 2.0
BLIND_EXCAVATION_M2: float = 30.0
EXCAVATION_SAVED_KZT_PER_EVENT: float = 450_000.0

# Effective defect orifice area (mm^2) per acoustic leak class
EFFECTIVE_CRACK_AREA_MM2: dict[str, float] = {
    "No_Leak": 0.0,
    "Gasket_Leak": 10.0,
    "Orifice_Leak": 18.0,
    "Circumferential_Crack": 28.0,
    "Longitudinal_Crack": 42.0,
}

ALMATY_CORRIDORS: list[CorridorSegment] = [
    {
        "id": "ALM-ABAY-01",
        "street": "пр. Абая (уч. Байтурсынова — Сейфуллина)",
        "district": "Алмалинский район",
        "sensor_a": (43.2404, 76.9242),
        "sensor_b": (43.2407, 76.9267),
        "pipe_material": "Steel",
        "length_m": 205.0,
        "pressure_bar": 6.8,
        "default_class": "Longitudinal_Crack",
        "estimated_leak_distance_m": 78.4,
    },
    {
        "id": "ALM-TOLEBI-02",
        "street": "ул. Толе би (уч. Наурызбай батыра — Желтоксан)",
        "district": "Алмалинский район",
        "sensor_a": (43.2554, 76.9355),
        "sensor_b": (43.2556, 76.9377),
        "pipe_material": "Steel",
        "length_m": 180.0,
        "pressure_bar": 6.2,
        "default_class": "Circumferential_Crack",
        "estimated_leak_distance_m": 112.0,
    },
    {
        "id": "ALM-DOSTYK-03",
        "street": "пр. Достык (уч. Курмангазы — Сатпаева)",
        "district": "Медеуский район",
        "sensor_a": (43.2364, 76.9562),
        "sensor_b": (43.2381, 76.9565),
        "pipe_material": "Cast Iron",
        "length_m": 190.0,
        "pressure_bar": 7.4,
        "default_class": "No_Leak",
        "estimated_leak_distance_m": None,
    },
    {
        "id": "ALM-SAINA-04",
        "street": "ул. Саина (уч. Шаляпина — Жандосова)",
        "district": "Ауэзовский район",
        "sensor_a": (43.2268, 76.8494),
        "sensor_b": (43.2288, 76.8496),
        "pipe_material": "Steel",
        "length_m": 220.0,
        "pressure_bar": 5.8,
        "default_class": "Orifice_Leak",
        "estimated_leak_distance_m": 64.5,
    },
    {
        "id": "ALM-ORBITA-05",
        "street": "мкр. Орбита-2 (магистральный ввод ул. Мустафина)",
        "district": "Бостандыкский район",
        "sensor_a": (43.2026, 76.8856),
        "sensor_b": (43.2039, 76.8870),
        "pipe_material": "Cast Iron",
        "length_m": 175.0,
        "pressure_bar": 5.5,
        "default_class": "Gasket_Leak",
        "estimated_leak_distance_m": 131.2,
    },
    {
        "id": "ALM-SHUGYLA-06",
        "street": "мкр. Шугыла (распределительная ветка ул. Жунисова)",
        "district": "Наурызбайский район",
        "sensor_a": (43.2064, 76.8142),
        "sensor_b": (43.2076, 76.8155),
        "pipe_material": "HDPE",
        "length_m": 160.0,
        "pressure_bar": 4.6,
        "default_class": "No_Leak",
        "estimated_leak_distance_m": None,
    },
]


def _classify_severity(leak_class: str, flow_l_min: float) -> str:
    """Map leak class and volumetric discharge rate to a Russian SCADA severity tier.

    Args:
        leak_class: Predicted acoustic defect class name.
        flow_l_min: Estimated discharge rate in liters per minute.

    Returns:
        Severity string: one of ``Норма``, ``Средний``, ``Высокий``, or ``Критический``.
    """
    if leak_class == "No_Leak" or flow_l_min <= 0.0:
        return "Норма"
    if flow_l_min < 20.0:
        return "Средний"
    if flow_l_min < 40.0:
        return "Высокий"
    return "Критический"


def estimate_leak_impact(
    leak_class: str,
    pressure_bar: float = 6.0,
    days: int = 1,
) -> LeakImpactResult:
    """Estimate hydraulic discharge and economic losses using Torricelli orifice physics.

    Applies the orifice flow equation :math:`Q = C_d A \\sqrt{2 \\Delta P / \\rho}` where
    discharge scales with :math:`\\sqrt{\\text{pressure\\_bar}}`. Daily thermal water and
    heat-energy losses are valued at 1,850 KZT/m^3, and early acoustic localization
    avoids blind 30 m^2 asphalt trenching in favor of targeted 2 m^2 repair (~450,000 KZT).

    Args:
        leak_class: Leak category from ``CLASSES`` (e.g. ``"Orifice_Leak"``).
        pressure_bar: Operating internal gauge pressure in bar (non-negative).
        days: Exposure duration in days used to validate horizon scaling (minimum 1).

    Returns:
        Dictionary with keys ``flow_l_min``, ``loss_m3_day``, ``cost_kzt_day``,
        ``excavation_saved_kzt``, and ``severity``.
    """
    clamped_pressure: float = max(float(pressure_bar), 0.0)
    horizon_days: int = max(int(days), 1)
    area_mm2: float = EFFECTIVE_CRACK_AREA_MM2.get(leak_class, 0.0)

    if leak_class == "No_Leak" or area_mm2 <= 0.0 or clamped_pressure <= 0.0:
        return {
            "flow_l_min": 0.0,
            "loss_m3_day": 0.0,
            "cost_kzt_day": 0.0,
            "excavation_saved_kzt": 0.0,
            "severity": "Норма",
        }

    area_m2: float = area_mm2 * 1e-6
    delta_p_pa: float = clamped_pressure * BAR_TO_PASCAL
    jet_velocity_mps: float = math.sqrt((2.0 * delta_p_pa) / HOT_WATER_DENSITY_KG_M3)
    flow_m3_s: float = DISCHARGE_COEFF * area_m2 * jet_velocity_mps

    flow_l_min: float = flow_m3_s * 1_000.0 * 60.0
    loss_m3_day: float = flow_m3_s * 86_400.0
    cost_kzt_day: float = loss_m3_day * ALMATY_THERMAL_WATER_COST_KZT_M3
    excavation_saved_kzt: float = EXCAVATION_SAVED_KZT_PER_EVENT * (
        1.0 if horizon_days >= 1 else 0.0
    )
    severity: str = _classify_severity(leak_class, flow_l_min)

    return {
        "flow_l_min": round(flow_l_min, 2),
        "loss_m3_day": round(loss_m3_day, 2),
        "cost_kzt_day": round(cost_kzt_day, 0),
        "excavation_saved_kzt": round(excavation_saved_kzt, 0),
        "severity": severity,
    }


def summarize_network_impact(
    corridors: list[CorridorSegment] | None = None,
) -> dict[str, float | int]:
    """Aggregate network-wide monitoring and economic KPIs across Almaty corridors.

    Args:
        corridors: Optional list of corridor segments. Defaults to ``ALMATY_CORRIDORS``.

    Returns:
        Summary dictionary with ``total_km``, ``total_segments``, ``anomaly_count``,
        ``daily_loss_m3``, ``daily_cost_kzt``, and ``total_excavation_saved_kzt``.
    """
    segments = corridors if corridors is not None else ALMATY_CORRIDORS
    total_m: float = 0.0
    anomaly_count: int = 0
    daily_loss_m3: float = 0.0
    daily_cost_kzt: float = 0.0
    total_excavation_saved_kzt: float = 0.0

    for seg in segments:
        total_m += float(seg["length_m"])
        impact = estimate_leak_impact(
            leak_class=seg["default_class"],
            pressure_bar=float(seg["pressure_bar"]),
            days=1,
        )
        if seg["default_class"] != "No_Leak":
            anomaly_count += 1
        daily_loss_m3 += float(impact["loss_m3_day"])
        daily_cost_kzt += float(impact["cost_kzt_day"])
        total_excavation_saved_kzt += float(impact["excavation_saved_kzt"])

    return {
        "total_km": round(total_m / 1_000.0, 3),
        "total_segments": len(segments),
        "anomaly_count": anomaly_count,
        "daily_loss_m3": round(daily_loss_m3, 2),
        "daily_cost_kzt": round(daily_cost_kzt, 0),
        "total_excavation_saved_kzt": round(total_excavation_saved_kzt, 0),
    }