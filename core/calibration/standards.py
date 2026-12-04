"""
core.calibration.standards
===========================

Criterios normativos (API 670 5.ª ed.) y valores nominales por fabricante para
los tres tipos de sensor: proximidad, acelerómetro y velomitor.

Diseño: los CRITERIOS DE ACEPTACIÓN provienen de API 670 (columna vertebral,
no se tocan sin re-validar la norma). Los VALORES NOMINALES por fabricante
(sensibilidad, unidades típicas, grilla de puntos sugerida) son *defaults*
editables — el técnico siempre puede ajustar según la hoja de datos del modelo
exacto. Nunca se afirma un número de fabricante como inamovible.

Fuente normativa: API STANDARD 670, 5th ed., Tabla 1 y Figura 4.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

# Criterios API 670 (banco, rango de prueba 0–45 °C). Re-exportados del motor
# para tener un único punto de verdad.
from core.calibration.engine import (
    API670_PROX_NOMINAL_MV_PER_MIL, API670_PROX_NOMINAL_MV_PER_UM,
    API670_PROX_ISF_TOL_PCT, API670_PROX_DSL_TOL_MIL, API670_PROX_DSL_TOL_UM,
    API670_PROX_MIN_RANGE_MIL, API670_PROX_MIN_RANGE_UM,
)

# API 670 — acelerómetro
API670_ACCEL_NOMINAL_MV_PER_G = 100.0     # sensibilidad eje principal
API670_ACCEL_SENS_TOL_PCT = 5.0           # ±5 % (banco); ±20 % (operación)
API670_ACCEL_AMPL_LIN_TOL_PCT = 1.0       # 1 % de 0.1 g a 50 g pico
API670_ACCEL_AMPL_RANGE_G = (0.1, 50.0)
API670_ACCEL_FREQ_TOL_DB = 3.0            # ±3 dB
API670_ACCEL_FREQ_BAND_HZ = (10.0, 10000.0)
API670_ACCEL_FREQ_REF_HZ = 100.0

SENSOR_TYPES = ["proximity", "accelerometer", "velomitor", "transmitter"]
SENSOR_TYPE_LABELS = {
    "proximity": "Lazo de proximidad (eddy current)",
    "accelerometer": "Acelerómetro",
    "velomitor": "Velomitor (velocidad sísmica)",
    "transmitter": "Transmisor de vibración 4-20 mA",
}

# Transmisor 4-20 mA — criterios del fabricante (Metrix M9344) re-exportados.
from core.calibration.engine import (  # noqa: E402
    TX_ZERO_MA, TX_SPAN_MA, TX_ZERO_TOL_MA, TX_POINT_TOL_MA, TX_LIN_REF_PCT,
    transmitter_ideal_ma,
)

_G_IN_S2 = 386.0886          # 1 g en in/s²
_G_MM_S2 = 9806.65           # 1 g en mm/s²


def transmitter_test_plan(full_scale: float = 1.0, level_unit: str = "in/s pk",
                          *, amp_freq_hz: float = 100.0,
                          max_accel_g: float = 2.0,
                          freq_points: Optional[List[float]] = None,
                          freq_level_frac: float = 0.5) -> Dict[str, Any]:
    """Plan de toma de datos en shaker para un transmisor 4-20 mA de velocidad.

    Linealidad: 0, 10, 25, 50, 75, 100 % FS a `amp_freq_hz` (100 Hz).
    Frecuencia: nivel constante `freq_level_frac`·FS, REDUCIDO donde la
    aceleración pico (a = 2π·f·v) supere `max_accel_g` — límite del shaker con
    la masa del transmisor (9110D: 2.5 g pk con 500 g de carga a 50 Hz; se
    deja margen en 2.0 g). Devuelve corriente esperada por punto.
    """
    fs = float(full_scale)
    metric = "mm" in str(level_unit).lower()
    g = _G_MM_S2 if metric else _G_IN_S2
    amp = []
    for pct in (0, 10, 25, 50, 75, 100):
        v = fs * pct / 100.0
        a_g = 2 * math.pi * amp_freq_hz * v / g
        amp.append({"pct_fs": pct, "level": round(v, 4), "freq_hz": amp_freq_hz,
                    "accel_g": round(a_g, 3),
                    "expected_ma": round(transmitter_ideal_ma(v, fs), 3),
                    "tol_ma": TX_ZERO_TOL_MA if pct == 0 else TX_POINT_TOL_MA,
                    "over_limit": bool(a_g > max_accel_g)})
    pts = freq_points or [10, 20, 50, 100, 200, 500, 1000, 1500]
    freq = []
    for f in pts:
        v = fs * freq_level_frac
        vmax = max_accel_g * g / (2 * math.pi * float(f))
        reduced = v > vmax
        if reduced:
            v = vmax
        # redondeo hacia abajo a 2 cifras significativas (valor fácil de fijar)
        if v > 0:
            mag = 10 ** math.floor(math.log10(v))
            v = math.floor(v / mag * 10) / 10 * mag
        freq.append({"freq_hz": float(f), "level": round(v, 4),
                     "accel_g": round(2 * math.pi * f * v / g, 3),
                     "expected_ma": round(transmitter_ideal_ma(v, fs), 3),
                     "reduced": bool(reduced)})
    return {"full_scale": fs, "level_unit": level_unit, "amplitude": amp,
            "frequency": freq, "max_accel_g": float(max_accel_g)}

MANUFACTURERS = [
    "Bently Nevada", "Emerson", "SKF", "Metrix", "PCB Piezotronics",
    "Wilcoxon", "Otro / genérico",
]


def prox_default_grid(x_unit: str = "mil") -> List[float]:
    """Grilla sugerida de gap para la curva de proximidad (10 mil / 250 µm
    de incremento, típico API 670). 10..90 mil ó 250..2250 µm."""
    if str(x_unit).lower() in ("um", "µm"):
        return [250.0 * i for i in range(1, 10)]      # 250..2250 µm
    return [10.0 * i for i in range(1, 10)]           # 10..90 mil


def accel_default_levels() -> List[float]:
    """Niveles de excitación sugeridos para linealidad de amplitud (g pk)."""
    return [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]


def freq_default_points() -> List[float]:
    """Frecuencias sugeridas para respuesta en frecuencia (Hz)."""
    return [10, 30, 50, 100, 200, 500, 1000, 2000, 5000, 8000, 10000]


def get_default_spec(sensor_type: str, manufacturer: str = "Bently Nevada",
                     x_unit: str = "mil") -> Dict[str, Any]:
    """Devuelve el spec por defecto (nominal + tolerancias + unidades + grilla)
    para un tipo de sensor y fabricante. Todo es editable en la UI.

    proximity → nominal 200 mV/mil (7.874 mV/µm), ISF ±5 %, DSL ±1 mil,
                rango ≥ 80 mil. AISI 4140 como blanco de referencia.
    accelerometer → 100 mV/g ± 5 %, linealidad amplitud 1 % (0.1–50 g),
                respuesta ±3 dB (10 Hz–10 kHz).
    velomitor → sensibilidad dependiente del modelo (default ≈ 3.94 mV/(mm/s),
                equiv. 100 mV/(in/s) tipo Bently Velomitor); linealidad y
                respuesta con el mismo esquema, banda editable.
    """
    st = str(sensor_type).lower()
    unit = "um" if str(x_unit).lower() in ("um", "µm") else "mil"

    if st == "proximity":
        return {
            "sensor_type": "proximity",
            "manufacturer": manufacturer,
            "x_unit": unit,
            "y_unit": "V",
            "nominal_mv_per_x": (API670_PROX_NOMINAL_MV_PER_UM if unit == "um"
                                 else API670_PROX_NOMINAL_MV_PER_MIL),
            "nominal_label": ("7.874 mV/µm" if unit == "um" else "200 mV/mil"),
            "isf_tol_pct": API670_PROX_ISF_TOL_PCT,
            "dsl_tol_x": (API670_PROX_DSL_TOL_UM if unit == "um"
                          else API670_PROX_DSL_TOL_MIL),
            "dsl_tol_label": ("±25.4 µm" if unit == "um" else "±1 mil"),
            "min_range_x": (API670_PROX_MIN_RANGE_UM if unit == "um"
                            else API670_PROX_MIN_RANGE_MIL),
            "min_range_label": ("2 mm" if unit == "um" else "80 mil"),
            "grid": prox_default_grid(unit),
            "target_material": "AISI 4140 (blanco de referencia API 670)",
            "norm": "API 670 5th ed. · Tabla 1 / Fig. 4",
        }

    if st == "accelerometer":
        return {
            "sensor_type": "accelerometer",
            "manufacturer": manufacturer,
            "nominal_sensitivity": API670_ACCEL_NOMINAL_MV_PER_G,
            "sensitivity_unit": "mV/g",
            "sens_tol_pct": API670_ACCEL_SENS_TOL_PCT,
            "ampl_tol_pct": API670_ACCEL_AMPL_LIN_TOL_PCT,
            "ampl_range_g": API670_ACCEL_AMPL_RANGE_G,
            "levels": accel_default_levels(),
            "level_unit": "g pk",
            "output_unit": "mV",
            "freq_tol_db": API670_ACCEL_FREQ_TOL_DB,
            "freq_band_hz": API670_ACCEL_FREQ_BAND_HZ,
            "freq_ref_hz": API670_ACCEL_FREQ_REF_HZ,
            "freq_points": freq_default_points(),
            "norm": "API 670 5th ed. · Tabla 1",
        }

    if st == "transmitter":
        return {
            "sensor_type": "transmitter",
            "manufacturer": manufacturer,
            "full_scale": 1.0,
            "level_unit": "in/s pk",
            "output_unit": "mA",
            "zero_ma": TX_ZERO_MA, "span_ma": TX_SPAN_MA,
            "zero_tol_ma": TX_ZERO_TOL_MA, "point_tol_ma": TX_POINT_TOL_MA,
            "lin_ref_pct": TX_LIN_REF_PCT,
            "indicator_tol_pct_fs": 2.0,
            "amp_freq_hz": 100.0,
            "levels": [0.0, 0.1, 0.25, 0.5, 0.75, 1.0],
            "freq_tol_db": 3.0,
            "freq_band_hz": (2.0, 1500.0),
            "freq_ref_hz": 100.0,
            "freq_points": [10, 20, 50, 100, 200, 500, 1000, 1500],
            "norm": ("Manual del fabricante (cero 4 mA ±0.1 · FS 20 mA ±0.4) + "
                     "API 670 5.ª ed. como marco de método"),
        }

    # velomitor
    return {
        "sensor_type": "velomitor",
        "manufacturer": manufacturer,
        # Sensibilidad dependiente del modelo — default tipo Bently Velomitor.
        "nominal_sensitivity": 3.94,
        "sensitivity_unit": "mV/(mm/s)",
        "nominal_note": "≈ 100 mV/(in/s) · verificar hoja de datos del modelo",
        "sens_tol_pct": 5.0,
        "ampl_tol_pct": 1.0,
        "levels": [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0],
        "level_unit": "mm/s pk",
        "output_unit": "mV",
        "freq_tol_db": 3.0,
        # Velomitores típicos: banda útil más angosta que un acelerómetro.
        "freq_band_hz": (10.0, 1000.0),
        "freq_ref_hz": 100.0,
        "freq_points": [4.5, 10, 20, 50, 100, 200, 500, 1000, 2000],
        "norm": "API 670 (marco) + manual del fabricante",
    }


__all__ = [
    "transmitter_test_plan",
    "SENSOR_TYPES", "SENSOR_TYPE_LABELS", "MANUFACTURERS",
    "get_default_spec", "prox_default_grid", "accel_default_levels",
    "freq_default_points",
    "API670_ACCEL_NOMINAL_MV_PER_G", "API670_ACCEL_SENS_TOL_PCT",
    "API670_ACCEL_AMPL_LIN_TOL_PCT", "API670_ACCEL_AMPL_RANGE_G",
    "API670_ACCEL_FREQ_TOL_DB", "API670_ACCEL_FREQ_BAND_HZ",
    "API670_ACCEL_FREQ_REF_HZ",
]
