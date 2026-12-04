"""
core.calibration.engine
========================

Motor de cálculo de calibración / curvas de linealidad de sensores de
vibración. Matemática PURA (solo numpy) — sin Streamlit, sin I/O, sin estado
global. Testeable y reutilizable.

Cubre los tres ensayos de API 670 (5.ª ed.) + manuales de fabricante:

  1. Linealidad estática de PROXIMIDAD (gap → voltaje):
     - Best-fit (mínimos cuadrados) → sensibilidad promedio (ASF).
     - Incremental Scale Factor (ISF): sensibilidad de cada tramo vs nominal
       7.87 mV/µm (200 mV/mil). API 670 exige ISF dentro de ±5 %.
     - Deviation from Straight Line (DSL): error de gap (mil/µm) respecto a la
       recta best-fit a pendiente nominal. API 670 exige DSL dentro de ±1 mil
       (±25.4 µm) en banco.
     - Linealidad % (estilo fabricante/Bently): |V − V_bestfit| / V_bestfit.
     - Rango lineal mínimo: 2 mm (80 mil).

  2. Linealidad de AMPLITUD (acelerómetro / velomitor, shaker):
     nivel de excitación → salida. Best-fit, sensibilidad, desviación %FS.
     API 670 (acelerómetro): 1 % de 0.1 g a 50 g pico.

  3. Respuesta en FRECUENCIA (acelerómetro / velomitor):
     frecuencia → sensibilidad. Desviación en dB respecto a la referencia.
     API 670 (acelerómetro): ±3 dB de 10 Hz a 10 kHz.

Convención de unidades: el motor trabaja en las unidades nativas de los datos
(x = gap en mil ó µm; y = salida en V). El scale factor nominal se pasa en
**mV por unidad-x** (mV/mil ó mV/µm) para comparar directo contra API 670.

Referencia normativa: API STANDARD 670, 5th ed., Tabla 1 (Machinery Protection
System Accuracy Requirements) y Figura 4 (curvas ISF/DSL del sistema de
proximidad). **No modificar los criterios sin re-validar contra la norma.**
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# =========================================================
# Best-fit lineal (mínimos cuadrados)
# =========================================================
def best_fit_line(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float, float]:
    """Recta best-fit y = m·x + b por mínimos cuadrados.

    Devuelve (slope, intercept, r2). r2 = coeficiente de determinación.
    Requiere al menos 2 puntos con x no todos iguales.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.size < 2 or ya.size < 2 or xa.size != ya.size:
        raise ValueError("Se requieren al menos 2 puntos (x, y) del mismo tamaño.")
    if np.ptp(xa) < 1e-12:
        raise ValueError("Todos los valores de x son iguales: no hay recta.")
    slope, intercept = np.polyfit(xa, ya, 1)
    y_hat = slope * xa + intercept
    ss_res = float(np.sum((ya - y_hat) ** 2))
    ss_tot = float(np.sum((ya - np.mean(ya)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 1.0
    return float(slope), float(intercept), float(r2)


def fixed_slope_intercept(x: Sequence[float], y: Sequence[float],
                          slope: float) -> float:
    """Mejor intercepto b para una recta de pendiente FIJA (best-fit con
    pendiente impuesta): b = mean(y) − slope·mean(x)."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    return float(np.mean(ya) - float(slope) * np.mean(xa))


# =========================================================
# Incremental Scale Factor (ISF) — API 670
# =========================================================
def incremental_scale_factors(
    x: Sequence[float], y: Sequence[float]
) -> Tuple[List[float], List[float]]:
    """Sensibilidad de cada tramo (ISF) entre puntos consecutivos.

    Devuelve (x_mid, isf) donde isf[i] = (y[i+1]−y[i]) / (x[i+1]−x[i]) en
    unidades y/x, y x_mid[i] es el punto medio del tramo. API 670 mide el ISF
    a incrementos especificados (típ. 250 µm / 10 mil) a lo largo del rango.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    x_mid: List[float] = []
    isf: List[float] = []
    for i in range(len(xa) - 1):
        dx = xa[i + 1] - xa[i]
        if abs(dx) < 1e-12:
            continue
        isf.append(float((ya[i + 1] - ya[i]) / dx))
        x_mid.append(float((xa[i + 1] + xa[i]) / 2.0))
    return x_mid, isf


# =========================================================
# Análisis de linealidad de PROXIMIDAD (API 670)
# =========================================================
# Criterios API 670 5th ed. (banco, 0–45 °C) para sistema de proximidad.
API670_PROX_NOMINAL_MV_PER_MIL = 200.0        # 7.87 mV/µm
API670_PROX_NOMINAL_MV_PER_UM = 7.874015748   # 200 mV/mil ÷ 25.4
API670_PROX_ISF_TOL_PCT = 5.0                 # ±5 % del nominal
API670_PROX_DSL_TOL_MIL = 1.0                 # ±1 mil del best-fit
API670_PROX_DSL_TOL_UM = 25.4                 # ±25.4 µm
API670_PROX_MIN_RANGE_MIL = 80.0              # 2 mm
API670_PROX_MIN_RANGE_UM = 2000.0

MIL_TO_UM = 25.4


def analyze_proximity_linearity(
    displacement: Sequence[float],
    output_v: Sequence[float],
    *,
    x_unit: str = "mil",
    nominal_mv_per_x: Optional[float] = None,
    isf_tol_pct: float = API670_PROX_ISF_TOL_PCT,
    dsl_tol_x: Optional[float] = None,
    min_range_x: Optional[float] = None,
    starting_point_is_reference: bool = True,
) -> Dict[str, Any]:
    """Analiza una curva de linealidad estática de un lazo de proximidad.

    Parámetros
    ----------
    displacement : gap en `x_unit` (mil ó µm). Suele ir 10,20,...,90.
    output_v     : salida del oscilador-demodulador en Voltios (magnitud, no
                   necesariamente negativa; se usa |ΔV|).
    x_unit       : "mil" ó "um".
    nominal_mv_per_x : sensibilidad nominal en mV por unidad-x. Si None usa el
                   nominal API 670 según la unidad (200 mV/mil ó 7.874 mV/µm).
    isf_tol_pct  : tolerancia del ISF vs nominal (API 670: ±5 %).
    dsl_tol_x    : tolerancia DSL en unidad-x (API 670: ±1 mil ó ±25.4 µm).
    min_range_x  : rango lineal mínimo requerido (API 670: 80 mil ó 2000 µm).
    starting_point_is_reference : si True (convención del calibrador portátil
                   Bently/GE), el primer punto es el ancla de referencia y se
                   excluye del máximo de linealidad % (cerca del origen la
                   razón |V−Vfit|/Vfit se dispara y no es representativa).

    Devuelve un dict con best-fit, ASF, ISF (por tramo, mV/x y error %),
    DSL (por punto, en unidad-x), linealidad %, rango, y banderas de
    cumplimiento API 670.
    """
    xa = np.asarray(displacement, dtype=float)
    ya = np.asarray(output_v, dtype=float)
    if xa.size < 2:
        raise ValueError("Se requieren al menos 2 puntos de la curva.")

    unit = "um" if str(x_unit).lower() in ("um", "µm", "micron", "micrones") else "mil"
    if nominal_mv_per_x is None:
        nominal_mv_per_x = (API670_PROX_NOMINAL_MV_PER_UM if unit == "um"
                            else API670_PROX_NOMINAL_MV_PER_MIL)
    if dsl_tol_x is None:
        dsl_tol_x = API670_PROX_DSL_TOL_UM if unit == "um" else API670_PROX_DSL_TOL_MIL
    if min_range_x is None:
        min_range_x = API670_PROX_MIN_RANGE_UM if unit == "um" else API670_PROX_MIN_RANGE_MIL

    # --- Best-fit libre → sensibilidad promedio (ASF) ---
    slope, intercept, r2 = best_fit_line(xa, ya)  # V/x, V
    asf_mv_per_x = slope * 1000.0                  # mV/x
    y_fit = slope * xa + intercept

    # --- ISF por tramo (mV/x) y error % vs nominal ---
    x_mid, isf_v = incremental_scale_factors(xa, ya)
    isf_mv = [v * 1000.0 for v in isf_v]
    isf_err_pct = [(m - nominal_mv_per_x) / nominal_mv_per_x * 100.0 for m in isf_mv]
    max_isf_err_pct = max((abs(e) for e in isf_err_pct), default=0.0)

    # --- DSL: recta de referencia a pendiente NOMINAL, best intercept ---
    slope_ref = nominal_mv_per_x / 1000.0          # V/x
    b_ref = fixed_slope_intercept(xa, ya, slope_ref)
    # error de gap (unidad-x) = (V_medido − V_recta_ref) / pendiente_ref
    dsl_x = [float((ya[i] - (slope_ref * xa[i] + b_ref)) / slope_ref)
             for i in range(len(xa))]
    max_dsl_x = max((abs(d) for d in dsl_x), default=0.0)

    # --- Linealidad % estilo fabricante: |V − V_bestfit| / V_bestfit ---
    lin_pct = []
    for i in range(len(xa)):
        denom = y_fit[i] if abs(y_fit[i]) > 1e-12 else np.nan
        lin_pct.append(float(abs(ya[i] - y_fit[i]) / denom * 100.0)
                       if denom == denom else 0.0)
    # El primer punto es el ancla de referencia (convención del calibrador
    # portátil): se excluye del máximo para no contaminar con el efecto de
    # origen. El valor por punto sí se conserva en la lista completa.
    _lin_for_max = lin_pct[1:] if (starting_point_is_reference and len(lin_pct) > 1) \
        else lin_pct
    max_lin_pct = max((v for v in _lin_for_max if v == v), default=0.0)

    # --- Rango lineal cubierto ---
    span_x = float(np.ptp(xa))

    # --- Ventana lineal ÚTIL: mayor tramo contiguo que cumple ISF±tol y DSL±tol ---
    # Valor agregado sobre API 670: dice ENTRE QUÉ GAP el lazo es calibrable/lineal,
    # en unidad-x y en Vdc (voltaje = recta best-fit evaluada en el gap).
    win = None
    npts = len(xa)
    for ai in range(npts):
        for bi in range(ai + 1, npts):
            ok_isf = all(abs(isf_err_pct[k]) <= isf_tol_pct + 1e-9 for k in range(ai, bi))
            if not ok_isf:
                continue
            xs = xa[ai:bi + 1]; ys = ya[ai:bi + 1]
            b_ref_w = fixed_slope_intercept(xs, ys, slope_ref)
            dsl_w = [abs((ys[i] - (slope_ref * xs[i] + b_ref_w)) / slope_ref)
                     for i in range(len(xs))]
            if max(dsl_w) <= dsl_tol_x + 1e-9:
                sp = float(xs[-1] - xs[0])
                if win is None or sp > win["span_x"]:
                    win = {"start_x": float(xs[0]), "end_x": float(xs[-1]), "span_x": sp}
    linear_window = None
    if win:
        cx = (win["start_x"] + win["end_x"]) / 2.0
        # Vdc en la recta best-fit (misma convención de signo que los datos)
        v_at = lambda g: float(slope * g + intercept)
        linear_window = {
            "start_x": win["start_x"], "end_x": win["end_x"], "span_x": win["span_x"],
            "center_x": float(cx),
            "start_v": v_at(win["start_x"]), "end_v": v_at(win["end_x"]),
            "center_v": v_at(cx),
            "meets_min_range": bool(win["span_x"] >= min_range_x - 1e-9),
        }

    # --- Cumplimiento API 670 ---
    pass_isf = max_isf_err_pct <= isf_tol_pct + 1e-9
    pass_dsl = max_dsl_x <= dsl_tol_x + 1e-9
    pass_range = span_x >= min_range_x - 1e-9
    passed = bool(pass_isf and pass_dsl and pass_range)

    return {
        "x_unit": unit,
        "n_points": int(xa.size),
        "slope_v_per_x": float(slope),
        "intercept_v": float(intercept),
        "r2": float(r2),
        "asf_mv_per_x": float(asf_mv_per_x),
        "nominal_mv_per_x": float(nominal_mv_per_x),
        "asf_err_pct": float((asf_mv_per_x - nominal_mv_per_x) / nominal_mv_per_x * 100.0),
        "x_mid": x_mid,
        "isf_mv_per_x": isf_mv,
        "isf_err_pct": isf_err_pct,
        "max_isf_err_pct": float(max_isf_err_pct),
        "dsl_x": dsl_x,
        "max_dsl_x": float(max_dsl_x),
        "dsl_ref_intercept_v": float(b_ref),
        "linearity_pct": lin_pct,
        "max_linearity_pct": float(max_lin_pct),
        "starting_point_is_reference": bool(starting_point_is_reference),
        "span_x": span_x,
        "linear_window": linear_window,
        "min_range_x": float(min_range_x),
        "isf_tol_pct": float(isf_tol_pct),
        "dsl_tol_x": float(dsl_tol_x),
        "pass_isf": bool(pass_isf),
        "pass_dsl": bool(pass_dsl),
        "pass_range": bool(pass_range),
        "pass": passed,
        "verdict": "PASA" if passed else "FALLA",
        "x": [float(v) for v in xa],
        "y": [float(v) for v in ya],
        "y_fit": [float(v) for v in y_fit],
    }


# =========================================================
# Linealidad de AMPLITUD (acelerómetro / velomitor, shaker)
# =========================================================
def analyze_amplitude_linearity(
    level: Sequence[float],
    output: Sequence[float],
    *,
    nominal_sensitivity: Optional[float] = None,
    tol_pct: float = 1.0,
    level_unit: str = "g pk",
    output_unit: str = "mV",
) -> Dict[str, Any]:
    """Linealidad de amplitud: nivel de excitación → salida (shaker).

    Best-fit → sensibilidad (pendiente). Desviación de cada punto respecto al
    best-fit, expresada como % del fondo de escala (%FS). API 670 acelerómetro:
    1 % de 0.1 g a 50 g pico.

    nominal_sensitivity: en output_unit/level_unit (ej. 100 mV/g). Si None, se
    usa la sensibilidad best-fit como referencia (auto).
    """
    xa = np.asarray(level, dtype=float)
    ya = np.asarray(output, dtype=float)
    if xa.size < 2:
        raise ValueError("Se requieren al menos 2 niveles de excitación.")

    slope, intercept, r2 = best_fit_line(xa, ya)
    sensitivity = float(slope)
    y_fit = slope * xa + intercept
    fs = float(np.max(np.abs(ya))) if ya.size else 0.0

    dev_pct_fs = []
    for i in range(len(xa)):
        dev_pct_fs.append(float((ya[i] - y_fit[i]) / fs * 100.0) if fs > 1e-12 else 0.0)
    max_dev_pct_fs = max((abs(d) for d in dev_pct_fs), default=0.0)

    ref = nominal_sensitivity if nominal_sensitivity else sensitivity
    sens_err_pct = float((sensitivity - ref) / ref * 100.0) if ref else 0.0

    passed = bool(max_dev_pct_fs <= tol_pct + 1e-9)
    return {
        "sensitivity": sensitivity,
        "sensitivity_unit": f"{output_unit}/{level_unit}",
        "nominal_sensitivity": (float(nominal_sensitivity)
                                if nominal_sensitivity else None),
        "sens_err_pct": sens_err_pct,
        "intercept": float(intercept),
        "r2": float(r2),
        "dev_pct_fs": dev_pct_fs,
        "max_dev_pct_fs": float(max_dev_pct_fs),
        "tol_pct": float(tol_pct),
        "fs": fs,
        "level_unit": level_unit,
        "output_unit": output_unit,
        "pass": passed,
        "verdict": "PASA" if passed else "FALLA",
        "x": [float(v) for v in xa],
        "y": [float(v) for v in ya],
        "y_fit": [float(v) for v in y_fit],
    }


# =========================================================
# Respuesta en FRECUENCIA (acelerómetro / velomitor)
# =========================================================
def analyze_frequency_response(
    freq_hz: Sequence[float],
    sensitivity: Sequence[float],
    *,
    ref_freq_hz: float = 100.0,
    tol_db: float = 3.0,
    band_hz: Optional[Tuple[float, float]] = (10.0, 10000.0),
    sens_unit: str = "mV/g",
) -> Dict[str, Any]:
    """Respuesta en frecuencia: desviación en dB respecto a la referencia.

    dev_dB(f) = 20·log10( S(f) / S_ref ). S_ref = sensibilidad a `ref_freq_hz`
    (o la más cercana). API 670 acelerómetro: ±3 dB de 10 Hz a 10 kHz,
    referido a la sensibilidad medida del eje principal.

    band_hz: banda (fmin, fmax) donde se aplica el criterio; puntos fuera de la
    banda se reportan pero no marcan FALLA.
    """
    fa = np.asarray(freq_hz, dtype=float)
    sa = np.asarray(sensitivity, dtype=float)
    if fa.size < 2:
        raise ValueError("Se requieren al menos 2 puntos de frecuencia.")

    idx_ref = int(np.argmin(np.abs(fa - float(ref_freq_hz))))
    s_ref = float(sa[idx_ref])
    if abs(s_ref) < 1e-12:
        raise ValueError("Sensibilidad de referencia nula.")

    dev_db = [float(20.0 * np.log10(abs(s) / abs(s_ref))) if abs(s) > 1e-12
              else float("-inf") for s in sa]

    in_band = []
    for i in range(len(fa)):
        if band_hz is None:
            in_band.append(True)
        else:
            in_band.append(bool(band_hz[0] - 1e-9 <= fa[i] <= band_hz[1] + 1e-9))

    max_dev_db = max((abs(dev_db[i]) for i in range(len(fa))
                      if in_band[i] and dev_db[i] != float("-inf")), default=0.0)
    passed = bool(max_dev_db <= tol_db + 1e-9)

    return {
        "ref_freq_hz": float(fa[idx_ref]),
        "ref_sensitivity": s_ref,
        "sens_unit": sens_unit,
        "dev_db": dev_db,
        "in_band": in_band,
        "max_dev_db": float(max_dev_db),
        "tol_db": float(tol_db),
        "band_hz": band_hz,
        "pass": passed,
        "verdict": "PASA" if passed else "FALLA",
        "x": [float(v) for v in fa],
        "y": [float(v) for v in sa],
    }


# =========================================================
# Transmisor de vibración 4-20 mA (lazo, salida DC)
# =========================================================
# Criterios de VERIFICACIÓN del fabricante (Metrix ST5484E/ST5491E, manual
# M9344): cero = 4 mA ± 0.1 mA sin vibración; fondo de escala = 20 mA ± 0.4 mA
# (= ±2.5 % del span de 16 mA); valores intermedios en base proporcional.
# API 670 no fija criterios para transmisores 4-20 mA: se usa como MARCO de
# método (best-fit, linealidad de amplitud, respuesta en frecuencia ±3 dB).
TX_ZERO_MA = 4.0
TX_SPAN_MA = 16.0
TX_ZERO_TOL_MA = 0.1
TX_POINT_TOL_MA = 0.4
TX_LIN_REF_PCT = 1.0          # referencia API 670 (linealidad amplitud 1 %)


def transmitter_ideal_ma(level: float, full_scale: float,
                         zero_ma: float = TX_ZERO_MA,
                         span_ma: float = TX_SPAN_MA) -> float:
    """Corriente ideal de un transmisor lineal: I = 4 + 16·(nivel/FS)."""
    return float(zero_ma + span_ma * float(level) / float(full_scale))


def transmitter_sensitivity(level: Sequence[float], current_ma: Sequence[float],
                            zero_ma: float = TX_ZERO_MA) -> List[float]:
    """Sensibilidad por punto en mA por unidad de nivel: (I − I0) / nivel.

    Para respuesta en frecuencia se usa el CERO MEDIDO (I0) del propio
    transmisor, no 4.000 nominal, para no contaminar la razón con su offset.
    """
    out: List[float] = []
    for v, i in zip(level, current_ma):
        v = float(v)
        out.append(float((float(i) - float(zero_ma)) / v) if abs(v) > 1e-12 else 0.0)
    return out


def analyze_transmitter_linearity(
    level: Sequence[float],
    current_ma: Sequence[float],
    *,
    full_scale: float,
    level_unit: str = "in/s pk",
    zero_ma: float = TX_ZERO_MA,
    span_ma: float = TX_SPAN_MA,
    zero_tol_ma: float = TX_ZERO_TOL_MA,
    point_tol_ma: float = TX_POINT_TOL_MA,
    lin_ref_pct: float = TX_LIN_REF_PCT,
    indicator: Optional[Sequence[Optional[float]]] = None,
    indicator_tol_pct_fs: float = 2.0,
) -> Dict[str, Any]:
    """Linealidad de un transmisor de vibración 4-20 mA (shaker → mA DC).

    level      : vibración aplicada por el patrón (p. ej. in/s pk), incluye
                 el punto 0 (sin vibración) para verificar el cero.
    current_ma : corriente de lazo medida en mA para cada nivel.
    full_scale : rango del transmisor en `level_unit` (placa, p. ej. 1.0).
    indicator  : (opcional) lectura del indicador LCD integral por punto.

    Criterio por punto (fabricante): |I − I_ideal| ≤ zero_tol_ma en el cero,
    ≤ point_tol_ma en el resto (±0.4 mA = ±2.5 % span). Además reporta:
    best-fit (sensibilidad mA/unidad y cero), error de sensibilidad vs
    16/FS, y no-linealidad best-fit en %span (referencia API 670 1 %, no
    decide el veredicto).
    """
    xa = np.asarray(level, dtype=float)
    ya = np.asarray(current_ma, dtype=float)
    if xa.size < 2 or xa.size != ya.size:
        raise ValueError("Se requieren al menos 2 pares (nivel, mA).")
    fs = float(full_scale)
    if fs <= 0:
        raise ValueError("El fondo de escala debe ser > 0.")

    ideal = np.array([transmitter_ideal_ma(v, fs, zero_ma, span_ma) for v in xa])
    err_ma = ya - ideal
    err_pct_span = err_ma / span_ma * 100.0
    is_zero = np.abs(xa) < 1e-12
    tol = np.where(is_zero, zero_tol_ma, point_tol_ma)
    point_pass = np.abs(err_ma) <= tol + 1e-9

    slope, intercept, r2 = best_fit_line(xa, ya)
    y_fit = slope * xa + intercept
    nominal_sens = span_ma / fs                       # mA por unidad
    sens_err_pct = (slope - nominal_sens) / nominal_sens * 100.0
    lin_pct_span = (ya - y_fit) / span_ma * 100.0
    max_lin = float(np.max(np.abs(lin_pct_span)))

    zero_meas = float(ya[is_zero][0]) if bool(np.any(is_zero)) else None
    zero_err = (zero_meas - zero_ma) if zero_meas is not None else None
    pass_zero = (abs(zero_err) <= zero_tol_ma + 1e-9) if zero_err is not None else None

    fs_idx = int(np.argmin(np.abs(xa - fs)))
    has_fs = bool(abs(xa[fs_idx] - fs) <= 0.02 * fs)

    ind = None
    if indicator is not None:
        rows = []
        for v, r in zip(xa, indicator):
            if r is None or r != r:
                rows.append(None); continue
            e = (float(r) - float(v)) / fs * 100.0
            rows.append({"reading": float(r), "err_pct_fs": float(e),
                         "pass": bool(abs(e) <= indicator_tol_pct_fs + 1e-9)})
        vals = [r for r in rows if r]
        if vals:
            ind = {"rows": rows, "tol_pct_fs": float(indicator_tol_pct_fs),
                   "max_err_pct_fs": float(max(abs(r["err_pct_fs"]) for r in vals)),
                   "pass": bool(all(r["pass"] for r in vals))}

    passed = bool(np.all(point_pass))
    return {
        "level_unit": level_unit,
        "full_scale": fs,
        "zero_ma": float(zero_ma), "span_ma": float(span_ma),
        "zero_tol_ma": float(zero_tol_ma), "point_tol_ma": float(point_tol_ma),
        "ideal_ma": [float(v) for v in ideal],
        "err_ma": [float(v) for v in err_ma],
        "err_pct_span": [float(v) for v in err_pct_span],
        "tol_ma": [float(v) for v in tol],
        "point_pass": [bool(v) for v in point_pass],
        "max_err_ma": float(np.max(np.abs(err_ma))),
        "max_err_pct_span": float(np.max(np.abs(err_pct_span))),
        "zero_measured_ma": zero_meas,
        "zero_err_ma": (float(zero_err) if zero_err is not None else None),
        "pass_zero": pass_zero,
        "fs_measured_ma": (float(ya[fs_idx]) if has_fs else None),
        "fs_err_ma": (float(err_ma[fs_idx]) if has_fs else None),
        "pass_fs": (bool(point_pass[fs_idx]) if has_fs else None),
        "sensitivity": float(slope),
        "nominal_sensitivity": float(nominal_sens),
        "sensitivity_unit": f"mA/({level_unit})",
        "sens_err_pct": float(sens_err_pct),
        "intercept_ma": float(intercept),
        "r2": float(r2),
        "lin_pct_span": [float(v) for v in lin_pct_span],
        "max_lin_pct_span": max_lin,
        "lin_ref_pct": float(lin_ref_pct),
        "pass_lin_ref": bool(max_lin <= lin_ref_pct + 1e-9),
        "indicator": ind,
        "pass": passed,
        "verdict": "PASA" if passed else "FALLA",
        "x": [float(v) for v in xa],
        "y": [float(v) for v in ya],
        "y_fit": [float(v) for v in y_fit],
    }


# =========================================================
# Sensibilidad de eje principal (punto único, API 670)
# =========================================================
def check_principal_sensitivity(
    measured: float, nominal: float, tol_pct: float = 5.0
) -> Dict[str, Any]:
    """Compara sensibilidad de eje principal contra nominal ± tol %.

    API 670 acelerómetro (banco): 100 mV/g ± 5 %.
    """
    err = (float(measured) - float(nominal)) / float(nominal) * 100.0 if nominal else 0.0
    passed = bool(abs(err) <= tol_pct + 1e-9)
    return {
        "measured": float(measured),
        "nominal": float(nominal),
        "err_pct": float(err),
        "tol_pct": float(tol_pct),
        "pass": passed,
        "verdict": "PASA" if passed else "FALLA",
    }


__all__ = [
    "best_fit_line", "fixed_slope_intercept", "incremental_scale_factors",
    "analyze_proximity_linearity", "analyze_amplitude_linearity",
    "analyze_frequency_response", "check_principal_sensitivity",
    "analyze_transmitter_linearity", "transmitter_ideal_ma",
    "transmitter_sensitivity",
    "TX_ZERO_MA", "TX_SPAN_MA", "TX_ZERO_TOL_MA", "TX_POINT_TOL_MA",
    "TX_LIN_REF_PCT",
    "MIL_TO_UM",
    "API670_PROX_NOMINAL_MV_PER_MIL", "API670_PROX_NOMINAL_MV_PER_UM",
    "API670_PROX_ISF_TOL_PCT", "API670_PROX_DSL_TOL_MIL",
    "API670_PROX_DSL_TOL_UM", "API670_PROX_MIN_RANGE_MIL",
    "API670_PROX_MIN_RANGE_UM",
]
