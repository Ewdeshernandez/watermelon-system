#!/usr/bin/env python3
"""Reporte OS-5646-2026 (Emporio Ingeniería) — 3 transmisores ST5491E 4-20 mA.

Lee datos_medicion.json (solo lecturas REALES) y genera el PDF con el mismo
motor del módulo Calibración (pages/21). Se niega a generar si falta una
lectura de linealidad: no se inventan datos.

    python3 docs/calibracion/OS-5646/generar_reporte.py            # final (exige los 3)
    python3 docs/calibracion/OS-5646/generar_reporte.py --parcial  # vista previa
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from core.calibration import (  # noqa: E402
    analyze_frequency_response,
    analyze_transmitter_linearity,
    transmitter_sensitivity,
)
from core.calibration.report import build_calibration_pdf  # noqa: E402
from core.calibration.standards import get_default_spec  # noqa: E402

UNIT = "in/s pk"


def _pairs(xs, ys):
    return [(x, y) for x, y in zip(xs, ys) if y is not None]


def main() -> int:
    d = json.loads((HERE / "datos_medicion.json").read_text(encoding="utf-8"))
    spec = get_default_spec("transmitter")
    cond = {k: v for k, v in d["condiciones"].items() if "__" not in v}
    parcial = "--parcial" in sys.argv
    loops, missing, photos, hall, reco, done = [], [], [], [], [], []

    for eq in d["equipos"]:
        tag, serial, fs = eq["tag"], eq["serial"] or "—", eq.get("fondo_escala")
        lin = _pairs(eq["linealidad"]["nivel_in_s"], eq["linealidad"]["corriente_ma"])
        falta = [n for n, ok in (("serial", eq["serial"]), ("fondo de escala", fs),
                                 ("mA de linealidad",
                                  len(lin) == len(eq["linealidad"]["nivel_in_s"]))) if not ok]
        if falta:
            missing.append(f"{tag} ({', '.join(falta)})")
            continue
        done.append(eq)
        for ph, cap in eq.get("fotos", []):
            photos.append({"bytes": (HERE / "fotos" / ph).read_bytes(), "caption": cap})
        hall += eq.get("hallazgos", [])
        reco += eq.get("recomendaciones", [])
        lv, ma = map(list, zip(*lin))
        a = analyze_transmitter_linearity(lv, ma, full_scale=float(fs), level_unit=UNIT,
                                          **eq.get("tolerancias", {}))
        common = dict(tag=tag, sensor_type="transmitter", manufacturer=eq["fabricante"],
                      model=eq["modelo"], serial=serial, id_number=eq.get("id") or "—",
                      norm=eq.get("norma") or spec["norm"], conditions={**cond, **eq.get("condiciones", {})})
        loops.append({**common, "kind": "transmitter", "analysis": a,
                      "remark": eq.get("nota", "")})

        fr = [(f, lv_, i) for f, lv_, i in zip(eq["frecuencia"]["freq_hz"],
                                               eq["frecuencia"]["nivel_in_s"],
                                               eq["frecuencia"]["corriente_ma"])
              if i is not None]
        if len(fr) >= 2:
            f_, lv_, ma_ = map(list, zip(*fr))
            i0 = a["zero_measured_ma"]
            sens = transmitter_sensitivity(lv_, ma_, zero_ma=i0)
            af = analyze_frequency_response(
                f_, sens, ref_freq_hz=spec["freq_ref_hz"], tol_db=spec["freq_tol_db"],
                band_hz=spec["freq_band_hz"], sens_unit=f"mA/({UNIT})")
            af.update({"levels": lv_, "current_ma": ma_, "zero_ma_used": i0,
                       "level_unit": UNIT})
            loops.append({**common, "kind": "frequency", "analysis": af,
                          "remark": "Puntos < 10 Hz no ensayados: el patrón garantiza "
                                    "±3 % en velocidad de 10 a 1000 Hz."})

    if missing:
        print("FALTAN datos reales en:\n  - " + "\n  - ".join(missing))
        if not parcial or not loops:
            return 1
        print("--parcial: se genera solo con los equipos completos.")

    pend = [e for e in d["equipos"] if e not in done]
    for e in pend:
        for ph, cap in e.get("fotos", []):
            photos.append({"bytes": (HERE / "fotos" / ph).read_bytes(), "caption": cap})
    if pend:
        nombres = " y ".join(f"{e['tag']} ({e['fabricante']} {e['modelo']})" for e in pend)
        hall.append(f"{nombres}: recibido(s) e identificado(s) (ver sección 5); la "
                    "verificación de linealidad se entrega en un complemento de este "
                    "reporte, con su certificado individual.")
        reco.append("Completar la verificación de los transmisores CTC contra la hoja "
                    "de datos del fabricante (rango 4-20 mA de placa) y emitir sus "
                    "certificados como complemento de este reporte.")
    n_eq = len(done)
    lv_txt = ", ".join(f"{v * 100:g}" for v in done[0]["linealidad"]["nivel_in_s"])
    has_fr = any(lp["kind"] == "frequency" for lp in loops)
    otros_ctc = [e for e in d["equipos"] if e["fabricante"] != "Metrix"]

    n_ok = sum(1 for lp in loops if lp["kind"] == "transmitter" and lp["analysis"]["pass"])
    meta = {
        "report_title": "Curvas de Linealidad — Transmisores de Vibración 4-20 mA",
        "asset": f"{n_eq} transmisor(es) de vibración 4-20 mA",
        "client": "EMPORIO INGENIERÍA SAS BIC",
        "location": "Villavicencio",
        "unit": "Cluster 1 - ODS015",
        "specialist": "Ángel Daniel Leiva",
        "specialist_role": "Ingeniero CBM",
        "reviewer": "Ewdes A. Hernández B.",
        "reviewer_role": "Machinery Diagnostic Champion",
        "consecutive": d.get("consecutivo", ""),
        "report_date": d["fecha_ensayo"],
        "train_description": "Orden OS-5646-2026 · COT-2026-0026 · API 670 + 9110D",
        "notes": ("Servicio según orden de servicio OS-5646-2026 (requisición RQ. "
                  "6546-2026) y cotización COT-2026-0026: verificación de curvas de "
                  "linealidad con referencia a API 670 usando patrón primario The Modal "
                  "Shop 9110D, y reporte final."),
        "hallazgos": ([
            "La orden OS-5646-2026 indica 3 transmisores Metrix ST5491E; en la "
            "recepción se identificó 1 Metrix ST5491E-021-0020-00 (Cámara Empuje) y "
            "2 CTC LP812-1R2-51C (Motor L.L. y Motor L.A.). Cada uno se evaluó "
            "contra la hoja de datos de su fabricante.",
            f"{n_ok} de {n_eq} transmisor(es) evaluado(s) cumple(n) la tolerancia de su "
            "fabricante en todo el rango (Metrix ST5491E: cero 4 ± 0,1 mA, puntos ± 0,4 mA; "
            "CTC LP812: 4 mA y 20 mA ± 10 %)."]
            if otros_ctc else
            [f"{n_ok} de {n_eq} transmisor(es) cumple(n) la tolerancia del fabricante "
             "en todo el rango (cero 4 ± 0,1 mA; puntos ± 0,4 mA)."]) + hall,
        "recomendaciones": reco,
        "sec_info_unidad": {"text": (
            "Equipos recibidos en Villavicencio con su conjunto de montaje (codo, "
            "tapa y adaptador). Identificación según placa y etiqueta de tag."),
            "photos": photos},
        "sec_metodologia": {"text": (
            "Cada transmisor se montó sobre el cabezal del calibrador 9110D y se "
            "alimentó en lazo (24 a 25,3 VDC, ver cada certificado); la corriente de lazo se leyó en serie con un "
            "Fluke 789 ProcessMeter (rango 30 mA DC, ±(0,05 % + 2 díg.), unas "
            "±0,012 mA a 20 mA, muy por debajo de la tolerancia más estricta, ±0,4 mA). "
            f"Linealidad: {lv_txt} % de la escala con señal senoidal a 100 Hz, "
            "frecuencia de referencia; error contra la recta ideal I = 4 + 16·v/FS. "
            + ("Respuesta en frecuencia: sensibilidad (I − I₀)/v de 10 a 1500 Hz "
               "referida a 100 Hz, criterio ± 3 dB, con niveles reducidos en alta "
               "frecuencia para respetar el límite de aceleración del patrón. "
               if has_fr else "")
            + "Criterios de aceptación tomados del fabricante; API 670 se usa como "
            "marco de método.")},
    }
    pdf = build_calibration_pdf(meta=meta, loops=loops)
    out = HERE / ("Reporte_OS-5646_Emporio_Transmisores_4-20mA"
                  + ".pdf")
    out.write_bytes(pdf)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
