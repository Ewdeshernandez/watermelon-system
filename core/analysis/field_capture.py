"""
core/analysis/field_capture.py
==============================

Capturas del módulo de campo (Watermelon Rotordynamics, NI 9229/9234) → el MISMO
modelo de análisis que usa la página Rotodinámica (AnalysisRecord), para que la
data del maletín se analice donde se analiza todo lo demás.

La captura de campo es asíncrona (fs fija, ej. 16 667 Hz). Las vistas de
Rotodinámica esperan onda SINCRÓNICA tipo System1 (N muestras por vuelta que
arrancan en el keyphasor). Aquí se remuestrea vuelta a vuelta con los pulsos del
keyphasor (order tracking) → onda, espectro, órbita, tabular, etc. funcionan igual.
Además se arma el barrido 1X vs rpm de TODA la corrida (Bode / Polar) y la
tendencia Direct / 1X vs tiempo.

Numpy puro, sin Streamlit.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.analysis.model import AnalysisRecord, Bearing, Channel, Sweep, Trend, _bearing_axis


# ---------------------------------------------------------------------------
# Carga y keyphasor
# ---------------------------------------------------------------------------


def _is_kph(meta: dict) -> bool:
    n = (meta.get("name") or "").upper()
    u = (meta.get("units") or "").lower()
    return n.startswith("KPH") or "keyphasor" in n.lower() or "pulse" in u


def local_time(epoch: float) -> _dt.datetime:
    """Hora de PLANTA (Colombia, UTC−5) sin tz — el servidor web corre en UTC y
    mostraba 20:24 para una medición tomada a las 15:24."""
    try:
        from zoneinfo import ZoneInfo
        return _dt.datetime.fromtimestamp(float(epoch), ZoneInfo("America/Bogota")).replace(tzinfo=None)
    except Exception:  # noqa: BLE001
        return _dt.datetime.utcfromtimestamp(float(epoch)) - _dt.timedelta(hours=5)


def disp_name(name: str) -> str:
    return (name or "").replace("_", "").strip()


def load(rec_dir: str) -> Tuple[dict, np.ndarray, float]:
    """(manifest, data (canales, muestras) en V, fs real)."""
    from core.remote_monitoring.recorder import load_recording
    man, X = load_recording(rec_dir)
    fs = float(man.get("sample_rate_hz") or man.get("fs") or 0.0)
    return man, np.asarray(X, float), fs


def pulses(kph: np.ndarray, fs: float, min_rpm: float = 30.0, max_rpm: float = 60000.0) -> np.ndarray:
    """Pulsos del keyphasor en TODA la corrida (incluye arranque/parada, donde el
    periodo cambia mucho). Schmitt sobre la desviación al gap + tiempo muerto de
    media vuelta respecto al intervalo anterior. Índices de muestra (flanco)."""
    k = np.asarray(kph, float)
    if k.size < 16:
        return np.zeros(0, int)
    base = float(np.median(k))
    dev = np.abs(k - base)
    peak = float(np.percentile(dev, 99.9))
    if peak <= 1e-6 or peak / (float(np.median(dev)) + 1e-9) < 4.0:
        return np.zeros(0, int)
    hi = dev > 0.5 * peak
    lo = dev < 0.25 * peak
    forced = np.flatnonzero(hi | lo)
    if forced.size == 0:
        return np.zeros(0, int)
    pos = np.searchsorted(forced, np.arange(k.size), side="right") - 1
    pos[pos < 0] = 0
    act = hi[forced][pos]
    act[:forced[0]] = False
    rise = np.flatnonzero((~act[:-1]) & act[1:]) + 1
    if rise.size < 2:
        return rise.astype(int)
    min_gap, max_gap = fs * 60.0 / max_rpm, fs * 60.0 / min_rpm
    kept = [int(rise[0])]
    last = None
    for r in rise[1:]:
        g = r - kept[-1]
        if g < min_gap or (last is not None and g < 0.5 * last):
            continue
        if g > max_gap:                 # máquina parada entre medio: reinicia la cadena
            kept.append(int(r)); last = None
            continue
        kept.append(int(r)); last = g
    return np.asarray(kept, int)


def _rev_table(p: np.ndarray, fs: float, max_gap_s: float = 2.0):
    """Vueltas válidas (a, b, rpm) — descarta huecos (máquina detenida)."""
    if p.size < 2:
        return np.zeros((0, 2), int), np.zeros(0)
    a, b = p[:-1], p[1:]
    ok = (b - a) / fs <= max_gap_s
    a, b = a[ok], b[ok]
    return np.column_stack([a, b]), 60.0 * fs / (b - a)


# ---------------------------------------------------------------------------
# Escala por canal
# ---------------------------------------------------------------------------


def _scale(meta: dict) -> Tuple[float, str]:
    """V → unidad de ingeniería. Proximidad: sensibilidad en mV/mil → mil."""
    sens = float(meta.get("sensitivity_mv_per_eu") or 0.0) or 1.0
    u = (meta.get("units") or "").strip()
    if "mil" in u.lower():                     # como se midió (sonda en mV/mil)
        return 1000.0 / sens, "mil pp"
    if "µm" in u or "um" in u.lower():
        return 1000.0 / sens, "µm pp"
    return 1000.0 / sens, u or "V"


# ---------------------------------------------------------------------------
# Record para Rotodinámica
# ---------------------------------------------------------------------------


def timeline(rec_dir: str) -> Dict[str, np.ndarray]:
    """rpm vs tiempo de la corrida (para elegir el instante a analizar)."""
    man, X, fs = load(rec_dir)
    ki = next((i for i, c in enumerate(man.get("channels", [])) if _is_kph(c)), None)
    if ki is None or not fs:
        return {"t": np.zeros(0), "rpm": np.zeros(0), "duration": X.shape[1] / (fs or 1)}
    revs, rpm = _rev_table(pulses(X[ki], fs), fs)
    return {"t": revs[:, 0] / fs if len(revs) else np.zeros(0), "rpm": rpm,
            "duration": X.shape[1] / fs}


def sync_spr(rpm: float, fs: float, base: int = 128, fmax_hz: float = 1000.0) -> int:
    """Muestras por vuelta del remuestreo sincrónico. Con 128 fijas, a baja velocidad
    el espectro no llegaba a la banda de proximidad (491 rpm → Nyquist 31 000 cpm
    con el eje a 60 000 = zona en blanco). Potencia de 2 ≥ base que cubra fmax_hz
    (×1.28 de margen), sin pasar de las muestras crudas por vuelta del DAQ."""
    if not rpm or rpm <= 0 or not fs:
        return base
    f1 = rpm / 60.0
    need = 2.0 * fmax_hz * 1.28 / f1
    raw = fs / f1
    spr = base
    while spr < need and spr * 2 <= max(base, raw):
        spr *= 2
    return int(spr)


def build(rec_dir: str, t_s: Optional[float] = None, n_revs: int = 32, spr: int = 128,
          avg_revs: int = 8) -> AnalysisRecord:
    """AnalysisRecord de una captura de campo.

    · channels / bearings: `n_revs` vueltas alrededor del instante `t_s` (s desde el
      inicio; None = el final), remuestreadas a `spr` muestras por vuelta desde el
      keyphasor (formato sincrónico). Sin keyphasor → onda cruda de ~0.5 s.
    · sweeps: 1X (amplitud pp + fase de retraso) vs rpm de TODA la corrida, uno por
      sonda (Bode / Polar).
    · trends: Direct pp y 1X pp vs tiempo (Tendencias).
    """
    man, X, fs = load(rec_dir)
    metas = man.get("channels", [])
    ki = next((i for i, c in enumerate(metas) if _is_kph(c)), None)
    p = pulses(X[ki], fs) if ki is not None else np.zeros(0, int)
    revs, rpm_rev = _rev_table(p, fs)
    started = float(man.get("started") or 0.0)
    t0 = local_time(started) if started else _dt.datetime.now()
    name = f"{t0:%Y-%m-%d %H:%M} · {man.get('machine', '')}".strip(" ·")

    # ventana de vueltas alrededor del instante pedido
    if len(revs):
        centers = revs[:, 0] / fs
        tc = centers[-1] if t_s is None else float(t_s)
        j = int(np.argmin(np.abs(centers - tc)))
        a = max(0, min(j - n_revs // 2, len(revs) - n_revs))
        win = revs[a:a + n_revs]
        win_rpm = float(np.mean(rpm_rev[a:a + n_revs]))
        spr = sync_spr(win_rpm, fs, spr)
    else:
        win, win_rpm = np.zeros((0, 2), int), None

    chans: List[Channel] = []
    for i, meta in enumerate(metas):
        if i == ki:
            continue
        k, unit = _scale(meta)
        x = (X[i] - np.mean(X[i])) * k
        lab = disp_name(meta.get("name", f"CH{i}"))
        brg, ax = _bearing_axis(lab)
        if len(win):
            seg_v, seg_t = [], []
            for (aa, bb) in win:
                src = np.arange(aa, bb + 1)
                dst = np.linspace(aa, bb, spr, endpoint=False)
                seg_v.append(np.interp(dst, src, x[aa:bb + 1]))
                seg_t.append(dst / fs)
            v, t = np.concatenate(seg_v), np.concatenate(seg_t)
            ch = Channel(label=lab, bearing=brg, axis=ax, t=t - t[0], v=v, rpm=win_rpm,
                         spr=spr, unit=unit, source=lab, cap_point=lab, cap_axis=ax or "X",
                         cap_time=f"{t0 + _dt.timedelta(seconds=float(win[0][0] / fs)):%Y-%m-%d %H:%M:%S}",
                         machine=man.get("machine", ""))
        else:
            n = int(min(x.size, 0.5 * fs))
            v = x[-n:]
            ch = Channel(label=lab, bearing=brg, axis=ax, t=np.arange(n) / fs, v=v, rpm=None,
                         unit=unit, source=lab, cap_point=lab, cap_axis=ax or "X",
                         machine=man.get("machine", ""))
        chans.append(ch)

    # Y antes que X (convención Bently: Y = CH1)
    chans.sort(key=lambda c: (c.bearing or "~", {"Y": 0, "X": 1}.get(c.axis, 2), c.label))
    # cojinetes: pares X/Y por número
    by_b: Dict[str, Dict[str, Channel]] = {}
    for c in chans:
        if c.bearing and c.axis:
            by_b.setdefault(c.bearing, {})[c.axis] = c
    bearings = [Bearing(name=f"{d['Y'].label}/{d['X'].label}", x=d["X"], y=d["Y"])
                for b, d in sorted(by_b.items()) if "X" in d and "Y" in d]

    # Barridos 1X vs rpm de TODA la corrida: UNA muestra por vuelta (más data en
    # Bode / Polar / Shaft Centerline = mejor diagnóstico). El 1X de una vuelta sola
    # trae ruido no sincrónico → promedio vectorial móvil de `avg_revs` vueltas
    # (centrado), que conserva todas las muestras.
    sweeps: List[Sweep] = []
    trends: List[Trend] = []
    gaps: Dict[str, Dict[str, Channel]] = {}
    if len(revs) >= 4:
        lens = revs[:, 1] - revs[:, 0]
        idx = np.concatenate([np.arange(a, b) for a, b in revs])
        r = np.repeat(np.arange(len(revs)), lens)
        th = 2.0 * np.pi * (idx - revs[r, 0]) / lens[r]
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        cos_t, sin_t = np.cos(th), np.sin(th)
        t_rev = revs[:, 0] / fs
        times = [t0 + _dt.timedelta(seconds=float(s_)) for s_ in t_rev]
        k_avg = int(min(avg_revs, len(revs)))
        win_k = np.ones(k_avg)
        norm = np.convolve(np.ones(len(revs)), win_k, mode="same")
        for i, meta in enumerate(metas):
            if i == ki:
                continue
            k, unit = _scale(meta)
            raw = X[i]
            x = (raw - np.mean(raw)) * k
            lab = disp_name(meta.get("name", f"CH{i}"))
            brg, ax = _bearing_axis(lab)
            xi = x[idx]
            c = 2.0 * (np.add.reduceat(xi * cos_t, starts)
                       - 1j * np.add.reduceat(xi * sin_t, starts)) / lens
            c = np.convolve(c, win_k, mode="same") / norm          # promedio vectorial
            amp = 2.0 * np.abs(c)                                 # pp
            ph = np.degrees(-np.angle(c)) % 360.0                 # retraso (Bently)
            pp = np.maximum.reduceat(xi, starts) - np.minimum.reduceat(xi, starts)
            sweeps.append(Sweep(label=f"{lab} 1X", rpm=rpm_rev.copy(), amp=amp, phase=ph,
                                unit=unit, source=os.path.basename(rec_dir),
                                captured_at=t0.isoformat()))
            for var, vals in (("Direct", pp), ("1X", amp)):
                trends.append(Trend(label=f"{lab} {var}", bearing=brg, axis=ax,
                                    machine=man.get("machine", ""), variable=var, unit=unit,
                                    times=times, values=vals, speed=rpm_rev.copy(),
                                    valid=np.ones(len(revs), bool),
                                    source=os.path.basename(rec_dir)))
            # GAP por vuelta (distancia sonda–eje, positiva) para Shaft Centerline
            if _is_prox(meta) and brg and ax in ("X", "Y"):
                gk = _gap_scale(meta)
                g = -np.add.reduceat(raw[idx], starts) / lens * gk
                # promedio móvil de 16 vueltas: el gap DC por vuelta trae ruido de ±1 mil
                # (la trayectoria del centro de eje se pierde en la nube); conserva todas.
                kg = int(min(16, g.size))
                if kg > 1:
                    _wg = np.ones(kg)
                    g = np.convolve(g, _wg, mode="same") / np.convolve(np.ones(g.size), _wg, mode="same")
                gaps.setdefault(brg, {})[ax] = Channel(
                    label=lab, bearing=brg, axis=ax, t=t_rev - t_rev[0], v=g, rpm=float(rpm_rev.max()),
                    unit=unit.split()[0], source=lab, kind="gap", speed=rpm_rev.copy(),
                    times=[f"{tt:%d/%m/%Y %H:%M:%S}" for tt in times],
                    machine=man.get("machine", ""))
    gap_bearings = [Bearing(name=f"{d['Y'].label}/{d['X'].label}", x=d["X"], y=d["Y"])
                    for b, d in sorted(gaps.items()) if "X" in d and "Y" in d]
    return AnalysisRecord(name=name, channels=chans, bearings=bearings, sweeps=sweeps,
                          trends=trends, gap_bearings=gap_bearings)


def _is_prox(meta: dict) -> bool:
    u = (meta.get("units") or "").lower()
    return ("mil" in u or "µm" in u or "um" in u) and (meta.get("coupling") or "DC").upper() == "DC"


def _gap_scale(meta: dict) -> float:
    """V → distancia en la unidad de la sonda (mil o µm): gap = −V / sensibilidad."""
    sens = float(meta.get("sensitivity_mv_per_eu") or 0.0) or 1.0
    return 1000.0 / sens


def nav_samples(t: np.ndarray, rpm: np.ndarray, step_rpm: float = 100.0,
                steady_s: float = 2.0) -> List[Tuple[float, float]]:
    """Muestras para NAVEGAR onda/espectro/órbita (System1: transitorio por Δrpm,
    estable por tiempo). Una nueva muestra cada `step_rpm` de cambio de velocidad o
    cada `steady_s` segundos si la velocidad no cambia. step_rpm<=0 → cada vuelta.
    Solo para navegar: Bode/Polar/SCL usan TODAS las vueltas."""
    t = np.asarray(t, float); rpm = np.asarray(rpm, float)
    if not t.size:
        return []
    if step_rpm <= 0:
        return [(float(a), float(b)) for a, b in zip(t, rpm)]
    out = [(float(t[0]), float(rpm[0]))]
    lr, lt = rpm[0], t[0]
    for ti, ri in zip(t[1:], rpm[1:]):
        if abs(ri - lr) >= step_rpm or (ti - lt) >= steady_s:
            out.append((float(ti), float(ri))); lr, lt = ri, ti
    if out[-1][0] != float(t[-1]):
        out.append((float(t[-1]), float(rpm[-1])))
    return out


def manifest_summary(rec_dir: str) -> dict:
    try:
        return json.load(open(os.path.join(rec_dir, "manifest.json")))
    except Exception:  # noqa: BLE001
        return {}
