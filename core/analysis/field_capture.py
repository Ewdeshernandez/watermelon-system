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
from typing import Any, Dict, List, Optional, Tuple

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
    # Inicio de cadena (primer pulso o tras máquina detenida) no tiene intervalo
    # previo con qué comparar: un rebote del flanco 26 muestras después entraba como
    # vuelta (38 461 rpm en slow roll) y movía rpm máx/estado estable/cascada. Ningún
    # rotor cambia su periodo más de 2× en una vuelta → se descarta.
    kp = np.asarray(kept, int)
    while kp.size >= 3:
        g = np.diff(kp)
        start = np.r_[True, g[:-1] > max_gap]          # g[j] arranca una cadena
        bad = np.flatnonzero(start & (g < 0.5 * np.r_[g[1:], np.inf]))
        if bad.size == 0:
            break
        kp = np.delete(kp, bad + 1)
    return kp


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


def _smooth_local_time(vals: np.ndarray, rpm_rev: np.ndarray, seconds: float,
                       min_revs: int) -> np.ndarray:
    """Media móvil centrada por vuelta con ventana de `seconds` a la rpm LOCAL
    (n vueltas = rpm/60·seconds, mínimo `min_revs`). Ventana variable vía cumsum."""
    v = np.asarray(vals, float); n = v.size
    if n == 0:
        return v
    r = np.nan_to_num(np.asarray(rpm_rev, float), nan=0.0)
    half = np.maximum(np.round(r / 60.0 * seconds), max(1, int(min_revs))) // 2
    half = half.astype(int)
    i = np.arange(n)
    lo = np.clip(i - half, 0, n - 1); hi = np.clip(i + half, 0, n - 1)
    cs = np.concatenate([[0.0], np.cumsum(v)])
    return (cs[hi + 1] - cs[lo]) / (hi - lo + 1)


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
            if _is_prox(meta):                  # gap DC de la ventana (Tabular, curso p.15, 446)
                ch.gap_dc = float(-np.mean(X[i][int(win[0][0]):int(win[-1][1])]) * _gap_scale(meta))
                ch.gap_unit = unit.split()[0]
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
            # Direct suavizado a ~0.5 s DE TIEMPO a la rpm LOCAL (el pp de UNA vuelta
            # trae mucho ruido). Antes la ventana era fija en vueltas, calculada a la
            # rpm MEDIANA (~166 vueltas a 10k) → a 2000 rpm eran 5 s y aplastaba el
            # pico de la crítica (Direct 9 < 1X 19 mil, imposible). Mínimo = avg_revs
            # (misma ventana que el 1X). 1X ya va promediado vectorialmente.
            pp_s = _smooth_local_time(pp, rpm_rev, 0.5, k_avg)
            for var, vals, uu in (("Direct", pp_s, unit), ("1X", amp, unit), ("1X fase", ph, "°")):
                trends.append(Trend(label=f"{lab} {var}", bearing=brg, axis=ax,
                                    machine=man.get("machine", ""), variable=var, unit=uu,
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


def cascade(rec_dir: str, label: str, n_spectra: int = 70, revs: int = 16,
            fmax_cpm: float = 0.0, n_bins: int = 700) -> Dict[str, Any]:
    """Cascada (curso p.109, 127): espectros del canal `label` a lo largo de la
    corrida, uno por escalón de velocidad (arranque/parada) o de tiempo (estable).
    Cada espectro usa `revs` vueltas crudas (ventana Hanning, amplitud pp en la
    unidad de la sonda) y se lleva a una malla común de 0..fmax_cpm.
    Devuelve {rpm, t, cpm, amp (n×bins), unit} — listo para dibujar."""
    man, X, fs = load(rec_dir)
    metas = man.get("channels", [])
    ki = next((i for i, c in enumerate(metas) if _is_kph(c)), None)
    ci = next((i for i, c in enumerate(metas) if disp_name(c.get("name", "")) == label), None)
    if ki is None or ci is None:
        return {}
    revs_t, rpm = _rev_table(pulses(X[ki], fs), fs)
    if len(revs_t) < revs + 2:
        return {}
    k, unit = _scale(metas[ci])
    x = (X[ci] - np.mean(X[ci])) * k
    t = revs_t[:, 0] / fs
    span = float(rpm.max() - rpm.min())
    step = max(span / max(n_spectra - 10, 1), 25.0)
    picks = [i for (tt, rr) in nav_samples(t, rpm, step_rpm=step, steady_s=max(2.0, (t[-1] - t[0]) / n_spectra))
             for i in [int(np.argmin(np.abs(t - tt)))]]
    # ventana por espectro: ≥ `revs` vueltas y ≥ ~0.6 s, para resolver bien la
    # subsíncrona (16 vueltas a 9 000 rpm = 0.1 s → bloques de ~570 cpm; ahora ~100).
    def _nrev(i):
        f1 = float(rpm[i]) / 60.0
        return int(max(revs, np.ceil(0.6 * f1)))
    picks = sorted(set(i for i in picks if i + _nrev(i) < len(revs_t)))
    if len(picks) > n_spectra:
        picks = [picks[j] for j in np.linspace(0, len(picks) - 1, n_spectra).astype(int)]
    fmax = float(fmax_cpm) if fmax_cpm else min(fs / 2.56 * 60.0, 4.0 * float(rpm.max()))
    grid = np.linspace(0.0, fmax, n_bins)
    rows, rr, tt = [], [], []
    for i in picks:
        a, b = int(revs_t[i, 0]), int(revs_t[i + _nrev(i), 0])
        seg = x[a:b] - np.mean(x[a:b])
        if seg.size < 64:
            continue
        w = np.hanning(seg.size)
        mag = np.abs(np.fft.rfft(seg * w)) / (w.sum() / 2.0) * 2.0      # pp
        fr = np.fft.rfftfreq(seg.size, 1.0 / fs) * 60.0
        # máximo por bin (no interpolar) para no perder picos estrechos
        idx = np.clip(np.searchsorted(grid, fr), 0, n_bins - 1)
        g = np.zeros(n_bins)
        np.maximum.at(g, idx, mag)
        rows.append(g); rr.append(float(np.mean(rpm[i:i + _nrev(i)]))); tt.append(float(t[i]))
    if not rows:
        return {}
    A, R, T = np.vstack(rows), np.asarray(rr), np.asarray(tt)
    # Estado estable: todos los espectros a la MISMA velocidad se apilaban encima uno
    # de otro. Se promedian en UN renglón (componentes estables, p.ej. subsíncrona).
    top = R >= float(R.max()) * 0.995
    if top.sum() > 1:
        keep = ~top
        A = np.vstack([A[keep], A[top].mean(0)])
        T = np.concatenate([T[keep], [float(T[top].mean())]])
        R = np.concatenate([R[keep], [float(R[top].mean())]])
    return {"rpm": R, "t": T, "cpm": grid, "amp": A, "unit": unit, "steady_avg": int(top.sum())}


def steady_subsync(rec_dir: str, label: str, block_revs: int = 64,
                   top_frac: float = 0.98) -> Dict[str, Any]:
    """Subsíncrona del canal `label` en TODO el estado estable, por bloques de
    `block_revs` vueltas (curso p.351–362: el whip es una frecuencia FIJA que puede
    ir a ráfagas; una sola muestra de 32 vueltas no lo ve). Devuelve por bloque:
    t, rpm, sub_cpm, sub_amp (pico 0.15X–0.90X) y x1_amp, en la unidad de la sonda (pp)."""
    man, X, fs = load(rec_dir)
    metas = man.get("channels", [])
    ki = next((i for i, c in enumerate(metas) if _is_kph(c)), None)
    ci = next((i for i, c in enumerate(metas) if disp_name(c.get("name", "")) == label), None)
    if ki is None or ci is None:
        return {}
    revs_t, rpm = _rev_table(pulses(X[ki], fs), fs)
    if len(revs_t) < block_revs + 2:
        return {}
    k, unit = _scale(metas[ci])
    x = X[ci] * k
    st_idx = np.where(rpm >= top_frac * float(rpm.max()))[0]
    out = {"t": [], "rpm": [], "sub_cpm": [], "sub_amp": [], "x1_amp": [], "floor": [], "unit": unit,
           "near_cpm": [], "near_amp": [], "near_floor": []}
    if st_idx.size < block_revs:
        return out
    j0, j1 = int(st_idx[0]), int(st_idx[-1])
    for j in range(j0, j1 - block_revs + 1, block_revs):
        if not np.all(rpm[j:j + block_revs] >= top_frac * float(rpm.max())):
            continue
        a, b = int(revs_t[j, 0]), int(revs_t[j + block_revs - 1, 1])
        seg = x[a:b] - np.mean(x[a:b])
        if seg.size < 256:
            continue
        w = np.hanning(seg.size)
        mag = np.abs(np.fft.rfft(seg * w)) / (w.sum() / 2.0) * 2.0        # pp
        fr = np.fft.rfftfreq(seg.size, 1.0 / fs) * 60.0
        r = float(np.mean(rpm[j:j + block_revs]))
        m = (fr >= 0.15 * r) & (fr <= 0.90 * r)
        if not np.any(m):
            continue
        ks = int(np.argmax(np.where(m, mag, 0.0)))
        k1 = int(np.argmin(np.abs(fr - r)))
        # Banda lateral: una subsíncrona f modula al 1X y aparece su imagen en 1X − f
        # (RK-SIGA-01 10 000 rpm: 2911+7082 = 9993 = 1X). Si el pico está sobre 0.5X y
        # existe su espejo, la fundamental es la BAJA.
        if fr[ks] > 0.5 * r:
            km = int(np.argmin(np.abs(fr - (r - fr[ks]))))
            lo_, hi_ = max(0, km - 2), min(mag.size, km + 3)
            kmm = lo_ + int(np.argmax(mag[lo_:hi_]))
            if mag[kmm] >= 0.3 * mag[ks] and fr[kmm] >= 0.15 * r:
                ks = kmm
        out["t"].append(float(revs_t[j, 0] / fs))
        out["rpm"].append(r)
        out["sub_cpm"].append(float(fr[ks]))
        out["sub_amp"].append(float(mag[ks]))
        out["x1_amp"].append(float(mag[max(0, k1 - 2):k1 + 3].max()))
        out["floor"].append(float(np.median(mag[m])))          # piso de ruido de la banda
        # Casi sincrónica NO entera (0.60X … 1X − 3 bins): pieza que gira con el eje pero
        # desliza (buje en su alojamiento, acople, correa). RK-SIGA-01 07:54: 0.82→0.87X.
        mn = (fr >= 0.60 * r) & (fr <= (1.0 - 3.0 / block_revs) * r)
        if np.any(mn):
            kn = int(np.argmax(np.where(mn, mag, 0.0)))
            out["near_cpm"].append(float(fr[kn]))
            out["near_amp"].append(float(mag[kn]))
            out["near_floor"].append(float(np.median(mag[mn])))
        else:
            out["near_cpm"].append(float("nan"))
            out["near_amp"].append(0.0)
            out["near_floor"].append(0.0)
    return out
