"""
core/remote_monitoring/field_views.py
=====================================

Cálculos de las vistas de análisis del módulo de campo (Watermelon
Rotordynamics): forma de onda por vueltas, filtros Direct / 1X / 2X, span del
espectro por órdenes, escala de órbita y buffer de tendencias por canal.

Numpy puro, sin Qt → testeable. La GUI (native/watermelon_field.py) solo dibuja.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Etiquetas
# ---------------------------------------------------------------------------


def disp(name: str) -> str:
    """Etiqueta de display: '1Y_D' → '1YD' (en datos con underscore, en pantalla sin)."""
    return (name or "").replace("_", "")


# ---------------------------------------------------------------------------
# Filtros
# ---------------------------------------------------------------------------

FILTERS = ["Direct", "1X", "2X", "Sin filtro"]


def _fft_mask(x: np.ndarray, fs: float, keep) -> np.ndarray:
    """Filtro por FFT con relleno ESPEJO en ambos extremos: sin él, las vueltas del
    final del buffer (las que se dibujan) salían con 'ringing' de borde."""
    n = x.size
    pad = min(n - 1, max(8, n // 4))
    xp = np.pad(x, pad, mode="reflect")
    X = np.fft.rfft(xp)
    fr = np.fft.rfftfreq(xp.size, 1.0 / fs)
    X[~keep(fr)] = 0.0
    return np.fft.irfft(X, n=xp.size)[pad:pad + n]


def band_filter(x: np.ndarray, fs: float, fmin: float, fmax: float) -> np.ndarray:
    """Pasa-banda por FFT a [fmin, fmax] Hz (0 = sin ese extremo)."""
    x = np.asarray(x, float)
    if x.size < 8 or (fmin <= 0 and fmax <= 0):
        return x
    lo = fmin if fmin > 0 else -1.0
    hi = fmax if fmax > 0 else float("inf")
    return _fft_mask(x, fs, lambda fr: (fr >= lo) & (fr <= hi))


def _sync_order(x: np.ndarray, pulses: Sequence[int], order: float,
                avg_revs: int = 8) -> Optional[np.ndarray]:
    """1X/2X SINCRÓNICO al keyphasor (Bently): por cada vuelta (pulso a pulso) toma el
    bin de DFT de esa vuelta a su PROPIA velocidad → amplitud y fase exactas aunque
    la máquina esté arrancando/parando. Antes/después de los pulsos extiende la
    primera/última vuelta. None si no hay ≥ 2 pulsos válidos."""
    n = x.size
    p = np.unique(np.asarray([int(v) for v in pulses if 0 <= int(v) < n], int))
    if p.size < 2:
        return None
    lens = np.diff(p)
    if np.any(lens < 4):
        return None
    idx = np.arange(p[0], p[-1])
    r = np.searchsorted(p, idx, side="right") - 1          # vuelta de cada muestra
    th = 2.0 * np.pi * order * (idx - p[r]) / lens[r]
    xs = x[idx]
    a = 2.0 * np.add.reduceat(xs * np.cos(th), lens.cumsum() - lens) / lens
    b = 2.0 * np.add.reduceat(xs * np.sin(th), lens.cumsum() - lens) / lens
    # Promedio VECTORIAL de `avg_revs` vueltas (centrado): una vuelta sola trae ruido
    # no sincrónico (±25 % en el rotor kit); 8 vueltas siguen bien un arranque.
    k = int(min(avg_revs, a.size))
    if k > 1:
        win = np.ones(k)
        norm = np.convolve(np.ones(a.size), win, mode="same")
        a = np.convolve(a, win, mode="same") / norm
        b = np.convolve(b, win, mode="same") / norm
    y = np.zeros_like(x)
    y[idx] = a[r] * np.cos(th) + b[r] * np.sin(th)
    if p[0] > 0:                                           # antes del 1er pulso
        t0 = 2.0 * np.pi * order * (np.arange(p[0]) - p[0]) / lens[0]
        y[:p[0]] = a[0] * np.cos(t0) + b[0] * np.sin(t0)
    if p[-1] < n:                                          # después del último
        t1 = 2.0 * np.pi * order * (np.arange(p[-1], n) - p[-1]) / lens[-1]
        y[p[-1]:] = a[-1] * np.cos(t1) + b[-1] * np.sin(t1)
    return y


def order_filter(x: np.ndarray, fs: float, f1: Optional[float], order: float,
                 rel_bw: float = 0.15, pulses: Optional[Sequence[int]] = None) -> np.ndarray:
    """Filtro de orden (1X, 2X…) = onda/órbita '1X filtrada' de Bently.

    Con pulsos de keyphasor: sincrónico vuelta a vuelta (exacto en arranques y sin
    depender de la precisión de las rpm). Sin pulsos: senoidal de mínimos cuadrados
    a order·f1 con la frecuencia AFINADA ±1 % (un error de 0.3 % en rpm sobre varios
    segundos desfasaba el ajuste y la amplitud caía a ~20 %). Sin velocidad → ceros.
    (rel_bw se conserva por compatibilidad.)"""
    x = np.asarray(x, float)
    if x.size < 8:
        return np.zeros_like(x)
    if pulses is not None:
        y = _sync_order(x - x.mean(), pulses, order)
        if y is not None:
            return y
    if not f1:
        return np.zeros_like(x)
    t = np.arange(x.size) / fs
    xc = x - x.mean()

    def _fit(f):
        w = 2.0 * np.pi * f
        A = np.column_stack([np.cos(w * t), np.sin(w * t), np.ones_like(t)])
        coef, *_ = np.linalg.lstsq(A, xc, rcond=None)
        return A[:, :2] @ coef[:2], float(np.hypot(coef[0], coef[1]))

    f0 = order * f1
    # malla gruesa ±1 % y luego fina alrededor del mejor (amplitud máxima = frecuencia real)
    best = max(np.linspace(f0 * 0.99, f0 * 1.01, 41), key=lambda f: _fit(f)[1])
    step = f0 * 0.02 / 40
    best = max(np.linspace(best - step, best + step, 11), key=lambda f: _fit(f)[1])
    return _fit(best)[0]


def apply_filter(x: np.ndarray, fs: float, f1: Optional[float], mode: str,
                 band: Tuple[float, float] = (0.0, 0.0),
                 pulses: Optional[Sequence[int]] = None) -> np.ndarray:
    """mode: 'Direct' (banda de medición del canal) · '1X' · '2X' · 'Sin filtro'."""
    x = np.asarray(x, float) - float(np.mean(x)) if np.size(x) else np.asarray(x, float)
    if mode == "1X":
        return order_filter(x, fs, f1, 1.0, pulses=pulses)
    if mode == "2X":
        return order_filter(x, fs, f1, 2.0, pulses=pulses)
    if mode == "Direct":
        return band_filter(x, fs, band[0], band[1])
    return x


# ---------------------------------------------------------------------------
# Forma de onda por vueltas
# ---------------------------------------------------------------------------


def wave_window(n: int, fs: float, f1: Optional[float], revs: int = 4,
                pulses: Optional[Sequence[int]] = None,
                fallback_s: float = 0.1) -> Tuple[int, int]:
    """(inicio, fin) de la ventana a dibujar: `revs` vueltas que ARRANCAN en un
    pulso del keyphasor (estilo Bently: la onda empieza en la referencia). Usa
    las últimas vueltas completas del buffer. Sin velocidad → últimos fallback_s."""
    if n <= 0:
        return 0, 0
    if pulses is not None and len(pulses) > revs:
        p = np.asarray(pulses, int)
        p = p[(p >= 0) & (p < n)]
        if len(p) > revs:
            a, b = int(p[-revs - 1]), int(p[-1])
            if b > a:
                return a, b
    if f1:
        m = int(round(revs * fs / f1))
        m = max(8, min(n, m))
        return n - m, n
    m = max(8, min(n, int(fallback_s * fs)))
    return n - m, n


# ---------------------------------------------------------------------------
# Espectro
# ---------------------------------------------------------------------------

SPANS = ["10X", "20X", "50X", "Fmax de Acquisition"]


def spectrum(x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """FFT con ventana Hanning, amplitud 0-pk calibrada."""
    x = np.asarray(x, float)
    x = x - x.mean()
    w = np.hanning(len(x))
    mag = np.abs(np.fft.rfft(x * w)) / (np.sum(w) / 2)
    return np.fft.rfftfreq(len(x), 1.0 / fs), mag


def span_hz(mode: str, f1: Optional[float], fs: float, cfg_fmax: float = 0.0) -> float:
    """Fmax a mostrar. Por órdenes ('10X'…) sigue la velocidad REAL (a 1015 rpm,
    10X = 169 Hz → 1X y 2X se leen; con 1000 Hz fijos quedaban aplastados a la
    izquierda). Sin velocidad o 'Fmax de Acquisition' → Fmax configurado. Nunca
    pasa del límite útil fs/2.56."""
    top = fs / 2.56
    if mode.endswith("X") and f1:
        try:
            n = float(mode[:-1])
        except ValueError:
            n = 10.0
        return float(min(top, max(10.0, n * f1)))
    if cfg_fmax and cfg_fmax > 0:
        return float(min(top, cfg_fmax))
    return float(min(top, 1000.0))


def order_amps(fr: np.ndarray, mag: np.ndarray, f1: Optional[float], n: int = 10,
               k: float = 1.0) -> List[Tuple[int, float]]:
    """[(orden, amplitud en la convención del sensor)] para 1X..nX (pico ±10 %)."""
    out = []
    if not f1:
        return out
    for o in range(1, n + 1):
        b = (fr >= o * f1 * 0.9) & (fr <= o * f1 * 1.1)
        out.append((o, float(mag[b].max()) * k if b.any() else 0.0))
    return out


# ---------------------------------------------------------------------------
# Órbita
# ---------------------------------------------------------------------------


def nice_radius(r: float) -> float:
    """Radio 'redondo' ≥ r para el anillo de escala de la órbita (1-2-5)."""
    if not r or r <= 0 or not math.isfinite(r):
        return 1.0
    e = math.floor(math.log10(r))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        v = m * 10 ** e
        if v >= r:
            return v
    return 10 ** (e + 1)


def split_revs(x: np.ndarray, pulses: Optional[Sequence[int]], max_revs: int = 8
               ) -> List[Tuple[int, int]]:
    """Tramos (a, b) de las últimas vueltas completas pulso a pulso."""
    if pulses is None or len(pulses) < 2:
        return []
    p = [int(v) for v in pulses if 0 <= int(v) < len(x)]
    segs = [(a, b) for a, b in zip(p[:-1], p[1:]) if b - a >= 8]
    return segs[-max_revs:]


# ---------------------------------------------------------------------------
# Tendencias por canal
# ---------------------------------------------------------------------------

TREND_VARS = [("direct", "Direct"), ("a1", "1X amplitud"), ("p1", "1X fase"),
              ("a2", "2X amplitud"), ("gap", "Gap (V)"), ("rpm", "Velocidad (rpm)")]


class TrendBuffer:
    """Histórico por canal y variable (Direct, 1X, fase, 2X, gap, rpm).

    Descarta los primeros `warmup_s` segundos de cada adquisición: el buffer recién
    arrancado mezcla ceros/bias y daba un pico falso (ej. 50 mil) en la tendencia."""

    def __init__(self, warmup_s: float = 4.0, max_points: int = 20000):
        self.warmup_s = warmup_s
        self.max_points = max_points
        self.t: List[float] = []
        self.v: Dict[str, Dict[str, List[float]]] = {}
        self._t0: Optional[float] = None

    def start(self, now: float) -> None:
        """Marca el inicio de una adquisición (reinicia el periodo de calentamiento)."""
        self._t0 = now

    def add(self, now: float, per_channel: Dict[str, Dict[str, float]]) -> bool:
        if self._t0 is None:
            self._t0 = now
        if now - self._t0 < self.warmup_s:
            return False
        self.t.append(now)
        n = len(self.t)
        for ch, vals in per_channel.items():
            d = self.v.setdefault(ch, {})
            for key, _lbl in TREND_VARS:
                lst = d.setdefault(key, [])
                while len(lst) < n - 1:            # canal nuevo: rellenar con NaN
                    lst.append(float("nan"))
                lst.append(float(vals.get(key, float("nan"))))
        if n > self.max_points:
            cut = n - self.max_points
            self.t = self.t[cut:]
            for d in self.v.values():
                for key in d:
                    d[key] = d[key][cut:]
        return True

    def series(self, ch: str, key: str) -> Tuple[np.ndarray, np.ndarray]:
        y = self.v.get(ch, {}).get(key, [])
        m = min(len(self.t), len(y))
        return np.asarray(self.t[-m:] if m else [], float), np.asarray(y[-m:] if m else [], float)

    def last(self, ch: str, key: str, n: int) -> List[float]:
        y = self.v.get(ch, {}).get(key, [])
        return [float(v) for v in y[-n:]]
