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


def order_filter(x: np.ndarray, fs: float, f1: Optional[float], order: float,
                 rel_bw: float = 0.15) -> np.ndarray:
    """Filtro de orden (1X, 2X…) = la senoidal a order·f1 que mejor ajusta la señal
    (mínimos cuadrados). Es la onda/órbita '1X filtrada' de Bently: amplitud y fase
    exactas, sin fuga de los bordes. Sin velocidad devuelve ceros. (rel_bw se
    conserva por compatibilidad.)"""
    x = np.asarray(x, float)
    if not f1 or x.size < 8:
        return np.zeros_like(x)
    t = np.arange(x.size) / fs
    w = 2.0 * np.pi * order * f1
    A = np.column_stack([np.cos(w * t), np.sin(w * t), np.ones_like(t)])
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    return A[:, :2] @ coef[:2]


def apply_filter(x: np.ndarray, fs: float, f1: Optional[float], mode: str,
                 band: Tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """mode: 'Direct' (banda de medición del canal) · '1X' · '2X' · 'Sin filtro'."""
    x = np.asarray(x, float) - float(np.mean(x)) if np.size(x) else np.asarray(x, float)
    if mode == "1X":
        return order_filter(x, fs, f1, 1.0)
    if mode == "2X":
        return order_filter(x, fs, f1, 2.0)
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
