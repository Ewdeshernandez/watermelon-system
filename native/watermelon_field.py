"""
Watermelon Rotordynamics — módulo NATIVO industrial de adquisición y monitoreo
======================================================================

App de escritorio (PySide6 + pyqtgraph): menú, barra de herramientas, pestañas
(Configuración · Monitoreo · Tabular · Espectro) y barra de estado — estilo
estación de análisis conforme a norma (API 670/ISO), abierta y con nube. Reusa el motor de
core/remote_monitoring. Tiempo real nativo, sin navegador.

Correr:
    python native/watermelon_field.py --sim          # demo (Mac/dev)
    python native/watermelon_field.py --sens 100 --fs 5120   # NI real (Windows)
"""
from __future__ import annotations

import argparse
import html
import os
import sys
import threading

import numpy as np

__version__ = "0.11.38"   # debe coincidir con el tag field-vX.Y.Z del release (auto-update)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.remote_monitoring.agent import AcqAgent
from core.remote_monitoring.stream_source import (ChannelConfig, StreamConfig,
                                                  SimulatedStreamSource, is_keyphasor_channel)

# --- Paleta instrumento CAMPO: tema OSCURO sala-control (paridad con el mockup) ---
# Nota: pg.setConfigOptions(background=PANEL,...) → todos los plots pyqtgraph
# toman PANEL como fondo, así que voltear estas constantes oscurece también los plots.
BG = "#0a1016"       # fondo app (navy casi negro)
PANEL = "#111f2e"    # paneles / plots
PANEL2 = "#15273a"   # hover / panel elevado
LINE = "#1f344a"     # bordes / grid
INK = "#e8f0f8"      # texto principal (claro)
MUTE = "#8aa0b6"     # texto secundario
ACC = "#2f84c4"      # acento azul acero (selección/hover); la marca verde vive en el melón
NAVY = "#132436"     # chrome (menú/toolbar/status) = navy instrumento
BLUE = "#2f84c4"
CORN = "#34c6e8"     # traza primaria (cyan)
AMBER = "#e6b93f"    # traza secundaria (ámbar) para fase/espectro
GREEN = "#27c08a"    # órbita / zona OK
REDL = "#ec4b52"     # 1X / peligro
KPH = "#4a90d9"      # puntos keyphasor (azul visible sobre oscuro)
# Colores por TIPO de sensor (idénticos a la web: bolitas de la sección)
SENSOR_COLORS = {"prox": "#8b5cf6", "vel": "#22b8cf", "accel": "#ef4444", "keyphasor": "#f59e0b"}
SENSOR_LABELS = {"prox": "Proximity", "vel": "Velocity", "accel": "Accelerometer", "keyphasor": "Keyphasor"}


def _asset_path(rel: str) -> str:
    """Ruta a un asset tanto en dev como en el .exe (PyInstaller _MEIPASS)."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, rel)


_LOGO_URI_CACHE = {}


def _logo_data_uri() -> str:
    """Logo Watermelon como data URI (base64) para incrustar en el HTML del reporte.
    Cachea el resultado; devuelve '' si no se encuentra el asset."""
    if "uri" in _LOGO_URI_CACHE:
        return _LOGO_URI_CACHE["uri"]
    uri = ""
    try:
        import base64
        for rel in ("assets/watermelon_logo.png", "watermelon_logo.png"):
            p = _asset_path(rel)
            if os.path.exists(p):
                with open(p, "rb") as f:
                    uri = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
                break
    except Exception:  # noqa: BLE001
        uri = ""
    _LOGO_URI_CACHE["uri"] = uri
    return uri


def _yx_sort_key(name: str):
    """Orden canónico de sondas: por cojinete y dentro de cada cojinete Y antes que X
    (convención Bently: Y = CH1, X = CH2). Acepta '1YD', '1Y_D', '2YA', '2Y_A'.
    Sensores sin número de cojinete van al final, en su orden original."""
    import re as _re
    m = _re.match(r"\s*(\d+)\s*_?\s*([A-Za-z])", name or "")
    if not m:
        return (1, 0, 2, "")
    ax = m.group(2).upper()
    return (0, int(m.group(1)), {"Y": 0, "V": 0, "X": 1, "H": 1}.get(ax, 2), (name or "").upper())


def real_stream_config(m, cfg, chassis: str):
    """StreamConfig de una máquina del formulario para el hardware real: chasis +
    rango de voltaje por canal (en DC el bias de la sonda suma al rango; ±5 V
    saturaría el gap ~-9.5 V; el driver coacciona al rango válido del módulo)."""
    cfg.chassis_name = chassis or "cDAQ1"
    for ch, s in zip(cfg.channels, m.sensors):
        if (ch.coupling or "").upper() == "DC":
            bias = abs(float(getattr(s, "gap", 0.0) or 0.0))
            floor = 16.0 if getattr(s, "kind", "") in ("prox", "keyphasor") else 5.0
            ch.voltage_range = max(floor, bias * 1.5 + 2.0)
    return cfg


def _cb_last() -> int:
    """Último paso de la configuración (Summary) — definido en config_bridge.STEPS."""
    from core.remote_monitoring.config_bridge import LAST_STEP
    return LAST_STEP


def build_agent(args) -> AcqAgent:
    from core.remote_monitoring.ni_stream_source import NIStreamSource
    # Máquina simulada editable (archivo JSON de la biblioteca) — v0.4
    if getattr(args, "machine_file", ""):
        from core.remote_monitoring.sim_machine import SimMachine, live_instance_id
        m = SimMachine.load(args.machine_file)
        _iid = live_instance_id(m)         # mismo id que Live (no el nombre tal cual)
        args.fs = m.fs                     # la máquina manda el muestreo
        args.machine = m.name
        cfg = m.to_stream_config()
        if args.sim:                       # solo si la app se abrió en modo prueba (--sim)
            return AcqAgent(SimulatedStreamSource(cfg), instance_id=_iid)
        # HARDWARE REAL (regla: nunca simular en silencio). Antes "Apply & measure" y
        # abrir una máquina guardada rearmaban SIEMPRE una fuente simulada.
        return AcqAgent(NIStreamSource(real_stream_config(m, cfg, args.chassis)), instance_id=_iid)

    # Banco de pruebas: escenario sim con nombre (proximidad/accel/velocidad/faults)
    if getattr(args, "scenario", ""):
        from core.remote_monitoring.sim_scenarios import build_scenario
        cfg = build_scenario(args.scenario, fs=args.fs)
        return AcqAgent(SimulatedStreamSource(cfg), instance_id=args.machine)

    idxs = [int(x) for x in args.chans.split(",") if x.strip() != ""]
    names = [s.strip() for s in args.names.split(",")]
    coup = "DC" if args.prox else "IEPE"
    units = "mil pp" if args.prox else "g rms"
    chans = []
    for k, i in enumerate(idxs):
        # --chans = número de BNC (1..32), MISMA convención que --kph-bnc.
        # (Antes sumaba +1 asumiendo 0-based → corría los radiales un BNC: 1Y
        #  caía en la sonda de 1X y 1X en un BNC vacío → "solo lee 1Y".)
        chans.append(ChannelConfig(name=names[k] if k < len(names) else f"CH{i}", coupling=coup,
                                   sensitivity_mv_per_eu=args.sens, bnc_port=i, units=units))
    if args.kph_bnc:
        chans.append(ChannelConfig(name="KPH", coupling="DC", sensitivity_mv_per_eu=1.0,
                                   bnc_port=args.kph_bnc, units="pulses/rev"))
    cfg = StreamConfig(sample_rate_hz=args.fs, channels=chans, block_seconds=0.1,
                       buffer_seconds=4.0, rpm=args.rpm, chassis_name=args.chassis,
                       defect=(getattr(args, "defect", "") or "none"))
    if args.sim or getattr(args, "defect", ""):
        source = SimulatedStreamSource(cfg)
    else:
        source = NIStreamSource(cfg)
    return AcqAgent(source, instance_id=args.machine)


def _spectrum(x, fs):
    x = x - np.mean(x)
    w = np.hanning(len(x))
    mag = np.abs(np.fft.rfft(x * w)) / (np.sum(w) / 2)
    return np.fft.rfftfreq(len(x), 1.0 / fs), mag


def _bode_clean(rr, am, ph):
    """Limpia una curva de Bode (rpm, amp, fase): ordena por rpm, descarta
    no-finitos, amplitud nula (vectores que 'vuelven a 0') y rpm FANTASMA muy
    por encima del grueso (keyphasor que alguna vez contó de más)."""
    rr = np.asarray(rr, float); am = np.asarray(am, float); ph = np.asarray(ph, float)
    if rr.size == 0:
        return rr, am, ph
    o = np.argsort(rr); rr, am, ph = rr[o], am[o], ph[o]
    good = np.isfinite(rr) & np.isfinite(am) & np.isfinite(ph) & (am > 1e-6)
    rr, am, ph = rr[good], am[good], ph[good]
    if rr.size >= 4:
        hi = float(np.percentile(rr, 95)) * 1.25 + 50.0     # tope anti-fantasma
        m = rr <= hi
        rr, am, ph = rr[m], am[m], ph[m]
    return rr, am, ph


def _phase_unwrap(ph):
    """Fase en grados desenrollada (continua) → línea sin saltos 0/360."""
    ph = np.asarray(ph, float)
    if ph.size == 0:
        return ph
    return np.degrees(np.unwrap(np.radians(ph)))


def _orbit_sync_avg(X, Y, pulses, n=256):
    """Órbita síncrona PROMEDIADA al keyphasor: parte el buffer en vueltas (pulso a
    pulso), remuestrea cada una a n puntos angulares y las PROMEDIA → un lazo limpio.
    Quita el ruido y todo lo NO síncrono (whirl, banda ancha); preserva 1X/2X/3X.
    Es la órbita 'compensada/sampleada' de Bently — igual a la que dibuja la web, en
    vez del spaghetti de 8 vueltas crudas superpuestas. Devuelve (Xavg, Yavg) con el
    lazo cerrado, o None si no hay pulsos útiles."""
    if pulses is None or len(pulses) < 3:
        return None
    pulses = np.asarray(pulses, int)
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    base = np.linspace(0.0, 1.0, n, endpoint=False)
    accX = np.zeros(n); accY = np.zeros(n); k = 0
    for a, b in zip(pulses[:-1], pulses[1:]):
        if b - a < 8 or b > X.size:
            continue
        t = np.linspace(0.0, 1.0, b - a, endpoint=False)
        accX += np.interp(base, t, X[a:b])
        accY += np.interp(base, t, Y[a:b])
        k += 1
    if k == 0:
        return None
    ax = accX / k; ay = accY / k
    return np.append(ax, ax[0]), np.append(ay, ay[0])      # cerrar el lazo


def _band_filter(x, fs, fmin, fmax):
    """Filtra la señal a la banda de medición [fmin, fmax] (Hz) por FFT: HP saca
    deriva DC/runout térmico, LP saca el 'grass' de alta frecuencia que una sonda
    no ve como movimiento real. fmin/fmax = 0 → sin ese extremo. El Direct/overall
    se mide sobre esta señal filtrada (convención API 670 / ISO 20816 = System1)."""
    x = np.asarray(x, float)
    if x.size < 8 or (fmin <= 0 and fmax <= 0):
        return x
    X = np.fft.rfft(x)
    fr = np.fft.rfftfreq(x.size, 1.0 / fs)
    if fmin > 0:
        X[fr < fmin] = 0.0
    if fmax > 0:
        X[fr > fmax] = 0.0
    return np.fft.irfft(X, n=x.size)


def _despike(y, win=3):
    """Mediana móvil corta → mata picos AISLADOS de 1 punto (vectores malos del
    run-up rápido) sin aplastar la resonancia (que es ancha, varios puntos). No
    desplaza la curva."""
    y = np.asarray(y, float); n = y.size
    if n < win or win < 3:
        return y
    h = win // 2; out = y.copy()
    for i in range(h, n - h):
        out[i] = np.median(y[i - h:i + h + 1])
    return out


def _vsmooth(am, ph_deg, win=5):
    """Suaviza el vector 1X en el plano COMPLEJO (promedio móvil de parte real/imag)
    → espiral de polar limpia tipo System1, sin romper la fase por el wrap 0/360."""
    am = np.asarray(am, float); ph = np.radians(np.asarray(ph_deg, float))
    c = am * np.exp(1j * ph)
    if c.size < win or win < 2:
        return am, np.asarray(ph_deg, float)
    kern = np.ones(win) / win
    cs = np.convolve(c.real, kern, mode="same") + 1j * np.convolve(c.imag, kern, mode="same")
    return np.abs(cs), np.degrees(np.angle(cs)) % 360.0


def _vsub_arr(amp, ph_deg, ramp, rph_deg):
    """Resta vectorial (compensación slow-roll / runout, API 670): a cada vector
    (amp∠fase) le resta el vector de runout (ramp∠rph). amp/ph en 0-pk y grados,
    misma convención que one_x_sync/_sync_1x. Devuelve (amp, fase[0,360))."""
    a = np.asarray(amp, float) * np.exp(1j * np.radians(np.asarray(ph_deg, float)))
    b = float(ramp) * np.exp(1j * np.radians(float(rph_deg)))
    c = a - b
    return np.abs(c), np.degrees(np.angle(c)) % 360.0


def _stylesheet(scale: float = 1.0) -> str:
    # Todas las tipografías/paddings derivan de `scale` → la UI se ajusta al tamaño
    # de pantalla (auto) o a la escala que elija el usuario (menú View → UI scale).
    f = max(10, round(13 * scale))          # texto base
    ft = max(11, round(13 * scale))         # pestañas / botones
    fh = max(9, round(11 * scale))          # encabezados de tabla
    pv = max(4, round(7 * scale)); ph = max(6, round(14 * scale))
    return f"""
    QMainWindow, QDialog {{ background: {BG}; }}
    QWidget {{ background: {BG}; color: {INK};
        font-family: 'IBM Plex Sans', 'Segoe UI', 'Inter', Arial, sans-serif; font-size: {f}px; }}
    QLabel {{ background: transparent; color: {INK}; }}
    QMenuBar {{ background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
        stop:0 #16293d, stop:1 #0e1a28); color: #cfe0f0; padding: 3px 8px; font-weight: 700; }}
    QMenuBar::item {{ padding: 6px 14px; background: transparent; color: #cfe0f0; border-radius: 7px; }}
    QMenuBar::item:selected {{ background: rgba(255,255,255,0.12); color: #ffffff; }}
    QMenuBar::item:pressed {{ background: rgba(0,0,0,0.30); color: #ffffff; }}
    QMenu {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px;
        color: {INK}; padding: 7px; }}
    QMenu::item {{ padding: 9px 24px 9px 18px; border-radius: 8px; margin: 1px 3px;
        font-weight: 600; color: {INK}; }}
    QMenu::item:selected {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
        stop:0 #2f84c4, stop:1 #1c5a8a); color: #ffffff; }}
    QMenu::item:disabled {{ color: {MUTE}; }}
    QMenu::separator {{ height: 1px; background: {LINE}; margin: 7px 12px; }}
    QMenu::icon {{ padding-left: 8px; }}
    QToolBar {{ background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
        stop:0 #16293d, stop:1 #0e1a28); spacing: 7px; padding: 8px 12px;
        border-bottom: 1px solid {LINE}; }}
    QToolBar::separator {{ background: rgba(255,255,255,0.18); width: 1px; margin: 5px 7px; }}
    /* Cada acción como CHIP visible (estilo estación de análisis) — el nombre
       nunca se pierde sobre el fondo oscuro. */
    QToolBar QToolButton {{ color: #eaf1fb; background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.14); padding: {pv}px {ph}px;
        border-radius: 8px; font-weight: 700; font-size: {ft}px; }}
    QToolBar QToolButton:hover {{ background: {ACC}; border-color: {ACC}; color: white; }}
    QToolBar QToolButton:pressed {{ background: {KPH}; border-color: {KPH}; }}
    QToolBar QToolButton:disabled {{ color: #6f7f9c;
        background: rgba(255,255,255,0.03); border-color: rgba(255,255,255,0.06); }}
    QTabWidget::pane {{ border: 1px solid {LINE}; background: {PANEL};
        border-radius: 8px; top: -1px; }}
    QTabBar {{ qproperty-drawBase: 0; }}
    QTabBar::tab {{ background: transparent; color: {MUTE}; padding: 9px 20px;
        margin-right: 3px; border: none; font-weight: 600; font-size: {ft}px;
        border-top-left-radius: 7px; border-top-right-radius: 7px; }}
    QTabBar::tab:hover {{ color: {INK}; background: {PANEL}; }}
    QTabBar::tab:selected {{ background: {PANEL}; color: {ACC};
        border-bottom: 2px solid {ACC}; }}
    QStatusBar {{ background: {NAVY}; color: #b7c6de; border-top: 1px solid {NAVY}; }}
    QStatusBar QLabel {{ color: #b7c6de; padding: 2px 8px; }}
    QPushButton {{ background: {PANEL2}; color: {INK}; border: 1px solid {LINE};
        padding: 7px 15px; border-radius: 7px; font-weight: 600; }}
    QPushButton:hover {{ background: {ACC}; color: white; border-color: {ACC}; }}
    QPushButton:disabled {{ background: {PANEL}; color: {MUTE}; }}
    QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{ background: {PANEL};
        color: {INK}; border: 1px solid {LINE}; border-radius: 6px; padding: 5px 8px;
        selection-background-color: {ACC}; selection-color: white; }}
    QComboBox:hover, QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
        border-color: {ACC}; }}
    QComboBox QAbstractItemView {{ background: {PANEL}; color: {INK};
        selection-background-color: {ACC}; selection-color: white;
        border: 1px solid {LINE}; }}
    QComboBox::drop-down {{ border: none; width: 20px; }}
    /* Flechas ▲▼ de los spinbox: al estilar el QSpinBox por hoja de estilo, Qt deja
       los botones sin ancho (no se pueden clickear). Se les da geometría explícita. */
    QSpinBox {{ padding-right: 20px; }}
    QDoubleSpinBox {{ padding-right: 20px; }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border; subcontrol-position: top right; width: 18px;
        border-left: 1px solid {LINE}; border-top-right-radius: 6px; background: {PANEL2}; }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border; subcontrol-position: bottom right; width: 18px;
        border-left: 1px solid {LINE}; border-bottom-right-radius: 6px; background: {PANEL2}; }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: {ACC}; }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ width: 9px; height: 9px; }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ width: 9px; height: 9px; }}
    QTableWidget {{ background: {PANEL}; color: {INK}; gridline-color: {LINE};
        border: 1px solid {LINE}; border-radius: 10px;
        alternate-background-color: {PANEL2}; }}
    QTableWidget::item {{ padding: 6px 8px; }}
    QTableWidget::item:selected {{ background: {PANEL2}; color: {INK}; }}
    QHeaderView::section {{ background: {NAVY}; color: #9db6cd; padding: 9px 8px;
        border: none; border-right: 1px solid {LINE}; font-weight: 700; font-size: {fh}px;
        text-transform: uppercase; letter-spacing: .04em; }}
    QHeaderView::section:first {{ border-top-left-radius: 9px; }}
    QHeaderView::section:last {{ border-top-right-radius: 9px; border-right: none; }}
    QTextEdit {{ background: {PANEL}; color: {INK}; border: 1px solid {LINE};
        border-radius: 8px; }}
    QScrollBar:vertical {{ background: {BG}; width: 11px; margin: 0; }}
    QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 5px; min-height: 30px; }}
    QScrollBar::handle:vertical:hover {{ background: {ACC}; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
    """


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--scenario", default="",
                    help="banco de pruebas sim: prox_6brg, prox_runup_whip, accel_bpfo, "
                         "accel_bpfi, accel_bsf, gear_mesh, vel_iso_6brg, coastdown, ...")
    ap.add_argument("--defect", default="",
                    help="inyecta defecto (modo manual --sim): unbalance|misalignment|"
                         "looseness|rub|oil_whirl|bearing_bpfo|bearing_bpfi|bearing_bsf|gear_mesh")
    ap.add_argument("--machine-file", default="",
                    help="corre una máquina simulada guardada (JSON de la biblioteca) — v0.4")
    ap.add_argument("--machine", default="Rotor_Kit_Field")
    ap.add_argument("--chassis", default="cDAQ1")
    ap.add_argument("--chans", default="1,2", help="números de BNC (1..32), igual que --kph-bnc")
    ap.add_argument("--names", default="1YA,1XA")
    ap.add_argument("--sens", type=float, default=100.0)
    ap.add_argument("--fs", type=float, default=5120.0)
    ap.add_argument("--rpm", type=float, default=1475.0)
    ap.add_argument("--prox", action="store_true")
    ap.add_argument("--kph-bnc", type=int, default=0)
    ap.add_argument("--alarm", type=float, default=0.0, help="Nivel de alarma (unid. del canal)")
    ap.add_argument("--danger", type=float, default=0.0, help="Nivel de peligro (unid. del canal)")
    args = ap.parse_args()

    try:
        from PySide6 import QtWidgets, QtCore, QtGui
        import pyqtgraph as pg
    except ImportError:
        print("Install native deps:  pip install -r native/requirements.txt")
        return 2

    pg.setConfigOptions(antialias=True, background=PANEL, foreground=MUTE)
    # High-DPI: que Qt escale por densidad de pantalla (monitores 4K/escalados).
    try:
        QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    except Exception:  # noqa: BLE001
        pass
    app = QtWidgets.QApplication(sys.argv)
    QtCore.QLocale.setDefault(QtCore.QLocale(QtCore.QLocale.C))   # punto decimal SIEMPRE

    # --- Cargar IBM Plex (misma fuente que la piel Live) para que TODO el Qt
    #     (Análisis, Config, menú, tablas) tenga el mismo "ambiente" que Live. ---
    try:
        from PySide6.QtGui import QFontDatabase
        _fdir = _asset_path("assets/fonts")
        for _fn in ("IBMPlexSans-Regular.ttf", "IBMPlexSans-Medium.ttf", "IBMPlexSans-SemiBold.ttf",
                    "IBMPlexSans-Bold.ttf", "IBMPlexMono-Regular.ttf", "IBMPlexMono-Medium.ttf",
                    "IBMPlexMono-SemiBold.ttf"):
            _fp = os.path.join(_fdir, _fn)
            if os.path.exists(_fp):
                QFontDatabase.addApplicationFont(_fp)
        if "IBM Plex Sans" in QFontDatabase.families():
            _af = QtGui.QFont("IBM Plex Sans", 10)
            _af.setHintingPreference(QtGui.QFont.PreferFullHinting)
            app.setFont(_af)
            try:
                pg.setConfigOption("foreground", MUTE)   # ejes de los plots legibles
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass

    # --- Gate de licencia (modelo PAQUETE: una activación cubre todos los módulos de
    # campo, incluido este). FAIL-CLOSED en producción; WM_LICENSING=0 lo salta (dev). ---
    import traceback as _tb
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)          # que 'license_gate' sea importable (script y .exe)
    try:
        from license_gate import run_license_gate
        _brand = ("<span style='color:#fff;font-weight:800;letter-spacing:3px;font-size:22px;'>WATERMELON</span>"
                  "<span style='color:#86efac;font-weight:800;letter-spacing:3px;font-size:22px;'>&nbsp;ROTORDYNAMICS</span>")
        if not run_license_gate(app, t=lambda en, es: en, navy=NAVY, acc=ACC,
                                brand_html=_brand, app_title="Watermelon Rotordynamics"):
            return 0                        # el usuario cerró la activación → salir limpio
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001 — fallo de la capa de licencia
        if os.environ.get("WM_LICENSING", "1") == "0":
            pass                            # modo dev: sin gate
        else:                              # producción: FAIL-CLOSED
            _e = _tb.format_exc()
            try:
                QtWidgets.QMessageBox.critical(None, "Watermelon Rotordynamics",
                    "Licensing error — the app cannot start.\n\n" + _e[-800:])
            except Exception:  # noqa: BLE001
                print(_e)
            return 1

    # --- Auto-ajuste a la pantalla: deriva una escala de UI del tamaño de pantalla ---
    ui_scale = {"v": 1.0}

    def _auto_scale() -> float:
        try:
            scr = app.primaryScreen()
            h = scr.availableGeometry().height()
            # menos alto → UI más compacta; pantallas grandes → un poco más grande
            sc = 0.80 if h < 800 else 0.90 if h < 950 else 1.0 if h < 1150 else \
                 1.12 if h < 1500 else 1.25
            return sc
        except Exception:  # noqa: BLE001
            return 1.0

    def apply_scale(sc):
        ui_scale["v"] = float(sc)
        app.setStyleSheet(_stylesheet(ui_scale["v"]))

    apply_scale(_auto_scale())

    pending = {"path": (args.machine_file or None)}

    # Diagnóstico de campo: qué decide la app al Medir (rearma o no, y por qué). Se
    # guarda en Documents/Watermelon Rotordynamics/diagnostico.log y se sube a la nube
    # (bucket transients/diagnostics/) para revisarlo sin estar en el sitio.
    def _diag(msg):
        try:
            import time as _td
            from core.remote_monitoring.sim_machine import wm_data_root
            with open(os.path.join(wm_data_root(), "diagnostico.log"), "a", encoding="utf-8") as _f:
                _f.write(f"{_td.strftime('%Y-%m-%d %H:%M:%S')} v{__version__} {msg}\n")
        except Exception:  # noqa: BLE001
            pass

    def _diag_upload():
        def _w():
            try:
                import socket, time as _td
                from core.remote_monitoring.sim_machine import wm_data_root
                from core.remote_monitoring.recorder import _sb_client, _BUCKET
                p = os.path.join(wm_data_root(), "diagnostico.log")
                c = _sb_client()
                if c is None or not os.path.isfile(p):
                    return
                raw = open(p, "rb").read()[-200_000:]
                host = "".join(ch if ch.isalnum() else "_" for ch in socket.gethostname())[:40]
                key = f"diagnostics/{host}/diagnostico.log"
                st_ = c.storage.from_(_BUCKET)
                try:
                    st_.upload(key, raw, {"upsert": "true", "content-type": "text/plain"})
                except Exception:  # noqa: BLE001
                    st_.update(key, raw)
            except Exception:  # noqa: BLE001
                pass
        threading.Thread(target=_w, daemon=True).start()

    # Última máquina MEDIDA: la app arranca ya armada con ella (y su configuración
    # cargada). Así «Load + Medir» de la misma máquina no rearma la ventana — antes
    # arrancaba con una máquina genérica y el primer Medir siempre la rearmaba entera.
    def _last_paths():
        from core.remote_monitoring.sim_machine import wm_data_root
        d = os.path.join(wm_data_root(), "Configuraciones")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, "_ultima_medida.json"), os.path.join(d, "_ultima_medida_config.json")

    def _remember_last(machine_path, carry):
        import json as _js, shutil as _sh
        try:
            mp, cp = _last_paths()
            if machine_path and os.path.isfile(machine_path) and \
                    os.path.abspath(machine_path) != os.path.abspath(mp):
                _sh.copyfile(machine_path, mp)
            if carry and carry.get("setup"):
                with open(cp, "w", encoding="utf-8") as _f:
                    _js.dump(carry, _f)
            return mp if os.path.isfile(mp) else None
        except Exception:  # noqa: BLE001
            return None

    if not pending["path"] and not getattr(args, "scenario", "") and not os.environ.get("WM_NO_LAST"):
        try:
            import json as _js0
            _mp, _cp = _last_paths()
            if os.path.isfile(_mp):
                pending["path"] = _mp
                if os.path.isfile(_cp):
                    pending["cfg"] = _js0.load(open(_cp, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass

    def _reset_window(w):
        """Vacía una ventana ya construida para armar adentro la máquina nueva: detiene
        adquisición y timers y borra barra/menú/acciones/contenido. Mientras se arma lo
        nuevo no se procesan eventos → la pantalla conserva la imagen anterior (sin
        parpadeo, sin cerrar la ventana)."""
        for _st in (getattr(w, "_timer", None), getattr(w, "_agent", None),
                    getattr(w, "_auto_timer", None), getattr(w, "_lm_timer", None)):
            try:
                _st.stop()
            except Exception:  # noqa: BLE001
                pass
        for t in w.findChildren(QtCore.QTimer):
            try:
                t.stop()
            except Exception:  # noqa: BLE001
                pass
        _kill = (QtCore.QTimer, QtGui.QAction, QtGui.QShortcut, QtWidgets.QToolBar,
                 QtWidgets.QDockWidget, QtWidgets.QDialog)
        for ch in list(w.children()):
            try:
                if isinstance(ch, QtWidgets.QLayout) or isinstance(ch, QtCore.QThread):
                    continue
                py_obj = not type(ch).__module__.startswith("PySide6")
                if isinstance(ch, QtWidgets.QToolBar):
                    w.removeToolBar(ch)
                elif isinstance(ch, QtWidgets.QDockWidget):
                    w.removeDockWidget(ch)
                elif isinstance(ch, QtGui.QAction):
                    w.removeAction(ch)
                if isinstance(ch, _kill) or py_obj:
                    ch.deleteLater()
            except Exception:  # noqa: BLE001
                pass
        try:
            c = w.takeCentralWidget()
            if c is not None:
                c.deleteLater()
        except Exception:  # noqa: BLE001
            pass
        try:
            w.setMenuBar(QtWidgets.QMenuBar())      # Qt borra la anterior
            w.setStatusBar(QtWidgets.QStatusBar())
        except Exception:  # noqa: BLE001
            pass

    def _build_window():
        agent = build_agent(args)
        # Orden de DISPLAY Y antes que X por cojinete (la adquisición conserva su orden
        # físico de canales; cada par lleva su índice real i → los datos no se mezclan).
        vib = sorted([(i, c) for i, c in enumerate(agent.channels) if not is_keyphasor_channel(c)],
                     key=lambda ic: (_yx_sort_key(ic[1].name), ic[0]))
        from core.remote_monitoring.recorder import TransientRecorder, upload_recording
        from core.remote_monitoring.transient import TransientCapture, TransientConfig
        from core.remote_monitoring import analysis as diag
        kph_glob = agent.source.config.keyphasor_index()
        from core.remote_monitoring.sim_machine import MODES, MODE_TO_PROFILE
        # Internal mode keys stay Spanish (stored in JSON / used by the engine); the UI
        # shows English labels and maps back to the key.
        MODE_LABELS = {"estable": "Steady", "arranque": "Startup", "parada": "Coastdown",
                       "arranque_parada": "Startup / Coastdown"}
        LABEL_TO_MODE = {v: k for k, v in MODE_LABELS.items()}
        _mode_labels = [MODE_LABELS.get(m, m) for m in MODES]
        tc = TransientCapture(TransientConfig(fmax_hz=min(2000.0, args.fs / 2.5)))
        # Medir / abrir sesión con OTRA máquina: se REUSA la misma ventana del sistema y
        # solo se cambia su contenido (antes se cerraba una ventana y se abría otra → en
        # la maleta se veía como si el programa se reiniciara).
        win = pending.pop("reuse_win", None)
        if win is not None:
            _reset_window(win)
        else:
            win = QtWidgets.QMainWindow()
        win.setWindowTitle(f"Watermelon Rotordynamics  ·  v{__version__}")
        win.resize(1360, 860)
        rec_state = {"rec": None}

        # ---------------- Menú ----------------
        mb = win.menuBar()
        m_file = mb.addMenu("&File")
        m_view = mb.addMenu("&View")
        m_help = mb.addMenu("&Help")
        act_start = QtGui.QAction("Iniciar", win); act_start.setToolTip("Iniciar adquisición")
        act_stop = QtGui.QAction("Detener", win); act_stop.setEnabled(False); act_stop.setToolTip("Detener adquisición")
        act_save = QtGui.QAction("Guardar", win); act_save.setToolTip("Guardar captura (onda cruda + config) al disco")
        act_sync = QtGui.QAction("Subir", win); act_sync.setToolTip("Subir capturas pendientes a la nube")
        act_clear = QtGui.QAction("Borrar", win); act_clear.setToolTip("Borrar la captura actual")
        act_export = QtGui.QAction("Export configuration to file…", win)
        act_import = QtGui.QAction("Import configuration from file…", win)
        act_opendata = QtGui.QAction("Open saved session…  (reprocess)", win)
        act_folder = QtGui.QAction("Open data folder…", win)
        act_unlock = QtGui.QAction("Unlock all configuration steps", win)
        act_quit = QtGui.QAction("Quit", win)
        for a in (act_start, act_stop, act_save, act_sync, act_clear):
            m_file.addAction(a)
        m_file.addSeparator(); m_file.addAction(act_opendata)
        m_file.addAction(act_export); m_file.addAction(act_import)
        m_file.addAction(act_folder)
        m_file.addAction(act_unlock)
        m_file.addSeparator(); m_file.addAction(act_quit)

        def _show_rebuild_cover(title, sub):
            """Pantalla de carga que TAPA la ventana mientras main() la rearma con la
            máquina nueva. Sin ella se veía la ventana cerrarse y otra abrirse (parecía
            que el programa se caía). Queda encima hasta que la nueva termina de pintar."""
            try:
                cov = QtWidgets.QWidget(None, QtCore.Qt.SplashScreen | QtCore.Qt.FramelessWindowHint
                                        | QtCore.Qt.WindowStaysOnTopHint)
                cov.setObjectName("wmCover")
                cov.setStyleSheet("#wmCover{background:#0f1c2b;}"
                                  "QLabel{color:#eaf1fb;background:transparent;}")
                lay = QtWidgets.QVBoxLayout(cov)
                lay.addStretch(1)
                for txt, css in (("WATERMELON ROTORDYNAMICS",
                                  "color:#7f9bb8;font-size:11px;font-weight:700;letter-spacing:3px;"),
                                 (title, "font-size:22px;font-weight:700;margin-top:10px;"),
                                 (sub, "color:#9db6cd;font-size:13px;margin-top:6px;")):
                    lb = QtWidgets.QLabel(txt); lb.setAlignment(QtCore.Qt.AlignCenter)
                    lb.setStyleSheet(css); lay.addWidget(lb)
                bar = QtWidgets.QProgressBar(); bar.setRange(0, 0); bar.setTextVisible(False)
                bar.setFixedSize(260, 4)
                bar.setStyleSheet("QProgressBar{background:#1d3147;border:none;border-radius:2px;}"
                                  "QProgressBar::chunk{background:#3b82c4;border-radius:2px;}")
                row = QtWidgets.QHBoxLayout(); row.addStretch(1); row.addWidget(bar); row.addStretch(1)
                lay.addSpacing(18); lay.addLayout(row)
                lay.addStretch(1)
                cov.setStyleSheet("#wmCover{background:#0f1c2b;border:1px solid #2b4866;"
                                  "border-radius:12px;}QLabel{color:#eaf1fb;background:transparent;}")
                cov.resize(460, 190)
                _g = win.frameGeometry()
                cov.move(_g.center() - cov.rect().center())
                cov.show(); cov.raise_()
                for _ in range(3):
                    app.processEvents()
                pending["splash"] = cov
                if os.environ.get("WM_DEV_COVER_SNAP"):
                    cov.grab().save(os.environ["WM_DEV_COVER_SNAP"]); print("DEV_COVER saved")
            except Exception as _ce:  # noqa: BLE001
                print("rebuild cover failed:", _ce)

        def _open_saved_session(*_):
            """Abre una grabación CUALQUIERA (precarga todo): reconstruye la máquina desde
            el manifest del run y rearma la ventana en modo revisión. No exige reconfigurar."""
            from core.remote_monitoring.sim_machine import wm_data_root, SimMachine, SensorSpec
            import json as _json, tempfile as _tmp
            cap = os.path.join(wm_data_root(), "Data")
            if not os.path.isdir(cap):
                cap = wm_data_root()
            rec_dir = QtWidgets.QFileDialog.getExistingDirectory(
                win, "Elegí la carpeta del run (la que tiene manifest.json)", cap)
            if not rec_dir:
                return
            mp = os.path.join(rec_dir, "manifest.json")
            if not os.path.isfile(mp):
                QtWidgets.QMessageBox.warning(win, "Abrir sesión",
                    "Esa carpeta no es un run. Entrá a Capturas/<equipo>/<run>/ (debe tener manifest.json).")
                return
            try:
                from core.remote_monitoring.recorder import fix_manifest_fs as _fixfs
                _fixfs(rec_dir)                     # runs viejos: fs pedida → fs REAL del DAQ
            except Exception:  # noqa: BLE001
                pass
            try:
                man = _json.load(open(mp))
            except Exception as e:  # noqa: BLE001
                QtWidgets.QMessageBox.warning(win, "Abrir sesión", f"Manifest ilegible: {e}")
                return
            fsR = float(man.get("sample_rate_hz") or man.get("fs") or 5120.0)
            sensors = []
            for ch in (man.get("channels") or []):
                nm = ch.get("name", f"CH{len(sensors)}")
                bnc = int(ch.get("bnc_port") or (len(sensors) + 1))
                sens = float(ch.get("sensitivity_mv_per_eu") or 100.0)
                u = (ch.get("units") or "").lower(); cp = (ch.get("coupling") or "").upper()
                if "kph" in nm.lower() or "pulse" in u:
                    kind = "keyphasor"
                elif "mil" in u or "µm" in u or "um" in u or "micron" in u:
                    kind = "prox"
                elif "mm/s" in u or "in/s" in u or "ips" in u:
                    kind = "vel"
                elif " g" in (" " + u) or cp == "IEPE":
                    kind = "accel"
                else:
                    kind = "prox" if cp == "DC" else "accel"
                side = "L" if nm.upper().endswith("Y") else ("R" if nm.upper().endswith("X") else "")
                sensors.append(SensorSpec(nm, kind, bnc, sens,
                                          angle=(45.0 if kind == "prox" else 0.0), side=side))
            if not any(s.kind != "keyphasor" for s in sensors):
                QtWidgets.QMessageBox.warning(win, "Abrir sesión",
                    "El run no tiene canales de vibración en el manifest.")
                return
            # Si los canales del run COINCIDEN con los de la máquina actual → abrir SIN
            # rearmar (suave, no pierde el hardware en vivo). Solo si es OTRA config se
            # rearma la ventana (único caso que lo necesita).
            rec_names = [s.name for s in sensors]
            try:
                cur_names = [c.name for c in agent.channels]
            except Exception:  # noqa: BLE001
                cur_names = []
            if rec_names and rec_names == cur_names:
                _open_recording(rec_dir)
                return
            if QtWidgets.QMessageBox.question(
                    win, "Abrir sesión",
                    "Esta grabación tiene OTRA configuración de canales que la máquina actual.\n"
                    "Para revisarla se rearma la ventana en MODO REVISIÓN (no es el hardware en vivo).\n\n"
                    "¿Continuar?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
                return
            m = SimMachine(name=(man.get("machine") or os.path.basename(rec_dir.rstrip("/\\")) or "Grabación"),
                           fs=fsR, sensors=sensors)
            path = os.path.join(_tmp.gettempdir(), "wm_replay_machine.json"); m.save(path)
            pending["path"] = path; pending["replay"] = rec_dir      # main rearma + auto-reproduce
            _show_rebuild_cover("Abriendo la sesión…", "Cargando la grabación en modo revisión")
            app.quit()
        act_opendata.triggered.connect(_open_saved_session)

        def _open_data_folder(*_):
            try:
                from core.remote_monitoring.sim_machine import wm_data_root
                root = wm_data_root()
                os.makedirs(os.path.join(root, "Configuraciones"), exist_ok=True)
                os.makedirs(os.path.join(root, "Data"), exist_ok=True)
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(root))
            except Exception as e:  # noqa: BLE001
                QtWidgets.QMessageBox.warning(win, "Carpeta de datos", f"No se pudo abrir:\n{e}")
        act_folder.triggered.connect(_open_data_folder)
        act_about = QtGui.QAction("About Watermelon Rotordynamics", win)
        act_update = QtGui.QAction("Check for updates…", win)
        m_help.addAction(act_update)
        m_help.addAction(act_about)

        # View → UI scale (auto-ajuste a la pantalla; el usuario puede forzar una escala)
        m_scale = m_view.addMenu("UI scale")
        _scale_grp = QtGui.QActionGroup(win); _scale_grp.setExclusive(True)
        _scale_opts = [("Auto (fit screen)", None), ("90%", 0.90), ("100%", 1.0),
                       ("110%", 1.10), ("125%", 1.25), ("150%", 1.50)]

        def _mk_scale(sc):
            def _do():
                apply_scale(_auto_scale() if sc is None else sc)
            return _do
        for _lbl, _sc in _scale_opts:
            _a = QtGui.QAction(_lbl, win, checkable=True); _a.setActionGroup(_scale_grp)
            if _lbl.startswith("Auto"):
                _a.setChecked(True)
            _a.triggered.connect(_mk_scale(_sc))
            m_scale.addAction(_a)

        # ---------- Detección de hardware (prueba que el .exe ve la tarjeta) ----------
        # WHITE-LABEL: el cliente NO debe ver la marca del fabricante (NI). Se muestra
        # como hardware "Watermelon". La detección interna sí usa el product_type real.
        def _wm_label(pt):
            p = (pt or "").upper()
            if "9229" in p:
                return "Watermelon WM-PX4 · proximidad DC (4ch)"
            if "9234" in p:
                return "Watermelon WM-VB4 · vibración AC (4ch)"
            if "CDAQ" in p or "9178" in p or "9174" in p or "9185" in p or "9189" in p:
                return "Watermelon DAQ · chasis"
            return "Watermelon · módulo"

        def _show_hw_dialog(*_):
            dlg = QtWidgets.QDialog(win)
            dlg.setWindowTitle("Hardware Watermelon — detección")
            dlg.resize(640, 440)
            lay = QtWidgets.QVBoxLayout(dlg)
            hdr = QtWidgets.QLabel(); hdr.setTextFormat(QtCore.Qt.RichText); lay.addWidget(hdr)
            tbl = QtWidgets.QTableWidget(0, 5)
            tbl.setHorizontalHeaderLabels(["Slot", "Módulo", "Modelo", "Serial", "BNC"])
            tbl.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
            tbl.verticalHeader().setVisible(False)
            tbl.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            lay.addWidget(tbl, 1)
            note = QtWidgets.QLabel(); note.setWordWrap(True); note.setTextFormat(QtCore.Qt.RichText)
            lay.addWidget(note)
            rowb = QtWidgets.QHBoxLayout()
            btn_re = QtWidgets.QPushButton("↻ Detectar de nuevo")
            btn_close = QtWidgets.QPushButton("Cerrar")
            rowb.addWidget(btn_re); rowb.addStretch(1); rowb.addWidget(btn_close); lay.addLayout(rowb)

            def _slot_of(name):
                import re as _re
                mm = _re.search(r"Mod(\d+)", name or "")
                return int(mm.group(1)) if mm else 0

            def _fetch_devices():
                # nidaqmx DIRECTO (lo más robusto; el badge REAL ya probó que corre).
                errs = []
                try:
                    from nidaqmx.system import System as _Sys
                    return [{"name": d.name,
                             "product_type": getattr(d, "product_type", ""),
                             "serial": str(getattr(d, "serial_num", ""))}
                            for d in _Sys.local().devices], ""
                except Exception as e1:  # noqa: BLE001
                    errs.append(f"{type(e1).__name__}: {e1}")
                try:                                    # fallback vía helper del core
                    from core.modal.acq_backend import list_available_devices
                    return list_available_devices(), ""
                except Exception as e2:  # noqa: BLE001
                    errs.append(f"{type(e2).__name__}: {e2}")
                return [], " | ".join(errs)

            def _refresh():
                try:
                    tbl.setRowCount(0)
                    devs, err = _fetch_devices()
                    if not devs:
                        hdr.setText("<b style='color:#b91c1c;font-size:14px'>● Sin hardware detectado</b>")
                        note.setText("No se detectó hardware de adquisición Watermelon (driver ausente/"
                                     "detenido o sin chasis conectado)."
                                     + (f"<br><i>{html.escape(err)}</i>" if err else ""))
                        return
                    mods = sorted([d for d in devs if _slot_of(d.get("name", "")) > 0],
                                  key=lambda d: _slot_of(d.get("name", "")))
                    chassis = [d for d in devs if _slot_of(d.get("name", "")) == 0]
                    ch_txt = ", ".join(f"{d.get('name','')} ({_wm_label(d.get('product_type',''))})"
                                       for d in chassis) or "—"
                    hdr.setText("<b style='color:#34d399;font-size:14px'>● Hardware Watermelon detectado</b>"
                                f"<div style='color:#9db6cd;margin-top:4px'>Chasis: {html.escape(ch_txt)} "
                                f"· {len(mods)} módulo(s) · {len(devs)} dispositivo(s)</div>")
                    show = mods if mods else devs   # si no hay 'Mod' en el nombre, muestra TODO
                    nine = None
                    for d in show:
                        s = _slot_of(d.get("name", "")); r = tbl.rowCount(); tbl.insertRow(r)
                        is9229 = "9229" in (d.get("product_type", "").upper())
                        if is9229 and s > 0:
                            nine = (s, d.get("name", ""))
                        bnc = f"{(s-1)*4+1}–{s*4}" if s > 0 else "—"
                        vals = [str(s) if s > 0 else "—", d.get("name", ""),
                                _wm_label(d.get("product_type", "")), d.get("serial", ""), bnc]
                        for c, v in enumerate(vals):
                            it = QtWidgets.QTableWidgetItem(str(v))
                            if is9229:
                                it.setBackground(QtGui.QColor("#dcfce7"))
                                it.setForeground(QtGui.QColor("#34d399"))
                            tbl.setItem(r, c, it)
                    if nine:
                        s, nm = nine; b0 = (s - 1) * 4 + 1
                        note.setText(f"<b style='color:#34d399'>✓ Módulo de proximidad DC (Watermelon) en "
                                     f"slot {s}</b> → BNC {b0}–{s*4}.<br>Keyphasor + 2 radiales: "
                                     f"<b>KPH=BNC {b0}, 1Y=BNC {b0+1}, 1X=BNC {b0+2}</b>.")
                    else:
                        note.setText("<b style='color:#b45309'>⚠ No se ubicó el módulo de proximidad DC.</b> "
                                     "Las sondas de proximidad (DC+gap) lo requieren (los módulos de "
                                     "vibración AC no dan gap/keyphasor DC).")
                except Exception as e:  # noqa: BLE001  — el panel NUNCA queda en blanco
                    hdr.setText("<b style='color:#b91c1c;font-size:14px'>● Error leyendo hardware</b>")
                    note.setText(f"<i>{html.escape(type(e).__name__ + ': ' + str(e))}</i>")
            btn_re.clicked.connect(_refresh)
            btn_close.clicked.connect(dlg.accept)
            _refresh()
            dlg.exec()

        act_hw = QtGui.QAction("Detectar HW", win); act_hw.setToolTip("Detectar el rack/hardware Watermelon")
        act_hw.triggered.connect(_show_hw_dialog)
        m_view.addSeparator(); m_view.addAction(act_hw)

        # ---------------- Toolbar ----------------
        tb = win.addToolBar("Main")
        tb.setMovable(False)
        _sep_tb = []                          # separadores del grupo de adquisición
        tb.addAction(act_hw)                  # "Detect hardware" SIEMPRE primero/visible
        _sep_tb.append(tb.addSeparator())
        tb.addAction(act_start); tb.addAction(act_stop); tb.addAction(act_save)
        _sep_tb.append(tb.addSeparator())
        tb.addAction(act_sync); tb.addAction(act_clear)
        _sep_tb.append(tb.addSeparator())
        lbl_modo = QtWidgets.QLabel(" Mode: "); lbl_modo.setStyleSheet("color:white;")
        a_lbl_modo = tb.addWidget(lbl_modo)
        cb_run = QtWidgets.QComboBox(); cb_run.addItems(_mode_labels); a_cb_run = tb.addWidget(cb_run)
        _sep_tb.append(tb.addSeparator())
        _lbl_dest = QtWidgets.QLabel(" Destino: "); _lbl_dest.setStyleSheet("color:white;")
        a_lbl_dest = tb.addWidget(_lbl_dest)
        cb_dest = QtWidgets.QComboBox()
        cb_dest.addItems(["Puntual · captura local", "En línea · monitoreo continuo"])
        cb_dest.setToolTip("Puntual (por oportunidad): conectás el equipo un rato, grabás la\n"
                           "sesión al disco y la subís después. Sin alarmas 24/7.\n"
                           "En línea (continuo): equipo fijo, publica lecturas en vivo a\n"
                           "Watermelon System con alarmas y heartbeat.")
        a_cb_dest = tb.addWidget(cb_dest)
        # Badge del tipo de sesión (Puntual / En línea), visible siempre
        lbl_sess = QtWidgets.QLabel()

        def _upd_sess_badge(_i=None):
            _on = cb_dest.currentIndex() == 1
            lbl_sess.setText("  ● EN LÍNEA  " if _on else "  ● PUNTUAL  ")
            lbl_sess.setStyleSheet(
                "color:#07121c;border-radius:999px;font-weight:800;font-size:11px;"
                "background:%s;" % ("#27c08a" if _on else "#e6b93f"))
        cb_dest.currentIndexChanged.connect(_upd_sess_badge)
        _upd_sess_badge()
        a_lbl_sess = tb.addWidget(lbl_sess)
        _sep_tb.append(tb.addSeparator())
        act_slowroll = QtGui.QAction("Set slow-roll", win)
        act_slowroll.setToolTip("Captura el vector 1X/2X de RUNOUT a la velocidad ACTUAL (en vivo).\n"
                                "Girá el rotor LENTO (debajo de la 1ª crítica) y presioná. API 670.")
        act_slowroll_auto = QtGui.QAction("Slow-roll auto", win)
        act_slowroll_auto.setToolTip("Calcula el vector de runout desde los DATOS del arranque "
                                     "(banda de giro lento por norma: crítica/3 o 15% inferior) y "
                                     "lo muestra para ACEPTAR o EDITAR. Estilo ADRE 408.")
        act_runout = QtGui.QAction("Runout comp", win); act_runout.setCheckable(True)
        # Los controles de slow-roll/runout viven en la pestaña Monitoring (visibles siempre);
        # las QAction se conservan solo como estado interno (_ro_for lee act_runout).
        spacer = QtWidgets.QWidget(); spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                                                           QtWidgets.QSizePolicy.Preferred)
        spacer.setStyleSheet("background:transparent;")   # sin esto se ve un recuadro blanco feo
        tb.addWidget(spacer)
        # Derecha del MISMO toolbar (fusionado, SIN banda de marca aparte): nombre de
        # máquina en vivo + estado (HW real / sesión) + marca y versión. Así se elimina
        # la banda duplicada de arriba.
        _GENERIC_MACHINE = {"Rotor_Kit_Field", "Rotor_Kit", "Machine", "Rotor Kit", ""}
        _mach = QtWidgets.QLabel("·  nueva máquina")      # se actualiza en vivo con el nombre
        _mach.setStyleSheet("color:#9db6cd; font-family:'IBM Plex Mono',monospace; font-size:12px;")
        a_mach = tb.addWidget(_mach)
        tb.addSeparator()
        hdr_mode = QtWidgets.QLabel()                     # HARDWARE REAL / SIN HW (texto se setea abajo)
        tb.addWidget(hdr_mode)
        hdr_status = QtWidgets.QLabel("● Standby")
        hdr_status.setStyleSheet(
            "color:#9db6cd; background:#15273a; border:1px solid #27425e;"
            "border-radius:999px; padding:4px 12px; font-weight:700; font-size:11px;")
        tb.addWidget(hdr_status)
        tb.addSeparator()
        lbl_machine = QtWidgets.QLabel(
            "<span style='color:#eafff2;font-weight:800;letter-spacing:1px;'>WATERMELON</span>"
            "<span style='color:#86efac;font-weight:800;letter-spacing:1px;'>&nbsp;ROTORDYNAMICS</span>"
            f"<span style='color:#9db6cd;font-weight:600;'>&nbsp;&nbsp;v{__version__}&nbsp;</span>")
        lbl_machine.setTextFormat(QtCore.Qt.RichText)
        lbl_machine.setStyleSheet("font-size:13px;")
        tb.addWidget(lbl_machine)

        # Auto-ajuste de la barra a la pantalla (maleta con pantalla chica / escala
        # 125-150 %): nada se esconde detrás de la flecha ». Primero se compactan los
        # selectores; si aún no cabe, sale el nombre de máquina (ya está en Machine)
        # y la marca queda solo con la versión.
        for _cb in (cb_run, cb_dest):
            _cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            _cb.setMinimumContentsLength(16)
        _brand_full = lbl_machine.text()
        _brand_short = (f"<span style='color:#9db6cd;font-weight:600;'>v{__version__}&nbsp;</span>")

        # Estado PROPIO de visibilidad: el QToolBar esconde por su cuenta lo que no
        # cabe (flecha »), así que isHidden() no sirve para medir.
        _tbs = {"data": False, "mach": True, "labels": True, "badge": True}

        def _tb_need() -> int:
            """Ancho que pide la barra con lo que DEBE verse ahora."""
            def w(x):
                return x.sizeHint().width() + 8
            btn = lambda a: w(tb.widgetForAction(a))            # noqa: E731
            need = btn(act_hw) + 16
            if _tbs["data"]:
                need += sum(btn(a) for a in (act_start, act_stop, act_save, act_sync, act_clear))
                need += 16 * 3 + min(w(cb_run), cb_run.maximumWidth() + 8) \
                    + min(w(cb_dest), cb_dest.maximumWidth() + 8) + 16
                need += sum(w(x) for x in (lbl_modo, _lbl_dest)) if _tbs["labels"] else 0
            if _tbs["badge"]:
                need += w(lbl_sess)
            need += 16 + (w(_mach) + 16 if _tbs["mach"] else 0)
            need += w(hdr_mode) + w(hdr_status) + 16 + w(lbl_machine)
            return need

        def _fit_toolbar():
            try:
                avail = win.width() - 40
                _tbs.update(mach=True, labels=True, badge=True)
                lbl_machine.setText(_brand_full)
                for _cb in (cb_run, cb_dest):
                    _cb.setMinimumContentsLength(16); _cb.setMaximumWidth(16777215)
                tb.setStyleSheet("")
                for step in ("combos", "machine", "labels", "badge", "tight", "brand"):
                    if os.environ.get("WM_DEV_SIZES"):
                        print("DEV_TB", step, _tb_need(), avail)
                    if _tb_need() <= avail:
                        break
                    if step == "combos":
                        cb_run.setMinimumContentsLength(8); cb_dest.setMinimumContentsLength(15)
                        for _cb in (cb_run, cb_dest):
                            _cb.setMaximumWidth(200)
                    elif step == "tight":
                        tb.setStyleSheet("QToolButton { padding: 4px 8px; margin: 0 1px; }"
                                         "QToolBar::separator { margin: 5px 3px; }")
                    elif step == "machine":
                        _tbs["mach"] = False             # el nombre ya está en Machine
                    elif step == "labels":
                        _tbs["labels"] = False
                    elif step == "badge":
                        _tbs["badge"] = False            # el selector Destino ya lo dice
                    else:
                        lbl_machine.setText(_brand_short)
                # En un QToolBar se oculta con la ACCIÓN del widget, no con el widget.
                a_mach.setVisible(_tbs["mach"])
                a_lbl_sess.setVisible(_tbs["badge"])
                for _x in (a_lbl_modo, a_lbl_dest):
                    _x.setVisible(_tbs["data"] and _tbs["labels"])
                tb.layout().invalidate()
            except Exception:  # noqa: BLE001
                pass

        class _ResizeWatch(QtCore.QObject):
            def eventFilter(self, _o, ev):      # noqa: N802 (API Qt)
                if ev.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Show):
                    QtCore.QTimer.singleShot(0, _fit_toolbar)
                return False
        win._tb_watch = _ResizeWatch(win)
        win.installEventFilter(win._tb_watch)
        # Flecha » de desborde con ícono PROPIO: el ícono del sistema en macOS
        # (QAppleIconEngine / SF Symbols) tumba la app al pintarse.
        try:
            _ext = tb.findChild(QtWidgets.QToolButton, "qt_toolbar_ext_button")
            if _ext is not None:
                _pm = QtGui.QPixmap(14, 14); _pm.fill(QtCore.Qt.transparent)
                _pp = QtGui.QPainter(_pm); _pp.setRenderHint(QtGui.QPainter.Antialiasing)
                _pp.setPen(QtGui.QPen(QtGui.QColor("#9db6cd"), 1.6))
                for _x0 in (3, 7):
                    _pp.drawLine(_x0, 3, _x0 + 4, 7); _pp.drawLine(_x0 + 4, 7, _x0, 11)
                _pp.end()
                _ext.setIcon(QtGui.QIcon(_pm))
        except Exception:  # noqa: BLE001
            pass

        # Toolbar contextual (opción a): acciones de DATOS (Start/Stop/Save/Upload/Delete)
        # + ajustes de adquisición (Mode/Destino) + sus separadores sólo se ven FUERA de
        # Configuration. En Configuration arriba queda limpio: sólo "Detect hardware" y la
        # versión. Lo conduce _on_tab según la pestaña; el estado inicial lo fija _on_tab().
        def _reveal_data_actions(on: bool):
            for _a in (act_start, act_stop, act_save, act_sync, act_clear, *_sep_tb):
                _a.setVisible(bool(on))
            for _wa in (a_lbl_modo, a_cb_run, a_lbl_dest, a_cb_dest):
                _wa.setVisible(bool(on))
            _tbs["data"] = bool(on)
            QtCore.QTimer.singleShot(0, _fit_toolbar)
        _reveal_data_actions(False)

        # ---------------- Pestañas ----------------
        tabs = QtWidgets.QTabWidget()
        live_skin = None   # piel HTML embebida (tab "Live"); se crea abajo si QtWebEngine está

        # (La banda de marca aparte se eliminó: marca + nombre de máquina + estado
        #  ahora viven en el toolbar de arriba → una banda apilada menos.)
        _wrap = QtWidgets.QWidget()
        _wv = QtWidgets.QVBoxLayout(_wrap); _wv.setContentsMargins(0, 0, 0, 0); _wv.setSpacing(0)
        # --- Stepper de flujo (Fase 1: primero configurar+validar, luego tomar datos) ---
        acq_state = {"validated": False}
        _flow = QtWidgets.QFrame(); _flow.setObjectName("wmFlow")
        _flow.setStyleSheet("QFrame#wmFlow{background:#0c1830;border-bottom:1px solid #23345c;}")
        _fl = QtWidgets.QHBoxLayout(_flow); _fl.setContentsMargins(16, 5, 16, 5); _fl.setSpacing(6)
        _step_lbls = {}
        _STEP_OFF = ("color:#5f77a3;font:600 11px 'IBM Plex Sans';padding:2px 9px;border-radius:6px;")
        _STEP_ON = ("color:#08243a;background:#1AAEE5;font:800 11px 'IBM Plex Sans';"
                    "padding:2px 9px;border-radius:6px;")
        for _si, _s in enumerate(["Configurar", "Validar", "Listo", "Adquirir", "Guardar"]):
            if _si > 0:
                _ar = QtWidgets.QLabel("›"); _ar.setStyleSheet("color:#3a4c66;font-size:14px;")
                _fl.addWidget(_ar)
            _sl = QtWidgets.QLabel(_s); _sl.setStyleSheet(_STEP_OFF)
            _step_lbls[_s] = _sl; _fl.addWidget(_sl)
        _fl.addStretch(1)

        def _set_step(active):
            for _s, _sl in _step_lbls.items():
                _sl.setStyleSheet(_STEP_ON if _s == active else _STEP_OFF)
        _set_step("Configurar")

        # El stepper (_flow) ya NO va como banda global: se mueve DENTRO del tab Config
        # (abajo, cfg_ol.insertWidget) → menos bandas apiladas arriba.
        _wv.addWidget(tabs, 1)
        win.setCentralWidget(_wrap)
        act_start.setEnabled(False)          # bloqueado hasta validar (Fase 1)
        act_start.setToolTip("Valida la configuración (pestaña Validation) antes de iniciar.")

        # --- Barra de estado enriquecida (System1: rec · fs · Fmax · alarma · norma · versión) ---
        def _sbcell(txt="—", color="#9fb4d8", bold=False):
            _l = QtWidgets.QLabel(txt)
            _l.setStyleSheet("color:%s;padding:2px 10px;font-family:'IBM Plex Mono',monospace;"
                             "font-size:11px;font-weight:%s;" % (color, "700" if bold else "600"))
            return _l
        sb_rec = _sbcell("Rec idle"); sb_fs = _sbcell("fs —"); sb_fmax = _sbcell("Fmax —")
        sb_alarm = _sbcell("Alarma —", "#7ff0bd", True)
        _sbar = win.statusBar()
        for _sw in (sb_rec, sb_fs, sb_fmax, sb_alarm,
                    _sbcell("API 670/684", "#6f86ad"), _sbcell(f"v{__version__}", "#9fb4d8")):
            _sbar.addPermanentWidget(_sw)

        # --- Configuración (editor de máquina simulada — v0.4) ---
        from core.remote_monitoring.sim_machine import (SimMachine, SensorSpec, MODES, PHENOMENA,
                                                        MODE_TO_PROFILE, save_to_library,
                                                        list_machines, load_from_library)
        _KIND_LABELS = [("Proximity", "prox"), ("Velocity", "vel"),
                        ("Accelerometer", "accel"), ("Keyphasor", "keyphasor")]
        _LABEL_BY_KIND = {k: l for l, k in _KIND_LABELS}
        _KIND_BY_LABEL = {l: k for l, k in _KIND_LABELS}
        _SIDES = ["—", "R", "L"]

        def _machine_from_agent() -> SimMachine:
            """Máquina inicial a partir de los canales con que arrancó el app."""
            sens = []
            for c in agent.channels:
                if is_keyphasor_channel(c):
                    k = "keyphasor"
                elif "mil" in (c.units or "").lower():
                    k = "prox"
                elif "mm/s" in (c.units or "").lower():
                    k = "vel"
                else:
                    k = "accel"
                sens.append(SensorSpec(c.name, k, int(c.bnc_port or 1),
                                       float(c.sensitivity_mv_per_eu or 100.0)))
            cf = agent.source.config
            return SimMachine(name=args.machine, fs=float(args.fs), sensors=sens,
                              rpm=float(getattr(cf, "rpm", 3000.0)),
                              crit1=float(getattr(cf, "sim_critical_rpm", 0.0)),
                              crit2=float(getattr(cf, "sim_critical_rpm2", 0.0)),
                              phenomena=dict(getattr(cf, "defect_by_kind", {}) or {}),
                              severity=float(getattr(cf, "sim_severity", 1.0)))

        cfg_outer = QtWidgets.QWidget(); cfg_ol = QtWidgets.QVBoxLayout(cfg_outer)
        cfg_ol.setContentsMargins(4, 4, 4, 4); cfg_ol.setSpacing(8)
        cfg_ol.addWidget(_flow)          # stepper Configurar→Validar→Listo→Adquirir→Guardar (antes era banda global)
        # Config amigable estilo web: letra chica, casillas prolijas, pestañas internas.
        cfg_outer.setStyleSheet(
            "QWidget { font-size: 12px; }"
            "QLabel { color:#b7c6de; font-weight:600; }"
            "QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {"
            f"  background:{PANEL}; color:{INK}; border:1px solid {LINE}; border-radius:7px;"
            "  padding:4px 8px; min-height:24px; }"
            "QSpinBox, QDoubleSpinBox { padding-right:20px; }"
            "QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {"
            f"  border:1px solid {ACC}; }}"
            f"QTableWidget {{ border:1px solid {LINE}; border-radius:10px; gridline-color:{LINE}; }}"
            "QTableWidget::item { padding:3px 6px; }")

        _is_sim = type(agent.source).__name__ == "SimulatedStreamSource"

        # Badge REAL/SIN-HARDWARE inequívoco en el header (regla de oro: nunca simular
        # en silencio). White-label: sin marca del fabricante. Rojo = sin hardware;
        # verde = adquisición real con hardware Watermelon.
        # hdr_mode ya existe (creado en el toolbar); acá solo se fija texto/estilo.
        if _is_sim:
            hdr_mode.setText("● SIN HARDWARE — MODO PRUEBA")
            hdr_mode.setStyleSheet(
                "color:#ffffff; background:#b91c1c; border:1px solid #ef4444;"
                "border-radius:999px; padding:4px 14px; font-weight:800; font-size:11px;")
        else:
            hdr_mode.setText("● HARDWARE REAL")
            hdr_mode.setStyleSheet(
                "color:#052e16; background:#4ade80; border:1px solid #16a34a;"
                "border-radius:999px; padding:4px 14px; font-weight:800; font-size:11px;")

        def _dsp(mn, mx, val, step=100.0):
            s = QtWidgets.QDoubleSpinBox(); s.setRange(mn, mx); s.setValue(val); s.setSingleStep(step); return s

        def _wrap(layout):
            w = QtWidgets.QWidget(); layout.setContentsMargins(0, 0, 0, 0); w.setLayout(layout); return w

        cfg_tabs = QtWidgets.QTabWidget()
        # Rail de secciones a la IZQUIERDA (reemplaza la barra de tabs horizontal
        # apretada). La barra propia del QTabWidget se oculta abajo; TODA la lógica
        # y el gating siguen en cfg_tabs — el rail solo es un selector bonito.
        cfg_rail = QtWidgets.QListWidget(); cfg_rail.setObjectName("cfgRail")
        cfg_rail.setFixedWidth(212); cfg_rail.setFocusPolicy(QtCore.Qt.NoFocus)
        _cfg_body = QtWidgets.QHBoxLayout(); _cfg_body.setSpacing(12); _cfg_body.setContentsMargins(0, 0, 0, 0)
        _cfg_body.addWidget(cfg_rail); _cfg_body.addWidget(cfg_tabs, 1)
        cfg_ol.addLayout(_cfg_body, 1)

        # ---------- Pestaña 1: Machine ----------
        pg_machine = QtWidgets.QWidget(); ml = QtWidgets.QVBoxLayout(pg_machine); ml.setSpacing(9)

        def _subhdr(txt):
            h = QtWidgets.QLabel(txt)
            h.setStyleSheet("color:#94a3b8; font-weight:800; font-size:10px; letter-spacing:.08em;"
                            " text-transform:uppercase; margin-top:4px;")
            return h

        # Cargar una máquina YA configurada (local o de la web ☁) y editarla
        ml.addWidget(_subhdr("Load an existing machine (library + cloud ☁)"))
        r_lib = QtWidgets.QHBoxLayout()
        cb_lib = QtWidgets.QComboBox(); cb_lib.setMinimumWidth(280); r_lib.addWidget(cb_lib, 1)
        btn_load = QtWidgets.QPushButton("Load"); r_lib.addWidget(btn_load)
        btn_browse = QtWidgets.QPushButton("📁 Open file…")   # explorar un .wmmachine del disco
        btn_browse.setToolTip("Buscar una configuración/máquina guardada en el disco (.wmmachine).")
        r_lib.addWidget(btn_browse); r_lib.addStretch(1)
        ml.addLayout(r_lib)

        # Ficha del activo (homólogo a la web)
        ml.addWidget(_subhdr("Asset record"))
        fr = QtWidgets.QFormLayout(); fr.setHorizontalSpacing(14); fr.setVerticalSpacing(7)
        ed_name = QtWidgets.QLineEdit(); ed_name.setPlaceholderText("Nombra tu máquina (ej. SGT-300A, TG-1)")

        def _sync_brand_machine(*_):
            nm = (ed_name.text() or "").strip()
            _mach.setText("·  nueva máquina" if nm in _GENERIC_MACHINE else f"·  {nm}")
        ed_name.textChanged.connect(_sync_brand_machine)
        ed_type = QtWidgets.QLineEdit(); ed_type.setPlaceholderText("e.g. Turbogenerator, Motor+Pump")
        ed_tag = QtWidgets.QLineEdit(); ed_tag.setPlaceholderText("asset tag / nameplate")
        ed_client = QtWidgets.QLineEdit(); ed_client.setPlaceholderText("client")
        ed_loc = QtWidgets.QLineEdit(); ed_loc.setPlaceholderText("plant / location")
        _r1 = QtWidgets.QHBoxLayout(); _r1.addWidget(ed_name, 1); _r1.addSpacing(10)
        _r1.addWidget(QtWidgets.QLabel("Type:")); _r1.addWidget(ed_type, 1)
        fr.addRow("Machine name:", _wrap(_r1))
        _r2 = QtWidgets.QHBoxLayout(); _r2.addWidget(ed_tag, 1); _r2.addSpacing(10)
        _r2.addWidget(QtWidgets.QLabel("Client:")); _r2.addWidget(ed_client, 1); _r2.addSpacing(10)
        _r2.addWidget(QtWidgets.QLabel("Location:")); _r2.addWidget(ed_loc, 1)
        fr.addRow("Tag:", _wrap(_r2))
        ml.addLayout(fr)

        # Operación + geometría (con Nº de cojinetes → layout recomendado)
        ml.addWidget(_subhdr("Operation & geometry"))
        r2 = QtWidgets.QHBoxLayout()
        r2.addWidget(QtWidgets.QLabel("Mode:"))
        cb_mode = QtWidgets.QComboBox(); cb_mode.addItems(_mode_labels); r2.addWidget(cb_mode)
        r2.addWidget(QtWidgets.QLabel("RPM:")); sp_rpm = _dsp(0, 60000, 3000); r2.addWidget(sp_rpm)
        r2.addWidget(QtWidgets.QLabel("Rotation:"))
        cb_rot = QtWidgets.QComboBox(); cb_rot.addItems(["CCW", "CW"]); r2.addWidget(cb_rot)
        r2.addWidget(QtWidgets.QLabel("Bearing type:"))
        cb_brg = QtWidgets.QComboBox(); cb_brg.addItems(["plain", "tilting_pad", "rolling", "mixed"])
        r2.addWidget(cb_brg); r2.addStretch(1); ml.addLayout(r2)
        r2b = QtWidgets.QHBoxLayout()
        r2b.addWidget(QtWidgets.QLabel("No. of bearings:"))
        sp_nbrg = QtWidgets.QSpinBox(); sp_nbrg.setRange(1, 12); sp_nbrg.setValue(4); r2b.addWidget(sp_nbrg)
        btn_autolay = QtWidgets.QPushButton("Auto-generate sensor layout")
        btn_autolay.setStyleSheet(
            "QPushButton{background:#15273a;color:#9bd0ef;border:1px solid #2f84c4;font-weight:700;"
            "padding:6px 14px;border-radius:7px;} QPushButton:hover{background:#1c3a52;}")
        r2b.addWidget(btn_autolay)
        r2b.addWidget(QtWidgets.QLabel("<i style='color:#8aa0b6'>→ fills a recommended X/Y layout you can edit</i>"))
        r2b.addStretch(1)
        # Fila "Auto-generate sensor layout" OCULTA: el Constructor (paso 2) reemplaza
        # este camino. Se deja viva (sp_nbrg/_do_autolayout) para no romper refs, pero
        # no se muestra — una sola forma de armar sensores = menos confusión.
        _autolay_row = QtWidgets.QWidget(); _autolay_row.setLayout(r2b); _autolay_row.hide()
        ml.addWidget(_autolay_row)

        # --- Tipo de monitoreo: acá se DECLARA qué es esta máquina (se refleja en el
        #     badge del toolbar). Puntual = por oportunidad; En línea = continuo. ---
        ml.addWidget(_subhdr("Tipo de monitoreo"))
        r2c = QtWidgets.QHBoxLayout()
        cb_montype = QtWidgets.QComboBox()
        cb_montype.addItems(["Puntual — por oportunidad (conectás, medís, te vas)",
                             "En línea — monitoreo continuo (equipo fijo, alarmas 24/7)"])
        cb_montype.setMinimumWidth(380)
        cb_montype.setToolTip("Declarás acá el rol de esta máquina. Puntual: grabás una sesión\n"
                              "al disco y la subís después. En línea: publica en vivo a la nube\n"
                              "con alarmas y heartbeat. El badge del toolbar lo refleja.")
        r2c.addWidget(QtWidgets.QLabel("Esta máquina es para:"))
        r2c.addWidget(cb_montype); r2c.addStretch(1); ml.addLayout(r2c)
        # Sincronización en ambos sentidos con el Destino del toolbar (mismo índice).
        cb_montype.currentIndexChanged.connect(lambda i: cb_dest.setCurrentIndex(i))
        cb_dest.currentIndexChanged.connect(lambda i: cb_montype.setCurrentIndex(i))

        ml.addStretch(1)
        cfg_tabs.addTab(pg_machine, "Machine")

        # --- Constructor de tren (librería de equipos premium, embebido) ---
        # Vista PRINCIPAL de sensores/layout: armá el tren con la librería → recomienda
        # sondas por API 670 / ISO 20816 → construye la máquina real (SensorSpec→SimMachine).
        _train_builder = None
        # Defaults por tipo = MISMOS que las plantillas de sim_machine (fuente única de verdad):
        # prox 200 mV/mil, gap -9.5 V, alarma 2.5 / peligro 4.0 µm pp (API 670);
        # accel 100 mV/g, alarma 4.5 / peligro 7.1 mm/s (ISO 20816); keyphasor 1 mV.
        _SDEF = {
            "prox":      dict(sens=200.0, gap=-9.5, alarm=2.5, danger=4.0),
            "accel":     dict(sens=100.0, gap=0.0,  alarm=4.5, danger=7.1),
            "vel":       dict(sens=100.0, gap=0.0,  alarm=4.5, danger=7.1),
            "keyphasor": dict(sens=1.0,   gap=0.0,  alarm=0.0, danger=0.0),
        }
        _KMAP = {"prox": "prox", "accel": "accel", "vel": "vel", "kph": "keyphasor"}
        # El panel 'Sensors & layout' puebla esto (stack + visor premium). Al construir
        # una máquina mostramos el MISMO tren premium ahí (no el sketch viejo).
        _layout_ui = {}
        # ¿Se construyó la máquina en el Constructor en ESTA sesión? El gate lo exige
        # (no basta con que la demo de arranque ya tenga sensores → si no, se saltaba
        # el Constructor y Sensors mostraba la demo, no lo que armó el usuario).
        _built = {"ok": False}

        def _show_premium_layout(spec=None):
            # Guarda el spec REAL de un build y lo pinta en el visor premium.
            _v = _layout_ui.get("viewer")
            if spec is not None:
                _layout_ui["spec"] = spec
            if _v is not None and _layout_ui.get("spec"):
                _v.load_spec(_layout_ui["spec"])

        try:
            from field_ui.builder import TrainBuilder
            _train_builder = TrainBuilder()

            def _on_machine_built(spec):
                # Fase 2: traduce el spec del builder → SensorSpec → SimMachine y lo
                # carga en la config real con fill_form() (mismo camino que 'cargar máquina').
                try:
                    # Keyphasor(s) PRIMERO → BNC bajos (convención: KPH = BNC 1).
                    _kph, _rest = [], []
                    for _s in spec.get("sensors", []):
                        _k = _KMAP.get(_s.get("k", "accel"), "accel")
                        (_kph if _k == "keyphasor" else _rest).append((_k, _s))
                    _sspec = []
                    for _k, _s in (_kph + _rest):
                        _ang = str(_s.get("ang", ""))
                        _adeg = 45.0 if "45" in _ang else 0.0   # axial/radial/H/V → 0°
                        _side = "R" if "R" in _ang else ("L" if "L" in _ang else "")
                        _d = _SDEF.get(_k, _SDEF["accel"])
                        _sspec.append(SensorSpec(_s.get("n", "CH"), _k, 1,
                                                 _d["sens"], _adeg, side=_side,
                                                 gap=_d["gap"], alarm=_d["alarm"],
                                                 danger=_d["danger"]))
                    # Orden canónico (kph → cojinete → auxiliar) y BNC SECUENCIAL 1..N
                    # sin huecos → coincide con el orden de la tabla (fill_form usa el
                    # mismo criterio) y la numeración corre del cojinete 1 al auxiliar.
                    def _bk(_pair):
                        _oi, _sp = _pair
                        _n = (_sp.name or "").upper()
                        if _sp.kind == "keyphasor":
                            return (0, (_oi,))          # kph en orden de colocación (KPH, KPH2…)
                        if _n[:1].isdigit():            # sensor de cojinete → canónico Y/X
                            return (1, (_bearing_no(_sp.name) or 99,
                                        0 if _n.endswith("Y") else (1 if _n.endswith("X") else 2), _n))
                        return (2, (_oi,))              # auxiliar: orden de lista (agrupado por equipo)
                    _sspec = [_sp for _, _sp in sorted(enumerate(_sspec), key=_bk)]
                    for _i, _sp in enumerate(_sspec):
                        _sp.bnc = _i + 1                # BNC secuencial 1..N (atributo real = .bnc)
                    _ms = spec.get("machines", [])
                    _bts = {m.get("bearing_type") for m in _ms}
                    _bt = "mixed" if len(_bts) > 1 else ("rolling" if "rolling" in _bts else "plain")
                    _nm = (_ms[0].get("name") if _ms else "Tren") or "Tren"
                    _m = SimMachine(name=_nm, fs=5120.0, sensors=_sspec, bearing_type=_bt, rpm=3000.0)
                    fill_form(_m)
                    _built["ok"] = True         # construcción real → el gate deja avanzar
                    _show_premium_layout(spec)  # mismo tren premium en 'Sensors & layout'
                    # Construir = paso del flujo completo → avanza al siguiente paso
                    # (Sensors & layout), sin saltarse el resto del flujo guiado.
                    _unlock_upto(cfg_tabs.indexOf(pg_sensors), switch=True)
                    QtWidgets.QMessageBox.information(
                        win, "Máquina construida",
                        f"{len(_sspec)} sondas aplicadas a la configuración.\n"
                        "Revisá en 'Sensors & layout' y seguí el flujo con 'Continuar'.")
                except Exception as _e2:  # noqa: BLE001
                    QtWidgets.QMessageBox.warning(win, "Constructor",
                                                  f"No se pudo aplicar la máquina:\n{_e2}")
            _train_builder.machineBuilt.connect(_on_machine_built)
            cfg_tabs.insertTab(1, _train_builder, "Constructor")     # tras Machine (paso 2 del flujo)
        except Exception as _be:  # noqa: BLE001
            print("Constructor de tren no disponible (QtWebEngine?):", _be)

        # ---------- Pestaña 2: Sensors & layout ----------
        pg_sensors = QtWidgets.QWidget(); sl = QtWidgets.QVBoxLayout(pg_sensors)
        leg = QtWidgets.QLabel(
            f"<span style='color:{SENSOR_COLORS['prox']}'>●</span> Proximity&nbsp;&nbsp;"
            f"<span style='color:{SENSOR_COLORS['vel']}'>●</span> Velocity&nbsp;&nbsp;"
            f"<span style='color:{SENSOR_COLORS['accel']}'>●</span> Accelerometer&nbsp;&nbsp;"
            f"<span style='color:{SENSOR_COLORS['keyphasor']}'>●</span> Keyphasor"
            f"&nbsp;&nbsp;&nbsp;<span style='color:#8aa0b6'>API 670 angle: from TDC · "
            f"R=clockwise · L=counter-clockwise (45°L+45°R=90°)</span>")
        sl.addWidget(leg)
        canv = QtWidgets.QHBoxLayout()
        # 9 columnas visibles + 6 OCULTAS (norma API 670): full_scale, active, coupling, unit,
        # keyphasor_ref, pair_ref. La tabla es la fuente única; el "Channel editor" edita todo.
        _COL_FS, _COL_ACT, _COL_COUP, _COL_UNIT, _COL_KPH, _COL_PAIR, _COL_PLANE = 9, 10, 11, 12, 13, 14, 15
        tblc = QtWidgets.QTableWidget(0, 16)
        tblc.setHorizontalHeaderLabels(["Channel", "Type", "BNC", "Sensit. (mV/EU)",
                                        "Angle°", "Side", "Gap (V)", "Alarm", "Danger",
                                        "FullScale", "Active", "Coupling", "Unit", "Keyphasor",
                                        "Pair", "Plane"])
        # En 'Sensors & layout' solo LO BÁSICO: Channel/Type/BNC/Angle/Side. Sensit/Gap/
        # Alarm/Danger + avanzados = 'Channel editor' (ahí se editan) → tabla limpia.
        for _c in (3, 6, 7, 8, _COL_FS, _COL_ACT, _COL_COUP, _COL_UNIT, _COL_KPH, _COL_PAIR, _COL_PLANE):
            tblc.setColumnHidden(_c, True)
        for _c in (0, 1, 2, 4, 5):
            tblc.horizontalHeader().setSectionResizeMode(_c, QtWidgets.QHeaderView.Stretch)
        tblc.verticalHeader().setVisible(False)
        tblc.setAlternatingRowColors(True)
        tblc.setShowGrid(False)
        tblc.verticalHeader().setDefaultSectionSize(26)      # filas compactas (combos no gigantes)
        tblc.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        tblc.setMinimumHeight(240); tblc.setMaximumWidth(520)
        canv.addWidget(tblc, 2)
        brg_plot = pg.PlotWidget(); brg_plot.setBackground(PANEL); brg_plot.setAspectLocked(True)
        brg_plot.hideAxis("left"); brg_plot.hideAxis("bottom"); brg_plot.setMenuEnabled(False)
        brg_plot.setMinimumWidth(420)
        brg_plot.setTitle("Machine layout", color=NAVY, size="10pt")
        _brg_vb = brg_plot.getViewBox()              # diagrama FIJO (sin pan/zoom/rueda)
        _brg_vb.setMouseEnabled(x=False, y=False); _brg_vb.setMenuEnabled(False)
        _brg_vb.wheelEvent = lambda ev, axis=None: None
        try:
            brg_plot.getPlotItem().hideButtons()
        except Exception:  # noqa: BLE001
            pass
        # Visual = SOLO el tren premium (igual al Constructor). Se quitó el sketch
        # pyqtgraph de ángulos (crudo); los ángulos X/Y viven en la tabla (ANGLE°/
        # SIDE). Si una máquina se CARGA sin build, se sintetiza un tren genérico
        # desde los cojinetes de la tabla → el visor nunca queda vacío. brg_plot se
        # mantiene vivo (draw_bearing escribe ahí sin romper) pero NO se muestra si
        # hay visor premium; es el fallback solo cuando no hay QtWebEngine.
        _train_viewer = None
        try:
            from field_ui.builder import TrainViewer
            _train_viewer = TrainViewer()
            _layout_ui["viewer"] = _train_viewer
            canv.addWidget(_train_viewer, 3)
            brg_plot.setParent(pg_sensors); brg_plot.hide()   # vive para draw_bearing, no se muestra
        except Exception:  # noqa: BLE001
            _train_viewer = None
            canv.addWidget(brg_plot, 3)                   # sin QtWebEngine → sketch
        sl.addLayout(canv, 1)
        r_sb = QtWidgets.QHBoxLayout()
        btn_add = QtWidgets.QPushButton("+ Sensor"); btn_del = QtWidgets.QPushButton("– Remove")
        for b in (btn_add, btn_del): r_sb.addWidget(b)
        r_sb.addStretch(1); sl.addLayout(r_sb)
        cfg_tabs.addTab(pg_sensors, "Sensors & layout")

        # ---------- Pestaña 3: Acquisition (avanzada, por norma) ----------
        pg_acq = QtWidgets.QWidget(); al = QtWidgets.QVBoxLayout(pg_acq); al.setSpacing(9)
        al.addWidget(_subhdr("Train-wide"))
        ra = QtWidgets.QHBoxLayout()
        ra.addWidget(QtWidgets.QLabel("Sampling (Hz):"))
        sp_fs = QtWidgets.QSpinBox(); sp_fs.setRange(256, 102400); sp_fs.setSingleStep(1280)
        sp_fs.setToolTip("Muestreo del DAQ (S/s por canal). Se auto-ajusta a las RPM (Fmax = fs/2.56,\n"
                         "cubre ~1X..30X). Puedes sobre-escribirlo. Tope NI-9229 = 50000 S/s.")
        ra.addWidget(sp_fs)

        # Auto-fs por RPM (regla Bently Fmax = fs/2.56): elige el fs estándar más chico
        # cuyo Fmax cubra ~12X del giro. El usuario puede sobre-escribirlo después.
        def _auto_fs_for_rpm(*_):
            try:
                rpm = float(sp_rpm.value())
            except Exception:  # noqa: BLE001
                return
            if rpm <= 0:
                return
            f1x = rpm / 60.0
            fmax_need = 30.0 * f1x                      # cubrir hasta ~30× (armónicos, roces)
            STD = [2560, 5120, 12800, 25600]           # fs estándar (dentro del tope 9229)
            chosen = next((s for s in STD if s / 2.56 >= fmax_need), STD[-1])
            if int(sp_fs.value()) != chosen:
                sp_fs.setValue(chosen)
        sp_rpm.valueChanged.connect(_auto_fs_for_rpm)
        ra.addWidget(QtWidgets.QLabel("Frequency:"))
        cb_frequ = QtWidgets.QComboBox(); cb_frequ.addItems(["CPM", "Hz"])
        cb_frequ.setToolTip("Unidad de frecuencia en los gráficos.\nCPM = ciclos/min (turbomáquinas).  Hz = ciclos/s.")
        ra.addWidget(cb_frequ)
        ra.addWidget(QtWidgets.QLabel("Waveform:"))
        cb_wfmode = QtWidgets.QComboBox(); cb_wfmode.addItems(["synchronous", "asynchronous"])
        cb_wfmode.setToolTip("synchronous = muestreo por vuelta (order tracking, requiere keyphasor;\n"
                             "ideal órbita/Bode).  asynchronous = por tiempo (sin keyphasor).")
        ra.addWidget(cb_wfmode)
        ra.addWidget(QtWidgets.QLabel("Samples/rev:"))
        sp_sprev = QtWidgets.QSpinBox(); sp_sprev.setRange(0, 4096); sp_sprev.setValue(128)
        sp_sprev.setToolTip("Muestras por revolución (order tracking, estándar Bently para órbitas).\n"
                            "128 = órbita limpia + hasta ~50×. 256 = hasta ~100×. 0 = automático.")
        ra.addWidget(sp_sprev)
        ra.addWidget(QtWidgets.QLabel("Averages:"))
        sp_avg = QtWidgets.QSpinBox(); sp_avg.setRange(1, 64); sp_avg.setValue(4)
        sp_avg.setToolTip("Promedios espectrales. Más promedios = espectro más limpio pero más lento.\n"
                          "Estable: 4–8.  Transitorio (arranque/parada): 1 (no se promedia en rampa).")
        ra.addWidget(sp_avg)

        # Regla del libro: en transitorio (arranque/parada) NO se promedia (la velocidad
        # cambia) → Averages = 1 automático; en estable vuelve a 4. Sigue al modo.
        def _avg_for_mode(*_):
            steady = (cb_mode.currentText() == MODE_LABELS["estable"])
            sp_avg.setValue(4 if steady else 1)
        cb_mode.currentTextChanged.connect(_avg_for_mode)
        ra.addWidget(QtWidgets.QLabel("Window:"))
        cb_win = QtWidgets.QComboBox(); cb_win.addItems(["hanning", "flattop", "uniform"])
        cb_win.setToolTip("Ventana FFT.\nhanning = general (buena resolución).  "
                          "flattop = exactitud de amplitud.  uniform = transitorios/impacto.")
        ra.addWidget(cb_win)
        ra.addStretch(1); al.addLayout(ra)
        r_ord = QtWidgets.QHBoxLayout()
        r_ord.addWidget(QtWidgets.QLabel("Orders (×rpm):"))
        o_half = QtWidgets.QCheckBox("½X"); o_1x = QtWidgets.QCheckBox("1X"); o_1x.setChecked(True)
        o_2x = QtWidgets.QCheckBox("2X"); o_2x.setChecked(True); o_3x = QtWidgets.QCheckBox("3X")
        for _c in (o_half, o_1x, o_2x, o_3x):
            r_ord.addWidget(_c)
        r_ord.addStretch(1); al.addLayout(r_ord)

        # Bandas por tipo de sensor (proximidad baja freq · acelerómetro alta freq)
        al.addWidget(_subhdr("Acquisition band per sensor type (ISO 20816 / API 670)"))
        acq_band = {}
        _band_def = {"proximity": (1000, 2, "1600"), "velometer": (2000, 2, "1600"),
                     "accelerometer": (10000, 10, "3200")}
        for _t, _lab in [("proximity", "Proximity"), ("velometer", "Velocity"),
                         ("accelerometer", "Accelerometer")]:
            _fx, _fn, _ln = _band_def[_t]
            rb = QtWidgets.QHBoxLayout()
            _dot = SENSOR_COLORS.get({"proximity": "prox", "velometer": "vel",
                                      "accelerometer": "accel"}[_t], "#8b5cf6")
            _l = QtWidgets.QLabel(f"<span style='color:{_dot}'>●</span> {_lab}"); _l.setMinimumWidth(120)
            rb.addWidget(_l)
            rb.addWidget(QtWidgets.QLabel("Fmin (Hz):")); _wfn = _dsp(0, 2000, _fn, 1); rb.addWidget(_wfn)
            rb.addWidget(QtWidgets.QLabel("Fmax (Hz):")); _wfx = _dsp(50, 40000, _fx, 100); rb.addWidget(_wfx)
            rb.addWidget(QtWidgets.QLabel("Lines:"))
            _wln = QtWidgets.QComboBox(); _wln.addItems(["400", "800", "1600", "3200", "6400"])
            _wln.setCurrentText(_ln); rb.addWidget(_wln)
            rb.addStretch(1); al.addLayout(rb)
            acq_band[_t] = (_wfx, _wfn, _wln)

        lbl_acq_df = QtWidgets.QLabel(""); lbl_acq_df.setStyleSheet("color:#8aa0b6; font-weight:600;")
        al.addWidget(lbl_acq_df)
        al.addWidget(QtWidgets.QLabel(
            "<i style='color:#94a3b8'>El resumen completo por canal (pareo, keyphasor, banda) "
            "está en la pestaña <b>Summary</b>.</i>"))

        # Banda de MEDICIÓN del Direct/overall por tipo de sensor (distinta del Fmax del
        # espectro). Default por norma; editable. El Direct se filtra a esta banda → quita
        # deriva DC/runout térmico (HP) y grass HF (LP). 1X/2X no se afectan (vector síncrono).
        al.addWidget(_subhdr("Measurement band — Direct/overall (API 670 / ISO 20816)"))
        from core.remote_monitoring.sim_machine import BAND_DEFAULTS as _BD
        meas_band = {}
        _mb_lab = {"prox": "Proximity (displacement)", "vel": "Velocity",
                   "accel": "Accelerometer (velocity)"}
        for _k in ("prox", "vel", "accel"):
            _mn, _mx = _BD[_k]
            rb = QtWidgets.QHBoxLayout()
            _dot = SENSOR_COLORS.get(_k, "#8b5cf6")
            _l = QtWidgets.QLabel(f"<span style='color:{_dot}'>●</span> {_mb_lab[_k]}")
            _l.setMinimumWidth(200); rb.addWidget(_l)
            rb.addWidget(QtWidgets.QLabel("Fmin (Hz):")); _wmn = _dsp(0, 2000, _mn, 1); rb.addWidget(_wmn)
            rb.addWidget(QtWidgets.QLabel("Fmax (Hz):")); _wmx = _dsp(50, 40000, _mx, 50); rb.addWidget(_wmx)
            rb.addStretch(1); al.addLayout(rb)
            meas_band[_k] = (_wmn, _wmx)
        al.addWidget(QtWidgets.QLabel(
            "<i style='color:#94a3b8'>Proximidad 1–1000 Hz (API 670/ISO 7919) · "
            "velocidad/acelerómetro 10–1000 Hz (ISO 20816). Solo afecta el Direct.</i>"))
        al.addStretch(1)
        cfg_tabs.addTab(pg_acq, "Acquisition")

        def _band_ap(t):
            """AcquisitionParams del tipo t desde los widgets de banda + train-wide."""
            from core.remote_monitoring.config import AcquisitionParams
            fx, fn, ln = acq_band[t]
            orders = [v for v, c in ((0.5, o_half), (1.0, o_1x), (2.0, o_2x), (3.0, o_3x)) if c.isChecked()]
            return AcquisitionParams(
                fmax_hz=float(fx.value()), fmin_hz=float(fn.value()), lines=int(ln.currentText()),
                averages=int(sp_avg.value()), window=cb_win.currentText(),
                samples_per_rev=int(sp_sprev.value()), waveform_mode=cb_wfmode.currentText(),
                orders=orders or [1.0], freq_unit=("cpm" if cb_frequ.currentText() == "CPM" else "hz"))

        def _acq_cell(text, bold=False, fg=None):
            it = QtWidgets.QTableWidgetItem(text)
            it.setFlags(QtCore.Qt.ItemIsEnabled)
            if fg:
                it.setForeground(QtGui.QColor(fg))
            if bold:
                f = it.font(); f.setBold(True); it.setFont(f)
            return it

        def _refresh_acq_info():
            # Read-only: muestra los canales EN ORDEN con su pareo/keyphasor (que se EDITAN
            # en 'Channel editor') y la banda de adquisición por tipo de sensor (editable arriba).
            try:
                _pfx, _pfn, _pln = acq_band["proximity"]
                fx = float(_pfx.value()); ln = int(_pln.currentText())
                df = fx / ln if ln else 0.0
                orders = [s for s, c in (("½X", o_half), ("1X", o_1x), ("2X", o_2x), ("3X", o_3x))
                          if c.isChecked()]
                lbl_acq_df.setText(f"Proximity Δf = {df:.2f} Hz · {cb_wfmode.currentText()} · "
                                   f"{sp_avg.value()} avg · orders {', '.join(orders) or '—'} · "
                                   f"{cb_frequ.currentText()}")
            except Exception:  # noqa: BLE001
                pass
        for _bw in acq_band.values():
            _bw[0].valueChanged.connect(lambda *_: _refresh_acq_info())
            _bw[2].currentTextChanged.connect(lambda *_: _refresh_acq_info())
        for _cw in (o_half, o_1x, o_2x, o_3x):
            _cw.stateChanged.connect(lambda *_: _refresh_acq_info())
        for _w in (cb_wfmode, cb_frequ):
            _w.currentTextChanged.connect(lambda *_: _refresh_acq_info())
        sp_avg.valueChanged.connect(lambda *_: _refresh_acq_info())
        cfg_tabs.currentChanged.connect(lambda *_: _refresh_acq_info())

        # ---------- Pestaña: Channel editor (maestro-detalle, por norma API 670) ----------
        # Dial de orientación de sonda estilo System1: 0°=TDC arriba, R horario,
        # L antihorario; punto vivo en la posición absoluta mientras se edita.
        class ProbeDial(QtWidgets.QWidget):
            def __init__(self, parent=None):
                super().__init__(parent)
                self._ang = 0.0
                self._side = ""
                self.setFixedSize(136, 136)
                self.setToolTip("Posición de la sonda · 0°=arriba (TDC) · R=horario · L=antihorario")

            def set_probe(self, ang, side):
                try:
                    self._ang = float(ang or 0)
                except Exception:  # noqa: BLE001
                    self._ang = 0.0
                s = (side or "").strip().upper()
                self._side = s if s in ("R", "L") else ""
                self.update()

            def _abs(self):
                a = self._ang % 360.0
                return (-a) % 360.0 if self._side == "L" else a

            def paintEvent(self, ev):  # noqa: N802
                import math
                p = QtGui.QPainter(self)
                p.setRenderHint(QtGui.QPainter.Antialiasing)
                w, h = self.width(), self.height()
                cx, cy = w / 2.0, h / 2.0
                R = min(w, h) / 2.0 - 18
                p.setPen(QtGui.QPen(QtGui.QColor("#27425e"), 2))
                p.setBrush(QtGui.QColor("#0e1823"))
                p.drawEllipse(QtCore.QPointF(cx, cy), R, R)
                # ticks cada 45°
                p.setPen(QtGui.QPen(QtGui.QColor("#3a5570"), 1))
                for deg in range(0, 360, 45):
                    a = math.radians(deg)
                    p.drawLine(QtCore.QPointF(cx + (R - 6) * math.sin(a), cy - (R - 6) * math.cos(a)),
                               QtCore.QPointF(cx + R * math.sin(a), cy - R * math.cos(a)))
                f = p.font(); f.setPointSize(7); f.setBold(True); p.setFont(f)
                p.setPen(QtGui.QColor("#8aa0b6"))
                p.drawText(QtCore.QRectF(cx - 14, cy - R - 15, 28, 12), QtCore.Qt.AlignCenter, "0°")
                p.drawText(QtCore.QRectF(cx - 16, cy + R + 3, 32, 12), QtCore.Qt.AlignCenter, "180°")
                p.setPen(QtGui.QColor("#2f84c4"))
                p.drawText(QtCore.QRectF(cx + R + 1, cy - 7, 14, 14), QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, "R")
                p.setPen(QtGui.QColor("#e6b93f"))
                p.drawText(QtCore.QRectF(cx - R - 15, cy - 7, 14, 14), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, "L")
                # eje (centro)
                p.setPen(QtCore.Qt.NoPen); p.setBrush(QtGui.QColor("#6f8aa2"))
                p.drawEllipse(QtCore.QPointF(cx, cy), 3.2, 3.2)
                # sonda
                ab = math.radians(self._abs())
                px, py = cx + R * math.sin(ab), cy - R * math.cos(ab)
                col = (QtGui.QColor("#2f84c4") if self._side == "R"
                       else QtGui.QColor("#e6b93f") if self._side == "L"
                       else QtGui.QColor("#34d399"))
                p.setPen(QtGui.QPen(col, 2)); p.drawLine(QtCore.QPointF(cx, cy), QtCore.QPointF(px, py))
                p.setBrush(col); p.setPen(QtGui.QPen(QtGui.QColor("#07121c"), 1.5))
                p.drawEllipse(QtCore.QPointF(px, py), 7, 7)
                # lectura centro-abajo
                f.setPointSize(8); p.setFont(f); p.setPen(QtGui.QColor("#e8f0f8"))
                _lbl = f"{self._ang:g}°{self._side}" if self._side else f"{self._ang:g}°"
                p.drawText(QtCore.QRectF(0, cy + 8, w, 14), QtCore.Qt.AlignHCenter, _lbl)
                p.end()

        pg_ched = QtWidgets.QWidget(); cl = QtWidgets.QVBoxLayout(pg_ched); cl.setSpacing(8)
        _ched_row = {"r": None, "busy": False}
        hrow = QtWidgets.QHBoxLayout()
        hrow.addWidget(QtWidgets.QLabel("Channel:"))
        cb_ched = QtWidgets.QComboBox(); cb_ched.setMinimumWidth(180); hrow.addWidget(cb_ched)
        btn_ch_prev = QtWidgets.QPushButton("‹"); btn_ch_next = QtWidgets.QPushButton("›")
        _navbtn = ("QPushButton{background:transparent;color:#94a3b8;border:none;font-size:18px;"
                   "font-weight:700;padding:0 6px;} QPushButton:hover{color:#12467f;}"
                   "QPushButton:disabled{color:#d6deea;}")
        for _b in (btn_ch_prev, btn_ch_next):
            _b.setFixedWidth(26); _b.setToolTip("Previous / next channel"); _b.setStyleSheet(_navbtn)
            hrow.addWidget(_b)
        lbl_ch_bearing = QtWidgets.QLabel(""); lbl_ch_bearing.setStyleSheet("color:#8aa0b6;")
        hrow.addWidget(lbl_ch_bearing); hrow.addStretch(1)
        cl.addLayout(hrow)

        def _mkspin(mn, mx, step=1.0, dec=2, val=0.0):
            s = QtWidgets.QDoubleSpinBox(); s.setDecimals(dec); s.setRange(mn, mx)
            s.setSingleStep(step); s.setValue(val); return s

        e_point = QtWidgets.QLineEdit()
        e_bnc = QtWidgets.QSpinBox(); e_bnc.setRange(1, 64)
        e_bearing = QtWidgets.QSpinBox(); e_bearing.setRange(1, 24)
        e_bearing.setToolTip("Cojinete/plano donde está montado el sensor.\n"
                             "El keyphasor puede ir en CUALQUIER cojinete (y puede haber varios).")
        e_active = QtWidgets.QCheckBox("Active (collects data)"); e_active.setChecked(True)
        e_type = QtWidgets.QComboBox(); e_type.addItems([l for l, _ in _KIND_LABELS])
        e_sens = _mkspin(0, 100000, 10, 2, 200)
        e_unit = QtWidgets.QComboBox(); e_unit.addItems(["mil pp", "um pp", "mm/s rms", "in/s pk", "g rms", "pulses/rev"])
        e_coup = QtWidgets.QComboBox(); e_coup.addItems(["DC", "AC", "IEPE"])
        e_full = _mkspin(0, 100000, 1, 2, 0)
        e_gap = _mkspin(-30, 30, 0.1, 2, 0)
        e_ang = _mkspin(0, 360, 5, 1, 0)
        e_side = QtWidgets.QComboBox(); e_side.addItems(_SIDES)
        e_kph = QtWidgets.QComboBox(); e_pair = QtWidgets.QComboBox()
        e_alert = _mkspin(0, 100000, 0.1, 3, 0)
        e_danger = _mkspin(0, 100000, 0.1, 3, 0)

        def _grp(title, pairs):
            cl.addWidget(_subhdr(title))
            row = QtWidgets.QHBoxLayout()
            for i, (lab, w) in enumerate(pairs):
                if lab:
                    row.addWidget(QtWidgets.QLabel(lab))
                try:
                    w.setMinimumWidth(150); w.setMaximumWidth(220)   # tamaño natural, no estirado
                except Exception:  # noqa: BLE001
                    pass
                row.addWidget(w)
                if i < len(pairs) - 1:
                    row.addSpacing(18)
            row.addStretch(1)                                        # espacio sobrante a la derecha
            cl.addLayout(row)

        _grp("Identification (API 670)", [("Point:", e_point), ("BNC:", e_bnc),
                                          ("Bearing:", e_bearing), ("", e_active)])
        _grp("Transducer", [("Type:", e_type), ("Sensitivity mV/EU:", e_sens),
                            ("Unit:", e_unit), ("Coupling:", e_coup)])
        _grp("", [("Full-scale (EU):", e_full), ("Gap/Bias (V):", e_gap)])
        probe_dial = ProbeDial()
        cl.addWidget(_subhdr("Orientation (TDC top · R clockwise · L counter-clockwise)"))
        _orow = QtWidgets.QHBoxLayout()
        _ocol = QtWidgets.QVBoxLayout()
        for _lab, _wd in (("Angle°:", e_ang), ("Side:", e_side)):
            _rr = QtWidgets.QHBoxLayout(); _rr.addWidget(QtWidgets.QLabel(_lab))
            _wd.setMinimumWidth(150); _wd.setMaximumWidth(220)
            _rr.addWidget(_wd); _rr.addStretch(1); _ocol.addLayout(_rr)
        _ocol.addStretch(1)
        _orow.addLayout(_ocol); _orow.addSpacing(24)
        _orow.addWidget(probe_dial); _orow.addStretch(1)
        cl.addLayout(_orow)
        _grp("Associations (phase reference + orbit pair)",
             [("Associated keyphasor:", e_kph), ("X/Y pair (orbit):", e_pair)])
        _grp("Alarms (API 670 / ISO 20816)", [("Alert:", e_alert), ("Danger:", e_danger)])

        btn_ch_apply = QtWidgets.QPushButton("✓ Apply to channel")
        btn_ch_apply.setStyleSheet(
            "QPushButton{background:#10b981;color:white;border:none;font-weight:800;"
            "padding:9px 18px;border-radius:8px;} QPushButton:hover{background:#0e9f6e;}")
        lbl_ch_ok = QtWidgets.QLabel(""); lbl_ch_ok.setStyleSheet("color:#34d399;font-weight:700;")
        arow = QtWidgets.QHBoxLayout(); arow.addStretch(1)
        arow.addWidget(lbl_ch_ok); arow.addWidget(btn_ch_apply)
        cl.addLayout(arow); cl.addStretch(1)
        # Justo DESPUÉS de "Sensors & layout" (índice dinámico: el Constructor
        # va antes y desplaza las posiciones fijas → calcular con indexOf).
        cfg_tabs.insertTab(cfg_tabs.indexOf(pg_sensors) + 1, pg_ched, "Channel editor")

        def _cell(r, c):
            it = tblc.item(r, c)
            return it.text() if it else ""

        def _all_names():
            return [_cell(r, 0) for r in range(tblc.rowCount()) if tblc.item(r, 0)]

        def _kph_names():
            out = []
            for r in range(tblc.rowCount()):
                w = tblc.cellWidget(r, 1)
                if w and _KIND_BY_LABEL.get(w.currentText()) == "keyphasor":
                    out.append(_cell(r, 0))
            return out

        def _ched_load_row(r):
            if r is None or r < 0 or r >= tblc.rowCount():
                return
            _ched_row["busy"] = True
            _ched_row["r"] = r
            names = _all_names()
            e_point.setText(_cell(r, 0))
            w = tblc.cellWidget(r, 1)
            e_type.setCurrentText(w.currentText() if w else "Accelerometer")
            e_bnc.setValue(int(float(_cell(r, 2) or 1)))
            e_sens.setValue(float(_cell(r, 3) or 0))
            e_ang.setValue(float(_cell(r, 4) or 0))
            sw = tblc.cellWidget(r, 5)
            e_side.setCurrentText(sw.currentText() if sw else "—")
            e_gap.setValue(float(_cell(r, 6) or 0))
            e_alert.setValue(float(_cell(r, 7) or 0))
            e_danger.setValue(float(_cell(r, 8) or 0))
            e_full.setValue(float(_cell(r, _COL_FS) or 0))
            e_active.setChecked((_cell(r, _COL_ACT) or "1") != "0")
            e_coup.setCurrentText(_cell(r, _COL_COUP) or "IEPE")
            e_unit.setCurrentText(_cell(r, _COL_UNIT) or "g rms")
            e_kph.clear(); e_kph.addItems(["—"] + _kph_names())
            e_kph.setCurrentText(_cell(r, _COL_KPH) or "—")
            e_pair.clear(); e_pair.addItems(["—"] + [n for n in names if n != _cell(r, 0)])
            e_pair.setCurrentText(_cell(r, _COL_PAIR) or "—")
            try:
                e_bearing.setValue(int(float(_cell(r, _COL_PLANE) or (_bearing_no(_cell(r, 0)) or 1))))
            except Exception:  # noqa: BLE001
                e_bearing.setValue(1)
            lbl_ch_bearing.setText("")
            lbl_ch_ok.setText("")
            probe_dial.set_probe(e_ang.value(), e_side.currentText())
            _ched_row["busy"] = False

        def _ched_apply():
            r = _ched_row["r"]
            if r is None or r >= tblc.rowCount():
                return
            def _set(c, v):
                it = tblc.item(r, c)
                if it:
                    it.setText(v)
                else:
                    tblc.setItem(r, c, QtWidgets.QTableWidgetItem(v))
            _set(0, e_point.text() or f"CH{r}")
            w = tblc.cellWidget(r, 1)
            if w:
                w.setCurrentText(e_type.currentText())
            _set(2, str(e_bnc.value())); _set(3, f"{e_sens.value():g}"); _set(4, f"{e_ang.value():g}")
            sw = tblc.cellWidget(r, 5)
            if sw:
                sw.setCurrentText(e_side.currentText())
            _set(6, f"{e_gap.value():g}"); _set(7, f"{e_alert.value():g}"); _set(8, f"{e_danger.value():g}")
            _set(_COL_FS, f"{e_full.value():g}"); _set(_COL_ACT, "1" if e_active.isChecked() else "0")
            _set(_COL_COUP, e_coup.currentText()); _set(_COL_UNIT, e_unit.currentText())
            _set(_COL_KPH, "" if e_kph.currentText() == "—" else e_kph.currentText())
            _set(_COL_PAIR, "" if e_pair.currentText() == "—" else e_pair.currentText())
            _set(_COL_PLANE, str(int(e_bearing.value())))
            _color_name_cell(r); draw_bearing()
            _ched_refresh_selector(); _refresh_acq_info()
            lbl_ch_ok.setText("✓ Applied")

        def _ched_refresh_selector():
            cur = cb_ched.currentText()
            cb_ched.blockSignals(True); cb_ched.clear(); cb_ched.addItems(_all_names())
            if cur in _all_names():
                cb_ched.setCurrentText(cur)
            cb_ched.blockSignals(False)

        def _ched_live_orient(*_):
            # Angle/Side/Bearing se reflejan EN VIVO en el diagrama (sin apretar Apply).
            r = _ched_row.get("r")
            if _ched_row.get("busy") or r is None or r >= tblc.rowCount():
                return

            def _put(col, val):
                it = tblc.item(r, col)
                if it:
                    it.setText(val)
                else:
                    tblc.setItem(r, col, QtWidgets.QTableWidgetItem(val))
            _put(4, f"{e_ang.value():g}")
            _put(_COL_PLANE, str(int(e_bearing.value())))
            sw = tblc.cellWidget(r, 5)
            if sw:
                sw.setCurrentText(e_side.currentText())
            draw_bearing()

        cb_ched.currentIndexChanged.connect(lambda i: _ched_load_row(i))
        # El dial sigue a los spinners SIEMPRE (visual puro, sin depender de fila activa).
        e_ang.valueChanged.connect(lambda *_: probe_dial.set_probe(e_ang.value(), e_side.currentText()))
        e_side.currentTextChanged.connect(lambda *_: probe_dial.set_probe(e_ang.value(), e_side.currentText()))
        e_ang.valueChanged.connect(_ched_live_orient)
        e_side.currentTextChanged.connect(_ched_live_orient)
        e_bearing.valueChanged.connect(_ched_live_orient)
        btn_ch_apply.clicked.connect(_ched_apply)
        btn_ch_prev.clicked.connect(lambda: cb_ched.setCurrentIndex(max(0, cb_ched.currentIndex() - 1)))
        btn_ch_next.clicked.connect(
            lambda: cb_ched.setCurrentIndex(min(cb_ched.count() - 1, cb_ched.currentIndex() + 1)))

        def _sensors_selected(r):
            if r is not None and r >= 0:
                cb_ched.setCurrentIndex(r)

        tblc.itemSelectionChanged.connect(lambda: _sensors_selected(tblc.currentRow()))

        # ---------- Pestaña: Validation (API 670 / ISO 20816) ----------
        pg_val = QtWidgets.QWidget(); vl = QtWidgets.QVBoxLayout(pg_val); vl.setSpacing(8)
        vtop = QtWidgets.QHBoxLayout()
        vtop.addWidget(QtWidgets.QLabel(
            "<b>Validation</b> <span style='color:#8aa0b6'>— API 670 / ISO 20816 · runs on the "
            "current configuration</span>"))
        vtop.addStretch(1)
        btn_validate = QtWidgets.QPushButton("↻ Validate now")
        btn_validate.setStyleSheet(
            "QPushButton{background:#12467f;color:white;border:none;font-weight:700;"
            "padding:7px 15px;border-radius:7px;} QPushButton:hover{background:#0e3a6b;}")
        vtop.addWidget(btn_validate); vl.addLayout(vtop)
        val_summary = QtWidgets.QLabel(""); val_summary.setStyleSheet("font-size:14px;font-weight:700;")
        vl.addWidget(val_summary)
        val_out = QtWidgets.QTextEdit(); val_out.setReadOnly(True); vl.addWidget(val_out, 1)

        def _run_validation():
            try:
                from core.remote_monitoring.config import validate_setup
                setup = _form_to_setup()
                findings = validate_setup(setup)
            except Exception as e:  # noqa: BLE001
                val_summary.setText(""); val_out.setHtml(f"<i style='color:#b91c1c'>Error: {e}</i>")
                # fail-open: un fallo del validador NO debe bloquear la toma de datos
                if not act_stop.isEnabled():
                    act_start.setEnabled(True); acq_state["validated"] = True
                    _set_step("Listo")
                return
            ne = sum(1 for f in findings if f.level == "error")
            nw = sum(1 for f in findings if f.level == "warn")
            if ne:
                val_summary.setText(f"🔴 {ne} error(s) · 🟡 {nw} warning(s) — fix errors before measuring")
                val_summary.setStyleSheet("font-size:14px;font-weight:800;color:#b91c1c;")
            elif nw:
                val_summary.setText(f"🟡 {nw} warning(s) — review recommended")
                val_summary.setStyleSheet("font-size:14px;font-weight:800;color:#b45309;")
            else:
                val_summary.setText("🟢 Configuration valid — no findings")
                val_summary.setStyleSheet("font-size:14px;font-weight:800;color:#34d399;")
            # --- Gate de arranque (Fase 1): Start solo con 0 errores ---
            acq_state["validated"] = (ne == 0)
            if not act_stop.isEnabled():          # no tocar en medio de una adquisición
                act_start.setEnabled(ne == 0)
                act_start.setToolTip("" if ne == 0 else
                                     "Corrige los errores de Validation antes de iniciar.")
                _set_step("Listo" if ne == 0 else ("Validar" if (ne or nw) else "Configurar"))
                # Nota: la VISIBILIDAD de las acciones de datos ya NO depende de validar;
                # ahora es contextual por pestaña (solo en Monitoring/datos). La validación
                # solo controla si Start está HABILITADO (arriba).
            _ic = {"error": ("🔴", "#b91c1c"), "warn": ("🟡", "#b45309"), "ok": ("🟢", "#34d399")}
            rows = []
            for f in findings:
                ic, col = _ic.get(f.level, ("•", "#9db6cd"))
                rows.append(f"<div style='margin:4px 0'><span>{ic}</span> "
                            f"<span style='color:{col}'>{html.escape(f.message)}</span></div>")
            val_out.setHtml("<div style='font-family:Segoe UI,Arial;font-size:12.5px'>"
                            + "".join(rows) + "</div>")
        btn_validate.clicked.connect(_run_validation)
        cfg_tabs.insertTab(cfg_tabs.indexOf(pg_acq) + 1, pg_val, "Validation")
        cfg_tabs.currentChanged.connect(
            lambda *_: _run_validation() if cfg_tabs.currentWidget() is pg_val else None)

        # ---------- Pestaña: Summary (configuración completa, read-only) ----------
        pg_sum = QtWidgets.QWidget(); ul = QtWidgets.QVBoxLayout(pg_sum); ul.setSpacing(8)
        lbl_sum_hdr = QtWidgets.QLabel("")
        lbl_sum_hdr.setStyleSheet(f"background:{NAVY}; color:white; border-radius:10px; padding:12px 16px;")
        lbl_sum_hdr.setTextFormat(QtCore.Qt.RichText)
        ul.addWidget(lbl_sum_hdr)
        _SUM_COLS = ["Channel", "Brg", "Type", "BNC", "Sensit", "Unit", "Coupling", "Angle",
                     "Side", "FullScale", "Gap", "Alarm", "Danger", "Fmin", "Fmax", "Lines",
                     "Keyphasor", "Pair", "Active"]
        tbl_sum = QtWidgets.QTableWidget(0, len(_SUM_COLS))
        tbl_sum.setHorizontalHeaderLabels(_SUM_COLS)
        tbl_sum.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        tbl_sum.verticalHeader().setVisible(False)
        tbl_sum.setAlternatingRowColors(True); tbl_sum.setShowGrid(False)
        tbl_sum.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        tbl_sum.verticalHeader().setDefaultSectionSize(26)
        ul.addWidget(tbl_sum, 1)
        cfg_tabs.addTab(pg_sum, "Summary")

        def _refresh_summary():
            try:
                pfx, pfn, pln = acq_band["proximity"]
                lbl_sum_hdr.setText(
                    f"<span style='font-size:17px;font-weight:800'>{html.escape(ed_name.text() or '—')}</span>"
                    f"&nbsp;&nbsp;<span style='color:#8ec3ef'>{html.escape(ed_type.text() or '')}</span><br>"
                    f"<span style='color:#b7c6de;font-size:12px'>"
                    f"tag {html.escape(ed_tag.text() or '—')} · client {html.escape(ed_client.text() or '—')} · "
                    f"{html.escape(ed_loc.text() or '—')} &nbsp;|&nbsp; RPM {sp_rpm.value():.0f} · "
                    f"{cb_rot.currentText()} · {cb_brg.currentText()} · {sp_nbrg.value()} bearings &nbsp;|&nbsp; "
                    f"Sampling {sp_fs.value()} Hz · {cb_wfmode.currentText()} · {sp_avg.value()} avg · "
                    f"{cb_frequ.currentText()}</span>")
                tbl_sum.setRowCount(tblc.rowCount())
                for r in range(tblc.rowCount()):
                    def _g(c):
                        it = tblc.item(r, c); return it.text() if it else ""
                    tw = tblc.cellWidget(r, 1); typ = tw.currentText() if tw else "Accelerometer"
                    kind = _KIND_BY_LABEL.get(typ, "accel")
                    sw = tblc.cellWidget(r, 5); side = sw.currentText() if sw else "—"
                    _WTs = {"prox": "proximity", "vel": "velometer", "accel": "accelerometer"}
                    if kind == "keyphasor":
                        fmn, fmx, lns = "—", "—", "—"
                    else:
                        _bfx, _bfn, _bln = acq_band.get(_WTs.get(kind, "proximity"), acq_band["proximity"])
                        fmn, fmx, lns = f"{_bfn.value():g}", f"{_bfx.value():g}", _bln.currentText()
                    vals = [_g(0), _g(_COL_PLANE), typ, _g(2), _g(3), _g(_COL_UNIT), _g(_COL_COUP),
                            _g(4), side, _g(_COL_FS), _g(6), _g(7), _g(8), fmn, fmx, lns,
                            _g(_COL_KPH) or "—", _g(_COL_PAIR) or "—", ("✓" if _g(_COL_ACT) != "0" else "✗")]
                    for c, v in enumerate(vals):
                        cell = QtWidgets.QTableWidgetItem(v); cell.setFlags(QtCore.Qt.ItemIsEnabled)
                        if c == 0:
                            cell.setForeground(QtGui.QColor(SENSOR_COLORS.get(kind, "#8b5cf6")))
                            f = cell.font(); f.setBold(True); cell.setFont(f)
                        tbl_sum.setItem(r, c, cell)
            except Exception:  # noqa: BLE001
                pass
        cfg_tabs.currentChanged.connect(
            lambda *_: _refresh_summary() if cfg_tabs.currentWidget() is pg_sum else None)

        # ---------- Pestaña 4: Simulator (solo con simulador) ----------
        pg_sim = QtWidgets.QWidget(); sml = QtWidgets.QVBoxLayout(pg_sim); sml.setSpacing(10)
        rr = QtWidgets.QHBoxLayout()
        rr.addWidget(QtWidgets.QLabel("Startup/Coastdown range  Start→"))
        sp_r0 = _dsp(0, 60000, 300); rr.addWidget(sp_r0)
        sp_r1 = _dsp(0, 60000, 6000); rr.addWidget(sp_r1)
        rr.addWidget(QtWidgets.QLabel("Ramp(s):")); sp_ramp = _dsp(1, 3600, 90, 5); rr.addWidget(sp_ramp)
        rr.addStretch(1); sml.addLayout(rr)
        r3 = QtWidgets.QHBoxLayout()
        r3.addWidget(QtWidgets.QLabel("Critical 1:")); sp_c1 = _dsp(0, 60000, 0); r3.addWidget(sp_c1)
        r3.addWidget(QtWidgets.QLabel("Critical 2:")); sp_c2 = _dsp(0, 60000, 0); r3.addWidget(sp_c2)
        r3.addWidget(QtWidgets.QLabel("Severity:")); sp_sev = _dsp(0, 3, 1.0, 0.25); r3.addWidget(sp_sev)
        r3.addWidget(QtWidgets.QLabel("Prox:"))
        cb_ph_p = QtWidgets.QComboBox(); cb_ph_p.addItems(PHENOMENA["prox"]); r3.addWidget(cb_ph_p)
        r3.addWidget(QtWidgets.QLabel("Vel:"))
        cb_ph_v = QtWidgets.QComboBox(); cb_ph_v.addItems(PHENOMENA["vel"]); r3.addWidget(cb_ph_v)
        r3.addWidget(QtWidgets.QLabel("Accel:"))
        cb_ph_a = QtWidgets.QComboBox(); cb_ph_a.addItems(PHENOMENA["accel"]); r3.addWidget(cb_ph_a)
        r3.addStretch(1); sml.addLayout(r3)
        sml.addWidget(QtWidgets.QLabel(
            "<i style='color:#8aa0b6'>Test-bench only: injects faults/criticals to validate the "
            "software without hardware. Not shown in field mode.</i>"))
        sml.addStretch(1)
        # El tab Simulator SOLO aparece en modo dev (WM_DEV=1). El producto de campo
        # es SOLO datos reales — nada de simulado visible para el usuario/cliente.
        if _is_sim and os.environ.get("WM_DEV"):
            cfg_tabs.addTab(pg_sim, "Simulator")
        else:
            # pg_sim no se agrega como tab → sin padre, Qt BORRA sus spinbox/combos
            # (crash 'QDoubleSpinBox already deleted'). Padre oculto los mantiene vivos
            # para que read_form/fill_form no rompan.
            pg_sim.setParent(win)
            pg_sim.hide()

        # ---------- Botones de acción (siempre visibles, debajo de las pestañas) ----------
        rb = QtWidgets.QHBoxLayout()
        btn_refresh = QtWidgets.QPushButton("✓ Apply changes")
        btn_refresh.setToolTip("Aplica los cambios (rotación, canales, ángulos…) al diagrama y "
                               "al resumen. No relanza ni mide.")
        btn_refresh.setStyleSheet(                          # MISMO estilo verde que Channel editor
            "QPushButton{background:#10b981;color:white;border:none;font-weight:800;"
            "padding:9px 18px;border-radius:8px;} QPushButton:hover{background:#0e9f6e;}")
        btn_next = QtWidgets.QPushButton("Continuar →")
        btn_next.setToolTip("Valida este paso y avanza al siguiente.")
        btn_next.setStyleSheet(
            "QPushButton{background:#1AAEE5;color:white;border:none;font-weight:800;"
            "padding:9px 20px;border-radius:8px;} QPushButton:hover{background:#1593c4;}")
        rb.addWidget(btn_refresh); rb.addWidget(btn_next); rb.addStretch(1)
        btn_save = QtWidgets.QPushButton("Save configuration")
        btn_apply = QtWidgets.QPushButton("Apply & measure")
        _redbtn = ("QPushButton{background:#f5484a;color:white;border:none;font-weight:700;"
                   "padding:8px 16px;border-radius:7px;} QPushButton:hover{background:#d63c3e;}")
        btn_save.setStyleSheet(_redbtn); btn_apply.setStyleSheet(_redbtn)
        btn_cloud = QtWidgets.QPushButton("Save machine to Watermelon System")
        btn_cloud.setStyleSheet(
            "QPushButton{background:#10b981;color:white;border:none;font-weight:700;"
            "padding:8px 16px;border-radius:7px;} QPushButton:hover{background:#0e9f6e;}")
        btn_savefile = QtWidgets.QPushButton("💾 Save to file…")   # guarda un .wmmachine a disco
        btn_savefile.setToolTip("Guarda la configuración/máquina a un archivo .wmmachine en el disco "
                                "(luego la abres con '📁 Open file…').")
        rb.addWidget(btn_cloud); rb.addWidget(btn_savefile); rb.addWidget(btn_save); rb.addWidget(btn_apply)
        cfg_ol.addLayout(rb)

        # --- Activar el rail de secciones: ocultar la barra de tabs y sincronizar ---
        cfg_tabs.tabBar().hide()
        cfg_rail.setStyleSheet(
            "QListWidget#cfgRail{background:#0e1823;border:1px solid %s;border-radius:10px;"
            "padding:6px;outline:0;}"
            "QListWidget#cfgRail::item{padding:13px 13px;border-radius:8px;color:%s;"
            "font-weight:600;font-size:13px;margin:2px 1px;}"
            "QListWidget#cfgRail::item:selected{background:%s;color:%s;"
            "border-left:3px solid %s;padding-left:10px;}"
            "QListWidget#cfgRail::item:disabled{color:#445268;}" % (LINE, MUTE, PANEL2, INK, CORN))

        def _sync_cfg_rail(*_):
            cfg_rail.blockSignals(True)
            if cfg_rail.count() != cfg_tabs.count():
                cfg_rail.clear()
                for _i in range(cfg_tabs.count()):
                    cfg_rail.addItem(QtWidgets.QListWidgetItem(f"  {_i + 1}   {cfg_tabs.tabText(_i)}"))
            for _i in range(cfg_tabs.count()):
                _it = cfg_rail.item(_i)
                if _it is not None:
                    _fl = _it.flags()
                    _it.setFlags(_fl | QtCore.Qt.ItemIsEnabled if cfg_tabs.isTabEnabled(_i)
                                 else _fl & ~QtCore.Qt.ItemIsEnabled)
            cfg_rail.setCurrentRow(cfg_tabs.currentIndex())
            cfg_rail.blockSignals(False)

        def _cfg_rail_clicked(_row):
            if 0 <= _row < cfg_tabs.count() and cfg_tabs.isTabEnabled(_row):
                cfg_tabs.setCurrentIndex(_row)
            else:                                   # sección bloqueada por gating → revertir
                cfg_rail.blockSignals(True); cfg_rail.setCurrentRow(cfg_tabs.currentIndex()); cfg_rail.blockSignals(False)

        cfg_rail.currentRowChanged.connect(_cfg_rail_clicked)
        cfg_tabs.currentChanged.connect(_sync_cfg_rail)
        _sync_cfg_rail()

        tabs.addTab(cfg_outer, "Configuration")

        import math as _math

        def _bearing_no(nm):
            d = "".join(ch for ch in (nm or "") if ch.isdigit())
            return int(d) if d else 0

        def _sibling_name(nm):
            """Nombre del sensor PAR (mismo cojinete, eje opuesto): 1Y↔1X, 1V↔1H, 2YA↔2XA."""
            s = nm or ""
            swap = {"Y": "X", "X": "Y", "V": "H", "H": "V",
                    "y": "x", "x": "y", "v": "h", "h": "v"}
            for i, ch in enumerate(s):
                if ch in swap:
                    return s[:i] + swap[ch] + s[i + 1:]
            return ""

        def _disp_angle(s, idx):
            """Ángulo para DIBUJAR el sensor: si tiene ángulo configurado, ese; si no,
            convención por nombre (Y=45°L, X=45°R, V=arriba, H=der.) para que no se
            encimen con el default 0°."""
            if abs(float(getattr(s, "angle", 0.0) or 0.0)) > 1e-6:
                return s.abs_angle()
            nm = (s.name or "").upper()
            if "Y" in nm: return 315.0
            if "X" in nm: return 45.0
            if "V" in nm: return 0.0
            if "H" in nm: return 90.0
            return (idx * 40) % 360

        def draw_bearing():
            """Esquema HORIZONTAL de la máquina: eje + un anillo por cojinete + TODOS los
            sensores como bolitas de color en su ángulo, con etiqueta. Diagrama fijo.
            Círculos y letras grandes para que se lea bien; separación amplia entre
            cojinetes para que las etiquetas no se encimen."""
            try:
                brg_plot.clear()
                m = read_form()
                # cojinete (plano) por sensor: columna Plane; si no, dígitos del nombre.
                plane_of = {}
                for r in range(tblc.rowCount()):
                    it0 = tblc.item(r, 0)
                    if not it0:
                        continue
                    pv = tblc.item(r, _COL_PLANE)
                    try:
                        plane_of[it0.text()] = int(pv.text()) if (pv and pv.text()) else (_bearing_no(it0.text()) or 1)
                    except Exception:  # noqa: BLE001
                        plane_of[it0.text()] = _bearing_no(it0.text()) or 1
                _pl = lambda s: plane_of.get(s.name, _bearing_no(s.name) or 1)
                meas = [s for s in m.sensors if s.kind != "keyphasor"]
                kph = [s for s in m.sensors if s.kind == "keyphasor"]
                brs = sorted({_pl(s) for s in meas} | {_pl(s) for s in kph}) or [1]
                S = 1.9                                   # separación entre cojinetes
                xpos = {b: i * S for i, b in enumerate(brs)}
                n = len(brs); xmax = (n - 1) * S
                th = np.linspace(0, 2 * np.pi, 90); R = 0.46
                brg_plot.plot([-0.95, xmax + 0.95], [0, 0], pen=pg.mkPen("#c9d6e8", width=9))  # eje
                for b in brs:
                    cx = xpos[b]
                    brg_plot.plot(cx + R * np.sin(th), R * np.cos(th), pen=pg.mkPen(NAVY, width=9))
                    lb = pg.TextItem(html=f"<div style='font-size:10pt;color:#8aa0b6;"
                                     f"font-weight:700'>Brg {b}</div>", anchor=(0.5, 0))
                    lb.setPos(cx, -R - 0.24); brg_plot.addItem(lb)
                    bs = [s for s in meas if _pl(s) == b]
                    for idx, s in enumerate(bs):
                        a = _math.radians(_disp_angle(s, idx))
                        dx, dy = _math.sin(a), _math.cos(a)
                        px, py = cx + (R + 0.02) * dx, (R + 0.02) * dy
                        col = SENSOR_COLORS.get(s.kind, "#8b5cf6")
                        brg_plot.addItem(pg.ScatterPlotItem([px], [py], symbol="o", size=22,
                                                            brush=col, pen=pg.mkPen("w", width=2)))
                        t = pg.TextItem(html=f"<div style='font-size:11pt;color:#0F1E3D;"
                                        f"font-weight:700'>{s.name.replace('_', '')}</div>",
                                        anchor=(0.5, 0.5))
                        t.setPos(cx + (R + 0.42) * dx, (R + 0.42) * dy); brg_plot.addItem(t)
                # keyphasor(s): triángulo ámbar bajo SU cojinete (puede haber varios, cualquier cojinete)
                for s in kph:
                    cx = xpos.get(_pl(s), -0.9)
                    brg_plot.addItem(pg.ScatterPlotItem([cx], [-R - 0.62], symbol="t1", size=18,
                                     brush=SENSOR_COLORS["keyphasor"], pen=pg.mkPen("w", width=1.5)))
                    tk = pg.TextItem(html=f"<div style='font-size:9pt;color:#b45309;"
                                     f"font-weight:700'>{s.name.replace('_', '')}</div>", anchor=(0.5, 0))
                    tk.setPos(cx, -R - 0.86); brg_plot.addItem(tk)
                # Indicador de giro BULLETPROOF: círculo + triángulo arriba que apunta a la
                # DERECHA (CW / horario) o a la IZQUIERDA (CCW / antihorario). Posición FIJA
                # arriba (siempre visible), sin matemática que pueda fallar.
                cw = (m.rotation == "CW")
                acx, acy, ar = -0.35, 1.42, 0.28
                _tc = np.linspace(0, 2 * np.pi, 80)
                brg_plot.plot(acx + ar * np.cos(_tc), acy + ar * np.sin(_tc),
                              pen=pg.mkPen("#12467f", width=4))
                brg_plot.addItem(pg.ScatterPlotItem(
                    [acx], [acy + ar], symbol=("t2" if cw else "t3"), size=22,
                    brush="#12467f", pen=pg.mkPen("w", width=1)))
                rot = pg.TextItem(html=f"<div style='font-size:14pt;color:#0F1E3D;font-weight:800'>"
                                  f"{'CW' if cw else 'CCW'}</div>", anchor=(0.5, 0.5))
                rot.setPos(acx, acy); brg_plot.addItem(rot)
                # Auto-encuadre honrando aspect-lock → se ven TODOS los cojinetes (con 5-6
                # antes se cortaba y solo mostraba los del medio).
                brg_plot.getViewBox().setRange(xRange=(-1.2, xmax + 1.2), yRange=(-1.1, 1.25),
                                               padding=0, disableAutoRange=True)
                brg_plot.getViewBox().autoRange(padding=0.06)
            except Exception:  # noqa: BLE001
                pass

        def _color_name_cell(r):
            w = tblc.cellWidget(r, 1)
            kind = _KIND_BY_LABEL.get(w.currentText(), "accel") if w else "accel"
            it = tblc.item(r, 0)
            if it:
                it.setForeground(QtGui.QColor(SENSOR_COLORS.get(kind, "#8b5cf6")))
                f = it.font(); f.setBold(True); it.setFont(f)

        _KIND_UC = {"prox": ("mil pp", "DC"), "vel": ("mm/s rms", "AC"),
                    "accel": ("g rms", "IEPE"), "keyphasor": ("pulses/rev", "DC")}

        def _add_sensor_row(s: SensorSpec):
            r = tblc.rowCount(); tblc.insertRow(r)
            tblc.setItem(r, 0, QtWidgets.QTableWidgetItem(s.name))
            cbk = QtWidgets.QComboBox(); cbk.addItems([l for l, _ in _KIND_LABELS])
            cbk.setCurrentText(_LABEL_BY_KIND.get(s.kind, "Accelerometer"))
            cbk.setMaximumHeight(22); cbk.setStyleSheet("QComboBox{min-height:0;padding:1px 6px;}")
            cbk.currentTextChanged.connect(lambda _t, rr=r: (_color_name_cell(rr), draw_bearing()))
            tblc.setCellWidget(r, 1, cbk)
            tblc.setItem(r, 2, QtWidgets.QTableWidgetItem(str(s.bnc)))
            tblc.setItem(r, 3, QtWidgets.QTableWidgetItem(f"{s.sensitivity:g}"))
            tblc.setItem(r, 4, QtWidgets.QTableWidgetItem(f"{s.angle:g}"))
            cbs = QtWidgets.QComboBox(); cbs.addItems(_SIDES)
            cbs.setCurrentText(s.side if s.side in ("R", "L") else "—")
            cbs.setMaximumHeight(22); cbs.setStyleSheet("QComboBox{min-height:0;padding:1px 6px;}")
            cbs.currentTextChanged.connect(lambda _t: draw_bearing())
            tblc.setCellWidget(r, 5, cbs)
            tblc.setItem(r, 6, QtWidgets.QTableWidgetItem(f"{s.gap:g}"))
            tblc.setItem(r, 7, QtWidgets.QTableWidgetItem(f"{s.alarm:g}"))
            tblc.setItem(r, 8, QtWidgets.QTableWidgetItem(f"{s.danger:g}"))
            # columnas avanzadas ocultas (defaults por tipo). SensorSpec no las trae → derivadas.
            _u, _cp = _KIND_UC.get(s.kind, ("g rms", "IEPE"))
            tblc.setItem(r, _COL_FS, QtWidgets.QTableWidgetItem(f"{getattr(s, 'full_scale', 0.0):g}"))
            tblc.setItem(r, _COL_ACT, QtWidgets.QTableWidgetItem("1"))
            tblc.setItem(r, _COL_COUP, QtWidgets.QTableWidgetItem(_cp))
            tblc.setItem(r, _COL_UNIT, QtWidgets.QTableWidgetItem(_u))
            tblc.setItem(r, _COL_KPH, QtWidgets.QTableWidgetItem(getattr(s, "keyphasor_ref", "") or ""))
            tblc.setItem(r, _COL_PAIR, QtWidgets.QTableWidgetItem(getattr(s, "pair_ref", "") or ""))
            tblc.setItem(r, _COL_PLANE, QtWidgets.QTableWidgetItem(str(_bearing_no(s.name) or 1)))
            _color_name_cell(r)

        def fill_form(m: SimMachine):
            # Cargar una máquina invalida el spec premium previo (un build posterior lo
            # vuelve a setear). Así el visor sintetiza desde la tabla al cargar.
            _layout_ui.pop("spec", None)
            # Robusto ante widgets borrados por Qt (igual que read_form): si un widget
            # del Simulador ya no existe en modo real, no revienta la carga completa.
            def _sw(fn):
                try:
                    fn()
                except Exception:  # noqa: BLE001
                    pass
            # Si el nombre es el default genérico del lanzador, arranca VACÍO (placeholder)
            # para que el usuario nombre su máquina — no se fuerza 'Rotor_Kit_Field'.
            _nm0 = "" if (m.name or "") in _GENERIC_MACHINE else m.name
            _sw(lambda: ed_name.setText(_nm0)); _sw(lambda: sp_fs.setValue(int(m.fs)))
            # Ficha del activo (tag/cliente/location/tipo) — ahora viaja con la máquina.
            _sw(lambda: ed_tag.setText(getattr(m, "tag", "") or ""))
            _sw(lambda: ed_client.setText(getattr(m, "client", "") or ""))
            _sw(lambda: ed_loc.setText(getattr(m, "location", "") or ""))
            _sw(lambda: ed_type.setText(getattr(m, "machine_type", "") or ""))
            _sw(lambda: cb_rot.setCurrentText(getattr(m, "rotation", "CCW")))
            _sw(lambda: cb_brg.setCurrentText(getattr(m, "bearing_type", "plain")))
            _sw(lambda: cb_mode.setCurrentText(MODE_LABELS.get(m.mode, MODE_LABELS["estable"])))
            _sw(lambda: sp_rpm.setValue(m.rpm)); _sw(lambda: sp_r0.setValue(m.rpm_start))
            _sw(lambda: sp_r1.setValue(m.rpm_end)); _sw(lambda: sp_ramp.setValue(m.ramp_s))
            _sw(lambda: sp_c1.setValue(m.crit1)); _sw(lambda: sp_c2.setValue(m.crit2))
            _sw(lambda: sp_sev.setValue(m.severity))
            _sw(lambda: cb_ph_p.setCurrentText(m.phenomena.get("prox", "none")))
            _sw(lambda: cb_ph_v.setCurrentText(m.phenomena.get("vel", "none")))
            _sw(lambda: cb_ph_a.setCurrentText(m.phenomena.get("accel", "none")))
            # Banda de medición del Direct por tipo (persistida con la máquina; default norma)
            _mb = getattr(m, "meas_band", None) or {}
            for _k, (_wmn, _wmx) in meas_band.items():
                _dv = _mb.get(_k) or list(_BD.get(_k, (0.0, 0.0)))
                _sw(lambda w=_wmn, v=_dv: w.setValue(float(v[0])))
                _sw(lambda w=_wmx, v=_dv: w.setValue(float(v[1])))
            tblc.setRowCount(0)
            # Orden canónico SIEMPRE: keyphasor(s) primero, luego por cojinete, y dentro
            # de cada cojinete Y antes que X (convención del analista). Aplica a máquinas
            # cargadas o derivadas del agente real (que traían el KPH al final).
            def _canon_key(_pair):
                _oi, s = _pair
                nm = (s.name or "").upper()
                # kph(0) y auxiliares(2) conservan el ORDEN DE COLOCACIÓN (índice);
                # cojinetes(1) van canónicos (cojinete, Y antes X). Antes 'LB0011'/
                # 'START11' colisionaban en brg 11 (dígitos del nombre) → interleaveados.
                if s.kind == "keyphasor":
                    return (0, (_oi,))
                if nm[:1].isdigit():
                    _k = _yx_sort_key(s.name)        # robusto a '1Y_D' (antes: endswith)
                    return (1, (_bearing_no(s.name) or 99, _k[2], nm))
                return (2, (_oi,))
            for _oi, s in sorted(enumerate(m.sensors), key=_canon_key): _add_sensor_row(s)
            draw_bearing()
            _ched_refresh_selector()
            if tblc.rowCount():
                _ched_load_row(0)

        def read_form() -> SimMachine:
            # Accesor robusto ante widgets borrados por Qt (RuntimeError de shiboken,
            # "Internal C++ object already deleted"): p.ej. los combos del Simulador
            # cuando ese tab NO existe (modo real), o cellWidgets durante un rebuild.
            def _w(getter, default):
                try:
                    return getter()
                except Exception:  # noqa: BLE001  (incluye el RuntimeError de shiboken)
                    return default
            sens = []
            for r in range(tblc.rowCount()):
                it0 = tblc.item(r, 0)
                nm = it0.text() if it0 else f"CH{r}"
                lbl = _w(lambda: tblc.cellWidget(r, 1).currentText(), "Accelerometer")
                kd = _KIND_BY_LABEL.get(lbl, "accel")
                sd = _w(lambda: tblc.cellWidget(r, 5).currentText(), "—")

                def _num(col, dv):
                    try:
                        return float(tblc.item(r, col).text())
                    except Exception:  # noqa: BLE001
                        return dv
                sens.append(SensorSpec(nm, kd, int(_num(2, r + 1)), _num(3, 100.0), _num(4, 0.0),
                                       side=("" if sd == "—" else sd),
                                       gap=_num(6, 0.0), alarm=_num(7, 0.0), danger=_num(8, 0.0)))
            # Parámetros SOLO-simulador: en modo real su tab no existe → _w devuelve
            # el default sin romper (antes esto crasheaba toda la lectura de config).
            ph = {"prox": _w(lambda: cb_ph_p.currentText(), "none"),
                  "vel": _w(lambda: cb_ph_v.currentText(), "none"),
                  "accel": _w(lambda: cb_ph_a.currentText(), "none")}
            mb = {}
            for _k, (_wmn, _wmx) in meas_band.items():
                mb[_k] = [_w(lambda w=_wmn: w.value(), 0.0), _w(lambda w=_wmx: w.value(), 0.0)]
            return SimMachine(name=(_w(lambda: ed_name.text(), "") or "Machine"),
                              meas_band=mb,
                              fs=float(_w(lambda: sp_fs.value(), 5120.0)), sensors=sens,
                              rotation=_w(lambda: cb_rot.currentText(), "CCW"),
                              bearing_type=_w(lambda: cb_brg.currentText(), "plain"),
                              mode=LABEL_TO_MODE.get(_w(lambda: cb_mode.currentText(), ""), "estable"),
                              rpm=_w(lambda: sp_rpm.value(), 3000.0),
                              rpm_start=_w(lambda: sp_r0.value(), 0.0),
                              rpm_end=_w(lambda: sp_r1.value(), 0.0),
                              ramp_s=_w(lambda: sp_ramp.value(), 90.0),
                              crit1=_w(lambda: sp_c1.value(), 0.0),
                              crit2=_w(lambda: sp_c2.value(), 0.0),
                              severity=_w(lambda: sp_sev.value(), 1.0),
                              tag=_w(lambda: ed_tag.text(), ""),
                              client=_w(lambda: ed_client.text(), ""),
                              location=_w(lambda: ed_loc.text(), ""),
                              machine_type=_w(lambda: ed_type.text(), ""),
                              instance_id=_w(lambda: str((_cfg.get("setup") or {}).get("instance_id") or ""), ""),
                              phenomena={k: v for k, v in ph.items() if v != "none"})

        def _spec_from_form():
            """Sintetiza un spec de tren genérico desde los cojinetes de la tabla.
            Se usa cuando se CARGA una máquina sin build del Constructor, para que el
            visor premium muestre un tren (equipo genérico + nº de cojinetes) en vez
            de quedar vacío. Un build real siempre pisa esto."""
            import re as _re
            m = read_form()
            _brg, _nk = {}, 0
            for s in m.sensors:
                if s.kind == "keyphasor":
                    _nk += 1
                    continue
                _mt = _re.match(r"\d+", s.name or "")
                if not _mt:
                    continue
                _b = int(_mt.group())
                _brg.setdefault(_b, "rolling" if s.kind == "accel" else "journal")
            if not _brg:
                return None
            _n = max(_brg)                       # nº de cojinete más alto ≈ cantidad
            _bt = "journal" if "journal" in _brg.values() else "rolling"
            _etype = "turb" if _bt == "journal" else "motor"
            return {"machines": [{"type": _etype, "name": m.name or "Máquina",
                                  "bearings": _n, "bearing_type": _bt, "axial": 0}],
                    "keyphasors": _nk, "sensors": []}

        def _refresh_layout_view(*_):
            """Pinta el visor premium: spec real del build si existe, si no uno
            sintetizado desde la tabla (máquina cargada)."""
            _v = _layout_ui.get("viewer")
            if _v is None:
                return
            _sp = _layout_ui.get("spec") or _spec_from_form()
            if _sp:
                _v.load_spec(_sp)

        def _setup_to_sim(setup) -> SimMachine:
            """AcqSetup (nube/RM) → SimMachine (formato del nativo) para poder editar y
            medir en el campo una máquina configurada en la web."""
            KMAP = {"proximity": "prox", "velometer": "vel", "accelerometer": "accel",
                    "keyphasor": "keyphasor"}
            sens = []
            for ch in setup.channels:
                sens.append(SensorSpec(
                    ch.point_label, KMAP.get(ch.sensor_type, "accel"), int(ch.bnc_port or 1),
                    float(ch.sensitivity_mv_per_eu or 100.0), float(ch.angle_deg or 0.0),
                    side=(ch.side or ""), gap=float(getattr(ch, "gap_bias_v", 0.0) or 0.0),
                    alarm=float(ch.alarm or 0.0), danger=float(ch.danger or 0.0)))
            mc = setup.machine
            mode = "arranque" if getattr(mc, "speed_control", "constant") == "variable" else "estable"
            return SimMachine(name=mc.name, fs=float(getattr(args, "fs", 5120.0)) or 5120.0,
                              sensors=sens, rotation=getattr(mc, "rotation", "CCW"),
                              bearing_type=getattr(mc, "bearing_type", "plain"), mode=mode,
                              rpm=float(getattr(mc, "rpm_nominal", 3000.0)),
                              rpm_start=float(getattr(mc, "rpm_min", 0.0) or 300.0),
                              rpm_end=float(getattr(mc, "rpm_max", 0.0) or 6000.0))

        def _cloud_machine_names():
            try:
                from core.remote_monitoring.config import list_setups_cloud
                return [(r.get("name") or r.get("id") or "") for r in list_setups_cloud()
                        if (r.get("name") or r.get("id"))]
            except Exception:  # noqa: BLE001
                return []

        def refresh_lib():
            local = list_machines() or []
            cloud_only = [n for n in _cloud_machine_names() if n not in local]
            items = local + [f"☁ {n}" for n in cloud_only]
            cb_lib.clear(); cb_lib.addItems(items or ["(empty)"])

        def do_load_lib():
            nm = cb_lib.currentText()
            if not nm or nm == "(empty)":
                return
            if nm.startswith("☁"):                     # máquina de la NUBE (rm_setups)
                name = nm[1:].strip()
                try:
                    from core.remote_monitoring.config import load_setup_cloud
                    setup = load_setup_cloud(name)
                except Exception:  # noqa: BLE001
                    setup = None
                if setup is None:
                    QtWidgets.QMessageBox.warning(win, "Load", f"Could not download '{name}' from the cloud.")
                    return
                fill_form(_setup_to_sim(setup))
                mc = setup.machine
                ed_type.setText(getattr(mc, "machine_type", "") or "")
                ed_tag.setText(getattr(mc, "tag", "") or "")
                ed_client.setText(getattr(mc, "client", "") or "")
                ed_loc.setText(getattr(mc, "location", "") or "")
                if getattr(mc, "n_bearings", 0):
                    sp_nbrg.setValue(int(mc.n_bearings))
                aq = setup.acquisition
                cb_win.setCurrentText(aq.window); sp_avg.setValue(int(aq.averages))
                sp_sprev.setValue(int(getattr(aq, "samples_per_rev", 0) or 0))
                cb_wfmode.setCurrentText(getattr(aq, "waveform_mode", "synchronous"))
                cb_frequ.setCurrentText("CPM" if getattr(aq, "freq_unit", "cpm") == "cpm" else "Hz")
                _ords = set(getattr(aq, "orders", []) or [])
                o_half.setChecked(0.5 in _ords); o_1x.setChecked(1.0 in _ords)
                o_2x.setChecked(2.0 in _ords); o_3x.setChecked(3.0 in _ords)
                for _t in ("proximity", "velometer", "accelerometer"):
                    bp = (setup.acquisition_by_type or {}).get(_t) or aq
                    fx, fn, ln = acq_band[_t]
                    fx.setValue(float(bp.fmax_hz)); fn.setValue(float(bp.fmin_hz))
                    ln.setCurrentText(str(int(bp.lines)))
            else:
                try:
                    fill_form(load_from_library(nm))
                    win.statusBar().showMessage(f"✓ Loaded '{nm}' from local library", 3000)
                except Exception as e:  # noqa: BLE001
                    import traceback
                    QtWidgets.QMessageBox.critical(
                        win, "Load",
                        f"Could not load '{nm}' from the local library.\n\n{e}\n\n"
                        f"{traceback.format_exc()}")

        def do_save_lib():
            m = read_form()
            try:
                save_to_library(m); refresh_lib()
                _nice("Configuration saved",
                      "<div style='font-size:15px'><b style='color:#34d399'>💾 Saved on this PC</b></div>"
                      f"<div style='color:#0F1E3D;margin-top:6px'><b>{m.name}</b> · local library</div>"
                      "<div style='color:#8aa0b6;margin-top:8px'>Stored locally only. To share it with the "
                      "web/other PCs, use <b>Save machine to Watermelon System</b> (cloud).</div>")
            except Exception as e:  # noqa: BLE001
                QtWidgets.QMessageBox.warning(win, "Library", f"Could not save: {e}")

        def do_apply():
            """Aplica la config y reconstruye la medición EN CALIENTE (mismo proceso, sin
            relanzar el .exe ni disparar SmartScreen): valida, guarda a un temporal y pide
            al loop de main que rearme la ventana con la nueva máquina."""
            import tempfile, types
            m = read_form()
            # MISMA máquina que ya está armada → no rearmar la ventana (antes cada Medir
            # cerraba y abría la ventana aunque nada hubiera cambiado).
            try:
                _cur = getattr(args, "machine_file", "") or ""
                def _canon(mm):
                    # Solo lo que ARMA la adquisición/ventana: canales (nombre, tipo, BNC,
                    # sensibilidad) y muestreo. Alarmas, gap, rpm, ficha → no rearman.
                    d = SimMachine.from_dict(mm.to_dict()).to_dict()
                    return (round(float(d.get("fs") or 0), 3), sorted(
                        (int(x.get("bnc", 0)), str(x.get("name", "")), str(x.get("kind", "")),
                         round(float(x.get("sensitivity", 0) or 0), 6)) for x in (d.get("sensors") or [])))
                _ca = _canon(SimMachine.load(_cur)) if (_cur and os.path.isfile(_cur)) else None
                _cb_ = _canon(m)
                _diag(f"MEDIR current_file={_cur!r} same={_ca == _cb_} "
                      f"cur={_ca} new={_cb_}")
                if _ca is not None and _ca == _cb_:
                    try:
                        m.save(_cur)                 # guarda alarmas/ficha nuevas sin rearmar
                    except Exception:  # noqa: BLE001
                        pass
                    pending["same_machine"] = True
                    return
                if os.environ.get("WM_DEV_SNAPSHOT"):
                    _a = SimMachine.load(_cur).to_dict(); _b = SimMachine.from_dict(m.to_dict()).to_dict()
                    print("DEV_DIFF", {k: (_a.get(k), _b.get(k)) for k in _b if _a.get(k) != _b.get(k)})
            except Exception:  # noqa: BLE001
                pass
            path = os.path.join(tempfile.gettempdir(), "wm_apply_machine.json")
            m.save(path)
            try:                                    # validar que la config se puede construir
                _a = types.SimpleNamespace(machine_file=path, scenario="", defect="", sim=True,
                                           fs=m.fs, machine=m.name, chans="", names="", sens=100.0,
                                           rpm=m.rpm, prox=False, kph_bnc=0, chassis="cDAQ1")
                build_agent(_a)
            except Exception as e:  # noqa: BLE001
                QtWidgets.QMessageBox.critical(
                    win, "Apply & measure", f"The configuration has a problem and cannot be "
                    f"measured:\n\n{type(e).__name__}: {e}")
                return
            pending["path"] = path                  # el loop de main reconstruye en caliente
            # Pantalla de carga a ventana completa mientras se arma la nueva (antes
            # parecía que la app se cerraba y se volvía a abrir sola).
            _show_rebuild_cover("Preparando la medición…", f"Aplicando «{m.name}» al hardware")
            app.quit()

        def _form_to_setup():
            """Convierte la máquina del formulario (SimMachine) al formato ÚNICO de
            Watermelon System / Remote Monitoring (AcqSetup) — para guardarla/subirla
            como una máquina nueva que la web comparte."""
            from core.remote_monitoring.config import (AcqSetup, MachineConfig, ChannelRow,
                                                        AcquisitionParams)
            m = read_form()
            KMAP = {"prox": "proximity", "vel": "velometer", "accel": "accelerometer",
                    "keyphasor": "keyphasor"}
            UMAP = {"prox": "mil pp", "vel": "mm/s rms", "accel": "g rms", "keyphasor": "pulses/rev"}
            CMAP = {"prox": "DC", "vel": "AC", "accel": "IEPE", "keyphasor": "DC"}
            chans = []
            for r, s in enumerate(m.sensors):        # r == fila de tblc (mismo orden)
                def _cx(col, dv=""):
                    it = tblc.item(r, col); return it.text() if it else dv
                try:
                    fs = float(_cx(_COL_FS) or 0)
                except Exception:  # noqa: BLE001
                    fs = 0.0
                try:
                    _plane = int(_cx(_COL_PLANE) or (_bearing_no(s.name) or 1))
                except Exception:  # noqa: BLE001
                    _plane = _bearing_no(s.name) or 1
                chans.append(ChannelRow(
                    bnc_port=int(s.bnc), point_label=s.name, plane=_plane,
                    sensor_type=KMAP.get(s.kind, "proximity"),
                    sensitivity_mv_per_eu=float(s.sensitivity),
                    unit_native=(_cx(_COL_UNIT) or UMAP.get(s.kind, "")),
                    coupling=(_cx(_COL_COUP) or CMAP.get(s.kind, "AC")),
                    angle_deg=float(s.angle), side=(s.side or ""),
                    alarm=float(s.alarm), danger=float(s.danger), gap_bias_v=float(s.gap),
                    full_scale=fs, active=(_cx(_COL_ACT, "1") != "0"),
                    keyphasor_ref=_cx(_COL_KPH), pair_ref=_cx(_COL_PAIR), events_per_rev=1))
            # Completar pareo/keyphasor faltantes por inferencia (si el usuario no los definió
            # en el Channel editor): mismo cojinete, eje opuesto (1Y↔1X); keyphasor del tren.
            kph_name = next((c.point_label for c in chans if c.sensor_type == "keyphasor"), "")
            names = {c.point_label for c in chans}
            for c in chans:
                if c.sensor_type == "keyphasor":
                    continue
                if not c.keyphasor_ref:
                    c.keyphasor_ref = kph_name
                if not c.pair_ref:
                    sib = _sibling_name(c.point_label)
                    if sib and sib in names:
                        c.pair_ref = sib
            nb = len({_bearing_no(s.name) for s in m.sensors if s.kind != "keyphasor"}) or 1
            speed = "variable" if m.mode in ("arranque", "parada", "arranque_parada") else "constant"
            rng = [v for v in (m.rpm_start, m.rpm_end) if v > 0]
            mc = MachineConfig(name=m.name, rpm_nominal=float(m.rpm),
                               rpm_min=float(min(rng)) if rng else 0.0,
                               rpm_max=float(max(rng)) if rng else 0.0,
                               rotation=m.rotation, speed_control=speed,
                               bearing_type=m.bearing_type, n_bearings=int(sp_nbrg.value()) or nb,
                               machine_type=ed_type.text().strip(), tag=ed_tag.text().strip(),
                               client=ed_client.text().strip(), location=ed_loc.text().strip())
            try:
                by_type = {t: _band_ap(t) for t in ("proximity", "velometer", "accelerometer")}
                acq = _band_ap("proximity")     # global (fallback) = banda de proximidad
            except Exception:  # noqa: BLE001
                acq = AcquisitionParams(); by_type = None
            setup = AcqSetup(machine=mc, channels=chans, acquisition=acq)
            if by_type:
                setup.acquisition_by_type = by_type
            return setup

        def do_save_cloud_machine():
            try:
                setup = _form_to_setup()
            except Exception as e:  # noqa: BLE001
                _nice("Save machine", f"<b style='color:#b91c1c'>Config error</b><br>{e}",
                      QtWidgets.QMessageBox.Warning)
                return
            if not setup.channels:
                _nice("Save machine", "<b>Add at least one sensor</b> before saving the machine.")
                return
            btn_cloud.setEnabled(False); btn_cloud.setText("Uploading…")
            res = {}

            def _work():
                try:
                    from core.remote_monitoring.config import save_setup_cloud
                    res.update(save_setup_cloud(setup))
                except Exception as e:  # noqa: BLE001
                    res.update({"ok": False, "reason": f"{type(e).__name__}: {e}"})
                res["done"] = True
            threading.Thread(target=_work, daemon=True).start()

            def _check():
                if not res.get("done"):
                    QtCore.QTimer.singleShot(400, _check); return
                btn_cloud.setEnabled(True); btn_cloud.setText("Save machine to Watermelon System")
                if res.get("ok"):
                    _nice("Machine saved",
                          "<div style='font-size:16px'><b style='color:#34d399'>☁ Machine saved to "
                          "Watermelon System</b></div>"
                          f"<div style='color:#0F1E3D;margin-top:6px'><b>{res.get('name','')}</b> · "
                          f"{len(setup.channels)} channels</div>"
                          "<div style='color:#8aa0b6;margin-top:8px'>Now available in the web "
                          "(Remote Monitoring). 🍉</div>")
                elif res.get("reason") == "offline":
                    _nice("Save machine", "<b>No cloud connection.</b> Check internet and try again "
                          "(the machine is still in your local library).", QtWidgets.QMessageBox.Warning)
                else:
                    _nice("Save machine", f"<b style='color:#b91c1c'>Could not save</b><br>"
                          f"<span style='color:#9db6cd'>{res.get('reason','?')}</span>",
                          QtWidgets.QMessageBox.Warning)
            QtCore.QTimer.singleShot(300, _check)

        def _do_autolayout():
            # Nº de cojinetes → layout recomendado (KPH + X/Y por cojinete). El usuario edita.
            nb = int(sp_nbrg.value())
            m = SimMachine.plantilla_prox_train(n_bearings=nb, name=(ed_name.text() or "Machine"))
            # Preservar TODO lo que el usuario YA llenó (la plantilla viene en blanco →
            # antes Auto-generate borraba rotación Y TAMBIÉN tipo/tag/cliente/location).
            m.rotation = cb_rot.currentText()
            m.bearing_type = cb_brg.currentText()
            m.rpm = float(sp_rpm.value())
            m.tag = ed_tag.text(); m.client = ed_client.text()
            m.location = ed_loc.text(); m.machine_type = ed_type.text()
            fill_form(m)
            cfg_tabs.setCurrentWidget(pg_sensors)          # mostrar el resultado
            _refresh_acq_info()
            _nice("Layout ready",
                  "<div style='font-size:15px'><b style='color:#34d399'>✅ Recommended layout generated</b></div>"
                  f"<div style='color:#0F1E3D;margin-top:6px'>{nb} bearings · keyphasor + X/Y per bearing "
                  f"({nb * 2 + 1} channels).</div>"
                  "<div style='color:#8aa0b6;margin-top:8px'>Review/edit angles, alarms and gaps in "
                  "<b>Sensors &amp; layout</b>, then continue. 🍉</div>")

        def _add_sensor_click():
            _add_sensor_row(SensorSpec("CHn", "accel", tblc.rowCount() + 1))
            draw_bearing(); _ched_refresh_selector()

        def _del_sensor_click():
            if tblc.currentRow() >= 0:
                tblc.removeRow(tblc.currentRow())
                draw_bearing(); _ched_refresh_selector()

        btn_add.clicked.connect(_add_sensor_click)
        btn_del.clicked.connect(_del_sensor_click)
        btn_autolay.clicked.connect(_do_autolayout)
        btn_load.clicked.connect(do_load_lib)
        btn_save.clicked.connect(do_save_lib)
        btn_cloud.clicked.connect(do_save_cloud_machine)
        btn_apply.clicked.connect(do_apply)

        def _refresh_all():
            # Botón "✓ Apply changes": aplica los cambios de máquina/geometría a la vista.
            draw_bearing()
            for _fn in (_refresh_acq_info, _refresh_summary, _ched_refresh_selector):
                try:
                    _fn()
                except Exception:  # noqa: BLE001
                    pass
            n = tblc.rowCount()
            _nice("Changes applied",
                  "<div style='font-size:15px'><b style='color:#34d399'>✓ Changes applied</b></div>"
                  f"<div style='color:#0F1E3D;margin-top:6px'>Layout diagram &amp; Summary updated · "
                  f"{n} channels · rotation {cb_rot.currentText()}</div>"
                  "<div style='color:#8aa0b6;margin-top:8px'>Revisá el diagrama y la pestaña "
                  "<b>Summary</b>. Para medir con esta config usá <b>Apply &amp; measure</b>.</div>")
        btn_refresh.clicked.connect(_refresh_all)
        # En "Channel editor" manda su propio "✓ Apply to channel" (por canal); ahí ocultamos
        # el "✓ Apply changes" global para no tener dos botones que confundan.
        cfg_tabs.currentChanged.connect(
            lambda *_: btn_refresh.setVisible(cfg_tabs.currentWidget() is not pg_ched))

        refresh_lib(); fill_form(_machine_from_agent())
        tblc.itemChanged.connect(lambda *_: draw_bearing())   # redibuja al editar ángulo/nombre
        cb_rot.currentTextChanged.connect(lambda *_: draw_bearing())
        cb_brg.currentTextChanged.connect(lambda *_: draw_bearing())
        sp_rpm.valueChanged.connect(lambda *_: _refresh_summary())
        # Redibujar el diagrama al entrar a "Sensors & layout" → evita que quede viejo
        # (ej. cambiabas rotación a CW en Machine y el diagrama seguía mostrando CCW).
        cfg_tabs.currentChanged.connect(
            lambda *_: (draw_bearing(), _refresh_layout_view())
            if cfg_tabs.currentWidget() is pg_sensors else None)

        # ====== Flujo guiado (Ola B #1): gating de sub-pestañas + "Continuar →" ======
        # Hard-gating con ANTI-LOCKOUT: se desbloquea TODO al Cargar/Importar/Auto-
        # generar y hay escape manual (File → Unlock all configuration steps). Si la
        # máquina de arranque ya trae sensores (lanzada real con canales) → todo abierto.
        # Flujo: Machine (1) → Constructor (2) → Sensors/Channel → Acq → Val → Summary.
        # El Constructor entra al gate para que no se pueda saltar (si está disponible).
        _GATE_WIDGETS = [pg_machine]
        if _train_builder is not None:
            _GATE_WIDGETS.append(_train_builder)
        _GATE_WIDGETS += [pg_sensors, pg_ched, pg_acq, pg_val, pg_sum]
        _GATE_TABS = sorted(i for i in (cfg_tabs.indexOf(w) for w in _GATE_WIDGETS) if i >= 0)
        _gmin = min(_GATE_TABS) if _GATE_TABS else 0
        _gmax = max(_GATE_TABS) if _GATE_TABS else 0
        _gate = {"unlocked": {_gmin}}

        def _apply_gate():
            for i in _GATE_TABS:
                cfg_tabs.setTabEnabled(i, i in _gate["unlocked"])
            _sync_cfg_rail()          # refleja el bloqueo/desbloqueo en el rail de secciones

        def _unlock_upto(i, switch=False):
            for j in _GATE_TABS:
                if j <= i:
                    _gate["unlocked"].add(j)
            _apply_gate()
            if switch and 0 <= i < cfg_tabs.count() and cfg_tabs.isTabEnabled(i):
                cfg_tabs.setCurrentIndex(i)

        def _unlock_all_tabs(*_):
            _built["ok"] = True        # Cargar/Importar/Auto-gen/Unlock = config completa
            _unlock_upto(_gmax)

        def _sync_next_btn(*_):
            i = cfg_tabs.currentIndex()
            btn_next.setVisible(i in _GATE_TABS and i < _gmax)

        def _gate_check(i):
            m = read_form()
            if i == cfg_tabs.indexOf(pg_machine):
                # TODOS los campos de identidad del activo son obligatorios.
                _miss = [_lbl for _lbl, _v in (("nombre", m.name),
                                               ("tag", getattr(m, "tag", "")),
                                               ("cliente", getattr(m, "client", "")),
                                               ("location", getattr(m, "location", "")))
                         if not (_v or "").strip()]
                if _miss:
                    return "Completá en Machine: " + ", ".join(_miss) + " — antes de continuar."
            # Constructor: exige una construcción REAL esta sesión (no basta con que la
            # demo de arranque traiga sensores → si no, se saltaba y Sensors mostraba la demo).
            if (_train_builder is not None and i == cfg_tabs.indexOf(_train_builder)
                    and not _built["ok"]):
                return ("Armá el tren y tocá 'Construir máquina →' antes de continuar.\n"
                        "(O cargá una máquina guardada con 'Cargar'.)")
            if i == cfg_tabs.indexOf(pg_sensors) and len(m.sensors) < 1:
                return "Agrega sensores: construí el tren en el Constructor (paso 2)."
            return ""

        def _prompt_save_machine():
            """Al terminar el flujo (llegar a Summary): ofrecer guardar la máquina."""
            if QtWidgets.QMessageBox.question(
                    win, "Guardar máquina",
                    "Configuración completa. ¿Guardar la máquina en la librería ahora?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.Yes) == QtWidgets.QMessageBox.Yes:
                do_save_lib()

        def _advance(i):
            # Aplicar en silencio (equivale a 'Apply changes' sin el modal): propaga
            # la máquina/geometría a diagrama, Summary, Acq y selector de canal.
            for _fn in (draw_bearing, _refresh_acq_info, _refresh_summary, _ched_refresh_selector):
                try:
                    _fn()
                except Exception:  # noqa: BLE001
                    pass
            _unlock_upto(i + 1, switch=True)
            if cfg_tabs.currentWidget() is pg_sum:   # último paso → pedir guardar
                _prompt_save_machine()

        def _do_continue():
            i = cfg_tabs.currentIndex()
            if i not in _GATE_TABS or i >= _gmax:
                return
            if i == cfg_tabs.indexOf(pg_val):          # Validation → usa su propio chequeo
                _run_validation()
                if acq_state.get("validated"):
                    _advance(i)
                else:
                    QtWidgets.QMessageBox.information(
                        win, "Validation", "Corrige los errores de Validation antes de continuar.")
                return
            err = _gate_check(i)
            if err:
                QtWidgets.QMessageBox.information(win, "Falta un paso", err)
                return
            _advance(i)

        btn_next.clicked.connect(_do_continue)
        cfg_tabs.currentChanged.connect(_sync_next_btn)
        act_unlock.triggered.connect(_unlock_all_tabs)
        btn_load.clicked.connect(_unlock_all_tabs)     # Cargar ⇒ config completa
        btn_autolay.clicked.connect(_unlock_all_tabs)  # Auto-generar ⇒ config completa

        # ---- Export / Import de configuración a ARCHIVO (disco local portátil) ----
        def _cfg_dir():
            try:
                from core.remote_monitoring.sim_machine import library_dir
                return library_dir()        # ~/Documents/Watermelon Rotordynamics/Configuraciones
            except Exception:  # noqa: BLE001
                return os.path.expanduser("~")

        def _apply_setup(setup):
            """Aplica un AcqSetup COMPLETO al formulario: Machine + ficha + Acquisition
            + Channel editor (todas las columnas) + canales. 'Todo es todo'."""
            fill_form(_setup_to_sim(setup))            # base: canales, nombre, rotación, rpm...
            mc = setup.machine

            def _t(fn):
                try: fn()
                except Exception: pass  # noqa: E722
            _t(lambda: ed_type.setText(getattr(mc, "machine_type", "") or ""))
            _t(lambda: ed_tag.setText(getattr(mc, "tag", "") or ""))
            _t(lambda: ed_client.setText(getattr(mc, "client", "") or ""))
            _t(lambda: ed_loc.setText(getattr(mc, "location", "") or ""))
            _t(lambda: cb_brg.setCurrentText(getattr(mc, "bearing_type", "plain")))
            if getattr(mc, "n_bearings", 0):
                _t(lambda: sp_nbrg.setValue(int(mc.n_bearings)))
            # Acquisition
            aq = setup.acquisition
            _t(lambda: cb_win.setCurrentText(aq.window))
            _t(lambda: sp_avg.setValue(int(aq.averages)))
            _t(lambda: sp_sprev.setValue(int(getattr(aq, "samples_per_rev", 0) or 0)))
            _t(lambda: cb_wfmode.setCurrentText(getattr(aq, "waveform_mode", "synchronous")))
            _t(lambda: cb_frequ.setCurrentText("CPM" if getattr(aq, "freq_unit", "cpm") == "cpm" else "Hz"))
            _ords = set(getattr(aq, "orders", []) or [])
            for _cbx, _v in ((o_half, 0.5), (o_1x, 1.0), (o_2x, 2.0), (o_3x, 3.0)):
                _t(lambda c=_cbx, v=_v: c.setChecked(v in _ords))
            # Channel editor: overlay de columnas por nombre de canal (coupling/unit/
            # plane/keyphasor_ref/pair/full_scale) que SimMachine no conserva.
            _byn = {c.point_label: c for c in setup.channels}
            for r in range(tblc.rowCount()):
                it0 = tblc.item(r, 0); nm = it0.text() if it0 else ""
                c = _byn.get(nm)
                if not c:
                    continue
                for _col, _val in ((_COL_COUP, getattr(c, "coupling", "") or ""),
                                   (_COL_UNIT, getattr(c, "unit_native", "") or ""),
                                   (_COL_PLANE, str(getattr(c, "plane", 1) or 1)),
                                   (_COL_KPH, getattr(c, "keyphasor_ref", "") or ""),
                                   (_COL_PAIR, getattr(c, "pair_ref", "") or ""),
                                   (_COL_FS, (f"{getattr(c, 'full_scale', 0):g}"
                                              if getattr(c, "full_scale", 0) else ""))):
                    _t(lambda col=_col, val=_val: tblc.setItem(r, col, QtWidgets.QTableWidgetItem(str(val))))
            # Machine: set EXPLÍCITO (no depender solo de fill_form) — nombre, rotación,
            # rpm, modo, bearing. Así la pestaña Machine siempre refleja lo cargado.
            if (getattr(mc, "name", "") or "") not in _GENERIC_MACHINE:
                _t(lambda: ed_name.setText(mc.name))
            _t(lambda: cb_rot.setCurrentText(getattr(mc, "rotation", "CCW")))
            _t(lambda: sp_rpm.setValue(float(getattr(mc, "rpm_nominal", 0) or 0) or sp_rpm.value()))
            # Refrescar el Channel editor (campos propios) para que muestre lo cargado.
            _t(draw_bearing); _t(_ched_refresh_selector)
            if tblc.rowCount():
                _t(lambda: _ched_load_row(0))

        def _export_config():
            import json as _json
            from dataclasses import asdict as _asdict
            # Con config.html activo, su setup es la fuente COMPLETA (incluye enlace Live,
            # origen Modbus y tren); si no, se captura del formulario Qt.
            setup = (_cfg_current_setup() if _cfg.get("view") is not None else None) or _form_to_setup()
            nch = len(setup.channels)
            if nch == 0:
                _r = QtWidgets.QMessageBox.question(
                    win, "Save to file",
                    "No hay canales/sensores configurados todavía. ¿Guardar igual (archivo vacío)?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
                if _r != QtWidgets.QMessageBox.Yes:
                    return
            _base = (setup.machine.name or "machine").strip() or "machine"
            _start = os.path.join(_cfg_dir(), f"{_base}.wmmachine")
            path, _f = QtWidgets.QFileDialog.getSaveFileName(
                win, "Save configuration to file", _start,
                "Watermelon machine (*.wmmachine *.json)")
            if not path:
                return
            if not path.lower().endswith((".wmmachine", ".json")):
                path += ".wmmachine"
            from core.remote_monitoring.config import setup_to_dict as _std
            payload = {"wm_format": "acqsetup", **_std(setup)}
            try:
                with open(path, "w", encoding="utf-8") as f:
                    _json.dump(payload, f, ensure_ascii=False, indent=2)
                mc = setup.machine
                win.statusBar().showMessage(f"✓ Guardado: {_base} · {nch} canal(es) → {path}", 6000)
                QtWidgets.QMessageBox.information(
                    win, "Guardado",
                    f"<b>{_base}</b> guardada (config completa).<br>Canales: <b>{nch}</b><br>"
                    f"Tag: {mc.tag or '—'} · Cliente: {mc.client or '—'} · "
                    f"Location: {mc.location or '—'}<br>Ventana: {setup.acquisition.window} · "
                    f"Avg: {setup.acquisition.averages} · Samples/rev: "
                    f"{getattr(setup.acquisition,'samples_per_rev',0)}<br><br><small>{path}</small>")
            except Exception as e:  # noqa: BLE001
                QtWidgets.QMessageBox.warning(win, "Save to file", f"No se pudo guardar:\n{e}")

        def _import_config():
            import json as _json
            path, _f = QtWidgets.QFileDialog.getOpenFileName(
                win, "Open configuration from file", _cfg_dir(),
                "Watermelon machine (*.wmmachine *.json);;All files (*)")
            if not path:
                return
            try:                                   # 1) leer el archivo
                with open(path, encoding="utf-8") as f:
                    data = _json.load(f)
            except Exception as e:  # noqa: BLE001
                QtWidgets.QMessageBox.critical(win, "Open file", f"No se pudo leer el archivo:\n{e}")
                return
            try:                                   # 2) aplicarlo COMPLETO al formulario
                if isinstance(data, dict) and "channels" in data and "machine" in data:
                    from core.remote_monitoring.config import setup_from_dict
                    setup = setup_from_dict(data)
                    _apply_setup(setup)
                    _cfg["imported"] = setup           # config.html recibe la config COMPLETA
                    nch = len(setup.channels); mc = setup.machine
                    name, tagv, clientv, locv = mc.name, mc.tag, mc.client, mc.location
                    rot, rpm = mc.rotation, mc.rpm_nominal
                else:                              # formato viejo (SimMachine) — compat
                    m = SimMachine.load(path); fill_form(m)
                    _cfg["imported"] = _form_to_setup()
                    nch = len(m.sensors); name, tagv, clientv, locv = m.name, m.tag, m.client, m.location
                    rot, rpm = m.rotation, m.rpm
                _unlock_all_tabs()
                tabs.setCurrentIndex(0); cfg_tabs.setCurrentWidget(pg_sensors)
                _rows = tblc.rowCount()
                # Lo que REALMENTE quedó en el formulario (para confirmar que aplicó):
                _ui_name = ""
                try: _ui_name = ed_name.text()
                except Exception: pass
                _ui_coup = ""
                try:
                    _it = tblc.item(0, _COL_COUP); _ui_coup = _it.text() if _it else ""
                except Exception: pass
                win.statusBar().showMessage(
                    f"✓ Cargado: {name or '(sin nombre)'} · {nch} canal(es) → {path}", 7000)
                QtWidgets.QMessageBox.information(
                    win, "Cargado",
                    f"<b>{name or '(sin nombre)'}</b> (config completa)<br>Canales: <b>{nch}</b> · "
                    f"filas en tabla: <b>{_rows}</b><br>Tag: {tagv or '—'} · Cliente: {clientv or '—'} · "
                    f"Location: {locv or '—'}<br>Rotación: {rot} · RPM: {rpm:g}"
                    f"<br><br><b>En el formulario quedó</b> → Machine name: <b>{_ui_name or '(vacío)'}</b> · "
                    f"coupling canal 1: <b>{_ui_coup or '(vacío)'}</b>"
                    + ("<br><b style='color:#b45309'>⚠ 0 canales: archivo vacío o versión vieja.</b>"
                       if nch == 0 else ""))
            except Exception as e:  # noqa: BLE001
                import traceback as _tb
                QtWidgets.QMessageBox.warning(win, "Open file",
                    f"Se leyó el archivo pero no se pudo aplicar:\n{e}\n\n{_tb.format_exc()[-400:]}")

        act_export.triggered.connect(_export_config)
        act_import.triggered.connect(_import_config)
        btn_browse.clicked.connect(_import_config)     # "📁 Open file…" junto a Load
        btn_savefile.clicked.connect(_export_config)   # "💾 Save to file…" en el footer

        # Estado inicial del gating (se corre tras el fill_form de arranque, más abajo).
        def _init_gate():
            # El flujo SIEMPRE arranca bloqueado (solo el primer paso), aunque el
            # arranque traiga una máquina demo con sensores. Para editar una máquina
            # ya existente sin recorrer el flujo: usar Cargar/Importar (desbloquean todo).
            _apply_gate()
            _sync_next_btn()
        _init_gate()

        # ====== config.html — configuración de 8 pasos, MISMO archivo que la web ======
        # La pantalla de Configuración pasa a ser native/field_ui/config.html (idéntica a
        # pages/00_Machines.py). Las pestañas Qt quedan OCULTAS como modelo interno: la
        # adquisición sigue leyendo read_form()/widgets → nada cambia al medir. Python es
        # el host (core.remote_monitoring.config_bridge). Escape: WM_LEGACY_CONFIG=1.
        _cfg = {"view": None, "setup": None, "sid": None, "imported": None, "tok": 0,
                "base": None, "notified": None, "busy": False}   # base = versión de la nube cargada

        def _cfg_current_setup():
            from core.remote_monitoring.config import setup_from_dict as _sfd
            return _sfd(_cfg["setup"]) if _cfg.get("setup") else None

        def _cfg_extras_apply(setup):
            """Lo que _apply_setup no cubre: modo de operación, muestreo, bandas por
            tipo, banda del Direct, canal activo, tipo de monitoreo y spec del tren."""
            def _t(fn):
                try:
                    fn()
                except Exception:  # noqa: BLE001
                    pass
            _t(lambda: cb_mode.setCurrentText(MODE_LABELS.get(setup.op_mode, MODE_LABELS["estable"])))
            _t(lambda: sp_avg.setValue(int(setup.acquisition.averages)))      # tras el modo
            if setup.sampling_hz:
                _t(lambda: sp_fs.setValue(int(setup.sampling_hz)))           # tras las RPM
            for _ty in ("proximity", "velometer", "accelerometer"):
                _bp = (setup.acquisition_by_type or {}).get(_ty)
                if _bp is None:
                    continue
                _fx, _fn, _ln = acq_band[_ty]
                _t(lambda w=_fx, v=_bp.fmax_hz: w.setValue(float(v)))
                _t(lambda w=_fn, v=_bp.fmin_hz: w.setValue(float(v)))
                _t(lambda w=_ln, v=_bp.lines: w.setCurrentText(str(int(v))))
            for _k, (_wmn, _wmx) in meas_band.items():
                _v = (setup.measure_band or {}).get(_k)
                if _v and len(_v) >= 2:
                    _t(lambda w=_wmn, x=_v[0]: w.setValue(float(x)))
                    _t(lambda w=_wmx, x=_v[1]: w.setValue(float(x)))
            _act = {c.point_label: c.active for c in setup.channels}
            for _r in range(tblc.rowCount()):
                _it = tblc.item(_r, 0)
                if _it is not None and _it.text() in _act:
                    _t(lambda r=_r, a=_act[_it.text()]: tblc.setItem(
                        r, _COL_ACT, QtWidgets.QTableWidgetItem("1" if a else "0")))
            _t(lambda: cb_montype.setCurrentIndex(1 if setup.mode == "online" else 0))
            if setup.layout and setup.layout.get("machines"):
                _layout_ui["spec"] = setup.layout
                _built["ok"] = True

        def _cfg_sync_widgets():
            setup = _cfg_current_setup()
            if setup is None:
                return
            try:
                _apply_setup(setup)
                _cfg_extras_apply(setup)
            except Exception as _e:  # noqa: BLE001
                print("config.html → widgets:", _e)

        def _cfg_sync_later():
            _cfg["tok"] += 1
            _tok = _cfg["tok"]
            QtCore.QTimer.singleShot(1200, lambda: _cfg_sync_widgets() if _tok == _cfg["tok"] else None)

        def _cfg_hw():
            """Módulos del chasis detectados: [{slot, kind: px|vb}] (px = proximidad DC
            NI 9229, vb = vibración NI 9234). Cacheado; [] sin hardware/driver."""
            if _cfg.get("hw") is not None:
                return _cfg["hw"]
            out = []
            try:
                import re as _re
                from nidaqmx.system import System as _Sys
                for d in _Sys.local().devices:
                    mm = _re.search(r"Mod(\d+)$", d.name or "")
                    pt = str(getattr(d, "product_type", "") or "").upper()
                    kind = "px" if "9229" in pt else "vb" if "9234" in pt else None
                    if mm and kind:
                        out.append({"slot": int(mm.group(1)), "kind": kind})
            except Exception:  # noqa: BLE001
                out = []
            _cfg["hw"] = out
            return out

        def _cfg_fit_hw(setup, why=""):
            """Ajusta los BNC al hardware detectado; devuelve (setup, texto del aviso)."""
            try:
                from core.remote_monitoring.builder_spec import fit_bncs_to_hardware as _fit
                setup, moved = _fit(setup, _cfg_hw())
            except Exception:  # noqa: BLE001
                return setup, ""
            if not moved:
                return setup, ""
            return setup, ("BNC ajustados al hardware de la maleta" + (f" ({why})" if why else "") + ": "
                           + ", ".join(f"{l.replace('_', '')} {o}→{n}" for l, o, n in moved))

        def _cfg_library():
            """Máquinas para "Load": primero las de la NUBE (la fuente única), después
            las de este PC que NO están en la nube. Una copia local de una máquina que
            ya está en la nube no se repite (antes salían muchos "Rotor Kit")."""
            import re as _re

            def _k(n):
                return _re.sub(r"[^a-z0-9]", "", str(n or "").lower())

            cloud, local = [], []
            seen = set()
            try:
                from core.remote_monitoring.config import _rm_client, _RM_SETUPS_TABLE
                _c = _rm_client()
                if _c is not None:
                    _res = _c.table(_RM_SETUPS_TABLE).select("id, name, metadata").execute()
                    for _r in _res.data or []:
                        _m = _r.get("metadata") or {}
                        _v = _m.get("_version")
                        _nm = (_m.get("machine") or {}).get("name") or _r.get("name") or _r["id"]
                        seen.update({_k(_r["id"]), _k(_r.get("name")), _k(_nm)})
                        cloud.append({"id": f"cloud:{_r['id']}",
                                      "label": f"☁ {_nm}  ·  "
                                               f"{('v' + str(_v)) if _v else 'unversioned'}  ·  "
                                               f"{'online' if _m.get('mode') == 'online' else 'spot'}"})
            except Exception:  # noqa: BLE001
                pass
            try:
                from core.remote_monitoring.config import list_setups as _ls_local
                for _n in _ls_local():
                    if _k(_n) not in seen:
                        seen.add(_k(_n))
                        local.append({"id": f"acq:{_n}", "label": f"{_n}  ·  this PC"})
            except Exception:  # noqa: BLE001
                pass
            try:
                for _n in (list_machines() or []):
                    if _k(_n) not in seen and _n not in _GENERIC_MACHINE:
                        seen.add(_k(_n))
                        local.append({"id": f"lib:{_n}", "label": f"{_n}  ·  this PC (library)"})
            except Exception:  # noqa: BLE001
                pass
            return sorted(cloud, key=lambda i: i["label"].lower()) + \
                sorted(local, key=lambda i: i["label"].lower())

        def _cfg_versions(sid):
            if not sid:
                return []
            try:
                from core.remote_monitoring import setup_versions as _sv
                return _sv.list_versions(sid)
            except Exception:  # noqa: BLE001
                return []

        def _cfg_send_init(setup, *, sid=None, base=None, unlocked=None, step=0, built=None, toast=""):
            from core.remote_monitoring import config_bridge as _cb
            _cfg["setup"] = _cb.normalize(setup)
            _cfg["sid"] = sid
            _cfg["base"] = base
            try:
                from core.remote_monitoring.client_link import fetch_choices as _fc
                _clients = _fc()
            except Exception:  # noqa: BLE001
                _clients = []
            msg = _cb.init_message(setup, host="field", library=_cfg_library(),
                                   versions=_cfg_versions(sid), current_id=(f"cloud:{sid}" if sid else ""),
                                   unlocked=unlocked, step=step, clients=_clients)
            if built is not None:
                msg["built"] = built
            if toast:
                msg["toast"] = toast
            _cfg["view"].send(msg)

        def _cfg_load(item_id):
            from core.remote_monitoring.config import setup_from_dict as _sfd, load_setup as _lsl
            kind, _, key = (item_id or "").partition(":")
            setup, sid, base = None, None, None
            try:
                if kind == "cloud":
                    from core.remote_monitoring.config import _rm_client, _RM_SETUPS_TABLE
                    _res = (_rm_client().table(_RM_SETUPS_TABLE).select("metadata")
                            .eq("id", key).single().execute())
                    _m = dict((_res.data or {}).get("metadata") or {})
                    _v = _m.pop("_version", None)
                    setup, sid = _sfd(_m), key
                    base = int(_v) if _v else None
                elif kind == "acq":
                    setup = _lsl(key)
                elif kind == "lib":
                    fill_form(load_from_library(key))
                    setup = _form_to_setup()
            except Exception as _e:  # noqa: BLE001
                _cfg["view"].send({"wm": "toast", "text": f"Could not load: {_e}"})
                return
            if setup is None:
                _cfg["view"].send({"wm": "toast", "text": "Could not load that machine"})
                return
            setup, _fit_msg = _cfg_fit_hw(setup)
            _cfg_send_init(setup, sid=sid, base=base, unlocked=_cb_last(), step=0,
                           toast=f"Loaded {setup.machine.name}" + (f" · v{base}" if base else "")
                           + (f" — {_fit_msg}. Pulsa Guardar para conservarlo." if _fit_msg else ""))
            _cfg_sync_widgets()
            try:
                _unlock_all_tabs()
            except Exception:  # noqa: BLE001
                pass

        def _cfg_author():
            try:
                import getpass as _gp
                return _gp.getuser()
            except Exception:  # noqa: BLE001
                return "field"

        def _cfg_run_upload(setup, sid, base, on_done):
            """Sube en un hilo (field_upload respeta la versión base) y llama
            on_done(res) en el hilo de la UI."""
            res = {}

            def _work():
                try:
                    from core.remote_monitoring import setup_versions as _sv
                    res.update(_sv.field_upload(setup, sid, base, author=_cfg_author()))
                except Exception as _e:  # noqa: BLE001
                    res.update({"ok": False, "reason": f"{type(_e).__name__}: {_e}"})
                res["done"] = True
            _cfg["busy"] = True
            threading.Thread(target=_work, daemon=True).start()

            def _check():
                if not res.get("done"):
                    QtCore.QTimer.singleShot(400, _check)
                    return
                _cfg["busy"] = False
                on_done(res)
            QtCore.QTimer.singleShot(300, _check)

        def _cfg_save_cloud():
            setup = _cfg_current_setup()
            if setup is None or not setup.channels:
                _cfg["view"].send({"wm": "toast", "text": "Add at least one sensor before saving"})
                return
            if _cfg.get("busy"):
                _cfg["view"].send({"wm": "toast", "text": "Upload in progress…"})
                return
            from core.remote_monitoring.config import _slug, save_setup as _save_local
            sid = _cfg.get("sid") or _slug(setup.machine.name or "Machine")
            base = _cfg.get("base")

            def _done(res):
                from core.remote_monitoring import config_bridge as _cb
                from core.remote_monitoring import setup_versions as _sv
                if res.get("ok"):
                    _cfg["sid"] = sid
                    if res.get("published"):
                        _cfg["base"] = int(res["published"])
                    _sv.clear_pending()
                    _cfg["view"].send({"wm": "versions", "versions": _cb.versions_view(_cfg_versions(sid)),
                                       "toast": res.get("text", "Saved")})
                    return
                try:
                    _save_local(setup)                     # offline-first: queda en este PC
                except Exception:  # noqa: BLE001
                    pass
                if res.get("offline") or res.get("reason") == "offline":
                    _sv.queue_pending(setup, sid, base)    # se reintenta sola al volver la conexión
                    _cfg["view"].send({"wm": "toast", "text": "No cloud connection — saved on this PC. "
                                       "It uploads automatically when the connection returns."})
                else:
                    _cfg["view"].send({"wm": "toast",
                                       "text": f"Could not save to the cloud: {res.get('reason')}"})
            _cfg_run_upload(setup, sid, base, _done)

        def _cfg_retry_pending():
            """Cada 2 min: si quedó una subida pendiente (sin internet), reintenta."""
            try:
                from core.remote_monitoring import setup_versions as _sv
                from core.remote_monitoring.config import setup_from_dict as _sfd
                pend = _sv.read_pending()
                if not pend or _cfg.get("busy") or _cfg.get("view") is None:
                    return
                setup = _sfd(pend.get("setup") or {})

                def _done(res):
                    if res.get("ok"):
                        _sv.clear_pending()
                        if _cfg.get("sid") in (None, pend.get("sid")):
                            _cfg["sid"] = pend.get("sid")
                            if res.get("published"):
                                _cfg["base"] = int(res["published"])
                        _cfg["view"].send({"wm": "toast", "text": "Pending upload sent — " + res.get("text", "")})
                    elif not res.get("offline"):
                        _sv.clear_pending()                # error real (no de red): no insistir en bucle
                        _cfg["view"].send({"wm": "toast",
                                           "text": f"Pending upload failed: {res.get('reason')}"})
                _cfg_run_upload(setup, pend.get("sid"), pend.get("base"), _done)
            except Exception:  # noqa: BLE001
                pass

        def _cfg_check_newer():
            """Cada 5 min: si la web publicó una versión más nueva de la máquina
            cargada, avisa con un botón para cargarla (no la cambia sola)."""
            sid, base = _cfg.get("sid"), _cfg.get("base")
            if not sid or not base or _cfg.get("view") is None:
                return
            out = {}

            def _work():
                try:
                    from core.remote_monitoring import setup_versions as _sv
                    out["pub"] = _sv.published_version(_sv.list_versions(sid))
                except Exception:  # noqa: BLE001
                    out["pub"] = None
                out["done"] = True
            threading.Thread(target=_work, daemon=True).start()

            def _check():
                if not out.get("done"):
                    QtCore.QTimer.singleShot(500, _check)
                    return
                pub = out.get("pub")
                if pub and pub > int(base) and _cfg.get("sid") == sid and _cfg.get("notified") != (sid, pub):
                    _cfg["notified"] = (sid, pub)
                    _cfg["view"].send({"wm": "notice", "load": f"cloud:{sid}", "label": f"Load v{pub}",
                                       "text": f"v{pub} of this machine was published on the web "
                                               f"(you are on v{base})."})
            QtCore.QTimer.singleShot(500, _check)

        def _cfg_on_message(m):
            from core.remote_monitoring import config_bridge as _cb
            wm = m.get("wm")
            if m.get("setup"):
                _cfg["setup"] = m["setup"]
            if wm == "changed":
                _cfg_sync_later()
                return
            if wm != "action":
                return
            name = m.get("name")
            if name == "load":
                _cfg_load(m.get("id"))
            elif name == "new":
                from core.remote_monitoring.config import AcqSetup as _AS, MachineConfig as _MC
                _cfg_send_init(_AS(machine=_MC(name="", rpm_nominal=3000.0)), unlocked=0, step=0,
                               built=False, toast="New machine — fill the asset record, then Continuar")
                _built["ok"] = False
            elif name == "build":
                out = _cb.handle_build(_cfg["setup"] or {}, m.get("spec") or {}, hw=_cfg_hw())
                _cfg["setup"] = out["setup"]
                _built["ok"] = True
                _layout_ui["spec"] = m.get("spec") or {}
                _cfg["view"].send(out)
                _cfg_sync_later()
            elif name == "validate":
                _cfg_sync_widgets()
                try:
                    _run_validation()                      # gating de Iniciar (0 errores)
                except Exception:  # noqa: BLE001
                    pass
                _cfg["view"].send({"wm": "findings", "findings": _cb.findings(_cfg["setup"] or {})})
            elif name == "apply":
                _cfg_sync_widgets()
            elif name == "save":
                # UN solo Guardar: este PC (setup completo + librería) y la nube.
                # Sin internet queda en cola y sube solo (ver _cfg_retry_pending).
                _cfg_sync_widgets()
                try:
                    from core.remote_monitoring.config import save_setup as _save_local
                    _save_local(_cfg_current_setup())
                    save_to_library(read_form()); refresh_lib()
                except Exception:  # noqa: BLE001
                    pass
                _cfg_save_cloud()
            elif name == "save_cloud":
                _cfg_save_cloud()
            elif name == "save_local":
                _cfg_sync_widgets()
                try:
                    from core.remote_monitoring.config import save_setup as _save_local
                    _save_local(_cfg_current_setup())     # AcqSetup completo (Live, Modbus, tren)
                except Exception:  # noqa: BLE001
                    pass
                do_save_lib()
            elif name == "save_file":
                _cfg_sync_widgets()
                _export_config()
            elif name == "open_file":
                _cfg["imported"] = None
                _import_config()
                if _cfg.get("imported") is not None:
                    _cfg_send_init(_cfg["imported"], unlocked=_cb_last(), step=0, toast="File loaded")
                    _cfg_extras_apply(_cfg["imported"])
            elif name == "apply_measure":
                _diag("CLICK medir")
                fs = _cb.findings(_cfg["setup"] or {})
                if _cb.n_errors(fs):
                    _cfg["view"].send({"wm": "findings", "findings": fs,
                                       "toast": "Fix Validation errors before measuring"})
                    return
                _fs0 = _cfg_current_setup()
                if _fs0 is not None:
                    _fs1, _fit_msg = _cfg_fit_hw(_fs0, "antes de medir")
                    if _fit_msg:
                        _cfg["setup"] = _cb.normalize(_fs1)
                        _cfg["view"].send({"wm": "setup", "setup": _cfg["setup"], "toast": _fit_msg})
                _cfg_sync_widgets()
                _cfg["view"].send({"wm": "toast", "text": "Preparando la medición…"})
                do_apply()
                _carry = {"setup": _cfg.get("setup"), "sid": _cfg.get("sid"), "base": _cfg.get("base")}
                if pending.pop("same_machine", False):
                    _diag("RESULT misma maquina -> Live sin rearmar")
                    _diag_upload()
                    _remember_last(getattr(args, "machine_file", ""), _carry)
                    for _ti in range(tabs.count()):            # ya armada → directo a Live
                        if tabs.tabText(_ti) == "Live":
                            tabs.setCurrentIndex(_ti); break
                    _revalidate()
                    return
                if pending.get("path"):
                    # La ventana se rearma con la máquina nueva: la configuración
                    # sigue cargada y se abre directo Live (antes volvía vacía).
                    pending["cfg"] = _carry
                    pending["tab"] = "Live"
                    pending["path"] = _remember_last(pending["path"], _carry) or pending["path"]

        if not os.environ.get("WM_LEGACY_CONFIG"):
            try:
                from field_ui.builder import ConfigView
                _cfg["view"] = ConfigView()
                _cfg["view"].message.connect(_cfg_on_message)
                try:      # si el motor web se cae, la vista se recarga sola = "se cerró y volvió"
                    _cfg["view"].view.page().renderProcessTerminated.connect(
                        lambda st_, code: _diag(f"WEBVIEW config renderer terminated status={st_} code={code}"))
                except Exception:  # noqa: BLE001
                    pass
                # La pantalla nueva reemplaza rail + pestañas + botonera Qt (quedan ocultos
                # como modelo interno de la adquisición).
                for _w in (cfg_rail, cfg_tabs, btn_refresh, btn_next, btn_cloud, btn_savefile,
                           btn_save, btn_apply):
                    _w.hide()
                cfg_ol.insertWidget(1, _cfg["view"], 1)
                # El layout oculto (rail + pestañas) ya no reserva alto: todo para config.html.
                for _i in range(cfg_ol.count()):
                    if cfg_ol.itemAt(_i) is not None and cfg_ol.itemAt(_i).layout() is _cfg_body:
                        cfg_ol.setStretch(_i, 0)
                _start = _form_to_setup()
                if (_start.machine.name or "") in _GENERIC_MACHINE:
                    _start.machine.name = ""
                _carry = pending.pop("cfg", None)
                if _carry and _carry.get("setup"):
                    # Rearme tras "Medir": la misma máquina sigue cargada.
                    from core.remote_monitoring.config import setup_from_dict as _sfd0
                    _cfg_send_init(_sfd0(_carry["setup"]), sid=_carry.get("sid"),
                                   base=_carry.get("base"), unlocked=_cb_last(), step=_cb_last(), built=True)
                    _built["ok"] = True
                else:
                    # Máquina NUEVA: los sensores los define el tren del Constructor. No
                    # se arrastran los de la sesión anterior (salían BNC 21+ duplicados).
                    _start.channels = []
                    _start.layout = {}
                    # El flujo arranca bloqueado: hay que construir el tren.
                    _cfg_send_init(_start, unlocked=0, step=0, built=False)
                # Subidas pendientes (sin internet) + aviso de versión nueva publicada en la web.
                _cfg["timer"] = QtCore.QTimer(win)
                _cfg["timer"].setInterval(120_000)
                _cfg["timer"].timeout.connect(_cfg_retry_pending)
                _cfg["timer"].start()
                QtCore.QTimer.singleShot(15_000, _cfg_retry_pending)
                _cfg["newer"] = QtCore.QTimer(win)
                _cfg["newer"].setInterval(300_000)
                _cfg["newer"].timeout.connect(_cfg_check_newer)
                _cfg["newer"].start()
            except Exception as _ce:  # noqa: BLE001
                print("config.html no disponible — configuración Qt clásica:", _ce)
                _cfg["view"] = None

        # Dev: captura de la ventana para verificar la UI sin control de pantalla.
        if os.environ.get("WM_DEV_SNAPSHOT"):
            def _dev_snap():
                try:
                    tabs.setCurrentWidget(cfg_outer)
                    if os.environ.get("WM_DEV_SIZES"):
                        print("DEV_MIN win", win.minimumSizeHint().width(), win.minimumSizeHint().height())
                        for _ti in range(tabs.count()):
                            _mh = tabs.widget(_ti).minimumSizeHint()
                            print("DEV_MIN tab", tabs.tabText(_ti), _mh.width(), _mh.height())
                    if os.environ.get("WM_DEV_START"):
                        QtCore.QTimer.singleShot(0, do_start)
                    if os.environ.get("WM_DEV_TAB"):
                        tabs.setCurrentIndex(int(os.environ["WM_DEV_TAB"]))
                    if os.environ.get("WM_DEV_AN"):
                        for _r in range(an_rail.count()):
                            if an_rail.item(_r).text() == os.environ["WM_DEV_AN"]:
                                an_rail.setCurrentRow(_r)
                    if os.environ.get("WM_DEV_RESIZE"):
                        _rw, _rh = (int(x) for x in os.environ["WM_DEV_RESIZE"].split("x"))
                        win.showNormal(); win.setMinimumSize(1, 1); win.resize(_rw, _rh)
                    if os.environ.get("WM_DEV_JS") and _cfg.get("view") is not None \
                            and not pending.get("dev_js_done"):
                        pending["dev_js_done"] = True        # solo en la 1ª ventana
                        _cfg["view"].view.page().runJavaScript(os.environ["WM_DEV_JS"])
                    if os.environ.get("WM_DEV_ACTION") and not pending.get("dev_act_done"):
                        pending["dev_act_done"] = True       # p.ej. apply_measure (solo 1ª ventana)
                        if os.environ["WM_DEV_ACTION"] == "do_apply":
                            do_apply()
                        else:
                            _cfg_on_message({"wm": "action", "name": os.environ["WM_DEV_ACTION"],
                                             "setup": _cfg.get("setup")})
                    def _dev_save():
                        try:
                            win.grab().save(os.environ["WM_DEV_SNAPSHOT"]); print("DEV_SNAPSHOT saved")
                        except RuntimeError:
                            pass                       # ventana ya reemplazada
                    QtCore.QTimer.singleShot(int(os.environ.get("WM_DEV_SNAP_DELAY", "2500")), _dev_save)
                except Exception as _se:  # noqa: BLE001
                    print("DEV_SNAPSHOT failed:", _se)
            QtCore.QTimer.singleShot(6000, _dev_snap)

        # Entrada de Config = Machine (paso 1 del flujo: identificar la máquina,
        # después el Constructor arma el tren/sondas).
        try:
            cfg_tabs.setCurrentWidget(pg_machine)
        except Exception:  # noqa: BLE001
            pass

        # --- Monitoreo (adquisición + estado + tabular rápido, estilo web) ---
        from core.remote_monitoring.stream_source import channel_kind as _ckind
        from core.remote_monitoring.recorder import (sync_pending, local_usage, free_bytes,
                                                     pending_count)
        ALARM_DEF = {"prox": (2.5, 4.0), "vel": (2.8, 4.5), "accel": (4.5, 7.1)}

        # Alert / Danger CONFIGURADOS por canal (Configuration → Channel editor). Antes
        # se usaban valores fijos por tipo de sensor y lo configurado no contaba.
        _ch_limits = {}
        try:
            if getattr(args, "machine_file", ""):
                from core.remote_monitoring.sim_machine import SimMachine as _SM
                for _s in _SM.load(args.machine_file).sensors:
                    if (_s.alarm or 0) > 0 or (_s.danger or 0) > 0:
                        _ch_limits[_s.name] = (float(_s.alarm or 0), float(_s.danger or 0))
        except Exception:  # noqa: BLE001
            _ch_limits = {}

        def _alarm_for(c):
            if args.alarm or args.danger:
                return args.alarm, args.danger
            if c.name in _ch_limits:
                return _ch_limits[c.name]
            return ALARM_DEF.get(_ckind(c), (0.0, 0.0))

        from core.remote_monitoring import field_views as FV
        _dn = FV.disp                      # etiqueta de pantalla: 1Y_D → 1YD

        def _amp3(eu0, fs, f1, kind, kph0=None, runout=None, band=(0.0, 0.0)):
            """Overall + 1X + 2X en la convención de la NORMA del sensor:
            proximidad → pp (API 670/ISO 7919); velocidad/acel → RMS (ISO 20816).
            Amplitudes 1X/2X del pico del espectro (no colapsan). FASE por order
            tracking anclado al keyphasor (kph0) → estable; si no hay keyphasor
            cae a demodulación síncrona (puede caminar).

            runout = {"1": (amp0pk, fase), "2": ...} del slow-roll → si viene, el 1X/2X
            se COMPENSA por resta vectorial sobre el vector síncrono (API 670). El Direct
            (overall) NUNCA se compensa — es el movimiento total por definición."""
            from core.remote_monitoring.keyphasor import one_x_sync, one_x_vector
            # Direct/overall sobre la señal filtrada a la banda de medición del canal
            # (f_min..f_max por norma; editable en Config). prox→pp, vel/accel→rms.
            _bf = _band_filter(eu0, fs, band[0], band[1])
            if kind == "prox":
                ov = float(_bf.max() - _bf.min()); k = 2.0            # 0-pk → pp
            else:
                ov = float(np.sqrt(np.mean(_bf ** 2))); k = 1.0 / np.sqrt(2.0)  # 0-pk → rms
            fr, mag = _spectrum(eu0, fs)
            def _order(o):
                if not f1:
                    return 0.0, 0.0
                ft = o * f1; b = (fr >= ft * 0.8) & (fr <= ft * 1.2)
                amp = float(mag[b].max()) * k if b.any() else 0.0
                ph = 0.0; svec = None
                if kph0 is not None:
                    svec = one_x_sync(eu0, kph0, fs, order=o)   # (amp0pk, fase, rpm) REF keyphasor
                    if svec is not None:
                        ph = svec[1]
                    else:
                        _, ph = one_x_vector(eu0, fs, ft)
                else:
                    _, ph = one_x_vector(eu0, fs, ft)
                # Compensación slow-roll: resta vectorial en 0-pk sobre el vector síncrono.
                _rr = runout.get(str(int(o))) if runout else None
                if _rr and svec is not None:
                    meas = svec[0] * np.exp(1j * np.radians(svec[1]))   # 0-pk medido
                    ref = _rr[0] * np.exp(1j * np.radians(_rr[1]))      # 0-pk runout
                    comp = meas - ref
                    amp = float(np.abs(comp)) * k                      # 0-pk → pp/rms
                    ph = float(np.degrees(np.angle(comp)) % 360.0)
                return amp, ph
            a1, p1 = _order(1.0); a2, p2 = _order(2.0)
            return ov, a1, p1, a2, p2

        mon_w = QtWidgets.QWidget(); mon_l = QtWidgets.QVBoxLayout(mon_w)
        # tira de estado (RPM · 1X · Estado · Ventana · Samples · Vectores · Guardados · Tamaño)
        strip = QtWidgets.QFrame(); strip.setObjectName("statStrip")
        # selector con # → el borde queda SOLO en el panel, no en cada celda (bug anterior)
        strip.setStyleSheet(f"QFrame#statStrip {{ background:{PANEL}; border:1px solid {LINE}; "
                            f"border-radius:10px; }}")
        sl = QtWidgets.QHBoxLayout(strip); sl.setContentsMargins(6, 8, 6, 8); sl.setSpacing(0)
        sv = {}

        def _statcell(key, label, first=False):
            w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w)
            v.setContentsMargins(18, 2, 18, 2); v.setSpacing(2)
            if not first:                                   # divisor sutil entre métricas
                w.setStyleSheet(f"border-left:1px solid {LINE};")
            lab = QtWidgets.QLabel(label)
            lab.setStyleSheet("border:none; color:#8a97ab; font-size:10px; font-weight:700;"
                              " letter-spacing:.06em;")
            val = QtWidgets.QLabel("—")
            val.setStyleSheet(f"border:none; color:{INK}; font-size:18px; font-weight:800;"
                              " font-family:'IBM Plex Mono','IBM Plex Mono',monospace;")
            v.addWidget(lab); v.addWidget(val); sv[key] = val
            sl.addWidget(w)
        _cells = [("rpm", "RPM"), ("x1", "1X"), ("estado", "STATUS"), ("srate", "SAMPLING"),
                  ("vent", "WINDOW"), ("samp", "SAMPLES"), ("vect", "VECTORS"),
                  ("guard", "SAVED"), ("size", "SIZE")]
        for _n, (_k, _l) in enumerate(_cells):
            _statcell(_k, _l, first=(_n == 0))
        sl.addStretch(1); mon_l.addWidget(strip)

        # --- Runout / Slow-roll (compensación API 670) — visible SIEMPRE en Monitoring ---
        sr_row = QtWidgets.QHBoxLayout()
        sr_row.addWidget(QtWidgets.QLabel("<b>Runout / Slow-roll:</b>"))
        btn_sr_auto = QtWidgets.QPushButton("Auto desde datos ▸ aceptar/editar")
        btn_sr_auto.setToolTip("Calcula el vector de runout del ARRANQUE (banda de giro lento por "
                               "norma: crítica/3 o 15% inferior) y lo muestra para aceptar o editar. ADRE 408.")
        btn_sr_live = QtWidgets.QPushButton("Capturar en vivo")
        btn_sr_live.setToolTip("Captura el runout a la velocidad ACTUAL (con el rotor girando LENTO).")
        chk_runout = QtWidgets.QCheckBox("Compensar (restar runout)")
        chk_runout.setToolTip("Resta el vector de runout al 1X/2X en tabla, Bode y Polar. "
                              "El Direct NO se compensa (movimiento total, por norma).")
        lbl_sr = QtWidgets.QLabel("— sin vector —"); lbl_sr.setStyleSheet("color:#8aa0b6;font-weight:600;")
        for _wq in (btn_sr_auto, btn_sr_live):
            _wq.setStyleSheet("QPushButton{background:#0ea5e9;color:white;border:none;font-weight:700;"
                              "padding:5px 13px;border-radius:6px;} QPushButton:hover{background:#0284c7;}")
        sr_row.addWidget(btn_sr_auto); sr_row.addWidget(btn_sr_live)
        sr_row.addSpacing(10); sr_row.addWidget(chk_runout); sr_row.addSpacing(8)
        sr_row.addWidget(lbl_sr); sr_row.addStretch(1)
        mon_l.addLayout(sr_row)

        # --- Panel de cojinetes (System1: zona ISO + 1X amp/fase + gap por cojinete) ---
        from collections import OrderedDict as _OD
        _brg_groups = _OD()
        for _bi, _bc in vib:
            _brg_groups.setdefault(_bearing_no(_bc.name) or 1, []).append((_bi, _bc))
        brg_cards = {}
        if _brg_groups:
            _blab = QtWidgets.QLabel("BEARINGS")
            _blab.setStyleSheet("color:#5f77a3; font:700 10px 'IBM Plex Mono',monospace;"
                                " letter-spacing:.14em;")
            _brow = QtWidgets.QHBoxLayout(); _brow.setSpacing(8)
            for _bn in _brg_groups:
                _card = QtWidgets.QFrame(); _card.setObjectName("brgCard")
                _card.setStyleSheet("QFrame#brgCard{background:%s;border:1px solid %s;"
                                    "border-left:3px solid #27c08a;border-radius:10px;}" % (PANEL2, LINE))
                _cv = QtWidgets.QVBoxLayout(_card)
                _cv.setContentsMargins(12, 9, 12, 9); _cv.setSpacing(4)
                _hh = QtWidgets.QHBoxLayout(); _hh.setSpacing(8)
                _nm = QtWidgets.QLabel(f"Brg {_bn}")
                _nm.setStyleSheet("border:none;color:#e8f0f8;font:800 13px 'IBM Plex Sans';")
                _zone = QtWidgets.QLabel("—"); _zone.setAlignment(QtCore.Qt.AlignCenter)
                _zone.setStyleSheet("border:1px solid #bfe3cf;background:#e6f4ea;color:#166534;"
                                    "border-radius:999px;padding:1px 9px;font:800 9px 'IBM Plex Sans';")
                _hh.addWidget(_nm); _hh.addStretch(1); _hh.addWidget(_zone)
                _v1 = QtWidgets.QLabel("1X  —")
                _v1.setStyleSheet("border:none;color:#9db6cd;font:600 11px 'IBM Plex Mono',monospace;")
                _v2 = QtWidgets.QLabel("Gap  —")
                _v2.setStyleSheet("border:none;color:#8090a6;font:600 11px 'IBM Plex Mono',monospace;")
                _cv.addLayout(_hh); _cv.addWidget(_v1); _cv.addWidget(_v2)
                _brow.addWidget(_card)
                brg_cards[_bn] = {"zone": _zone, "v1": _v1, "v2": _v2, "card": _card}
            _brow.addStretch(1)
            _bwrap = QtWidgets.QVBoxLayout(); _bwrap.setSpacing(5)
            _bwrap.addWidget(_blab); _bwrap.addLayout(_brow)
            mon_l.addLayout(_bwrap)

        # (Start/Stop/Save/Upload/Delete live in the top toolbar)
        ctl = QtWidgets.QHBoxLayout()
        lbl_disk = QtWidgets.QLabel("Disk: —"); lbl_disk.setStyleSheet("color:#8aa0b6;")
        ctl.addStretch(1); ctl.addWidget(lbl_disk)
        mon_l.addLayout(ctl)
        # tabular list — current values (fast)
        tblt = QtWidgets.QTableWidget(len(vib), 10)
        tblt.setHorizontalHeaderLabels(["Sensor", "Gap", "Overall", "1X", "1X phase",
                                        "2X", "2X phase", "Alarm", "Danger", "Status"])
        tblt.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        tblt.verticalHeader().setVisible(False)
        tblt.setAlternatingRowColors(True)
        tblt.setShowGrid(False)
        tblt.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        tblt.setFocusPolicy(QtCore.Qt.NoFocus)
        mon_l.addWidget(tblt, 1)
        mon_l.addWidget(QtWidgets.QLabel(
            "<i style='color:#8aa0b6'>Amplitudes by standard: displacement in pp (API 670 · "
            "ISO 7919), velocity/acceleration in RMS (ISO 20816).</i>"))
        # --- Área ANÁLISIS: todas las vistas de gráficos bajo UN tab "Análisis" con
        #     rail lateral (mismo esquema que Live/Config). an_tabs = sub-pestañas;
        #     su barra se oculta abajo y un rail las selecciona. ---
        an_tabs = QtWidgets.QTabWidget()
        an_tabs.addTab(mon_w, "Monitoring")

        # --- Tendencias: varios canales, variable a elegir, Alert / Danger ---
        trend_w = QtWidgets.QWidget(); trend_l = QtWidgets.QVBoxLayout(trend_w)
        _trh = QtWidgets.QHBoxLayout()
        _trh.addWidget(QtWidgets.QLabel("<b>Tendencias</b>"))
        _trh.addStretch(1)
        _trh.addWidget(QtWidgets.QLabel("Variable:"))
        cb_tvar = QtWidgets.QComboBox()
        for _k, _lbl in FV.TREND_VARS:
            cb_tvar.addItem(_lbl, _k)
        _trh.addWidget(cb_tvar)
        _trh.addWidget(QtWidgets.QLabel("  Ventana:"))
        cb_twin = QtWidgets.QComboBox(); cb_twin.addItems(["5 min", "30 min", "2 h", "Todo"])
        cb_twin.setCurrentText("30 min"); _trh.addWidget(cb_twin)
        chk_tlim = QtWidgets.QCheckBox("Alert / Danger"); chk_tlim.setChecked(True)
        _trh.addWidget(chk_tlim)
        trend_l.addLayout(_trh)
        _trb = QtWidgets.QHBoxLayout(); trend_l.addLayout(_trb, 1)
        lst_tch = QtWidgets.QListWidget(); lst_tch.setFixedWidth(170)
        lst_tch.setStyleSheet("QListWidget{background:%s;border:1px solid %s;border-radius:8px;}" % (PANEL, LINE))
        for (_ti, _tcc) in vib:
            _itm = QtWidgets.QListWidgetItem(_dn(_tcc.name))
            _itm.setData(QtCore.Qt.UserRole, _tcc.name)
            _itm.setFlags(_itm.flags() | QtCore.Qt.ItemIsUserCheckable)
            _itm.setCheckState(QtCore.Qt.Checked)
            lst_tch.addItem(_itm)
        _trb.addWidget(lst_tch)
        gl_trend = pg.GraphicsLayoutWidget(); _trb.addWidget(gl_trend, 1)
        p_trend = gl_trend.addPlot(axisItems={"bottom": pg.DateAxisItem(orientation="bottom")})
        p_trend.showGrid(x=True, y=True, alpha=0.10)
        p_trend.getAxis("left").enableAutoSIPrefix(False)
        p_trend.addLegend(offset=(10, 10))
        trend_curves = {}
        trend_lim = {"al": pg.InfiniteLine(angle=0, pen=pg.mkPen("#e6b93f", width=1.2, style=QtCore.Qt.DashLine),
                                           label="Alert {value:.2f}", labelOpts={"color": "#e6b93f", "position": 0.03}),
                     "dg": pg.InfiniteLine(angle=0, pen=pg.mkPen("#ec4b52", width=1.2, style=QtCore.Qt.DashLine),
                                           label="Danger {value:.2f}", labelOpts={"color": "#ec4b52", "position": 0.03})}
        p_trend.addItem(trend_lim["al"]); p_trend.addItem(trend_lim["dg"])
        trend_buf = {"t": [], "v": {}}                     # (compat: ya no se usa)
        trend_tb = FV.TrendBuffer(warmup_s=4.0)
        an_tabs.addTab(trend_w, "Trends")

        # --- Onda (ANÁLISIS: formas de onda + espectro) ---
        ond_w = QtWidgets.QWidget(); ond_l = QtWidgets.QVBoxLayout(ond_w)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("<b>Forma de onda</b>"))
        top.addWidget(QtWidgets.QLabel(
            "<i style='color:#8aa0b6'>arranca en el keyphasor (○) · doble clic = una sola con su "
            "espectro</i>"))
        top.addStretch(1)
        top.addWidget(QtWidgets.QLabel("Vueltas:"))
        cb_wrevs = QtWidgets.QComboBox(); cb_wrevs.addItems(["2", "4", "8", "16"])
        cb_wrevs.setCurrentText("4"); top.addWidget(cb_wrevs)
        top.addWidget(QtWidgets.QLabel("  Filtro:"))
        cb_wfilt = QtWidgets.QComboBox(); cb_wfilt.addItems(FV.FILTERS)
        cb_wfilt.setToolTip("Direct = banda de medición del canal (quita el ruido de alta frecuencia)\n"
                            "1X / 2X = solo ese orden de la velocidad · Sin filtro = señal cruda")
        top.addWidget(cb_wfilt)
        ond_l.addLayout(top)
        gl = pg.GraphicsLayoutWidget(); ond_l.addWidget(gl, 1)
        gl.ci.setContentsMargins(2, 2, 2, 2); gl.ci.setSpacing(2)
        wave_curves = []; wave_plots = []; wave_stats = []; wave_pills = []; wave_kph = []
        for r, (i, c) in enumerate(vib):
            p = gl.addPlot(row=r, col=0); p.showGrid(x=True, y=True, alpha=0.10)
            col = SENSOR_COLORS.get(_ckind(c), CORN)
            for _ax in ("left", "bottom"):
                p.getAxis(_ax).enableAutoSIPrefix(False)     # sin "(x0.001)": unidades reales
            p.setLabel("left", f"{_dn(c.name)}  ({(c.units or '').split()[0]})", color=col)
            p.getAxis("bottom").setStyle(showValues=(r == len(vib) - 1))
            if r == len(vib) - 1:
                p.setLabel("bottom", "Tiempo (ms)")
            p.addLine(y=0, pen=pg.mkPen("#2b4866", width=1))
            wave_curves.append(p.plot(pen=pg.mkPen(col, width=1.8)))
            # KEYPHASOR estilo Bently: punto HUECO (blank) sobre la onda en cada vuelta.
            kphm = pg.ScatterPlotItem(size=11, symbol="o", brush=pg.mkBrush(None),
                                      pen=pg.mkPen("#f8fafc", width=2))
            p.addItem(kphm); wave_kph.append(kphm)
            pill = pg.TextItem(_dn(c.name), color="w", anchor=(0, 0), fill=pg.mkBrush(col))
            p.addItem(pill); wave_pills.append(pill)
            stt = pg.TextItem("", color=MUTE, anchor=(1, 0)); p.addItem(stt); wave_stats.append(stt)
            wave_plots.append(p)
        for _p in wave_plots[1:]:
            _p.setXLink(wave_plots[0])          # todas las ondas ALINEADAS en X (arrancan en 0)
        p_spec = gl.addPlot(row=len(vib), col=0); p_spec.showGrid(x=False, y=True, alpha=0.06)
        p_spec.setLabel("left", "amplitude"); p_spec.setLabel("bottom", "Frequency (CPM)")
        p_spec.setTitle("Spectrum (FFT)", color=NAVY, size="9pt")
        spec_curve = p_spec.plot(pen=pg.mkPen(AMBER, width=1.4))
        def _ordline(col):
            ln = pg.InfiniteLine(angle=90, pen=pg.mkPen(col, width=1, style=QtCore.Qt.DashLine))
            p_spec.addItem(ln); return ln
        v1x = _ordline(REDL); v2x = _ordline(AMBER); v3x = _ordline("#2fa36b")
        def _ordlbl(txt, col):
            t = pg.TextItem(txt, color=col, anchor=(0.5, 1.0))
            t.setFont(QtGui.QFont("Consolas", 8, QtGui.QFont.Bold))
            p_spec.addItem(t); t.hide(); return t
        l1x = _ordlbl("1X", REDL); l2x = _ordlbl("2X", AMBER); l3x = _ordlbl("3X", "#2fa36b")
        spec_info = pg.TextItem("", color=NAVY, anchor=(1, 0)); p_spec.addItem(spec_info)
        # Cursor del espectro: mové el mouse y muestra "valor unidad @ CPM"
        spec_data = {}
        spec_cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen("#9db6cd", width=1))
        spec_cur_txt = pg.TextItem("", color="#0F1E3D", anchor=(0, 1))
        p_spec.addItem(spec_cursor); p_spec.addItem(spec_cur_txt); spec_cursor.hide()

        def _spec_mouse(pos):
            try:
                cpm = spec_data.get("cpm"); mag = spec_data.get("mag")
                if cpm is None or not len(cpm) or not p_spec.sceneBoundingRect().contains(pos):
                    spec_cursor.hide(); spec_cur_txt.setText(""); return
                vx = float(p_spec.vb.mapSceneToView(pos).x())
                j = int(np.abs(cpm - vx).argmin())
                spec_cursor.setPos(float(cpm[j])); spec_cursor.show()
                spec_cur_txt.setText(f"{mag[j]:.3g} {spec_data.get('unit','')} @ {cpm[j]:.0f} CPM")
                spec_cur_txt.setPos(float(cpm[j]), float(mag[j]))
            except Exception:  # noqa: BLE001
                pass
        p_spec.scene().sigMouseMoved.connect(_spec_mouse)
        an_tabs.addTab(ond_w, "Waveform")

        # --- Espectro: span por ÓRDENES de la velocidad real (10X por defecto) ---
        spec_w = QtWidgets.QWidget(); spec_ly = QtWidgets.QVBoxLayout(spec_w)
        _sph = QtWidgets.QHBoxLayout()
        _sph.addWidget(QtWidgets.QLabel("<b>Espectro</b>"))
        lbl_spec_info = QtWidgets.QLabel(""); lbl_spec_info.setStyleSheet("color:#8aa0b6;")
        _sph.addWidget(lbl_spec_info)
        _sph.addStretch(1); _sph.addWidget(QtWidgets.QLabel("Canal:"))
        cb_spec_ch = QtWidgets.QComboBox()
        for (_sci, _scc) in vib:
            cb_spec_ch.addItem(_dn(_scc.name))
        _sph.addWidget(cb_spec_ch)
        _sph.addWidget(QtWidgets.QLabel("  Span:"))
        cb_spec_span = QtWidgets.QComboBox(); cb_spec_span.addItems(FV.SPANS)
        cb_spec_span.setToolTip("10X / 20X / 50X = múltiplos de la velocidad REAL (se ajusta solo)\n"
                                "Fmax de Acquisition = el Fmax configurado para el tipo de sensor")
        _sph.addWidget(cb_spec_span)
        _sph.addWidget(QtWidgets.QLabel("  Eje:"))
        cb_spec_unit = QtWidgets.QComboBox(); cb_spec_unit.addItems(["CPM", "Hz", "Órdenes"])
        _sph.addWidget(cb_spec_unit)
        spec_ly.addLayout(_sph)
        _spb = QtWidgets.QHBoxLayout(); spec_ly.addLayout(_spb, 1)
        gl_spec2 = pg.GraphicsLayoutWidget(); _spb.addWidget(gl_spec2, 1)
        p_spec2 = gl_spec2.addPlot(); p_spec2.showGrid(x=True, y=True, alpha=0.10)
        for _ax in ("left", "bottom"):
            p_spec2.getAxis(_ax).enableAutoSIPrefix(False)
        spec_curve2 = p_spec2.plot(pen=pg.mkPen(CORN, width=1.6), fillLevel=0,
                                   brush=pg.mkBrush(52, 198, 232, 40))
        _spec_ord = []
        for _ko in range(1, 11):
            _oln = pg.InfiniteLine(angle=90, pen=pg.mkPen(REDL if _ko == 1 else AMBER if _ko == 2 else "#3b5878",
                                                          width=1, style=QtCore.Qt.DashLine))
            _olb = pg.TextItem(f"{_ko}X", color=(REDL if _ko == 1 else AMBER if _ko == 2 else "#7d97b3"),
                               anchor=(0.5, 1.0))
            p_spec2.addItem(_oln); p_spec2.addItem(_olb); _spec_ord.append((_oln, _olb))
        # tabla de órdenes a la derecha (1X..10X con amplitud)
        tbl_ord = QtWidgets.QTableWidget(10, 2)
        tbl_ord.setHorizontalHeaderLabels(["Orden", "Amplitud"])
        tbl_ord.verticalHeader().setVisible(False); tbl_ord.setShowGrid(False)
        tbl_ord.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        tbl_ord.setFixedWidth(220); tbl_ord.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        tbl_ord.setFocusPolicy(QtCore.Qt.NoFocus)
        _spb.addWidget(tbl_ord)
        an_tabs.addTab(spec_w, "Spectrum")

        # --- Tabular (lista de puntos: gap/overall/1X/zona) ---
        tabv_w = QtWidgets.QWidget(); tabv_l = QtWidgets.QVBoxLayout(tabv_w)
        tabv_l.addWidget(QtWidgets.QLabel(
            "<b>Tabular</b>  <span style='color:#8aa0b6'>lista de puntos · ISO 20816</span>"))
        tblv = QtWidgets.QTableWidget(len(vib), 6)
        tblv.setHorizontalHeaderLabels(["Sensor", "Gap", "Overall", "1X", "1X φ", "Zona"])
        tblv.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        tblv.verticalHeader().setVisible(False); tblv.setShowGrid(False)
        tblv.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection); tblv.setFocusPolicy(QtCore.Qt.NoFocus)
        tabv_l.addWidget(tblv, 1); an_tabs.addTab(tabv_w, "Tabular")

        # --- Full Spectrum (forward/reverse de un par X/Y por cojinete) ---
        _fs_pairs = []            # (label, xi, yi, sx, sy)
        _by_brg = {}
        for (_fi, _fc) in vib:
            if _ckind(_fc) not in ("prox", "vel", "accel"):
                continue
            _bn = _bearing_no(_fc.name) or 0
            _nm = _fc.name.upper()
            _d = _by_brg.setdefault(_bn, {})
            if "X" in _nm and "x" not in _d:
                _d["x"] = (_fi, _fc.sensitivity_mv_per_eu or 1.0)
            elif "Y" in _nm and "y" not in _d:
                _d["y"] = (_fi, _fc.sensitivity_mv_per_eu or 1.0)
        for _bn in sorted(_by_brg):
            _d = _by_brg[_bn]
            if "x" in _d and "y" in _d:
                _fs_pairs.append((f"Cojinete {_bn}", _d["x"][0], _d["y"][0], _d["x"][1], _d["y"][1]))
        fspec_w = QtWidgets.QWidget(); fspec_l = QtWidgets.QVBoxLayout(fspec_w)
        _fsh = QtWidgets.QHBoxLayout()
        _fsh.addWidget(QtWidgets.QLabel(
            "<b>Full Spectrum</b>  <span style='color:#8aa0b6'>forward (+) / reverse (−) · precesión</span>"))
        _fsh.addStretch(1); _fsh.addWidget(QtWidgets.QLabel("Cojinete:"))
        cb_fs = QtWidgets.QComboBox()
        for _p in _fs_pairs:
            cb_fs.addItem(_p[0])
        _fsh.addWidget(cb_fs); fspec_l.addLayout(_fsh)
        gl_fs = pg.GraphicsLayoutWidget(); fspec_l.addWidget(gl_fs, 1)
        p_fs = gl_fs.addPlot(); p_fs.showGrid(x=True, y=True, alpha=0.12)
        p_fs.setLabel("left", "amplitud"); p_fs.setLabel("bottom", "Frecuencia (CPM) · −reverse / +forward")
        p_fs.addLine(x=0, pen=pg.mkPen("#3a4c66", width=1))
        fs_curve = p_fs.plot(pen=pg.mkPen(GREEN, width=1.5))
        an_tabs.addTab(fspec_w, "FullSpectrum")

        # --- Deflexión del eje (ODS 1X: amplitud 1X por cojinete a lo largo del tren) ---
        defl_w = QtWidgets.QWidget(); defl_l = QtWidgets.QVBoxLayout(defl_w)
        defl_l.addWidget(QtWidgets.QLabel(
            "<b>Deflexión del eje</b>  <span style='color:#8aa0b6'>amplitud 1X por cojinete (ODS)</span>"))
        gl_defl = pg.GraphicsLayoutWidget(); defl_l.addWidget(gl_defl, 1)
        p_defl = gl_defl.addPlot(); p_defl.showGrid(x=True, y=True, alpha=0.12)
        p_defl.setLabel("left", "1X amp"); p_defl.setLabel("bottom", "cojinete (orden axial)")
        defl_curve = p_defl.plot(pen=pg.mkPen(CORN, width=2), symbol="o", symbolSize=9,
                                 symbolBrush=CORN)
        an_tabs.addTab(defl_w, "Deflection")

        # --- Waterfall (espectros apilados vs tiempo; acumula del canal seleccionado) ---
        wf_w = QtWidgets.QWidget(); wf_l = QtWidgets.QVBoxLayout(wf_w)
        _wfh = QtWidgets.QHBoxLayout()
        _wfh.addWidget(QtWidgets.QLabel(
            "<b>Waterfall</b>  <span style='color:#8aa0b6'>espectros apilados vs tiempo</span>"))
        _wfh.addStretch(1); _wfh.addWidget(QtWidgets.QLabel("Canal:"))
        cb_wf = QtWidgets.QComboBox()
        for (_wi, _wc) in vib:
            cb_wf.addItem(_wc.name)
        _wfh.addWidget(cb_wf); wf_l.addLayout(_wfh)
        gl_wf = pg.GraphicsLayoutWidget(); wf_l.addWidget(gl_wf, 1)
        p_wf = gl_wf.addPlot(); p_wf.showGrid(x=False, y=False)
        p_wf.setLabel("left", "tiempo →"); p_wf.setLabel("bottom", "Frecuencia (CPM)")
        wf_curves = [p_wf.plot(pen=pg.mkPen(pg.intColor(_r, hues=16), width=1)) for _r in range(16)]
        wf_buf = {"ch": -1, "spec": []}
        an_tabs.addTab(wf_w, "Waterfall")

        onda_focus = {"i": None}    # None = todas; idx = solo esa onda

        def _apply_onda_focus():
            fi = onda_focus["i"]
            for idx, p in enumerate(wave_plots):
                p.setVisible(fi is None or idx == fi)
            p_spec.setVisible(fi is not None)          # espectro SOLO al enfocar (doble clic)
        p_spec.setVisible(False)                        # arranca oculto (grilla = solo ondas)

        def _onda_dblclick(ev):
            try:
                if not ev.double():
                    return
                pos = ev.scenePos()
                for idx, p in enumerate(wave_plots):
                    if p.isVisible() and p.vb.sceneBoundingRect().contains(pos):
                        onda_focus["i"] = None if onda_focus["i"] == idx else idx
                        _apply_onda_focus(); return
                onda_focus["i"] = None; _apply_onda_focus()   # doble clic fuera → volver
            except Exception:  # noqa: BLE001
                pass
        gl.scene().sigMouseClicked.connect(_onda_dblclick)

        # --- Órbita (grilla de pares X/Y orientados por ángulo de sonda, estilo web) ---
        import math as _mo

        def _probe_angle(name):
            nm = (name or "").upper()
            if "Y" in nm: return 315.0     # 45°L
            if "X" in nm: return 45.0      # 45°R
            if "V" in nm: return 0.0       # vertical (TDC)
            if "H" in nm: return 90.0      # horizontal (lado R)
            return 0.0
        _byb = {}
        for i, c in vib:
            nm = c.name.upper()
            dg = "".join(ch for ch in nm if ch.isdigit()); brg = int(dg) if dg else 0
            ax = "Y" if ("Y" in nm or "V" in nm) else ("X" if ("X" in nm or "H" in nm) else "?")
            if ax != "?":
                _byb.setdefault(brg, {})[ax] = (i, c)
        orb_pairs = [(brg, _byb[brg]["Y"], _byb[brg]["X"])
                     for brg in sorted(_byb) if "Y" in _byb[brg] and "X" in _byb[brg]]
        orb_ok = len(orb_pairs) >= 1
        orb_items = []
        orb_focus = {"k": None}
        if orb_ok:
            orb_w = QtWidgets.QWidget(); orb_l = QtWidgets.QVBoxLayout(orb_w)
            _oh = QtWidgets.QHBoxLayout()
            _oh.addWidget(QtWidgets.QLabel("<b>Órbita</b>"))
            _oh.addWidget(QtWidgets.QLabel(
                "<i style='color:#8aa0b6'>vista desde el motor · sondas a su ángulo real · ○ = keyphasor · "
                "doble clic = una sola</i>"))
            _oh.addStretch(1)
            _oh.addWidget(QtWidgets.QLabel("Filtro:"))
            cb_ofilt = QtWidgets.QComboBox()
            cb_ofilt.addItems(["Direct (promediada)", "1X", "2X", "Sin filtro"])
            cb_ofilt.setToolTip("Direct promediada = una vuelta promedio sincronizada al keyphasor\n"
                                "(quita el ruido y lo no síncrono) · 1X / 2X = solo ese orden (elipse)")
            _oh.addWidget(cb_ofilt)
            _oh.addWidget(QtWidgets.QLabel("  Vueltas:"))
            cb_orevs = QtWidgets.QComboBox(); cb_orevs.addItems(["1", "4", "8"]); cb_orevs.setCurrentText("4")
            _oh.addWidget(cb_orevs)
            orb_l.addLayout(_oh)
            gl_orb = pg.GraphicsLayoutWidget(); orb_l.addWidget(gl_orb, 1)
            gl_orb.ci.setContentsMargins(2, 2, 2, 2); gl_orb.ci.setSpacing(6)
            ncol = 2 if len(orb_pairs) > 1 else 1
            _ring_pen = pg.mkPen("#24405c", width=1)
            for k, (brg, (yi, yc), (xi, xc)) in enumerate(orb_pairs):
                p = gl_orb.addPlot(row=k // ncol, col=k % ncol)
                p.setAspectLocked(True); p.showGrid(x=False, y=False)
                p.hideAxis("left"); p.hideAxis("bottom"); p.setMenuEnabled(False)
                p.setMouseEnabled(x=False, y=False)
                aY = _mo.radians(_probe_angle(yc.name)); aX = _mo.radians(_probe_angle(xc.name))
                it = dict(
                    p=p, yi=yi, xi=xi, yc=yc, xc=xc, brg=brg, aY=aY, aX=aX,
                    rings=[p.plot(pen=_ring_pen) for _ in range(4)],
                    ax_y=p.plot(pen=pg.mkPen("#3b5878", width=1, style=QtCore.Qt.DashLine)),
                    ax_x=p.plot(pen=pg.mkPen("#3b5878", width=1, style=QtCore.Qt.DashLine)),
                    ax_v=p.plot(pen=pg.mkPen("#2b4866", width=1)),
                    lbl_y=pg.TextItem(f"{_dn(yc.name)} 45°L", color="#9db6cd", anchor=(0.5, 1.0)),
                    lbl_x=pg.TextItem(f"{_dn(xc.name)} 45°R", color="#9db6cd", anchor=(0.5, 1.0)),
                    lbl_tdc=pg.TextItem("0° TDC", color="#5f77a3", anchor=(0.5, 1.0)),
                    lbl_scale=pg.TextItem("", color="#7d97b3", anchor=(0, 0)),
                    rot=p.plot(pen=pg.mkPen("#7d97b3", width=1.6)),
                    rot_head=p.plot(pen=None, symbol="t", symbolSize=10, symbolBrush="#7d97b3",
                                    symbolPen=None),
                    lbl_rot=pg.TextItem("", color="#7d97b3", anchor=(0, 0.5)),
                    ghosts=[p.plot(pen=pg.mkPen(52, 198, 232, 60, width=1)) for _ in range(8)],
                    curve=p.plot(pen=pg.mkPen(CORN, width=2.2)),
                    smax=p.plot(pen=pg.mkPen(REDL, width=1.1, style=QtCore.Qt.DashLine)),
                    smax_txt=pg.TextItem("", color=REDL, anchor=(0, 1)),
                    kph=p.plot(pen=None, symbol="o", symbolBrush=None, symbolSize=9,
                               symbolPen=pg.mkPen("#f8fafc", width=1.2)),
                    kph1=p.plot(pen=None, symbol="o", symbolBrush=None, symbolSize=14,
                                symbolPen=pg.mkPen("#f8fafc", width=2.4)),
                    pill=pg.TextItem(f"Cojinete {brg}", color="w", anchor=(0, 0), fill=pg.mkBrush(NAVY)),
                    info=pg.TextItem("", color="#cfe0f2", anchor=(1, 0)))
                for _k in ("lbl_y", "lbl_x", "lbl_tdc", "lbl_scale", "lbl_rot", "smax_txt", "pill", "info"):
                    p.addItem(it[_k])
                orb_items.append(it)
            an_tabs.addTab(orb_w, "Orbit")

            def _apply_orb_focus():
                fk = orb_focus["k"]
                for idx, it in enumerate(orb_items):
                    it["p"].setVisible(fk is None or idx == fk)

            def _orb_dblclick(ev):
                try:
                    if not ev.double():
                        return
                    pos = ev.scenePos()
                    for idx, it in enumerate(orb_items):
                        if it["p"].isVisible() and it["p"].vb.sceneBoundingRect().contains(pos):
                            orb_focus["k"] = None if orb_focus["k"] == idx else idx
                            _apply_orb_focus(); return
                    orb_focus["k"] = None; _apply_orb_focus()
                except Exception:  # noqa: BLE001
                    pass
            gl_orb.scene().sigMouseClicked.connect(_orb_dblclick)

        def _grid_focus(cells, focus, gl):
            """Doble clic para enfocar una celda / volver a la grilla (patrón común)."""
            def _apply():
                fk = focus["k"]
                for k, cl in enumerate(cells):
                    cl["p"].setVisible(fk is None or k == fk)

            def _dbl(ev):
                try:
                    if not ev.double():
                        return
                    pos = ev.scenePos()
                    for k, cl in enumerate(cells):
                        if cl["p"].isVisible() and cl["p"].vb.sceneBoundingRect().contains(pos):
                            focus["k"] = None if focus["k"] == k else k
                            _apply(); return
                    focus["k"] = None; _apply()
                except Exception:  # noqa: BLE001
                    pass
            gl.scene().sigMouseClicked.connect(_dbl)
            return _apply

        # --- Bode (grilla por canal: amplitud 1X vs rpm; doble clic = uno + cursor) ---
        bode_w = QtWidgets.QWidget(); bode_l = QtWidgets.QVBoxLayout(bode_w)
        bode_l.addWidget(QtWidgets.QLabel(
            "<b>Bode</b> <i style='color:#8aa0b6'>— 1X amplitude vs rpm per channel (fills during run-up) · "
            "double-click = view one · move the mouse = amplitude/phase/rpm</i>"))
        gl_bode = pg.GraphicsLayoutWidget(); bode_l.addWidget(gl_bode, 1)
        lbl_bode_hint = QtWidgets.QLabel("◷ Sin datos de velocidad — hacé un ARRANQUE (run-up) "
                                         "desde baja rpm para llenar el Bode (es un formato de transitorio).")
        lbl_bode_hint.setAlignment(QtCore.Qt.AlignCenter)
        lbl_bode_hint.setStyleSheet("color:#b45309;font-weight:700;padding:6px;")
        bode_l.addWidget(lbl_bode_hint)
        lbl_bode_comp = QtWidgets.QLabel("● COMPENSADO (runout restado)")
        lbl_bode_comp.setAlignment(QtCore.Qt.AlignCenter)
        lbl_bode_comp.setStyleSheet("color:#34d399;font-weight:800;padding:2px;")
        lbl_bode_comp.setVisible(False); bode_l.addWidget(lbl_bode_comp)
        gl_bode.ci.setContentsMargins(2, 2, 2, 2); gl_bode.ci.setSpacing(2)
        bode_cells = []; bode_focus = {"k": None}; _ncb = 2 if len(vib) > 1 else 1
        for k, (i, c) in enumerate(vib):
            rr_, cc_ = k // _ncb, k % _ncb
            col = SENSOR_COLORS.get(_ckind(c), CORN)
            # FASE arriba (System1/web: fase-lag CRECE hacia arriba = eje invertido)
            php = gl_bode.addPlot(row=2 * rr_, col=cc_)
            php.showGrid(x=True, y=True, alpha=0.12); php.setLabel("left", "Phase °")
            php.getAxis("bottom").setStyle(showValues=False)
            php.invertY(True)                     # fase-lag hacia arriba; rango auto (unwrap)
            php.setMaximumHeight(170)
            pill = pg.TextItem(c.name, color="w", anchor=(0, 0), fill=pg.mkBrush(col)); php.addItem(pill)
            curp = pg.InfiniteLine(angle=90, pen=pg.mkPen("#9db6cd", width=1)); php.addItem(curp); curp.hide()
            # AMPLITUD abajo — eje X compartido con la fase de arriba
            p = gl_bode.addPlot(row=2 * rr_ + 1, col=cc_)
            p.showGrid(x=True, y=True, alpha=0.12); p.setLabel("left", f"1X {c.units}"); p.setLabel("bottom", "RPM")
            p.setXLink(php)
            cur = pg.InfiniteLine(angle=90, pen=pg.mkPen("#9db6cd", width=1)); p.addItem(cur); cur.hide()
            txt = pg.TextItem("", color="#1e3a8a", anchor=(0, 1),
                              fill=pg.mkBrush(255, 255, 255, 220)); p.addItem(txt)
            hov_dot = pg.ScatterPlotItem(size=11, brush=pg.mkBrush("#2563eb"), pen=pg.mkPen("w", width=1.5))
            p.addItem(hov_dot); hov_dot.hide()
            hov_dotp = pg.ScatterPlotItem(size=11, brush=pg.mkBrush("#2563eb"), pen=pg.mkPen("w", width=1.5))
            php.addItem(hov_dotp); hov_dotp.hide()
            bode_cells.append(dict(
                p=p, php=php, name=c.name, unit=c.units, cur=cur, curp=curp, txt=txt, data={},
                amp=p.plot(pen=pg.mkPen(col, width=1.8)),      # línea limpia, sin puntos
                pha=php.plot(pen=pg.mkPen(col, width=1.8)),     # fase unwrap = línea continua
                hov_dot=hov_dot, hov_dotp=hov_dotp, pill=pill))
        an_tabs.addTab(bode_w, "Bode")

        def _bode_apply():
            fk = bode_focus["k"]
            for _k, _cl in enumerate(bode_cells):
                _vis = (fk is None or _k == fk)
                _cl["p"].setVisible(_vis); _cl["php"].setVisible(_vis)

        def _bode_dbl(ev):
            try:
                if not ev.double():
                    return
                pos = ev.scenePos()
                for _k, _cl in enumerate(bode_cells):
                    if _cl["p"].isVisible() and _cl["p"].vb.sceneBoundingRect().contains(pos):
                        bode_focus["k"] = None if bode_focus["k"] == _k else _k
                        _bode_apply(); return
                bode_focus["k"] = None; _bode_apply()
            except Exception:  # noqa: BLE001
                pass
        gl_bode.scene().sigMouseClicked.connect(_bode_dbl)

        def _bode_mouse(pos):
            try:
                fk = bode_focus["k"]
                if fk is None:
                    return
                cl = bode_cells[fk]; rr = cl["data"].get("rr")
                _in = (cl["p"].vb.sceneBoundingRect().contains(pos)
                       or cl["php"].vb.sceneBoundingRect().contains(pos))
                if rr is None or not len(rr) or not _in:
                    cl["cur"].hide(); cl["curp"].hide(); cl["txt"].setText("")
                    cl["hov_dot"].hide(); cl["hov_dotp"].hide(); return
                _vb = cl["p"].vb if cl["p"].vb.sceneBoundingRect().contains(pos) else cl["php"].vb
                vx = float(_vb.mapSceneToView(pos).x())
                j = int(np.abs(rr - vx).argmin())
                _am = float(cl['data']['am'][j]); _rp = float(rr[j])
                cl["cur"].setPos(_rp); cl["cur"].show()
                cl["curp"].setPos(_rp); cl["curp"].show()
                cl["hov_dot"].setData([_rp], [_am]); cl["hov_dot"].show()      # dot azul (igual al polar)
                _phu = cl['data'].get('phu')
                if _phu is not None and j < len(_phu):
                    cl["hov_dotp"].setData([_rp], [float(_phu[j])]); cl["hov_dotp"].show()
                cl["txt"].setText(f"{_am:.2f} {cl['unit']} @ "
                                  f"{cl['data']['ph'][j] % 360:.0f}° @ {_rp:.0f} rpm")
                cl["txt"].setPos(_rp, _am)
            except Exception:  # noqa: BLE001
                pass
        gl_bode.scene().sigMouseMoved.connect(_bode_mouse)

        # --- Polar (0° = ángulo de la sonda · fase contra el giro; grilla + doble clic) ---
        pol_w = QtWidgets.QWidget(); pol_l = QtWidgets.QVBoxLayout(pol_w)
        ptop = QtWidgets.QHBoxLayout()
        ptop.addWidget(QtWidgets.QLabel("<b>Polar</b>"))
        # El sentido de giro NO se cambia acá: viene de la config de la máquina (cb_rot).
        lbl_pol_rot = QtWidgets.QLabel("Rotation: —")
        lbl_pol_rot.setStyleSheet("color:#34d399; font-weight:700;")
        ptop.addWidget(lbl_pol_rot)
        ptop.addWidget(QtWidgets.QLabel(
            "<i style='color:#8aa0b6'>0° = probe angle · phase AGAINST rotation · "
            "sentido de giro = config de la máquina · double-click = full polar</i>"))
        ptop.addStretch(1); pol_l.addLayout(ptop)
        gl_pol = pg.GraphicsLayoutWidget(); pol_l.addWidget(gl_pol, 1)
        lbl_pol_hint = QtWidgets.QLabel("◷ Sin datos de velocidad — hacé un ARRANQUE (run-up) "
                                        "desde baja rpm para llenar el Polar (necesita ≥3 velocidades).")
        lbl_pol_hint.setAlignment(QtCore.Qt.AlignCenter)
        lbl_pol_hint.setStyleSheet("color:#b45309;font-weight:700;padding:6px;")
        pol_l.addWidget(lbl_pol_hint)
        lbl_pol_comp = QtWidgets.QLabel("● COMPENSADO (runout restado)")
        lbl_pol_comp.setAlignment(QtCore.Qt.AlignCenter)
        lbl_pol_comp.setStyleSheet("color:#34d399;font-weight:800;padding:2px;")
        lbl_pol_comp.setVisible(False); pol_l.addWidget(lbl_pol_comp)
        gl_pol.ci.setContentsMargins(2, 2, 2, 2); gl_pol.ci.setSpacing(2)
        pol_cells = []; pol_focus = {"k": None}
        _ncp = 4 if len(vib) >= 5 else (2 if len(vib) > 1 else 1)   # cuadrados: más columnas = más grandes
        _pth = np.linspace(0, 2 * np.pi, 120)
        for k, (i, c) in enumerate(vib):
            p = gl_pol.addPlot(row=k // _ncp, col=k % _ncp)
            p.setAspectLocked(True); p.hideAxis("left"); p.hideAxis("bottom"); p.setMenuEnabled(False)
            for _r in (0.25, 0.5, 0.75, 1.0):                       # anillos de amplitud
                p.plot(_r * np.sin(_pth), _r * np.cos(_pth),
                       pen=pg.mkPen("#d6deea", width=1, style=QtCore.Qt.DashLine))
            pa = _probe_angle(c.name)                               # 0° del polar = ángulo de la sonda
            deg_items = []
            for d in range(0, 360, 30):                             # radios a ángulos FÍSICOS
                a = _mo.radians(pa + d)
                p.plot([0, _mo.sin(a)], [0, _mo.cos(a)], pen=pg.mkPen("#eef2f8", width=1))
                t = pg.TextItem("", color=MUTE, anchor=(0.5, 0.5))
                t.setPos(1.13 * _mo.sin(a), 1.13 * _mo.cos(a)); p.addItem(t)
                deg_items.append((t, d))
            p.setXRange(-1.35, 1.35); p.setYRange(-1.35, 1.35)
            col = SENSOR_COLORS.get(_ckind(c), CORN)
            pill = pg.TextItem(c.name, color="w", anchor=(0, 0), fill=pg.mkBrush(col))
            p.addItem(pill); pill.setPos(-1.3, 1.3)
            curve = p.plot(pen=pg.mkPen(col, width=1.6))
            pts = p.plot(pen=None, symbol="o", symbolSize=4, symbolBrush=KPH, symbolPen=None)
            ncrit = pg.ScatterPlotItem(size=16, symbol="star", brush=pg.mkBrush(REDL), pen=pg.mkPen("w", width=1))
            op = pg.ScatterPlotItem(size=12, brush=pg.mkBrush("#16a34a"), pen=pg.mkPen("w", width=1))
            p.addItem(ncrit); p.addItem(op)
            ncrit_txt = pg.TextItem("", color=REDL, anchor=(0, 0.5)); p.addItem(ncrit_txt)
            box = pg.TextItem("", color=NAVY, anchor=(0, 1)); p.addItem(box); box.setPos(-1.3, -1.1)
            rpm_lbls = [pg.TextItem("", color="#8aa0b6", anchor=(0.5, 0.5)) for _ in range(8)]
            for t in rpm_lbls:
                p.addItem(t)
            arc = p.plot(pen=pg.mkPen("#5b6b86", width=2.0))     # arco de giro (visible pero prolijo)
            arw = pg.ArrowItem(angle=0, tipAngle=30, headLen=10, brush="#5b6b86", pen=None); p.addItem(arw)
            hov_dot = pg.ScatterPlotItem(size=11, brush=pg.mkBrush("#2563eb"), pen=pg.mkPen("w", width=1.5))
            p.addItem(hov_dot); hov_dot.hide()
            hov_txt = pg.TextItem("", color="#1e3a8a", anchor=(0, 1),
                                  fill=pg.mkBrush(255, 255, 255, 220)); p.addItem(hov_txt)
            pol_cells.append(dict(p=p, name=c.name, unit=c.units, pill=pill, curve=curve, pts=pts,
                                  ncrit=ncrit, op=op, ncrit_txt=ncrit_txt, box=box, rpm_lbls=rpm_lbls,
                                  pa=pa, deg_items=deg_items, arc=arc, arw=arw,
                                  hov_dot=hov_dot, hov_txt=hov_txt, pdata=None))
        an_tabs.addTab(pol_w, "Polar")
        _grid_focus(pol_cells, pol_focus, gl_pol)

        def _polar_mouse(pos):
            """Hover numérico (como el Bode): en modo foco, el punto más cercano del cursor
            muestra amp / fase / rpm. Sin foco (grilla) no hace nada."""
            try:
                fk = pol_focus["k"]
                if fk is None:
                    return
                cl = pol_cells[fk]; d = cl.get("pdata")
                if not d or not cl["p"].vb.sceneBoundingRect().contains(pos):
                    cl["hov_dot"].hide(); cl["hov_txt"].setText(""); return
                mp = cl["p"].vb.mapSceneToView(pos)
                mx, my = float(mp.x()), float(mp.y())
                j = int(np.argmin((d["x"] - mx) ** 2 + (d["y"] - my) ** 2))
                cl["hov_dot"].setData([d["x"][j]], [d["y"][j]]); cl["hov_dot"].show()
                cl["hov_txt"].setText(f"{d['amp'][j]:.2f} {cl['unit']} @ "
                                      f"{d['ph'][j] % 360:.0f}° @ {d['rpm'][j]:.0f} rpm")
                cl["hov_txt"].setPos(float(d["x"][j]), float(d["y"][j]))
            except Exception:  # noqa: BLE001
                pass
        gl_pol.scene().sigMouseMoved.connect(_polar_mouse)

        def _polar_relabel():
            cw = (cb_rot.currentText() == "CW")      # sentido = config de la máquina
            lbl_pol_rot.setText(f"Rotation: {'CW' if cw else 'CCW'}")
            R = 1.18
            # arco de giro cerca del tope: CW = horario, CCW = antihorario
            degs = np.linspace(-32, 32, 16) if cw else np.linspace(32, -32, 16)
            xs = R * np.sin(np.radians(degs)); ys = R * np.cos(np.radians(degs))
            for cl in pol_cells:
                for t, d in cl["deg_items"]:
                    t.setText(f"{(360 - d) % 360 if cw else d}°")
                cl["arc"].setData(xs, ys)
                cl["arw"].setPos(float(xs[-1]), float(ys[-1]))
                dx = xs[-1] - xs[-2]; dy = ys[-1] - ys[-2]
                cl["arw"].setStyle(angle=_mo.degrees(_mo.atan2(dy, -dx)))   # punta en el sentido de avance
        _polar_relabel()
        cb_rot.currentTextChanged.connect(lambda *_: _polar_relabel())   # cambia con la config

        # --- Cascada (grilla por canal: espectros apilados; doble clic = uno solo) ---
        casc_w = QtWidgets.QWidget(); casc_l = QtWidgets.QVBoxLayout(casc_w)
        casc_l.addWidget(QtWidgets.QLabel(
            "<b>Cascade</b> <i style='color:#8aa0b6'>— spectra stacked by rpm per channel (run-up) · "
            "double-click = view one</i>"))
        gl_casc = pg.GraphicsLayoutWidget(); casc_l.addWidget(gl_casc, 1)
        gl_casc.ci.setContentsMargins(2, 2, 2, 2); gl_casc.ci.setSpacing(2)
        casc_cells = []; casc_focus = {"k": None}; _NCC = 26
        for k, (i, c) in enumerate(vib):
            p = gl_casc.addPlot(row=k // _ncb, col=k % _ncb)
            p.showGrid(x=True, y=True, alpha=0.15); p.setLabel("bottom", "Frequency (Hz)"); p.setLabel("left", "RPM")
            col = SENSOR_COLORS.get(_ckind(c), CORN)
            pill = pg.TextItem(c.name, color="w", anchor=(0, 0), fill=pg.mkBrush(col)); p.addItem(pill)
            casc_cells.append(dict(p=p, name=c.name, pill=pill,
                                   curves=[p.plot(pen=pg.mkPen(col, width=0.8)) for _ in range(_NCC)]))
        an_tabs.addTab(casc_w, "Cascade")
        _grid_focus(casc_cells, casc_focus, gl_casc)

        # --- Shaft Centerline (posición del muñón en el cojinete vs rpm) — estilo web ---
        scl_items = []
        scl_track = {}          # brg -> {rpm_bucket: (x, y)}
        scl_rest = {}           # brg -> (restX_mil, restY_mil, rpm_reposo) — referencia slow-roll
        try:
            _scl_cmap = pg.colormap.get("turbo")
        except Exception:  # noqa: BLE001
            _scl_cmap = None
        if orb_ok:
            scl_w = QtWidgets.QWidget(); scl_l = QtWidgets.QVBoxLayout(scl_w)
            scl_l.addWidget(QtWidgets.QLabel(
                "<b>Shaft Centerline</b> <i style='color:#8aa0b6'>— journal position within the bearing "
                "clearance as speed changes. Track colored by rpm · REST = at rest (bottom) · "
                "large dot = current.</i>"))
            gl_scl = pg.GraphicsLayoutWidget(); scl_l.addWidget(gl_scl, 1)
            lbl_scl_hint = QtWidgets.QLabel("◷ Sin recorrido de velocidad — el Shaft Centerline se "
                                            "dibuja al VARIAR la rpm (arranque/parada). Hacé un run-up.")
            lbl_scl_hint.setAlignment(QtCore.Qt.AlignCenter)
            lbl_scl_hint.setStyleSheet("color:#b45309;font-weight:700;padding:6px;")
            scl_l.addWidget(lbl_scl_hint)
            gl_scl.ci.setContentsMargins(2, 2, 2, 2); gl_scl.ci.setSpacing(2)
            ncol = 2 if len(orb_pairs) > 1 else 1
            _th = np.linspace(0, 2 * np.pi, 160); Cclr = 8.0     # juego dibujado (mil)
            for k, (brg, (yi, yc), (xi, xc)) in enumerate(orb_pairs):
                p = gl_scl.addPlot(row=k // ncol, col=k % ncol)
                p.setAspectLocked(True); p.showGrid(x=True, y=True, alpha=0.06)
                p.hideAxis("left"); p.hideAxis("bottom"); p.setMenuEnabled(False)
                p.plot(Cclr * np.sin(_th), Cclr * np.cos(_th),
                       pen=pg.mkPen("#94a3b8", width=1.5, style=QtCore.Qt.DashLine))     # juego
                p.addLine(x=0, pen=pg.mkPen("#eef2f8")); p.addLine(y=0, pen=pg.mkPen("#eef2f8"))
                p.addItem(pg.ScatterPlotItem([0], [0], symbol="+", size=14, pen=pg.mkPen(NAVY, width=2)))  # centro
                rest = pg.TextItem("REST", color=REDL, anchor=(0.5, 0)); rest.setPos(0, -Cclr * 0.99)
                p.addItem(rest)
                cur = pg.ScatterPlotItem(size=9, brush=pg.mkBrush(REDL), pen=pg.mkPen("w", width=1.2)); p.addItem(cur)
                hov_dot = pg.ScatterPlotItem(size=11, brush=pg.mkBrush("#2563eb"), pen=pg.mkPen("w", width=1.5))
                p.addItem(hov_dot); hov_dot.hide()
                hov_txt = pg.TextItem("", color="#1e3a8a", anchor=(0, 1),
                                      fill=pg.mkBrush(255, 255, 255, 220)); p.addItem(hov_txt)
                pill = pg.TextItem(f"Bearing {brg}", color="w", anchor=(0, 0), fill=pg.mkBrush(NAVY))
                p.addItem(pill); pill.setPos(-Cclr * 1.04, Cclr * 1.06)
                p.setXRange(-Cclr * 1.12, Cclr * 1.12); p.setYRange(-Cclr * 1.12, Cclr * 1.12)
                scl_items.append(dict(
                    p=p, yi=yi, xi=xi, yc=yc, xc=xc, brg=brg, clr=Cclr,
                    aY=_mo.radians(_probe_angle(yc.name)), aX=_mo.radians(_probe_angle(xc.name)),
                    segs=[], cur=cur, hov_dot=hov_dot, hov_txt=hov_txt, pdata=None))
                scl_track[brg] = {}
            an_tabs.addTab(scl_w, "Shaft Centerline")

            def _scl_mouse(pos):
                """Hover: muestra rpm + posición del muñón (mil) del punto más cercano."""
                try:
                    for it in scl_items:
                        if not it["p"].vb.sceneBoundingRect().contains(pos):
                            it["hov_dot"].hide(); it["hov_txt"].setText(""); continue
                        d = it.get("pdata")
                        if not d:
                            continue
                        mp = it["p"].vb.mapSceneToView(pos)
                        xs, ys, rk = d["x"], d["y"], d["rpm"]
                        j = int(np.argmin((xs - float(mp.x())) ** 2 + (ys - float(mp.y())) ** 2))
                        it["hov_dot"].setData([xs[j]], [ys[j]]); it["hov_dot"].show()
                        it["hov_txt"].setText(f"{rk[j]:.0f} rpm · {np.hypot(xs[j], ys[j]):.2f} mil")
                        it["hov_txt"].setPos(float(xs[j]), float(ys[j]))
                except Exception:  # noqa: BLE001
                    pass
            gl_scl.scene().sigMouseMoved.connect(_scl_mouse)

        # --- Diagnostics (whirl/whip + criticals) ---
        diag_w = QtWidgets.QWidget(); diag_l = QtWidgets.QVBoxLayout(diag_w)
        drow = QtWidgets.QHBoxLayout()
        btn_diag = QtWidgets.QPushButton("Generate preliminary report")
        btn_diag_pdf = QtWidgets.QPushButton("Save PDF…")
        btn_diag_save = QtWidgets.QPushButton("Save HTML…")
        btn_diag_cloud = QtWidgets.QPushButton("Upload report to cloud")
        _greenbtn = ("QPushButton{background:#10b981;color:white;border:none;font-weight:700;"
                     "padding:7px 15px;border-radius:7px;} QPushButton:hover{background:#0e9f6e;}")
        btn_diag_pdf.setStyleSheet(_greenbtn)
        drow.addWidget(btn_diag); drow.addWidget(btn_diag_pdf)
        drow.addWidget(btn_diag_save); drow.addWidget(btn_diag_cloud)
        drow.addSpacing(16)
        drow.addWidget(QtWidgets.QLabel("Report language:"))
        cb_lang = QtWidgets.QComboBox(); cb_lang.addItems(["English", "Español"]); drow.addWidget(cb_lang)
        drow.addStretch(1)
        diag_l.addLayout(drow)
        diag_txt = QtWidgets.QTextEdit(); diag_txt.setReadOnly(True)
        diag_l.addWidget(diag_txt, 1)
        diag_state = {"html": ""}

        # --- Envolver an_tabs con rail lateral y agregarlo como UN tab "Análisis"
        #     (mismo esquema de barra lateral que Live/Config). ---
        an_tabs.addTab(diag_w, "Diagnostics")      # Diagnóstico va DENTRO de Análisis
        an_tabs.tabBar().hide()
        an_rail = QtWidgets.QListWidget(); an_rail.setObjectName("cfgRail")
        an_rail.setFixedWidth(182); an_rail.setFocusPolicy(QtCore.Qt.NoFocus)
        an_rail.setStyleSheet(
            "QListWidget#cfgRail{background:#0e1823;border:1px solid %s;border-radius:10px;"
            "padding:6px;outline:0;}"
            "QListWidget#cfgRail::item{padding:12px 13px;border-radius:8px;color:%s;"
            "font-weight:600;font-size:13px;margin:2px 1px;}"
            "QListWidget#cfgRail::item:selected{background:%s;color:%s;"
            "border-left:3px solid %s;padding-left:10px;}" % (LINE, MUTE, PANEL2, INK, CORN))
        _AN_LABELS = {"Monitoring": "Monitoreo", "Tabular": "Tabular", "Trends": "Tendencias",
                      "Waveform": "Forma de onda", "Spectrum": "Espectro", "FullSpectrum": "Full Spectrum",
                      "Orbit": "Órbita", "Deflection": "Deflexión del eje",
                      "Shaft Centerline": "Shaft Centerline", "Bode": "Bode", "Polar": "Polar",
                      "Waterfall": "Waterfall", "Cascade": "Cascada", "Diagnostics": "Diagnóstico"}
        # Orden del rail = MISMO que el rail de Live (estable → transientes → diagnóstico).
        # "Tabular" ya no va: duplicaba la tabla de Monitoreo (que es la completa).
        _AN_ORDER = ["Monitoring", "Trends", "Waveform", "Spectrum", "FullSpectrum",
                     "Orbit", "Deflection", "Shaft Centerline", "Bode", "Polar", "Waterfall",
                     "Cascade", "Diagnostics"]
        _an_idx = []            # fila del rail -> índice en an_tabs (en el orden de Live)
        for _tt in _AN_ORDER:
            for _j in range(an_tabs.count()):
                if an_tabs.tabText(_j) == _tt:
                    _an_idx.append(_j); an_rail.addItem(_AN_LABELS.get(_tt, _tt)); break

        def _an_row_to_tab(_r):
            if 0 <= _r < len(_an_idx):
                an_tabs.setCurrentIndex(_an_idx[_r])

        def _an_tab_to_row(_i):
            if _i in _an_idx:
                an_rail.blockSignals(True); an_rail.setCurrentRow(_an_idx.index(_i)); an_rail.blockSignals(False)
        an_rail.currentRowChanged.connect(_an_row_to_tab)
        an_tabs.currentChanged.connect(_an_tab_to_row)
        an_rail.setCurrentRow(0)
        if _an_idx:
            an_tabs.setCurrentIndex(_an_idx[0])
        an_outer = QtWidgets.QWidget(); _anl = QtWidgets.QHBoxLayout(an_outer)
        _anl.setContentsMargins(0, 0, 0, 0); _anl.setSpacing(12)
        _anl.addWidget(an_rail); _anl.addWidget(an_tabs, 1)
        tabs.addTab(an_outer, "Análisis")

        lbl_rpm = QtWidgets.QLabel("RPM: —"); lbl_state = QtWidgets.QLabel("stopped")
        lbl_rec = QtWidgets.QLabel("")
        win.statusBar().addWidget(lbl_state)
        win.statusBar().addPermanentWidget(lbl_rec)
        win.statusBar().addPermanentWidget(lbl_rpm)

        # ---------------- Lógica ----------------
        from core.remote_monitoring.keyphasor import one_x_vector

        def _ro_for(name):
            """Vector de runout slow-roll de un canal si la compensación está activa."""
            return (rec_state.get("runout") or {}).get(name) if act_runout.isChecked() else None

        def _rec_folder():
            """Carpeta local de las grabaciones de ESTA máquina = su TAG (o el nombre de
            máquina si no hay tag). Slug seguro para el filesystem. La nube sigue usando
            el instance_id REAL (guardado en el manifest), no esta carpeta."""
            from core.remote_monitoring.sim_machine import _slug
            try:
                t = (ed_tag.text() or "").strip()
            except Exception:  # noqa: BLE001
                t = ""
            return _slug(t or args.machine) or args.machine

        def _band_for(c):
            """Banda de medición del Direct (f_min, f_max): prioridad = banda explícita del
            canal → banda por tipo editable en Config (meas_band) → default de norma."""
            from core.remote_monitoring.sim_machine import default_band
            fmn = float(getattr(c, "f_min", 0.0) or 0.0)
            fmx = float(getattr(c, "f_max", 0.0) or 0.0)
            if fmn == 0.0 and fmx == 0.0:
                w = meas_band.get(_ckind(c))
                if w is not None:
                    fmn, fmx = float(w[0].value()), float(w[1].value())
                else:
                    fmn, fmx = default_band(_ckind(c))
            return (fmn, fmx)

        def _capture_slowroll():
            """Captura el vector 1X/2X de RUNOUT a la velocidad actual (slow-roll) → ref
            para compensación (API 670). Debe hacerse con el rotor girando LENTO."""
            from core.remote_monitoring.keyphasor import one_x_sync
            snap = agent.snapshot(2.0)
            if snap.shape[1] < 16:
                return
            fs = agent.sample_rate_hz
            rpm = agent.estimate_rpm(snap)
            if not rpm:
                QtWidgets.QMessageBox.warning(win, "Slow-roll",
                    "Rotor detenido (sin rpm). Girá LENTO y reintentá.")
                return
            if kph_glob is None:
                QtWidgets.QMessageBox.warning(win, "Slow-roll",
                    "Sin canal keyphasor no hay referencia de fase para el runout.")
                return
            if rpm > 800 and QtWidgets.QMessageBox.question(
                    win, "Slow-roll alto",
                    f"La velocidad es {rpm:.0f} rpm. El slow-roll debe tomarse LENTO "
                    "(bien por debajo de la 1ª crítica) o capturará respuesta dinámica, "
                    "no solo runout.\n\n¿Capturar igual?") != QtWidgets.QMessageBox.Yes:
                return
            kp = snap[kph_glob]
            ro = {}
            for _pi, _pc in vib:
                e0 = snap[_pi] * 1000.0 / (_pc.sensitivity_mv_per_eu or 1.0); e0 = e0 - e0.mean()
                v1 = one_x_sync(e0, kp, fs, order=1.0); v2 = one_x_sync(e0, kp, fs, order=2.0)
                ro[_pc.name] = {"1": (v1[0], v1[1]) if v1 else None,
                                "2": (v2[0], v2[1]) if v2 else None}
            rec_state["runout"] = ro; rec_state["runout_rpm"] = float(rpm)
            act_runout.setChecked(True)
            lbl_sr.setText(f"✓ runout {len(ro)} canales @ {rpm:.0f} rpm (en vivo)")
            lbl_sr.setStyleSheet("color:#34d399;font-weight:700;")
            QtWidgets.QMessageBox.information(win, "Slow-roll",
                f"Runout capturado @ {rpm:.0f} rpm ({len(ro)} canales).\n"
                "Compensación ACTIVADA (1X/2X en tabla, Bode y Polar).")
        act_slowroll.triggered.connect(_capture_slowroll)

        def _slowroll_from_data():
            """Slow-roll estilo ADRE 408: calcula el vector de runout 1X de cada canal de
            PROXIMIDAD desde los datos del arranque (tc), en la banda de GIRO LENTO (crítica/3
            si hay crítica; si no, el 15% inferior de las rpm capturadas). Lo muestra para
            ACEPTAR o EDITAR. No exige estar en slow-roll en vivo."""
            prox = [(pi, pc) for pi, pc in vib if _ckind(pc) == "prox"]
            if not prox:
                QtWidgets.QMessageBox.information(win, "Slow-roll auto",
                    "No hay canales de proximidad (el runout solo aplica a desplazamiento).")
                return
            rr0, _a0, _p0 = tc.bode(prox[0][1].name)
            rr0 = np.asarray(rr0, float)
            if rr0.size < 3:
                QtWidgets.QMessageBox.information(win, "Slow-roll auto",
                    "Pocos datos. Hacé un arranque (run-up) desde baja rpm y reintentá.")
                return
            try:
                crit = float(sp_c1.value()) if float(sp_c1.value()) > 0 else 0.0
            except Exception:  # noqa: BLE001  (sp_c1 es del form; si no existe, sin crítica)
                crit = 0.0
            rmin, rmax = float(np.min(rr0)), float(np.max(rr0))
            thr = (crit / 3.0) if crit > 0 else (rmin + 0.15 * (rmax - rmin))
            regla = "crítica/3" if crit > 0 else "15% inferior"
            ro = {}
            for _pi, _pc in prox:
                rr, am, ph = tc.bode(_pc.name)
                rr = np.asarray(rr, float); am = np.asarray(am, float); ph = np.asarray(ph, float)
                m = rr <= thr
                if int(m.sum()) < 2:                      # al menos los 3 puntos más bajos
                    idx = np.argsort(rr)[:3]; m = np.zeros(rr.size, bool); m[idx] = True
                c = np.mean(am[m] * np.exp(1j * np.radians(ph[m])))   # promedio COMPLEJO
                ro[_pc.name] = {"1": (float(np.abs(c)), float(np.degrees(np.angle(c)) % 360.0)),
                                "2": None}
            # Diálogo: mostrar el vector por canal, editable, aceptar o cancelar
            dlg = QtWidgets.QDialog(win); dlg.setWindowTitle("Slow-roll — vector de runout (editable)")
            lay = QtWidgets.QVBoxLayout(dlg)
            lay.addWidget(QtWidgets.QLabel(
                f"Banda de giro lento: rpm ≤ <b>{thr:.0f}</b> ({regla}). "
                "Vector 1X de runout por canal — aceptá o editá:"))
            grid = QtWidgets.QGridLayout(); lay.addLayout(grid)
            for _c, _h in enumerate(("Canal", "Amp 0-pk (mil)", "Fase lag (°)")):
                grid.addWidget(QtWidgets.QLabel(f"<b>{_h}</b>"), 0, _c)
            wdg = {}
            for _r, (_nm, _v) in enumerate(ro.items(), 1):
                _a, _p = _v["1"]
                grid.addWidget(QtWidgets.QLabel(_nm), _r, 0)
                sa = QtWidgets.QDoubleSpinBox(); sa.setRange(0, 100000); sa.setDecimals(3); sa.setValue(_a)
                sp = QtWidgets.QDoubleSpinBox(); sp.setRange(0, 360); sp.setDecimals(1); sp.setValue(_p)
                grid.addWidget(sa, _r, 1); grid.addWidget(sp, _r, 2); wdg[_nm] = (sa, sp)
            bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
            bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject); lay.addWidget(bb)
            if dlg.exec_() != QtWidgets.QDialog.Accepted:
                return
            for _nm, (sa, sp) in wdg.items():
                ro[_nm]["1"] = (float(sa.value()), float(sp.value()))
            rec_state["runout"] = ro; rec_state["runout_rpm"] = float(thr)
            act_runout.setChecked(True)
            lbl_sr.setText(f"✓ runout {len(ro)} canales @ ≤{thr:.0f} rpm (auto)")
            lbl_sr.setStyleSheet("color:#34d399;font-weight:700;")
            QtWidgets.QMessageBox.information(win, "Slow-roll auto",
                f"Runout aplicado ({len(ro)} canales de proximidad) @ giro lento ≤ {thr:.0f} rpm.\n"
                "Compensación ACTIVADA (Bode, Polar, tabla).")
        act_slowroll_auto.triggered.connect(_slowroll_from_data)
        btn_sr_auto.clicked.connect(_slowroll_from_data)
        btn_sr_live.clicked.connect(_capture_slowroll)
        # chk_runout ↔ act_runout (una sola verdad; _ro_for lee act_runout)
        chk_runout.toggled.connect(act_runout.setChecked)
        act_runout.toggled.connect(chk_runout.setChecked)

        def _publish_online(snap, fs, f1):
            """Fase 2: envía lecturas en vivo a Watermelon System (best-effort, nunca crashea)."""
            try:
                from core import live_readings as _lr
                from datetime import datetime as _DT, timezone as _TZ
                now = _DT.now(_TZ.utc)
                rds = []
                for _pi, _pc in vib:
                    _e0 = snap[_pi] * 1000.0 / (_pc.sensitivity_mv_per_eu or 1.0)
                    _e0 = _e0 - _e0.mean()
                    _kp0 = snap[kph_glob] if kph_glob is not None else None
                    _ov, _a1, _p1, _a2, _p2 = _amp3(_e0, fs, f1, _ckind(_pc), kph0=_kp0,
                                                    runout=_ro_for(_pc.name), band=_band_for(_pc))
                    _base = dict(instance_id=agent.instance_id, variable=_pc.name,
                                 sensor_label=_pc.name, unit=_pc.units, captured_at=now)
                    rds.append(_lr.LiveReading(metric="Direct", value=float(_ov), **_base))
                    if f1:
                        rds.append(_lr.LiveReading(metric="1X_Ampl", value=float(_a1), **_base))
                        rds.append(_lr.LiveReading(metric="1X_Phase", value=float(_p1), **_base))
                    if _ckind(_pc) == "prox":
                        rds.append(_lr.LiveReading(metric="Gap",
                                                   value=float(snap[_pi].mean()), **_base))
                n = _lr.ingest_batch(rds)
                sb_rec.setText(f"↑ Nube {n}" if n > 0 else "Nube ✕ sin conexión")
                sb_rec.setStyleSheet("color:%s;padding:2px 10px;font-family:'IBM Plex Mono',monospace;"
                                     "font-size:11px;font-weight:700;"
                                     % ("#8fc3ef" if n > 0 else "#ff8a8a"))
            except Exception:  # noqa: BLE001
                pass

        def update():
            # indicador en vivo de captura (se graba desde Iniciar) — así se ve que NO se pierde data
            _sess = rec_state.get("session")
            if _sess is not None and getattr(_sess, "open", False):
                lbl_rec.setText(f"● capturing · {_sess.status.duration_s:.0f}s · {_sess.status.size_mb:.1f} MB")
            # REVISIÓN de sesión guardada (replay): usa la ventana cargada en vez del vivo y
            # NO re-alimenta el transitorio (tc/SCL ya quedaron reprocesados al abrir).
            _rp = rec_state.get("replay")
            if _rp is not None:
                snap = _rp["snap"]; fs = float(_rp["fs"])
                if snap.shape[1] < 16:
                    return
                from core.remote_monitoring.keyphasor import detect_keyphasor as _dkRP
                rpm = (_dkRP(snap[kph_glob], fs).rpm if kph_glob is not None else None)
            else:
                snap = agent.snapshot(2.0)
                if snap.shape[1] < 16:
                    # Si el hilo de adquisición falló (task NI mal, canal/BNC inexistente,
                    # chasis ausente…), mostrarlo UNA vez en vez de quedar "todo en blanco".
                    _err = getattr(agent, "last_error", None)
                    if _err and not rec_state.get("err_shown"):
                        rec_state["err_shown"] = True
                        lbl_state.setText(f"⚠ Adquisición falló: {_err}")
                        QtWidgets.QMessageBox.critical(win, "Adquisición sin datos",
                            f"La adquisición no entregó datos:\n\n{_err}\n\n"
                            "Revisá: cDAQ/9229 conectado y encendido, canales/BNC correctos "
                            "(--chans/--kph-bnc), driver NI-DAQmx instalado, y que el módulo "
                            "no esté ocupado por otro programa (NI MAX, otra instancia).")
                    return
                fs = agent.sample_rate_hz
                rpm = agent.estimate_rpm(snap)
                # Fallback por pico de vibración SOLO si NO hay canal keyphasor. Con
                # keyphasor presente y sin pulsos = rotor DETENIDO → rpm None → fase en
                # blanco (antes el fallback inventaba una rpm del ruido y la fase bailaba
                # con la máquina apagada).
                if not rpm and kph_glob is None:
                    fr0, mag0 = _spectrum(snap[vib[0][0]], fs)
                    band = (fr0 > 3) & (fr0 < 300)
                    if band.any() and float(mag0[band].max()) > 1e-9:
                        rpm = float(fr0[band][np.argmax(mag0[band])] * 60.0)
            lbl_rpm.setText((f"RPM: {rpm:.0f}" + (" (revisión)" if _rp is not None else ""))
                            if rpm else ("RPM: — (revisión)" if _rp is not None else "RPM: —"))
            f1 = (rpm / 60.0) if rpm else None
            # --- Acumular Tendencias POR CANAL (Direct, 1X, fase, 2X, gap, rpm) ~cada 2 s,
            #     SIEMPRE (no solo con la vista abierta). Sin el arranque (pico falso). ---
            rec_state["tr_n"] = rec_state.get("tr_n", 0) + 1
            if rec_state["tr_n"] % 22 == 0 and _rp is None:
                import time as _time
                _pc = {}
                _kpt = snap[kph_glob] if kph_glob is not None else None
                for (_i2, _c2) in vib[:12]:
                    try:
                        _eu = snap[_i2] * 1000.0 / (_c2.sensitivity_mv_per_eu or 1.0)
                        _ov2, _a12, _p12, _a22, _p22 = _amp3(_eu - _eu.mean(), fs, f1, _ckind(_c2), kph0=_kpt,
                                                             runout=_ro_for(_c2.name), band=_band_for(_c2))
                        _pc[_c2.name] = {"direct": _ov2, "a1": _a12 if f1 else float("nan"),
                                         "p1": float(int(round(_p12)) % 360) if f1 else float("nan"),
                                         "a2": _a22 if f1 else float("nan"),
                                         "gap": float(snap[_i2].mean()), "rpm": float(rpm or 0.0)}
                    except Exception:  # noqa: BLE001
                        pass
                trend_tb.add(_time.time(), _pc)
            # Monitoreo en línea (Fase 2): publica lecturas ~cada 5 s, corra cual corra la pestaña
            if _rp is None and rec_state.get("online") and act_stop.isEnabled():
                rec_state["pub_n"] = rec_state.get("pub_n", 0) + 1
                if rec_state["pub_n"] % 55 == 1:      # ~5 s a 11 fps
                    _publish_online(snap, fs, f1)
            # Alimentar el capturador de transitorio para Bode/Polar/Cascada. Con el sim
            # ya a tiempo real, cada ~4 refrescos (~0.36 s) da muchos puntos en el arranque.
            rec_state["fn"] = rec_state.get("fn", 0) + 1
            if _rp is None and rpm and rec_state["fn"] % 4 == 0:
                try:
                    tc.feed(snap, rpm, fs, vib, kph_idx=kph_glob)
                except Exception:  # noqa: BLE001
                    pass
                # Shaft Centerline: acumular la posición del muñón por rpm SIEMPRE (no solo
                # con la pestaña abierta) para que la traza se arme durante el arranque.
                if scl_items:
                    bk = int(rpm // 100) * 100
                    for it in scl_items:
                        # gap absoluto por sonda (mil) — incluye el bias DC del muñón
                        mX = float((snap[it["xi"]] * 1000.0 / (it["xc"].sensitivity_mv_per_eu or 1.0)).mean())
                        mY = float((snap[it["yi"]] * 1000.0 / (it["yc"].sensitivity_mv_per_eu or 1.0)).mean())
                        brg = it["brg"]
                        # Referencia de REPOSO = la rpm MÁS BAJA vista (slow-roll). El shaft
                        # centerline plotea el CAMBIO de gap vs reposo (no el absoluto, que es
                        # ~-48 mil y cae fuera del claro). Reposo = fondo del círculo de juego.
                        r = scl_rest.get(brg)
                        if r is None or rpm < r[2]:
                            scl_rest[brg] = (mX, mY, rpm)
                            r = scl_rest[brg]
                        dX = mX - r[0]; dY = mY - r[1]
                        clr = it.get("clr", 8.0)
                        cx = dX * _mo.sin(it["aX"]) + dY * _mo.sin(it["aY"])
                        cy = dX * _mo.cos(it["aX"]) + dY * _mo.cos(it["aY"]) - clr * 0.9
                        scl_track[brg][bk] = (cx, cy)
            # Vista activa: si el tab principal es "Análisis", la vista real es la
            # sub-pestaña (Monitoring/Waveform/Orbit/...). Así los chequeos de abajo
            # (cur == "Monitoring", etc.) siguen igual sin re-cablear update().
            cur = tabs.tabText(tabs.currentIndex())
            if cur == "Análisis":
                cur = an_tabs.tabText(an_tabs.currentIndex())
            if cur == "Live" and live_skin is not None:
                # Piel HTML embebida: arma el payload desde los MISMOS datos reales
                # (ondas, overall, zona ISO, rpm) y lo empuja a la vista Monitoreo.
                try:
                    _kp0 = snap[kph_glob] if kph_glob is not None else None
                    _chs = []
                    _bagg = {}
                    for (i, c) in vib[:8]:            # hasta 8 lanes en el scope
                        eu = snap[i] * 1000.0 / (c.sensitivity_mv_per_eu or 1.0)
                        eu0 = eu - eu.mean()
                        ov, a1, p1, a2, p2 = _amp3(eu0, fs, f1, _ckind(c), kph0=_kp0,
                                                   runout=_ro_for(c.name), band=_band_for(c))
                        al, dg = _alarm_for(c)
                        if dg and ov >= dg:
                            sev, cls = 2, "vd"
                        elif al and ov >= al:
                            sev, cls = 1, "vc"
                        else:
                            sev, cls = 0, "va"
                        s = eu0
                        if s.size > 160:
                            s = s[np.linspace(0, s.size - 1, 160).astype(int)]
                        pk = float(np.max(np.abs(s))) or 1.0
                        _chs.append({"name": _dn(c.name), "sub": SENSOR_LABELS.get(_ckind(c), ""),
                                     "cls": cls, "val": f"{ov:.3g}", "unit": c.units,
                                     "samples": [round(float(v / pk), 3) for v in s],
                                     # tarjeta del punto (Live): valores + mini tendencia
                                     "bn": _bearing_no(c.name) or 0, "kind": _ckind(c),
                                     "direct": round(float(ov), 4),
                                     "a1": round(float(a1), 4) if f1 else None,
                                     "p1": int(round(float(p1))) % 360 if f1 else None,
                                     "a2": round(float(a2), 4) if f1 else None,
                                     "gap": round(float(snap[i].mean()), 3),
                                     "alarm": float(al or 0), "danger": float(dg or 0),
                                     "spark": [round(v, 4) for v in trend_tb.last(c.name, "direct", 180)
                                               if v == v]})
                        _bn = _bearing_no(c.name) or 1
                        g = _bagg.setdefault(_bn, {"sev": 0, "amp": -1.0, "unit": c.units})
                        g["sev"] = max(g["sev"], sev)
                        if a1 >= g["amp"]:
                            g["amp"] = a1
                            g["unit"] = c.units
                    _zmap = {0: ("A", "a"), 1: ("C", "c"), 2: ("D", "d")}
                    _brs = []
                    for _bn in sorted(_bagg):
                        g = _bagg[_bn]
                        z, zc = _zmap[g["sev"]]
                        _brs.append({"zone": z, "zcls": zc, "cls": "v" + zc,
                                     "name": f"Cojinete {_bn}", "sub": "",
                                     "val": f"{g['amp']:.3g}" if g["amp"] >= 0 else "—",
                                     "unit": g["unit"]})
                    live_skin.push({"rpm": rpm or 0, "channels": _chs, "bearings": _brs})
                except Exception:  # noqa: BLE001
                    pass
            if cur == "Monitoring":
                # global state (steady/run-up/coast-down) from rpm variation
                prev = rec_state.get("prev_rpm")
                if rpm and prev:
                    d = rpm - prev
                    estado_g = "Startup" if d > 15 else ("Coastdown" if d < -15 else "Steady")
                else:
                    estado_g = "—"
                rec_state["prev_rpm"] = rpm
                # tira de estado
                try:
                    block = agent.source.config.block_samples
                    total = int(getattr(agent, "blocks_read", 0)) * block
                except Exception:  # noqa: BLE001
                    total = snap.shape[1]
                try:
                    vect = len(tc.bode(vib[0][1].name)[0])
                except Exception:  # noqa: BLE001
                    vect = 0
                sv["rpm"].setText(f"{rpm:.0f}" if rpm else "—")
                sv["x1"].setText(f"{f1:.1f} Hz" if f1 else "—")
                sv["estado"].setText(estado_g)
                sv["estado"].setStyleSheet(
                    "border:none; font-size:18px; font-weight:800;"
                    " font-family:'IBM Plex Mono','IBM Plex Mono',monospace; color:"
                    + ("#16a34a" if estado_g == "Steady" else "#b45309"))
                sv["srate"].setText(f"{fs/1000:.1f} kS/s" if fs >= 1000 else f"{fs:.0f} S/s")
                sv["vent"].setText(f"{snap.shape[1] / fs:.1f} s")
                sv["samp"].setText(f"{total:,}")
                sv["vect"].setText(str(vect))
                sv["guard"].setText(str(int(rec_state.get("guard", 0))))
                sv["size"].setText(f"{len(agent.channels) * snap.shape[1] * 8 / 1e6:.2f} MB")
                if rec_state["fn"] % 32 == 0:
                    _refresh_disk()
                # tabular list
                _brg_live = {}
                for r, (i, c) in enumerate(vib):
                    eu = snap[i] * 1000.0 / (c.sensitivity_mv_per_eu or 1.0)
                    eu0 = eu - eu.mean()
                    gapv = float(snap[i].mean())            # V (prox real ~-9.5; sim ~0)
                    _kp0 = snap[kph_glob] if kph_glob is not None else None
                    ov, a1, p1, a2, p2 = _amp3(eu0, fs, f1, _ckind(c), kph0=_kp0,
                                               runout=_ro_for(c.name), band=_band_for(c))
                    al, dg = _alarm_for(c)
                    if dg and ov >= dg:
                        estado, bgc, fgc = "DANGER", "#fde2e2", "#991b1b"
                    elif al and ov >= al:
                        estado, bgc, fgc = "ALERT", "#fdf0d5", "#92400e"
                    else:
                        estado, bgc, fgc = "OK", "#e6f4ea", "#34d399"
                    # agregado por cojinete (peor severidad + mayor 1X + gap) para el panel
                    _bn = _bearing_no(c.name) or 1
                    _ag = _brg_live.setdefault(_bn, {"amp": -1.0, "ph": 0.0, "gap": gapv,
                                                     "sev": 0, "unit": c.units})
                    _sv = {"OK": 0, "ALERT": 1, "DANGER": 2}[estado]
                    _ag["sev"] = max(_ag["sev"], _sv)
                    _ag["gap"] = gapv
                    if a1 >= _ag["amp"]:
                        _ag["amp"] = a1; _ag["ph"] = p1; _ag["unit"] = c.units
                    _ph = (lambda v: f"{int(round(v)) % 360}°") if f1 else (lambda v: "—")  # sin giro → sin fase
                    vals = [_dn(c.name), f"{gapv:.2f} V", f"{ov:.3g} {c.units}",
                            f"{a1:.3g}" if f1 else "—", _ph(p1),
                            f"{a2:.3g}" if f1 else "—", _ph(p2),
                            f"{al:g}", f"{dg:g}", estado]
                    for cc, v in enumerate(vals):
                        it = QtWidgets.QTableWidgetItem(v)
                        f = it.font()
                        if cc == 0:                                  # sensor: cornflower como la web
                            it.setForeground(QtGui.QColor(CORN)); f.setBold(True); it.setFont(f)
                        elif cc == 7:                                # Alarma: ámbar
                            it.setForeground(QtGui.QColor("#e08a1e"))
                        elif cc == 8:                                # Danger: rojo
                            it.setForeground(QtGui.QColor("#c0392b"))
                        elif cc == 9:                                # Estado: chip de color
                            it.setBackground(QtGui.QColor(bgc)); it.setForeground(QtGui.QColor(fgc))
                            f.setBold(True); it.setFont(f)
                            it.setTextAlignment(QtCore.Qt.AlignCenter)
                        tblt.setItem(r, cc, it)
                # panel de cojinetes (System1): zona ISO + 1X amp/fase + gap, en vivo
                _ZC = [("ISO A", "#e6f4ea", "#34d399", "#2fa36b"),
                       ("ISO B", "#fdf0d5", "#92400e", "#e08a1e"),
                       ("ISO D", "#fde2e2", "#991b1b", "#c0392b")]
                for _bn, _cd in brg_cards.items():
                    _ag = _brg_live.get(_bn)
                    if not _ag:
                        continue
                    _z, _bgc, _fgc, _brc = _ZC[_ag["sev"]]
                    _cd["v1"].setText(f"1X  {_ag['amp']:.3g} {_ag['unit']} ∠ {int(round(_ag['ph'])) % 360}°"
                                      if f1 else f"1X  {_ag['amp']:.3g} {_ag['unit']} ∠ —")
                    _cd["v2"].setText(f"Gap  {_ag['gap']:.2f} V")
                    _cd["zone"].setText(_z)
                    _cd["zone"].setStyleSheet(
                        f"border:1px solid {_brc};background:{_bgc};color:{_fgc};"
                        "border-radius:999px;padding:1px 9px;font:800 9px 'IBM Plex Sans';")
                    _cd["card"].setStyleSheet(
                        "QFrame#brgCard{background:%s;border:1px solid %s;"
                        "border-left:3px solid %s;border-radius:10px;}" % (PANEL2, LINE, _brc))
                # barra de estado (System1): rec · fs · Fmax · alarma
                # (en modo online, sb_rec lo maneja el publicador de nube → no lo pisamos)
                _s2 = rec_state.get("session")
                if rec_state.get("online"):
                    pass
                elif _s2 is not None and getattr(_s2, "open", False):
                    sb_rec.setText(f"● Rec {_s2.status.duration_s:.0f}s · {_s2.status.size_mb:.1f} MB")
                    sb_rec.setStyleSheet("color:#7ff0bd;padding:2px 10px;font-family:'IBM Plex Mono',"
                                         "monospace;font-size:11px;font-weight:700;")
                else:
                    sb_rec.setText("Rec idle")
                    sb_rec.setStyleSheet("color:#9fb4d8;padding:2px 10px;font-family:'IBM Plex Mono',"
                                         "monospace;font-size:11px;font-weight:600;")
                sb_fs.setText(f"fs {fs/1000:.1f} kS/s" if fs >= 1000 else f"fs {fs:.0f} S/s")
                sb_fmax.setText(f"Fmax {fs/2560:.1f} kHz")
                _ws = max((_a["sev"] for _a in _brg_live.values()), default=0)
                _alz = [("Alarma OK", "#7ff0bd"), ("ALERT", "#f5c451"),
                        ("DANGER", "#ff8a8a")][_ws]
                sb_alarm.setText(_alz[0])
                sb_alarm.setStyleSheet(f"color:{_alz[1]};padding:2px 10px;font-family:'IBM Plex Mono',"
                                       "monospace;font-size:11px;font-weight:700;")
            elif cur == "Waveform":
                fi = onda_focus["i"]
                _wmode = cb_wfilt.currentText()
                _revs = int(cb_wrevs.currentText() or 4)
                # Pulsos del keyphasor → la ventana ARRANCA en la referencia (Bently)
                _kpul = None
                if kph_glob is not None and f1:
                    try:
                        from core.remote_monitoring.keyphasor import detect_keyphasor as _dk
                        _kpul = _dk(snap[kph_glob], fs).pulse_sample_indices
                    except Exception:  # noqa: BLE001
                        _kpul = None
                _wa, _wb2 = FV.wave_window(snap.shape[1], fs, f1, revs=_revs, pulses=_kpul)
                tms = (np.arange(_wb2 - _wa) / fs) * 1000.0
                for idx, ((i, c), curve) in enumerate(zip(vib, wave_curves)):
                    if fi is not None and idx != fi:
                        continue                                   # foco: solo la elegida
                    eu = snap[i] * 1000.0 / (c.sensitivity_mv_per_eu or 1.0)
                    yf = FV.apply_filter(eu, fs, f1, _wmode, _band_for(c), pulses=_kpul)[_wa:_wb2]
                    curve.setData(tms, yf)
                    if _kpul is not None and len(_kpul):
                        pk = np.asarray([p - _wa for p in _kpul if _wa <= p < _wb2], int)
                        wave_kph[idx].setData(tms[pk], yf[pk]) if len(pk) else wave_kph[idx].setData([], [])
                    else:
                        wave_kph[idx].setData([], [])
                    # pp / 1X en la convención del sensor, sobre lo que se ve
                    pp = float(yf.max() - yf.min()) if yf.size else 0.0
                    rms = float(np.sqrt(np.mean(yf ** 2))) if yf.size else 0.0
                    _u = (c.units or "").split()[0]
                    _ov, _a1, _p1, _a2, _p2 = _amp3(eu - eu.mean(), fs, f1, _ckind(c),
                                                    kph0=(snap[kph_glob] if kph_glob is not None else None),
                                                    runout=_ro_for(c.name), band=_band_for(c))
                    _1x = (f"1X {_a1:.2f} ∠{int(round(_p1)) % 360}°" if f1 else "1X —")
                    wave_stats[idx].setText(f"{_wmode}  {pp:.2f} {_u} pp  ·  rms {rms:.2f}\n{_1x}")
                    if yf.size:
                        _ym = float(np.max(np.abs(yf))) or 1.0
                        wave_plots[idx].setYRange(-_ym * 1.25, _ym * 1.25, padding=0)
                        wave_stats[idx].setPos(float(tms[-1]), _ym * 1.22)
                        wave_pills[idx].setPos(float(tms[0]), _ym * 1.22)
                if len(tms):
                    wave_plots[0].setXRange(0.0, float(tms[-1]), padding=0)  # X desde 0, todas alineadas
                # Espectro: SOLO cuando hay una onda enfocada (doble clic). En la grilla no.
                if fi is not None:
                    sel, csel = vib[fi]
                    sig = snap[sel] * 1000.0 / (csel.sensitivity_mv_per_eu or 1.0)
                    sig0 = sig - sig.mean()
                    fr, mag = _spectrum(sig0, fs)
                    kind_s = _ckind(csel)
                    fmax_hz = FV.span_hz(cb_spec_span.currentText(), f1, fs,
                                         cfg_fmax=_band_for(csel)[1])     # mismo span que Espectro
                    fmax_hz = min(fmax_hz, float(fr[-1]))
                    keep = fr <= fmax_hz
                    kconv = 2.0 if kind_s == "prox" else (1.0 / np.sqrt(2.0))
                    cpm = fr[keep] * 60.0                                   # eje en CPM
                    magd = mag[keep] * kconv                                # convención del sensor (pp/rms)
                    spec_curve.setData(cpm, magd)
                    spec_data["cpm"] = cpm; spec_data["mag"] = magd; spec_data["unit"] = csel.units
                    ymax = float(magd.max()) if magd.size else 1.0
                    p_spec.setXRange(0, fmax_hz * 60.0, padding=0)         # origen X en 0
                    p_spec.setYRange(0, ymax * 1.08 + 1e-9, padding=0)     # base Y en 0
                    def _ordamp(o):
                        if not f1:
                            return 0.0
                        ft = o * f1; b = (fr >= ft * 0.8) & (fr <= ft * 1.2)
                        return float(mag[b].max()) * kconv if b.any() else 0.0
                    overall = float(sig0.max() - sig0.min()) if kind_s == "prox" else float(np.sqrt(np.mean(sig0 ** 2)))
                    if f1:
                        for ln, lb, o in ((v1x, l1x, 1), (v2x, l2x, 2), (v3x, l3x, 3)):
                            ln.setPos(o * f1 * 60.0); ln.show()               # órdenes en CPM
                            lb.setPos(o * f1 * 60.0, ymax * 1.06); lb.show()  # etiqueta 1X/2X/3X
                        spec_info.setText(
                            f"{csel.name}\nOverall {overall:.2f} {csel.units}\n"
                            f"1X  {_ordamp(1):.2f}\n2X  {_ordamp(2):.2f}\n3X  {_ordamp(3):.2f}")
                        spec_info.setPos(fmax_hz * 60.0, ymax)
                    else:
                        for ln in (v1x, v2x, v3x):
                            ln.hide()
                        for lb in (l1x, l2x, l3x):
                            lb.hide()
                        spec_info.setText("")
            elif orb_ok and cur == "Orbit":
                fk = orb_focus["k"]
                _omode = cb_ofilt.currentText()
                _onrev = int(cb_orevs.currentText() or 4)
                _opul = None
                if kph_glob is not None:
                    from core.remote_monitoring.keyphasor import detect_keyphasor as _dk2
                    _opul = _dk2(snap[kph_glob], fs).pulse_sample_indices
                _cw = (cb_rot.currentText() == "CW")
                for idx, it in enumerate(orb_items):
                    if fk is not None and idx != fk:
                        continue
                    yc, xc = it["yc"], it["xc"]
                    Yr = snap[it["yi"]] * 1000.0 / (yc.sensitivity_mv_per_eu or 1.0)
                    Xr = snap[it["xi"]] * 1000.0 / (xc.sensitivity_mv_per_eu or 1.0)
                    if _omode.startswith("1X"):
                        Xf = FV.order_filter(Xr, fs, f1, 1.0, pulses=_opul); Yf = FV.order_filter(Yr, fs, f1, 1.0, pulses=_opul)
                    elif _omode.startswith("2X"):
                        Xf = FV.order_filter(Xr, fs, f1, 2.0, pulses=_opul); Yf = FV.order_filter(Yr, fs, f1, 2.0, pulses=_opul)
                    elif _omode.startswith("Direct"):
                        Xf = FV.apply_filter(Xr, fs, f1, "Direct", _band_for(xc))
                        Yf = FV.apply_filter(Yr, fs, f1, "Direct", _band_for(yc))
                    else:
                        Xf = Xr - Xr.mean(); Yf = Yr - Yr.mean()

                    def _proj(X, Y):
                        return (X * _mo.sin(it["aX"]) + Y * _mo.sin(it["aY"]),
                                X * _mo.cos(it["aX"]) + Y * _mo.cos(it["aY"]))
                    segs = FV.split_revs(Xf, _opul, max_revs=_onrev)
                    # traza principal: Direct = vuelta PROMEDIO; filtros = la última vuelta
                    if _omode.startswith("Direct"):
                        avg = _orbit_sync_avg(Xf, Yf, _opul)
                        if avg is not None:
                            px, py = _proj(avg[0] - avg[0].mean(), avg[1] - avg[1].mean())
                        else:
                            m = int(min(Xf.size, (fs / f1) if f1 else 0.1 * fs))
                            px, py = _proj(Xf[-m:], Yf[-m:])
                    elif segs:
                        a0, b0 = segs[-1]
                        px, py = _proj(Xf[a0:b0 + 1], Yf[a0:b0 + 1])
                    else:
                        m = int(min(Xf.size, (fs / f1) if f1 else 0.1 * fs))
                        px, py = _proj(Xf[-m:], Yf[-m:])
                    it["curve"].setData(px, py)
                    # vueltas individuales tenues (muestra la repetibilidad)
                    gx = []; gy = []
                    for gi, gh in enumerate(it["ghosts"]):
                        if gi < len(segs) and _onrev > 1:
                            a0, b0 = segs[gi]
                            qx, qy = _proj(Xf[a0:b0 + 1], Yf[a0:b0 + 1])
                            gh.setData(qx, qy); gx.append(qx[0]); gy.append(qy[0])
                        else:
                            gh.setData([], [])
                    it["kph"].setData(gx, gy)
                    it["kph1"].setData(px[:1], py[:1])           # keyphasor de la traza principal
                    rad = np.hypot(px, py) if len(px) else np.zeros(1)
                    R = FV.nice_radius(float(rad.max()) * 1.1 if rad.size else 1.0)
                    _th = np.linspace(0, 2 * np.pi, 121)
                    for ri, rg in enumerate(it["rings"]):
                        rr = R * (ri + 1) / 4.0
                        rg.setData(rr * np.sin(_th), rr * np.cos(_th))
                    for _key, _ang in (("ax_y", it["aY"]), ("ax_x", it["aX"])):
                        it[_key].setData([-R * _mo.sin(_ang), R * _mo.sin(_ang)],
                                         [-R * _mo.cos(_ang), R * _mo.cos(_ang)])
                    it["ax_v"].setData([0, 0], [-R, R])
                    it["lbl_y"].setPos(R * 1.02 * _mo.sin(it["aY"]), R * 1.02 * _mo.cos(it["aY"]) + R * 0.06)
                    it["lbl_x"].setPos(R * 1.02 * _mo.sin(it["aX"]), R * 1.02 * _mo.cos(it["aX"]) + R * 0.06)
                    it["lbl_tdc"].setPos(0, R * 1.14)
                    _u = (xc.units or "").split()[0]
                    it["lbl_scale"].setText(f"anillo exterior = {R:g} {_u} (0-pk)")
                    it["lbl_scale"].setPos(-R * 1.15, -R * 1.02)
                    # flecha del sentido de giro sobre el anillo (arco de 50°)
                    _a0, _a1 = (np.radians(60), np.radians(110)) if _cw else (np.radians(-60), np.radians(-110))
                    _arc = np.linspace(_a0, _a1, 30)
                    it["rot"].setData(R * 1.08 * np.sin(_arc), R * 1.08 * np.cos(_arc))
                    it["rot_head"].setData([R * 1.08 * np.sin(_arc[-1])], [R * 1.08 * np.cos(_arc[-1])])
                    it["lbl_rot"].setText("giro " + ("CW" if _cw else "CCW"))
                    it["lbl_rot"].setPos(R * 1.12 * np.sin(_a1) * (1 if _cw else 1), R * 1.12 * np.cos(_a1))
                    if len(px):
                        j = int(np.argmax(rad))
                        it["smax"].setData([0, px[j]], [0, py[j]])
                        it["smax_txt"].setText(f"Smax {rad[j]:.2f} {_u}")
                        it["smax_txt"].setPos(px[j], py[j])
                    _ppx = float(Xf.max() - Xf.min()); _ppy = float(Yf.max() - Yf.min())
                    it["info"].setText(f"{_omode}\n{_dn(yc.name)} {_ppy:.2f} {_u} pp\n"
                                       f"{_dn(xc.name)} {_ppx:.2f} {_u} pp\n{(rpm or 0):.0f} rpm")
                    it["info"].setPos(R * 1.2, R * 1.2)
                    it["pill"].setPos(-R * 1.2, R * 1.2)
                    it["p"].setXRange(-R * 1.3, R * 1.3, padding=0)
                    it["p"].setYRange(-R * 1.3, R * 1.3, padding=0)
            elif cur == "Bode":
                _nts = len(tc.samples)
                lbl_bode_hint.setVisible(_nts < 2)
                lbl_bode_comp.setVisible(bool(act_runout.isChecked() and rec_state.get("runout")))
                fk = bode_focus["k"]
                for k, cl in enumerate(bode_cells):
                    if fk is not None and k != fk:
                        continue
                    rr, am, ph = _bode_clean(*tc.bode(cl["name"]))
                    _ro = _ro_for(cl["name"])
                    if _ro and _ro.get("1"):
                        am, ph = _vsub_arr(am, ph, _ro["1"][0], _ro["1"][1])   # runout comp
                    if len(rr) >= 2:
                        amp = _despike(am) * 2.0
                        phu = _despike(_phase_unwrap(ph))      # mata picos aislados
                        cl["amp"].setData(rr, amp)
                        cl["pha"].setData(rr, phu)
                        cl["data"] = {"rr": rr, "am": amp, "ph": np.asarray(ph, float), "phu": phu}
                        cl["pill"].setPos(float(rr[0]), float(np.nanmax(phu)))
            elif cur == "Polar":
                lbl_pol_hint.setVisible(len(tc.samples) < 3)
                lbl_pol_comp.setVisible(bool(act_runout.isChecked() and rec_state.get("runout")))
                fk = pol_focus["k"]
                for k, cl in enumerate(pol_cells):
                    if fk is not None and k != fk:
                        continue
                    rich = (fk is not None and k == fk)
                    rr, am, ph = _bode_clean(*tc.bode(cl["name"]))
                    _ro = _ro_for(cl["name"])
                    if _ro and _ro.get("1"):
                        am, ph = _vsub_arr(am, ph, _ro["1"][0], _ro["1"][1])   # runout comp
                    if len(rr) >= 3:
                        rrn = rr
                        am_s, ph_s = _vsmooth(am, ph, 5)         # suaviza en complejo → espiral limpia
                        a = am_s * 2.0
                        phu = _phase_unwrap(ph_s)
                        # ángulo FÍSICO = sonda + fase contra el giro (CW → signo negativo).
                        # El sentido viene de la config de la máquina, no de un selector.
                        sign = -1.0 if cb_rot.currentText() == "CW" else 1.0
                        phys = np.radians(cl["pa"] + sign * phu)
                        amax = float(a.max()) or 1.0
                        rn = a / amax
                        x = rn * np.sin(phys); y = rn * np.cos(phys)
                        cl["curve"].setData(x, y); cl["pts"].setData([], [])   # línea limpia, sin puntos crudos
                        cl["pdata"] = dict(x=x, y=y, amp=a, rpm=np.asarray(rrn, float), ph=phu)  # hover
                        jc = int(np.argmax(a))                        # Ncrit = máx amplitud
                        if rich:
                            cl["ncrit"].setData([x[jc]], [y[jc]]); cl["op"].setData([x[-1]], [y[-1]])
                            cl["ncrit_txt"].setText(f"Ncrit {rrn[jc]:.0f}")
                            cl["ncrit_txt"].setPos(x[jc], y[jc])
                            af = ""
                            try:
                                _r2 = diag.half_power_af(rrn, a, jc)
                                if _r2:
                                    af = f" · AF {_r2[0]:.1f}"
                            except Exception:  # noqa: BLE001
                                pass
                            cl["box"].setText(f"{cl['name']}   Ncrit {rrn[jc]:.0f} rpm · "
                                              f"Amp {a[jc]:.1f} {cl['unit']} · "
                                              f"Fase {float(np.asarray(ph, float)[jc]):.0f}°{af}")
                            idxs = np.unique(np.linspace(0, len(rrn) - 1, 8).round().astype(int))
                            for t, jj in zip(cl["rpm_lbls"], idxs):
                                t.setText(f"{rrn[jj]:.0f}"); t.setPos(float(x[jj]), float(y[jj]))
                            for t in cl["rpm_lbls"][len(idxs):]:
                                t.setText("")
                        else:
                            cl["ncrit"].setData([], []); cl["op"].setData([], [])
                            cl["ncrit_txt"].setText(""); cl["box"].setText("")
                            for t in cl["rpm_lbls"]:
                                t.setText("")
            elif scl_items and cur == "Shaft Centerline":
                lbl_scl_hint.setVisible(not any(len(scl_track.get(it["brg"], {})) >= 2 for it in scl_items))
                for it in scl_items:
                    rrk = sorted(scl_track[it["brg"]])       # ya acumulado arriba (siempre)
                    if not rrk:
                        continue
                    xs = [scl_track[it["brg"]][r][0] for r in rrk]
                    ys = [scl_track[it["brg"]][r][1] for r in rrk]
                    it["cur"].setData([xs[-1]], [ys[-1]])    # posición actual (último rpm)
                    it["pdata"] = dict(x=np.asarray(xs, float), y=np.asarray(ys, float),
                                       rpm=np.asarray(rrk, float))      # hover
                    # traza = LÍNEA de color por rpm (segmentos), SIN puntos por dato
                    segs = it["segs"]; need = max(0, len(rrk) - 1)
                    while len(segs) < need:
                        segs.append(it["p"].plot(pen=pg.mkPen("#8aa0bd", width=1.6)))
                    _grad = _scl_cmap is not None and len(rrk) >= 2
                    if _grad:
                        rlo, rhi = rrk[0], max(rrk[-1], rrk[0] + 1)
                    for si in range(need):
                        segs[si].setData([xs[si], xs[si + 1]], [ys[si], ys[si + 1]])
                        col = _scl_cmap.map((rrk[si] - rlo) / (rhi - rlo), mode="qcolor") if _grad else CORN
                        segs[si].setPen(pg.mkPen(col, width=1.6))
                    for si in range(need, len(segs)):
                        segs[si].setData([], [])
            elif cur == "Cascade":
                fk = casc_focus["k"]
                for k, cl in enumerate(casc_cells):
                    if fk is not None and k != fk:
                        continue
                    rr, fr, mat = tc.cascade(cl["name"])
                    for cv in cl["curves"]:
                        cv.setData([], [])
                    if len(rr) >= 2 and mat.size:
                        idx = np.unique(np.linspace(0, len(rr) - 1, min(len(cl["curves"]), len(rr)))
                                        .round().astype(int))
                        span = float(rr[-1] - rr[0]) or 1.0
                        pk = float(mat.max()) or 1.0
                        sc = (span / max(1, len(idx))) * 1.5 / pk
                        for cv, i in zip(cl["curves"], idx):
                            cv.setData(fr, rr[i] + mat[i] * sc)
            elif cur == "Trends":
                import time as _time
                _key = cb_tvar.currentData()
                _win = {"5 min": 300, "30 min": 1800, "2 h": 7200}.get(cb_twin.currentText())
                _now = _time.time()
                _sel_names = []
                for _r in range(lst_tch.count()):
                    _itm = lst_tch.item(_r)
                    _nm = _itm.data(QtCore.Qt.UserRole)
                    _cv = trend_curves.get(_nm)
                    if _cv is None:
                        _pal = ["#34c6e8", "#a78bfa", "#27c08a", "#60a5fa", "#f472b6", "#a3e635",
                                "#2dd4bf", "#c084fc", "#fbbf24", "#38bdf8"]      # sin rojo (= Danger)
                        _col = _pal[_r % len(_pal)]
                        _cv = p_trend.plot(pen=pg.mkPen(_col, width=2), name=_dn(_nm))
                        trend_curves[_nm] = _cv
                    if _itm.checkState() != QtCore.Qt.Checked:
                        _cv.setData([], []); continue
                    _sel_names.append(_nm)
                    _tt, _yy = trend_tb.series(_nm, _key)
                    if _win and _tt.size:
                        _m = _tt >= _now - _win
                        _tt, _yy = _tt[_m], _yy[_m]
                    _cv.setData(_tt, _yy, connect="finite")
                _units = {"p1": "°", "gap": "V", "rpm": "rpm"}.get(_key)
                _c0 = next((c for (_i, c) in vib if c.name in _sel_names), None)
                p_trend.setLabel("left", f"{cb_tvar.currentText()} ({_units or ((_c0.units or '') if _c0 else '')})")
                # Alert / Danger: solo para amplitudes y si los canales elegidos comparten límites
                _show_lim = chk_tlim.isChecked() and _key in ("direct", "a1", "a2") and _c0 is not None
                if _show_lim:
                    _lims = {_alarm_for(c) for (_i, c) in vib if c.name in _sel_names}
                    _show_lim = len(_lims) == 1
                if _show_lim:
                    _al, _dg = _alarm_for(_c0)
                    trend_lim["al"].setValue(_al); trend_lim["dg"].setValue(_dg)
                    trend_lim["al"].setVisible(_al > 0); trend_lim["dg"].setVisible(_dg > 0)
                else:
                    trend_lim["al"].setVisible(False); trend_lim["dg"].setVisible(False)
            elif cur == "Spectrum":
                _si2 = cb_spec_ch.currentIndex()
                if 0 <= _si2 < len(vib):
                    _sel2, _csel2 = vib[_si2]
                    _sig2 = snap[_sel2] * 1000.0 / (_csel2.sensitivity_mv_per_eu or 1.0)
                    _fr2, _mag2 = FV.spectrum(_sig2, fs)
                    _k2 = 2.0 if _ckind(_csel2) == "prox" else (1.0 / np.sqrt(2.0))   # pp / rms
                    _bmax = _band_for(_csel2)[1]
                    _fmx = FV.span_hz(cb_spec_span.currentText(), f1, fs, cfg_fmax=_bmax)
                    _keep2 = _fr2 <= _fmx
                    _unit = cb_spec_unit.currentText()
                    _xs = (_fr2 * 60.0 if _unit == "CPM" else (_fr2 / f1 if (_unit == "Órdenes" and f1)
                                                                 else _fr2))
                    _xmax = (_fmx * 60.0 if _unit == "CPM" else (_fmx / f1 if (_unit == "Órdenes" and f1)
                                                                  else _fmx))
                    _yy = _mag2 * _k2
                    spec_curve2.setData(_xs[_keep2], _yy[_keep2])
                    _ymx = float(_yy[_keep2].max()) if _keep2.any() else 1.0
                    p_spec2.setXRange(0, _xmax, padding=0)                # eje desde 0
                    p_spec2.setYRange(0, _ymx * 1.28 + 1e-9, padding=0)
                    _uu = (_csel2.units or "")
                    p_spec2.setLabel("left", f"Amplitud ({_uu})")
                    p_spec2.setLabel("bottom", {"CPM": "Frecuencia (CPM)", "Hz": "Frecuencia (Hz)"}.get(
                        _unit, "Órdenes de la velocidad (X)"))
                    _amps = FV.order_amps(_fr2, _mag2, f1, n=10, k=_k2)
                    for _ko, (_oln, _olb) in enumerate(_spec_ord, start=1):
                        _fo = (_ko * f1) if f1 else None
                        if _fo and _fo <= _fmx:
                            _xo = _fo * 60.0 if _unit == "CPM" else (_ko if _unit == "Órdenes" else _fo)
                            _oln.setValue(_xo); _oln.show()
                            _olb.setPos(_xo, _ymx * 1.25); _olb.show()
                        else:
                            _oln.hide(); _olb.hide()
                    for _r, (_o, _amp) in enumerate(_amps or [(o, 0.0) for o in range(1, 11)]):
                        tbl_ord.setItem(_r, 0, QtWidgets.QTableWidgetItem(f"{_o}X"))
                        tbl_ord.setItem(_r, 1, QtWidgets.QTableWidgetItem(
                            f"{_amp:.3f} {_uu}" if f1 else "—"))
                    _df = fs / max(1, _sig2.size)
                    lbl_spec_info.setText(
                        f"  {_dn(_csel2.name)} · {(rpm or 0):.0f} rpm · span 0–{_fmx:.0f} Hz "
                        f"({_fmx * 60:.0f} CPM) · Δf {_df:.2f} Hz · {_uu}")
            elif cur == "Tabular":
                try:
                    for _r3, (_ti, _tc) in enumerate(vib):
                        _eu3 = snap[_ti] * 1000.0 / (_tc.sensitivity_mv_per_eu or 1.0)
                        _eu3 = _eu3 - _eu3.mean()
                        _ov3, _a13, _p13, _a23, _p23 = _amp3(
                            _eu3, fs, f1, _ckind(_tc),
                            kph0=(snap[kph_glob] if kph_glob is not None else None),
                            runout=_ro_for(_tc.name), band=_band_for(_tc))
                        _al3, _dg3 = _alarm_for(_tc)
                        _z3 = "D" if (_dg3 and _ov3 >= _dg3) else ("C" if (_al3 and _ov3 >= _al3) else "A")
                        _vals3 = [_tc.name, f"{float(snap[_ti].mean()):.2f} V",
                                  f"{_ov3:.3g} {_tc.units}", f"{_a13:.3g}" if f1 else "—",
                                  f"{_p13:.0f}°" if f1 else "—", _z3]
                        for _c3, _v3 in enumerate(_vals3):
                            tblv.setItem(_r3, _c3, QtWidgets.QTableWidgetItem(str(_v3)))
                except Exception:  # noqa: BLE001
                    pass
            elif cur == "FullSpectrum":
                try:
                    _ixf = cb_fs.currentIndex()
                    if 0 <= _ixf < len(_fs_pairs):
                        _lbf, _xif, _yif, _sxf, _syf = _fs_pairs[_ixf]
                        _xf = snap[_xif] * 1000.0 / _sxf; _yf = snap[_yif] * 1000.0 / _syf
                        _xf = _xf - _xf.mean(); _yf = _yf - _yf.mean()
                        _zf = _xf + 1j * _yf
                        _Zf = np.fft.fftshift(np.fft.fft(_zf))
                        _fff = np.fft.fftshift(np.fft.fftfreq(len(_zf), 1.0 / fs)) * 60.0
                        _mgf = np.abs(_Zf) / max(1, len(_zf)) * 2.0
                        _kf = np.abs(_fff) <= (fs / 2.56) * 60.0
                        fs_curve.setData(_fff[_kf], _mgf[_kf])
                except Exception:  # noqa: BLE001
                    pass
            elif cur == "Deflection":
                try:
                    _agg2 = {}
                    for (_di, _dc) in vib:
                        if _ckind(_dc) not in ("prox", "vel", "accel"):
                            continue
                        _eu2 = snap[_di] * 1000.0 / (_dc.sensitivity_mv_per_eu or 1.0)
                        _eu2 = _eu2 - _eu2.mean()
                        _o2, _a12, _p12, _a22, _p22 = _amp3(
                            _eu2, fs, f1, _ckind(_dc),
                            kph0=(snap[kph_glob] if kph_glob is not None else None),
                            runout=_ro_for(_dc.name), band=_band_for(_dc))
                        _bn2 = _bearing_no(_dc.name) or 0
                        _agg2[_bn2] = max(_agg2.get(_bn2, 0.0), _a12 if f1 else 0.0)
                    _bns = sorted(_agg2)
                    defl_curve.setData(_bns, [_agg2[_b] for _b in _bns])
                except Exception:  # noqa: BLE001
                    pass
            elif cur == "Waterfall":
                try:
                    _ciw = cb_wf.currentIndex()
                    if wf_buf["ch"] != _ciw:
                        wf_buf["ch"] = _ciw; wf_buf["spec"] = []
                    if 0 <= _ciw < len(vib) and rec_state.get("tr_n", 0) % 22 == 0:
                        _wsel, _wc = vib[_ciw]
                        _ws = snap[_wsel] * 1000.0 / (_wc.sensitivity_mv_per_eu or 1.0)
                        _ws = _ws - _ws.mean()
                        _wfr, _wmag = _spectrum(_ws, fs)
                        _wk = _wfr <= (fs / 2.56)
                        wf_buf["spec"].append((_wfr[_wk] * 60.0, _wmag[_wk]))
                        if len(wf_buf["spec"]) > 16:
                            wf_buf["spec"] = wf_buf["spec"][-16:]
                    _spk = max((float(s[1].max()) for s in wf_buf["spec"] if s[1].size), default=1.0) or 1.0
                    _nsp = len(wf_buf["spec"])
                    for _rw, _cvw in enumerate(wf_curves):
                        if _rw < _nsp:
                            _frq, _mg = wf_buf["spec"][_nsp - 1 - _rw]
                            _cvw.setData(_frq, _mg / _spk * 0.9 + _rw)
                        else:
                            _cvw.setData([], [])
                except Exception:  # noqa: BLE001
                    pass

        # --- Bilingual strings for the preliminary report (EN default, ES for the client) ---
        REPORT_T = {
            "en": dict(
                need_acq="<i>Start acquisition (▶ Start) to generate the report.</i>",
                title="Preliminary vibration report", machine="Machine", sampling="Sampling",
                verdict="Verdict", verdict_note="(overall vs ISO 20816 / configured levels)",
                verdicts=[("NO FINDINGS", "#34d399"), ("WATCH — ALERT level", "#b45309"),
                          ("ACTION — DANGER level", "#b91c1c")],
                s1="1 · Current levels by sensor",
                th=["Sensor", "Overall", "1X", "1X phase", "2X", "Alarm", "Danger", "Status"],
                st=["OK", "ALERT", "DANGER"],
                s2="2 · Critical speeds (API 684)",
                no_crit="<i>No criticals detected (run a run-up/coast-down to evaluate them).</i>",
                s3="3 · Instabilities / sub-synchronous",
                no_sub="<i>No relevant sub-synchronous components.</i>",
                s4="4 · Recommendation",
                rec_danger="<b>DANGER level</b>: schedule shutdown / inspection; check balancing, "
                           "alignment and bearings.",
                rec_alert="<b>ALERT</b> level: increase monitoring frequency and plan corrective action.",
                rec_ok="Levels within standard; continue routine monitoring.",
                rec_whip="<b>Oil whip</b>: severe film instability — act on the bearing.",
                rec_crit="Verify the <b>separation margin</b> to criticals (API 684) at run-up/coast-down.",
                footer="Automatic preliminary report — requires specialist validation. Watermelon System.",
                dfmt="%m/%d/%Y %H:%M"),
            "es": dict(
                need_acq="<i>Iniciá la adquisición (▶ Iniciar) para generar el reporte.</i>",
                title="Reporte preliminar de vibraciones", machine="Máquina", sampling="Muestreo",
                verdict="Veredicto", verdict_note="(overall vs ISO 20816 / niveles configurados)",
                verdicts=[("SIN NOVEDAD", "#34d399"), ("OBSERVAR — nivel de ALERTA", "#b45309"),
                          ("ACCIÓN — nivel de PELIGRO", "#b91c1c")],
                s1="1 · Niveles actuales por sensor",
                th=["Sensor", "Overall", "1X", "1X fase", "2X", "Alarma", "Peligro", "Estado"],
                st=["OK", "ALERTA", "PELIGRO"],
                s2="2 · Velocidades críticas (API 684)",
                no_crit="<i>Sin críticas detectadas (hacé un arranque/parada para evaluarlas).</i>",
                s3="3 · Inestabilidades / subsíncronos",
                no_sub="<i>Sin subsíncronos relevantes.</i>",
                s4="4 · Recomendación",
                rec_danger="<b>Nivel de PELIGRO</b>: programar parada / inspección; verificar balanceo, "
                           "alineación y cojinetes.",
                rec_alert="Nivel de <b>ALERTA</b>: aumentar frecuencia de monitoreo y planificar corrección.",
                rec_ok="Niveles dentro de norma; continuar monitoreo de rutina.",
                rec_whip="<b>Oil whip</b>: inestabilidad de película severa — actuar sobre el cojinete.",
                rec_crit="Verificar el <b>margen de separación</b> a las críticas (API 684) en arranque/parada.",
                footer="Reporte automático preliminar — requiere validación de especialista. Watermelon System.",
                dfmt="%d/%m/%Y %H:%M"),
        }

        def run_diag():
            import time as _t
            T = REPORT_T["es" if cb_lang.currentText() == "Español" else "en"]
            snap = agent.snapshot()
            if snap.shape[1] < 16:
                diag_txt.setHtml(T["need_acq"])
                return
            fs = agent.sample_rate_hz
            rpm = agent.estimate_rpm(snap) or 0.0
            f1 = (rpm / 60.0) if rpm else None
            # 1) Current levels by sensor (per-type standard) + status
            rows = []; worst = 0
            for i, c in vib:
                eu = snap[i] * 1000.0 / (c.sensitivity_mv_per_eu or 1.0); eu0 = eu - eu.mean()
                _kp0 = snap[kph_glob] if kph_glob is not None else None
                ov, a1, p1, a2, p2 = _amp3(eu0, fs, f1, _ckind(c), kph0=_kp0,
                                           runout=_ro_for(c.name), band=_band_for(c))
                al, dg = _alarm_for(c)
                if dg and ov >= dg:
                    st, scol = T["st"][2], "#b91c1c"; worst = max(worst, 2)
                elif al and ov >= al:
                    st, scol = T["st"][1], "#b45309"; worst = max(worst, 1)
                else:
                    st, scol = T["st"][0], "#34d399"
                rows.append((c.name, ov, c.units, a1, p1, a2, p2, al, dg, st, scol))
            # 2) Critical speeds + AF (from the transient)
            crit_lines = []; crits = set()
            for i, c in vib:
                rb, ab = np.asarray(tc.bode(c.name)[0], float), np.asarray(tc.bode(c.name)[1], float)
                if len(rb) >= 3:
                    for j in diag.detect_criticals(rb, ab):
                        nc = float(rb[j]); crits.add(round(nc / 50) * 50)
                        af = ""
                        _r2 = diag.half_power_af(rb, ab, j)
                        if _r2:
                            af = f" · AF {_r2[0]:.1f}"
                        crit_lines.append(f"{c.name}: <b>{nc:.0f} rpm</b>{af}")
            # 3) Sub-synchronous (whirl / whip / ½X)
            rrk, frk, matk = tc.cascade(vib[0][1].name)
            subs = diag.cascade_diagnosis(rrk, frk, matk, sorted(float(x) for x in crits)) if len(rrk) >= 3 else []
            # --- HTML report ---
            verdict = T["verdicts"][worst]
            thr = "".join(f"<th>{x}</th>" for x in T["th"])
            # Branded header (Watermelon System) — white card, green accent bar, navy title.
            # Clean/print-friendly for the report deliverable (the app chrome stays navy).
            logo = _logo_data_uri()
            logo_img = (f"<img src='{logo}' width='44' height='44' "
                        "style='vertical-align:middle;margin-right:12px'>") if logo else "🍉 "
            header = (
                "<table width='100%' cellspacing='0' cellpadding='0' "
                "style='border:1px solid #d6deea'><tr>"
                "<td width='8' style='background:#10b981'>&nbsp;</td>"
                f"<td style='background:#ffffff;padding:12px 16px'>{logo_img}"
                "<span style='color:#0F1E3D;font-size:22px;font-weight:800;vertical-align:middle;"
                "letter-spacing:-.02em'>Watermelon System</span>"
                "<span style='color:#34d399;font-size:13px;font-weight:700;margin-left:12px'>"
                "Vibration &amp; Rotordynamics</span></td></tr></table>")
            h = [f"<div style='font-family:Segoe UI,Arial'>",
                 header,
                 f"<h2 style='color:{NAVY};margin:10px 0 0 0'>{T['title']}</h2>",
                 f"<div style='color:#8aa0b6;font-size:12px'>{T['machine']} <b>{args.machine}</b> · "
                 f"{_t.strftime(T['dfmt'])} · RPM {rpm:.0f} · {T['sampling']} {fs/1000:.1f} kS/s</div>",
                 f"<p style='font-size:15px'>{T['verdict']}: <b style='color:{verdict[1]}'>{verdict[0]}</b> "
                 f"<span style='color:#8aa0b6;font-size:12px'>{T['verdict_note']}</span></p>",
                 f"<h3 style='color:#0F1E3D'>{T['s1']}</h3>",
                 "<table cellspacing='0' cellpadding='5' border='1' style='border-collapse:collapse;"
                 "border-color:#d6deea;font-size:12px'>",
                 f"<tr style='background:#0F1E3D;color:#8ec3ef'>{thr}</tr>"]
            for nm, ov, un, a1, p1, a2, p2, al, dg, st, scol in rows:
                h.append(f"<tr><td><b>{nm}</b></td><td>{ov:.2f} {un}</td><td>{a1:.2f}</td>"
                         f"<td>{p1:.0f}°</td><td>{a2:.2f}</td><td>{al:g}</td><td>{dg:g}</td>"
                         f"<td style='color:{scol}'><b>{st}</b></td></tr>")
            h.append("</table>")
            h.append(f"<h3 style='color:#0F1E3D'>{T['s2']}</h3>")
            h.append("<p>" + ("<br>".join(crit_lines) if crit_lines else T["no_crit"]) + "</p>")
            h.append(f"<h3 style='color:#0F1E3D'>{T['s3']}</h3>")
            col = {"info": ACC, "warn": "#b45309", "danger": "#b91c1c"}
            if subs:
                for lvl, title, detail in subs:
                    h.append(f"<p style='color:{col.get(lvl,'#333')}'><b>{title}</b><br>{detail}</p>")
            else:
                h.append(f"<p>{T['no_sub']}</p>")
            h.append(f"<h3 style='color:#0F1E3D'>{T['s4']}</h3><ul>")
            if worst >= 2:
                h.append(f"<li>{T['rec_danger']}</li>")
            elif worst == 1:
                h.append(f"<li>{T['rec_alert']}</li>")
            else:
                h.append(f"<li>{T['rec_ok']}</li>")
            if any("WHIP" in (t or "") for _l, t, _d in subs):
                h.append(f"<li>{T['rec_whip']}</li>")
            if crit_lines:
                h.append(f"<li>{T['rec_crit']}</li>")
            h.append(f"</ul><div style='color:#94a3b8;font-size:11px'>{T['footer']}</div></div>")
            html = "".join(h)
            diag_state["html"] = html
            diag_txt.setHtml(html)

        def do_save_report():
            if not diag_state.get("html"):
                _nice("Save report", "<b>Generate the report first</b> with «Generate preliminary report».")
                return
            import time as _t
            from core.remote_monitoring.recorder import _persist_root
            rdir = os.path.join(os.path.dirname(_persist_root()), "reports")
            os.makedirs(rdir, exist_ok=True)
            path = os.path.join(rdir, f"report_{args.machine}_{_t.strftime('%Y%m%d_%H%M%S')}.html")
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write("<html><meta charset='utf-8'><body>" + diag_state["html"] + "</body></html>")
                _nice("Report saved",
                      "<div style='font-size:15px'><b style='color:#34d399'>✅ Report saved</b></div>"
                      f"<div style='color:#9db6cd;font-family:monospace;margin-top:6px'>{path}</div>"
                      "<div style='color:#8aa0b6;margin-top:8px'>Open it in your browser; you can print it to PDF.</div>")
            except Exception as e:  # noqa: BLE001
                _nice("Save report", f"<b style='color:#b91c1c'>Could not save</b><br>{e}",
                      QtWidgets.QMessageBox.Warning)

        def do_save_pdf():
            """Exporta el reporte a PDF directamente (sin navegador) — listo para enviar."""
            if not diag_state.get("html"):
                _nice("Save PDF", "<b>Generate the report first</b> with «Generate preliminary report».")
                return
            import time as _t
            from core.remote_monitoring.recorder import _persist_root
            rdir = os.path.join(os.path.dirname(_persist_root()), "reports")
            os.makedirs(rdir, exist_ok=True)
            default = os.path.join(rdir, f"report_{args.machine}_{_t.strftime('%Y%m%d_%H%M%S')}.pdf")
            path, _f = QtWidgets.QFileDialog.getSaveFileName(win, "Save report as PDF", default,
                                                             "PDF (*.pdf)")
            if not path:
                return
            try:
                doc = QtGui.QTextDocument()
                doc.setHtml("<div style='font-family:Segoe UI,Arial'>" + diag_state["html"] + "</div>")
                writer = QtGui.QPdfWriter(path)
                writer.setPageSize(QtGui.QPageSize(QtGui.QPageSize.A4))
                try:
                    writer.setPageMargins(QtCore.QMarginsF(14, 14, 14, 14),
                                          QtGui.QPageLayout.Unit.Millimeter)
                except Exception:  # noqa: BLE001
                    pass
                doc.print_(writer)
                _nice("PDF saved",
                      "<div style='font-size:15px'><b style='color:#34d399'>✅ PDF saved</b></div>"
                      f"<div style='color:#9db6cd;font-family:monospace;margin-top:6px'>{path}</div>"
                      "<div style='color:#8aa0b6;margin-top:8px'>Ready to send by email / WhatsApp.</div>")
            except Exception as e:  # noqa: BLE001
                _nice("Save PDF", f"<b style='color:#b91c1c'>Could not export PDF</b><br>{e}",
                      QtWidgets.QMessageBox.Warning)

        def do_upload_report():
            """Sube el reporte (HTML) a la nube junto a las grabaciones (bucket transients)."""
            if not diag_state.get("html"):
                _nice("Upload report", "<b>Generate the report first</b> with «Generate preliminary report».")
                return
            import time as _t
            try:
                from core.remote_monitoring.recorder import _sb_client, _BUCKET
                client = _sb_client()
            except Exception:  # noqa: BLE001
                client = None
            if client is None:
                _nice("Upload report", "<b>No cloud connection.</b> Check your internet and try again; "
                      "the report is still available to save as PDF/HTML locally.",
                      QtWidgets.QMessageBox.Warning)
                return
            slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in args.machine)
            key = f"reports/{slug}/report_{_t.strftime('%Y%m%d_%H%M%S')}.html"
            payload = ("<html><meta charset='utf-8'><body>" + diag_state["html"] + "</body></html>").encode("utf-8")
            btn_diag_cloud.setEnabled(False); btn_diag_cloud.setText("Uploading…")
            res = {}

            def _work():
                try:
                    store = client.storage.from_(_BUCKET)
                    try:
                        store.upload(key, payload, {"upsert": "true", "content-type": "text/html"})
                    except Exception:  # noqa: BLE001
                        store.update(key, payload)
                    res["ok"] = True
                except Exception as e:  # noqa: BLE001
                    res["err"] = f"{type(e).__name__}: {e}"
                res["done"] = True
            threading.Thread(target=_work, daemon=True).start()

            def _check():
                if not res.get("done"):
                    QtCore.QTimer.singleShot(400, _check); return
                btn_diag_cloud.setEnabled(True); btn_diag_cloud.setText("Upload report to cloud")
                if res.get("ok"):
                    _nice("Report uploaded",
                          "<div style='font-size:15px'><b style='color:#34d399'>☁ Report uploaded</b></div>"
                          f"<div style='color:#9db6cd;font-family:monospace;margin-top:6px'>{_BUCKET}/{key}</div>")
                else:
                    _nice("Upload report", f"<b style='color:#b91c1c'>Upload failed</b><br>"
                          f"<span style='color:#9db6cd'>{res.get('err','?')}</span>",
                          QtWidgets.QMessageBox.Warning)
            QtCore.QTimer.singleShot(300, _check)

        timer = QtCore.QTimer(); timer.timeout.connect(update)
        btn_diag.clicked.connect(run_diag)
        btn_diag_pdf.clicked.connect(do_save_pdf)
        btn_diag_save.clicked.connect(do_save_report)
        btn_diag_cloud.clicked.connect(do_upload_report)

        def do_start():
            # Si veníamos revisando una sesión guardada (replay), SALIR de revisión al
            # iniciar una adquisición en vivo (si no, update() seguía dibujando la grabación
            # y "no mostraba datos" nuevos).
            if rec_state.get("replay") is not None:
                _back_to_live()
            # Reset del error de adquisición → cada Start vuelve a diagnosticar limpio.
            rec_state["err_shown"] = False
            try:
                agent.last_error = None
            except Exception:  # noqa: BLE001
                pass
            # Intención (Fase 2): captura local (disco) vs monitoreo en línea (nube).
            _online = (cb_dest.currentIndex() == 1)
            rec_state["online"] = _online
            if _online:
                # Guard espejo: el id del activo en campo debe coincidir con el de la
                # web, o las lecturas entran a la nube pero no se muestran bajo el
                # activo esperado. Fail-open: si no hay lista (sin red), no estorba.
                try:
                    from core.instance_state import list_reportable_instances as _lri
                    _known = {str(r.get("instance_id", "")).strip().lower()
                              for r in (_lri() or [])}
                    _known.discard("")
                    if _known and str(agent.instance_id).strip().lower() not in _known:
                        _ans = QtWidgets.QMessageBox.question(
                            win, "Asset ID check",
                            f"This machine's ID is “{agent.instance_id}”, which does not "
                            f"match any asset registered in Watermelon System:\n\n"
                            f"  {', '.join(sorted(_known))}\n\n"
                            "If you continue, the live data WILL upload but may not appear "
                            "under the expected asset on the web. Continue anyway?",
                            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                            QtWidgets.QMessageBox.No)
                        if _ans != QtWidgets.QMessageBox.Yes:
                            return
                except Exception:  # noqa: BLE001
                    pass
                try:
                    agent.start()
                except Exception as e:  # noqa: BLE001
                    QtWidgets.QMessageBox.critical(win, "Error", f"Could not start: {e}")
                    return
                agent.on_block = None
                rec_state["session"] = None; rec_state["saved"] = True; rec_state["pub_n"] = 0
                act_start.setEnabled(False); act_stop.setEnabled(True)
                try:
                    import time as _tm0; trend_tb.start(_tm0.time())
                except Exception:  # noqa: BLE001
                    pass
                _set_step("Adquirir")
                hdr_status.setText("● Online"); hdr_status.setStyleSheet(
                    "color:#8fc3ef; background:#122a44; border:1px solid #2a4a6c;"
                    "border-radius:999px; padding:4px 12px; font-weight:700; font-size:11px;")
                lbl_state.setText("● live monitoring → Watermelon System")
                timer.start(90)
                return
            # --- Captura local: pide nombre/consecutivo y GRABA a disco desde el inicio ---
            import time as _t
            # Nombre del run por defecto = TAG de la máquina + fecha/hora → la data queda en
            # Data/<tag>/<tag>_<fecha_hora>/.
            default = f"{_rec_folder()}_{_t.strftime('%Y%m%d_%H%M%S')}"
            if os.environ.get("WM_DEV_START"):          # banco de pruebas: sin diálogo
                tag, ok = default, True
            else:
                tag, ok = QtWidgets.QInputDialog.getText(
                    win, "Start run", "Run name / sequence number:", text=default)
            if not ok:
                return
            try:
                agent.start()
            except Exception as e:  # noqa: BLE001
                QtWidgets.QMessageBox.critical(win, "Error", f"Could not start: {e}")
                return
            try:
                ch_meta = [{"name": c.name, "units": c.units, "coupling": c.coupling,
                            "bnc_port": c.bnc_port, "sensitivity_mv_per_eu": float(c.sensitivity_mv_per_eu or 0)}
                           for c in agent.channels]
                rec = TransientRecorder(agent.instance_id, agent.sample_rate_hz, ch_meta,
                                        machine=args.machine, rec_id=(tag.strip() or None),
                                        folder=_rec_folder(),      # carpeta por TAG de la máquina
                                        fs_source=lambda: agent.sample_rate_hz)   # tasa REAL del DAQ
                agent.on_block = rec.append          # captura CADA bloque desde el inicio
                rec_state["session"] = rec; rec_state["saved"] = False
            except Exception:  # noqa: BLE001
                rec_state["session"] = None
            act_start.setEnabled(False); act_stop.setEnabled(True)
            try:
                import time as _tm1; trend_tb.start(_tm1.time())
            except Exception:  # noqa: BLE001
                pass
            _set_step("Adquirir")
            hdr_status.setText("● Live"); hdr_status.setStyleSheet(
                "color:#7ff0bd; background:#123a2a; border:1px solid #1f6b47;"
                "border-radius:999px; padding:4px 12px; font-weight:700; font-size:11px;")
            lbl_state.setText("● capturing data (from the start)")
            timer.start(90)     # ~11 fps: smooth and lighter on CPU/RAM (modest PCs)

        def do_stop():
            timer.stop()
            try:
                agent.stop()
            except Exception:  # noqa: BLE001
                pass
            agent.on_block = None
            rec = rec_state.get("session")
            if rec and getattr(rec, "open", False):
                rec.stop()
            act_start.setEnabled(acq_state.get("validated", True)); act_stop.setEnabled(False)
            _set_step("Guardar" if rec else "Listo")
            hdr_status.setText("● Standby"); hdr_status.setStyleSheet(
                "color:#bfe8cf; background:#14402a; border:1px solid #1c5e38;"
                "border-radius:999px; padding:4px 12px; font-weight:700; font-size:11px;")
            lbl_rec.setText("")
            if rec:
                lbl_state.setText(f"stopped · {rec.status.duration_s:.0f}s · "
                                  f"{rec.status.size_mb:.1f} MB · ready to 💾 Save data")
            else:
                lbl_state.setText("stopped")
            _refresh_disk()

        def _refresh_disk():
            try:
                cnt, used = local_usage(_rec_folder())
                free = free_bytes()
                lbl_disk.setText(f"Disk: {cnt} recording(s) · {used / 1e6:.0f} MB used · "
                                 f"{free / 1e6:.0f} MB free")
                pend = pending_count(_rec_folder())
                act_sync.setText(f"Upload to cloud ({pend})" if pend else "Upload to cloud")
                act_sync.setEnabled(pend > 0)
            except Exception:  # noqa: BLE001
                pass

        def _pick_uploads(pend):
            """Diálogo: capturas pendientes con casilla (solo la MÁS RECIENTE marcada),
            fecha, duración y tamaño. Permite borrar de este PC las que no sirven.
            Devuelve la lista elegida ([] = cancelar)."""
            import time as _tt, shutil as _sh
            dlg = QtWidgets.QDialog(win); dlg.setWindowTitle("Subir capturas a la nube")
            dlg.setMinimumWidth(620)
            lay = QtWidgets.QVBoxLayout(dlg)
            lay.addWidget(QtWidgets.QLabel(
                f"<b>{len(pend)} captura(s) sin subir en este PC.</b> Marca las que quieres subir."))
            lst = QtWidgets.QListWidget(); lay.addWidget(lst)

            def _fill():
                lst.clear()
                for k, m in enumerate(pend):
                    try:
                        mb = sum(os.path.getsize(os.path.join(m["_dir"], f))
                                 for f in os.listdir(m["_dir"])) / 1e6
                    except Exception:  # noqa: BLE001
                        mb = 0.0
                    dur = float(m.get("duration_s") or 0)
                    ts = _tt.strftime("%d-%b %H:%M", _tt.localtime(float(m.get("started") or 0)))
                    big = "   ⚠ grande, tarda en subir" if mb > 150 else ""
                    it = QtWidgets.QListWidgetItem(
                        f"{m.get('rec_id', '?')}   ·   {ts}   ·   {dur / 60:.1f} min   ·   {mb:.0f} MB{big}")
                    it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
                    it.setCheckState(QtCore.Qt.Checked if k == 0 else QtCore.Qt.Unchecked)
                    it.setData(QtCore.Qt.UserRole, k)
                    lst.addItem(it)
            _fill()

            def _checked():
                return [pend[lst.item(i).data(QtCore.Qt.UserRole)] for i in range(lst.count())
                        if lst.item(i).checkState() == QtCore.Qt.Checked]

            def _delete_unchecked():
                keep = _checked()
                drop = [m for m in pend if m not in keep]
                if not drop:
                    return
                if QtWidgets.QMessageBox.question(
                        dlg, "Borrar de este PC",
                        f"Se BORRAN de este PC {len(drop)} captura(s) NO marcadas (no están en la "
                        "nube, no se pueden recuperar).\n\n¿Continuar?",
                        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                        QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
                    return
                for m in drop:
                    try:
                        _sh.rmtree(m["_dir"])
                    except Exception:  # noqa: BLE001
                        pass
                pend[:] = keep
                _fill()
                for i in range(lst.count()):
                    lst.item(i).setCheckState(QtCore.Qt.Checked)

            row = QtWidgets.QHBoxLayout()
            b_del = QtWidgets.QPushButton("Borrar NO marcadas de este PC")
            b_del.clicked.connect(_delete_unchecked)
            row.addWidget(b_del); row.addStretch(1)
            b_cancel = QtWidgets.QPushButton("Cancelar"); b_cancel.clicked.connect(dlg.reject)
            b_ok = QtWidgets.QPushButton("Subir marcadas"); b_ok.setDefault(True)
            b_ok.clicked.connect(dlg.accept)
            row.addWidget(b_cancel); row.addWidget(b_ok)
            lay.addLayout(row)
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return []
            return _checked()

        def do_sync():
            # 1) ¿hay credenciales/cliente de nube?
            try:
                from core.remote_monitoring.recorder import _sb_client
                client = _sb_client()
            except Exception:  # noqa: BLE001
                client = None
            if client is None:
                QtWidgets.QMessageBox.warning(
                    win, "Upload — no cloud connection",
                    "Could not connect to the cloud, so recordings were not uploaded "
                    "(they stay saved locally and nothing is lost).\n\n"
                    "Please check:\n"
                    "1) This computer has an internet connection.\n"
                    "2) A firewall/proxy is not blocking the connection.\n\n"
                    "You can retry the upload later — the data is kept on disk.")
                _refresh_disk(); return
            # URL que realmente se está usando (para diagnosticar)
            used_url = os.environ.get("WM_SUPABASE_URL", "")
            if not used_url:
                try:
                    from core.remote_monitoring import _cloud_config as _cc
                    used_url = getattr(_cc, "SUPABASE_URL", "")
                except Exception:  # noqa: BLE001
                    used_url = "(no embebida)"
            # 2) ELEGIR qué subir: antes subía TODO lo pendiente sin avisar (capturas viejas
            #    o de horas → "3 pendientes" con una sola toma y cientos de MB por el enlace).
            try:
                from core.remote_monitoring.recorder import list_recordings as _lr, is_synced as _iss
                _pend_all = [m for m in _lr(_rec_folder()) if not _iss(m["_dir"])]
            except Exception:  # noqa: BLE001
                _pend_all = []
            if not _pend_all:
                _nice("Subir", "<b>No hay capturas pendientes.</b> Todo está en la nube.")
                _refresh_disk(); return
            _chosen = _pick_uploads(_pend_all)
            if not _chosen:
                _refresh_disk(); return
            # 3) subir EN HILO DE FONDO (no congela la UI)
            act_sync.setEnabled(False); act_sync.setText("Uploading…")
            res = {}

            res["ok"] = res["fail"] = 0

            def _work():
                try:
                    from core.remote_monitoring.recorder import (list_recordings, is_synced,
                                                                 upload_recording)
                    pend = [m for m in _chosen if not is_synced(m["_dir"])]
                    res["total"] = len(pend)
                    for k, m in enumerate(pend):
                        res["progress"] = f"Uploading {k + 1} of {len(pend)}…"
                        r = upload_recording(m["_dir"])
                        if r.get("ok"):
                            res["ok"] += 1
                        else:
                            res["fail"] += 1
                            res["reason"] = f"{r.get('reason', '?')} · URL: {used_url or '(vacía)'}"
                except Exception as e:  # noqa: BLE001
                    res["err"] = f"{type(e).__name__}: {e}"
                res["done"] = True
            threading.Thread(target=_work, daemon=True).start()

            def _check():
                if not res.get("done"):
                    lbl_rec.setText(res.get("progress", "uploading…"))
                    QtCore.QTimer.singleShot(400, _check); return
                lbl_rec.setText("")
                act_sync.setEnabled(True); act_sync.setText("Upload to cloud"); _refresh_disk()
                ok, fail = res.get("ok", 0), res.get("fail", 0)
                if res.get("err"):
                    _nice("Upload", f"<b style='color:#b91c1c'>Upload failed</b><br>"
                          f"<span style='color:#9db6cd'>{res['err']}</span>", QtWidgets.QMessageBox.Warning)
                elif fail == 0 and ok > 0:
                    _nice("Uploaded",
                          "<div style='font-size:17px'><b style='color:#34d399'>☁ Data synced to the cloud</b></div>"
                          f"<div style='color:#9db6cd;margin-top:6px'>{ok} recording(s) uploaded.</div>"
                          "<div style='color:#0F1E3D;margin-top:10px;font-size:14px'>You can now <b>start the "
                          "diagnosis in Watermelon System</b> (web → Analysis → Reprocess). 🍉</div>")
                elif ok == 0 and fail == 0:
                    _nice("Upload", "<b>No pending recordings.</b> Everything is in the cloud.")
                else:
                    _nice("Upload",
                          f"<b>Uploaded {ok} · failed {fail}.</b><br>"
                          f"<span style='color:#b45309'>{res.get('reason','')}</span>",
                          QtWidgets.QMessageBox.Warning)
            QtCore.QTimer.singleShot(300, _check)

        def _nice(title, html, icon=QtWidgets.QMessageBox.Information):
            m = QtWidgets.QMessageBox(win)
            m.setWindowTitle(title); m.setIcon(icon)
            m.setTextFormat(QtCore.Qt.RichText)
            m.setText(html)
            m.exec()

        def do_save():
            # 1) Si TODAVÍA está adquiriendo → hay que detener primero
            if act_stop.isEnabled():
                _nice("Save data",
                      "<div style='font-size:15px'><b style='color:#b45309'>⏸ Stop acquisition first</b></div>"
                      "<div style='color:#9db6cd;margin-top:4px'>Press <b>■ Stop</b> and then "
                      "<b>💾 Save data</b>.</div>", QtWidgets.QMessageBox.Warning)
                return
            # 2) is there a stopped run?
            rec = rec_state.get("session")
            if not rec:
                _nice("Save data",
                      "<div style='font-size:15px'><b>No run to save</b></div>"
                      "<div style='color:#9db6cd;margin-top:4px'>Do: <b>▶ Start</b> → measure → "
                      "<b>■ Stop</b> → <b>💾 Save data</b>.</div>")
                return
            # 3) La corrida YA está en disco (se graba desde Iniciar). Guardar = confirmar local.
            if not rec_state.get("saved"):
                rec_state["guard"] = int(rec_state.get("guard", 0)) + 1
                rec_state["saved"] = True
            _refresh_disk()
            pend = 0
            try:
                from core.remote_monitoring.recorder import pending_count
                pend = pending_count(_rec_folder())
            except Exception:  # noqa: BLE001
                pass
            _nice("Data saved",
                  "<div style='font-size:17px'><b style='color:#34d399'>✅ Data saved on this computer</b></div>"
                  f"<div style='color:#0F1E3D;font-family:monospace;margin-top:6px'>{rec.rec_id}<br>"
                  f"{rec.status.duration_s:.0f} s · {rec.status.size_mb:.1f} MB</div>"
                  "<div style='color:#b45309;margin-top:10px;font-size:14px'>⏳ <b>Pending cloud upload</b> — "
                  f"press <b>↑ Upload to cloud ({pend})</b> when you have internet.</div>")

        def set_mode_live(mode):
            """Change the operating MODE live (steady/run-up/coast-down) on the same
            machine: adjust the profile, rewind the rotor clock and reset the transient
            capture so Bode/Cascade come out clean. `mode` arrives as the UI label."""
            nonlocal tc
            label = mode
            mode = LABEL_TO_MODE.get(mode, mode)     # UI label → internal key
            cf = agent.source.config
            if hasattr(cf, "speed_profile"):
                cf.speed_profile = MODE_TO_PROFILE.get(mode, "constant")
                # Orientar SIEMPRE el barrido según el modo: arranque sube (lo→hi),
                # parada baja (hi→lo). Deriva el rango de la máquina o de la crítica.
                if mode in ("arranque", "parada", "arranque_parada"):
                    vals = [v for v in (cf.rpm_start, cf.rpm_end) if v > 0]
                    lo = min(vals) if vals else 300.0
                    hi = max([cf.rpm_start, cf.rpm_end, cf.rpm * 2.0,
                              (cf.sim_critical_rpm or 0) * 2.5, (cf.sim_critical_rpm2 or 0) * 1.4])
                    if hi <= lo:
                        lo, hi = 300.0, max(6000.0, cf.rpm * 2.0)
                    cf.rpm_start, cf.rpm_end = (hi, lo) if mode == "parada" else (lo, hi)
                    cf.ramp_seconds = max(cf.ramp_seconds, 60.0)
            if hasattr(agent.source, "rewind"):
                agent.source.rewind()
            tc = TransientCapture(TransientConfig(fmax_hz=min(2000.0, agent.sample_rate_hz / 2.5)))
            for cl in casc_cells:
                for cv in cl["curves"]:
                    cv.setData([], [])
            for cl in bode_cells:
                cl["amp"].setData([], []); cl["pha"].setData([], []); cl["data"] = {}
                cl["cur"].hide(); cl["curp"].hide(); cl["txt"].setText("")
            for cl in pol_cells:
                cl["curve"].setData([], []); cl["pts"].setData([], [])
                cl["ncrit"].setData([], []); cl["op"].setData([], [])
                cl["ncrit_txt"].setText(""); cl["box"].setText("")
                for _t in cl["rpm_lbls"]:
                    _t.setText("")
            for _b in scl_track:                 # reiniciar la traza del shaft centerline
                scl_track[_b].clear()
            scl_rest.clear()                     # y la referencia de reposo (slow-roll)
            lbl_state.setText(f"● {label}" if agent.source.is_running() else f"mode: {label}")

        _prof0 = getattr(agent.source.config, "speed_profile", "constant")
        _inv = {v: k for k, v in MODE_TO_PROFILE.items()}
        cb_run.blockSignals(True)
        cb_run.setCurrentText(MODE_LABELS.get(_inv.get(_prof0, "estable"), "Steady"))
        cb_run.blockSignals(False)
        cb_run.currentTextChanged.connect(set_mode_live)
        act_start.triggered.connect(do_start)
        act_stop.triggered.connect(do_stop)
        act_save.triggered.connect(do_save)     # barra: Guardar datos
        act_sync.triggered.connect(do_sync)     # barra: Subir a la nube

        def do_clear():
            from core.remote_monitoring.recorder import clear_recordings, pending_count, local_usage
            cnt, used = local_usage(_rec_folder())
            if cnt == 0:
                QtWidgets.QMessageBox.information(win, "Delete local data", "No local recordings.")
                return
            pend = pending_count(_rec_folder())
            m = QtWidgets.QMessageBox(win)
            m.setWindowTitle("Delete local recordings")
            m.setIcon(QtWidgets.QMessageBox.Warning)
            m.setText(f"Delete {cnt} local recording(s) ({used/1e6:.0f} MB)?")
            m.setInformativeText(
                (f"⚠ {pend} are NOT uploaded to the cloud: if you delete them, they are lost.\n\n"
                 if pend else "The ones already in the cloud stay in the cloud.\n\n")
                + "Continue?")
            only = None
            if pend:
                bt_all = m.addButton("Delete ALL", QtWidgets.QMessageBox.DestructiveRole)
                bt_synced = m.addButton("Only uploaded ones", QtWidgets.QMessageBox.AcceptRole)
                m.addButton("Cancel", QtWidgets.QMessageBox.RejectRole)
                m.exec()
                cl = m.clickedButton()
                if cl == bt_all: only = False
                elif cl == bt_synced: only = True
                else: return
            else:
                m.setStandardButtons(QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
                if m.exec() != QtWidgets.QMessageBox.Yes:
                    return
                only = False
            n, freed = clear_recordings(_rec_folder(), only_synced=bool(only))
            rec_state["guard"] = 0
            _refresh_disk()
            QtWidgets.QMessageBox.information(win, "Delete local data",
                                             f"Deleted {n} recording(s) · freed {freed/1e6:.0f} MB.")
        act_clear.triggered.connect(do_clear)   # barra: Borrar datos
        _refresh_disk()
        act_quit.triggered.connect(win.close)
        act_about.triggered.connect(lambda: QtWidgets.QMessageBox.about(
            win, "Watermelon Rotordynamics",
            f"Watermelon Rotordynamics v{__version__} — native acquisition module.\n"
            "Rotordynamics API 670/684 · integrated cloud.\n© SIGA"))

        # ---------------- Auto-actualización (Releases GitHub `field-v*`) ----------------
        # Igual que Modal/Torsional/Balanceo: chequeo silencioso al arrancar + botón
        # manual en Help. Si hay release más nuevo → descarga el instalador y lo aplica.
        class _UpdateChecker(QtCore.QThread):
            found = QtCore.Signal(object)

            def __init__(self, ver, parent=None):
                super().__init__(parent); self._ver = ver

            def run(self):
                try:
                    from core.field.updater import check_for_update
                    info = check_for_update(self._ver)
                    if info:
                        self.found.emit(info)
                except Exception:  # noqa: BLE001
                    pass

        def _download_and_apply(info):
            try:
                from core.field import updater
                url = info.get("setup_url") or info.get("zip_url")
                if not url:
                    if info.get("html_url"):
                        QtGui.QDesktopServices.openUrl(QtCore.QUrl(info["html_url"]))
                    return
                dlg = QtWidgets.QProgressDialog("Downloading update…", "Cancel", 0, 100, win)
                dlg.setWindowTitle("Updating"); dlg.setModal(True)
                dlg.setMinimumDuration(0); dlg.show()

                def _prog(fr):
                    dlg.setValue(int(fr * 100)); QtWidgets.QApplication.processEvents()
                path = updater.download_file(url, on_progress=_prog)
                dlg.close()
                if not path:
                    QtWidgets.QMessageBox.warning(win, "Update", "Could not download the update.")
                    return
                if path.lower().endswith("setup.exe"):
                    # Detener adquisición y salir DE VERDAD: si el proceso queda vivo (hilos
                    # del DAQ / subidas), Windows bloquea WatermelonField.exe y el instalador
                    # falla con "Access is denied".
                    for _st in (getattr(win, "_timer", None), getattr(win, "_agent", None)):
                        try:
                            _st.stop()
                        except Exception:  # noqa: BLE001
                            pass
                    updater.launch_installer(path)
                    pending["exit_hard"] = True        # main() termina el proceso sí o sí
                    QtWidgets.QApplication.quit()
                else:
                    QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))
            except Exception:  # noqa: BLE001
                pass

        def _show_update_banner(info):
            try:
                ver = info.get("version", "?")
                box = QtWidgets.QMessageBox(win)
                box.setWindowTitle("Watermelon Rotordynamics — update available")
                box.setIcon(QtWidgets.QMessageBox.Information)
                box.setText(f"<b>A newer version is available: v{ver}</b>")
                box.setInformativeText(
                    "Update now? The installer will be downloaded and applied over the "
                    "current installation. The app will close to finish.\n\n"
                    + (info.get("notes", "") or "")[:400])
                b_now = box.addButton("Update now", QtWidgets.QMessageBox.AcceptRole)
                box.addButton("Later", QtWidgets.QMessageBox.RejectRole)
                box.exec()
                if box.clickedButton() is b_now:
                    _download_and_apply(info)
            except Exception:  # noqa: BLE001
                pass

        def _manual_check():
            try:
                from core.field.updater import diagnose
                info, msg = diagnose(__version__)
            except Exception as e:  # noqa: BLE001
                QtWidgets.QMessageBox.warning(win, "Check for updates",
                                              f"Update check failed:\n{e}")
                return
            if info:
                _show_update_banner(info)
            else:
                QtWidgets.QMessageBox.information(win, "Check for updates", msg)

        act_update.triggered.connect(_manual_check)
        _uchk = _UpdateChecker(__version__, win)
        _uchk.found.connect(_show_update_banner)
        _uchk.start()
        win._uchk = _uchk          # mantener referencia (evita GC del QThread)

        # --- Sessions (Fase 3: gestor de sesiones · local vs nube + auto-subida) ---
        sess_w = QtWidgets.QWidget(); sess_l = QtWidgets.QVBoxLayout(sess_w)
        _ssh = QtWidgets.QHBoxLayout()
        _ssh.addWidget(QtWidgets.QLabel("<b>Sessions</b> <i style='color:#8aa0b6'>— capturas "
                                        "locales y su estado en la nube</i>"))
        _ssh.addStretch(1)
        btn_sess_open = QtWidgets.QPushButton("▶ Abrir (revisar)")
        btn_sess_open.setStyleSheet("QPushButton{background:#10b981;color:white;border:none;"
                                    "font-weight:800;padding:6px 14px;border-radius:7px;}"
                                    " QPushButton:hover{background:#0e9f6e;}")
        btn_sess_live = QtWidgets.QPushButton("● Volver a vivo"); btn_sess_live.setVisible(False)
        btn_sess_ref = QtWidgets.QPushButton("↻ Refrescar")
        btn_sess_up = QtWidgets.QPushButton("↑ Subir todas")
        _ssh.addWidget(btn_sess_open); _ssh.addWidget(btn_sess_live)
        _ssh.addWidget(btn_sess_ref); _ssh.addWidget(btn_sess_up)
        sess_l.addLayout(_ssh)
        sess_tbl = QtWidgets.QTableWidget(0, 4)
        sess_tbl.setHorizontalHeaderLabels(["Run", "Fecha/hora", "Tamaño", "Estado"])
        sess_tbl.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        sess_tbl.verticalHeader().setVisible(False)
        sess_tbl.setAlternatingRowColors(True); sess_tbl.setShowGrid(False)
        sess_tbl.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        sess_tbl.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        sess_tbl.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        sess_l.addWidget(sess_tbl, 1)
        _sess_dirs = {}      # fila → rec_dir (para abrir)
        sess_l.addWidget(QtWidgets.QLabel(
            "<i style='color:#8aa0b6'>● Local = en disco (sin subir) · ● En la nube = subida ✓ · "
            "● En línea = streaming. Auto-sube los pendientes al haber red.</i>"))

        _SBADGE = {"LOCAL": ("● LOCAL", "#f6ecd8", "#8a5a13"),
                   "CLOUD": ("● EN LA NUBE", "#e6f4ea", "#34d399"),
                   "ONLINE": ("● EN LÍNEA", "#e7f0fb", "#215a97")}

        def _refresh_sessions(*_):
            try:
                from core.remote_monitoring.recorder import (list_recordings, is_synced,
                                                             _dir_size)
                recs = list_recordings(_rec_folder())
            except Exception:  # noqa: BLE001
                recs = []
            rows = []; _sess_dirs.clear()
            if rec_state.get("online") and act_stop.isEnabled():
                rows.append(("(streaming)", "ahora", "—", "ONLINE"))
            import datetime as _dd
            for m in recs:
                _d = m.get("_dir", "")
                _sess_dirs[len(rows)] = _d       # fila actual → carpeta de la grabación
                try:
                    _sz = _dir_size(_d) / 1e6
                except Exception:  # noqa: BLE001
                    _sz = 0.0
                try:
                    _sy = is_synced(_d)
                except Exception:  # noqa: BLE001
                    _sy = False
                _ts = m.get("started", 0)
                try:
                    _fe = _dd.datetime.fromtimestamp(_ts).strftime("%Y-%m-%d %H:%M") if _ts else "—"
                except Exception:  # noqa: BLE001
                    _fe = "—"
                rows.append((m.get("rec_id", "—"), _fe, f"{_sz:.1f} MB",
                             "CLOUD" if _sy else "LOCAL"))
            sess_tbl.setRowCount(len(rows))
            for _r, (_run, _fe, _sz, _st) in enumerate(rows):
                for _cc, _v in enumerate((_run, _fe, _sz, "")):
                    if _cc == 3:
                        _tx, _bg, _fg = _SBADGE.get(_st, ("—", "#eef2f7", "#8aa0b6"))
                        _it = QtWidgets.QTableWidgetItem(_tx)
                        _it.setBackground(QtGui.QColor(_bg)); _it.setForeground(QtGui.QColor(_fg))
                        _f = _it.font(); _f.setBold(True); _it.setFont(_f)
                        _it.setTextAlignment(QtCore.Qt.AlignCenter)
                    else:
                        _it = QtWidgets.QTableWidgetItem(_v)
                        if _cc == 0:
                            _it.setForeground(QtGui.QColor(CORN))
                            _f = _it.font(); _f.setBold(True); _it.setFont(_f)
                    sess_tbl.setItem(_r, _cc, _it)

        def _load_full_recording(rec_dir):
            """Reconstruye la cruda (canales, muestras) desde data.f32 + index.jsonl.
            Los bloques se escriben canal-major; index.jsonl da el tamaño de cada uno."""
            import json as _json
            try:
                from core.remote_monitoring.recorder import fix_manifest_fs as _fixfs
                _fixfs(rec_dir)
            except Exception:  # noqa: BLE001
                pass
            man = _json.load(open(os.path.join(rec_dir, "manifest.json")))
            fsR = float(man.get("sample_rate_hz") or man.get("fs") or agent.sample_rate_hz)
            nch = int(man.get("n_channels") or (len(vib) + (1 if kph_glob is not None else 0)))
            raw = np.fromfile(os.path.join(rec_dir, "data.f32"), dtype=np.float32)
            idxp = os.path.join(rec_dir, "index.jsonl")
            parts = []
            if os.path.isfile(idxp):
                for ln in open(idxp):
                    try:
                        r = _json.loads(ln)
                    except Exception:  # noqa: BLE001
                        continue
                    off = int(r["off"]); n = int(r["n"])
                    chunk = raw[off * nch: off * nch + nch * n]
                    if chunk.size == nch * n:
                        parts.append(chunk.reshape(nch, n))
            full = (np.concatenate(parts, axis=1) if parts
                    else raw[:raw.size - (raw.size % nch)].reshape(-1, nch).T)
            return full, fsR, man

        def _open_recording(rec_dir):
            try:
                full, fsR, man = _load_full_recording(rec_dir)
            except Exception as e:  # noqa: BLE001
                QtWidgets.QMessageBox.warning(win, "Abrir sesión", f"No se pudo leer: {e}")
                return
            if full.ndim != 2 or full.shape[1] < 16:
                QtWidgets.QMessageBox.warning(win, "Abrir sesión", "Grabación vacía o corta.")
                return
            # Reprocesar transitorio (Bode/Polar/Cascada) a máxima resolución
            tc.reset()
            try:
                tc.process_full(full, fsR, vib, kph_idx=kph_glob)
            except Exception:  # noqa: BLE001
                pass
            # Re-acumular Shaft Centerline + elegir ventana de review = la de MAYOR rpm
            scl_rest.clear()
            for _b in scl_track:
                scl_track[_b].clear()
            from core.remote_monitoring.keyphasor import detect_keyphasor as _dk3
            wlen = min(int(2.0 * fsR), full.shape[1]); hop = max(int(0.25 * fsR), 1)
            best_rpm, best_start = -1.0, max(0, full.shape[1] - wlen)
            p0 = 0
            while p0 + wlen <= full.shape[1]:
                seg = full[:, p0:p0 + wlen]
                _rpm = None
                if kph_glob is not None:
                    _kr = _dk3(seg[kph_glob], fsR); _rpm = _kr.rpm
                if _rpm:
                    if _rpm > best_rpm:
                        best_rpm, best_start = _rpm, p0
                    if scl_items:
                        bk = int(_rpm // 100) * 100
                        for it in scl_items:
                            mX = float((seg[it["xi"]] * 1000.0 / (it["xc"].sensitivity_mv_per_eu or 1.0)).mean())
                            mY = float((seg[it["yi"]] * 1000.0 / (it["yc"].sensitivity_mv_per_eu or 1.0)).mean())
                            brg = it["brg"]; r = scl_rest.get(brg)
                            if r is None or _rpm < r[2]:
                                scl_rest[brg] = (mX, mY, _rpm); r = scl_rest[brg]
                            dX = mX - r[0]; dY = mY - r[1]; clr = it.get("clr", 8.0)
                            cx = dX * _mo.sin(it["aX"]) + dY * _mo.sin(it["aY"])
                            cy = dX * _mo.cos(it["aX"]) + dY * _mo.cos(it["aY"]) - clr * 0.9
                            scl_track[brg][bk] = (cx, cy)
                p0 += hop
            rec_state["replay"] = {"snap": full[:, best_start:best_start + wlen].copy(),
                                   "fs": fsR, "rec_id": man.get("rec_id", "")}
            # El panel Monitoring + Orbit/Waveform se dibujan desde update(); en replay abierto
            # sin Start el timer está parado → arrancarlo para que refresque la ventana cargada.
            if not timer.isActive():
                timer.start(90)
            btn_sess_live.setVisible(True)
            hdr_mode.setText("● REVISIÓN DE SESIÓN")
            hdr_mode.setStyleSheet(
                "color:#ffffff; background:#215a97; border:1px solid #3b82f6;"
                "border-radius:999px; padding:4px 14px; font-weight:800; font-size:11px;")
            lbl_rec.setText(f"▶ REVISIÓN: {man.get('rec_id','')} · {full.shape[1]/fsR:.0f}s")
            QtWidgets.QMessageBox.information(win, "Abrir sesión",
                f"Reproduciendo «{man.get('rec_id','')}» ({full.shape[1]/fsR:.0f} s).\n"
                "Bode / Polar / Cascada / Shaft Centerline reprocesados; Orbit/Waveform en la "
                f"ventana de mayor rpm (~{best_rpm:.0f} rpm).\n«Volver a vivo» para salir.")

        def _open_selected():
            r = sess_tbl.currentRow()
            d = _sess_dirs.get(r)
            if not d:
                QtWidgets.QMessageBox.information(win, "Abrir sesión",
                    "Elegí una grabación de la lista (fila LOCAL/EN LA NUBE).")
                return
            _open_recording(d)

        def _back_to_live():
            rec_state["replay"] = None
            # si el timer solo se había arrancado para la revisión (no hay adquisición viva), pararlo
            if not act_stop.isEnabled():
                timer.stop()
            btn_sess_live.setVisible(False); lbl_rec.setText("")
            # restaurar el badge real/sim (sale del modo revisión)
            if _is_sim:
                hdr_mode.setText("● SIN HARDWARE — MODO PRUEBA")
                hdr_mode.setStyleSheet("color:#ffffff; background:#b91c1c; border:1px solid #ef4444;"
                                       "border-radius:999px; padding:4px 14px; font-weight:800; font-size:11px;")
            else:
                hdr_mode.setText("● HARDWARE REAL")
                hdr_mode.setStyleSheet("color:#052e16; background:#4ade80; border:1px solid #16a34a;"
                                       "border-radius:999px; padding:4px 14px; font-weight:800; font-size:11px;")

        btn_sess_open.clicked.connect(_open_selected)
        btn_sess_live.clicked.connect(_back_to_live)
        btn_sess_ref.clicked.connect(_refresh_sessions)
        btn_sess_up.clicked.connect(lambda: (do_sync(), _refresh_sessions()))
        # Capturas va DENTRO del rail de Análisis (grupo Datos), no como tab suelto.
        an_tabs.addTab(sess_w, "Capturas")
        an_rail.addItem("Capturas")
        _an_idx.append(an_tabs.indexOf(sess_w))
        an_tabs.currentChanged.connect(
            lambda i: _refresh_sessions() if an_tabs.tabText(i) == "Capturas" else None)

        # --- Tab LIVE: piel HTML embebida (híbrido web/campo) con datos en vivo ---
        # Se inserta como 2ª pestaña (después de Configuration). Si QtWebEngine no
        # está disponible, el app sigue funcionando sin esta vista (nunca crashea).
        try:
            from field_ui.web_skin import FieldSkin
            live_skin = FieldSkin()
            try:
                live_skin.view.page().renderProcessTerminated.connect(
                    lambda st_, code: _diag(f"WEBVIEW live renderer terminated status={st_} code={code}"))
            except Exception:  # noqa: BLE001
                pass
            tabs.insertTab(1, live_skin, "Live")
        except Exception as _le:  # noqa: BLE001
            live_skin = None
            print("Live skin no disponible (QtWebEngine?):", _le)

        def _live_machine_payload():
            """Tren + cojinetes + canales de la máquina CONFIGURADA (nada de muestra)."""
            st = _cfg.get("setup") or {}
            m = st.get("machine") or {}
            chans = st.get("channels") or []
            brg = {}
            lanes = []
            for c in chans:
                lab = str(c.get("point_label") or "").replace("_", "")
                if not lab:
                    continue
                lanes.append(lab)
                if c.get("sensor_type") == "keyphasor":
                    continue
                n = int(c.get("plane") or 0)
                if n > 0:
                    brg.setdefault(n, []).append(lab)
            # Y antes que X (convención Bently)
            _ord = lambda l: (0 if "Y" in l[1:3] else 1 if "X" in l[1:3] else 2, l)  # noqa: E731
            if not chans:          # máquina abierta desde archivo: los canales del agente
                for (_i, _c) in vib:
                    _n = _bearing_no(_c.name) or 0
                    lanes.append(_dn(_c.name))
                    if _n > 0:
                        brg.setdefault(_n, []).append(_dn(_c.name))
                if not m.get("name"):
                    m = {"name": args.machine or "", "rpm_nominal": 0}
            bearings = [{"name": f"Cojinete {n}", "sub": "/".join(sorted(v, key=_ord))}
                        for n, v in sorted(brg.items())]
            machines = [{"name": mm.get("name") or "", "bearings": int(mm.get("bearings") or 0)}
                        for mm in ((st.get("layout") or {}).get("machines") or [])]
            return {"name": m.get("name") or "", "rpm": m.get("rpm_nominal") or 0,
                    "machines": machines, "bearings": bearings, "lanes": lanes,
                    "idle": not act_stop.isEnabled()}

        def _live_machine_tick():
            if live_skin is None:
                return
            try:
                live_skin.push_machine(_live_machine_payload())
            except Exception:  # noqa: BLE001
                pass
        if live_skin is not None:
            _lm_timer = QtCore.QTimer(win)
            _lm_timer.timeout.connect(_live_machine_tick)
            _lm_timer.start(1000)
            win._lm_timer = _lm_timer

        # Auto-subida de pendientes (hilo de fondo; no congela la UI; no sube adquiriendo)
        # Solo capturas chicas (las grandes se suben a mano, eligiendo en «Subir») y UNA
        # subida a la vez: antes cada 60 s arrancaba otra en paralelo aunque la anterior
        # siguiera → la misma captura de cientos de MB subiendo varias veces por el enlace.
        _AUTO_MAX_MB = 60.0
        _auto_busy = {"on": False}

        def _rec_mb(d):
            try:
                return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) / 1e6
            except Exception:  # noqa: BLE001
                return 1e9

        def _auto_upload():
            if act_stop.isEnabled() or _auto_busy["on"] or not act_sync.isEnabled():
                return
            _auto_busy["on"] = True
            def _w():
                try:
                    from core.remote_monitoring.recorder import (_sb_client, list_recordings,
                                                                 is_synced, upload_recording)
                    if _sb_client() is None:
                        return
                    _pend = [m for m in list_recordings(_rec_folder())
                             if not is_synced(m["_dir"]) and _rec_mb(m["_dir"]) <= _AUTO_MAX_MB]
                    _did = any(upload_recording(m["_dir"]).get("ok") for m in _pend)
                    if _did:
                        QtCore.QTimer.singleShot(0, _refresh_sessions)
                except Exception:  # noqa: BLE001
                    pass
                finally:
                    _auto_busy["on"] = False
            threading.Thread(target=_w, daemon=True).start()
        _auto_timer = QtCore.QTimer(); _auto_timer.timeout.connect(_auto_upload)
        _auto_timer.start(60000)          # cada 60 s intenta subir pendientes
        win._auto_timer = _auto_timer

        # --- Puntos de color en las pestañas principales (sin emojis, familia WM) ---
        def _dot_icon(hexcol: str):
            pm = QtGui.QPixmap(12, 12); pm.fill(QtCore.Qt.transparent)
            _p = QtGui.QPainter(pm); _p.setRenderHint(QtGui.QPainter.Antialiasing)
            _p.setBrush(QtGui.QColor(hexcol)); _p.setPen(QtCore.Qt.NoPen)
            _p.drawEllipse(1, 1, 10, 10); _p.end()
            return QtGui.QIcon(pm)
        _dotcols = ["#2f6fb0", "#e08a1e", "#2fa36b", "#c0392b", "#7c5cbf", "#12467f", "#c99a1e"]
        for _ti in range(tabs.count()):
            tabs.setTabIcon(_ti, _dot_icon(_dotcols[_ti % len(_dotcols)]))
        tabs.setIconSize(QtCore.QSize(10, 10))

        # Auto-validar al abrir y al entrar a Monitoring → habilita Start si la config sirve
        def _revalidate(*_):
            try:
                _run_validation()
            except Exception:  # noqa: BLE001
                pass
        def _on_tab(*_):
            _t = tabs.tabText(tabs.currentIndex())
            # Toolbar contextual (opción a): Start/Stop/Save/Upload/Delete SOLO fuera de
            # Configuration (Monitoring + vistas de datos). Durante una adquisición se
            # mantienen visibles aunque vuelvas a Configuration (para poder dar Stop).
            _acquiring = act_stop.isEnabled()
            _reveal_data_actions(_acquiring or _t != "Configuration")
            if _t == "Monitoring":
                _revalidate()
            elif _t == "Capturas":
                _refresh_sessions()
        tabs.currentChanged.connect(_on_tab)
        _revalidate(); _refresh_sessions()

        win._agent = agent
        win._timer = timer
        # Si venimos de "Open saved session…": al terminar de armar la ventana (ya con los
        # canales del run), auto-reproducí la grabación → precarga Bode/Polar/Órbita/etc.
        _go_tab = pending.pop("tab", None)
        if _go_tab:
            for _ti in range(tabs.count()):
                if tabs.tabText(_ti) == _go_tab:
                    QtCore.QTimer.singleShot(300, lambda i=_ti: tabs.setCurrentIndex(i))
                    break
        _rpdir = pending.pop("replay", None)
        if _rpdir:
            QtCore.QTimer.singleShot(350, lambda d=_rpdir: _open_recording(d))
        return win

    _diag(f"APP start argv={sys.argv[1:]} start_machine={pending.get('path')!r} "
          f"start_cfg={'si' if pending.get('cfg') else 'no'}")
    cur = {"win": None}
    while True:
        if pending.get("path"):
            args.machine_file = pending["path"]; pending["path"] = None
            if cur["win"] is not None:
                pending["reuse_win"] = cur["win"]   # misma ventana, contenido nuevo
        import time as _tmb
        _tb0 = _tmb.time()
        _diag(f"BUILD start reuse={pending.get('reuse_win') is not None} "
              f"machine_file={getattr(args, 'machine_file', '')!r}")
        _w = _build_window()
        _diag(f"BUILD done {(_tmb.time() - _tb0):.2f}s")
        if pending.get("cfg") is None and cur["win"] is not None:
            _diag_upload()
        if os.environ.get("WM_DEV_SNAPSHOT"):
            print(f"DEV_BUILD {_tmb.time() - _tb0:.2f}s")
        # Punto decimal SIEMPRE: locale C + coma tecleada → punto al vuelo.
        _cloc = QtCore.QLocale(QtCore.QLocale.C)
        for _sp in _w.findChildren(QtWidgets.QAbstractSpinBox):
            _sp.setLocale(_cloc)
            _le = _sp.lineEdit()
            if _le is not None:
                def _mk(le):
                    def _f(txt):
                        if "," in txt:
                            pos = le.cursorPosition(); le.setText(txt.replace(",", ".")); le.setCursorPosition(pos)
                    return _f
                _le.textEdited.connect(_mk(_le))
        _old = cur["win"]; cur["win"] = _w
        _reused = _old is _w
        if not _reused:
            # Auto-ajuste a la pantalla donde se abre el software: maximiza en la pantalla
            # bajo el cursor (multi-monitor) y acota tamaño/mínimo al área disponible
            # (mini-PC de campo con pantalla chica no queda recortado).
            try:
                _scr = QtGui.QGuiApplication.screenAt(QtGui.QCursor.pos()) or app.primaryScreen()
                _ag = _scr.availableGeometry()
                _w.setMinimumSize(min(1024, _ag.width()), min(680, _ag.height()))
                _w.resize(min(1360, int(_ag.width() * 0.96)),
                          min(860, int(_ag.height() * 0.95)))
                _fg = _w.frameGeometry(); _fg.moveCenter(_ag.center()); _w.move(_fg.topLeft())
            except Exception:  # noqa: BLE001
                pass
            _w.showMaximized()
        else:
            _w.show()                    # misma ventana: conserva tamaño/posición/maximizado
        _spl = pending.pop("splash", None)

        def _reveal(spl=_spl):
            if spl is not None:
                try:
                    spl.close()
                except Exception:  # noqa: BLE001
                    pass
        QtCore.QTimer.singleShot(350 if _reused else 0, _reveal)
        app.exec()
        if not pending.get("path"):
            break
    try:
        cur["win"]._timer.stop(); cur["win"]._agent.stop()
    except Exception:
        pass
    if pending.get("exit_hard"):              # actualización: liberar el .exe YA
        os._exit(0)
    return 0


def _run_with_crashlog() -> int:
    """Corre main() y, si algo revienta al iniciar, guarda el traceback en un
    archivo junto al .exe y lo muestra en un diálogo (para diagnosticar en campo)."""
    try:
        return main()
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001
        import traceback
        base = os.path.dirname(sys.executable if getattr(sys, "frozen", False)
                               else os.path.abspath(__file__))
        logp = os.path.join(base, "watermelon_error.log")
        tb = traceback.format_exc()
        try:
            with open(logp, "a", encoding="utf-8") as f:
                f.write("\n==== startup error ====\n" + tb + "\n")
        except Exception:  # noqa: BLE001
            pass
        try:
            from PySide6 import QtWidgets
            _a = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
            QtWidgets.QMessageBox.critical(None, "Watermelon Rotordynamics — startup error",
                                           f"{tb}\n\nDetails saved to:\n{logp}")
        except Exception:  # noqa: BLE001
            print(tb)
        return 1


if __name__ == "__main__":
    sys.exit(_run_with_crashlog())
