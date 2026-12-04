"""
core/remote_monitoring/ni_stream_source.py — Fuente real NI (streaming)
=======================================================================

StreamSource sobre nidaqmx en modo CONTINUO. Corre SOLO en Windows/Linux
con NI-DAQmx instalado (el 9178 es USB). Import lazy → no rompe en Mac ni
en Cloud; solo falla al llamar start() sin driver.

Reusa las convenciones de core/modal/acq_backend:
  · _build_phys_channel: ChannelConfig → "cDAQ1Mod{slot}/ai{idx}"
  · IEPE  → add_ai_accel_chan (con sensitivity)
  · AC/DC → add_ai_voltage_chan (+ ai_coupling)

Hardware objetivo: cDAQ-9178 (8 slots) + N×NI-9234 (4ch IEPE 24-bit 51.2kHz).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from core.modal.acq_backend import _build_phys_channel, _nearest_valid_rate
from core.remote_monitoring.stream_source import StreamConfig, StreamSource


def phys_channel_for(chassis: str, ch, dev_names) -> str:
    """Canal físico del BNC. Usa '<chasis>Mod<slot>/ai<i>' si ese módulo existe; si
    el chasis tiene otro nombre en el driver (p. ej. 'cDAQ9185-1F2A3BMod1'), toma el
    ÚNICO dispositivo que termina en 'Mod<slot>'. Sin lista de dispositivos → nombre
    por defecto (el driver dará un error claro si no existe)."""
    default = _build_phys_channel(chassis, ch)
    names = list(dev_names or [])
    want = f"{chassis}Mod{ch.module_slot}"
    if not names or want in names:
        return default
    hits = [n for n in names if n.endswith(f"Mod{ch.module_slot}")]
    if len(hits) == 1:
        return f"{hits[0]}/ai{ch.channel_index}"
    return default


def _slot_of(name: str) -> int:
    import re
    m = re.search(r"Mod(\d+)$", name or "")
    return int(m.group(1)) if m else 0


def _bnc_span(slot: int) -> str:
    a = (slot - 1) * 4 + 1
    return f"BNC {a}–{a + 3}"


def module_fit_error(channels, dev_info: Dict[str, Dict[str, Any]], chassis: str) -> Optional[str]:
    """Revisa, ANTES de arrancar, que cada sensor esté en un módulo que lo puede
    medir. dev_info = {nombre_dispositivo: {"type": "NI 9234", "vmax": 5.0}}.
    Devuelve un mensaje claro (qué sonda, en qué BNC, qué módulo hay en cada
    ranura y a dónde moverla) o None si todo cabe."""
    if not dev_info:
        return None
    names = list(dev_info)
    bad = []
    for ch in channels:
        dev = phys_channel_for(chassis, ch, names).split("/")[0]
        info = dev_info.get(dev)
        if not info or not info.get("vmax"):
            continue
        if float(ch.voltage_range) > float(info["vmax"]) + 1e-6:
            bad.append((ch, dev, info))
    if not bad:
        return None
    big = sorted({(n, i["type"], i["vmax"]) for n, i in dev_info.items()
                  if i.get("vmax") and i["vmax"] >= max(float(c.voltage_range) for c, _, _ in bad)},
                 key=lambda t: _slot_of(t[0]))
    lines = []
    for ch, dev, info in bad:
        lines.append(f"• {ch.name.replace('_', '')} (BNC {ch.bnc_port}) necesita ±{ch.voltage_range:g} V "
                     f"(sonda de proximidad / keyphasor: gap DC ≈ −10 V), pero el BNC {ch.bnc_port} es "
                     f"{dev} = {info['type']} (máx ±{info['vmax']:g} V).")
    mods = " · ".join(f"{_bnc_span(_slot_of(n))} = {i['type']} (±{i['vmax']:g} V)"
                      for n, i in sorted(dev_info.items(), key=lambda kv: _slot_of(kv[0])) if _slot_of(n))
    fix = (f"Conecta esas sondas a {', '.join(_bnc_span(_slot_of(n)) + ' (' + t + ')' for n, t, _ in big)} "
           f"y cambia su BNC en Configuration → Sensors & layout." if big else
           "Ningún módulo del chasis soporta ese rango: las sondas de proximidad necesitan una NI 9229.")
    return ("Hay sensores conectados a un módulo que no los puede medir:\n" + "\n".join(lines) +
            f"\n\nMódulos del chasis: {mods}\n\n{fix}")


def _device_info() -> Dict[str, Dict[str, Any]]:
    """{dispositivo: {type, vmax}} desde el driver (vmax = mayor rango de voltaje AI)."""
    out: Dict[str, Dict[str, Any]] = {}
    try:
        from nidaqmx.system import System as _Sys
        for d in _Sys.local().devices:
            try:
                rngs = [abs(float(x)) for x in (d.ai_voltage_rngs or [])]
            except Exception:  # noqa: BLE001
                rngs = []
            try:
                pt = str(d.product_type)
            except Exception:  # noqa: BLE001
                pt = "?"
            out[d.name] = {"type": pt, "vmax": max(rngs) if rngs else 0.0}
    except Exception:  # noqa: BLE001
        pass
    return out


class NIStreamSource(StreamSource):
    """Streaming continuo desde el chasis NI vía nidaqmx.

    A diferencia de acq_backend._capture_oma (que graba a TDMS y termina),
    esta fuente NO tiene fin: read_block() se llama en loop desde el Agent.
    El buffer interno del driver (samps_per_chan grande) absorbe jitter
    entre lecturas para evitar overruns.
    """

    def __init__(self, config: StreamConfig, read_timeout_s: float = 10.0) -> None:
        super().__init__(config)
        self._task = None
        self._read_timeout_s = read_timeout_s

    def start(self) -> None:
        try:
            import nidaqmx
            from nidaqmx.constants import AcquisitionType, Coupling
        except ImportError as exc:  # noqa: F841
            raise ImportError(
                "nidaqmx no está instalado. NIStreamSource solo corre en el PC "
                "de sitio (Windows/Linux con NI-DAQmx). En Mac/dev usá "
                "SimulatedStreamSource."
            ) from exc

        cfg = self.config
        fs = _nearest_valid_rate(cfg.sample_rate_hz)
        chunk = cfg.block_samples

        dev_info = _device_info()
        dev_names = list(dev_info)
        _err = module_fit_error(cfg.channels, dev_info, cfg.chassis_name)
        if _err:
            raise RuntimeError(_err)
        task = nidaqmx.Task()
        try:
            for ch in cfg.channels:
                phys = phys_channel_for(cfg.chassis_name, ch, dev_names)
                coup = (ch.coupling or "").upper()
                if coup == "IEPE":
                    task.ai_channels.add_ai_accel_chan(
                        phys, sensitivity=ch.sensitivity_mv_per_eu,
                        max_val=ch.voltage_range, min_val=-ch.voltage_range,
                    )
                else:
                    vch = task.ai_channels.add_ai_voltage_chan(
                        phys, max_val=ch.voltage_range, min_val=-ch.voltage_range,
                    )
                    # Coupling AC/DC best-effort (el 9234 lo soporta;
                    # otros módulos pueden tenerlo fijo → ignora el error)
                    try:
                        vch.ai_coupling = Coupling.AC if coup == "AC" else Coupling.DC
                    except Exception:  # noqa: BLE001
                        pass

            task.timing.cfg_samp_clk_timing(
                rate=fs,
                sample_mode=AcquisitionType.CONTINUOUS,
                samps_per_chan=chunk * 4,  # buffer NI 4× el bloque → anti-overrun
            )
            task.start()
        except Exception:
            try:
                task.close()
            except Exception:  # noqa: BLE001
                pass
            raise

        self._task = task
        # fs REAL del hardware: el módulo delta-sigma (9229/9234) coerce el rate pedido
        # al que realmente puede generar (fM/256/n); en un chasis con módulos mezclados
        # 5120 puede caer en 51200/9≈5689. Si no lo leemos de vuelta, rpm/Bode/frecuencias
        # quedan ~10% corridas. samp_clk_rate = la tasa efectiva del reloj de muestreo.
        _fs_real = float(fs)
        try:
            _r = float(task.timing.samp_clk_rate)
            # SANITY: aceptar el readback solo si es cercano al pedido (0.5×..2×). Si el
            # driver devuelve un valor absurdo (0, 1, o la tasa de otro reloj), quedarse
            # con el rate válido calculado — si no, sample_rate_hz se corrompe y
            # snapshot(2 s) pide muy pocas muestras → la UI no muestra NADA.
            if 0.5 * fs <= _r <= 2.0 * fs:
                _fs_real = _r
        except Exception:  # noqa: BLE001
            pass
        self.config.sample_rate_hz = _fs_real
        self._running = True

    def read_block(self) -> np.ndarray:
        if not self._running or self._task is None:
            raise RuntimeError("NIStreamSource no está corriendo (llama start())")
        n = self.config.block_samples
        data = self._task.read(number_of_samples_per_channel=n,
                               timeout=self._read_timeout_s)
        # nidaqmx devuelve lista-de-listas (multi-canal) o lista plana (1 canal)
        arr = np.asarray(data, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        return arr

    def stop(self) -> None:
        self._running = False
        if self._task is not None:
            try:
                self._task.stop()
            except Exception:  # noqa: BLE001
                pass
            try:
                self._task.close()
            except Exception:  # noqa: BLE001
                pass
            self._task = None
