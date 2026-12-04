"""
pages/02_Analysis.py — Workspace ÚNICO de análisis (Fase 2).
================================================================

Clase ADRE/System1: INGESTA + ANÁLISIS en un solo lugar. Subes uno o varios CSV
(System1 exporta 1 canal por archivo → se emparejan X/Y por cojinete), eliges
canal/cojinete y navegas las VISTAS con un segmented control, sin recargar el
dato (vive en session_state).

Vistas de UNA captura (CSV manual): Waveform · Espectro · Órbita · Shaft Centerline.
Vistas de BARRIDO/HISTÓRICO (run-up / varias capturas): Polar · Bode · Trends →
se avisan (requieren fuente de sweep/historial, no una sola captura).
"""
from __future__ import annotations

import re

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.auth import require_login, render_user_menu

st.set_page_config(page_title="Watermelon System | Rotodinámica", layout="wide",
                   initial_sidebar_state="collapsed")
require_login()
render_user_menu()

from core.analysis.model import AnalysisRecord, build_record
from core.ui_industrial import inject_industrial_css
from core.ui_theme import apply_watermelon_page_style, page_header

apply_watermelon_page_style()
inject_industrial_css()
page_header("Rotodinámica", "Análisis de vibración · todas las vistas en un solo lugar")

SS = st.session_state
_NAVY = "#12305e"
_AMBER = "#e8890c"
_STEEL = "#274b7d"
_NOBAR = {"displayModeBar": False}   # oculta la modebar de Plotly (barra fea de Streamlit)


@st.cache_data(show_spinner=False)
def _record_from(payload) -> AnalysisRecord:
    # payload = [(name, bytes), ...] para que el cache sea estable
    class _F:
        def __init__(self, n, b): self.name = n; self._b = b
        def getvalue(self): return self._b
    return build_record([_F(n, b) for n, b in payload])


@st.cache_data(ttl=60, show_spinner=False)
def _field_caps():
    """Capturas del maletín (app de campo) en la nube, más recientes primero."""
    from core.remote_monitoring.recorder import cloud_recordings_all
    return cloud_recordings_all(limit=80)


@st.cache_data(ttl=3600, show_spinner=False)
def _field_dir(instance_id, rec_id):
    from core.remote_monitoring.recorder import download_recording
    return download_recording(instance_id, rec_id)


@st.cache_data(ttl=3600, show_spinner=False)
def _field_timeline(rec_dir):
    from core.analysis.field_capture import timeline
    return timeline(rec_dir)


@st.cache_data(ttl=3600, show_spinner=False, max_entries=12)
def _field_cascade(rec_dir, label):
    from core.analysis.field_capture import cascade
    return cascade(rec_dir, label)


@st.cache_data(ttl=3600, show_spinner=False, max_entries=12)
def _field_subsync(rec_dir, label):
    from core.analysis.field_capture import steady_subsync
    return steady_subsync(rec_dir, label)


@st.cache_data(ttl=3600, show_spinner=False, max_entries=24)
def _field_record(rec_dir, t_s):
    from core.analysis.field_capture import build
    return build(rec_dir, t_s=t_s)


@st.cache_data(ttl=120, show_spinner=False)
def _list_assets():
    from core.instance_state import get_instance, list_reportable_instances
    out = []
    for r in (list_reportable_instances() or []):
        iid = r.get("instance_id") if isinstance(r, dict) else getattr(r, "instance_id", "")
        if not iid:
            continue
        tag = (r.get("tag") if isinstance(r, dict) else getattr(r, "tag", "")) or ""
        if not tag:
            try:
                tag = getattr(get_instance(iid), "tag", "") or iid
            except Exception:  # noqa: BLE001
                tag = iid
        out.append((iid, tag))
    return out


@st.cache_data(ttl=90, show_spinner=False)
def _list_caps(iid):
    from core.dynamic_raw import list_captures
    return list_captures(iid) or []


@st.cache_data(ttl=600, show_spinner=False)
def _rec_history(label, keys):
    from core.analysis.model import record_from_history
    return record_from_history(label, list(keys))


@st.cache_data(ttl=600, show_spinner=False)
def _trend(caps_tuple, point, metric, axis="X", limit=800):
    from core.analysis.model import trend_series
    caps = [{"point": p, "day": d, "time": t, "key": k}
            for p, d, t, k in caps_tuple]
    return trend_series(caps, point, metric, axis=axis, limit=limit)


@st.cache_data(ttl=600, show_spinner=False)
def _spectra(caps_tuple, limit=24):
    from core.analysis.model import spectra_series
    caps = [{"point": p, "day": d, "time": t, "key": k}
            for p, d, t, k in caps_tuple]
    return spectra_series(caps, limit=limit)


@st.cache_data(ttl=300, show_spinner=False)
def _inst_cfg(iid):
    """Config de setpoints de la máquina: (sensors_map, alert_level, danger_level,
    setpoint_unit). Para dar PRIORIDAD a lo configurado sobre la norma ISO."""
    if not iid:
        return [], 0.0, 0.0, ""
    try:
        from core.instance_state import get_instance
        inst = get_instance(iid)
        return (list(getattr(inst, "sensors", []) or []),
                float(getattr(inst, "alert_level", 0.0) or 0.0),
                float(getattr(inst, "danger_level", 0.0) or 0.0),
                (getattr(inst, "setpoint_unit", "") or "").strip())
    except Exception:  # noqa: BLE001
        return [], 0.0, 0.0, ""


# Reutiliza los MOTORES de norma ya validados (core.diagnostics / core.rotordynamics):
# ISO 20816-2 zona A/B/C/D, críticas con Q, margen API 684.
_ISO = {"A": "#1f9d55", "B": "#84cc16", "C": "#e8890c", "D": "#dc3545", "—": "#8090a6"}


def _bin_sweep(rpm, amp, phase, nbins: int = 150):
    """Barrido de MUCHAS muestras (una por vuelta: miles) → ≤ nbins puntos por banda
    de rpm con promedio VECTORIAL (amplitud y fase coherentes). El detector de
    críticas trataba el ruido vuelta a vuelta como resonancias (27 «críticas» con
    Q de 40 en el rotor kit); la curva dibujada no cambia, solo el diagnóstico."""
    r, a, p = (np.asarray(x, float) for x in (rpm, amp, phase))
    m = np.isfinite(r) & np.isfinite(a) & np.isfinite(p)
    r, a, p = r[m], a[m], p[m]
    if r.size <= nbins * 2:
        return r, a, p
    edges = np.linspace(r.min(), r.max(), nbins + 1)
    idx = np.clip(np.digitize(r, edges) - 1, 0, nbins - 1)
    z = a * np.exp(-1j * np.radians(p))
    cnt = np.bincount(idx, minlength=nbins)
    zs = np.bincount(idx, weights=z.real, minlength=nbins) + 1j * np.bincount(idx, weights=z.imag, minlength=nbins)
    rs = np.bincount(idx, weights=r, minlength=nbins)
    ok = cnt > 0
    zm, rm = zs[ok] / cnt[ok], rs[ok] / cnt[ok]
    return rm, np.abs(zm), (-np.degrees(np.angle(zm))) % 360.0


def _forward_heavy(sw, sweeps, angx, angy, ccw, rpms):
    """Punto alto/pesado desde el vector FORWARD 1X del par Y+X (independiente de
    la anisotropía: con órbita plana cada sonda sola estima un ángulo distinto).

    sw: barrido mostrado (p.ej. «1YD 1X»); busca el hermano del otro eje. angx/angy:
    sondas desde el tope (X lado R, Y lado L, Machines). ccw: giro de la máquina.
    rpms: velocidades donde evaluar. Devuelve [(fase_en_el_marco_de_sw, |F| 0-pk)]
    o None. Marco físico: β horario desde el tope; sonda p en θp (X=+angx, Y=−angy).
    Sonda: V_p = A·e^{−iφ}. Desplazamiento w(t)=F·e^{isωt}+B·e^{−isωt} (s=+1 giro
    horario). Lectura: s=+1 → V=F·e^{−iθ}+conj(B)·e^{iθ}; s=−1 → V=conj(F)·e^{iθ}+B·e^{−iθ}.
    """
    import re as _rf
    lab = str(getattr(sw, "label", "") or "").upper()
    m = _rf.match(r"\s*(\d+)\s*([XY])", lab)
    if not m or "2X" in lab.replace(m.group(0), "", 1):
        return None
    bn, ax = m.group(1), m.group(2)
    oth = "Y" if ax == "X" else "X"
    sib = next((w for w in (sweeps or [])
                if _rf.match(rf"\s*{bn}\s*{oth}", str(w.label or "").upper())
                and "2X" not in str(w.label or "").upper()[2:]), None)
    if sib is None:
        return None
    th = {"X": float(angx), "Y": -float(angy)}          # grados, horario desde el tope

    def _vecs(w):
        r = np.asarray(w.rpm, float)
        thr = float(np.nanmin(r) + 0.05 * (np.nanmax(r) - np.nanmin(r)))
        ac, pc, *_ = _runout_comp(r, w.amp, w.phase, thr)
        return r, np.asarray(ac, float) * np.exp(-1j * np.radians(np.asarray(pc, float)))

    def _at(r, z, rp):
        b = np.isfinite(r) & np.isfinite(z) & (np.abs(r - rp) <= max(0.02 * rp, 30.0))
        if b.sum() >= 3:
            return complex(np.mean(z[b]))
        o = np.argsort(r)
        if not (r[o][0] <= rp <= r[o][-1]):
            return None
        return complex(np.interp(rp, r[o], z[o].real), np.interp(rp, r[o], z[o].imag))

    from core.rotordynamics import forward_1x_highspot, phase_in_probe_frame
    r1, z1 = _vecs(sw)
    r2, z2 = _vecs(sib)
    t1, t2 = th[ax], th[oth]
    out = []
    for rp in rpms:
        v1, v2 = _at(r1, z1, rp), _at(r2, z2, rp)
        if v1 is None or v2 is None:
            return None
        beta, fmag = forward_1x_highspot(v1, v2, t1, t2, ccw)
        out.append((phase_in_probe_frame(beta, t1, ccw), fmag))
    return out


def _first_critical(sweeps) -> float:
    """1ª crítica de la corrida (la más baja entre los planos 1X): por plano, la
    crítica más prominente del barrido compensado y promediado por bandas."""
    from core.rotordynamics import detect_critical_speeds as _dcs1
    best = []
    for w in (sweeps or []):
        try:
            if "2X" in (getattr(w, "label", "") or "").upper():
                continue
            r = np.asarray(w.rpm, float)
            thr = float(r.min() + 0.05 * (r.max() - r.min()))
            ac, pc, *_ = _runout_comp(r, w.amp, w.phase, thr)
            rb, ab, pb = _bin_sweep(r, ac, pc)
            cs = [c for c in _dcs1(rpm=rb, amp=ab, phase=pb, measure_raw=rb.size < r.size,
                                   raw=(r, ac, pc) if rb.size < r.size else None)
                  if np.isfinite(c.q_factor) and 0 < c.q_factor <= 25]
            if cs:
                best.append(float(max(cs, key=lambda c: c.amp_peak).rpm))
        except Exception:  # noqa: BLE001
            continue
    return min(best) if best else 0.0


@st.cache_data(ttl=600, show_spinner=False)
def _sweep_diag(rpm_t, amp_t, phase_t, op_rpm, group, mtype, unit, label):
    from core.diagnostics import build_polar_diagnostics_rotordyn
    _rb, _ab, _pb = _bin_sweep(rpm_t, amp_t, phase_t)
    d = build_polar_diagnostics_rotordyn(
        rpm=_rb, amp=_ab,
        phase=_pb, operating_rpm=float(op_rpm),
        machine_group=group, amp_unit=unit, measurement_type=mtype,
        analysis_label=label,
        # barrido por vuelta ya promediado en bandas → pico y Q sobre la curva real
        critical_measure_raw=len(_rb) < len(rpm_t),
        critical_raw=(rpm_t, amp_t, phase_t) if len(_rb) < len(rpm_t) else None)
    # Los límites ISO del diagnóstico vienen en µm pp; Bode/Polar los DIBUJAN sobre
    # la data en su unidad medida → en mil pp quedaban 25.4× fuera de escala.
    if "mil" in str(unit).lower():
        st_ = dict(d.get("structured", {}) or {})
        for k in ("iso_boundary_AB", "iso_boundary_BC", "iso_boundary_CD"):
            if st_.get(k):
                st_[k] = float(st_[k]) / 25.4
        d = {**d, "structured": st_}
    return d


def _diag_panel(diag, zone, zc):
    # Norma: la de la máquina en Machines. Sin norma configurada (p.ej. un rotor kit /
    # banco de pruebas) las zonas ISO 20816-2 y márgenes API 684 son solo REFERENCIA.
    try:
        from core.rd_figures import config_setup as _cfgs
        _ms = _cfgs(cur_iid) if cur_iid else None
        _norm = (getattr(getattr(_ms, "machine", None), "iso_norm", "") or "").strip() if _ms else ""
        if _ms is not None and not _norm:
            st.caption("⬤ Esta máquina no tiene norma configurada en Machines: la zona ISO 20816-2 "
                       "(turbinas > 40 MW) y los márgenes API 684 de abajo son solo una referencia.")
    except Exception:  # noqa: BLE001
        pass
    s = diag.get("structured", {})
    crits = s.get("criticals", [])
    crit_html = ""
    if crits:
        rows = "".join(
            f"<tr><td>{c['rpm']:.0f}</td><td>{c.get('q_factor',0):.1f}</td>"
            f"<td>{c.get('api684_actual_margin_pct',0):.0f}%</td>"
            f"<td style='color:{'#1f9d55' if c.get('api684_compliant') else '#dc3545'}'>"
            f"{c.get('api684_zone','—')}</td></tr>" for c in crits)
        crit_html = ("<table style='width:100%;font:12px IBM Plex Mono;margin-top:6px;border-collapse:collapse'>"
                     "<tr style='color:#8090a6'><td>Crítica rpm</td><td>Q</td>"
                     "<td>Margen API684</td><td>Zona</td></tr>" + rows + "</table>")
    st.markdown(
        f"<div style='border-left:4px solid {zc};background:#f8fafc;border:1px solid #e2e8f2;"
        f"border-radius:8px;padding:11px 15px;margin-top:10px'>"
        f"<span style='background:{zc};color:#fff;border-radius:6px;padding:2px 9px;"
        f"font:700 11px IBM Plex Mono;'>ISO 20816-2 · Zona {zone}</span>  "
        f"<b style='font-size:13px'>{diag.get('headline','')}</b>"
        f"<div style='color:#3a4c66;font-size:12.5px;margin-top:5px'>{diag.get('detail','')}</div>"
        f"<div style='color:#0b1f3a;font-size:12.5px;margin-top:4px'><b>Acción:</b> {diag.get('action','')}</div>"
        f"{crit_html}</div>", unsafe_allow_html=True)


# =========================================================
# 1) FUENTE — histórico automático (Supabase) o CSV manual
# =========================================================
_SRC_ONLINE, _SRC_WM, _SRC_CSV = "Monitoreo en línea", "Mediciones Watermelon", "Importar CSV"
src = (st.segmented_control("Fuente de datos", [_SRC_ONLINE, _SRC_WM, _SRC_CSV],
                            default=_SRC_ONLINE, selection_mode="single", key="an_src2")
       or SS.get("an_src2") or _SRC_ONLINE)
_DATA_SRC = src            # `src` se reutiliza más abajo en otras vistas → copia estable
rec: AnalysisRecord | None = None
hist_caps = None          # capturas del histórico (para Trends, solo en modo histórico)
cur_iid = None            # instance_id activo (modo histórico) → setpoints configurados
cur_asset = ""            # nombre del activo (para el nombre del archivo descargado)

if src == _SRC_ONLINE:
    assets = _list_assets()
    if not assets:
        st.info("No hay activos disponibles.")
        st.stop()
    tags = [t for _i, t in assets]
    c0, c1 = st.columns([1, 2])
    with c0:
        tsel = st.selectbox("Activo", tags, key="an_asset")
        iid = assets[tags.index(tsel)][0]
        cur_iid = iid
        cur_asset = tsel
    caps = _list_caps(iid)
    if not caps:
        st.info(f"**{tsel}** aún no tiene onda cruda en el histórico. El colector "
                "automático la sube; en cuanto llegue, aparece aquí.")
        st.stop()
    hist_caps = caps                       # para la vista Trends
    from core.analysis.model import session_stamps
    sessions = session_stamps(caps)        # [(label, [keys]), …] reciente primero
    labels = [s[0] for s in sessions]
    with c1:
        lsel = st.selectbox("Captura (sesión de export)", labels, key="an_stamp")
    _, keys = sessions[labels.index(lsel)]
    with st.spinner("Cargando captura del histórico…"):
        rec = _rec_history(lsel, tuple(keys))
elif src == _SRC_WM:
    # Mediciones tomadas con Watermelon Rotordynamics (adquisición propia, NI).
    # Retención del disco del servidor: las descargadas se borran a los N días.
    if not SS.get("_fc_retention_done"):
        SS["_fc_retention_done"] = True
        try:
            import os as _os
            from core.remote_monitoring.recorder import purge_old_recordings
            purge_old_recordings(any_recording=bool(_os.environ.get("WM_PERSIST_DIR")))
        except Exception:  # noqa: BLE001
            pass
    _fcaps = [r for r in (_field_caps() or []) if (r.get("duration_s") or 0) > 0]
    if not _fcaps:
        st.info("Aún no hay mediciones de Watermelon Rotordynamics en la nube. En la app: "
                "**Iniciar → Detener → Guardar → Subir**.")
        st.stop()
    import datetime as _dtf

    def _fc_when(r):
        try:
            from core.analysis.field_capture import local_time
            return local_time(float(r.get("started") or 0))      # hora de planta
        except Exception:  # noqa: BLE001
            return None

    def _fc_lbl(r):
        w = _fc_when(r)
        return (f"{r.get('machine') or r.get('instance_id')}  ·  "
                f"{w:%d %b %Y · %H:%M}  ·  {float(r.get('duration_s') or 0):.0f} s" if w else
                f"{r.get('machine') or r.get('instance_id')}")
    _fl = [_fc_lbl(r) for r in _fcaps]
    _fsel = st.selectbox("Medición", _fl, key="an_fcap")
    _fr = _fcaps[_fl.index(_fsel)]
    cur_iid = _fr.get("instance_id") or None
    cur_asset = _fr.get("machine") or _fr.get("instance_id") or ""
    with st.spinner("Descargando la medición…"):
        _fdir = _field_dir(_fr.get("instance_id", ""), _fr.get("rec_id", ""))
    if not _fdir:
        st.error("No se pudo descargar la medición de la nube.")
        st.stop()
    _tl = _field_timeline(_fdir)
    _ti = None
    _rpm_t, _t_t = np.asarray(_tl["rpm"], float), np.asarray(_tl["t"], float)
    if _rpm_t.size:
        # Tipo de corrida (System1: eventos Arranque / Parada / Estable)
        # Extremos = últimas ~0.5 % de muestras: el timeline va por VUELTA, y una parada
        # rápida son pocas vueltas (09:32: 1 240 de 27 496) → con 10 % caía en el estable.
        _n = max(3, _rpm_t.size // 200)
        _r0, _r1, _rmax = float(np.median(_rpm_t[:_n])), float(np.median(_rpm_t[-_n:])), float(_rpm_t.max())
        _evt = ("Arranque" if _r0 < 0.5 * _rmax <= _r1 else
                "Parada" if _r1 < 0.5 * _rmax <= _r0 else "Estado estable")
        # Estable = ≥ 98 % del máximo robusto; arranque + parada en un solo registro.
        _rrob = float(np.nanpercentile(_rpm_t, 99.5))
        _sti = np.flatnonzero(_rpm_t >= 0.98 * _rrob)
        _ts0 = float(_t_t[_sti[0]]) if _sti.size else float(_t_t[-1])
        _ts1 = float(_t_t[_sti[-1]]) if _sti.size else float(_t_t[-1])
        if _evt == "Estado estable" and _r0 < 0.5 * _rmax and _r1 < 0.5 * _rmax and _sti.size:
            _evt = "Arranque + parada"
        _tmov = _t_t[_rpm_t > 0.02 * _rrob] if _rpm_t.size else _t_t
        _tg0 = float(_tmov[0]) if _tmov.size else float(_t_t[0])
        _tg1 = float(_tmov[-1]) if _tmov.size else float(_t_t[-1])
        _dur_chips = []
        if _evt in ("Arranque", "Arranque + parada"):
            _dur_chips.append(f"subida {max(_ts0 - _tg0, 0):.0f} s")
        if _sti.size:
            _dst = _ts1 - _ts0
            _dur_chips.append(f"estable {_dst / 60:.1f} min" if _dst >= 90 else f"estable {_dst:.0f} s")
        if _evt in ("Parada", "Arranque + parada"):
            _dur_chips.append(f"parada {max(_tg1 - _ts1, 0):.0f} s")
        _chs = []
        try:
            from core.analysis.field_capture import manifest_summary, disp_name, _is_kph
            _man = manifest_summary(_fdir)
            _chs = [disp_name(c.get("name", "")) for c in _man.get("channels", []) if not _is_kph(c)]
            _chs.sort(key=lambda n: (re.sub(r"\D.*", "", n) or "9", 0 if "Y" in n else 1, n))
            _fsr = float(_man.get("sample_rate_hz") or _man.get("fs") or 0)
        except Exception:  # noqa: BLE001
            _fsr = 0.0
        _w = _fc_when(_fr)
        _chip = ("display:inline-block;margin:0 8px 6px 0;padding:4px 11px;border-radius:999px;"
                 "background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.16);"
                 "font:600 12px 'IBM Plex Mono',monospace;color:#dbe7f7")
        st.markdown(
            "<div style='margin:6px 0 2px;padding:18px 22px;border-radius:14px;"
            "background:linear-gradient(135deg,#0f2747 0%,#12305e 60%,#173c72 100%);"
            "box-shadow:0 8px 24px rgba(15,39,71,.18);color:#eaf1fb'>"
            "<div style='font:700 11px IBM Plex Mono,monospace;letter-spacing:3px;color:#e8a54b'>"
            f"MEDICIÓN WATERMELON · {_evt.upper()}</div>"
            f"<div style='font:700 22px IBM Plex Sans,sans-serif;margin:6px 0 10px'>{cur_asset}</div>"
            f"<span style='{_chip}'>{(_w.strftime('%d %b %Y · %H:%M') if _w else '—')}</span>"
            f"<span style='{_chip}'>{float(_fr.get('duration_s') or 0):.0f} s</span>"
            f"<span style='{_chip}'>{_rpm_t.min():,.0f} → {_rmax:,.0f} rpm</span>"
            + (f"<span style='{_chip}'>{_fsr:,.0f} muestras/s</span>" if _fsr else "")
            + (f"<span style='{_chip}'>{' · '.join(_chs)}</span>" if _chs else "")
            + (f"<br><span style='{_chip}'>{' · '.join(_dur_chips)}</span>" if _dur_chips else "")
            + "</div>", unsafe_allow_html=True)
        # ---- Navegador de muestras (System1: «vincular cursores a muestras») ----
        # El paso SOLO decide qué muestras recorren los botones (onda, espectro,
        # órbita, tabular). Bode / Polar / Shaft Centerline usan todas las vueltas.
        from core.analysis.field_capture import nav_samples as _nav_samples
        _STEPS = {"Cada 100 rpm · estable cada 2 s": (100.0, 2.0),
                  "Cada 50 rpm · estable cada 1 s": (50.0, 1.0),
                  "Cada vuelta": (0.0, 0.0)}
        _nk = f"nav::{_fr.get('rec_id')}"
        _n1, _n2, _n3, _n4, _n5, _n6, _n7 = st.columns([0.55, 0.55, 0.55, 0.55, 1.25, 3.2, 2.3],
                                                       vertical_alignment="center")
        with _n7:
            _stp = st.selectbox("Paso", list(_STEPS), key="nav_step", label_visibility="collapsed")
        _NAV = _nav_samples(_t_t, _rpm_t, *_STEPS[_stp])
        if SS.get("_nav_sig") != (_nk, _stp):    # medición/paso nuevo → mitad del estado estable
            SS["_nav_sig"] = (_nk, _stp)
            # La última muestra de un arranque + parada es el rotor casi detenido:
            # órbita/espectro/onda deben abrir con la máquina operando.
            _tmid = 0.5 * (_ts0 + _ts1) if _sti.size else None
            SS["nav_i"] = (int(np.argmin([abs(t_ - _tmid) for t_, _r in _NAV]))
                           if (_tmid is not None and _NAV) else len(_NAV) - 1)
            SS["nav_play"] = False
        _go = SS.pop("nav_goto_rpm", None)                     # clic en el Bode → muestra más cercana
        if _go is not None and _NAV:
            SS["nav_i"] = int(np.argmin([abs(r_ - _go) for _t0, r_ in _NAV]))
            SS["nav_play"] = False
        _ni = int(min(max(SS.get("nav_i", len(_NAV) - 1), 0), len(_NAV) - 1))

        def _nav_set(k):
            SS["nav_i"] = int(min(max(k, 0), len(_NAV) - 1))
            SS["nav_play"] = False
        _n1.button("⏮", key="nav_first", help="Primera muestra", on_click=_nav_set, args=(0,),
                   use_container_width=True)
        _n2.button("◀", key="nav_prev", help="Muestra anterior", on_click=_nav_set, args=(_ni - 1,),
                   use_container_width=True)
        _n3.button("▶", key="nav_next", help="Muestra siguiente", on_click=_nav_set, args=(_ni + 1,),
                   use_container_width=True)
        _n4.button("⏭", key="nav_last", help="Última muestra", on_click=_nav_set,
                   args=(len(_NAV) - 1,), use_container_width=True)

        def _nav_toggle():
            _on = not SS.get("nav_play", False)
            if _on and SS.get("nav_i", 0) >= len(_NAV) - 1:
                SS["nav_i"] = 0
            SS["nav_play"] = _on
        _n5.button("❚❚ Pausa" if SS.get("nav_play") else "▶ Reproducir", key="nav_play_btn",
                   type="primary", on_click=_nav_toggle, use_container_width=True)
        _ti, _rpm_i = _NAV[_ni]
        SS["_nav_cur_rpm"] = float(_rpm_i)
        if _evt == "Arranque + parada":
            _evt_i = ("Arranque" if _ti < _ts0 else "Parada" if _ti > _ts1 else "Estado estable")
        else:
            _evt_i = "Arranque" if (_evt == "Arranque" and _rpm_i < 0.97 * _rmax) else (
                "Parada" if (_evt == "Parada" and _rpm_i < 0.97 * _rmax) else "Estado estable")
        _n6.markdown(
            f"<div style='font:600 15px IBM Plex Mono,monospace;color:#0b1f3a'>Muestra {_ni + 1} de "
            f"{len(_NAV)} · {_rpm_i:,.0f} rpm · {_ti:.1f} s</div>"
            f"<div style='font-size:12.5px;color:#5a6b82'>{_evt_i} · Bode, Polar y Shaft "
            f"Centerline usan todas las vueltas ({_rpm_t.size:,})</div>", unsafe_allow_html=True)
        _k = int(np.argmin(np.abs(_t_t - _ti)))
        # Mini tendencia de velocidad: perfil + una rayita por muestra + la actual
        _st = max(1, _rpm_t.size // 1500)
        _mf = go.Figure()
        _mf.add_trace(go.Scatter(x=_t_t[::_st], y=_rpm_t[::_st], mode="lines",
                                 line=dict(color="#12305e", width=1.8), fill="tozeroy",
                                 fillcolor="rgba(18,48,94,.10)",
                                 hovertemplate="%{x:.1f} s · %{y:,.0f} rpm<extra></extra>"))
        if len(_NAV) <= 400:
            _mf.add_trace(go.Scatter(x=[n_[0] for n_ in _NAV], y=[0] * len(_NAV), mode="markers",
                                     marker=dict(symbol="line-ns-open", size=8, color="#8090a6"),
                                     hoverinfo="skip"))
        _mf.add_vline(x=float(_ti), line=dict(color="#e8890c", width=2))
        _mf.add_trace(go.Scatter(x=[float(_ti)], y=[float(_rpm_i)], mode="markers+text",
                                 marker=dict(size=10, color="#e8890c", line=dict(color="white", width=2)),
                                 text=[f"  {_rpm_i:,.0f} rpm"], textposition="middle right",
                                 textfont=dict(family="IBM Plex Mono", size=12, color="#b45309"),
                                 hoverinfo="skip"))
        _mf.update_layout(template="plotly_white", height=170, showlegend=False,
                          margin=dict(l=50, r=20, t=8, b=30),
                          xaxis=dict(title="", ticksuffix=" s", showgrid=False),
                          yaxis=dict(title="rpm", gridcolor="rgba(120,140,170,.15)", rangemode="tozero"))
        st.plotly_chart(_mf, use_container_width=True, config=_NOBAR)
    else:
        st.caption("Sin keyphasor en la medición: solo onda y espectro (sin Bode/Polar).")
    with st.spinner("Procesando la medición…"):
        rec = _field_record(_fdir, _ti)
else:
    ups = st.file_uploader(
        "Registro CSV importado (uno o varios canales)", type=["csv"],
        accept_multiple_files=True,
        help="CSV de onda cruda por canal (1yd.csv, 1xd.csv…) o CSV de barrido "
             "Bode/Polar. Sube el par X/Y de un cojinete para ver la órbita.")
    if ups:
        SS["an_payload"] = [(f.name, f.getvalue()) for f in ups]
    payload = SS.get("an_payload")
    if not payload:
        st.info("Sube uno o varios CSV para empezar. Con el **par X/Y** de un cojinete "
                "se habilita la órbita y el shaft centerline.")
        st.stop()
    rec = _record_from(payload)

def _yx_key(label, bearing="", axis=""):
    """Orden Bently/System1: por cojinete y dentro de él Y antes que X (Y = CH1)."""
    from core.analysis.model import _bearing_axis
    b, a = (bearing, axis) if (bearing or axis) else _bearing_axis(label or "")
    try:
        bn = int(b)
    except (TypeError, ValueError):
        bn = 999
    return (bn, {"Y": 0, "X": 1}.get((a or "").upper(), 2), label or "")


if rec is not None:
    rec.channels.sort(key=lambda c: _yx_key(c.label, c.bearing, c.axis))
    rec.bearings.sort(key=lambda b: _yx_key(b.y.label if b.y else b.name))
    for _b in rec.bearings:
        if _b.x is not None and _b.y is not None:
            _b.name = f"{_b.y.label}/{_b.x.label}"
    rec.sweeps.sort(key=lambda w: _yx_key(w.label))
    rec.trends.sort(key=lambda t: (_yx_key(t.label, t.bearing, t.axis)[:2],
                                   {"Direct": 0, "1X": 1, "1X fase": 2, "2X": 3}.get(t.variable or "", 4), t.label))

if rec is None or (not rec.channels and not rec.sweeps and not rec.trends):
    st.warning("No se pudo cargar ningún canal, barrido ni tendencia. "
               "¿Formato / captura correctos?")
    st.stop()
if not rec.channels and rec.sweeps:
    st.info(f"Cargaste {len(rec.sweeps)} barrido(s) de Bode/Polar (sin onda cruda). "
            "Usá las vistas **Bode** y **Polar**; las demás necesitan el CSV de onda.")
if not rec.channels and not rec.sweeps and rec.trends:
    st.info(f"Cargaste {len(rec.trends)} tendencia(s) de alta tasa. "
            "Andá a la vista **Tendencias** para verlas con eje de tiempo.")

_rpm = rec.rpm
cur_asset = cur_asset or rec.name or "CSV"
import datetime as _dt0
_fecha = (rec.name.split()[0] if rec.name and rec.name[:4].isdigit()
          else _dt0.date.today().isoformat())


def _vfile(view_name):
    """Nombre de archivo para descargar una vista: '<Vista> <máquina> <fecha>.png'."""
    return f"{view_name} {cur_asset} {_fecha}.png"


# ---- Setpoints de la máquina (compartido Tabular + Tendencias) ----
_sensors_map, _m_alert, _m_danger, _m_unit = _inst_cfg(cur_iid)


def _sp_tok(s):
    m = re.search(r"(\d+)\s*([XYZ])\s*([A-Z]?)",
                  (s or "").upper().replace(" ", "").replace("_", ""))
    return (m.group(1), m.group(2), m.group(3)) if m else None


_SP_LUT = {}
for _s in (_sensors_map or []):
    _t = _sp_tok(_s.get("csv_match_pattern", ""))
    _a = float(_s.get("alarm", 0.0) or 0.0)
    _d = float(_s.get("danger", 0.0) or 0.0)
    if _t and _a > 0 and _d > 0:
        _SP_LUT[_t] = (_a, _d, str(_s.get("unit_native", "") or ""))


def _ch_setpoint(ch):
    """(alarma, danger, unidad) configurado de un Channel, por token coj/eje/letra."""
    if ch.axis in ("X", "Y", "Z"):
        for _l in ("D", "A", "V", ""):
            if (ch.bearing, ch.axis, _l) in _SP_LUT:
                return _SP_LUT[(ch.bearing, ch.axis, _l)]
        return None
    k = _sp_tok(ch.source or ch.label or "")
    if not k:
        return None
    if k in _SP_LUT:
        return _SP_LUT[k]
    for _l in ("D", "A", "V", ""):
        if (k[0], k[1], _l) in _SP_LUT:
            return _SP_LUT[(k[0], k[1], _l)]
    return None


def _setpoints_lut(iid):
    """LUT (coj,eje,letra)→(alarma,danger,unidad) de los setpoints REALES de la
    máquina `iid`. Base del límite por sensor, SECTION-SPECIFIC (turbina ≠
    generador): sale de lo configurado en la máquina, no de una norma genérica."""
    sensors_map, _al, _dg, _u = _inst_cfg(iid)
    lut = {}
    for s in (sensors_map or []):
        t = _sp_tok(s.get("csv_match_pattern", ""))
        a = float(s.get("alarm", 0.0) or 0.0); d = float(s.get("danger", 0.0) or 0.0)
        if t and a > 0 and d > 0:
            lut[t] = (a, d, str(s.get("unit_native", "") or ""))
    return lut


def _label_setpoint(iid, slab):
    """(alarma, danger, unidad) configurados para un sensor por su ETIQUETA, con el
    mismo fallback de letra que _ch_setpoint. None si la máquina no tiene setpoint
    para ese sensor (entonces NO se inventa límite: se cae a la norma ISO)."""
    k = _sp_tok(slab or "")
    if not k:
        return None
    lut = _setpoints_lut(iid)
    if k in lut:
        return lut[k]
    for _l in ("D", "A", "V", ""):
        if (k[0], k[1], _l) in lut:
            return lut[(k[0], k[1], _l)]
    return None


def _status_vs_setpoint(amp, sp):
    """Estado del amp@op vs setpoint REAL de la máquina. Devuelve (texto, color).
    Si no hay setpoint → None (el caller cae a la zona ISO de la norma)."""
    if not sp or amp is None:
        return None
    al, dg, _u = sp
    av = float(amp)
    if av >= dg:
        return (f"Danger (≥{dg:g})", "#dc3545")
    if av >= al:
        return (f"Alarma (≥{al:g})", "#e8890c")
    return (f"OK (<{al:g})", "#1f9d55")


# Keyphasor por sección del tren (nombres desde Machines; SGT-300: turbina coj 1-2 ·
# generador coj 5-6, cada uno con su keyphasor). Sin datos de Machines → sin nombre.
def _sec_name(bid, fallback=""):
    try:
        from core.rd_figures import bearing_info as _bi
        _b = _bi(bid, cur_iid) if cur_iid else None
        return (getattr(_b, "equipment", "") or "").split("·")[0].strip() or fallback
    except Exception:  # noqa: BLE001
        return fallback
_is_sgt_rec = "sgt300" in re.sub(r"[^a-z0-9]", "", str(cur_iid or cur_asset or "").lower())
_rpm_turb = next((c.rpm for c in rec.channels if c.bearing in ("1", "2") and c.rpm), None)
_rpm_gen = next((c.rpm for c in rec.channels if c.bearing in ("5", "6") and c.rpm), None)
_kph = []
if _rpm_turb:
    _n1 = _sec_name("1", "turbina" if _is_sgt_rec else "")
    _kph.append(f"Keyphasor 1{f' ({_n1})' if _n1 else ''} {_rpm_turb:,.0f} rpm")
if _rpm_gen and (not _rpm_turb or abs(_rpm_gen - _rpm_turb) > 50):
    _n2 = _sec_name("5", "generador" if _is_sgt_rec else "")
    _kph.append(f"Keyphasor 2{f' ({_n2})' if _n2 else ''} {_rpm_gen:,.0f} rpm")
st.caption(f"Registro · {rec.name}  ·  {len(rec.channels)} canal(es)  ·  "
           f"{len(rec.bearings)} cojinete(s) con par Y/X"
           + ("  ·  " + " · ".join(_kph) if _kph
              else (f"  ·  {_rpm:.0f} rpm" if _rpm else "")))


# ---- Guardar snapshot de la vista en una máquina (→ sección Arranque del reporte) ----
def _save_snapshot_ui(build_fn, *, key: str, default_rpm: float = 0.0,
                      help_txt: str = "", default_label: str = "") -> None:
    """Popover: elegir máquina + etiqueta + rpm de operación y persistir el
    snapshot de la vista actual. `build_fn(iid, op_rpm, label) -> sid`. La máquina
    se preselecciona a la del histórico si aplica. El snapshot queda atado a la
    máquina y lo levanta el reporte semanal/mensual (sección Arranque / Run-up)."""
    with st.popover("💾 Guardar en reporte", use_container_width=False):
        assets = _list_assets()
        if not assets:
            st.caption("No hay máquinas registradas en Machines.")
            return
        tags = [t for _i, t in assets]
        _def = tags.index(cur_asset) if cur_asset in tags else 0
        tsel = st.selectbox("Máquina", tags, index=_def, key=f"sv_as_{key}",
                            help="A qué activo pertenece esta corrida.")
        iid = assets[tags.index(tsel)][0]
        lbl = st.text_input("Etiqueta de la corrida",
                            value=(default_label or f"Arranque {_fecha}"),
                            key=f"sv_lb_{key}",
                            help="Ej. 'Arranque 2026-11-03'. Se muestra en el reporte. "
                                 "La fecha sale del Timestamp del CSV (la toma), no de hoy.")
        op = st.number_input("rpm de operación", min_value=0.0,
                             value=float(default_rpm or _rpm or 0.0), step=100.0,
                             key=f"sv_op_{key}")
        if help_txt:
            st.caption(help_txt)
        if st.button("Guardar snapshot", key=f"sv_bt_{key}", type="primary"):
            try:
                sid = build_fn(iid, float(op), (lbl or "").strip())
                if sid:
                    st.success(f"Guardado en **{tsel}**. Aparece en el próximo "
                               "reporte (sección Arranque / Run-up).")
                else:
                    st.warning("No había datos válidos para guardar.")
            except Exception as e:  # noqa: BLE001
                st.error(f"No se pudo guardar: {e}")


# =========================================================
# 2) VISTAS (segmented control) — dato compartido
# =========================================================
VIEWS = ["Tabular", "Tendencias", "Forma de Onda", "Espectro", "Full Spectrum",
         "Órbita", "Deflexión del eje", "Shaft Centerline", "Bode", "Polar",
         "Waterfall", "Cascada"]
# key= PERSISTE la vista en session_state. Sin key, el rerun que dispara el botón
# "Guardar snapshot" devolvía None → caía a "Tabular" (había que volver a Bode/Polar
# y guardar otra vez). Con key, el rerun conserva la vista elegida.
view = (st.segmented_control("Vista", VIEWS, default="Tabular",
                             selection_mode="single", key="rd_view")
        or st.session_state.get("rd_view") or "Tabular")


def _layout(fig, title, h=440):
    fig.update_layout(template="plotly_white", height=h,
                      title=dict(text=title, font=dict(size=15)),
                      margin=dict(l=62, r=24, t=48, b=48),
                      font=dict(family="IBM Plex Sans"), showlegend=False)
    return fig


def _pick_channel(key):
    labels = [c.label for c in rec.channels]
    sel = st.selectbox("Canal", labels, key=key)
    return rec.channels[labels.index(sel)]


def _pick_bearing(key):
    brgs = [b for b in rec.bearings if b.has_xy]
    if not brgs:
        return None
    names = [b.name for b in brgs]
    sel = st.segmented_control("Cojinete (par X/Y)", names, default=names[0], key=key)
    if sel not in names:
        sel = names[0]
    return brgs[names.index(sel)]


def _run_segments(rpm):
    """Corrida arranque + parada en un solo registro → índices de cada tramo.

    Estable = rpm ≥ 98 % del máximo robusto (p99.5, ignora vueltas sueltas). Subida =
    inicio → última vuelta estable; Bajada = primera vuelta estable → fin (ambas
    incluyen el estado estable para Amp @op). None si no es arranque + parada."""
    r = np.asarray(rpm, float)
    n = r.size
    if n < 60 or not np.isfinite(r).any():
        return None
    rmax = float(np.nanpercentile(r, 99.5))
    st_i = np.flatnonzero(r >= 0.98 * rmax)
    if not st_i.size or rmax <= 0:
        return None
    i0, i1 = int(st_i[0]), int(st_i[-1])
    k = max(3, n // 200)                      # por vuelta: la parada son pocas vueltas
    r0, r1 = float(np.nanmedian(r[:k])), float(np.nanmedian(r[-k:]))
    if not (r0 < 0.5 * rmax and r1 < 0.5 * rmax) or i0 < 20 or (n - 1 - i1) < 20:
        return None
    return {"up": (0, i1), "down": (i0, n - 1), "i0": i0, "i1": i1, "rmax": rmax}


_TRAMOS = ["Subida", "Bajada", "Ambos"]


def _seg_slice(w, tramo=None):
    """Barrido recortado al tramo elegido (Subida/Bajada). «Ambos» → Subida como
    curva principal (la bajada se superpone aparte)."""
    tramo = tramo or st.session_state.get("_sweep_tramo", "Subida")
    seg = _run_segments(getattr(w, "rpm", []))
    if seg is None:
        return w
    a, b = seg["down"] if tramo == "Bajada" else seg["up"]
    import dataclasses as _dc
    return _dc.replace(w, rpm=np.asarray(w.rpm, float)[a:b + 1],
                       amp=np.asarray(w.amp, float)[a:b + 1],
                       phase=np.asarray(w.phase, float)[a:b + 1])


def _crit_revs(rpm, fc):
    """Vueltas del tramo dentro de ±20 % de la crítica. Una parada rápida cruza la
    crítica en pocas vueltas (RK-SIGA-01 09:32: 45 vs 190 en la subida) → la crítica
    de ese tramo es de baja confianza (< 100 vueltas)."""
    r = np.asarray(rpm, float)
    if not fc or not r.size:
        return 0
    return int(((r >= 0.8 * fc) & (r <= 1.2 * fc)).sum())


_CRIT_MIN_REVS = 100


def _seg_crit(rpm, amp, phase, op):
    """Crítica más prominente de un tramo (mismo binning + detector que el plano
    hermano del split crítico). Devuelve dict(rpm, amp_peak, q_factor,
    phase_change_deg, revs) o None."""
    try:
        from core.rotordynamics import detect_critical_speeds as _dcs  # noqa: PLC0415
        r = np.asarray(rpm, float)
        rb, ab, pb = _bin_sweep(r, amp, phase)
        cs = _dcs(rpm=rb, amp=ab, phase=pb, measure_raw=rb.size < r.size,
                  raw=(r, np.asarray(amp, float), np.asarray(phase, float)) if rb.size < r.size else None)
        cs = [c for c in cs if np.isfinite(getattr(c, "q_factor", np.nan))
              and 0 < getattr(c, "q_factor", 0) <= 25 and getattr(c, "rpm", 0) < 0.92 * (op or 1e12)]
        if not cs:
            return None
        c = max(cs, key=lambda c: getattr(c, "amp_peak", 0))
        return {"rpm": float(c.rpm), "amp_peak": float(c.amp_peak), "q_factor": float(c.q_factor),
                "phase_change_deg": float(getattr(c, "phase_change_deg", 0) or 0),
                "revs": _crit_revs(r, float(c.rpm))}
    except Exception:  # noqa: BLE001
        return None


def _seg_down_overlay(sw_label, thr):
    """Curva de la Bajada (para «Ambos»): vector compensado con el mismo giro lento,
    bandas de 20 rpm (la parada trae pocas vueltas por banda). (rpm, amp, fase,
    amp_c, fase_c, rpm_raw) o None."""
    w = next((x for x in rec.sweeps if x.label == sw_label), None)
    if w is None or _run_segments(w.rpm) is None:
        return None
    d = _seg_slice(w, "Bajada")
    a, p = np.asarray(d.amp, float), np.asarray(d.phase, float)
    if thr:
        a, p, *_ = _runout_comp(d.rpm, d.amp, d.phase, thr)
    rr, aa, pp = _vec_smooth(d.rpm, a, p, bin_rpm=20.0)
    return rr, aa, pp, a, p, np.asarray(d.rpm, float)


def _pick_sweep(key):
    if not rec.sweeps:
        return None
    names = [s.label for s in rec.sweeps]
    # Bode y Polar comparten el barrido elegido (antes Polar volvía al primero):
    # el estado del widget se pierde al cambiar de vista → índice desde un estado propio.
    _prev = st.session_state.get("_sweep_shared")
    if key not in st.session_state and _prev in names:
        st.session_state[key] = _prev
    _seg = _run_segments(rec.sweeps[0].rpm)
    if _seg is not None:
        _c1, _c2 = st.columns([3, 2], vertical_alignment="bottom")
    else:
        _c1 = st.container()
    with _c1:
        sel = st.selectbox("Barrido (Bode/Polar)", names, key=key)
    st.session_state["_sweep_shared"] = sel
    w = rec.sweeps[names.index(sel)]
    if _seg is None:
        st.session_state["_sweep_tramo"] = "Subida"
        st.session_state["_sweep_seg"] = None
        return w
    # Tramo compartido Bode ↔ Polar (estado propio: el widget se pierde al cambiar de vista)
    _tk = f"{key}_tramo"
    if _tk not in st.session_state:
        st.session_state[_tk] = st.session_state.get("_sweep_tramo", "Subida")
    with _c2:
        _tr = st.segmented_control("Tramo", _TRAMOS, key=_tk,
                                   help="Corrida arranque + parada: cada tramo tiene su propia "
                                        "crítica. Mezclarlos aplana el pico (histéresis de la "
                                        "parada). Default Subida.") or "Subida"
    st.session_state["_sweep_tramo"] = _tr
    st.session_state["_sweep_seg"] = _seg
    return _seg_slice(w, _tr)


def _runout_comp(rpm, amp, phase, sr_thr):
    """Compensación de giro lento (runout): resta el vector 1X de baja velocidad
    (runout eléctrico + mecánico/arqueo) de cada punto (Eisenmann p35/64, Bently 5-5).
    El vector de giro lento = promedio de los vectores con rpm ≤ sr_thr (o el de rpm
    mínima). Devuelve amplitud/fase compensadas + el vector restado."""
    rpm = np.asarray(rpm, float); amp = np.asarray(amp, float)
    ph = np.radians(np.asarray(phase, float))
    x = amp * np.cos(ph); y = amp * np.sin(ph)
    m = np.isfinite(rpm) & (rpm <= sr_thr)
    if m.sum() >= 1:
        sx, sy, n = float(np.nanmean(x[m])), float(np.nanmean(y[m])), int(m.sum())
    else:
        i = int(np.nanargmin(rpm)); sx, sy, n = float(x[i]), float(y[i]), 1
    xc, yc = x - sx, y - sy
    amp_c = np.hypot(xc, yc)
    phase_c = np.degrees(np.arctan2(yc, xc)) % 360.0
    srmag = float(np.hypot(sx, sy)); srang = float(np.degrees(np.arctan2(sy, sx)) % 360.0)
    return amp_c, phase_c, srmag, srang, n


def _vec_smooth(rpm, amp, phase, bin_rpm: float = 15.0):
    """Línea de Bode/Polar: bandas FINAS de rpm con promedio VECTORIAL (amplitud y
    fase juntas) + suavizado vectorial de 3 puntos. Antes: 150 baldes con mediana de
    amp y fase por separado → la crítica quedaba con ~8 puntos (polígono) y la
    mediana de fase fallaba al cruzar 0/360. El estado estable colapsa en 1–3 puntos.
    Solo display: críticas/AF salen del dato refinado. Devuelve (rpm, amp, fase 0-360)."""
    r = np.asarray(rpm, float); a = np.asarray(amp, float); p = np.asarray(phase, float)
    m = np.isfinite(r) & np.isfinite(a) & np.isfinite(p)
    r, a, p = r[m], a[m], p[m]
    if r.size < 6 or float(r.max()) <= float(r.min()):
        o = np.argsort(r)
        return r[o], a[o], p[o] % 360.0
    z = a * np.exp(1j * np.radians(p))
    e = np.arange(float(r.min()), float(r.max()) + bin_rpm, bin_rpm)
    nb = e.size - 1
    i = np.clip(np.digitize(r, e) - 1, 0, nb - 1)
    c = np.bincount(i, minlength=nb); ok = c > 0
    zm = (np.bincount(i, z.real, nb) + 1j * np.bincount(i, z.imag, nb))[ok] / c[ok]
    rm = np.bincount(i, r, nb)[ok] / c[ok]
    if zm.size >= 5 and r.size > 2 * zm.size:      # solo si había varias muestras por banda
        zm = np.r_[zm[0], np.convolve(zm, np.ones(3) / 3, mode="valid"), zm[-1]]
    return rm, np.abs(zm), np.degrees(np.angle(zm)) % 360.0


def _smooth_xy(x, y, nbins: int = 150):
    """Suaviza un barrido ruidoso (muchas muestras por rpm): mediana por balde
    de rpm. Para la línea LIMPIA del Bode (sin la nube de puntos). Solo display —
    el diagnóstico/criticas usan el dato crudo."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 6:
        return x, y
    xmin, xmax = float(x.min()), float(x.max())
    if xmax <= xmin:
        return x, y
    edges = np.linspace(xmin, xmax, nbins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, nbins - 1)
    xs, ys = [], []
    for b in range(nbins):
        sel = idx == b
        if sel.any():
            xs.append(float(x[sel].mean()))
            ys.append(float(np.median(y[sel])))
    return np.asarray(xs), np.asarray(ys)


def _unwrap_phase(rpm, ph):
    """Fase DESENROLLADA (unwrap) vs rpm → curva continua sin saltos de 360°
    (como Bently/System1). Alineada al orden de `rpm` de entrada; arranca en la
    vuelta 0-360. ROBUSTA: suaviza con MEDIA CIRCULAR (promedio del vector
    complejo e^{iθ} en ventana corta) ANTES de desenrollar, para que el scatter
    punto a punto de la fase no acumule saltos espurios (ej el runaway a 720° en
    bandas ruidosas). El giro real de ~180° de un modo (monótono, muchos puntos)
    se preserva; solo se mata el ruido."""
    rpm = np.asarray(rpm, float); ph = np.asarray(ph, float)
    n = int(rpm.size)
    if n < 2:
        return ph
    o = np.argsort(rpm)
    z = np.exp(1j * np.radians(ph[o]))
    k = max(3, (n // 100) | 1)          # ventana impar ~1% de los puntos
    if k >= 3 and n > k:
        ker = np.ones(k) / k
        z = np.convolve(z, ker, mode="same")
    pw = np.degrees(np.unwrap(np.angle(z)))
    pw = pw - float(np.round(pw[0] / 360.0)) * 360.0
    out = np.empty_like(pw)
    out[o] = pw
    return out


def _saved_sweeps(kind, sensor_label, key):
    """Popover '📊 Comparar guardado': elegir máquina + hasta 3 snapshots
    guardados del MISMO sensor para superponer (ghost dashed). kind='bode'|'polar'.
    Devuelve [{'label','rpm','amp','phase'}]. Sirve también para VER los
    guardados (quedan listados en el multiselect)."""
    with st.popover("📊 Comparar guardado", use_container_width=True):
        assets = _list_assets()
        if not assets:
            st.caption("No hay máquinas registradas.")
            return []
        tags = [t for _i, t in assets]
        _def = tags.index(cur_asset) if cur_asset in tags else 0
        tsel = st.selectbox("Máquina", tags, index=_def, key=f"cmp_as_{key}")
        iid = assets[tags.index(tsel)][0]
        if kind == "bode":
            from core.bode_history import (list_bode_snapshots as _lst,
                                           load_bode_snapshot as _load)
        else:
            from core.polar_history import (list_polar_snapshots as _lst,
                                            load_polar_snapshot as _load)
        try:
            snaps = _lst(iid, sensor_id=sensor_label) or []
        except TypeError:
            snaps = _lst(iid) or []
        if not snaps:
            st.caption(f"Sin snapshots guardados de **{sensor_label}** en {tsel}.")
            return []
        opts = {f"{(s.get('corrida_label') or '—')} · {s.get('timestamp','')[:16]}": s["snapshot_id"]
                for s in snaps}
        sel = st.multiselect("Comparar con (máx 3)", list(opts),
                             max_selections=3, key=f"cmp_sel_{key}",
                             help="Superpone los snapshots elegidos como línea "
                                  "punteada sobre el barrido actual.")
        out = []
        for lbl in sel:
            snap = _load(iid, opts[lbl])
            if not snap:
                continue
            sensors = snap.get("sensors", [])
            sdat = next((x for x in sensors
                         if x.get("sensor_label") == sensor_label), None)
            if sdat is None and len(sensors) == 1:
                sdat = sensors[0]
            if sdat is None:
                continue
            out.append({"label": lbl,
                        "rpm": np.asarray(sdat.get("trajectory_speed") or [], float),
                        "amp": np.asarray(sdat.get("trajectory_amp") or [], float),
                        "phase": np.asarray(sdat.get("trajectory_phase") or [], float)})
        return out


def _saved_scl(bearing_label, key):
    """Popover '📊 Comparar guardado' para Shaft Centerline: hasta 3 snapshots
    guardados del MISMO cojinete → trayectoria fantasma punteada + punto de
    operación. Devuelve [{'label','tx','ty','gx','gy'}]."""
    with st.popover("📊 Comparar guardado", use_container_width=True):
        assets = _list_assets()
        if not assets:
            st.caption("No hay máquinas registradas.")
            return []
        tags = [t for _i, t in assets]
        _def = tags.index(cur_asset) if cur_asset in tags else 0
        tsel = st.selectbox("Máquina", tags, index=_def, key=f"cmp_as_{key}")
        iid = assets[tags.index(tsel)][0]
        from core.scl_history import list_scl_snapshots, load_scl_snapshot
        snaps = list_scl_snapshots(iid) or []
        opts = {f"{(s.get('corrida_label') or '—')} · {s.get('timestamp','')[:16]}": s["snapshot_id"]
                for s in snaps}
        if not opts:
            st.caption(f"Sin snapshots guardados en {tsel}.")
            return []
        sel = st.multiselect(f"Comparar **{bearing_label}** con (máx 3)",
                             list(opts), max_selections=3, key=f"cmp_sel_{key}")
        out = []
        for lbl in sel:
            snap = load_scl_snapshot(iid, opts[lbl])
            if not snap:
                continue
            bd = next((x for x in snap.get("bearings", [])
                       if x.get("bearing_label") == bearing_label), None)
            if bd is None:
                continue
            out.append({"label": lbl,
                        "tx": np.asarray(bd.get("trajectory_x_gap") or [], float),
                        "ty": np.asarray(bd.get("trajectory_y_gap") or [], float),
                        "gx": float(bd.get("x_gap_at_op") or 0.0),
                        "gy": float(bd.get("y_gap_at_op") or 0.0)})
        return out


def _render_saved_scl_fig(bd):
    """Dibuja un Shaft Centerline desde un snapshot guardado (trayectoria +
    claro + punto de operación). Para el visor de histórico."""
    rad = float(bd.get("clearance_radial") or 0.0)
    gx = float(bd.get("x_gap_at_op") or 0.0); gy = float(bd.get("y_gap_at_op") or 0.0)
    ecc = float(bd.get("eccentricity_ratio") or 0.0)
    unit = bd.get("gap_unit", "µm") or "µm"
    tx = np.asarray(bd.get("trajectory_x_gap") or [], float)
    ty = np.asarray(bd.get("trajectory_y_gap") or [], float)
    ts = np.asarray(bd.get("trajectory_speed") or [], float)
    if rad <= 0:
        rad = max(float(np.nanmax(np.hypot(tx, ty))) if tx.size else gy, 1.0) * 1.3
    fig = go.Figure(); th = np.linspace(0, 2 * np.pi, 180)
    fig.add_trace(go.Scatter(x=rad * np.cos(th), y=rad * np.sin(th), mode="lines",
                  line=dict(color="#334155", width=1.6), hoverinfo="skip"))
    for frac, c in [(0.95, "#dc3545"), (0.30, "#0ea5e9")]:
        fig.add_trace(go.Scatter(x=rad * frac * np.cos(th), y=rad * frac * np.sin(th),
                      mode="lines", line=dict(color=c, width=1, dash="dot"),
                      hoverinfo="skip"))
    if tx.size and ty.size:
        if ts.size == tx.size and np.isfinite(ts).any():
            fig.add_trace(go.Scatter(x=tx, y=ty, mode="markers",
                          marker=dict(color=ts, colorscale="Turbo", size=4,
                                      showscale=True,
                                      colorbar=dict(title="rpm", thickness=12)),
                          hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=tx, y=ty, mode="lines",
                      line=dict(color="#94a3b8", width=0.9), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers+text",
                  marker=dict(color="#64748b", size=8, symbol="cross-thin",
                              line=dict(color="#334155", width=2)),
                  text=["centro"], textposition="top right", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[0], y=[-rad], mode="markers+text",
                  marker=dict(color="#64748b", size=9, symbol="circle-open",
                              line=dict(color="#334155", width=2)),
                  text=["reposo"], textposition="bottom center", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[gx], y=[gy], mode="markers+text",
                  marker=dict(color="#dc3545" if ecc >= 0.9 else "#1f9d55",
                              size=15, line=dict(color="#fff", width=1.5)),
                  text=["operación"], textposition="top center", hoverinfo="skip"))
    _axr = rad * 1.4
    fig.update_xaxes(title=f"Horizontal H ({unit})", scaleanchor="y", scaleratio=1,
                     zeroline=True, range=[-_axr, _axr])
    fig.update_yaxes(title=f"Vertical V ({unit}) · arriba +", zeroline=True,
                     range=[-_axr, _axr])
    return fig, ecc


def _view_saved_scl(key="scl_hist"):
    """Visor de histórico: ver snapshots de Shaft Centerline guardados SIN subir
    CSV. Elegir máquina + uno o varios snapshots → se dibujan."""
    assets = _list_assets()
    if not assets:
        st.info("No hay máquinas registradas.")
        return
    tags = [t for _i, t in assets]
    _def = tags.index(cur_asset) if cur_asset in tags else 0
    c0, c1 = st.columns([1, 2])
    tsel = c0.selectbox("Máquina", tags, index=_def, key=f"{key}_as")
    iid = assets[tags.index(tsel)][0]
    from core.scl_history import list_scl_snapshots, load_scl_snapshot
    snaps = list_scl_snapshots(iid) or []
    if not snaps:
        st.info(f"Sin snapshots de Shaft Centerline guardados en **{tsel}**.")
        return
    opts = {f"{(s.get('corrida_label') or '—')} · {s.get('timestamp','')[:16]}": s["snapshot_id"]
            for s in snaps}
    sel = c1.multiselect("Snapshot(s) guardados", list(opts),
                         default=list(opts)[:1], key=f"{key}_sel")
    _cmp = st.toggle(
        "📊 Comparar en un solo gráfico (superponer antes vs después)",
        value=False, key=f"{key}_cmp",
        help="Selecciona 2–3 tomas y superpone los puntos de operación en el mismo "
             "círculo de claro para ver cómo se movió el muñón.")
    if _cmp and len(sel) >= 2:
        items = []
        for lbl in sel[:3]:
            snap = load_scl_snapshot(iid, opts[lbl])
            if not snap:
                continue
            _date = (snap.get("timestamp", "") or "")[:10]
            for bd in snap.get("bearings", []):
                items.append((f"{bd.get('bearing_label', '')} · {_date}", bd))
        if len(sel) > 3:
            st.caption("⚠ Máximo 3 tomas en la comparación — se usan las 3 primeras.")
        if len(items) >= 2:
            fig = _build_overlay_scl_fig(iid, items,
                                         title=f"Comparación · Shaft Centerline · {tsel}")
            st.plotly_chart(fig, use_container_width=True, config=_NOBAR)
            st.caption("Comparación superpuesta · cada color = una toma · ● = posición "
                       "del muñón en operación · círculos = claro (rojo 95% / azul 30%).")
            _sc_cols, _sc_rows = _render_overlay_scl_metrics(items)
            _download_fig_table_button(
                fig, _sc_cols, _sc_rows,
                _vfile(f"Comparacion Shaft Centerline {tsel}"), key=f"{key}_cmp_dl",
                table_title="Lectura comparativa", table_frac=0.72)
        else:
            st.info("Selecciona al menos 2 tomas con datos para comparar.")
        return
    for lbl in sel:
        snap = load_scl_snapshot(iid, opts[lbl])
        if not snap:
            continue
        _date = (snap.get("timestamp", "") or "")[:10]
        for bd in snap.get("bearings", []):
            fig, ecc = _render_saved_scl_fig(bd)
            _ttl = f"{bd.get('bearing_label','')}" + (f" · {_date}" if _date else "")
            st.plotly_chart(_layout(fig, _ttl, h=500),
                            use_container_width=True, config=_NOBAR)
            st.caption(f"ε≈{ecc:.2f} · actitud {float(bd.get('attitude_angle') or 0):.0f}° "
                       f"· claro {float(bd.get('clearance_radial') or 0)*2:.0f} µm diametral")


def _polar_orientation(iid, slab):
    """Orientación física del polar (misma regla que el visor en vivo): 0° de fase
    en el ángulo de la sonda (TDC=0°, R=+, L=−) y la fase de atraso creciendo
    OPUESTA al giro. Giro por sección desde la config del activo; fallback SGT300
    (1/2/3 CW, 4/5/6 CCW). Devuelve (rotation0, direction, axis, probe_angle, ccw)."""
    import re as _rq  # noqa: PLC0415
    bid = _bearing_id(slab)
    mg = _rq.search(r"\d+\s*([XYxy])", str(slab or ""))
    axis = (mg.group(1).upper() if mg else "X")
    angx, angy, _z = _probe_angles(bid)
    pang = (float(angx) if axis == "X" else -float(angy))
    rot0 = (90.0 - pang) % 360.0
    ccw = bid not in {"1", "2", "3"}
    try:
        if iid:
            from core.instance_state import get_instance  # noqa: PLC0415
            _ci = get_instance(iid)
            _rd = (getattr(_ci, "rotation_driver", "") or "").upper().strip()
            _rv = (getattr(_ci, "rotation_driven", "") or "").upper().strip()
            _sec = _rd if bid in {"1", "2", "3"} else _rv
            if _sec in ("CW", "CCW"):
                ccw = (_sec == "CCW")
    except Exception:  # noqa: BLE001
        pass
    try:                                    # PRIORIDAD: giro del cojinete en Machines
        from core.rd_figures import bearing_rotation as _brot  # noqa: PLC0415
        _mr = _brot(bid, iid)
        if _mr:
            ccw = (_mr == "CCW")
    except Exception:  # noqa: BLE001
        pass
    return rot0, ("clockwise" if ccw else "counterclockwise"), axis, pang, ccw


def _bearing_section(iid, slab):
    """Sección del tren para ESCALA RADIAL COMPARTIDA: driver (turbina, coj 1-3)
    vs driven (generador, coj 4-6). Regla de análisis: todos los cojinetes de una
    MISMA sección comparten la misma escala radial (la de su mayor amplitud); las
    secciones pueden tener escalas distintas. Mismo corte que la orientación."""
    bid = str(_bearing_id(slab))
    return "driver" if bid in {"1", "2", "3"} else "driven"


def _section_rad_max(iid, sweeps, section):
    """Máxima amplitud 1X (suavizada) entre los barridos de la MISMA sección. Da
    la escala radial que comparten todos los cojinetes de esa sección. Usa la
    amplitud cruda del barrido (≈1X vs rpm) → techo seguro (≥ la trayectoria
    mostrada, que puede ir compensada y algo menor)."""
    hi = 0.0
    for s in (sweeps or []):
        try:
            if _bearing_section(iid, getattr(s, "label", "")) != section:
                continue
            _, _a = _smooth_xy(getattr(s, "rpm", []), getattr(s, "amp", []))
            if len(_a):
                hi = max(hi, float(np.nanmax(_a)))
        except Exception:  # noqa: BLE001
            continue
    return hi


def _polar_gradient_line(fig, amp, theta, rpm, width=1.8, nbuck=48):
    """Traza polar como LÍNEA coloreada por rpm (gradiente Turbo), SIN puntos
    marcados (el usuario no quiere dots). TODOS los puntos, agrupados en `nbuck`
    tramos de color contiguos (una traza por tramo; antes 1 traza por segmento y
    se diezmaba a 170 → polígono). Barra de color con marcadores invisibles."""
    import plotly.colors as _pcol  # noqa: PLC0415
    amp = np.asarray(amp, float); theta = np.asarray(theta, float)
    rpm = np.asarray(rpm, float)
    n = amp.size
    if n < 2:
        return
    _rmin, _rmax = float(np.nanmin(rpm)), float(np.nanmax(rpm))
    _rng = (_rmax - _rmin) or 1.0
    _b = np.minimum(((rpm - _rmin) / _rng * nbuck).astype(int), nbuck - 1)
    _st = 0
    for i in range(1, n + 1):
        if i == n or _b[i] != _b[_st]:
            _j = min(i, n - 1)                    # comparte el punto de unión
            _col = _pcol.sample_colorscale("Turbo", [(_b[_st] + 0.5) / nbuck])[0]
            fig.add_trace(go.Scatterpolar(
                r=amp[_st:_j + 1], theta=theta[_st:_j + 1], mode="lines",
                line=dict(color=_col, width=width), hoverinfo="skip", showlegend=False))
            _st = i
    # Barra de color (rpm) + hover, con marcadores invisibles (opacity 0).
    fig.add_trace(go.Scatterpolar(
        r=amp, theta=theta, mode="markers", customdata=rpm,
        marker=dict(color=rpm, colorscale="Turbo", size=6, opacity=0, showscale=True,
                    colorbar=dict(title=dict(text="rpm", side="right"), thickness=10,
                                  len=0.72, x=1.02)),
        hovertemplate="rpm %{customdata:.0f}<br>amp %{r:.1f}<br>fase %{theta:.0f}°",
        showlegend=False))


def _build_saved_polar_fig(iid, slab, r, a, p, unit, op, cs, title, rad_override=0.0):
    """Polar de un snapshot con la MISMA riqueza del visor en vivo: orientación
    física por sonda + sentido de giro, anillos ISO 20816-2 (A/B/C), trayectoria
    1X y marcadores de operación y Ncrit.

    rad_override (>0): escala radial impuesta (compartida por sección turbina/
    generador). Si 0, se ajusta a la data de ESTE sensor (igual que el vivo).
    IMPORTANTE: los anillos ISO NUNCA inflan la escala — se dibujan y Plotly los
    recorta al rango (antes se expandía rad_hi por cada anillo → cascada → la
    escala se iba a ~250µm con data de ~50µm)."""
    rot0, pdir, axis, pang, ccw = _polar_orientation(iid, slab)
    s = {}
    try:
        _dg = _sweep_diag(tuple(np.asarray(r, float).tolist()),
                          tuple(np.asarray(a, float).tolist()),
                          tuple(np.asarray(p, float).tolist()),
                          float(op or 0.0), "group2", "shaft_displacement",
                          unit or "µm pp", "polar")
        s = _dg.get("structured", {}) or {}
    except Exception:  # noqa: BLE001
        s = {}
    rr, ar, pr = _vec_smooth(r, a, p)
    # Escala = override de sección si viene; si no, la data de ESTE sensor. Los
    # anillos ISO se DIBUJAN pero no cambian rad_hi (Plotly los recorta al rango),
    # idéntico al visor en vivo.
    _data_hi = float(np.nanmax(ar)) if len(ar) else 1.0
    rad_hi = float(rad_override) if rad_override and rad_override > 0 else _data_hi
    rad_hi = max(rad_hi, 1.0)
    fig = go.Figure()
    th = list(range(0, 365, 5))
    for z, b in [("A", s.get("iso_boundary_AB")), ("B", s.get("iso_boundary_BC")),
                 ("C", s.get("iso_boundary_CD"))]:
        if b:
            fig.add_trace(go.Scatterpolar(r=[b] * len(th), theta=th, mode="lines",
                          line=dict(color=_ISO[z], width=1, dash="dot"),
                          hoverinfo="skip", showlegend=False))
    _polar_gradient_line(fig, ar, pr, rr, width=1.8)
    if op and op > 0 and len(rr) > 1:
        _ia = float(np.interp(op, rr, ar)); _ip = float(np.interp(op, rr, pr))
        fig.add_trace(go.Scatterpolar(r=[_ia], theta=[_ip], mode="markers+text",
                      marker=dict(color=_NAVY, size=11, symbol="circle"),
                      text=[f"op {op:.0f}"], textposition="top center",
                      textfont=dict(size=9, color=_NAVY), hoverinfo="skip",
                      showlegend=False))
    if cs:
        try:
            _ca = float(np.interp(float(cs), rr, ar)); _cp = float(np.interp(float(cs), rr, pr))
            fig.add_trace(go.Scatterpolar(r=[_ca], theta=[_cp], mode="markers+text",
                          marker=dict(color="#dc3545", size=10, symbol="diamond"),
                          text=[f"Ncrit {float(cs):.0f}"], textposition="bottom center",
                          textfont=dict(size=9, color="#dc3545"), hoverinfo="skip",
                          showlegend=False))
        except Exception:  # noqa: BLE001
            pass
    fig.update_layout(
        template="plotly_white", height=520, showlegend=False,
        title=dict(text=title, font=dict(size=14)), font=dict(family="IBM Plex Sans"),
        polar=dict(angularaxis=dict(direction=pdir, rotation=rot0, dtick=30),
                   radialaxis=dict(range=[0, rad_hi * 1.15], angle=rot0, tickangle=rot0)),
        margin=dict(l=40, r=40, t=56, b=40))
    _side = "lado R" if axis == "X" else "lado L"
    _cap = (f"Orientación física: 0° de fase en la sonda {axis} ({_side}, "
            f"{abs(pang):.0f}° del tope) · fase de atraso opuesta al giro "
            f"{'CCW' if ccw else 'CW'} · anillos ISO 20816-2 (A/B/C).")
    return fig, _cap


def _build_saved_bode_fig(iid, slab, r, a, p, unit, op, se, date=""):
    """Bode de un snapshot con la MISMA estructura del visor en vivo: fase arriba
    (invertida, spline ámbar) + amplitud abajo (spline navy), zona ISO, crítica
    con anotación (fc · Q · margen), línea de operación y CAJA DE LECTURA
    (Amp@op · Zona ISO · Ncrit/Q · Margen a op). Antes el guardado salía pelado."""
    from plotly.subplots import make_subplots  # noqa: PLC0415
    s = {}
    try:
        _dg = _sweep_diag(tuple(np.asarray(r, float).tolist()),
                          tuple(np.asarray(a, float).tolist()),
                          tuple(np.asarray(p, float).tolist()),
                          float(op or 0.0), "group2", "shaft_displacement",
                          unit or "µm pp", "Bode")
        s = _dg.get("structured", {}) or {}
    except Exception:  # noqa: BLE001
        s = {}
    zone = s.get("iso_zone", "—")
    rr, ar, _pw0 = _vec_smooth(r, a, p)
    _rp, pwr = rr, _unwrap_phase(rr, _pw0)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.42, 0.58], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(x=_rp, y=pwr, mode="lines", name="fase",
                  line=dict(color=_AMBER, width=2.4, shape="spline", smoothing=0.6)),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=rr, y=ar, mode="lines", name="amp", showlegend=False,
                  line=dict(color=_NAVY, width=2.4, shape="spline", smoothing=0.6)),
                  row=2, col=1)
    cs = se.get("critical_speed_rpm"); q = se.get("q_factor")
    if cs:
        fig.add_vline(x=float(cs), line=dict(color="#dc3545", width=1.2, dash="dash"),
                      row=1, col=1)
        fig.add_vline(x=float(cs), line=dict(color="#dc3545", width=1, dash="dash"),
                      row=2, col=1)
        fig.add_annotation(x=float(cs), yref="paper", y=1.0, xshift=4, xanchor="left",
                           text=f"fc {float(cs):.0f}" + (f" · Q {float(q):.1f}" if q else ""),
                           showarrow=False, font=dict(size=9.5, color="#dc3545"),
                           row=1, col=1)
    if op and op > 0:
        fig.add_vline(x=op, line=dict(color=_NAVY, width=1, dash="dot"),
                      annotation_text="op", annotation_position="top", row=1, col=1)
        fig.add_vline(x=op, line=dict(color=_NAVY, width=1, dash="dot"), row=2, col=1)
    fig.update_yaxes(title="Fase 1X (°) · lag", autorange="reversed", dtick=90, row=1, col=1)
    fig.update_yaxes(title=f"Amplitud ({unit})", rangemode="tozero", row=2, col=1)
    fig.update_xaxes(title="Velocidad (rpm)", row=2, col=1)
    _amp_op = se.get("amp_at_op")
    if _amp_op in (None, 0) and len(rr):
        _amp_op = float(np.interp(op, rr, ar)) if op else 0.0
    _box = [f"<b>Amp @op</b> {float(_amp_op or 0):.1f} {unit}", f"<b>Zona ISO</b> {zone}"]
    if cs:
        _mg = (op - float(cs)) / op * 100.0 if op else 0.0
        _box.append(f"<b>Ncrit</b> {float(cs):.0f} rpm" + (f" · Q {float(q):.1f}" if q else ""))
        _box.append(f"<b>Margen a op</b> {_mg:+.0f}%")
    else:
        _box.append("<b>Ncrit</b> no resuelta en el rango")
    _box.append("<b>Forma modal</b> → vista Deflexión del eje")
    fig.add_annotation(xref="x2 domain", yref="y2 domain", x=0.99, y=0.97,
                       xanchor="right", yanchor="top", align="left", showarrow=False,
                       text="<br>".join(_box), font=dict(size=10, color="#1e293b"),
                       bgcolor="rgba(244,249,255,0.94)", bordercolor="#2f6fb0",
                       borderwidth=1.2, borderpad=6)
    return _layout(fig, f"Bode · {slab}" + (f" · {date}" if date else ""), h=560)


_CMP_COLORS = ["#12305e", "#D89B22", "#16A34A", "#8B5CF6", "#EF4444", "#06B6D4"]


def _build_overlay_polar_fig(iid, items, title="Comparación"):
    """Superpone hasta N trayectorias polares 1X en UNA gráfica para comparar
    (ej. antes vs después del fenómeno). Color sólido por toma (sin gradiente ni
    dots en la trayectoria) + un marcador de operación por toma. Orientación física
    tomada de la primera sonda (deben ser el MISMO canal para que la comparación sea
    legítima)."""
    rot0 = pdir = axis = pang = ccw = None
    rad_hi = 1.0
    fig = go.Figure()
    for idx, (lbl, se, op) in enumerate(items):
        slab = se.get("sensor_label", "")
        if rot0 is None:
            rot0, pdir, axis, pang, ccw = _polar_orientation(iid, slab)
        r = np.asarray(se.get("trajectory_speed") or [], float)
        a = np.asarray(se.get("trajectory_amp") or [], float)
        p = np.asarray(se.get("trajectory_phase") or [], float)
        if r.size < 3 or a.size != r.size:
            continue
        rr, ar, pr = _vec_smooth(r, a, p)
        rad_hi = max(rad_hi, float(np.nanmax(ar)))
        col = _CMP_COLORS[idx % len(_CMP_COLORS)]
        fig.add_trace(go.Scatterpolar(
            r=ar, theta=pr, mode="lines", name=lbl,
            line=dict(color=col, width=2.2),
            hovertemplate=f"{lbl}<br>amp %{{r:.1f}}<br>fase %{{theta:.0f}}°"))
        op = float(op or 0.0)
        if op > 0 and len(rr) > 1:
            _ia = float(np.interp(op, rr, ar)); _ip = float(np.interp(op, rr, pr))
            fig.add_trace(go.Scatterpolar(
                r=[_ia], theta=[_ip], mode="markers+text",
                marker=dict(color=col, size=12, symbol="circle",
                            line=dict(color="#fff", width=1.4)),
                text=[f" {_ia:.1f} "], textposition="top center",
                textfont=dict(size=11, color=col),
                showlegend=False, hoverinfo="skip"))
    # Anillos de LÍMITE REALES de la máquina (alarma/danger del sensor; NO ISO
    # genérico). Solo si la máquina los tiene configurados.
    _sp = _label_setpoint(iid, items[0][1].get("sensor_label", "")) if items else None
    if _sp:
        _th = list(range(0, 365, 5))
        for _val, _c in ((_sp[0], "#e8890c"), (_sp[1], "#dc3545")):
            if _val and _val > 0:
                fig.add_trace(go.Scatterpolar(
                    r=[float(_val)] * len(_th), theta=_th, mode="lines",
                    line=dict(color=_c, width=1.1, dash="dash"), hoverinfo="skip",
                    showlegend=False))
        rad_hi = max(rad_hi, float(_sp[1] or 0.0))
    fig.update_layout(
        template="plotly_white", height=580, showlegend=True,
        legend=dict(orientation="h", y=-0.1, x=0.5, xanchor="center",
                    font=dict(size=11)),
        title=dict(text=title, font=dict(size=14)), font=dict(family="IBM Plex Sans"),
        polar=dict(angularaxis=dict(direction=pdir or "clockwise",
                                    rotation=rot0 or 0.0, dtick=30),
                   radialaxis=dict(range=[0, rad_hi * 1.15], angle=rot0 or 0.0,
                                   tickangle=rot0 or 0.0)),
        margin=dict(l=40, r=40, t=56, b=70))
    _side = "lado R" if axis == "X" else "lado L"
    cap = (f"Comparación superpuesta · cada color = una toma · ● = punto de operación "
           f"· orientación física 0° en la sonda {axis} ({_side}, {abs(pang or 0):.0f}° "
           f"del tope) · fase opuesta al giro {'CCW' if ccw else 'CW'}.")
    return fig, cap


def _build_overlay_bode_fig(iid, items, title="Comparación"):
    """Superpone hasta N Bode (fase arriba invertida + amplitud abajo) en UNA
    gráfica para comparar antes vs después. Color sólido por toma, misma leyenda."""
    import re as _rq  # noqa: PLC0415
    from plotly.subplots import make_subplots  # noqa: PLC0415
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.42, 0.58], vertical_spacing=0.06)
    unit = "µm pp"
    _op = 0.0
    _ampmax = 0.0
    _by_date = []  # (date_str, amp_op, color) para la Δ antes→después
    for idx, (lbl, se, op) in enumerate(items):
        r = np.asarray(se.get("trajectory_speed") or [], float)
        a = np.asarray(se.get("trajectory_amp") or [], float)
        p = np.asarray(se.get("trajectory_phase") or [], float)
        if r.size < 3 or a.size != r.size:
            continue
        unit = se.get("amp_unit", unit)
        rr, ar, _pw0 = _vec_smooth(r, a, p)
        _ampmax = max(_ampmax, float(np.nanmax(ar)) if len(ar) else 0.0)
        _rp, pwr = rr, _unwrap_phase(rr, _pw0)
        col = _CMP_COLORS[idx % len(_CMP_COLORS)]
        fig.add_trace(go.Scatter(x=_rp, y=pwr, mode="lines", name=lbl,
                      line=dict(color=col, width=2.2, shape="spline", smoothing=0.6)),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=rr, y=ar, mode="lines", name=lbl, showlegend=False,
                      line=dict(color=col, width=2.2, shape="spline", smoothing=0.6)),
                      row=2, col=1)
        op = float(op or 0.0)
        _op = max(_op, op)
        _ao = se.get("amp_at_op")
        if _ao in (None, 0) and op > 0 and len(rr):
            _ao = float(np.interp(op, rr, ar))
        _md = _rq.search(r"(\d{4}-\d{2}-\d{2})", str(lbl))
        if _ao:
            _by_date.append((_md.group(1) if _md else str(idx), float(_ao), col, op))
    # Línea de velocidad de OPERACIÓN + marcador del valor amp@op por toma.
    if _op > 0:
        fig.add_vline(x=_op, line=dict(color="#334155", width=1.1, dash="dot"),
                      row=1, col=1)
        fig.add_vline(x=_op, line=dict(color="#334155", width=1.1, dash="dot"),
                      annotation_text="op", annotation_position="top left",
                      annotation_font=dict(size=10, color="#334155"), row=2, col=1)
        _amax = max((_v for _, _v, _, _ in _by_date), default=0.0)
        for _d, _av, _c, _o in _by_date:
            if _o > 0:
                # Valor amp@op etiquetado (a la IZQUIERDA del diamante para no
                # cortarse en el borde); el de mayor amplitud arriba, el otro abajo.
                _tp = "top left" if _av >= _amax else "bottom left"
                fig.add_trace(go.Scatter(x=[_o], y=[_av], mode="markers+text",
                              marker=dict(color=_c, size=11, symbol="diamond",
                                          line=dict(color="#fff", width=1.2)),
                              text=[f" {_av:.1f} "], textposition=_tp,
                              textfont=dict(size=11, color=_c),
                              showlegend=False, hoverinfo="skip"), row=2, col=1)
    # Δ Amp@op antes→después (ordena por fecha; destaca el crecimiento, el titular).
    _sd = sorted(_by_date, key=lambda x: x[0])
    if len(_sd) >= 2:
        _a0, _a1 = _sd[0][1], _sd[-1][1]
        _dd = _a1 - _a0; _pc = (_dd / _a0 * 100.0) if _a0 else 0.0
        fig.add_annotation(xref="x2 domain", yref="y2 domain", x=0.99, y=0.03,
                           xanchor="right", yanchor="bottom", showarrow=False,
                           text=f"<b>Δ Amp@op {_dd:+.1f} {unit}  ({_pc:+.0f}%)</b>",
                           font=dict(size=12,
                                     color="#dc3545" if _dd > 0 else "#1f9d55"),
                           bgcolor="rgba(255,255,255,0.9)",
                           bordercolor="#cbd5e1", borderwidth=1, borderpad=5)
    # Líneas de LÍMITE REALES de la máquina (alarma/danger configurados para ESTE
    # sensor; section-specific turbina≠generador). NO se inventa: si la máquina no
    # tiene setpoint para el sensor, no se dibuja línea (cae a la zona ISO en la tabla).
    _sp = _label_setpoint(iid, items[0][1].get("sensor_label", "")) if items else None
    _ymax = _ampmax
    if _sp:
        for _val, _c, _nm in ((_sp[0], "#e8890c", "Alarma"), (_sp[1], "#dc3545", "Danger")):
            if _val and _val > 0:
                fig.add_hline(y=float(_val), line=dict(color=_c, width=1.3, dash="dash"),
                              annotation_text=f"{_nm} {float(_val):g}",
                              annotation_position="top left",
                              annotation_font=dict(size=9.5, color=_c), row=2, col=1)
        _ymax = max(_ymax, float(_sp[1] or 0.0))
    fig.update_yaxes(title="Fase 1X (°) · lag", autorange="reversed", dtick=90, row=1, col=1)
    if _ymax > 0:
        fig.update_yaxes(title=f"Amplitud ({unit})", range=[0, _ymax * 1.12], row=2, col=1)
    else:
        fig.update_yaxes(title=f"Amplitud ({unit})", rangemode="tozero", row=2, col=1)
    fig.update_xaxes(title="Velocidad (rpm)", row=2, col=1)
    _layout(fig, title, h=620)
    # _layout fuerza showlegend=False → reactivar DESPUÉS. Leyenda ABAJO (antes
    # chocaba con el título arriba) + margen superior para el título.
    fig.update_layout(showlegend=True, margin=dict(l=62, r=24, t=64, b=86),
                      title=dict(text=title, font=dict(size=15), x=0.5, xanchor="center",
                                 y=0.98, yanchor="top"),
                      legend=dict(orientation="h", y=-0.14, x=0.5, xanchor="center",
                                  font=dict(size=11)))
    return fig


def _render_overlay_metrics(iid, items, kind):
    """Tabla de métricas VITALES por toma para la comparación. La columna de
    severidad usa el LÍMITE REAL de la máquina (alarma/danger configurados para
    ese sensor, section-specific turbina≠generador); solo si la máquina no tiene
    setpoint cae a la zona ISO de la norma (marcada '(ISO)')."""
    from core.ui_industrial import html_table  # noqa: PLC0415
    rows = []
    _used_sp = False
    for lbl, se, op in items:
        unit = se.get("amp_unit", "µm pp")
        a_op = se.get("amp_at_op"); p_op = se.get("phase_at_op")
        cs = se.get("critical_speed_rpm"); q = se.get("q_factor")
        dphi = (se.get("critical_speed_phase_delta")
                or se.get("critical_speed_phase") or 0.0)
        # Severidad: PRIMERO el setpoint real de la máquina; si no hay, zona ISO.
        _sp = _label_setpoint(iid, se.get("sensor_label", ""))
        _st = _status_vs_setpoint(a_op, _sp)
        if _st:
            estado = _st[0]; _used_sp = True
        else:
            r = se.get("trajectory_speed") or []; a = se.get("trajectory_amp") or []
            p = se.get("trajectory_phase") or []
            zone = "—"
            try:
                _dg = _sweep_diag(tuple(float(v) for v in r), tuple(float(v) for v in a),
                                  tuple(float(v) for v in p), float(op or 0.0),
                                  "group2", "shaft_displacement", unit,
                                  "Bode" if kind == "bode" else "polar")
                zone = (_dg.get("structured", {}) or {}).get("iso_zone", "—") or "—"
            except Exception:  # noqa: BLE001
                pass
            estado = f"{zone} (ISO)"
        _mg = f"{(op - float(cs)) / op * 100.0:+.0f}%" if (op and cs) else "—"
        _row = [lbl,
                f"{float(a_op):.1f} {unit}" if a_op else "—",
                f"{float(p_op):.0f}°" if p_op is not None else "—",
                estado,
                f"{float(cs):.0f}" if cs else "—"]
        # Q y Δφ solo en Bode (en Polar quedaban vacíos → columna colapsada/fea).
        if kind == "bode":
            _row.append(f"{float(q):.1f}" if q else "—")
            _row.append(f"{float(dphi):.0f}°" if dphi else "—")
        _row.append(_mg)
        rows.append(_row)
    cols = ["Toma", "Amp @op", "Fase @op", "Estado", "Ncrit rpm"]
    if kind == "bode":
        cols += ["Q", "Δφ modo"]
    cols.append("Margen a op")
    st.markdown("**Lectura comparativa** (antes vs después)")
    html_table(cols, rows)
    _notas = []
    if _used_sp:
        _notas.append("Estado vs **límite configurado de la máquina** (alarma/danger "
                      "por sensor; turbina y generador tienen límites distintos).")
    if kind == "bode":
        _notas.append("Δφ modo = giro de fase en la crítica (≈180° ideal; menor → "
                      "amortiguamiento alto o precarga).")
    if _notas:
        st.caption(" · ".join(_notas))
    return cols, rows


def _build_overlay_scl_fig(iid, items, title="Comparación"):
    """Superpone los puntos de operación (y trayectorias) de varios Shaft
    Centerline en UN círculo de claro para comparar posición del muñón antes vs
    después. Color sólido por toma + leyenda con fecha."""
    rad = 1.0
    for _lbl, bd in items:
        _r = float(bd.get("clearance_radial") or 0.0)
        if _r <= 0:
            _tx = np.asarray(bd.get("trajectory_x_gap") or [], float)
            _ty = np.asarray(bd.get("trajectory_y_gap") or [], float)
            _r = (max(float(np.nanmax(np.hypot(_tx, _ty))) if _tx.size else
                      float(bd.get("y_gap_at_op") or 0.0), 1.0) * 1.3)
        rad = max(rad, _r)
    fig = go.Figure(); th = np.linspace(0, 2 * np.pi, 180)
    fig.add_trace(go.Scatter(x=rad * np.cos(th), y=rad * np.sin(th), mode="lines",
                  line=dict(color="#334155", width=1.6), hoverinfo="skip",
                  showlegend=False))
    for frac, c in [(0.95, "#dc3545"), (0.30, "#0ea5e9")]:
        fig.add_trace(go.Scatter(x=rad * frac * np.cos(th), y=rad * frac * np.sin(th),
                      mode="lines", line=dict(color=c, width=1, dash="dot"),
                      hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[0], y=[-rad], mode="markers+text",
                  marker=dict(color="#64748b", size=9, symbol="circle-open",
                              line=dict(color="#334155", width=2)),
                  text=["reposo"], textposition="bottom center", hoverinfo="skip",
                  showlegend=False))
    import re as _rq  # noqa: PLC0415
    unit = (items[0][1].get("gap_unit", "µm") if items else "µm") or "µm"
    _by_date = []  # (date, ecc, gx, gy) para la Δ antes→después
    _emax = max((float(bd.get("eccentricity_ratio") or 0.0) for _, bd in items),
                default=0.0)
    for idx, (lbl, bd) in enumerate(items):
        col = _CMP_COLORS[idx % len(_CMP_COLORS)]
        gx = float(bd.get("x_gap_at_op") or 0.0); gy = float(bd.get("y_gap_at_op") or 0.0)
        ecc = float(bd.get("eccentricity_ratio") or 0.0)
        tx = np.asarray(bd.get("trajectory_x_gap") or [], float)
        ty = np.asarray(bd.get("trajectory_y_gap") or [], float)
        if tx.size and ty.size:
            fig.add_trace(go.Scatter(x=tx, y=ty, mode="lines",
                          line=dict(color=col, width=1.2), hoverinfo="skip",
                          showlegend=False, opacity=0.5))
        # Punto de operación + VALOR ε etiquetado (como amp@op en bode/polar);
        # el de mayor ε arriba, el otro abajo, para no solaparse.
        _tp = "top center" if ecc >= _emax else "bottom center"
        fig.add_trace(go.Scatter(x=[gx], y=[gy], mode="markers+text", name=lbl,
                      marker=dict(color=col, size=15, line=dict(color="#fff", width=1.5)),
                      text=[f" ε {ecc:.2f} "], textposition=_tp,
                      textfont=dict(size=10.5, color=col)))
        _md = _rq.search(r"(\d{4}-\d{2}-\d{2})", str(lbl))
        _by_date.append((_md.group(1) if _md else str(idx), ecc, gx, gy))
    # Δ ε + cuánto se MOVIÓ el muñón antes→después (el titular del centerline).
    _sd = sorted(_by_date, key=lambda x: x[0])
    if len(_sd) >= 2:
        _de = _sd[-1][1] - _sd[0][1]
        _mov = float(np.hypot(_sd[-1][2] - _sd[0][2], _sd[-1][3] - _sd[0][3]))
        fig.add_annotation(xref="paper", yref="paper", x=0.99, y=0.02,
                           xanchor="right", yanchor="bottom", showarrow=False,
                           text=f"<b>Δε {_de:+.2f} · muñón movió {_mov:.0f} {unit}</b>",
                           font=dict(size=12,
                                     color="#dc3545" if _de > 0 else "#1f9d55"),
                           bgcolor="rgba(255,255,255,0.9)",
                           bordercolor="#cbd5e1", borderwidth=1, borderpad=5)
    _axr = rad * 1.4
    fig.update_xaxes(title=f"Horizontal H ({unit})", scaleanchor="y", scaleratio=1,
                     zeroline=True, range=[-_axr, _axr])
    fig.update_yaxes(title=f"Vertical V ({unit}) · arriba +", zeroline=True,
                     range=[-_axr, _axr])
    _layout(fig, title, h=560)
    fig.update_layout(showlegend=True,
                      legend=dict(orientation="h", y=-0.14, x=0.5, xanchor="center",
                                  font=dict(size=11)))
    return fig


def _scl_status(ecc):
    """Estado del muñón por ε = excentricidad / CLARO REAL del cojinete (el claro
    sale del dossier de la máquina). ε→1 = muñón contra el metal. Umbrales de
    práctica de cojinete hidrodinámico (API/Bently): ≥0.90 danger, ≥0.75 alarma."""
    if ecc >= 0.90:
        return "Danger (ε≥0.90)"
    if ecc >= 0.75:
        return "Alarma (ε≥0.75)"
    return "OK (ε<0.75)"


def _render_overlay_scl_metrics(items):
    """Tabla comparativa de Shaft Centerline: estado por ε + ε, ángulo de actitud
    y claro diametral por toma. ε es fracción del claro REAL → estado con respaldo."""
    from core.ui_industrial import html_table  # noqa: PLC0415
    rows = []
    for lbl, bd in items:
        ecc = float(bd.get("eccentricity_ratio") or 0.0)
        att = float(bd.get("attitude_angle") or 0.0)
        cl = float(bd.get("clearance_radial") or 0.0) * 2
        rows.append([lbl, _scl_status(ecc), f"{ecc:.2f}", f"{att:.0f}°",
                     f"{cl:.0f} µm" if cl else "—"])
    _cols = ["Toma", "Estado", "ε excentricidad", "Ángulo actitud", "Claro diametral"]
    st.markdown("**Lectura comparativa** (antes vs después)")
    html_table(_cols, rows)
    st.caption("Estado por **ε = excentricidad / claro real** del cojinete (umbrales "
               "de cojinete hidrodinámico: ε≥0.90 danger, ≥0.75 alarma). ε→1 = muñón "
               "contra el metal.")
    return _cols, rows


def _view_saved_bode(kind="bode", key="bode_hist"):
    """Visor de histórico: ver snapshots de Bode/Polar guardados SIN subir CSV.
    Espejo de _view_saved_scl (SCL ya lo tenía; Bode/Polar no → el usuario no
    veía los Bode guardados al entrar sin CSV)."""
    from plotly.subplots import make_subplots  # noqa: PLC0415
    if kind == "polar":
        from core.polar_history import (list_polar_snapshots as _lst,  # noqa: PLC0415
                                         load_polar_snapshot as _load)
        _nm = "Polar"
    else:
        from core.bode_history import (list_bode_snapshots as _lst,  # noqa: PLC0415
                                        load_bode_snapshot as _load)
        _nm = "Bode"
    assets = _list_assets()
    if not assets:
        st.info("No hay máquinas registradas.")
        return
    tags = [t for _i, t in assets]
    _def = tags.index(cur_asset) if cur_asset in tags else 0
    c0, c1 = st.columns([1, 2])
    tsel = c0.selectbox("Máquina", tags, index=_def, key=f"{key}_as")
    iid = assets[tags.index(tsel)][0]
    snaps = _lst(iid) or []
    if not snaps:
        st.info(f"Sin snapshots de {_nm} guardados en **{tsel}**.")
        return
    opts = {f"{(s.get('corrida_label') or '—')} · {s.get('timestamp','')[:16]} · "
            f"{s.get('n_sensors', 0)} sensor(es)": s["snapshot_id"] for s in snaps}
    sel = c1.multiselect(f"Snapshot(s) de {_nm} guardados", list(opts),
                         default=list(opts)[:1], key=f"{key}_sel")
    _cmp = st.toggle(
        "📊 Comparar en un solo gráfico (superponer antes vs después)",
        value=False, key=f"{key}_cmp",
        help="Selecciona 2–3 tomas (ej. 3-nov antes y 17-nov después) y las dibuja "
             "SUPERPUESTAS en la misma gráfica para ver el cambio.")
    if _cmp and len(sel) >= 2:
        items = []
        for lbl in sel[:3]:
            snap = _load(iid, opts[lbl])
            if not snap:
                continue
            _date = (snap.get("timestamp", "") or "")[:10]
            _op = float(snap.get("operating_speed_rpm") or 0.0)
            for se in snap.get("sensors", []):
                items.append((f"{se.get('sensor_label', '')} · {_date}", se, _op))
        if len(sel) > 3:
            st.caption("⚠ Máximo 3 tomas en la comparación — se usan las 3 primeras.")
        if len(items) >= 2:
            if kind == "polar":
                fig, _cap = _build_overlay_polar_fig(iid, items,
                                                     title=f"Comparación · {_nm} · {tsel}")
                st.plotly_chart(fig, use_container_width=True, config=_NOBAR)
                st.caption(_cap)
            else:
                fig = _build_overlay_bode_fig(iid, items,
                                              title=f"Comparación · {_nm} · {tsel}")
                st.plotly_chart(fig, use_container_width=True, config=_NOBAR)
                st.caption("Comparación superpuesta · cada color = una toma · "
                           "misma orientación de fase (arriba) y amplitud (abajo).")
            _cm_cols, _cm_rows = _render_overlay_metrics(iid, items, kind)
            _download_fig_table_button(
                fig, _cm_cols, _cm_rows,
                _vfile(f"Comparacion {_nm} {tsel}"), key=f"{key}_cmp_dl",
                table_title="Lectura comparativa", table_frac=0.72)
        else:
            st.info("Selecciona al menos 2 tomas con datos para comparar.")
        return
    # Escala radial COMPARTIDA por sección (turbina/generador): el máximo de
    # amplitud entre TODOS los cojinetes de la misma sección en las tomas
    # seleccionadas → todos los polares de una sección usan la MISMA escala
    # (regla de análisis), distinta entre secciones. Pre-pasada barata.
    _sec_scale = {}
    if kind == "polar":
        for _lbl in sel:
            _sn = _load(iid, opts[_lbl])
            if not _sn:
                continue
            for _se in _sn.get("sensors", []):
                _rp = np.asarray(_se.get("trajectory_speed") or [], float)
                _ap = np.asarray(_se.get("trajectory_amp") or [], float)
                if _rp.size < 3 or _ap.size != _rp.size:
                    continue
                _, _aa = _smooth_xy(_rp, _ap)
                if not len(_aa):
                    continue
                _seck = _bearing_section(iid, _se.get("sensor_label", ""))
                _sec_scale[_seck] = max(_sec_scale.get(_seck, 0.0),
                                        float(np.nanmax(_aa)))
    for lbl in sel:
        snap = _load(iid, opts[lbl])
        if not snap:
            continue
        op = float(snap.get("operating_speed_rpm") or 0.0)
        for se in snap.get("sensors", []):
            r = np.asarray(se.get("trajectory_speed") or [], float)
            a = np.asarray(se.get("trajectory_amp") or [], float)
            p = np.asarray(se.get("trajectory_phase") or [], float)
            if r.size < 3 or a.size != r.size:
                continue
            slab = se.get("sensor_label", "")
            unit = se.get("amp_unit", "µm pp")
            rr, ar = _smooth_xy(r, a)
            cs = se.get("critical_speed_rpm")
            _saved_cap = None
            if kind == "polar":
                _date = (snap.get("timestamp", "") or "")[:10]
                _ttl = f"Polar · {slab}" + (f" · {_date}" if _date else "")
                _rov = _sec_scale.get(_bearing_section(iid, slab), 0.0)
                fig, _saved_cap = _build_saved_polar_fig(iid, slab, r, a, p, unit,
                                                         op, cs, _ttl, rad_override=_rov)
            else:
                _date = (snap.get("timestamp", "") or "")[:10]
                fig = _build_saved_bode_fig(iid, slab, r, a, p, unit, op, se, _date)
            st.plotly_chart(fig, use_container_width=True, config=_NOBAR)
            if _saved_cap:
                st.caption(_saved_cap)
            _a_op = se.get("amp_at_op"); _p_op = se.get("phase_at_op")
            _q = se.get("q_factor")
            _bits = []
            if _a_op:
                _bits.append(f"amp@op {float(_a_op):.1f} {unit} ∠{float(_p_op or 0):.0f}°")
            if cs:
                _bits.append(f"Ncrit {float(cs):.0f} rpm"
                             + (f" · Q {float(_q):.1f}" if _q else ""))
            _bits.append(f"op {op:.0f} rpm")
            if kind == "polar" and _rov and _rov > 0:
                _sx = "turbina" if _bearing_section(iid, slab) == "driver" else "generador"
                _bits.append(f"escala sección {_sx} {_rov:.0f} {unit}")
            st.caption(" · ".join(_bits))


def _op_amp_steady(rpm, amp, phase, op):
    """Amplitud 1X a la velocidad de operación = mediana VECTORIAL de todas las vueltas
    dentro de ±2 % de op (estado estable). Antes se interpolaba la curva en op y caía en
    1–2 vueltas sueltas del rpm máximo (cuantizado): rotor kit 09:32 → Y 4.3 / X 1.0 mil
    cuando el estable era 3.3 / 2.1."""
    r = np.asarray(rpm, float); a = np.asarray(amp, float); p = np.asarray(phase, float)
    if not r.size or not op:
        return 0.0
    m = np.isfinite(r) & np.isfinite(a) & np.isfinite(p) & (np.abs(r - op) <= 0.02 * op)
    if m.sum() < 5:
        k = int(np.nanargmin(np.abs(r - op)))
        return float(a[k])
    z = a[m] * np.exp(1j * np.radians(p[m]))
    return float(abs(np.median(z.real) + 1j * np.median(z.imag)))


def _sweep_controls(sw, key):
    rpm = np.asarray(sw.rpm, float)
    amp_c = np.asarray(sw.amp, float); phase_c = np.asarray(sw.phase, float)
    # Keys POR SENSOR: así op/comp/slow-roll NO se "pegan" entre sensores (antes
    # al ver el turbina y luego el generador, la rpm de operación se arrastraba).
    import re as _rk
    _sk = f"{key}_{_rk.sub(r'[^0-9A-Za-z]', '', str(sw.label or ''))[:16]}"
    # Botón de ajustes estilo Shaft Centerline (popover flotante, la gráfica manda).
    st.markdown(
        "<style>div[data-testid='stPopover'] button{border-radius:9px;"
        "border:1px solid #cbd5e1;background:#fff;padding:5px 14px;"
        "font:600 12.5px 'IBM Plex Sans';color:#1e293b}"
        "div[data-testid='stPopover'] button:hover{border-color:#12305e;"
        "color:#12305e}</style>", unsafe_allow_html=True)
    _tb1, _tb2 = st.columns([5, 1], vertical_alignment="center")
    with _tb2:
        _pop = st.popover("⚙ Ajustes", use_container_width=True)
    with _pop:
        op = st.number_input("RPM operación",
                             value=float(round(float(np.nanmax(sw.rpm)))),
                             step=100.0, key=f"{_sk}_op")
        grp = st.selectbox("Grupo ISO 20816-2", ["group1", "group2"], index=1,
                           key=f"{_sk}_g")
        mt = st.selectbox("Medición", ["Desplazamiento eje (prox)",
                                       "Velocidad carcasa (acel/vel)"],
                          key=f"{_sk}_m")
        mtype = "casing_velocity" if mt.startswith("Velocidad") else "shaft_displacement"
        # Unidad = la del barrido (como se midió: mil pp en el maletín, µm pp en System1)
        unit = ("mm/s rms" if mtype == "casing_velocity"
                else (sw.unit if ("mil" in (sw.unit or "") or "µm" in (sw.unit or "")) else "µm pp"))
        # Bently 5-5: el Bode de desplazamiento SIN compensar "miente" (el runout
        # distorsiona y oculta la vibración dinámica). Por eso para proximidad la
        # compensación de giro lento viene ACTIVADA por defecto.
        comp = st.toggle("Compensar giro lento (runout)",
                         value=(mtype == "shaft_displacement"),
                         key=f"{_sk}_rc",
                         help="Resta el vector 1X de giro lento (runout eléctrico + "
                              "mecánico/arqueo) medido a baja velocidad. Sin esto el "
                              "Bode/Polar puede MENTIR: pico de crítica corrido, "
                              "amplitud y fase falsas (Bently 5-5 / Eisenmann p64). "
                              "ON por defecto para desplazamiento de eje (prox).")
        _srvec = None
        if comp:
            _smin, _smax = float(np.nanmin(rpm)), float(np.nanmax(rpm))
            _sr_lo = float(round(_smin))
            _sr_hi = float(round(_smin + 0.20 * (_smax - _smin)))
            _sr_def = float(round(_smin + 0.05 * (_smax - _smin)))
            try:                            # giro lento del cojinete en Machines
                from core.rd_figures import bearing_slow_roll as _bsr  # noqa: PLC0415
                _msr = _bsr(_bearing_id(sw.label), cur_iid)
                if _msr > 0:
                    _sr_hi = max(_sr_hi, float(round(_msr)))
                    _sr_def = min(max(float(round(_msr)), _sr_lo), _sr_hi)
            except Exception:  # noqa: BLE001
                pass
            sr_thr = st.slider("Velocidad de giro lento (rpm)",
                               min_value=_sr_lo, max_value=_sr_hi, value=_sr_def,
                               step=10.0, key=f"{_sk}_srt")
            amp_c, phase_c, _sm, _sa, _sn = _runout_comp(rpm, sw.amp, sw.phase, sr_thr)
            _srvec = {"mag": _sm, "ang": _sa, "n": _sn, "thr": float(sr_thr),
                      "unit": unit}
            st.caption(f"⬤ Vector de giro lento restado: {_sm:.2f} {unit} ∠{_sa:.0f}° "
                       f"({_sn} muestras ≤ {sr_thr:.0f} rpm).")
        # Sentido de giro: la FASE DE ATRASO se cuenta OPUESTA al giro (Bently 5-6).
        # El polar se orienta con 0° de fase en la sonda y el ángulo creciendo
        # contra el giro → el vector apunta a la posición física del punto alto.
        # Default POR SECCIÓN del tren SGT300: la turbina (coj 1/2) gira CW (visto
        # 1→2); la CAJA DE ENGRANAJES INVIERTE el giro → gearbox+generador
        # (coj 3/4/5/6) giran CCW. (Confirmado por el usuario 2026-11-05.)
        _bsec = _bearing_id(sw.label)
        # Giro por SECCIÓN. Fuente única = config del activo (rotation_driver /
        # rotation_driven); planos 1,2,3 = driver (turbina + alta gearbox),
        # 4,5,6 = driven (baja gearbox + generador, tras la inversión). Si el
        # activo no tiene giro configurado → fallback SGT300 (1/2/3 CW, 4/5/6 CCW).
        _def_ccw = _bsec not in {"1", "2", "3"}      # fallback
        try:
            if cur_iid:
                from core.instance_state import get_instance  # noqa: PLC0415
                _ci = get_instance(cur_iid)
                _rd = (getattr(_ci, "rotation_driver", "") or "").upper().strip()
                _rv = (getattr(_ci, "rotation_driven", "") or "").upper().strip()
                _sec_rot = _rd if _bsec in {"1", "2", "3"} else _rv
                if _sec_rot in ("CW", "CCW"):
                    _def_ccw = (_sec_rot == "CCW")
        except Exception:  # noqa: BLE001
            pass
        try:                                # PRIORIDAD: giro del cojinete en Machines
            from core.rd_figures import bearing_rotation as _brot  # noqa: PLC0415
            _mr = _brot(_bsec, cur_iid)
            if _mr:
                _def_ccw = (_mr == "CCW")
        except Exception:  # noqa: BLE001
            pass
        _rot_opt = st.selectbox(
            "Sentido de giro (visto desde este extremo)",
            ["Antihorario (CCW)", "Horario (CW)"],
            index=(0 if _def_ccw else 1),
            key=f"{_sk}_rotsense",
            help="Bently 5-6: la fase de ATRASO se cuenta OPUESTA al sentido de "
                 "giro. El polar se orienta con 0° de fase en el ángulo físico de "
                 "la sonda (TDC=0°, R horario, L antihorario) y el ángulo creciendo "
                 "contra el giro. SGT300: planos 1/2/3 CW (turbina + alta gearbox); "
                 "4/5/6 CCW (baja gearbox + generador). Ajústalo si difiere.")
        st.session_state[f"_rotsense_{key}"] = _rot_opt.startswith("Anti")
    st.session_state[f"_srvec_{key}"] = _srvec
    diag = _sweep_diag(tuple(rpm.tolist()), tuple(amp_c.tolist()),
                       tuple(phase_c.tolist()), op, grp, mtype, unit,
                       "Bode" if key == "bode" else "polar")
    s = diag.get("structured", {})
    return op, unit, diag, s, s.get("iso_zone", "—"), amp_c, phase_c


_TREND_PAL = ["#12305e", "#e8890c", "#1f9d55", "#8b5cf6", "#0ea5e9", "#dc3545",
              "#84cc16", "#d946ef", "#14b8a6", "#f59e0b"]

# Claros DIAMETRALES de armado (µm) del gas generator SGT-300 — dossier OEM RW166
# (Section 05 Core Engine). Mismo modelo en SGT300A y SGT300B → por nº de cojinete.
# El cojinete de la TURBINA DE POTENCIA queda PENDIENTE (sin valor OEM) → auto.
_SGT300_CLEARANCE_UM = {
    "1": 152.0,   # Inlet bearing  (compresor/frío, muñón ~100 mm): Ø99.980 − Ø99.828
    "2": 317.0,   # CT bearing     (turbina/caliente, muñón ~150 mm): Ø150.006 − Ø149.689
    # Coj 4 = cojinete L.S. del gearbox (Sketch 'Y', journal Ø228.6 = 9", viewed
    # from L.S. end). Del PLANO del gearbox: CROWN clearance 0.254/0.305 mm
    # DIAMETRAL (vertical) → uso el máximo de armado 305 µm. (Joint/split
    # 0.173/0.249 mm es el claro horizontal, no gobierna la caída vertical.)
    "4": 305.0,
}
# Estimación de INGENIERÍA (no plano) para el generador Ø8" (203 mm): claro
# diametral ≈ 2.0 mils/in ≈ 406 µm. Con 1.5 mils/in (305) daba ε≥1 (imposible),
# así que 2.0 mils/in es el valor físico/típico de bearing de generador 8".
# Ajustar con el plano del generador cuando aparezca.
_SGT300_CLEARANCE_EST_UM = {"5": 406.0, "6": 406.0}


def _ecc_status(eps: float):
    """Semáforo por relación de excentricidad ε = |pos| / claro radial (Bently 12-13).
    ε→1 contacto/precarga · ε medio-alto = cargado normal · ε→0 centrado = riesgo de
    inestabilidad (oil whirl/whip, Bently 14; Eisenmann p267)."""
    if eps >= 0.95:
        return "CONTACTO / PRECARGA SEVERA", "#dc3545"
    if eps >= 0.50:
        return "CARGADO NORMAL", "#1f9d55"
    if eps >= 0.30:
        return "POCO CARGADO", "#e8890c"
    return "MUY CENTRADO · RIESGO WHIRL", "#dc3545"


# Convención de montaje de sondas por cojinete (SGT-300A/B, verificado al destapar,
# Bently 0°=arriba). Generador (cojinetes 5 y 6): sondas ARRIBA, X=45°R, Y=45°L.
# Turbina (cojinetes 1 y 2): sondas ABAJO, X=135°R, Y=135°L. Resto → turbina por default.
_GEN_BEARINGS = {"5", "6"}
# Sondas ARRIBA 45°R/45°L: generador (5/6) y gearbox (3/4) — mismo montaje
# (confirmado cliente SGT300A/B). Turbina (1/2) = ABAJO 135°R/135°L.
_PROBES_UP_45 = {"3", "4", "5", "6"}


def _bearing_id(*vals):
    """Primer número de cojinete (FUENTE ÚNICA: core.rd_figures.bearing_id)."""
    from core.rd_figures import bearing_id
    return bearing_id(*vals)


def _probe_angles(bid):
    """(ang_x, ang_y, zona) por cojinete (FUENTE ÚNICA: core.rd_figures)."""
    from core.rd_figures import probe_angles
    return probe_angles(bid, iid=cur_iid)       # ubicación de sondas desde Machines


def _gap_to_vh(dgx: np.ndarray, dgy: np.ndarray, ang_x: float = 135.0, ang_y: float = 135.0):
    """Convierte cambios de gap de las sondas a desplazamiento en el marco de máquina
    (H derecha+, V arriba+). Sondas: X en lado R a ang_x° y Y en lado L a ang_y° del
    tope (Bently 0°=arriba). La sonda mira radial hacia el centro, así que
    Δgap = −(d·n̂) con n̂_X=(sin ax, cos ax), n̂_Y=(−sin ay, cos ay). Se invierte el
    sistema 2×2 (det = sin(ax+ay)); 135/135 → turbina, 45/45 → generador."""
    ax = np.radians(float(ang_x)); ay = np.radians(float(ang_y))
    det = np.sin(ax + ay)
    if abs(det) < 1e-9:                       # geometría degenerada: cae al caso 135
        a = np.sqrt(0.5)
        return (dgy - dgx) / (2.0 * a), (dgx + dgy) / (2.0 * a)
    H = (-np.cos(ay) * dgx + np.cos(ax) * dgy) / det
    V = (-np.sin(ay) * dgx - np.sin(ax) * dgy) / det
    return H, V


def _add_probe_glyphs(fig, R, ax_deg, ay_deg, lbl_x, lbl_y, with_cone=True, with_top=True,
                      row=None, col=None):
    """Sondas de proximidad tipo dibujo técnico. FUENTE ÚNICA: core.orbit_render
    (el MISMO dibujo que usan los reportes diario/semanal/mensual)."""
    from core.orbit_render import add_probe_glyphs as _apg
    _apg(fig, R, ax_deg, ay_deg, lbl_x, lbl_y,
         with_cone=with_cone, with_top=with_top, row=row, col=col)


def _fmt_dt(s):
    from core.rd_figures import fmt_dt
    return fmt_dt(s)


def _orbit_data(b, fmode, ang_x, ang_y):
    """Órbita de un cojinete. FUENTE ÚNICA: core.rd_figures (→ core.orbit_render),
    la misma que usa el espejo de Live Monitoring y los reportes."""
    from core.rd_figures import orbit_data
    return orbit_data(b, fmode, ang_x, ang_y, iid=cur_iid)      # giro desde Machines


def _orbit_fig(b, d, R, ang_x, ang_y, fmode, h=560, compact=False):
    from core.rd_figures import orbit_figure
    return orbit_figure(b, d, R, ang_x, ang_y, fmode, h=h, compact=compact)


def _orbit_add_cell(fig, bb, d, R, ang_x, ang_y, row, col):
    from core.rd_figures import orbit_add_cell
    orbit_add_cell(fig, bb, d, R, ang_x, ang_y, row, col)


def _trend_setpoint(tr):
    """(alarma, danger, unidad) de una Trend por token coj/eje/letra."""
    if tr.axis in ("X", "Y", "Z"):
        for _l in ("D", "A", "V", ""):
            if (tr.bearing, tr.axis, _l) in _SP_LUT:
                return _SP_LUT[(tr.bearing, tr.axis, _l)]
    k = _sp_tok(tr.label or "")
    if k and k in _SP_LUT:
        return _SP_LUT[k]
    return None


def _uploaded_trend_block():
    """Tendencias de alta tasa subidas como CSV de System1 (eje de tiempo, ~1 Hz).
    SIN suavizado: la gracia es ver el evento (spike/caída) que el rollup de Live
    promedia y pierde. Recorte de ventana en tiempo + alarma/danger como en SCL."""
    import datetime as _dt
    trs = rec.trends
    labels = [t.label for t in trs]
    tmap = {t.label: t for t in trs}
    sel = st.multiselect("Sensores (uno o varios)", labels, default=labels,
                         key="utr_chs")
    if not sel:
        st.info("Elegí al menos un sensor.")
        return
    # Prefill de alarma/danger desde setpoint del cojinete, si lo hay.
    _a0 = _d0 = 0.0
    for l in sel:
        _sp = _trend_setpoint(tmap[l])
        if _sp:
            _a0, _d0 = float(_sp[0]), float(_sp[1])
            break
    _raw_day = min(tmap[l].times[0] for l in sel if len(tmap[l].times))

    # ---- Controles en popover (la gráfica manda, estilo Shaft Centerline) ----
    _pop = st.popover("⚙ Ajustes", use_container_width=False)
    with _pop:
        off_h = 0.0
        _shift = _dt.timedelta(0)
        # Tiempos DESPLAZADOS por sensor (el crudo no se toca).
        stimes = {l: [t + _shift for t in tmap[l].times] for l in sel}
        g0 = min(stimes[l][0] for l in sel if stimes[l])
        g1 = max(stimes[l][-1] for l in sel if stimes[l])
        if g1 > g0:
            win = st.slider("Ventana de tiempo (recorte)", min_value=g0, max_value=g1,
                            value=(g0, g1), step=_dt.timedelta(seconds=1),
                            format="MM/DD HH:mm:ss", key="utr_win",
                            help="Arrastrá para quedarte con un tramo: quitar la cola "
                                 "detenida, aislar el evento, etc.")
            lo, hi = win
        else:
            lo, hi = g0, g1
        hide_stop = st.checkbox("Ocultar tramo detenido (rpm≈0 / sin velocidad)",
                                value=False, key="utr_hidestop",
                                help="Quita las muestras sin velocidad válida "
                                     "(la rampa del gap tras la parada).")
        spd_on = st.checkbox("Superponer RPM (eje derecho)", key="utr_rpm",
                             help="Vibración vs velocidad durante el evento.")
        # Alarma / Danger: SOLO lectura — salen de la configuración de la máquina
        # (Machines), los mismos valores que usa todo el sistema.
        al, dg = float(_a0 or 0.0), float(_d0 or 0.0)
        _u0 = next((tmap[l].unit for l in sel if tmap[l].unit), "")
        if al or dg:
            st.markdown(
                "<div style='display:flex;gap:18px;flex-wrap:wrap;font-size:14px;margin-top:4px'>"
                f"<span><span style='display:inline-block;width:9px;height:9px;border-radius:50%;"
                f"background:#e8890c;margin-right:6px'></span>Alarma <b style='font-family:IBM Plex Mono'>"
                f"{al:g} {_u0}</b></span>"
                f"<span><span style='display:inline-block;width:9px;height:9px;border-radius:50%;"
                f"background:#dc3545;margin-right:6px'></span>Danger <b style='font-family:IBM Plex Mono'>"
                f"{dg:g} {_u0}</b></span></div>", unsafe_allow_html=True)
            st.caption("Desde la configuración de la máquina (Machines).")
        else:
            st.caption("Sin Alarma / Danger configurados para estos sensores — se definen en Machines.")

    def _crop(lab):
        """(times, values, speed) del sensor en la ventana [lo,hi] (tiempos ya
        desplazados; + sin tramo detenido si aplica)."""
        t = stimes[lab]
        tr = tmap[lab]
        y = tr.values
        s = tr.speed if tr.speed.size == y.size else np.full(y.size, np.nan)
        idx = [i for i in range(len(t)) if lo <= t[i] <= hi]
        if hide_stop:
            idx = [i for i in idx if np.isfinite(s[i]) and s[i] > 50]
        if not idx:
            return [], np.array([]), np.array([])
        return [t[i] for i in idx], y[np.asarray(idx)], s[np.asarray(idx)]

    # APHT (curso p.71, 94–95): la FASE va en su propio panel (grados), no en el eje
    # de amplitud. Las series en ° se separan y se dibujan debajo.
    _sel_ph = [l for l in sel if (tmap[l].unit or "") == "°"]
    _sel_amp = [l for l in sel if l not in _sel_ph]
    fig = go.Figure()
    units, ends, t_min, t_max = set(), [], None, None
    for i, lab in enumerate(_sel_amp):
        tr = tmap[lab]
        ts, ys, _ = _crop(lab)
        if not len(ts):
            continue
        units.add(tr.unit or "")
        col = _TREND_PAL[i % len(_TREND_PAL)]
        fig.add_trace(go.Scatter(
            x=ts, y=ys, mode="lines", name=lab,
            line=dict(color=col, width=1.2),      # sin spline: el evento es real
            hovertemplate=f"<b>{lab}</b><br>%{{x|%d %b %H:%M:%S}}<br>"
                          f"%{{y:.1f}} {tr.unit or ''}<extra></extra>"))
        _ok = np.isfinite(ys)
        if _ok.any():
            _im = int(np.nanargmax(np.where(_ok, ys, -np.inf)))
            fig.add_trace(go.Scatter(x=[ts[_im]], y=[ys[_im]], mode="markers",
                          marker=dict(color=col, size=7, symbol="circle-open",
                                      line=dict(width=1.6)), showlegend=False,
                          hovertemplate=f"<b>pico {lab}</b><br>%{{x|%d %b %H:%M:%S}}<br>"
                                        f"%{{y:.1f}} {tr.unit or ''}<extra></extra>"))
            ends.append((ts[_im], ys[_im], col))
        t_min = ts[0] if t_min is None else min(t_min, ts[0])
        t_max = ts[-1] if t_max is None else max(t_max, ts[-1])
    if not fig.data and not _sel_ph:
        st.warning("Sin datos en la ventana elegida.")
        return
    # Etiqueta del pico: a la DERECHA del marcador (no lo tapa), chica y legible.
    for xt, yv, col in ends:
        fig.add_annotation(x=xt, y=yv, text=f"{yv:.0f}", showarrow=False,
                           xanchor="left", xshift=8, yanchor="middle",
                           font=dict(color=col, size=10, family="IBM Plex Mono"),
                           bgcolor="rgba(255,255,255,0.78)",
                           bordercolor=col, borderwidth=0.6, borderpad=1)
    spd_axis = False
    if spd_on:
        _seen = set()
        for lab in sel:
            tr = tmap[lab]
            key_m = tr.machine or "máquina"
            rts, _, rsp = _crop(lab)
            if key_m in _seen or not len(rts) or not np.isfinite(rsp).any():
                continue
            _seen.add(key_m)
            fig.add_trace(go.Scatter(
                x=rts, y=rsp, mode="lines", name=f"RPM {key_m}",
                yaxis="y2", line=dict(color="#8090a6", width=1.2, dash="dot"),
                hovertemplate=f"<b>RPM {key_m}</b><br>%{{x|%d %b %H:%M:%S}}<br>"
                              f"%{{y:,.0f}} rpm<extra></extra>"))
            spd_axis = True
    for val, col, nm in ((al, "#e8890c", "Alarma"), (dg, "#dc3545", "Danger")):
        if val and val > 0:
            fig.add_hline(y=val, line=dict(color=col, width=1.4, dash="dash"),
                          annotation_text=f"{nm} {val:g}", annotation_position="top left",
                          annotation_font=dict(size=10, color=col, family="IBM Plex Mono"),
                          annotation_bgcolor="rgba(255,255,255,0.8)")
    _unit = next(iter(units)) if len(units) == 1 else "mixto"
    _var = trs[0].variable or "Direct"
    fig = _layout(fig, f"Tendencia de alta tasa · {_var}", h=520)
    fig.update_xaxes(title="", showgrid=True, gridcolor="rgba(120,140,170,.12)",
                     showline=True, linecolor="#d9e1ec",
                     rangeslider=dict(visible=False))
    fig.update_layout(
        yaxis=dict(title=f"{_var} ({_unit or 'a.u.'})", showgrid=True,
                   gridcolor="rgba(120,140,170,.12)", zeroline=False),
        showlegend=True, hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5,
                    font=dict(size=12), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=64, r=78 if spd_axis else 52, t=52, b=64),
        plot_bgcolor="white", paper_bgcolor="white")
    if spd_axis:
        fig.update_layout(yaxis2=dict(title="RPM", overlaying="y", side="right",
                                      showgrid=False, color="#5a6b85",
                                      rangemode="tozero"))
    # Batido del 1X en arranque/parada: otra componente casi en 1X (pieza que gira con
    # el eje y desliza) hace pulsar la amplitud. Se sombrea el tramo y se explica abajo.
    _beats = []
    if _DATA_SRC == _SRC_WM:
        from core.spectrum_diagnostics import detect_1x_beat
        for lab in _sel_amp:
            tr = tmap[lab]
            if (tr.variable or "") != "1X" or tr.speed.size != tr.values.size or not stimes[lab]:
                continue
            _t0d = stimes[lab][0]
            _tsec = np.array([(x - _t0d).total_seconds() for x in stimes[lab]])
            try:
                _bt = detect_1x_beat(_tsec, tr.values, tr.speed)
            except Exception:  # noqa: BLE001
                _bt = {"found": False}
            if _bt.get("found"):
                _beats.append((lab, tr.unit or "", _t0d, _bt))
    for _k, (lab, _u, _t0d, _bt) in enumerate(_beats[:1]):
        _x0 = _t0d + _dt.timedelta(seconds=_bt["t0"])
        _x1 = _t0d + _dt.timedelta(seconds=_bt["t1"])
        fig.add_vrect(x0=_x0, x1=_x1, fillcolor="#e8890c", opacity=0.08, line_width=0,
                      annotation_text=f"Batido del 1X · período ≈{_bt['period_s']:.1f} s",
                      annotation_position="top left",
                      annotation_font=dict(size=11, color="#b4630a"))
    if fig.data:
        st.plotly_chart(fig, use_container_width=True, config=_NOBAR)
        _download_fig_button(fig, _vfile("Tendencia alta tasa"), key="utrend")
    for lab, _u, _t0d, _bt in _beats:
        _uu = f" {_u}" if _u else ""
        st.markdown(
            "<div style='border-left:4px solid #e8890c;background:#f8fafc;border:1px solid "
            "#e2e8f2;border-radius:8px;padding:11px 15px;margin-top:8px'>"
            "<span style='background:#e8890c;color:#fff;border-radius:6px;padding:2px 9px;"
            "font:700 11px IBM Plex Mono'>BATIDO 1X</span>  "
            f"<b style='font-size:13px'>{lab} · batido del 1X en el arranque · período "
            f"≈{_bt['period_s']:.1f} s</b>"
            "<div style='color:#3a4c66;font-size:12.5px;margin-top:5px'>"
            f"Entre {_bt['rpm_lo']:,.0f} y {_bt['rpm_hi']:,.0f} rpm el 1X sube y baja de "
            f"{_bt['amp_lo']:.1f} a {_bt['amp_hi']:.1f}{_uu} de forma periódica. Un desbalance da un "
            "1X liso; un batido así significa que hay una segunda componente casi a la misma "
            f"frecuencia del 1X (aquí ≈{_bt['order']:.4f}X: se queda {_bt['delta'] * 100:.2f} % atrás). "
            "Una pieza que gira con el eje pero desliza (buje en su alojamiento, acople, correa) da "
            "esta firma. Confírmalo en el Polar (lazos repetidos sobre la crítica) y en el Espectro."
            "</div></div>", unsafe_allow_html=True)
    if _sel_ph:
        figp = go.Figure()
        for j, lab in enumerate(_sel_ph):
            ts, ys, _ = _crop(lab)
            if not len(ts):
                continue
            col = _TREND_PAL[(len(_sel_amp) + j) % len(_TREND_PAL)]
            figp.add_trace(go.Scatter(x=ts, y=ys, mode="markers", name=lab,
                                      marker=dict(color=col, size=3),
                                      hovertemplate=f"<b>{lab}</b><br>%{{x|%d %b %H:%M:%S}}<br>"
                                                    "%{y:.0f}°<extra></extra>"))
        figp = _layout(figp, "Fase 1X (atraso) · APHT", h=300)
        figp.update_xaxes(title="", showgrid=True, gridcolor="rgba(120,140,170,.12)")
        figp.update_yaxes(title="Fase (°)", range=[360, 0], dtick=90, showgrid=True,
                          gridcolor="rgba(120,140,170,.12)")
        figp.update_layout(showlegend=True, plot_bgcolor="white", paper_bgcolor="white",
                           legend=dict(orientation="h", yanchor="top", y=-0.18, x=0.5, xanchor="center"))
        st.plotly_chart(figp, use_container_width=True, config=_NOBAR)
        st.caption("Fase de atraso 0–360° (curso p.32–34). En estado estable la amplitud y la fase "
                   "1X casi no deben cambiar: cualquier cambio, arriba o abajo, es sospechoso (p.95).")
    _npts = sum(len(_crop(l)[0]) for l in sel)
    _dur = ((t_max - t_min).total_seconds() / 60.0) if (t_min and t_max) else 0
    _wnote = (" · ventana recortada" if (lo != g0 or hi != g1 or hide_stop) else "")
    _offn = (f" · reloj {off_h:+g} h" if _shift else "")
    st.caption(f"{len(sel)} sensor(es) · {_npts:,} muestras · {_dur:.0f} min "
               f"({t_min:%d %b %H:%M:%S} → {t_max:%H:%M:%S}){_wnote}{_offn} · {_unit}. "
               "Línea SIN suavizar (evento real). Círculo = pico. "
               "**⚙ Ajustes**: recortar la ventana en tiempo. Alarma/Danger desde Machines.")


def _trend_block():
    if rec.trends:
        _uploaded_trend_block()
        return
    if not hist_caps:
        st.info("**Tendencias** — overall vs tiempo. Requiere varias capturas en el "
                "tiempo (modo **Histórico del activo**).")
        return
    # Canales reales del registro (nombres System1), con su captura/eje para trend.
    chans = [c for c in rec.channels]
    labels = [c.label for c in chans]
    cmap = {c.label: c for c in chans}
    c1, c2, c3 = st.columns([3, 1, 1])
    with c1:
        sel = st.multiselect("Canales (uno o varios)", labels,
                             default=labels[:2] if len(labels) >= 2 else labels,
                             key="tr_chs")
    with c2:
        met = st.selectbox("Métrica", ["Overall pp", "RMS", "1X amp"], key="tr_met")
    with c3:
        win = st.selectbox("Ventana", ["Todo", "30 días", "7 días", "24 h"],
                           key="tr_win")
    rpm_on = st.checkbox("Superponer RPM (eje derecho) — comparar vibración vs velocidad",
                         key="tr_rpm")
    mk = {"Overall pp": "pp", "RMS": "rms", "1X amp": "1x"}[met]
    wlim = {"24 h": 30, "7 días": 180, "30 días": 800, "Todo": 5000}[win]
    if not sel:
        st.info("Elegí al menos un canal.")
        return
    _ct = tuple((c["point"], c["day"], c["time"], c["key"]) for c in hist_caps
                if c.get("point") and c.get("day") and c.get("time") and c.get("key"))

    fig = go.Figure()
    units_seen, n_pts, lim_lines = set(), 0, {}
    ends, t_min, t_max = [], None, None     # último punto de cada canal + rango X
    with st.spinner("Calculando tendencias…"):
        for i, lab in enumerate(sel):
            ch = cmap[lab]
            ts, vals, unit = _trend(_ct, ch.cap_point, mk, axis=ch.cap_axis, limit=wlim)
            if not ts:
                continue
            n_pts = max(n_pts, len(ts))
            units_seen.add(unit or ch.unit or "")
            col = _TREND_PAL[i % len(_TREND_PAL)]
            fig.add_trace(go.Scatter(
                x=ts, y=vals, mode="lines", name=lab,
                line=dict(color=col, width=1.7, shape="spline", smoothing=1.0),
                hovertemplate=f"<b>{lab}</b><br>%{{x|%d %b %H:%M}}<br>"
                              f"%{{y:.1f}} {unit or ''}<extra></extra>"))
            ends.append((ts[-1], vals[-1], col, lab))
            t_min = ts[0] if t_min is None else min(t_min, ts[0])
            t_max = ts[-1] if t_max is None else max(t_max, ts[-1])
            # alarma/danger configurados del canal (solo si la métrica es overall/pp)
            if mk == "pp":
                sp = _ch_setpoint(ch)
                if sp:
                    a, d, _su = sp
                    lim_lines.setdefault(round(a, 2), ("#e8890c", f"Alarma {lab}"))
                    lim_lines.setdefault(round(d, 2), ("#dc3545", f"Danger {lab}"))
    if not fig.data:
        st.warning("Sin datos para los canales elegidos.")
        return
    # VALOR ACTUAL al final de cada línea (marcador + etiqueta, color del canal)
    for xt, yv, col, lab in ends:
        fig.add_trace(go.Scatter(x=[xt], y=[yv], mode="markers",
                                 marker=dict(color=col, size=7),
                                 hoverinfo="skip", showlegend=False))
        fig.add_annotation(x=xt, y=yv, text=f"<b>{yv:.1f}</b>", showarrow=False,
                           xanchor="left", xshift=9, font=dict(color=col, size=12.5,
                           family="IBM Plex Mono"),
                           bgcolor="rgba(255,255,255,0.72)")
    # SUPERPONER RPM en el eje DERECHO (y2): una línea por keyphasor distinto de los
    # canales elegidos (turbina ~14000 / generador ~1800). Escala aparte de la vibración.
    rpm_on_axis = False
    if rpm_on:
        # dedupe por KEYPHASOR (turbina/generador), no por punto: 1XD y 2XD comparten
        # la turbina → una sola línea RPM, no dos iguales.
        _seen_kph, _rcol = set(), "#8090a6"
        for lab in sel:
            ch = cmap[lab]
            _kname = "turbina" if (ch.rpm or 0) > 5000 else "generador"
            if _kname in _seen_kph:
                continue
            rts, rvals, _ = _trend(_ct, ch.cap_point, "rpm", axis=ch.cap_axis, limit=wlim)
            if not rts:
                continue
            _seen_kph.add(_kname)
            fig.add_trace(go.Scatter(
                x=rts, y=rvals, mode="lines", name=f"RPM {_kname}", yaxis="y2",
                line=dict(color=_rcol, width=1.3, dash="dot", shape="spline", smoothing=1.0),
                hovertemplate=f"<b>RPM {_kname}</b><br>%{{x|%d %b %H:%M}}<br>"
                              f"%{{y:,.0f}} rpm<extra></extra>"))
            fig.add_annotation(x=rts[-1], y=rvals[-1], yref="y2", text=f"{rvals[-1]:,.0f}",
                               showarrow=False, xanchor="left", xshift=9,
                               font=dict(color=_rcol, size=11, family="IBM Plex Mono"),
                               bgcolor="rgba(255,255,255,0.72)")
            rpm_on_axis = True
    # líneas de alarma/danger (dedup por valor; etiqueta a la IZQUIERDA, dentro del
    # plot, sobre fondo claro → no se corta en el borde derecho).
    for val, (col, _txt) in lim_lines.items():
        _lbl = f"{'Danger' if col == '#dc3545' else 'Alarma'} {val:g}"
        fig.add_hline(y=val, line=dict(color=col, width=1.4, dash="dash"),
                      annotation_text=_lbl, annotation_position="top left",
                      annotation_font=dict(size=10.5, color=col, family="IBM Plex Mono"),
                      annotation_bgcolor="rgba(255,255,255,0.75)")
    _unit = next(iter(units_seen)) if len(units_seen) == 1 else "mixto"
    fig = _layout(fig, f"Tendencia · {met}", h=500)
    # Rango X PEGADO al inicio (sin padding a la izquierda) + ~6% a la derecha
    # para que quepa la etiqueta del valor actual al final de cada línea.
    _xr = None
    if t_min is not None and t_max is not None and t_max > t_min:
        _pad = (t_max - t_min) * 0.06
        _xr = [t_min, t_max + _pad]
    fig.update_xaxes(title="", showgrid=True, gridcolor="rgba(120,140,170,.12)",
                     showline=True, linecolor="#d9e1ec", range=_xr,
                     rangeslider=dict(visible=False))
    fig.update_layout(yaxis=dict(title=f"{met} ({_unit or 'a.u.'})", showgrid=True,
                                 gridcolor="rgba(120,140,170,.12)", zeroline=False))
    # leyenda ABAJO (no choca con el título) + márgenes amplios + hover unificado
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.14, xanchor="center", x=0.5,
                    font=dict(size=12), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=64, r=78 if rpm_on_axis else 52, t=52, b=72),
        hovermode="x unified",
        plot_bgcolor="white", paper_bgcolor="white")
    if rpm_on_axis:
        fig.update_layout(yaxis2=dict(title="RPM", overlaying="y", side="right",
                                      showgrid=False, color="#5a6b85",
                                      rangemode="tozero"))
    st.plotly_chart(fig, use_container_width=True, config=_NOBAR)
    _download_fig_button(fig, _vfile(f"Tendencia {met}"), key="trend")
    _nota = (f" · unidades {_unit}" if _unit != "mixto"
             else " · unidades mixtas (ojo: distinto tipo de medición)")
    st.caption(f"Ventana: {win} · {n_pts} puntos por canal · líneas punteadas = alarma "
               f"(ámbar) / danger (rojo) de la máquina{_nota}. Overall pp muestra límites "
               "(los setpoints son de overall).")


def _tabular_png(cols, rows, sevs, title="", subtitle=""):
    """Renderiza la tabla como PNG (header navy + zebra + columna de estado de
    color), clase System1. Devuelve bytes PNG para st.download_button."""
    import io

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SEV = {"ok": "#1f9d55", "warn": "#e8890c", "dang": "#dc3545", "info": "#8090a6"}
    headers = ["Estado"] + list(cols)          # col 0 = punto de color
    body = [["●"] + list(r) for r in rows]  # ● coloreado por severidad
    nrow, ncol = len(body), len(headers)
    fig_w = min(1.15 * ncol + 1.2, 16)
    fig_h = 0.5 * nrow + 1.1                    # ajustado al contenido (sin hueco)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    ax.axis("off")
    ax.set_position([0, 0, 1, 1])              # el axes llena TODO el frame
    # título compacto arriba (identifica máquina+fecha para el reporte); la tabla
    # llena el resto. Franja del título = fija en pulgadas → sin hueco muerto.
    _top = 1.0
    if title:
        _top = 1.0 - 0.62 / fig_h              # franja del título
        fig.text(0.010, 0.985, title, fontsize=13.5, fontweight="bold",
                 color="#12305e", va="top", ha="left")
        if subtitle:
            fig.text(0.010, 0.985 - 0.30 / fig_h, subtitle, fontsize=9.5,
                     color="#5a6b85", va="top", ha="left")
    # la tabla LLENA el frame (bbox), título ocupa la franja superior
    tbl = ax.table(cellText=body, colLabels=headers, cellLoc="center",
                   bbox=[0.006, 0.0, 0.988, _top])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    for j in range(ncol):                      # header navy
        h = tbl[0, j]
        h.set_facecolor("#12305e")
        h.get_text().set_color("white")
        h.get_text().set_fontweight("bold")
    for i in range(nrow):                       # filas + estado
        sv = SEV.get(sevs[i] if i < len(sevs) else "info", "#8090a6")
        for j in range(ncol):
            cc = tbl[i + 1, j]
            cc.set_facecolor("#f4f7fb" if i % 2 else "#ffffff")
            cc.get_text().set_color("#0b1f3a")
        cc0 = tbl[i + 1, 0]                      # punto de estado coloreado
        cc0.get_text().set_color(sv)
        cc0.get_text().set_fontsize(15)
        tbl[i + 1, 1].get_text().set_fontweight("bold")   # Sensor en negrita
    # anchos de columna PROPORCIONALES al contenido (con bbox las columnas son
    # iguales por defecto → 'Tipo' se apretaría). Estado fijo angosto.
    colw = []
    for j, h in enumerate(headers):
        if j == 0:
            colw.append(2.8)                   # 'Estado' + punto, que no se corte
            continue
        colw.append(max([len(str(h))] + [len(str(body[i][j])) for i in range(nrow)]))
    _tot = float(sum(colw)) or 1.0
    for j in range(ncol):
        w = colw[j] / _tot
        for i in range(nrow + 1):
            tbl[i, j].set_width(w)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _download_png_button(png_bytes, filename, key="wmdl"):
    """Botón de descarga clase mundial: data-URI (baja DIRECTO a Downloads con el
    nombre correcto, sin pasar por el endpoint /media de Streamlit que a veces da
    'Site wasn't available') + lluvia de sandías 🍉 al descargar."""
    import base64
    import html as _h
    import re as _re2

    import streamlit.components.v1 as _components
    b64 = base64.b64encode(png_bytes).decode()
    fn = _h.escape(filename, quote=True)
    eid = "wmdl_" + _re2.sub(r"[^a-zA-Z0-9]", "", str(key))[:24]  # id único por vista
    html = """
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@600&display=swap" rel="stylesheet">
<a id="__EID__" href="data:image/png;base64,__B64__" download="__FN__" onclick="wmMelons()"
   style="display:inline-flex;align-items:center;gap:9px;text-decoration:none;
          font-family:'IBM Plex Sans',system-ui,sans-serif;font-weight:600;font-size:13.5px;
          background:linear-gradient(135deg,#12305e,#274b7d);color:#fff;padding:10px 18px;
          border-radius:10px;border:1px solid #0e2547;box-shadow:0 2px 6px rgba(11,31,58,.18);
          transition:transform .08s ease,box-shadow .15s ease;cursor:pointer">
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#e8890c"
       stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
    <path d="M12 3v12"/><path d="m7 11 5 5 5-5"/><path d="M5 21h14"/></svg>
  Descargar imagen
</a>
<script>
const a=document.getElementById('__EID__');
a.onmouseenter=()=>{a.style.transform='translateY(-1px)';a.style.boxShadow='0 6px 16px rgba(11,31,58,.28)';};
a.onmouseleave=()=>{a.style.transform='none';a.style.boxShadow='0 2px 6px rgba(11,31,58,.18)';};
function wmMelons(){
  for(let i=0;i<30;i++){
    const m=document.createElement('div'); m.textContent='🍉';
    m.style.cssText='position:fixed;left:'+(Math.random()*100)+'vw;top:-24px;'+
      'font-size:'+(15+Math.random()*20)+'px;z-index:99999;pointer-events:none;'+
      'transition:transform '+(1.3+Math.random()*1.1)+'s ease-in,opacity .5s ease-out';
    document.body.appendChild(m);
    requestAnimationFrame(()=>{m.style.transform='translateY(130vh) rotate('+(Math.random()*720-360)+'deg)';});
    setTimeout(()=>{m.style.opacity='0';},1400);
    setTimeout(()=>{m.remove();},2600);
  }
}
</script>
"""
    html = html.replace("__EID__", eid).replace("__B64__", b64).replace("__FN__", fn)
    _components.html(html, height=58)


@st.cache_data(show_spinner=False)
def _fig_png_cached(fig_json):
    import plotly.io as _pio
    return _pio.from_json(fig_json).to_image(format="png", scale=2)


def _download_fig_button(fig, filename, key):
    """Descarga una figura Plotly como PNG (kaleido) con el mismo botón+sandías.
    Cacheado por contenido → no re-renderiza en cada interacción (kaleido es lento)."""
    try:
        import plotly.io as _pio
        png = _fig_png_cached(_pio.to_json(fig))
    except Exception:  # noqa: BLE001
        st.caption("Descarga PNG no disponible (kaleido).")
        return
    _download_png_button(png, filename, key=key)


def _table_png(cols, rows, title=""):
    """Tabla simple como PNG (header navy + zebra, sin columna de estado) para
    adjuntar debajo de un gráfico en la descarga."""
    import io

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol, nrow = len(cols), len(rows)
    fig_w = min(1.2 * ncol + 1.0, 16)
    # Más alto por fila + base → la última fila NO se recorta (antes el bbox
    # pegaba a y=0 y cortaba el borde inferior). Margen inferior (_bot) explícito.
    fig_h = 0.56 * nrow + (0.95 if title else 0.45)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    ax.axis("off")
    ax.set_position([0, 0, 1, 1])
    _bot = 0.06 / fig_h * 6.0          # ~6% de margen inferior relativo
    _bot = min(max(_bot, 0.04), 0.12)
    _top = 1.0 - (0.40 / fig_h if title else 0.02)
    if title:
        fig.text(0.010, 0.985, title, fontsize=9, fontweight="normal",
                 color="#5a6b85", va="top", ha="left")      # chico, suave, discreto
    tbl = ax.table(cellText=rows, colLabels=cols, cellLoc="center",
                   bbox=[0.006, _bot, 0.988, _top - _bot])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.4)
    for j in range(ncol):
        h = tbl[0, j]
        h.set_facecolor("#12305e")
        h.get_text().set_color("white")
        h.get_text().set_fontweight("bold")
    for i in range(nrow):
        for j in range(ncol):
            cc = tbl[i + 1, j]
            cc.set_facecolor("#f4f7fb" if i % 2 else "#ffffff")
            cc.get_text().set_color("#0b1f3a")
        tbl[i + 1, 0].get_text().set_fontweight("bold")
    colw = [max([len(str(cols[j]))] + [len(str(rows[i][j])) for i in range(nrow)])
            for j in range(ncol)]
    _tot = float(sum(colw)) or 1.0
    for j in range(ncol):
        for i in range(nrow + 1):
            tbl[i, j].set_width(colw[j] / _tot)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return _round_png(buf.getvalue())      # esquinas redondeadas


def _round_png(png_bytes, radius=18, border="#e2e8f2", border_w=2):
    """Redondea las esquinas de un PNG (fondo blanco) + marco fino → tablas con
    borde redondeado consistente con las de pantalla."""
    import io

    from PIL import Image, ImageDraw
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    w, h = im.size
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)
    im = Image.composite(im, Image.new("RGB", (w, h), "white"), mask)
    ImageDraw.Draw(im).rounded_rectangle([border_w // 2, border_w // 2,
                                          w - 1 - border_w // 2, h - 1 - border_w // 2],
                                         radius=radius, outline=border, width=border_w)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _combine_vertical(png_top, png_bottom, gap=22, bottom_frac=1.0):
    """Apila dos PNG verticalmente (centrados, fondo blanco) → un solo PNG.
    bottom_frac<1 reduce el de abajo a esa fracción del ANCHO del de arriba (la
    tabla es informativa → secundaria; el gráfico manda)."""
    import io

    from PIL import Image
    a = Image.open(io.BytesIO(png_top)).convert("RGB")
    b = Image.open(io.BytesIO(png_bottom)).convert("RGB")
    if bottom_frac and bottom_frac < 1.0 and b.width > 1:
        _nw = max(1, int(a.width * bottom_frac))
        _nh = max(1, int(b.height * _nw / b.width))
        b = b.resize((_nw, _nh), Image.LANCZOS)
    w = max(a.width, b.width)
    out = Image.new("RGB", (w, a.height + gap + b.height), "white")
    out.paste(a, ((w - a.width) // 2, 0))
    out.paste(b, ((w - b.width) // 2, a.height + gap))
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def _report_header_png(title, sub, width_px):
    """Banda de encabezado report-grade (navy + título + subtítulo + marca
    Watermelon) al ancho del gráfico, para encabezar la imagen exportada."""
    import io

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _dpi = 200
    _w = max(int(width_px), 600) / _dpi
    fig = plt.figure(figsize=(_w, 0.64), dpi=_dpi)
    fig.patch.set_facecolor("#12305e")
    fig.text(0.015, 0.64, title, color="white", fontsize=12.5, fontweight="bold",
             va="center", ha="left")
    if sub:
        fig.text(0.015, 0.25, sub, color="#aac4e6", fontsize=8.5, va="center", ha="left")
    fig.text(0.985, 0.5, "🍉 Watermelon System", color="#9fe0b4", fontsize=10.5,
             fontweight="bold", va="center", ha="right")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="#12305e")
    plt.close(fig)
    return buf.getvalue()


def _download_fig_table_button(fig, cols, rows, filename, key, table_title="",
                               table_frac=1.0, header=None):
    """Descarga el gráfico + tabla apilados en una sola imagen. header (dict con
    title/sub) antepone una banda de encabezado; table_frac<1 achica la tabla."""
    try:
        import io

        import plotly.io as _pio
        from PIL import Image
        top = _fig_png_cached(_pio.to_json(fig))
        if header:
            _tw = Image.open(io.BytesIO(top)).width
            _hd = _report_header_png(header.get("title", ""), header.get("sub", ""), _tw)
            top = _combine_vertical(_hd, top, gap=0)
        combined = _combine_vertical(top, _table_png(cols, rows, table_title),
                                     bottom_frac=table_frac)
    except Exception:  # noqa: BLE001
        _download_fig_button(fig, filename, key)
        return
    _download_png_button(combined, filename, key=key)


# ====================== DISPATCH DE VISTAS (una sola cadena) ======================
if view == "Tabular":
    from core.ui_industrial import dot, html_table
    grp = st.selectbox("Grupo ISO 20816-2", ["group2", "group1"], index=0, key="tab_grp",
                       help="group2 = eje montado (turbogeneradores, caso típico). "
                            "Define los límites de zona A/B/C/D.")

    def _meas(ch):
        """(tipo_es, measurement_type_iso|None, unidad, convención_amp)."""
        u = (ch.unit or "").lower()
        if "mm/s" in u or "mm / s" in u:
            return "Velocidad", "casing_velocity", ch.unit or "mm/s rms", "rms"
        if u.strip() in ("g", "g pk", "g rms") or "m/s2" in u or "m/s²" in u:
            return "Aceleración", None, ch.unit or "g", "rms"
        return "Desplazamiento", "shaft_displacement", ch.unit or "µm pp", "pp"

    def _conv(vv, mode):
        return float(np.ptp(vv)) if mode == "pp" else float(np.std(vv))

    def _ukind(u):
        """Familia+unidad base para comparar/convertir setpoints con seguridad."""
        u = (u or "").lower()
        if "mil" in u:
            return "disp", "mil"
        if "µm" in u or "um" in u or "μm" in u:
            return "disp", "um"
        if "mm/s" in u or "mm / s" in u:
            return "vel", "mm/s"
        if "in/s" in u or "ips" in u:
            return "vel", "in/s"
        if u.strip() in ("g", "g pk", "g rms") or "m/s2" in u or "m/s²" in u:
            return "accel", "g"
        return "", ""

    _DISP = {"um": 1.0, "mil": 25.4}       # a µm
    _VEL = {"mm/s": 1.0, "in/s": 25.4}     # a mm/s

    def _to(value, from_u, to_u):
        """Convierte value de from_u a to_u si misma familia; None si incompatible."""
        fk, fb = _ukind(from_u)
        tk, tb = _ukind(to_u)
        if not fk or not tk or fk != tk:
            return None
        if fk == "disp":
            return value * _DISP.get(fb, 1.0) / _DISP.get(tb, 1.0)
        if fk == "vel":
            return value * _VEL.get(fb, 1.0) / _VEL.get(tb, 1.0)
        return value if fb == tb else None

    # Setpoints configurados en la máquina (PRIORIDAD sobre la norma ISO).
    sensors_map, m_alert, m_danger, m_unit = _inst_cfg(cur_iid)
    import re as _re
    _cfg_used = False

    def _tok(s):
        """Token cojinete+eje(+letra) de un texto: '1XD DE turbina'→('1','X','D'),
        'GB_4XA'→('4','X','A'), 'BRG1 · X'→None (no tiene eje pegado al nº)."""
        m = _re.search(r"(\d+)\s*([XYZ])\s*([A-Z]?)",
                       (s or "").upper().replace(" ", "").replace("_", ""))
        return (m.group(1), m.group(2), m.group(3)) if m else None

    # LUT de setpoints por-sensor, por token (cojinete, eje, letra) → (alarma, danger, unidad).
    _sp_lut = {}
    for _s in (sensors_map or []):
        _t = _tok(_s.get("csv_match_pattern", ""))
        _a = float(_s.get("alarm", 0.0) or 0.0)
        _d = float(_s.get("danger", 0.0) or 0.0)
        if _t and _a > 0 and _d > 0:
            _sp_lut[_t] = (_a, _d, str(_s.get("unit_native", "") or ""))

    def _sensor_sp(c):
        """Setpoint configurado del canal: match por (cojinete, eje[, letra])."""
        if c.axis in ("X", "Y", "Z"):                 # cojinete (despl): letra = D
            for _l in ("D", "A", "V", ""):
                if (c.bearing, c.axis, _l) in _sp_lut:
                    return _sp_lut[(c.bearing, c.axis, _l)]
            return None
        k = _tok(c.source or c.label or "")           # gearbox canal único
        if k is None:
            return None
        if k in _sp_lut:
            return _sp_lut[k]
        for _l in ("D", "A", "V", ""):                # sin letra exacta, cualquiera
            if (k[0], k[1], _l) in _sp_lut:
                return _sp_lut[(k[0], k[1], _l)]
        return None

    rows = []
    img_rows = []            # filas planas (sin HTML) para la imagen PNG
    sev_list = []            # severidad por fila (para colorear la imagen)
    n_alarm = n_dang = 0
    for c in rec.channels:
        vv = c.v[np.isfinite(c.v)]
        if not vv.size:
            continue
        tipo, mtype, unit, mode = _meas(c)
        overall = _conv(vv, mode)
        # 1X / 2X por FFT (misma convención que la directa: pp = 2×pico, rms = pico/√2)
        a1 = a2 = ph1 = ph2 = None
        if c.fs_hz and c.rpm:
            w = vv - np.mean(vv)
            win = np.hanning(w.size)
            spc = np.fft.rfft(w * win)
            am = np.abs(spc) * 2.0 / np.sum(win)   # ganancia coherente del Hanning
            frq = np.fft.rfftfreq(w.size, 1.0 / c.fs_hz)
            f1 = c.rpm / 60.0
            # am = cero-a-pico → pp = ×2 (desplazamiento) · rms = ÷√2 (vel/acel)
            kfac = 2.0 if mode == "pp" else (1.0 / np.sqrt(2.0))

            def _pk(fh):
                k = int(np.argmin(np.abs(frq - fh)))
                lo, hi = max(0, k - 2), min(am.size, k + 3)
                kk = lo + int(np.argmax(am[lo:hi])) if hi > lo else k
                # Fase de ATRASO (curso p.32–34): del keyphasor al primer pico positivo,
                # 0–360°. La onda arranca en el keyphasor → atraso = −ángulo del bin
                # (antes se mostraba +ángulo = adelanto: 106° en vez de 257°).
                return float(am[kk]) * kfac, float((-np.degrees(np.angle(spc[kk])) + 360) % 360)
            a1, ph1 = _pk(f1)
            a2, ph2 = _pk(2 * f1)
            # Subsíncrona: mayor componente entre 0.1X y 0.9X (whirl / whip / roce)
            _sb = (frq > 0.1 * f1) & (frq < 0.9 * f1)
            asub = float(am[_sb].max()) * kfac if _sb.any() else None
        else:
            asub = None
        # ---- Alarma / Danger: PRIORIDAD a lo configurado en la máquina ----
        # Todo se compara en la unidad del canal (`unit`); los setpoints/ISO se
        # convierten a esa unidad. Si son incompatibles (ej. vel vs despl) se omiten.
        alarm = danger = None
        src = ""                         # "sensor" | "máquina" | "ISO"
        # 1) Setpoint por-sensor (sensor map de la instancia, match por token)
        sp = _sensor_sp(c)
        if sp is not None:
            sa, sd, su = sp
            ac, dc = _to(sa, su, unit), _to(sd, su, unit)
            if ac is not None and dc is not None:
                alarm, danger, src = ac, dc, "sensor"
        # 2) Setpoint a nivel máquina
        if alarm is None and m_alert > 0 and m_danger > 0:
            ac, dc = _to(m_alert, m_unit, unit), _to(m_danger, m_unit, unit)
            if ac is not None and dc is not None:
                alarm, danger, src = ac, dc, "máquina"
        # 3) Norma ISO 20816-2 (fallback) — tabla en µm pp (despl) / mm/s (casing)
        if alarm is None and mtype and c.rpm:
            try:
                from core.rotordynamics import iso_20816_2_zone
                z = iso_20816_2_zone(overall, measurement_type=mtype, machine_group=grp,
                                     operating_speed_rpm=c.rpm)
                _bu = "µm" if mtype == "shaft_displacement" else "mm/s"
                ac, dc = _to(z.boundary_BC, _bu, unit), _to(z.boundary_CD, _bu, unit)
                if ac is None:                       # unidad del canal no estándar → usa cruda
                    ac, dc = z.boundary_BC, z.boundary_CD
                alarm, danger, src = ac, dc, "ISO"
            except Exception:  # noqa: BLE001
                pass
        # Estado por umbrales (misma lógica sea config o norma)
        sev = "info"
        if alarm is not None and danger is not None:
            _cfg_used = _cfg_used or src in ("sensor", "máquina")
            sev = "dang" if overall >= danger else ("warn" if overall >= alarm else "ok")
            n_alarm += sev == "warn"
            n_dang += sev == "dang"
        _f = lambda x: "—" if x is None else f"{x:.1f}"  # noqa: E731
        _p = lambda x: "—" if x is None else f"{int(round(x)) % 360}°"  # noqa: E731
        _rp = "—" if not c.rpm else f"{c.rpm:,.0f}"       # rpm del keyphasor del canal
        _gdc = getattr(c, "gap_dc", None)
        _gtx = "—" if _gdc is None else f"{_gdc:.2f} {getattr(c, 'gap_unit', '')}".strip()
        rows.append([dot(sev), c.label, tipo, unit, _rp, _f(alarm), _f(danger),
                     _f(overall), _f(a1), _p(ph1), _f(a2), _p(ph2), _f(asub), _gtx])
        img_rows.append([c.label, tipo, unit, _rp, _f(alarm), _f(danger),
                         _f(overall), _f(a1), _p(ph1), _f(a2), _p(ph2), _f(asub), _gtx])
        sev_list.append(sev)
    _cols = ["", "Sensor", "Tipo", "Unidades", "RPM", "Alarma", "Danger", "Directa",
             "1X", "1X ∠", "2X", "2X ∠", "Subsínc.", "Gap"]
    if rows:
        html_table(_cols, rows, raw_cols=[0])
        # ---- Descargar la tabla como IMAGEN (un botón) ----
        _png = _tabular_png(_cols[1:], img_rows, sev_list,
                            title=f"Tabular List · {cur_asset}",
                            subtitle=f"{rec.name}  ·  {rec.rpm or 0:.0f} rpm  ·  "
                                     f"{'setpoints de la máquina' if _cfg_used else 'norma ISO 20816-2'}")
        _download_png_button(_png, f"Tabular list {cur_asset} {_fecha}.png", key="tabular")
        _origen = ("setpoints configurados en la máquina" if _cfg_used
                   else f"norma ISO 20816-2 {grp} (sin setpoints configurados)")
        st.caption(f"{len(rows)} sensor(es) · {rec.rpm or 0:.0f} rpm · límites de **{_origen}** "
                   f"(prioridad: sensor → máquina → norma). Punto verde = normal, "
                   f"ámbar = alarma, rojo = danger. "
                   + (f"{n_alarm} en alarma · {n_dang} en danger."
                      if (n_alarm or n_dang) else "Todos normales."))
    else:
        st.info("Sin canales para tabular.")

elif view == "Tendencias":
    _trend_block()

elif view == "Forma de Onda":
    from core.waveform_metrics import compute_waveform_metrics
    _wcmap = {c.label: c for c in rec.channels}
    _wlabels = [c.label for c in rec.channels]
    wc1, wc2, wc3, wc4 = st.columns([3, 1, 1, 1])
    with wc1:
        wsel = st.multiselect("Canales (uno o varios)", _wlabels,
                              default=_wlabels[:2] if len(_wlabels) >= 2 else _wlabels,
                              key="wf_chs")
    with wc2:
        # pocas vueltas: la forma se lee (curso p.63–66, 205); «Todas» = la captura entera
        _wrv = st.selectbox("Vueltas", ["2", "4", "8", "16", "Todas"], index=1, key="wf_revs")
    with wc3:
        _wfl = st.selectbox("Filtro", ["Direct", "1X"], key="wf_filt",
                            help="1X filtrada = solo la componente a la velocidad de giro; "
                                 "la fase se lee aquí (curso p.33).")
    with wc4:
        wkph = st.checkbox("Marcar keyphasor (1X)", value=True, key="wf_kph")
    if not wsel:
        st.info("Elegí al menos un canal.")
    else:
        # FUENTE ÚNICA (core.rd_figures): el espejo de Live Monitoring dibuja igual.
        from core.rd_figures import waveform_figure
        fig, _wrows, _wu = waveform_figure([_wcmap[lab] for lab in wsel], kph=wkph,
                                           revs=(None if _wrv == "Todas" else int(_wrv)),
                                           filt=_wfl,
                                           title=("Forma de onda · 1X filtrada" if _wfl == "1X"
                                                  else "Forma de onda"))
        st.plotly_chart(fig, use_container_width=True, config=_NOBAR)
        _download_fig_table_button(
            fig, ["Sensor", "Pico-pico", "RMS", "Pico", "Crest", "RPM"], _wrows,
            _vfile(f"Forma de onda {'-'.join(wsel[:3])}"), key="wf",
            table_title=f"Forma de onda · {cur_asset} · {_fecha}")
        # Panel de métricas clase System1 (pp · RMS · Pico · Crest · RPM por canal)
        from core.ui_industrial import html_table
        html_table(["Sensor", "Pico-pico", "RMS", "Pico", "Crest", "RPM"], _wrows)
        # Diagnóstico por norma solo con UN canal (evita saturar con varios)
        if len(wsel) == 1:
            ch = _wcmap[wsel[0]]
            mx = compute_waveform_metrics(ch.v) or {}
            try:
                from core.waveform_diagnostics import build_waveform_diagnostics_rotordyn
                dW = build_waveform_diagnostics_rotordyn(
                    time_s=ch.t, amplitude=ch.v, metrics=mx, machine_label=rec.name,
                    point_label=ch.label, amplitude_unit=ch.unit or "")
                _sev = str(dW.get("severity_global", "")).upper()
                _c = {"DANGER": "#dc3545", "CRITICAL": "#dc3545", "WARNING": "#e8890c",
                      "CAUTION": "#84cc16"}.get(_sev, "#1f9d55")
                st.markdown(
                    f"<div style='border-left:4px solid {_c};background:#f8fafc;border:1px "
                    f"solid #e2e8f2;border-radius:8px;padding:11px 15px;margin-top:10px'>"
                    f"<b style='font-size:13px'>{dW.get('headline','')}</b>"
                    f"<div style='color:#3a4c66;font-size:12.5px;margin-top:5px'>"
                    f"{dW.get('detail','')}</div><div style='color:#0b1f3a;font-size:12.5px;"
                    f"margin-top:4px'><b>Acción:</b> {dW.get('action','')}</div></div>",
                    unsafe_allow_html=True)
            except Exception:  # noqa: BLE001
                pass
        st.caption("Tiempo en ms · puntos = marca de keyphasor (1 por vuelta) · "
                   f"amplitud en {_wu}. Varios canales = compará X/Y o cojinetes en el "
                   "mismo eje de tiempo.")

elif view == "Espectro":
    _scmap = {c.label: c for c in rec.channels}
    _slabels = [c.label for c in rec.channels]

    sc1, sc2 = st.columns([3, 1])
    with sc1:
        ssel = st.multiselect("Canales (uno o varios)", _slabels,
                              default=_slabels[:1], key="sp_chs")
    with sc2:
        xsc = st.selectbox("Escala X", ["Auto (por tipo)", "60.000 cpm (despl)",
                           "300.000 cpm (vel)", "600.000 cpm (accel)", "Completo"],
                           key="sp_xsc")
    if not ssel:
        st.info("Elegí al menos un canal.")
    else:
        # FUENTE ÚNICA (core.rd_figures): el espejo de Live Monitoring dibuja igual.
        from core.rd_figures import spectrum_figure
        _xmax = {"Auto (por tipo)": -1, "60.000 cpm (despl)": 60000,
                 "300.000 cpm (vel)": 300000, "600.000 cpm (accel)": 600000,
                 "Completo": None}[xsc]
        fig, _hrows = spectrum_figure([_scmap[lab] for lab in ssel], xmax=_xmax)
        # Medición Watermelon, un canal: subsíncrona (whip/whirl) y casi sincrónica no
        # entera en TODO el estado estable, antes de dibujar para marcarlas en el espectro.
        _subd, _subs, _near = None, None, None
        if len(ssel) == 1 and _DATA_SRC == _SRC_WM and locals().get("_fdir"):
            try:
                _subs = _field_subsync(_fdir, ssel[0])
                if _subs and len(_subs.get("t", [])) >= 3:
                    from core.spectrum_diagnostics import (classify_near_sync,
                                                           classify_steady_subsync)
                    _subd = classify_steady_subsync(
                        _subs["t"], _subs["rpm"], _subs["sub_cpm"], _subs["sub_amp"],
                        _subs["x1_amp"], first_critical_rpm=_first_critical(
                            getattr(rec, "sweeps", [])), unit=_subs.get("unit", ""),
                        floor=_subs.get("floor"))
                    if _subs.get("near_cpm"):
                        _near = classify_near_sync(
                            _subs["t"], _subs["rpm"], _subs["near_cpm"], _subs["near_amp"],
                            _subs["x1_amp"], _subs.get("near_floor"),
                            sub_cpm=(_subd.get("sub_cpm")
                                     if _subd.get("classification", "NONE") != "NONE" else None),
                            unit=_subs.get("unit", ""))
                        if _near.get("classification", "NONE") == "NONE":
                            _near = None
                    from core.spectrum_diagnostics import same_as_near_sync
                    if same_as_near_sync(_subd, _near, float(np.median(_subs["rpm"]))):
                        _subd = None                 # misma línea: se informa como casi sincrónica
            except Exception:  # noqa: BLE001
                _subd, _near = None, None
        if fig is None:
            st.warning("Espectro: faltan muestras o no se pudo estimar la fs.")
        else:
            if _near:
                _nf = float(_near["near_cpm"]); _r0 = float(np.median(_subs["rpm"]))
                fig.add_vline(x=_nf, line=dict(color="#e8890c", width=1.4, dash="dash"))
                fig.add_vline(x=_r0 - _nf, line=dict(color="#e8890c", width=1, dash="dot"))
                # etiquetas bajo la fila 1X–4X, sin tapar el pico 1X
                fig.add_annotation(x=_nf, y=0.80, yref="paper", xanchor="right", showarrow=False,
                                   text=f"{_near['ratio']:.3f}X no sincrónica ",
                                   font=dict(size=11, color="#b4630a"),
                                   bgcolor="rgba(255,255,255,0.85)")
                fig.add_annotation(x=_r0 - _nf, y=0.68, yref="paper", xanchor="left", showarrow=False,
                                   text=" 1X − f", font=dict(size=10, color="#b4630a"),
                                   bgcolor="rgba(255,255,255,0.85)")
            st.plotly_chart(fig, use_container_width=True, config=_NOBAR)
            if _hrows:
                _spcols = ["Sensor", "RPM", "Overall", "1X", "2X", "3X", "4X"]
                _download_fig_table_button(
                    fig, _spcols, _hrows,
                    _vfile(f"Espectro {'-'.join(ssel[:3])}"), key="sp",
                    table_title=f"Espectro · {cur_asset} · {_fecha}")
                from core.ui_industrial import html_table
                html_table(_spcols, _hrows)
            else:
                _download_fig_button(fig, _vfile(f"Espectro {'-'.join(ssel[:3])}"), key="sp")
            # Diagnóstico por norma con UN canal (reutiliza core.spectrum_diagnostics)
            if len(ssel) == 1 and _scmap[ssel[0]].rpm:
                ch = _scmap[ssel[0]]
                v = ch.v[np.isfinite(ch.v)]
                w = v - np.mean(v)
                win = np.hanning(w.size)
                amp = np.abs(np.fft.rfft(w * win)) * 2.0 / np.sum(win)
                fr = np.fft.rfftfreq(w.size, d=1.0 / (ch.fs_hz or 1.0))
                from core.spectrum_diagnostics import evaluate_spectrum_diagnostic
                f1 = ch.rpm / 60.0

                def _amp_at(fhz):
                    k = int(np.argmin(np.abs(fr - fhz)))
                    lo, hi = max(0, k - 2), min(amp.size, k + 3)
                    return float(np.max(amp[lo:hi])) if hi > lo else 0.0
                harms = [{"order": k, "amp_peak": _amp_at(k * f1),
                          "freq_cpm": k * f1 * 60.0} for k in range(1, 7)]
                dk = int(np.argmax(amp))
                diagS = evaluate_spectrum_diagnostic(
                    one_x_amp=harms[0]["amp_peak"], harmonics=harms,
                    overall_spec_rms=float(np.sqrt(np.mean(w ** 2))),
                    dominant_peak_freq_cpm=float(fr[dk] * 60.0),
                    dominant_peak_amp=float(amp[dk]), rpm=ch.rpm)
                # Medición Watermelon: subsíncrona en TODO el estado estable (whip a
                # ráfagas no se ve en una muestra de 32 vueltas). Si es relevante,
                # reemplaza la tarjeta de armónicos (curso p.351–362).
                if _subd and _subd.get("classification", "NONE") != "NONE":
                    diagS = {"status": _subd["status"], "headline": _subd["headline"],
                             "narrative": _subd["narrative"],
                             "color": "#dc3545" if _subd["classification"] == "WHIP" else "#e8890c"}
                _cards = []
                if _near:
                    _cards.append({"status": _near["status"], "headline": _near["headline"],
                                   "narrative": _near["narrative"], "color": "#e8890c"})
                    # «Posible desbalance» a secas ocultaba la componente: queda como nota.
                    if diagS.get("headline") == "Posible desbalance":
                        _u1 = (_subs or {}).get("unit", "")
                        diagS = {"status": "1X", "color": "#3b6ea5",
                                 "headline": (f"1X dominante · {float(np.median(_subs['x1_amp'])):.2f} {_u1}"
                                              if _subs else "1X dominante"),
                                 "narrative": "Además, compatible con desbalance. Confírmalo con Polar "
                                              "y Bode (fase estable entre arranques)."}
                _cards.append(diagS)
                for diagS in _cards:
                    _col = diagS.get("color", "#8090a6")
                    st.markdown(
                      f"<div style='border-left:4px solid {_col};background:#f8fafc;border:1px "
                      f"solid #e2e8f2;border-radius:8px;padding:11px 15px;margin-top:8px'>"
                      f"<span style='background:{_col};color:#fff;border-radius:6px;padding:2px "
                      f"9px;font:700 11px IBM Plex Mono'>{diagS.get('status','')}</span>  "
                      f"<b style='font-size:13px'>{diagS.get('headline','')}</b>"
                      f"<div style='color:#3a4c66;font-size:12.5px;margin-top:5px'>"
                      f"{diagS.get('narrative','')}</div></div>", unsafe_allow_html=True)
            if (len(ssel) == 1 and locals().get("_subd")
                    and _subd.get("classification", "NONE") != "NONE" and _subs):
                _sf = go.Figure()
                _sa = np.asarray(_subs["sub_amp"], float)
                _sf.add_trace(go.Bar(x=_subs["t"], y=_sa, name="Subsíncrona",
                                     marker_color=["#dc3545" if v >= 0.15 * w else "#f1a7ae"
                                                   for v, w in zip(_sa, _subs["x1_amp"])],
                                     customdata=np.asarray(_subs["sub_cpm"], float),
                                     hovertemplate="%{x:.1f} s<br>sub %{y:.2f} @ %{customdata:.0f} cpm"
                                                   "<extra></extra>"))
                _sf.add_trace(go.Scatter(x=_subs["t"], y=_subs["x1_amp"], name="1X", mode="lines",
                                         line=dict(color=_NAVY, width=1.6),
                                         hovertemplate="%{x:.1f} s<br>1X %{y:.2f}<extra></extra>"))
                _sf.update_layout(height=220, margin=dict(l=40, r=10, t=30, b=30), bargap=0.25,
                                  title=dict(text=f"Estable · sub por 64 vueltas ({_subs.get('unit', '')})",
                                             font=dict(size=12)),
                                  legend=dict(orientation="h", y=1.15, x=1, xanchor="right"),
                                  plot_bgcolor="#fff", xaxis_title="s")
                st.plotly_chart(_sf, use_container_width=True, config=_NOBAR)
            st.caption("X en cpm (ciclos/min) · default por tipo: desplazamiento 60.000 · "
                       "velocidad 300.000 · aceleración 600.000 · órdenes 1X-4X marcados. "
                       "Amplitud: pp (desplazamiento) / rms (vel·accel). Picos sin suavizar.")

elif view == "Full Spectrum":
    _fbs = [bb for bb in rec.bearings if bb.has_xy]
    if not _fbs:
        st.warning("Full Spectrum: necesita el **par X/Y** de un cojinete (espectro "
                   "direccional · precesión forward/backward).")
    else:
        _fnames = [bb.name for bb in _fbs]
        _fbmap = {bb.name: bb for bb in _fbs}

        def _spk2(u):
            u = (u or "").lower()
            if "mm/s" in u:
                return "vel", 300000
            if u.strip() in ("g", "g pk", "g rms") or "m/s2" in u or "m/s²" in u:
                return "accel", 600000
            return "disp", 60000

        fc1, fc2 = st.columns([3, 1])
        with fc1:
            fsel = st.multiselect("Cojinetes (par X/Y)", _fnames,
                                 default=_fnames[:1], key="fs_brs")
        with fc2:
            fxsc = st.selectbox("Escala X", ["Auto (por tipo)", "60.000 cpm (despl)",
                               "300.000 cpm (vel)", "600.000 cpm (accel)", "Completo"],
                               key="fs_xsc")
        if not fsel:
            st.info("Elegí al menos un cojinete.")
        else:
            fig = go.Figure()
            _funits, _frows, _cpauto, _ordref = set(), [], 0, None
            _multi = len(fsel) > 1
            for i, nm in enumerate(fsel):
                b = _fbmap[nm]
                n = min(b.x.v.size, b.y.v.size)
                if n < 16:
                    continue
                xv = b.x.v[:n] - np.nanmean(b.x.v[:n])
                yv = b.y.v[:n] - np.nanmean(b.y.v[:n])
                fs = b.x.fs_hz or b.y.fs_hz
                if not fs:
                    continue
                win = np.hanning(n)
                # Bently: de X a Y = CCW, de Y a X = CW (curso p.30, 63, 77). x + j·y gira +f
                # de X a Y; si la máquina gira CW se conjuga para que «adelante» (+f) sea
                # SIEMPRE el sentido del giro (antes CCW fijo → CW salía invertido).
                from core.rd_figures import section_rotation as _srot, bearing_id as _bidf
                _frot = _srot(_bidf(getattr(b.x, "bearing", ""), b.x.label, b.y.label, b.name), cur_iid)
                z = (xv * win) + (-1j if _frot == "CW" else 1j) * (yv * win)
                sp = np.fft.fftshift(np.fft.fft(z)) * (2.0 / np.sum(win))
                fr = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs))
                cpm = fr * 60.0
                kind, cpmx = _spk2(b.x.unit)
                amp = np.abs(sp) * (2.0 if kind == "disp" else 1.0 / np.sqrt(2.0))
                ud = b.x.unit or ("µm pp" if kind == "disp" else
                                  "mm/s rms" if kind == "vel" else "g")
                _funits.add(ud)
                _cpauto = max(_cpauto, cpmx)
                fwd = cpm >= 0
                # color por cojinete; forward sólido, backward punteado
                if _multi:
                    col = _TREND_PAL[i % len(_TREND_PAL)]
                    cf, cb = col, col
                else:
                    cf, cb = _NAVY, _AMBER      # clásico: fwd navy / bwd ámbar
                fig.add_trace(go.Scatter(x=cpm[fwd], y=amp[fwd], mode="lines",
                              line=dict(color=cf, width=1.2),
                              name=f"{nm} →" if _multi else "Forward · hacia adelante (+)",
                              hovertemplate=f"<b>{nm} fwd</b><br>%{{x:,.0f}} cpm<br>"
                                            f"%{{y:.2f}} {ud}<extra></extra>"))
                fig.add_trace(go.Scatter(x=cpm[~fwd], y=amp[~fwd], mode="lines",
                              line=dict(color=cb, width=1.2,
                                        dash="dot" if _multi else "solid"),
                              name=f"{nm} ←" if _multi else "Reverse · inversa (−)",
                              hovertemplate=f"<b>{nm} rev</b><br>%{{x:,.0f}} cpm<br>"
                                            f"%{{y:.2f}} {ud}<extra></extra>"))
                ef = float(np.sum(amp[fwd] ** 2))
                eb = float(np.sum(amp[~fwd] ** 2))
                tot = ef + eb or 1.0
                dom = "Forward" if ef >= eb else "Reverse"
                if b.x.rpm and _ordref is None:
                    _ordref = b.x.rpm
                _frows.append([nm, f"{b.x.rpm:,.0f}" if b.x.rpm else "—",
                               f"{ef/tot*100:.0f}%", f"{eb/tot*100:.0f}%", dom])
            if not fig.data:
                st.warning("Full Spectrum: faltan muestras o frecuencia de muestreo.")
            else:
                _fxmax = {"Auto (por tipo)": _cpauto, "60.000 cpm (despl)": 60000,
                          "300.000 cpm (vel)": 300000, "600.000 cpm (accel)": 600000,
                          "Completo": None}[fxsc]
                _fu = next(iter(_funits)) if len(_funits) == 1 else "mixto"
                if _ordref:
                    for _k, _ol in [(1, "+1X"), (2, "+2X"), (3, "+3X"),
                                    (-1, "−1X"), (-2, "−2X")]:
                        _xo = _k * _ordref
                        if _fxmax is None or abs(_xo) <= _fxmax:
                            fig.add_vline(x=_xo, line=dict(color="#8090a6", width=1,
                                          dash="dot"), annotation_text=_ol,
                                          annotation_position="top", annotation_font_size=10)
                fig = _layout(fig, "Full Spectrum", h=500)
                fig.update_xaxes(
                    title="Frecuencia direccional (cpm) · + forward (hacia adelante) / "
                          "− reverse (inversa)",
                    showgrid=True, gridcolor="rgba(120,140,170,.12)", showline=True,
                    linecolor="#d9e1ec", zeroline=True, zerolinecolor="rgba(120,140,170,.45)",
                    range=[-_fxmax, _fxmax] if _fxmax else None)
                fig.update_layout(
                    yaxis=dict(title=f"Amplitud ({_fu})", showgrid=True,
                               gridcolor="rgba(120,140,170,.12)", rangemode="tozero"),
                    showlegend=True,
                    legend=dict(orientation="h", yanchor="top", y=-0.14, xanchor="center",
                                x=0.5, font=dict(size=12)),
                    margin=dict(l=64, r=28, t=52, b=72), hovermode="x unified",
                    plot_bgcolor="white", paper_bgcolor="white")
                st.plotly_chart(fig, use_container_width=True, config=_NOBAR)
                _fscols = ["Cojinete", "RPM", "Forward %", "Reverse %", "Precesión"]
                _download_fig_table_button(
                    fig, _fscols, _frows,
                    _vfile(f"Full Spectrum {'-'.join(fsel[:3])}"), key="fs",
                    table_title=f"Full Spectrum · {cur_asset} · {_fecha}")
                from core.ui_industrial import html_table
                html_table(_fscols, _frows)
                # Interpretación (del primer cojinete) — nomenclatura Bently Nevada
                if _frows:
                    _b0 = _frows[0]
                    _rev = float(_b0[3].rstrip("%"))
                    _dc = "#1f9d55" if _b0[4] == "Forward" else "#e8890c"
                    _warn = (" Reverse (inversa) >30% → sospecha de roce (rub), anisotropía "
                             "de soporte, desalineación o inestabilidad por fluido." if _rev > 30
                             else " Precesión mayormente hacia adelante (forward) = sano "
                             "(sincrónico normal, p.ej. desbalance puro = 1X forward).")
                    st.markdown(
                        f"<div style='border-left:4px solid {_dc};background:#f8fafc;border:1px "
                        f"solid #e2e8f2;border-radius:8px;padding:11px 15px;margin-top:8px'>"
                        f"<span style='background:{_dc};color:#fff;border-radius:6px;padding:2px "
                        f"9px;font:700 11px IBM Plex Mono'>{_b0[4].upper()}</span>  "
                        f"<b>{_b0[0]}: {_b0[2]} forward / {_b0[3]} reverse.</b>"
                        f"<div style='color:#3a4c66;font-size:12.5px;margin-top:5px'>{_warn} "
                        f"Nomenclatura Bently Nevada (hacia adelante / inversa). Suma fwd+rev "
                        f"≈ eje mayor de la órbita; diferencia ≈ eje menor; la componente mayor "
                        f"marca la dirección de precesión.</div></div>", unsafe_allow_html=True)
                st.caption("X direccional en cpm: +forward (hacia adelante) / −reverse (inversa) "
                           "· default por tipo (despl 60k · vel 300k · accel 600k) · órdenes "
                           "±1X,±2X,±3X. Varios cojinetes = color por cojinete (fwd sólido / "
                           "rev punteado). Base: curso Bently Nevada de diagnósticos.")

elif view == "Órbita":
    _obrgs = [bb for bb in rec.bearings if bb.has_xy]
    if not _obrgs:
        st.warning("Órbita: necesita el **par X/Y** de un cojinete. Sube ambos CSV "
                   "(ej. 1xd.csv + 1yd.csv).")
    else:
        oc1, oc2 = st.columns([2, 1])
        with oc1:
            fmode = st.segmented_control("Tipo de órbita", ["Direct", "1X", "2X"],
                                         default="Direct", key="orb_f") or "Direct"
        with oc2:
            _manual_ang = st.toggle(
                "Ajuste manual de sondas", value=False, key="orb_manual",
                help="Por default el ángulo se resuelve POR COJINETE (generador 5/6 = sondas "
                     "arriba 45°; turbina 1/2 = abajo 135°). Activá para forzar un ángulo a todas.")
        if _manual_ang:
            mc1, mc2 = st.columns(2)
            with mc1:
                _max_ang = float(st.number_input("X · °R del TOP", value=135, step=5, key="orb_ax"))
            with mc2:
                _may_ang = float(st.number_input("Y · °L del TOP", value=135, step=5, key="orb_ay"))

        def _ang_for(bb):
            """Ángulos de sonda de ESTE cojinete: manual (forzado a todos) o auto por nº."""
            if _manual_ang:
                return _max_ang, _may_ang
            ax, ay, _z = _probe_angles(_bearing_id(
                getattr(bb.x, "bearing", ""), getattr(bb.y, "bearing", ""),
                bb.x.label, bb.y.label, bb.name))
            return ax, ay

        _onames = [bb.name for bb in _obrgs]
        _osel = st.multiselect("Cojinetes (órbitas)", _onames, default=[_onames[0]],
                               key="orb_sel",
                               help="Elegí uno o varios. Varias órbitas = MISMA escala para "
                                    "comparar tamaños a ojo. Cada una usa el ángulo de sonda "
                                    "de SU cojinete (gen 45° / turbina 135°).")
        _bsel = [_obrgs[_onames.index(n)] for n in _osel] or [_obrgs[0]]
        from core.ui_industrial import html_table  # noqa: PLC0415
        # Pass 1: data de cada órbita (ángulo POR cojinete) → escala GLOBAL (misma para todas)
        _datas = [(bb, _orbit_data(bb, fmode, *_ang_for(bb))) for bb in _bsel]
        _gR = max((d["Rp"] for _, d in _datas), default=1.0) or 1.0
        _zinfo = []
        for _bb in _bsel:
            _zax, _zay = _ang_for(_bb)
            _zn = ("manual" if _manual_ang else _probe_angles(_bearing_id(
                getattr(_bb.x, "bearing", ""), getattr(_bb.y, "bearing", ""),
                _bb.x.label, _bb.y.label, _bb.name))[2])
            _zinfo.append(f"{_bb.name}: X {_zax:.0f}°R / Y {_zay:.0f}°L ({_zn})")
        st.caption("⬤ Ángulo de sonda por cojinete → " + " · ".join(_zinfo))
        _ocols = ["Cojinete", "RPM", "Precesión", "Giro (API 670)",
                  "Eje mayor", "Eje menor", "Elipticidad", "Smax"]

        from core.rd_figures import orbit_row as _orow
        if len(_datas) == 1:
            bb, d = _datas[0]
            fig = _orbit_fig(bb, d, _gR, *_ang_for(bb), fmode, h=580, compact=False)
            st.plotly_chart(fig, use_container_width=True, config=_NOBAR)
            _u = bb.x.unit or "µm"
            st.caption(
                f"Giro del eje (Machines · visto desde el conductor): **{d['rot_api']}**. "
                f"Punto verde = keyphasor (disparo, muestra 0)"
                + (f", en **{d['kpos']}**" if d["kpos"] else "") +
                f". Diagnóstico = **precesión {d['prec']}**: forward = eje y órbita giran igual "
                f"(desbalance); reverse = opuesto (roce/inestabilidad).")
            _orows = [_orow(bb, d)]
            _download_fig_table_button(fig, _ocols, _orows,
                                       _vfile(f"Orbita {bb.name} {fmode}"), key="orb",
                                       table_title=f"Órbita · {cur_asset} · {bb.name} · {fmode}")
            html_table(_ocols, _orows)
            st.markdown(
                f"<div style='border-left:4px solid {d['shc']};background:#f8fafc;border:1px solid "
                f"#e2e8f2;border-radius:8px;padding:11px 15px;margin-top:8px'>"
                f"<span style='background:{d['shc']};color:#fff;border-radius:6px;padding:2px 9px;"
                f"font:700 11px IBM Plex Mono'>FORMA</span>  <b>{d['shp']}.</b>"
                f"<div style='color:#3a4c66;font-size:12.5px;margin-top:5px'>Elipticidad "
                f"{d['ellip']:.2f} (1 = círculo · 0 = línea) · eje mayor {d['major']:.1f} {_u} · "
                f"menor {d['minor']:.1f} {_u} · Smax {d['smax']:.1f} {_u.replace(' pp', '')} (0-pico). Círculo = solo "
                f"desbalance con rigidez igual; elíptica/plana = precarga o rigidez desigual "
                f"(desalineación). Punto verde = keyphasor · CW/CCW (esquina) = giro real."
                f"</div></div>", unsafe_allow_html=True)
        else:
            from core.rd_figures import orbit_grid_figure
            figM = orbit_grid_figure(_datas, _gR, fmode, _ang_for)
            st.plotly_chart(figM, use_container_width=True, config=_NOBAR)
            _orows_all = [_orow(bb, d) for bb, d in _datas]
            _download_fig_table_button(
                figM, _ocols, _orows_all, _vfile(f"Orbitas {fmode} {len(_datas)}coj"),
                key="orb_multi_dl", table_title=f"Órbitas · {cur_asset} · {fmode}")
            html_table(_ocols, _orows_all)
        st.caption("Coordenadas de MÁQUINA (Vertical↑ / Horizontal→, sondas rotadas desde su "
                   "ángulo de montaje) · aspecto 1:1 real · promedio síncrono · punto verde = "
                   "keyphasor (muestra 0). Base: Bently Nevada + Eisenmann.")

elif view == "Deflexión del eje":
    # FORMA DE DEFLEXIÓN DEL EJE (Bently manual 3-8 / 9-4): se colocan las órbitas
    # 1X de cada cojinete a lo largo de la posición axial y se UNEN los puntos
    # Keyphasor → se ve la deflexión aparente del eje (forma modal del rotor:
    # cilíndrico/traslacional, pivotal/cónico, etc.) al disparo del keyphasor.
    import re as _re2
    _brgs = [b for b in rec.bearings if b.has_xy]
    if len(_brgs) < 2:
        st.warning("Deflexión del eje: necesita **≥2 cojinetes** con par X/Y "
                   "(sube los CSV X/Y de cada cojinete del tren).")
    else:
        def _bnum(b):
            m = _re2.match(r"\s*(\d+)", (b.x.label or b.name or ""))
            return int(m.group(1)) if m else 999
        _brgs = sorted(_brgs, key=_bnum)
        _ord = st.segmented_control("Tipo de órbita", ["1X", "2X"],
                                    default="1X", key="defl_f") or "1X"
        _order_d = {"1X": 1, "2X": 2}[_ord]

        def _f_ord(sig, fs, rpm, order):
            if not fs or not rpm or sig.size < 8:
                return sig
            spc = np.fft.rfft(sig)
            frq = np.fft.rfftfreq(sig.size, 1.0 / fs)
            k = int(np.argmin(np.abs(frq - order * rpm / 60.0)))
            out = np.zeros_like(spc); out[k] = spc[k]
            return np.fft.irfft(out, sig.size)

        _stations = []
        _maxr = 1e-9
        for b in _brgs:
            px = np.asarray(b.x.v, float); py = np.asarray(b.y.v, float)
            _n = min(px.size, py.size); px, py = px[:_n], py[:_n]
            fs = b.x.fs_hz or b.y.fs_hz; spr = b.x.spr or b.y.spr; rpm = b.x.rpm
            # Coords de máquina (sondas a 45°): H=(X−Y)/√2, V=(X+Y)/√2
            H = (px - py) / np.sqrt(2.0); V = (px + py) / np.sqrt(2.0)
            H = H - np.nanmean(H); V = V - np.nanmean(V)
            Hf = _f_ord(H, fs, rpm, _order_d); Vf = _f_ord(V, fs, rpm, _order_d)
            if spr and spr > 4 and Hf.size >= 2 * spr:
                nr = Hf.size // spr
                Ha = Hf[:nr * spr].reshape(nr, spr).mean(0)
                Va = Vf[:nr * spr].reshape(nr, spr).mean(0)
            else:
                Ha, Va = Hf, Vf
            kp = (float(Ha[0]), float(Va[0])) if Ha.size else (0.0, 0.0)
            _r = float(np.max(np.hypot(Ha, Va))) if Ha.size else 0.0
            _maxr = max(_maxr, _r)
            _stations.append({"name": b.name, "label": b.x.label,
                              "H": Ha, "V": Va, "kp": kp, "rpm": rpm})

        _dx = 1.0
        _S = (0.40 * _dx / _maxr) if _maxr > 0 else 1.0
        _xs = [i * _dx for i in range(len(_stations))]
        _u = _brgs[0].x.unit or "µm"

        fig = go.Figure()
        # línea de centros (eje sin deflexión) = referencia
        fig.add_trace(go.Scatter(x=[_xs[0] - 0.5 * _dx, _xs[-1] + 0.5 * _dx], y=[0, 0],
                      mode="lines", line=dict(color="#c0c8d4", width=1, dash="dot"),
                      hoverinfo="skip", showlegend=False))
        _kp = []
        for i, s in enumerate(_stations):
            x0 = _xs[i]
            fig.add_trace(go.Scatter(x=x0 + _S * s["H"], y=_S * s["V"], mode="lines",
                          line=dict(color=_NAVY, width=1.5), name=s["label"],
                          hovertemplate=f"{s['label']}<extra></extra>", showlegend=False))
            kx, ky = x0 + _S * s["kp"][0], _S * s["kp"][1]
            _kp.append((kx, ky))
            fig.add_trace(go.Scatter(x=[kx], y=[ky], mode="markers",
                          marker=dict(color="#1f9d55", size=11,
                                      line=dict(color="white", width=1.3)),
                          hoverinfo="skip", showlegend=False))
            fig.add_annotation(x=x0, y=-0.5 * _dx, text=s["label"], showarrow=False,
                               font=dict(size=10, family="IBM Plex Mono", color="#5a6b85"))
        # CURVA de deflexión = une los keyphasor (posición del eje en el disparo)
        fig.add_trace(go.Scatter(x=[p[0] for p in _kp], y=[p[1] for p in _kp],
                      mode="lines", line=dict(color="#e8890c", width=2.4),
                      name="deflexión (keyphasor)"))
        fig.update_xaxes(showticklabels=False, zeroline=False,
                         title="posición axial del tren →",
                         gridcolor="rgba(120,140,170,.10)")
        fig.update_yaxes(title=f"{_u}", zeroline=False,
                         gridcolor="rgba(120,140,170,.12)")
        fig = _layout(fig, f"Forma de deflexión del eje · {cur_asset} · {_ord}", h=470)
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True, config=_NOBAR)
        _download_fig_button(fig, _vfile(f"Deflexion eje {cur_asset} {_ord}"), key="defl")
        st.caption("Cada órbita " + _ord + " en su posición axial; la **curva ámbar** une "
                   "los puntos **Keyphasor** (posición del eje en el disparo, muestra 0) → "
                   "**forma de deflexión aparente del eje** = forma modal del rotor "
                   "(cilíndrico/traslacional, pivotal/cónico…). Base: Bently manual 3-8 / 9-4. "
                   "Cojinetes ordenados por número (posición axial).")

elif view == "Shaft Centerline":
    # Mediciones Watermelon traen pares de GAP por vuelta aparte de la onda.
    _brgs = [bb for bb in (getattr(rec, "gap_bearings", None) or rec.bearings) if bb.has_xy]
    if not _brgs:
        st.warning("Shaft Centerline: necesita el **par X/Y** (gap DC de los proximitores). "
                   "Sube el export **Gap** (par 1XD/1YD) o usa el histórico.")
        st.markdown("#### 📂 Ver snapshots guardados")
        _view_saved_scl("scl_hist_nodata")
    else:
        st.markdown(
            "<style>"
            "div[data-testid='stPopover'] button{border-radius:9px;border:1px solid #cbd5e1;"
            "background:#fff;padding:5px 14px;font:600 12.5px 'IBM Plex Sans';color:#1e293b}"
            "div[data-testid='stPopover'] button:hover{border-color:#12305e;color:#12305e}"
            ".sc-bar{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin:0 0 10px}"
            ".sc-pill{background:#fff;border:1px solid #e2e8f2;border-radius:999px;"
            "padding:4px 13px;font:600 12px 'IBM Plex Sans';color:#475569;white-space:nowrap}"
            ".sc-pill b{color:#0f172a;font-weight:700}"
            ".sc-badge{color:#fff;border-radius:999px;padding:4px 13px;font:700 11px 'IBM Plex Mono';"
            "letter-spacing:.3px;white-space:nowrap}"
            ".sc-hint{color:#94a3b8;font:400 11.5px 'IBM Plex Sans';margin:6px 0 0}"
            "</style>", unsafe_allow_html=True)
        _tb1, _tb2 = st.columns([5, 1], vertical_alignment="center")
        with _tb1:
            _names = [bb.name for bb in _brgs]
            _seln = st.segmented_control("Cojinete", _names, default=_names[0],
                                         key="sc_b", label_visibility="collapsed")
            b = _brgs[_names.index(_seln)] if _seln in _names else _brgs[0]
        with _tb2:
            _pop = st.popover("⚙ Ajustes", use_container_width=True)

        _is_gap = getattr(b.x, "kind", "wave") == "gap"
        # Unidad de la sonda (mil en Mediciones Watermelon, µm en System1) — se muestra tal cual.
        _gu = ((b.x.unit or "µm").split()[0] if _is_gap else "µm") or "µm"
        _gf = 25.4 if _gu == "mil" else 1.0          # → µm (solo para mínimos/redondeos)
        _dp = 2 if _gu == "mil" else 0               # decimales al mostrar
        _rawx = np.asarray(b.x.v, float)
        _rawy = np.asarray(b.y.v, float)
        _spraw = np.asarray(getattr(b.x, "speed", np.array([])), float)
        _tsraw = list(getattr(b.x, "times", []) or [])
        _has_spd = _is_gap and _spraw.size == _rawx.size and np.isfinite(_spraw).any()
        _bn = str(getattr(b.x, "bearing", "") or getattr(b.y, "bearing", ""))
        _bid = _bn or _bearing_id(b.x.label, b.y.label, b.name)
        _angx_sc, _angy_sc, _zona_sc = _probe_angles(_bid)
        _axr_sc, _ayr_sc = np.radians(_angx_sc), np.radians(_angy_sc)
        # direcciones (outward) de montaje: X lado R (+sin), Y lado L (−sin)
        _probes_sc = [(b.x.label, float(np.sin(_axr_sc)), float(np.cos(_axr_sc)), _angx_sc, "R"),
                      (b.y.label, float(-np.sin(_ayr_sc)), float(np.cos(_ayr_sc)), _angy_sc, "L")]
        # Claros OEM del SGT-300 SOLO para los SGT-300 (por nº de cojinete).
        _is_sgt = "sgt300" in re.sub(r"[^a-z0-9]", "", str(cur_iid or cur_asset or "").lower())
        _oem_clr = _SGT300_CLEARANCE_UM.get(_bn) if _is_sgt else None
        _est_clr = (None if _oem_clr is not None else _SGT300_CLEARANCE_EST_UM.get(_bn)) if _is_sgt else None
        # Claro desde MACHINES (paso Bearings) — tiene prioridad sobre cualquier tabla.
        from core.rd_figures import bearing_clearance as _bclr
        _mcl = _bclr(_bn, cur_iid, unit=_gu)
        if _mcl is not None:
            _oem_clr = _est_clr = None
        _ntot = int(_rawx.size)

        def _fmt_ts(ts):  # "7/4/2026 10:09:04 PM" → "7/4/2026 10:09 PM"
            try:
                d, tm, ap = ts.split(" ")
                return f"{d} {':'.join(tm.split(':')[:2])} {ap}"
            except Exception:  # noqa: BLE001
                return ts or "—"

        # Controles en el popover flotante → la gráfica manda. Defaults ya buenos.
        with _pop:
            # --- recorte: ventana de muestras (orden de captura = línea de tiempo) ---
            if _ntot >= 3:
                _rng = st.slider("Rango de muestras (recorte · orden de captura)",
                                 0, _ntot - 1, (0, _ntot - 1),
                                 help="Data en orden de captura (arranque→parada). Recorta a un "
                                      "tramo: sólo arranque, quitar la parada, un rango de rpm…")
                _i0, _i1 = int(_rng[0]), int(_rng[1])
            else:
                _i0, _i1 = 0, max(_ntot - 1, 0)
            if _i1 - _i0 >= 2:
                _rawx = _rawx[_i0:_i1 + 1]
                _rawy = _rawy[_i0:_i1 + 1]
                if _spraw.size == _ntot:
                    _spraw = _spraw[_i0:_i1 + 1]
                if len(_tsraw) == _ntot:
                    _tsraw = _tsraw[_i0:_i1 + 1]
                _has_spd = _is_gap and _spraw.size == _rawx.size and np.isfinite(_spraw).any()
            _nwin = int(_rawx.size)
            if _nwin != _ntot:
                _wr = (f" · {np.nanmin(_spraw):.0f}–{np.nanmax(_spraw):.0f} rpm"
                       if _has_spd else "")
                st.caption(f"⬤ Ventana: {_i0}–{_i1} de {_ntot} muestras{_wr}.")

            # --- giro lento (slow roll): stepper estilo Bently (fecha·hora·rpm) ---
            if _is_gap and _nwin >= 2:
                if _has_spd:  # default = última muestra del giro lento INICIAL (≤ 8% del rango)
                    _smin, _smax = float(np.nanmin(_spraw)), float(np.nanmax(_spraw))
                    _low = np.isfinite(_spraw) & (_spraw <= _smin + 0.08 * (_smax - _smin))
                    # Solo el primer tramo lento contiguo: en una corrida arranque + parada
                    # la última muestra lenta es el final de la parada y el promedio 0..sel
                    # se tragaba toda la corrida (reposo ≈ operación → ascenso ≈ 0).
                    _sr_def = (int(np.argmax(~_low)) - 1 if (~_low).any() else _low.size - 1) if _low[0] else 0
                    _sr_def = max(_sr_def, 0)
                else:
                    _sr_def = 0
                _sel = int(st.number_input(
                    "Muestra de giro lento (reposo) ▲▼", min_value=0, max_value=_nwin - 1,
                    value=min(_sr_def, _nwin - 1), step=1,
                    help="Estilo Bently: avanza muestra a muestra (fecha·hora·rpm) y fija el "
                         "reposo. Reposo = promedio desde el inicio hasta esta muestra = muñón "
                         "en el FONDO del claro."))
                _ox = float(np.nanmean(_rawx[:_sel + 1]))
                _oy = float(np.nanmean(_rawy[:_sel + 1]))
                _ts_sel = _fmt_ts(_tsraw[_sel]) if _sel < len(_tsraw) else "—"
                _rpm_sel = _spraw[_sel] if _has_spd and _sel < _spraw.size else float("nan")
                _rpm_txt = f"{_rpm_sel:.0f} rpm" if np.isfinite(_rpm_sel) else "s/rpm"
                st.caption(f"⬤ Reposo = promedio muestras 0–{_sel} · fijado en "
                           f"{_ts_sel} · {_rpm_txt}.")
            else:
                _ox = float(_rawx[0]) if _is_gap and _rawx.size else 0.0
                _oy = float(_rawy[0]) if _is_gap and _rawy.size else 0.0

            # --- claro diametral ---
            _rise0 = float(np.nanmax(np.hypot(_rawx - _ox, _rawy - _oy))) if _rawx.size else 100.0
            _auto_clr = float(round(max(_rise0 * _gf * 2.2, 100.0) / 10) * 10) / _gf
            _pre_clr = (_mcl[0] if _mcl is not None else
                        (_oem_clr if _oem_clr is not None else _est_clr))
            clr = st.number_input(f"Claro diametral del cojinete ({_gu})",
                                  value=_pre_clr if _pre_clr is not None else _auto_clr,
                                  step=(0.5 if _gu == "mil" else 10.0),
                                  help="Del montaje / API 670. Radio del claro = la mitad. "
                                       "OEM SGT-300: coj 1 (Inlet)=152, 2 (CT)=317, "
                                       "4 (gearbox L.S. Ø9\" crown)=305 µm. "
                                       "Gen (Ø8\") estimado ≈406 µm (2.0 mils/in).")
            # Sin claro configurado (ni tabla) y sin que el usuario lo escriba → NO se
            # calcula ε (antes se estimaba y podía marcar «contacto» falso).
            _no_clr = (_mcl is None and _oem_clr is None and _est_clr is None
                       and abs(float(clr) - float(_auto_clr)) < 1e-9)
            if _mcl is not None:
                st.caption(f"⬤ Claro desde Machines · cojinete {_bn}: {_mcl[0]:.{_dp}f} {_gu} diametral · "
                           f"radio {_mcl[0] / 2:.{_dp}f} {_gu}"
                           + {"drawing": " · plano / dossier", "measured": " · medido (cojinete − eje)",
                              "recommended": " · RECOMENDADO por regla (Ø eje × mil/in)",
                              "manual": " · manual / estimado"}.get(_mcl[1], "") + ".")
            elif _no_clr:
                st.caption("⬤ Sin claro en Machines → ε no se calcula. En Machines → Bearings "
                           "escribe el Ø del eje (el claro sale solo). El valor de arriba solo dibuja la escala.")
            if _mcl is not None:
                pass
            elif _oem_clr is not None:
                _src = ("plano gearbox, crown diametral" if _bn == "4"
                        else "dossier SGT-300")
                st.caption(f"⬤ Claro OEM ({_src}) cojinete {_bn}: {_oem_clr:.0f} {_gu} "
                           f"diametral · radio {_oem_clr / 2:.0f} {_gu}.")
            elif _est_clr is not None:
                st.caption(f"⬤ Claro ESTIMADO (gen Ø8\" ≈ 2.0 mils/in, no plano) cojinete "
                           f"{_bn}: {_est_clr:.0f} {_gu} diametral · radio {_est_clr / 2:.0f} {_gu}. "
                           f"Ajustá con el plano del generador si lo tenés.")

        # cambios de gap referidos al giro lento
        _dgx = _rawx - _ox
        _dgy = _rawy - _oy
        _m = np.isfinite(_dgx) & np.isfinite(_dgy)
        _dgx, _dgy = _dgx[_m], _dgy[_m]
        _sp = _spraw[_m] if _has_spd else np.array([])
        rad = clr / 2.0

        if _is_gap:
            # --- orientación física: sondas por cojinete → marco máquina (H der+, V arriba+) ---
            _H0, _V0 = _gap_to_vh(_dgx, _dgy, _angx_sc, _angy_sc)
            # signo global: a velocidad el muñón SUBE (Bently 12-10) → V_operación > 0
            # punto de operación = MEDIANA de todo el tramo a velocidad máxima (≥98 %),
            # no una muestra suelta: el rpm por vuelta está cuantizado y la última
            # muestra puede caer en un salto de posición (ráfaga de whip, rotor kit
            # 14:15 → H +2 mil en el último segundo).
            if _sp.size and np.isfinite(_sp).any():
                _hi_sp = np.flatnonzero(_sp >= 0.98 * float(np.nanmax(_sp)))
                if not _hi_sp.size:
                    _hi_sp = np.array([int(np.nanargmax(_sp))])
            else:
                _hi_sp = np.array([_H0.size - 1])
            _Hop0 = float(np.median(_H0[_hi_sp])); _Vop0 = float(np.median(_V0[_hi_sp]))
            _sgn = -1.0 if _Vop0 < 0 else 1.0
            _H, _V = _sgn * _H0, _sgn * _V0
            # posición del muñón EN EL COJINETE: reposo en el fondo (0,−rad)
            _px = _H
            _py = _V - rad
            gx_op, gy_op = _sgn * _Hop0, _sgn * _Vop0 - rad
            eps = float(np.hypot(gx_op, gy_op) / rad) if rad > 0 else 0.0
            eps = min(eps, 1.2)
            _rise = _sgn * _Vop0  # ascenso neto desde el fondo (mediana estado estable)
            status, color = _ecc_status(eps)
            if locals().get("_no_clr"):
                status, color = "SIN CLARO · MACHINES", "#94a3b8"
            # ángulo de actitud: desde la carga (vertical abajo) a la línea centro→muñón
            _emag = float(np.hypot(gx_op, gy_op))
            _att = float(np.degrees(np.arccos(max(-1.0, min(1.0, -gy_op / _emag))))) if _emag > 1e-6 else 0.0
            _side = "derecha" if gx_op >= 0 else "izquierda"
        else:
            # fallback sin gap DC (canales de onda): no es un centerline real
            _px, _py = _dgx, _dgy
            gx_op, gy_op = (float(_px[-1]), float(_py[-1])) if _px.size else (0.0, 0.0)
            eps = float(np.hypot(gx_op, gy_op) / rad) if rad > 0 else 0.0
            _rise = _rise0
            status, color = _ecc_status(min(eps, 1.2))
            _att, _side = 0.0, ""

        fig = go.Figure()
        th = np.linspace(0, 2 * np.pi, 180)
        # cono de visión de cada sonda (sector tenue hacia el eje), detrás de todo
        if _is_gap:
            for _lbl, _ux, _uy, _dg, _sd in _probes_sc:
                _ang = np.arctan2(_uy, _ux)
                _aa = np.linspace(_ang - np.radians(14), _ang + np.radians(14), 20)
                fig.add_trace(go.Scatter(
                    x=np.concatenate([[0], rad * 0.98 * np.cos(_aa), [0]]),
                    y=np.concatenate([[0], rad * 0.98 * np.sin(_aa), [0]]),
                    fill="toself", mode="lines", line=dict(color="rgba(18,48,94,0)"),
                    fillcolor="rgba(18,48,94,0.05)", hoverinfo="skip", showlegend=False))
        # claro (borde físico) + anillos de excentricidad de referencia
        fig.add_trace(go.Scatter(x=rad * np.cos(th), y=rad * np.sin(th), mode="lines",
                      line=dict(color="#334155", width=1.6), hoverinfo="skip",
                      name="claro", showlegend=False))
        for frac, c in [(0.95, "#dc3545"), (0.30, "#0ea5e9")]:
            fig.add_trace(go.Scatter(x=rad * frac * np.cos(th), y=rad * frac * np.sin(th),
                          mode="lines", line=dict(color=c, width=1, dash="dot"),
                          hoverinfo="skip", showlegend=False))
        # recorrido reposo→velocidad coloreado por rpm
        # Arranque + parada: la subida (+ estable) en color por rpm; la parada punteada
        # aparte (sin esto las dos trayectorias se enciman y no se distingue cuál es cuál).
        _scseg = _run_segments(_sp) if (_sp.size and np.size(_px) == _sp.size) else None
        _ie = (_scseg["i1"] + 1) if _scseg else np.size(_px)
        if _sp.size and np.isfinite(_sp).any():
            fig.add_trace(go.Scatter(x=_px[:_ie], y=_py[:_ie], mode="markers",
                          marker=dict(color=_sp[:_ie], colorscale="Turbo", size=4,
                                      cmin=float(np.nanmin(_sp)), cmax=float(np.nanmax(_sp)),
                                      showscale=True, colorbar=dict(title="rpm", thickness=12)),
                          hovertemplate="H %{x:.2f} · V %{y:.2f} " + _gu + " · %{marker.color:.0f} rpm<extra></extra>",
                          name="subida", showlegend=False))
        fig.add_trace(go.Scatter(x=_px[:_ie], y=_py[:_ie], mode="lines",
                      line=dict(color="#94a3b8", width=0.9), hoverinfo="skip", showlegend=False))
        if _scseg:
            fig.add_trace(go.Scatter(x=_px[_scseg["i1"]:], y=_py[_scseg["i1"]:], mode="lines",
                          line=dict(color="#2f6fb0", width=1.6, dash="dot"), name="parada",
                          customdata=_sp[_scseg["i1"]:],
                          hovertemplate="parada · H %{x:.2f} · V %{y:.2f} " + _gu
                                        + " · %{customdata:.0f} rpm<extra></extra>"))
            fig.add_annotation(x=float(_px[-1]), y=float(_py[-1]), text="fin parada", showarrow=False,
                               yshift=12, font=dict(size=10, color="#2f6fb0"))
        # centro del cojinete + flecha de carga (hacia abajo) + reposo (fondo)
        fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers+text",
                      marker=dict(color="#64748b", size=8, symbol="cross-thin",
                                  line=dict(color="#334155", width=2)),
                      text=["centro"], textposition="top right",
                      hoverinfo="skip", showlegend=False))
        if _is_gap:
            fig.add_annotation(x=0, y=-rad * 0.78, ax=0, ay=0, xref="x", yref="y",
                               axref="x", ayref="y", showarrow=True, arrowhead=2,
                               arrowwidth=1.4, arrowcolor="#94a3b8", text="")
            fig.add_trace(go.Scatter(x=[0], y=[-rad], mode="markers+text",
                          marker=dict(color="#64748b", size=10, symbol="circle-open",
                                      line=dict(color="#334155", width=2)),
                          text=["reposo (fondo)"], textposition="bottom center",
                          hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=[gx_op], y=[gy_op], mode="markers+text",
                      marker=dict(color=color, size=15, line=dict(color="#fff", width=1.5)),
                      text=[f"{b.x.rpm:.0f} rpm" if b.x.rpm else "operación"],
                      textposition="top center", hoverinfo="skip", showlegend=False))
        # marca TOPE 0° (referencia Bently) + sondas tipo dibujo técnico (cuerpo+rosca+cara)
        if _is_gap:
            fig.add_trace(go.Scatter(x=[0], y=[rad], mode="markers+text",
                          marker=dict(color="#0f172a", size=7, symbol="triangle-down"),
                          text=["TOPE 0°"], textposition="top center",
                          hoverinfo="skip", showlegend=False))
            for _lbl, _ux, _uy, _dg, _sd in _probes_sc:
                _ri, _rb, _ro = rad * 1.03, rad * 1.22, rad * 1.42
                _perp = np.array([-_uy, _ux])
                fig.add_trace(go.Scatter(x=[_ux * _rb, _ux * _ro], y=[_uy * _rb, _uy * _ro],
                              mode="lines", line=dict(color="#12305e", width=10),
                              hoverinfo="skip", showlegend=False))
                for _t in (0.55, 0.70, 0.85):   # rosca
                    _cx, _cy = _ux * (_rb + (_ro - _rb) * _t), _uy * (_rb + (_ro - _rb) * _t)
                    fig.add_trace(go.Scatter(
                        x=[_cx - _perp[0] * rad * 0.05, _cx + _perp[0] * rad * 0.05],
                        y=[_cy - _perp[1] * rad * 0.05, _cy + _perp[1] * rad * 0.05],
                        mode="lines", line=dict(color="#8fa0bf", width=1.5),
                        hoverinfo="skip", showlegend=False))
                fig.add_trace(go.Scatter(x=[_ux * _ri], y=[_uy * _ri], mode="markers",
                              marker=dict(color="#e8890c", size=12, symbol="circle",
                                          line=dict(color="#12305e", width=2)),
                              hoverinfo="skip", showlegend=False))
                fig.add_annotation(x=_ux * _ro, y=_uy * _ro, text=f"{_lbl}<br>{_dg:.0f}°{_sd}",
                                   showarrow=False, yshift=-16,
                                   font=dict(size=11, family="IBM Plex Mono", color="#12305e"))
        if _is_gap:
            _xl, _yl = f"Horizontal H ({_gu})", f"Vertical V ({_gu}) · arriba +"
        else:
            _xl = f"{b.x.label} (µm)"
            _yl = f"{b.y.label} (µm)"
        _axr = rad * (1.55 if _is_gap else 1.15)
        # La trayectoria manda: si se sale del claro, el eje se abre para verla entera
        # (antes se recortaba en arcos) y se avisa — el claro no corresponde al eje.
        _ext = float(np.nanmax(np.hypot(_px, _py))) if np.size(_px) else 0.0
        _scl_out = bool(_is_gap and rad > 0 and _ext > rad * 1.02)
        # Sale por ABAJO (pasa por debajo del reposo): el SCL asume reposo en el fondo;
        # si el eje en reposo no estaba apoyado ahí, o el claro real es mayor, la
        # trayectoria baja del «fondo». No es babbitt (RK-SIGA-01 07:54: −0.47 mil,
        # 11.15 vs radio 10.51). Babbitt/claro errado solo si sale por arriba o lados.
        _scl_below = 0.0
        if _scl_out and np.size(_py):
            _jo = int(np.nanargmax(np.hypot(_px, _py)))
            if float(_py[_jo]) < -0.7 * rad:
                _scl_below = float(max(0.0, -rad - float(np.nanmin(_py))))
        # Excursión CHICA bajo el fondo (≤ 10 % del radio) con la operación dentro del claro:
        # el reposo no estaba exactamente en el fondo, pero ε a operación sigue sirviendo
        # con esa incertidumbre (RK-SIGA-01 13:06: 0.9 mil bajo el fondo a ≈2 550 rpm, justo
        # tras la crítica, radio 12 mil). Antes anulaba ε en toda la vista.
        _scl_small = bool(_scl_out and _scl_below > 0 and (_ext - rad) <= 0.10 * rad
                          and float(np.hypot(gx_op, gy_op)) <= rad)
        _rpm_out = (float(_sp[_jo]) if (_scl_out and _sp.size == np.size(_px) and np.size(_px)) else float("nan"))
        if _scl_small:
            _axr = max(_axr, _ext * 1.12)
        elif _scl_out:
            _axr = max(_axr, _ext * 1.12)
            # ε no es válido con un claro que no corresponde: no afirmar «contacto».
            if _scl_below > 0:
                status, color = "REPOSO NO EN EL FONDO · ε NO VÁLIDO", "#3b6ea5"
            else:
                status, color = "CLARO NO CORRESPONDE · ε NO VÁLIDO", "#94a3b8"
            _no_clr = True
        fig.update_xaxes(title=_xl, scaleanchor="y", scaleratio=1, zeroline=True,
                         range=[-_axr, _axr])
        fig.update_yaxes(title=_yl, zeroline=True, range=[-_axr, _axr])
        _cmps = _saved_scl(b.name, "scl")
        for _ci, _cs in enumerate(_cmps):
            _ccol = _TREND_PAL[(_ci + 2) % len(_TREND_PAL)]
            if _cs["tx"].size and _cs["ty"].size:
                fig.add_trace(go.Scatter(x=_cs["tx"], y=_cs["ty"], mode="lines",
                              name=_cs["label"],
                              line=dict(color=_ccol, width=1.4, dash="dash"),
                              hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[_cs["gx"]], y=[_cs["gy"]], mode="markers",
                          showlegend=False,
                          marker=dict(color=_ccol, size=12, symbol="diamond",
                                      line=dict(color="#fff", width=1)),
                          hoverinfo="skip"))
        _figs = _layout(fig, f"Shaft Centerline · {b.name}", h=540)
        if _scl_small:
            _ro_txt = f" cerca de {_rpm_out:,.0f} rpm" if np.isfinite(_rpm_out) else ""
            st.caption(f"⬤ La trayectoria sale {_ext - rad:.{_dp + 1}f} {_gu} del claro{_ro_txt}, por debajo "
                       f"del reposo: el eje en reposo no estaba exactamente en el fondo. ε a operación "
                       f"válido con incertidumbre ±{(_ext - rad) / rad:.2f}.")
        elif _scl_out and _scl_below > 0:
            st.info(f"Reposo no en el fondo: en saltos el eje baja hasta {_scl_below:.{_dp + 1}f} {_gu} "
                    f"por debajo de su posición de reposo y llega a {_ext:.{_dp + 1}f} {_gu} del centro "
                    f"(radio {rad:.{_dp + 1}f} {_gu}). El SCL asume que en reposo el eje está apoyado en "
                    f"el fondo; aquí no lo estaba, o el claro real es mayor (≥ {2 * _ext:.{_dp}f} {_gu} "
                    "diametral). Completa el chequeo de claro con el rotor parado: empuja abajo, "
                    "izquierda y derecha y anota las sondas en Machines → Bearings.")
        elif _scl_out:
            st.warning(f"La trayectoria del eje llega a {_ext:.{_dp + 1}f} {_gu} del centro, más que el "
                       f"radio del claro ({rad:.{_dp + 1}f} {_gu}): el claro no corresponde a este cojinete. "
                       "Revisa el Ø del eje / claro en Machines → Bearings (curso p.310: si el movimiento "
                       "supera el claro, el dato está mal o el babbitt se fue).")
        if _cmps:
            _figs.update_layout(showlegend=True,
                                legend=dict(orientation="h", y=1.06, x=0,
                                            font=dict(size=10)))
        st.plotly_chart(_figs, use_container_width=True, config=_NOBAR)
        _download_fig_button(fig, _vfile(f"Shaft Centerline {b.name}"), key="sc")
        with st.expander("📂 Ver snapshots guardados (histórico)"):
            _view_saved_scl("scl_hist_exp")
        if _is_gap:
            _scl_tms = list(getattr(b.x, "times", None) or getattr(b.y, "times", None) or [])
            _scl_cap = _scl_tms[0] if _scl_tms else ""

            def _mk_scl(_iid, _op, _lbl, _bl=b.name, _gx=gx_op, _gy=gy_op,
                        _ec=eps, _at=_att, _cr=rad, _sp_=_sp, _px_=_px, _py_=_py,
                        _cap=_scl_cap):
                from core.scl_history import save_scl_snapshot
                bd = {"bearing_label": _bl, "x_gap_at_op": _gx, "y_gap_at_op": _gy,
                      "gap_unit": _gu, "eccentricity_ratio": _ec,
                      "attitude_angle": _at, "clearance_radial": _cr}
                _n = len(_px_)
                if (_sp_ is not None and len(_sp_) == _n == len(_py_) and _n > 1):
                    bd["trajectory_speed"] = [float(v) for v in _sp_]
                    bd["trajectory_x_gap"] = [float(v) for v in _px_]
                    bd["trajectory_y_gap"] = [float(v) for v in _py_]
                return save_scl_snapshot(_iid, operating_speed_rpm=_op,
                                         bearings_data=[bd], corrida_label=_lbl,
                                         captured_at=_cap)
            _scl_cap10 = ""
            if _scl_cap:
                from core.scl_history import _parse_capture_dt as _pcd
                _d = _pcd(_scl_cap)
                _scl_cap10 = _d.date().isoformat() if _d else ""
            _save_snapshot_ui(_mk_scl, key=f"scl_{_bid}",
                              default_label=(f"{b.name} · {_scl_cap10}" if _scl_cap10 else ""),
                              default_rpm=float(b.x.rpm or 0.0),
                              help_txt="Guarda ESTE cojinete. Repetí por cojinete "
                                       "para el set completo del arranque.")
        if _is_gap:
            _attf = "#1f9d55" if 20 <= _att <= 50 else "#e8890c"
            _chips = (
                f"<div class='sc-bar'>"
                f"<span class='sc-badge' style='background:{color}'>{status}</span>"
                f"<span class='sc-pill'>ε <b>{('—' if _no_clr else format(eps, '.2f'))}</b></span>"
                f"<span class='sc-pill' style='border-color:{_attf}44'>actitud "
                f"<b>{_att:.0f}°</b> {_side}</span>"
                f"<span class='sc-pill'>ascenso <b>{_rise:.{_dp}f} {_gu}</b></span>"
                f"<span class='sc-pill'>claro <b>{clr:.{_dp}f} {_gu}</b></span>"
                f"<span class='sc-pill'>op <b>{(b.x.rpm or 0):.0f} rpm</b></span></div>"
                f"<div class='sc-hint'>Círculo = claro · anillo rojo ε 0.95 (contacto) · "
                f"anillo azul ε 0.30 (riesgo whirl) · flecha = carga · "
                f"{'sondas ' + ('arriba' if max(_angx_sc, _angy_sc) <= 90 else 'abajo') + (' (Machines)' if _zona_sc == 'Machines' else '')} "
                f"X {_angx_sc:.0f}°R / Y {_angy_sc:.0f}°L (Bently) → H/V real. "
                f"ε 0=centro, 1=contacto.</div>")
        else:
            _chips = (
                f"<div class='sc-bar'><span class='sc-badge' style='background:{color}'>{status}</span>"
                f"<span class='sc-pill'>X <b>{gx_op:.{_dp + 1}f}</b> · Y <b>{gy_op:.{_dp + 1}f} {_gu}</b></span>"
                f"<span class='sc-pill'>ε≈<b>{eps:.2f}</b></span></div>"
                f"<div class='sc-hint'>Sin gap DC: no es un centerline físico. "
                f"Sube el export <b>Gap</b>.</div>")
        st.markdown(_chips, unsafe_allow_html=True)

elif view == "Bode":
    sw = _pick_sweep("bode_sw")
    if sw is None:
        st.warning("Bode: sube el **CSV de barrido Bode/Polar** (speed/rpm + "
                   "amplitude + phase) — o mira los guardados abajo.")
        st.markdown("#### 📂 Ver Bode guardados")
        _view_saved_bode("bode", "bode_hist_nodata")
    else:
        op, unit, diag, s, zone, _ampc, _phc = _sweep_controls(sw, "bode")
        zc = _ISO.get(zone, "#8090a6")
        ab, bc, cd = (s.get("iso_boundary_AB"), s.get("iso_boundary_BC"),
                      s.get("iso_boundary_CD"))
        from plotly.subplots import make_subplots
        # System1: FASE ARRIBA (lag, eje invertido) + AMPLITUD ABAJO.
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                            row_heights=[0.44, 0.56])
        amax = max(float(np.nanmax(_ampc)), cd or 0) * 1.12
        # zonas ISO en la AMPLITUD (row 2)
        for lo, hi, z in [(0.0, ab, "A"), (ab, bc, "B"), (bc, cd, "C"), (cd, amax, "D")]:
            if lo is None or hi is None:
                continue
            fig.add_hrect(y0=lo, y1=hi, line_width=0, fillcolor=_ISO[z],
                          opacity=0.08, row=2, col=1)
        _ra, _as, _pw0 = _vec_smooth(sw.rpm, _ampc, _phc)
        _rp, _ps = _ra, _unwrap_phase(_ra, _pw0)
        fig.add_trace(go.Scatter(x=_rp, y=_ps, mode="lines", name="Actual",
                                 line=dict(color=_NAVY, width=2.4, shape="spline",
                                           smoothing=0.6)), row=1, col=1)
        fig.add_trace(go.Scatter(x=_ra, y=_as, mode="lines", showlegend=False,
                                 line=dict(color=_AMBER, width=2.4, shape="spline",
                                           smoothing=0.6)), row=2, col=1)
        # --- Tramo (corrida arranque + parada) ---
        _tramo = SS.get("_sweep_tramo", "Subida") if SS.get("_sweep_seg") else ""
        _dn_ov = _dn_c = None
        if _tramo == "Ambos":
            _srv0 = SS.get("_srvec_bode")
            _dn_ov = _seg_down_overlay(sw.label, _srv0["thr"] if _srv0 else None)
            if _dn_ov is not None and _dn_ov[0].size >= 3:
                _dr, _da, _dpw, _dac, _dpc, _drr = _dn_ov
                _dps = _unwrap_phase(_dr, _dpw)
                if len(_ps) and len(_dps):        # misma ventana de 360° que la subida
                    _dps = _dps + 360.0 * round((float(_ps[-1]) - float(_dps[-1])) / 360.0)
                fig.data[-2].name = "Subida"
                fig.add_trace(go.Scatter(x=_dr, y=_dps, mode="lines", name="Bajada",
                                         line=dict(color="#2f6fb0", width=1.8, dash="dash")),
                              row=1, col=1)
                fig.add_trace(go.Scatter(x=_dr, y=_da, mode="lines", showlegend=False,
                                         line=dict(color="#2f6fb0", width=1.8, dash="dash")),
                              row=2, col=1)
                _dn_c = _seg_crit(_drr, _dac, _dpc, op)
                if _dn_c:
                    _lowd = _dn_c["revs"] < _CRIT_MIN_REVS
                    fig.add_vline(x=_dn_c["rpm"], line=dict(color="#2f6fb0", width=1, dash="dot"),
                                  row=2, col=1)
                    fig.add_annotation(x=_dn_c["rpm"], xref="x2", yref="y2 domain", y=0.06,
                                       xshift=4, xanchor="left", showarrow=False,
                                       text=(("≈ " if _lowd else "") + f"fc {_dn_c['rpm']:.0f} · AF "
                                             f"{_dn_c['q_factor']:.1f}"
                                             + (f" · baja confianza ({_dn_c['revs']} vueltas)" if _lowd else "")),
                                       font=dict(size=9.5, color="#2f6fb0"))
        _cmp = _saved_sweeps("bode", sw.label, "bode")
        for _ci, _cs in enumerate(_cmp):
            if _cs["rpm"].size < 3:
                continue
            _cr, _ca, _cp0 = _vec_smooth(_cs["rpm"], _cs["amp"], _cs["phase"])
            _crp, _cp = _cr, _unwrap_phase(_cr, _cp0)
            _ccol = _TREND_PAL[(_ci + 2) % len(_TREND_PAL)]
            fig.add_trace(go.Scatter(x=_crp, y=_cp, mode="lines", name=_cs["label"],
                          line=dict(color=_ccol, width=1.7, dash="dash")),
                          row=1, col=1)
            fig.add_trace(go.Scatter(x=_cr, y=_ca, mode="lines", showlegend=False,
                          line=dict(color=_ccol, width=1.7, dash="dash")),
                          row=2, col=1)
        # Críticas: en bandas ruidosas (ej la banda de resonancias estructurales
        # de la turbina) el detector marca decenas de picos. Para no ensuciar:
        # (1) sanity Q finito y ≤25; (2) preferir confirmadas (Δfase≥90°);
        # (3) AGRUPAR las cercanas (dentro de ~6% de op) y quedarse con la de
        # mayor amplitud por grupo; (4) tope 3. Etiquetas escalonadas.
        _rpm_arr = np.asarray(sw.rpm, float)
        _oo = np.argsort(_rpm_arr)
        _sa = np.asarray(_ampc, float)[_oo]; _sr = _rpm_arr[_oo]
        _puf = _unwrap_phase(sw.rpm, _phc)[_oo]   # fase desenrollada, ordenada

        def _enrich(c):
            """Completa AF por coef. de amplitud + Δφ del modo + confianza."""
            c = dict(c); _rc = float(c.get("rpm", 0))
            _i = int(np.argmin(np.abs(_sr - _rc))) if _sr.size else 0
            _apk = float(_sa[_i]) if _sa.size else float(c.get("amp_peak", 0))
            _hi = _sa[_sr >= 1.5 * _rc]
            _base = float(np.median(_hi)) if _hi.size >= 3 else 0.0
            c["af_ac"] = (_apk / _base) if (_base > 1e-9 and _apk > 0) else 0.0
            _dphi = float(c.get("phase_change_deg", 0))
            if _dphi <= 0 and _puf.size:
                _w = max(3, int(0.08 * _sr.size))
                _lo = max(0, _i - _w); _hiX = min(_sr.size - 1, _i + _w)
                _dphi = abs(float(_puf[_hiX] - _puf[_lo]))
            c["phase_change_deg"] = _dphi
            c["confirmed"] = bool(c.get("kind") == "confirmed" or _dphi >= 90)
            return c

        _allc = s.get("criticals", []) or []
        _clean = [c for c in _allc
                  if np.isfinite(c.get("q_factor", np.nan))
                  and 0 < float(c.get("q_factor", 0)) <= 25]
        _cf = [c for c in _clean
               if c.get("kind") == "confirmed"
               or c.get("phase_change_deg", 0) >= 90] or _clean
        _cf = sorted(_cf, key=lambda c: c["rpm"])
        _win = max(400.0, 0.06 * op)
        _clusters = []
        for c in _cf:
            if _clusters and (c["rpm"] - _clusters[-1][-1]["rpm"]) <= _win:
                _clusters[-1].append(c)
            else:
                _clusters.append([c])
        _showc = [max(cl, key=lambda c: c.get("amp_peak", 0))
                  for cl in _clusters][:3]
        # Fallback: si el detector NO resolvió ninguna crítica pero hay un pico
        # interior prominente (caída ≥30% después), lo mostramos como CANDIDATO
        # (baja confianza). Así "cuando el sistema no está seguro, igual indica".
        if not _showc and _sa.size >= 9:
            _k = max(3, (_sa.size // 60) | 1)
            _sm2 = np.convolve(_sa, np.ones(_k) / _k, mode="same")
            _mx = float(_sm2.max()); _best = None; _bdrop = 0.0
            _wn = max(5, int(0.30 * _sm2.size))
            for _i in range(2, _sm2.size - 2):
                # una RESONANCIA es un pico seguido de un valle: rankeamos por la
                # PROFUNDIDAD de la caída, no por la altura (así no gana el dwell
                # a op, que es alto pero no cae después).
                # descartar picos pegados a la velocidad de operación: son el
                # "dwell" (la máquina estabilizando a op con scatter), no una crítica.
                if _sr[_i] >= 0.92 * op:
                    continue
                if (_sm2[_i] >= _sm2[_i - 1] and _sm2[_i] >= _sm2[_i + 1]
                        and _sm2[_i] > 0.3 * _mx):
                    _valley = float(_sm2[_i:min(_sm2.size, _i + _wn)].min())
                    _drop = (_sm2[_i] - _valley) / _sm2[_i] if _sm2[_i] > 0 else 0.0
                    if _drop >= 0.30 and _drop > _bdrop:
                        _best = _i; _bdrop = _drop
            if _best is not None:
                _showc = [{"rpm": float(_sr[_best]), "amp_peak": float(_sm2[_best]),
                           "q_factor": 0.0, "phase_change_deg": 0.0,
                           "kind": "candidate"}]
        _showc = [_enrich(c) for c in _showc]
        for _j, c in enumerate(_showc):
            col = "#dc3545" if c["confirmed"] else "#8090a6"
            fig.add_vline(x=c["rpm"], line=dict(color=col, width=1.2, dash="dash"),
                          row=1, col=1)
            fig.add_vline(x=c["rpm"], line=dict(color=col, width=1, dash="dash"),
                          row=2, col=1)
            _aflab = (f"{c['q_factor']:.1f}" if c["q_factor"] > 0 else "~") + \
                     (f"/{c['af_ac']:.1f}" if c["af_ac"] > 0 else "")
            _tag = "" if c["confirmed"] else " (cand)"
            fig.add_annotation(x=c["rpm"], yref="paper", y=1.0, yshift=-14 * _j,
                               xshift=4, xanchor="left",
                               text=f"fc {c['rpm']:.0f}{_tag} · AF {_aflab} "
                                    f"· Δφ {c['phase_change_deg']:.0f}°",
                               showarrow=False, font=dict(size=9.5, color=col),
                               row=1, col=1)
        fig.add_vline(x=op, line=dict(color=_NAVY, width=1, dash="dot"),
                      annotation_text="op", annotation_position="top", row=1, col=1)
        fig.add_vline(x=op, line=dict(color=_NAVY, width=1, dash="dot"), row=2, col=1)
        fig.update_yaxes(title="Fase 1X (°) · lag", autorange="reversed", dtick=90,
                         row=1, col=1)
        fig.update_yaxes(title=f"Amplitud ({unit})", rangemode="tozero", row=2, col=1)
        fig.update_xaxes(title="Velocidad (rpm)", row=2, col=1)
        # --- Caja de lectura automática (clase mundial, Bently 5-4) ---
        _amp_op = _op_amp_steady(sw.rpm, _ampc, _phc, op)
        _srv = st.session_state.get("_srvec_bode")
        _box = [f"<b>Amp @op</b> {_amp_op:.1f} {unit}",
                f"<b>Zona ISO</b> {zone}"]
        _seg_lbl = {"Subida": " subida", "Bajada": " bajada", "Ambos": " subida"}.get(_tramo, "")
        if _showc:
            _c0 = _showc[0]
            _mg = (op - _c0["rpm"]) / op * 100.0 if op else 0.0
            _afs = (f"{_c0['q_factor']:.1f}" if _c0["q_factor"] > 0 else "~") + \
                   (f"/{_c0['af_ac']:.1f}" if _c0["af_ac"] > 0 else "")
            _ct = "" if _c0["confirmed"] else " (candidata, baja confianza)"
            _nrev = _crit_revs(sw.rpm, _c0["rpm"])
            if _c0["confirmed"] and _nrev < _CRIT_MIN_REVS:
                _ct = f" ≈ (baja confianza: {_nrev} vueltas)"
            _box.append(f"<b>Ncrit{_seg_lbl}</b>{_ct} {_c0['rpm']:.0f} rpm · AF {_afs}")
            _box.append(f"<b>Δφ modo</b> {_c0['phase_change_deg']:.0f}°")
            _box.append(f"<b>Margen a op</b> {_mg:+.0f}%")
        else:
            _box.append(f"<b>Ncrit{_seg_lbl}</b> no resuelta en el rango barrido")
        if _dn_c:
            _lowd = _dn_c["revs"] < _CRIT_MIN_REVS
            _box.append(f"<b>Ncrit bajada</b> {'≈ ' if _lowd else ''}{_dn_c['rpm']:.0f} rpm · "
                        f"AF {_dn_c['q_factor']:.1f}" + (" · baja confianza" if _lowd else ""))
        _box.append("<b>Forma modal</b> → vista Deflexión del eje")
        if _srv:
            _box.append(f"<b>Giro lento</b> {_srv['mag']:.1f} {_srv['unit']} ∠{_srv['ang']:.0f}°")
        else:
            _box.append("<b>Giro lento</b> SIN compensar ⚠")
        fig.add_annotation(xref="x2 domain", yref="y2 domain", x=0.99, y=0.97,
                           xanchor="right", yanchor="top", align="left",
                           showarrow=False, text="<br>".join(_box),
                           font=dict(size=10, color="#1e293b"),
                           bgcolor="rgba(244,249,255,0.94)",
                           bordercolor="#2f6fb0", borderwidth=1.2, borderpad=6)
        _figb = _layout(fig, f"Bode · {sw.label}" + (f" · {_tramo}" if _tramo else ""), h=560)
        if _cmp or _dn_c is not None or _dn_ov is not None:
            _figb.update_layout(showlegend=True,
                                legend=dict(orientation="h", y=1.07, x=0,
                                            font=dict(size=10)))
        if _DATA_SRC == _SRC_WM and SS.get("_nav_cur_rpm"):
            # Cursor vinculado (System1): rpm de la muestra actual del navegador.
            _figb.add_vline(x=float(SS["_nav_cur_rpm"]),
                            line=dict(color=_AMBER, width=1.6, dash="dash"))
            _figb.update_layout(clickmode="event+select", hovermode="closest")
            # puntos invisibles sobre la curva: Streamlit solo captura clics en PUNTOS
            _figb.add_trace(go.Scatter(x=_ra, y=_as, mode="markers", showlegend=False,
                                       marker=dict(size=16, color="rgba(0,0,0,0)"),
                                       hovertemplate="%{x:,.0f} rpm · clic = ver esta muestra<extra></extra>"),
                            row=2, col=1)
            _figb.add_trace(go.Scatter(x=_rp, y=_ps, mode="markers", showlegend=False,
                                       marker=dict(size=16, color="rgba(0,0,0,0)"),
                                       hovertemplate="%{x:,.0f} rpm · clic = ver esta muestra<extra></extra>"),
                            row=1, col=1)
            _evb = st.plotly_chart(_figb, use_container_width=True, config=_NOBAR,
                                   on_select="rerun", selection_mode="points", key="bode_link")
            try:
                _pts = (_evb or {}).get("selection", {}).get("points", []) if isinstance(_evb, dict) \
                    else list(getattr(getattr(_evb, "selection", None), "points", []) or [])
            except Exception:  # noqa: BLE001
                _pts = []
            if _pts:
                _xr = float(_pts[0].get("x"))
                if SS.get("_bode_last_click") != _xr:          # clic nuevo → mover el navegador
                    SS["_bode_last_click"] = _xr
                    SS["nav_goto_rpm"] = _xr
                    st.rerun()
            st.caption("Clic en la curva = llevar el navegador de muestras a esa rpm "
                       "(onda, espectro y órbita se actualizan).")
        else:
            st.plotly_chart(_figb, use_container_width=True, config=_NOBAR)
        _download_fig_button(fig, _vfile(f"Bode {sw.label}"), key="bode")
        if _tramo in ("Subida", "Bajada"):
            _oth_t = "Bajada" if _tramo == "Subida" else "Subida"
            _wf = next((x for x in rec.sweeps if x.label == sw.label), None)
            _ot = _seg_slice(_wf, _oth_t) if _wf is not None else None
            _ot_c = None
            if _ot is not None:
                _srv1 = SS.get("_srvec_bode")
                _oa, _op_ = np.asarray(_ot.amp, float), np.asarray(_ot.phase, float)
                if _srv1:
                    _oa, _op_, *_ = _runout_comp(_ot.rpm, _ot.amp, _ot.phase, _srv1["thr"])
                _ot_c = _seg_crit(_ot.rpm, _oa, _op_, op)
            if _ot_c:
                _lo2 = _ot_c["revs"] < _CRIT_MIN_REVS
                st.caption(f"Corrida arranque + parada · mostrando **{_tramo}**. {_oth_t}: crítica "
                           f"{'≈ ' if _lo2 else ''}{_ot_c['rpm']:.0f} rpm · AF {_ot_c['q_factor']:.1f}"
                           + (f" — **baja confianza**: cruzó la crítica en {_ot_c['revs']} vueltas "
                              f"(parada rápida; para medirla, parada de ≥ 60 s)." if _lo2 else ".")
                           + " Tramo «Ambos» = las dos curvas.")

        # --- Split crítico (plano Y vs X) + forma modal / precarga (Bently 5-10) ---
        import re as _re2
        _mm = _re2.match(r"\s*(\d+)\s*([XY])", (sw.label or "").upper())
        if _mm and _showc:
            _bn2, _pl = _mm.group(1), _mm.group(2)
            _oth = "Y" if _pl == "X" else "X"
            # sondas a 45° → los planos son Y / X de la sonda, no vertical/horizontal
            _plane = {"X": f"X ({_bn2}XD)", "Y": f"Y ({_bn2}YD)"}
            _sib = next((_seg_slice(w) for w in getattr(rec, "sweeps", [])
                         if _re2.match(rf"\s*{_bn2}\s*{_oth}", (w.label or "").upper())),
                        None)
            _sib_ncr = 0.0
            if _sib is not None:
                try:
                    from core.rotordynamics import detect_critical_speeds as _dcs
                    _sr3 = np.asarray(_sib.rpm, float)
                    _thr3 = float(_sr3.min() + 0.05 * (_sr3.max() - _sr3.min()))
                    _ac3, _pc3, *_ = _runout_comp(_sr3, _sib.amp, _sib.phase, _thr3)
                    # mismo binning vectorial que el plano mostrado (una muestra por
                    # vuelta → el detector veía ruido como críticas).
                    _rb3, _ab3, _pb3 = _bin_sweep(_sr3, _ac3, _pc3)
                    _sc = _dcs(rpm=_rb3, amp=_ab3, phase=_pb3,
                               measure_raw=_rb3.size < _sr3.size,
                               raw=(_sr3, _ac3, _pc3) if _rb3.size < _sr3.size else None)
                    # la crítica más PROMINENTE (mayor amplitud), no la más baja
                    # (que suele ser un pico espurio de ruido).
                    _sc = [c for c in _sc if np.isfinite(getattr(c, "q_factor", np.nan))
                           and 0 < getattr(c, "q_factor", 0) <= 25]
                    _sib_ncr = float(max(_sc, key=lambda c: getattr(c, "amp_peak", 0)).rpm) if _sc else 0.0
                except Exception:  # noqa: BLE001
                    _sib_ncr = 0.0
            _this_ncr = float(_showc[0]["rpm"])
            if _sib_ncr > 0 and _this_ncr > 0:
                _d = abs(_this_ncr - _sib_ncr) / max(_this_ncr, _sib_ncr) * 100.0
                if _d >= 5.0:
                    _stiff = _pl if _this_ncr > _sib_ncr else _oth
                    st.info(f"**Split crítico** (Bently 5-10): plano {_plane[_pl]} "
                            f"{_this_ncr:.0f} rpm vs {_plane[_oth]} {_sib_ncr:.0f} rpm "
                            f"(Δ {_d:.0f}%). El plano **{_plane[_stiff]}** es más RÍGIDO "
                            f"(crítica más alta) → anisotropía de soporte / precarga.")
                else:
                    st.caption(f"Crítica Y≈X ({_this_ncr:.0f}/{_sib_ncr:.0f} rpm, "
                               f"Δ {_d:.0f}%) → soporte ~isotrópico, sin split marcado.")
            elif _sib is None:
                st.caption(f"Split crítico: sube también el plano {_oth} del cojinete "
                           f"{_bn2} ({_bn2}{_oth}D) para comparar rigidez Y vs X.")
            # Forma modal / precarga
            _dphi = float(_showc[0].get("phase_change_deg", 0))
            if _dphi and _dphi < 130:
                st.caption(f"Δφ del modo {_dphi:.0f}° (< 180° ideal) → amortiguamiento "
                           "alto o **precarga** (gravedad / desalineación / fluido). "
                           "Forma modal del rotor → vista **Deflexión del eje**.")
            else:
                st.caption("Forma modal del rotor → vista **Deflexión del eje**.")

        def _mk_bode(_iid, _op, _lbl, _sw=sw, _u=unit, _a=_ampc, _p=_phc,
                     _crit=s.get("criticals") or []):
            from core.bode_history import save_bode_snapshot
            _r = np.asarray(_sw.rpm, float); _av = np.asarray(_a, float)
            _pv = np.asarray(_p, float)
            _o = np.argsort(_r)
            _rs, _as_, _ps = _r[_o], _av[_o], _pv[_o]
            _amp_op = _op_amp_steady(_rs, _as_, _ps, _op) if _rs.size else 0.0
            _ph_op = float(np.interp(_op, _rs, _ps)) if _rs.size else 0.0
            ent = {"sensor_label": _sw.label, "amp_at_op": _amp_op,
                   "phase_at_op": _ph_op, "amp_unit": _u, "phase_unit": "deg",
                   "trajectory_speed": [float(v) for v in _sw.rpm],
                   "trajectory_amp": [float(v) for v in _a],
                   "trajectory_phase": [float(v) for v in _p]}
            if _crit:
                c0 = _crit[0]
                ent["critical_speed_rpm"] = float(c0.get("rpm", 0))
                ent["critical_speed_amp"] = float(c0.get("amp_peak", 0))
                ent["critical_speed_phase_delta"] = float(c0.get("phase_change_deg", 0))
                ent["q_factor"] = float(c0.get("q_factor", 0))
            return save_bode_snapshot(_iid, operating_speed_rpm=_op,
                                      sensors_data=[ent], corrida_label=_lbl,
                                      sensor_id=_sw.label,
                                      captured_at=getattr(_sw, "captured_at", ""))
        _cap = (getattr(sw, "captured_at", "") or "")[:10]
        _tsuf = (f" · {SS.get('_sweep_tramo', 'Subida')}".replace("Ambos", "Subida")
                 if SS.get("_sweep_seg") else "")
        _save_snapshot_ui(_mk_bode, key=f"bode_{sw.label}", default_rpm=float(op),
                          default_label=(f"{sw.label} · {_cap}{_tsuf}" if _cap else ""))
        _diag_panel(diag, zone, zc)

elif view == "Polar":
    sw = _pick_sweep("polar_sw")
    if sw is None:
        st.markdown("#### 📂 Ver Polar guardados")
        _view_saved_bode("polar", "polar_hist_nodata")
        st.warning("Polar: sube el **CSV de barrido Bode/Polar** (speed/rpm + "
                   "amplitude + phase).")
    else:
        op, unit, diag, s, zone, _ampc, _phc = _sweep_controls(sw, "polar")
        zc = _ISO.get(zone, "#8090a6")
        # --- Orientación física estilo System1/Bently ---
        # 0° de fase en el ÁNGULO FÍSICO de la sonda (TDC=0°, R horario +, L
        # antihorario −) y la fase de ATRASO creciendo OPUESTA al giro. Así el
        # vector 1X apunta a la posición física del punto alto en el cojinete.
        import re as _rq
        _bid = _bearing_id(sw.label)
        _mg = _rq.search(r"\d+\s*([XYxy])", str(sw.label or ""))
        _axis = (_mg.group(1).upper() if _mg else "X")
        _angx, _angy, _zona = _probe_angles(_bid)
        # Ángulo físico de la sonda, horario desde el tope (R=+, L=−).
        _pang = (float(_angx) if _axis == "X" else -float(_angy))
        # Plotly: 0 math al este, CCW+. Horario-desde-tope φ → math = 90−φ.
        _rot0 = (90.0 - _pang) % 360.0
        _ccw_mach = bool(st.session_state.get("_rotsense_polar", True))
        # Fase de atraso crece OPUESTA al giro: máquina CCW → theta horario.
        _pdir = "clockwise" if _ccw_mach else "counterclockwise"
        _rsense_txt = "antihorario (CCW)" if _ccw_mach else "horario (CW)"
        _side_txt = "lado R" if _axis == "X" else "lado L"
        fig = go.Figure()
        th = list(range(0, 365, 5))
        for z, b in [("A", s.get("iso_boundary_AB")), ("B", s.get("iso_boundary_BC")),
                     ("C", s.get("iso_boundary_CD"))]:
            if b:
                fig.add_trace(go.Scatterpolar(r=[b] * len(th), theta=th, mode="lines",
                              line=dict(color=_ISO[z], width=1, dash="dot"),
                              hoverinfo="skip", showlegend=False))
        _rr, _ar, _pr = _vec_smooth(sw.rpm, _ampc, _phc)
        _rp2 = _rr
        # Escala radial COMPARTIDA por sección (turbina/generador): máx amplitud
        # entre todos los cojinetes de la misma sección en esta captura → 1XD y
        # 2XD (turbina) comparten escala; 5/6 (generador) comparten la suya.
        _sec = _bearing_section(cur_iid, sw.label)
        _sec_hi = _section_rad_max(cur_iid, [_seg_slice(w) for w in getattr(rec, "sweeps", [])], _sec)
        _data_hi = float(np.nanmax(_ar)) if len(_ar) else 0.0
        _rad_hi = max(_sec_hi, _data_hi, 1.0)
        _polar_gradient_line(fig, _ar, _pr, _rr, width=1.9)
        _tramo_p = SS.get("_sweep_tramo", "Subida") if SS.get("_sweep_seg") else ""
        _pdn = False
        if _tramo_p == "Ambos":
            _srvp = SS.get("_srvec_polar")
            _dnp = _seg_down_overlay(sw.label, _srvp["thr"] if _srvp else None)
            if _dnp is not None and _dnp[0].size >= 3:
                fig.add_trace(go.Scatterpolar(r=_dnp[1], theta=_dnp[2], mode="lines", name="Bajada",
                                              line=dict(color="#2f6fb0", width=1.6, dash="dash"),
                                              hovertemplate="Bajada · %{r:.2f} ∠%{theta:.0f}°<extra></extra>"))
                _rad_hi = max(_rad_hi, float(np.nanmax(_dnp[1])))
                _pdn = True
        _cmpp = _saved_sweeps("polar", sw.label, "polar")
        for _ci, _cs in enumerate(_cmpp):
            if _cs["rpm"].size < 3:
                continue
            _cra, _caa, _cpp = _vec_smooth(_cs["rpm"], _cs["amp"], _cs["phase"])
            if len(_caa):
                _rad_hi = max(_rad_hi, float(np.nanmax(_caa)))
            _ccol = _TREND_PAL[(_ci + 2) % len(_TREND_PAL)]
            fig.add_trace(go.Scatterpolar(r=_caa, theta=_cpp, mode="lines",
                          name=_cs["label"],
                          line=dict(color=_ccol, width=1.7, dash="dash"),
                          hoverinfo="skip"))
        # --- Punto pesado · punto alto · dirección de contrapeso (Bently 5-7/5-8) ---
        # El polar YA está compensado (origen trasladado al vector de giro lento).
        # Bajo la resonancia de equilibrado, el punto ALTO ≈ punto PESADO; el
        # contrapeso va ~180° opuesto al punto pesado.
        _pcrit = s.get("criticals", []) or []
        _cand = False
        # Fallback candidato (igual que el Bode): si el detector no resuelve una
        # crítica pero hay un pico interior con caída ≥30% (ej. 5X/5Y ~1010),
        # lo usamos para marcar pesado/alto como CANDIDATO (baja confianza).
        if not _pcrit:
            _ra3 = np.asarray(sw.rpm, float); _o3 = np.argsort(_ra3)
            _sr3 = _ra3[_o3]; _sa3 = np.asarray(_ampc, float)[_o3]
            if _sa3.size >= 9 and op > 0:
                _k3 = max(3, (_sa3.size // 60) | 1)
                _sm3 = np.convolve(_sa3, np.ones(_k3) / _k3, mode="same")
                _mx3 = float(_sm3.max()); _bst = None; _bd = 0.0
                _wn3 = max(5, int(0.30 * _sm3.size))
                for _i in range(2, _sm3.size - 2):
                    if _sr3[_i] >= 0.92 * op:
                        continue
                    if (_sm3[_i] >= _sm3[_i - 1] and _sm3[_i] >= _sm3[_i + 1]
                            and _sm3[_i] > 0.3 * _mx3):
                        _vy = float(_sm3[_i:min(_sm3.size, _i + _wn3)].min())
                        _dr = (_sm3[_i] - _vy) / _sm3[_i] if _sm3[_i] > 0 else 0.0
                        if _dr >= 0.30 and _dr > _bd:
                            _bst = _i; _bd = _dr
                if _bst is not None:
                    _pcrit = [{"rpm": float(_sr3[_bst])}]; _cand = True
        _hs_ph = _bal_ph = _hp_ph = None
        if _pcrit:
            _ncr = float(_pcrit[0].get("rpm", 0))
            _ra2 = np.asarray(sw.rpm, float); _oo = np.argsort(_ra2); _rs2 = _ra2[_oo]
            _zc = (np.asarray(_ampc, float)[_oo]
                   * np.exp(1j * np.radians(np.asarray(_phc, float)[_oo])))

            def _vec_at(rp):
                if _rs2.size < 2 or not (_rs2.min() <= rp <= _rs2.max()):
                    return None
                return complex(float(np.interp(rp, _rs2, _zc.real)),
                               float(np.interp(rp, _rs2, _zc.imag)))

            _rmax = float(np.nanmax(np.abs(_zc))) * 1.06 if _zc.size else 1.0
            # velocidad para el punto pesado: bien bajo la resonancia pero dentro
            # del rango barrido (clamp, por si la data arranca cerca de Ncrit).
            _rlow = (min(max(0.65 * _ncr, _rs2.min()), 0.95 * _ncr)
                     if (_ncr > 0 and _rs2.size) else 0.0)
            _zhs = _vec_at(_rlow) if _rlow > 0 else None
            _zhp = _vec_at(_ncr) if _ncr > 0 else None
            # Vector FORWARD 1X del par (Y+X): mismo punto físico en ambos planos.
            _fwd = None
            if _ncr > 0 and _rlow > 0:
                try:
                    _fwd = _forward_heavy(sw, [_seg_slice(w) for w in getattr(rec, "sweeps", [])], _angx, _angy,
                                          _ccw_mach, [_rlow, _ncr])
                except Exception:  # noqa: BLE001
                    _fwd = None
            if _zhs is not None and abs(_zhs) > 0:
                _hs_ph = float(np.degrees(np.angle(_zhs)) % 360.0)
                if _fwd:
                    _hs_ph = _fwd[0][0]
                _bal_ph = (_hs_ph + 180.0) % 360.0
                fig.add_trace(go.Scatterpolar(
                    r=[0, _rmax], theta=[_hs_ph, _hs_ph], mode="lines",
                    line=dict(color="#dc3545", width=2.4), hoverinfo="skip",
                    name="punto pesado"))
                fig.add_trace(go.Scatterpolar(
                    r=[_rmax], theta=[_hs_ph], mode="markers+text",
                    marker=dict(color="#dc3545", size=11, symbol="circle"),
                    text=["pesado"], textposition="top center",
                    textfont=dict(size=10, color="#dc3545"), hoverinfo="skip",
                    showlegend=False))
                fig.add_trace(go.Scatterpolar(
                    r=[0, _rmax], theta=[_bal_ph, _bal_ph], mode="lines",
                    line=dict(color="#1f9d55", width=2.2, dash="dot"),
                    hoverinfo="skip", name="contrapeso"))
                fig.add_trace(go.Scatterpolar(
                    r=[_rmax], theta=[_bal_ph], mode="markers+text",
                    marker=dict(color="#1f9d55", size=11, symbol="triangle-up"),
                    text=["contrapeso"], textposition="bottom center",
                    textfont=dict(size=10, color="#1f9d55"), hoverinfo="skip",
                    showlegend=False))
            if _zhp is not None and abs(_zhp) > 0:
                _hp_ph = float(np.degrees(np.angle(_zhp)) % 360.0)
                if _fwd:
                    _hp_ph = _fwd[1][0]
                fig.add_trace(go.Scatterpolar(
                    r=[abs(_zhp)], theta=[_hp_ph], mode="markers+text",
                    marker=dict(color="#e8890c", size=13, symbol="x"),
                    text=["alto (Ncrit)"], textposition="middle right",
                    textfont=dict(size=10, color="#e8890c"), hoverinfo="skip",
                    showlegend=False))
        # Marcadores de operación y Ncrit (consistentes con el visor de snapshots).
        if op and op > 0 and len(_rr) > 1:
            _ioa = float(np.interp(op, _rr, _ar)); _iop = float(np.interp(op, _rp2, _pr))
            fig.add_trace(go.Scatterpolar(
                r=[_ioa], theta=[_iop], mode="markers+text",
                marker=dict(color=_NAVY, size=11, symbol="circle"),
                text=[f"op {op:.0f}"], textposition="top center",
                textfont=dict(size=9, color=_NAVY), hoverinfo="skip", showlegend=False))
        _crl0 = (s.get("criticals") or [])
        if _crl0:
            _cr0 = float(_crl0[0].get("rpm", 0) or 0)
            if _cr0 > 0 and len(_rr) > 1:
                _cma = float(np.interp(_cr0, _rr, _ar)); _cmp2 = float(np.interp(_cr0, _rp2, _pr))
                fig.add_trace(go.Scatterpolar(
                    r=[_cma], theta=[_cmp2], mode="markers+text",
                    marker=dict(color="#dc3545", size=10, symbol="diamond"),
                    text=[f"Ncrit {_cr0:.0f}"], textposition="bottom center",
                    textfont=dict(size=9, color="#dc3545"), hoverinfo="skip", showlegend=False))
        fig.update_layout(template="plotly_white", height=560,
                          title=dict(text=f"Polar · {sw.label}" + (f" · {_tramo_p}" if _tramo_p else ""),
                                     font=dict(size=15)),
                          font=dict(family="IBM Plex Sans"), showlegend=bool(_cmpp) or _pdn,
                          legend=dict(orientation="h", y=1.08, x=0, font=dict(size=10)),
                          polar=dict(
                              angularaxis=dict(direction=_pdir, rotation=_rot0,
                                               dtick=30),
                              radialaxis=dict(range=[0, _rad_hi * 1.15],
                                              angle=_rot0, tickangle=_rot0)),
                          margin=dict(l=40, r=40, t=56, b=40))
        st.plotly_chart(fig, use_container_width=True, config=_NOBAR)
        st.caption(
            f"Orientación física: **0° de fase en la sonda {_axis} ({_side_txt}, "
            f"{abs(_pang):.0f}° del tope)**; fase de atraso creciendo **opuesta al "
            f"giro {_rsense_txt}** (Bently 5-6). El vector 1X apunta a la posición "
            f"física del punto alto en el cojinete. Giro ajustable en ⚙ Ajustes.")
        _rings_off = [z for z, b in [("A/B", s.get("iso_boundary_AB")),
                      ("B/C", s.get("iso_boundary_BC")), ("C/D", s.get("iso_boundary_CD"))]
                      if b and float(b) > _rad_hi * 1.15]
        if _rings_off:
            st.caption(f"Escala radial ajustada a la data (máx ≈ {_rad_hi:.0f} "
                       f"{unit}). Anillos ISO {', '.join(_rings_off)} quedan fuera de "
                       "escala (la vibración no alcanza ese límite).")
        if _hs_ph is not None:
            _ncr_txt = f" (Ncrit ≈ {float(_pcrit[0].get('rpm', 0)):.0f} rpm)"
            _cand_txt = (" · ⚠ Ncrit CANDIDATA (baja confianza): el detector no la "
                         "resolvió, estimada por la caída del pico — verificar."
                         if _cand else "")
            st.success(f"**Punto pesado ≈ {_hs_ph:.0f}°**{_ncr_txt} (respuesta bajo la "
                       f"resonancia, punto alto≈pesado) · **punto alto en Ncrit "
                       f"≈ {_hp_ph:.0f}°** · **contrapeso de prueba ~{_bal_ph:.0f}°** "
                       f"(opuesto al pesado). "
                       + ("Calculado con el **vector forward 1X del par Y+X** (no depende de la "
                          "anisotropía; mismo punto físico en ambos planos). "
                          if locals().get("_fwd") else "Solo con este plano (falta el par). ")
                       + "Base: Bently 5-7/5-8 · polar compensado."
                       + _cand_txt)
        else:
            st.info(
                "**Sin punto pesado/alto/contrapeso en este plano.** El detector no "
                "resolvió una resonancia de equilibrado: la amplitud **sigue subiendo "
                "hasta operación** sin caer tras un pico (no hay el 'lazo cerrado' "
                "clásico). El punto alto/pesado se define *en* la resonancia; si en "
                "este plano el pico está en/por encima de operación, no se puede fijar. "
                "Suele indicar **desbalance dominante** o un modo por encima del rango "
                "barrido. (En 6X/6Y la crítica ~1015 rpm sí cae y por eso ahí sí se "
                "marcan.)")
        _download_fig_button(fig, _vfile(f"Polar {sw.label}"), key="polar")
        if _tramo_p:
            _pc0 = (s.get("criticals") or [{}])[0].get("rpm") if s.get("criticals") else None
            _nr = _crit_revs(sw.rpm, float(_pc0)) if _pc0 else 0
            st.caption(f"Corrida arranque + parada · tramo **{_tramo_p}**"
                       + (" (curva continua = subida, punteada = bajada)" if _pdn else "")
                       + (f". ⚠ Crítica con baja confianza: {_nr} vueltas la cruzan." if (_pc0 and _nr < _CRIT_MIN_REVS) else "."))

        def _mk_polar(_iid, _op, _lbl, _sw=sw, _u=unit, _a=_ampc, _p=_phc,
                      _crit=s.get("criticals") or []):
            from core.polar_history import save_polar_snapshot
            _r = np.asarray(_sw.rpm, float); _av = np.asarray(_a, float)
            _pv = np.asarray(_p, float)
            _o = np.argsort(_r)
            _rs, _as_, _ps = _r[_o], _av[_o], _pv[_o]
            _amp_op = _op_amp_steady(_rs, _as_, _ps, _op) if _rs.size else 0.0
            _ph_op = float(np.interp(_op, _rs, _ps)) if _rs.size else 0.0
            ent = {"sensor_label": _sw.label, "amp_at_op": _amp_op,
                   "phase_at_op": _ph_op, "amp_unit": _u, "phase_unit": "deg",
                   "trajectory_speed": [float(v) for v in _sw.rpm],
                   "trajectory_amp": [float(v) for v in _a],
                   "trajectory_phase": [float(v) for v in _p]}
            if _crit:
                c0 = _crit[0]
                ent["critical_speed_rpm"] = float(c0.get("rpm", 0))
                ent["critical_speed_amp"] = float(c0.get("amp_peak", 0))
                ent["critical_speed_phase"] = float(c0.get("phase_change_deg", 0))
                ent["q_factor"] = float(c0.get("q_factor", 0))
            return save_polar_snapshot(_iid, operating_speed_rpm=_op,
                                       sensors_data=[ent], corrida_label=_lbl,
                                       sensor_id=_sw.label,
                                       captured_at=getattr(_sw, "captured_at", ""))
        _cap = (getattr(sw, "captured_at", "") or "")[:10]
        _tsuf = (f" · {SS.get('_sweep_tramo', 'Subida')}".replace("Ambos", "Subida")
                 if SS.get("_sweep_seg") else "")
        _save_snapshot_ui(_mk_polar, key=f"polar_{sw.label}", default_rpm=float(op),
                          default_label=(f"{sw.label} · {_cap}{_tsuf}" if _cap else ""))
        _sec_txt = _sec_name("1" if _sec == "driver" else "5",
                             (("turbina" if _sec == "driver" else "generador") if _is_sgt_rec
                              else ("conductora" if _sec == "driver" else "conducida")))
        st.caption(f"Radio = amplitud ({unit}) · ángulo = fase · color = rpm · "
                   "anillos punteados = límites ISO 20816-2 (A/B/C). Escala radial "
                   f"**compartida por la sección {_sec_txt}** (máx {_rad_hi:.0f} "
                   f"{unit}) → todos sus cojinetes se comparan a la misma escala.")
        _diag_panel(diag, zone, zc)

elif view == "Waterfall":
    # Espectros apilados en el TIEMPO (una traza por sesión del histórico).
    if not hist_caps:
        st.info("**Waterfall** — espectros apilados en el tiempo. Requiere varias "
                "capturas (modo **Histórico del activo**). Separa picos síncronos de "
                "los que cambian con la condición.")
    else:
        points = sorted({c.get("point", "") for c in hist_caps if c.get("point")})
        pt = st.selectbox("Punto", points, key="wf_pt")
        _ct = tuple((c["point"], c["day"], c["time"], c["key"]) for c in hist_caps
                    if c.get("point") == pt and c.get("day") and c.get("time") and c.get("key"))
        with st.spinner("Calculando espectros por sesión…"):
            spectra = _spectra(_ct, limit=24)
        if not spectra:
            st.warning(f"Sin espectros para {pt}.")
        else:
            fig = go.Figure()
            step = (max(float(np.max(a)) for _, _, a in spectra) or 1.0) * 0.6
            for i, (stamp, fr, amp) in enumerate(spectra):
                fig.add_trace(go.Scatter(
                    x=fr, y=amp + i * step, mode="lines",
                    line=dict(color=_NAVY if i % 2 == 0 else _STEEL, width=0.9),
                    name=stamp, hovertemplate=f"{stamp}<br>%{{x:.1f}} Hz<br>%{{y:.1f}}"))
            fig.update_xaxes(title="Frecuencia (Hz)")
            fig.update_yaxes(title="Amplitud apilada (offset por sesión)", showticklabels=False)
            st.plotly_chart(_layout(fig, f"Waterfall · {pt} · {len(spectra)} sesiones", h=560),
                            use_container_width=True, config=_NOBAR)
            _download_fig_button(fig, _vfile(f"Waterfall {pt}"), key="wf3d")
            st.caption("Cada traza = una sesión (offset vertical). Picos que crecen con el "
                       "tiempo = degradación; líneas rectas = síncronos estables.")

elif view == "Cascada" and _DATA_SRC == _SRC_WM and locals().get("_fdir"):
    # Cascada de una MEDICIÓN WATERMELON (curso p.109, 127): espectros vs rpm de toda
    # la corrida. Diagonales = órdenes (siguen la velocidad); verticales = frecuencias
    # naturales fijas (resonancias, whip). Líneas 0.5X / 1X / 2X de referencia.
    _clabs = [c.label for c in rec.channels]
    _cc1, _cc2 = st.columns([2, 1])
    with _cc1:
        _csel = st.selectbox("Canal", _clabs, key="casc_ch")
    with _cc2:
        _cgain = st.select_slider("Altura de los espectros", ["baja", "media", "alta"], value="media",
                                  key="casc_gain")
    _cd = _field_cascade(_fdir, _csel)
    if not _cd:
        st.info("La medición no tiene keyphasor o es muy corta para armar la cascada.")
    else:
        _r, _cpm, _A = _cd["rpm"], _cd["cpm"], _cd["amp"]
        _sp = float(np.median(np.diff(np.sort(_r)))) if _r.size > 1 else 100.0
        _sp = max(_sp, (float(_r.max()) - float(_r.min())) / max(_r.size, 1))
        _amax = float(np.percentile(_A.max(1), 95)) or 1.0
        _k = {"baja": 1.5, "media": 3.0, "alta": 6.0}[_cgain] * _sp / _amax
        fig = go.Figure()
        for _i in np.argsort(_r)[::-1]:                 # de atrás hacia adelante
            _base = float(_r[_i])
            fig.add_trace(go.Scatter(
                x=_cpm, y=_base + _A[_i] * _k, mode="lines",
                line=dict(color=_NAVY, width=1.0), showlegend=False,
                customdata=_A[_i],
                hovertemplate=f"{_base:,.0f} rpm<br>%{{x:,.0f}} cpm · %{{customdata:.2f}} {_cd['unit']}<extra></extra>"))
        _rr = np.array([float(_r.min()), float(_r.max())])
        for _o, _col, _nm in ((0.5, "#8b5cf6", "0.5X"), (1.0, _AMBER, "1X"), (2.0, "#1f9d55", "2X")):
            fig.add_trace(go.Scatter(x=_o * _rr, y=_rr, mode="lines", line=dict(color=_col, width=1.4, dash="dash"),
                                     name=_nm, hoverinfo="skip"))
        _sav = int(_cd.get("steady_avg") or 0)
        fig = _layout(fig, f"Cascada · {_csel} · {_r.size} espectros"
                      + (f" (estable = promedio de {_sav})" if _sav > 1 else ""), h=620)
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.04, x=0))
        fig.update_xaxes(title="Frecuencia (cpm)", range=[0, float(_cpm[-1])], showgrid=True,
                         gridcolor="rgba(120,140,170,.12)")
        fig.update_yaxes(title="Velocidad (rpm) · altura = amplitud " + _cd["unit"], showgrid=True,
                         gridcolor="rgba(120,140,170,.12)")
        st.plotly_chart(fig, use_container_width=True, config=_NOBAR)
        _download_fig_button(fig, _vfile(f"Cascada {_csel}"), key="casc_field")
        # componente subsíncrona dominante en operación (último 20 % de la velocidad)
        _hi = _r >= float(_r.max()) * 0.97
        if _hi.any() and _r.size:
            _Aop = _A[_hi].mean(0); _f1 = float(np.mean(_r[_hi]))
            _sb = (_cpm > 0.1 * _f1) & (_cpm < 0.9 * _f1)
            # Mismo motor que Espectro (por bloques de 64 vueltas): el promedio de
            # espectros emborrona una subsíncrona que DERIVA y deja ganar la banda
            # espejo 1X−f (p.ej. 0.70X cuando el whip real está en 0.19X).
            _cdx = None
            try:
                _cs = _field_subsync(_fdir, _csel)
                if _cs and len(_cs.get("t", [])) >= 3:
                    from core.spectrum_diagnostics import (classify_near_sync,
                                                           classify_steady_subsync,
                                                           same_as_near_sync)
                    _cdx = classify_steady_subsync(
                        _cs["t"], _cs["rpm"], _cs["sub_cpm"], _cs["sub_amp"], _cs["x1_amp"],
                        first_critical_rpm=_first_critical(getattr(rec, "sweeps", [])),
                        unit=_cs.get("unit", ""), floor=_cs.get("floor"))
                    if _cs.get("near_cpm"):
                        _cnr = classify_near_sync(
                            _cs["t"], _cs["rpm"], _cs["near_cpm"], _cs["near_amp"], _cs["x1_amp"],
                            _cs.get("near_floor"),
                            sub_cpm=(_cdx.get("sub_cpm")
                                     if _cdx.get("classification", "NONE") != "NONE" else None),
                            unit=_cs.get("unit", ""))
                        # la misma línea en 0.60–0.95X se informa como casi sincrónica
                        if same_as_near_sync(_cdx, _cnr, float(np.median(_cs["rpm"]))) or (
                                _cnr.get("classification", "NONE") != "NONE"
                                and _cdx.get("classification", "NONE") == "NONE"):
                            _cdx = _cnr
            except Exception:  # noqa: BLE001
                _cdx = None
            if _cdx and _cdx.get("classification", "NONE") != "NONE":
                st.caption(f"En operación ({_f1:,.0f} rpm): **{_cdx['headline']}**. "
                           "Detalle por bloques de 64 vueltas en la vista Espectro "
                           "(curso p.351–362). Confírmalo con la órbita sin filtro.")
            elif _sb.any():
                _ks = int(np.argmax(_Aop[_sb])); _fs_ = float(_cpm[_sb][_ks]); _as_ = float(_Aop[_sb][_ks])
                # banda espejo: si el pico está sobre 0.5X y hay componente en 1X−f, esa es la fundamental
                _fm = _f1 - _fs_
                if _fs_ > 0.5 * _f1 and _fm >= 0.15 * _f1:
                    _km = int(np.argmin(np.abs(_cpm - _fm)))
                    if _Aop[_km] >= 0.3 * _as_:
                        _fs_, _as_ = float(_cpm[_km]), float(_Aop[_km])
                st.caption(f"En operación ({_f1:,.0f} rpm): componente subsíncrona dominante en "
                           f"**{_fs_:,.0f} cpm ({_fs_ / _f1:.2f}X) · {_as_:.2f} {_cd['unit']}**. "
                           "Si se queda vertical (frecuencia fija) mientras la velocidad sube, es una "
                           "frecuencia natural: whip si coincide con la 1ª crítica y la velocidad supera "
                           "2× esa crítica; whirl si sigue ~0.4–0.48X (curso p.351–362). Confírmalo con "
                           "la órbita filtrada.")

elif view == "Cascada":
    # Espectros vs RPM (run-up / coast-down). Fuente: NI/ADRE run-up o barrido System1.
    if rec.sweeps:
        st.info("Barrido cargado — la **Cascada** vive mejor en **Bode/Polar** "
                "(amplitud y fase 1X vs rpm). La cascada por espectros completos vs rpm "
                "llega con el run-up por adquisición propia.")
    else:
        st.info("**Cascada** — espectros vs **RPM** en arranque/parada (run-up/coast-down). "
                "Separa resonancias (fijas en Hz) de órdenes (siguen la rpm) y revela las "
                "velocidades críticas. Requiere captura transitoria continua — llega con la "
                "adquisición directa **NI 9229/9234**.")


# ---- Reproducir (navegador de muestras): avanza una muestra y vuelve a dibujar ----
if _DATA_SRC == _SRC_WM and SS.get("nav_play"):
    import time as _tplay
    _tplay.sleep(0.5)
    SS["nav_i"] = int(SS.get("nav_i", 0)) + 1
    if SS["nav_i"] >= len(locals().get("_NAV") or []) - 1:
        SS["nav_play"] = False
    st.rerun()
