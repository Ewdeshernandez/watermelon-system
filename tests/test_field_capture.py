import numpy as np

from core.analysis import field_capture as FC
from core.remote_monitoring import recorder as R


def _make_run(tmp_path, monkeypatch):
    """Arranque sintético 600→3600 rpm con crítica a 2000 rpm, keyphasor + 1Y/1X."""
    monkeypatch.setattr(R, "_persist_root", lambda: str(tmp_path))
    fs = 16666.0
    t = np.arange(int(20 * fs)) / fs
    rpm = 600 + 3000 * t / 20
    ph = 2 * np.pi * np.cumsum(rpm / 60.0) / fs
    r = rpm / 2000.0
    amp = 2.0 / np.sqrt((1 - r ** 2) ** 2 + (2 * 0.08 * r) ** 2) * r ** 2    # mil pp
    lag = np.arctan2(2 * 0.08 * r, 1 - r ** 2)
    y = -10.0 + 0.2 * (amp / 2) * np.cos(ph - lag)                          # V (200 mV/mil)
    x = -10.0 + 0.2 * (amp / 2) * np.cos(ph - lag - np.pi / 2)
    kph = np.where((ph / (2 * np.pi)) % 1.0 < 0.04, -14.8, -9.8)
    rec = R.TransientRecorder("rk", fs, [
        {"name": "KPH 1", "units": "pulses/rev", "coupling": "DC", "bnc_port": 21, "sensitivity_mv_per_eu": 1.0},
        {"name": "1Y_D", "units": "mil pp", "coupling": "DC", "bnc_port": 22, "sensitivity_mv_per_eu": 200.0},
        {"name": "1X_D", "units": "mil pp", "coupling": "DC", "bnc_port": 23, "sensitivity_mv_per_eu": 200.0}],
        rec_id="run", fs_source=lambda: fs)
    blk = int(0.1 * fs)
    data = np.vstack([kph, y, x]).astype(np.float32)
    for a in range(0, data.shape[1] - blk + 1, blk):
        rec.append(data[:, a:a + blk])
    rec.stop()
    return rec.dir


def test_field_capture_becomes_rotordynamics_record(tmp_path, monkeypatch):
    d = _make_run(tmp_path, monkeypatch)
    r = FC.build(d)
    assert [c.label for c in r.channels] == ["1YD", "1XD"]          # Y antes que X
    c = r.channels[0]
    assert c.spr == 128 and c.unit == "mil pp" and abs(c.rpm - 3600) < 80   # 32 vueltas promediadas en rampa
    assert len(r.bearings) == 1 and r.bearings[0].name == "1YD/1XD"
    sw = {s.label: s for s in r.sweeps}["1YD 1X"]
    k = int(np.argmax(sw.amp))
    assert abs(sw.rpm[k] - 2000) < 150                                # crítica
    assert sw.amp[-1] < sw.amp[k]
    lo, hi = sw.phase[2], sw.phase[-2]
    assert 120 < (hi - lo) % 360 < 240                                # giro de fase ~180°
    assert {(t.label, t.variable) for t in r.trends} >= {("1YD Direct", "Direct"), ("1YD 1X", "1X")}
    mid = FC.build(d, t_s=10.0)
    assert abs(mid.channels[0].rpm - 2100) < 120


def test_sync_spr_covers_proximity_band_at_low_speed():
    from core.analysis.field_capture import sync_spr
    for rpm in (200, 491, 1000, 3600, 8700):
        spr = sync_spr(rpm, 16666.7)
        assert spr / 2 * rpm >= 60000          # Nyquist ≥ 60 000 cpm (1 kHz)
        assert spr >= 128 and spr & (spr - 1) == 0


def test_every_revolution_in_sweeps_and_gap_for_centerline(tmp_path, monkeypatch):
    d = _make_run(tmp_path, monkeypatch)
    r = FC.build(d)
    n_rev = len(FC.timeline(d)["rpm"])
    sw = {s.label: s for s in r.sweeps}["1YD 1X"]
    assert len(sw.rpm) == n_rev                          # una muestra por vuelta (antes ~400)
    assert len(r.gap_bearings) == 1
    g = r.gap_bearings[0]
    assert g.name == "1YD/1XD" and g.x.kind == "gap" and g.x.unit == "mil"
    assert len(g.y.v) == n_rev and abs(float(np.median(g.y.v)) - 50.0) < 1.0   # −10 V / 200 mV/mil


def test_nav_samples_step_by_rpm_then_time():
    t = np.linspace(0, 20, 2001)
    rpm = np.where(t < 10, 300 * t, 3000.0)               # arranque y luego estable
    nav = FC.nav_samples(t, rpm, step_rpm=100, steady_s=2)
    rp = [r_ for _t, r_ in nav]
    assert 28 <= sum(1 for r_ in rp if r_ < 2990) <= 32   # ~cada 100 rpm en la rampa
    steady = [t_ for t_, r_ in nav if r_ >= 2990]
    assert 4 <= len(steady) <= 7                           # ~cada 2 s en estable
    assert len(FC.nav_samples(t, rpm, step_rpm=0)) == t.size


def test_probe_angles_come_from_machines_config(monkeypatch):
    from types import SimpleNamespace as NS
    from core import rd_figures as RF
    import core.remote_monitoring.config as C
    setup = NS(channels=[NS(point_label="1Y_D", sensor_type="proximity", angle_deg=45.0, plane=1),
                         NS(point_label="1X_D", sensor_type="proximity", angle_deg=45.0, plane=1),
                         NS(point_label="KPH", sensor_type="keyphasor", angle_deg=90.0, plane=0)])
    monkeypatch.setattr(C, "find_setup_cloud_by_instance", lambda iid, client=None: {"setup": setup})
    RF._CFG_ANG_CACHE.clear(); RF._CFG_SETUP_CACHE.clear()
    assert RF.probe_angles("1", iid="rk") == (45.0, 45.0, "Machines")      # no la tabla del SGT-300
    assert RF.probe_angles("1")[:2] == (135.0, 135.0)                       # sin máquina → respaldo
    RF._CFG_ANG_CACHE.clear(); RF._CFG_SETUP_CACHE.clear()


def test_cascade_shows_order_line_and_averages_steady(tmp_path, monkeypatch):
    d = _make_run(tmp_path, monkeypatch)
    c = FC.cascade(d, "1YD", n_spectra=30, revs=8)
    assert c and c["amp"].shape[0] == c["rpm"].size and c["amp"].shape[1] == c["cpm"].size
    # en cada espectro el pico está en 1X (cpm ≈ rpm)
    for k in range(0, c["rpm"].size, 5):
        pk = c["cpm"][int(np.argmax(c["amp"][k]))]
        assert abs(pk - c["rpm"][k]) < 0.12 * c["rpm"][k]


def test_trends_include_1x_phase_for_apht(tmp_path, monkeypatch):
    d = _make_run(tmp_path, monkeypatch)
    r = FC.build(d)
    ph = {t.label: t for t in r.trends if t.variable == "1X fase"}
    assert "1YD 1X fase" in ph and ph["1YD 1X fase"].unit == "°"
    assert 0 <= float(np.nanmin(ph["1YD 1X fase"].values)) and float(np.nanmax(ph["1YD 1X fase"].values)) <= 360
    assert getattr(r.channels[0], "gap_dc", None) is not None    # gap para el Tabular


def test_pulses_drop_edge_bounce_at_chain_start():
    from core.analysis.field_capture import pulses
    fs = 10000.0
    k = np.zeros(int(fs * 12))
    edges = [1000, 1026] + list(range(1026 + 40000, 1026 + 40000 + 6000 * 10, 6000))
    for e in edges:
        k[e:e + 20] = -8.0
    p = pulses(k, fs)
    assert 1026 not in p.tolist()
    g = np.diff(p)
    assert (60 * fs / g[g < 2 * fs]).max() < 200
