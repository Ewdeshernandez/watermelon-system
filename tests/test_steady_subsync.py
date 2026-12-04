import numpy as np

from core.rotordynamics import detect_critical_speeds
from core.spectrum_diagnostics import classify_steady_subsync


def _blocks(sub_amp, sub_cpm=2000.0, rpm=9100.0):
    n = len(sub_amp)
    return (np.arange(n) * 0.4, np.full(n, rpm), np.full(n, sub_cpm),
            np.asarray(sub_amp, float), np.full(n, 3.0))


def test_whip_intermittent_fixed_near_first_critical():
    amp = [1.2, 1.4, 0.1, 0.1, 0.1, 1.3, 1.5, 0.1, 0.1, 0.1, 1.1, 1.2] * 2
    r = classify_steady_subsync(*_blocks(amp), first_critical_rpm=2423, unit="mil pp")
    assert r["classification"] == "WHIP"
    assert r["intermittent"] and r["fixed"]
    assert "mil pp" in r["narrative"]


def test_whirl_near_half_x_without_critical():
    r = classify_steady_subsync(*_blocks([1.0] * 10, sub_cpm=4300.0))
    assert r["classification"] == "WHIRL"


def test_no_subsync_returns_none():
    r = classify_steady_subsync(*_blocks([0.05] * 10), first_critical_rpm=2423)
    assert r["classification"] == "NONE"


def test_subsync_not_whip_when_speed_below_twice_critical():
    r = classify_steady_subsync(*_blocks([1.0] * 10, sub_cpm=2000.0, rpm=3000.0),
                                first_critical_rpm=2423)
    assert r["classification"] != "WHIP"


def test_measure_raw_gives_higher_q_than_smoothed_peak():
    rpm = np.linspace(500, 9000, 150)
    fn, z = 2400.0, 0.08
    w = rpm / fn
    h = 1.0 / np.sqrt((1 - w ** 2) ** 2 + (2 * z * w) ** 2)
    amp = 1.0 * w ** 2 * h
    phase = np.degrees(np.arctan2(2 * z * w, 1 - w ** 2)) % 360
    s = detect_critical_speeds(rpm=rpm, amp=amp, phase=phase)
    r = detect_critical_speeds(rpm=rpm, amp=amp, phase=phase, measure_raw=True)
    assert s and r
    q_true = 1 / (2 * z)
    assert abs(r[0].q_factor - q_true) < abs(s[0].q_factor - q_true)


def test_beating_1x_does_not_turn_small_subsync_into_whip():
    n = 60
    t = np.arange(n) * 0.4
    x1 = 1.7 + 1.1 * np.sin(2 * np.pi * t / 2.6)          # 1X que bate 0.6–2.8
    r = classify_steady_subsync(t, np.full(n, 9125.0), np.full(n, 1569.0),
                                np.full(n, 0.22), x1, first_critical_rpm=1880,
                                floor=np.full(n, 0.02))
    assert r["classification"] == "NONE"


def test_noise_bump_on_resonance_flank_is_not_a_critical():
    rpm = np.linspace(200, 9000, 150)
    fn, z = 1900.0, 0.05
    w = rpm / fn
    h = 1.0 / np.sqrt((1 - w ** 2) ** 2 + (2 * z * w) ** 2)
    amp = 0.7 * w ** 2 * h
    amp[(rpm > 2800) & (rpm < 2900)] *= 1.5                  # bulto de ruido en el flanco
    phase = np.degrees(np.arctan2(2 * z * w, 1 - w ** 2)) % 360
    cs = [c for c in detect_critical_speeds(rpm=rpm, amp=amp, phase=phase, measure_raw=True)
          if np.isfinite(c.q_factor)]
    assert len(cs) == 1 and abs(cs[0].rpm - 1900) < 120


def test_whirl_drifting_into_critical_is_developing_whip():
    n = 100
    t = np.arange(n) * 0.4
    f = np.r_[np.linspace(2900, 1874, 85), np.full(15, 1874.0)]
    a = np.r_[np.full(85, 0.4), np.linspace(1.2, 2.0, 15)]
    r = classify_steady_subsync(t, np.full(n, 9993.0), f, a, np.full(n, 3.6),
                                first_critical_rpm=1852, unit="mil pp", floor=np.full(n, 0.03))
    assert r["classification"] == "WHIP" and r["developing"]
    assert "derivó" in r["narrative"]


def test_zone_d_by_amplitude_not_called_insufficient_margin():
    """Crítica lejos de op (margen API 684 sobrado) pero pico en zona D:
    el titular NO puede decir 'margen insuficiente'."""
    from core.diagnostics import build_polar_diagnostics_rotordyn
    rpm = np.linspace(200, 10000, 400)
    wn, z = 2000.0, 0.045
    r = rpm / wn
    h = (r ** 2) / np.sqrt((1 - r ** 2) ** 2 + (2 * z * r) ** 2)
    amp = 1.5 * h  # pico ~16.7 mil pp → zona D ISO 20816-2
    ph = np.degrees(np.arctan2(2 * z * r, 1 - r ** 2))
    d = build_polar_diagnostics_rotordyn(rpm=rpm, amp=amp, phase=ph, operating_rpm=10000,
                                         machine_group="group2", amp_unit="mil pp")
    assert "insuficiente" not in d["headline"]
    assert "límite C/D" in d["headline"]
    # ISO evalúa el estado estable (≈1.5 mil pp a 10 000 rpm), no el pico de paso
    assert d["structured"]["iso_zone"] in ("A", "B")
    assert d["structured"]["crossing_over_cd"] is True


def test_api617_separation_margin_formula():
    from core.rotordynamics import required_separation_margin_api684 as sm
    assert sm(2.0) == 0.0
    assert abs(sm(13.24) - 17 * (1 - 1 / 11.74)) < 1e-9          # bajo operación
    assert abs(sm(13.24, critical_below_operating=False) - (10 + 17 * (1 - 1 / 11.74))) < 1e-9


def test_fine_refinement_recovers_q_lost_by_wide_bins():
    """Barrido por vuelta con crítica angosta (Q real 15): bandas globales de ~66 rpm
    aplanan el pico; el refinamiento local con los vectores por vuelta lo recupera."""
    from core.rotordynamics import detect_critical_speeds
    rng = np.random.default_rng(3)
    wn, z = 2000.0, 1 / 30.0  # Q = 1/(2ζ) = 15
    r = np.sort(rng.uniform(150, 10000, 40000))
    rr = r / wn
    h = rr ** 2 / ((1 - rr ** 2) + 2j * z * rr)
    v = 1.2 * h + 0.03 * (rng.normal(size=r.size) + 1j * rng.normal(size=r.size))
    amp, ph = np.abs(v), (np.degrees(np.angle(v))) % 360   # fase = retraso
    nb = 150
    e = np.linspace(r.min(), r.max(), nb + 1)
    i = np.clip(np.digitize(r, e) - 1, 0, nb - 1)
    zz = amp * np.exp(-1j * np.radians(ph))
    c = np.bincount(i, minlength=nb)
    zm = (np.bincount(i, zz.real, nb) + 1j * np.bincount(i, zz.imag, nb)) / c
    rb, ab, pb = np.bincount(i, r, nb) / c, np.abs(zm), (-np.degrees(np.angle(zm))) % 360
    q_bin = max(detect_critical_speeds(rpm=rb, amp=ab, phase=pb, measure_raw=True),
                key=lambda c: c.amp_peak).q_factor
    q_ref = max(detect_critical_speeds(rpm=rb, amp=ab, phase=pb, measure_raw=True,
                                       raw=(r, amp, ph)), key=lambda c: c.amp_peak).q_factor
    assert abs(q_ref - 15) < abs(q_bin - 15)
    assert abs(q_ref - 15) / 15 < 0.10


def _probe_vec(w_t, theta_deg, wt):
    """Vector 1X (A·e^{−iφ}) que mide una sonda en θ (horario desde el tope) sobre
    una trayectoria w(t) compleja (ángulo horario desde el tope)."""
    x = np.real(w_t * np.exp(-1j * np.radians(theta_deg)))
    return 2 * np.mean(x * np.exp(-1j * wt))


def test_forward_highspot_recovers_rotor_angle_on_flat_orbit():
    """Órbita MUY plana (anisotropía): cada sonda sola daría ángulos distintos; el
    vector forward devuelve el punto alto real y el mismo punto físico en Y y X."""
    from core.rotordynamics import forward_1x_highspot, phase_in_probe_frame
    wt = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    for ccw in (False, True):
        s = -1.0 if ccw else 1.0
        beta = np.radians(70.0)
        F, B = 1.0 * np.exp(1j * beta), 0.8 * np.exp(1j * np.radians(200.0))
        w = F * np.exp(1j * s * wt) + B * np.exp(-1j * s * wt)
        vx, vy = _probe_vec(w, 45.0, wt), _probe_vec(w, -45.0, wt)
        b, mag = forward_1x_highspot(vy, vx, -45.0, 45.0, ccw)
        assert abs(((b - 70.0) + 180) % 360 - 180) < 0.5
        assert abs(mag - 1.0) < 1e-6
        # mismo punto físico visto desde cada sonda: φ distinto, β igual
        py, px = phase_in_probe_frame(b, -45.0, ccw), phase_in_probe_frame(b, 45.0, ccw)
        d = 1.0 if ccw else -1.0
        assert abs(((-45.0 + d * py) - (45.0 + d * px) + 180) % 360 - 180) < 1e-6


def test_direct_smoothing_uses_local_time_window():
    """Direct no debe aplastar un pico corto a baja rpm (ventana = tiempo local)."""
    import numpy as np
    from core.analysis.field_capture import _smooth_local_time
    rpm = np.r_[np.full(300, 2000.0), np.full(3000, 10000.0)]
    pp = np.ones(rpm.size); pp[140:160] = 20.0          # pico de 20 vueltas a 2000 rpm
    out = _smooth_local_time(pp, rpm, 0.5, 8)          # 0.5 s a 2000 rpm ≈ 17 vueltas
    assert out[150] > 15.0
    flat = _smooth_local_time(np.ones(100), np.full(100, 10000.0), 0.5, 8)
    assert np.allclose(flat, 1.0)


def test_near_sync_component_flagged_and_mirror_not_duplicated():
    import numpy as np
    from core.spectrum_diagnostics import classify_near_sync
    n = 40
    t = np.arange(n) * 1.2; rpm = np.full(n, 9990.0)
    near = np.linspace(8160, 8740, n); amp = np.linspace(0.3, 0.53, n)
    x1 = np.full(n, 3.1); fl = np.full(n, 0.03)
    d = classify_near_sync(t, rpm, near, amp, x1, fl, unit="mil pp")
    assert d["classification"] == "NEAR_SYNC" and 0.8 < d["ratio"] < 0.9 and d["drift"]
    # si la subsíncrona reportada es su espejo (1X − f), no se repite
    assert classify_near_sync(t, rpm, near, amp, x1, fl,
                              sub_cpm=9990 - float(np.median(near)))["classification"] == "NONE"
    # chica frente al 1X → nada
    assert classify_near_sync(t, rpm, near, amp * 0.2, x1, fl)["classification"] == "NONE"


def test_1x_beat_detected_only_with_near_sync_component():
    import numpy as np
    from core.spectrum_diagnostics import detect_1x_beat
    t = np.arange(0, 80, 0.02); rpm = 2000 + 100 * t            # arranque 2000 → 10 000
    phase = np.cumsum(rpm / 60.0) * 0.02 * 2 * np.pi
    delta = 0.0025
    z = 2.0 + 1.2 * np.exp(-1j * delta * phase)                  # 1X + componente 0.9975X
    b = detect_1x_beat(t, np.abs(z), rpm)
    assert b["found"] and abs(b["delta"] - delta) < 0.0006
    assert not detect_1x_beat(t, np.full(t.size, 2.0) + 0.002 * t, rpm)["found"]   # 1X liso


def test_1x_beat_span_is_one_contiguous_stretch_not_whole_run():
    """Arranque + estado estable + parada: el tramo marcado no debe tragarse el estable."""
    import numpy as np
    from core.spectrum_diagnostics import detect_1x_beat
    t = np.arange(0, 200, 0.02)
    rpm = np.interp(t, [0, 80, 160, 200], [2000, 10000, 10000, 3000])
    phase = np.cumsum(rpm / 60.0) * 0.02 * 2 * np.pi
    z = 2.0 + 1.2 * np.exp(-1j * 0.0025 * phase)
    b = detect_1x_beat(t, np.abs(z), rpm)
    assert b["found"] and b["t1"] < 100 and b["t0"] < 20


def test_drifting_subsync_not_called_fixed_when_only_late_bursts_are_big():
    """RK-SIGA-01 13:06: la línea sube 8 460 → 8 900 cpm a 9 993 rpm, pero solo las
    ráfagas del final pasan el 20 % del 1X → antes salía «subsíncrona fija»."""
    from core.spectrum_diagnostics import classify_near_sync, same_as_near_sync
    n = 60
    t = np.arange(n) * 1.4; rpm = np.full(n, 9993.0)
    f = np.linspace(8460, 8900, n); a = np.r_[np.full(40, 0.45), np.full(20, 0.78)]
    x1 = np.full(n, 3.4); fl = np.full(n, 0.02)
    sub = classify_steady_subsync(t, rpm, f, a, x1, first_critical_rpm=1877, unit="mil pp", floor=fl)
    assert sub["classification"] == "SUBSYNC" and not sub["fixed"]
    assert sub["drift_from_cpm"] < 8650 < sub["drift_to_cpm"]
    assert "fija entre" not in sub["narrative"] and "deriva" in sub["headline"]
    near = classify_near_sync(t, rpm, f, a, x1, fl, unit="mil pp")
    assert same_as_near_sync(sub, near, 9993.0)          # misma línea → se informa una vez


def test_fixed_subsync_still_fixed_and_whip_not_merged_with_near():
    from core.spectrum_diagnostics import same_as_near_sync
    amp = [1.2, 1.4, 0.1, 0.1, 0.1, 1.3, 1.5, 0.1, 0.1, 0.1, 1.1, 1.2] * 2
    t, rpm, f, a, x1 = _blocks(amp)
    w = classify_steady_subsync(t, rpm, f, a, x1, first_critical_rpm=2423, floor=np.full(len(amp), 0.02))
    assert w["classification"] == "WHIP" and w["fixed"] and w["drift_from_cpm"] is None
    assert not same_as_near_sync(w, {"classification": "NEAR_SYNC", "near_cpm": 8000.0}, 9100.0)
