import numpy as np

from core.remote_monitoring import field_views as FV

FS = 12800.0
F1 = 1015 / 60.0


def _sig(sec=2.0):
    t = np.arange(int(FS * sec)) / FS
    x = 1.0 * np.sin(2 * np.pi * F1 * t) + 0.3 * np.sin(2 * np.pi * 2 * F1 * t + 0.5) \
        + 0.2 * np.sin(2 * np.pi * 3000 * t)          # "pasto" de alta frecuencia
    return t, x


def test_disp():
    assert FV.disp("1Y_D") == "1YD" and FV.disp("KPH") == "KPH"


def test_order_filter_keeps_only_that_order():
    _, x = _sig()
    mid = slice(len(x) - int(4 * FS / F1), len(x))   # las últimas 4 vueltas (las que se dibujan)
    one = FV.order_filter(x, FS, F1, 1.0)[mid]
    assert abs((one.max() - one.min()) / 2 - 1.0) < 0.05
    two = FV.order_filter(x, FS, F1, 2.0)[mid]
    assert abs((two.max() - two.min()) / 2 - 0.3) < 0.05
    assert not FV.order_filter(x, FS, None, 1.0).any()


def test_direct_band_removes_high_frequency_grass():
    _, x = _sig()
    d = FV.apply_filter(x, FS, F1, "Direct", (1.0, 1000.0))
    fr, mag = FV.spectrum(d, FS)
    assert mag[np.argmin(np.abs(fr - 3000))] < 1e-3


def test_wave_window_starts_on_keyphasor_and_spans_revs():
    n = int(FS * 2)
    per = FS / F1
    pulses = (np.arange(0, n, per)).astype(int)
    a, b = FV.wave_window(n, FS, F1, revs=4, pulses=pulses)
    assert a in set(pulses) and abs((b - a) - 4 * per) < 2
    a2, b2 = FV.wave_window(n, FS, None)
    assert b2 - a2 == int(0.1 * FS)


def test_span_follows_running_speed():
    assert abs(FV.span_hz("10X", F1, FS) - 10 * F1) < 1e-9
    assert FV.span_hz("10X", None, FS, cfg_fmax=1000) == 1000
    assert FV.span_hz("50X", 400.0, FS) == FS / 2.56          # tope fs/2.56
    assert FV.span_hz("Fmax de Acquisition", F1, FS, cfg_fmax=500) == 500


def test_order_amps_pp_convention():
    _, x = _sig()
    fr, mag = FV.spectrum(x, FS)
    amps = dict(FV.order_amps(fr, mag, F1, n=3, k=2.0))
    assert abs(amps[1] - 2.0) < 0.1 and abs(amps[2] - 0.6) < 0.05


def test_nice_radius():
    assert FV.nice_radius(0.37) == 0.5 and FV.nice_radius(1.2) == 2.0
    assert FV.nice_radius(0) == 1.0


def test_trend_buffer_drops_warmup_spike_and_keeps_channels():
    tb = FV.TrendBuffer(warmup_s=4.0)
    tb.start(100.0)
    assert tb.add(101.0, {"1Y_D": {"direct": 50.0}}) is False   # pico del arranque
    assert tb.add(105.0, {"1Y_D": {"direct": 0.85, "a1": 0.55}})
    assert tb.add(107.0, {"1Y_D": {"direct": 0.86}, "1X_D": {"direct": 0.68}})
    t, y = tb.series("1Y_D", "direct")
    assert list(y) == [0.85, 0.86] and len(t) == 2
    _, yx = tb.series("1X_D", "direct")
    assert np.isnan(yx[0]) and yx[1] == 0.68
    assert tb.last("1Y_D", "direct", 1) == [0.86]


def test_sync_order_filter_tracks_runup_and_ignores_rpm_error():
    # arranque 1000→3000 rpm en 3 s, 1X = 1.0 de amplitud; pulsos reales del keyphasor
    fs = 16666.0
    t = np.arange(int(3 * fs)) / fs
    f = (1000 + 2000 * t / 3) / 60.0
    ph = 2 * np.pi * np.cumsum(f) / fs
    x = np.cos(ph) + 0.05 * np.random.default_rng(0).standard_normal(t.size)
    pulses = np.flatnonzero(np.diff(np.floor(ph / (2 * np.pi))) > 0) + 1
    y = FV.order_filter(x, fs, f[-1] * 0.99, 1.0, pulses=pulses)      # rpm 1 % errada: no importa
    for a, b in ((pulses[5], pulses[6]), (pulses[-3], pulses[-2])):
        assert abs((y[a:b].max() - y[a:b].min()) / 2 - 1.0) < 0.06


def test_order_filter_without_pulses_tolerates_small_rpm_error():
    _, x = _sig(4.0)
    y = FV.order_filter(x, FS, F1 * 1.003, 1.0)                        # rpm cuantizada −0.3 %
    mid = slice(len(x) - int(4 * FS / F1), len(x))
    assert abs((y[mid].max() - y[mid].min()) / 2 - 1.0) < 0.05


def test_keyphasor_rpm_not_quantized():
    from core.remote_monitoring.keyphasor import detect_keyphasor
    fs = 16666.6667
    rpm = 7540.98
    t = np.arange(int(2 * fs)) / fs
    k = np.where((t * rpm / 60.0) % 1.0 < 0.05, -14.8, -9.9)
    r = detect_keyphasor(k, fs)
    assert abs(r.rpm - rpm) < 2.0          # antes 7518.8 (periodo en muestras enteras)
