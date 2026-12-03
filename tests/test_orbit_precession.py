import numpy as np

from core.orbit_render import compute_orbit


def _orbit(direction: str, fs=8000.0, rpm=3000.0, n=8000):
    """Órbita 1X circular que GIRA en `direction` vista con H der./V arriba, medida
    con sondas X 45°R / Y 45°L (Y = 90° antihorario desde X)."""
    t = np.arange(n) / fs
    w = 2 * np.pi * rpm / 60.0
    s = 1.0 if direction == "CCW" else -1.0
    H, V = np.cos(s * w * t), np.sin(s * w * t)
    ax, ay = np.radians(45.0), np.radians(45.0)
    x = H * np.sin(ax) + V * np.cos(ax)          # proyección sobre la sonda X (45° der.)
    y = -H * np.sin(ay) + V * np.cos(ay)         # sonda Y (45° izq.)
    return x, y, fs, rpm


def test_precession_follows_configured_rotation():
    for motion in ("CW", "CCW"):
        x, y, fs, rpm = _orbit(motion)
        same = compute_orbit(x, y, fs_hz=fs, rpm=rpm, bearing_label="1", fmode="1X",
                             ang_x=45, ang_y=45, rotation=motion)
        other = compute_orbit(x, y, fs_hz=fs, rpm=rpm, bearing_label="1", fmode="1X",
                              ang_x=45, ang_y=45, rotation=("CCW" if motion == "CW" else "CW"))
        assert same["prec"] == "Forward" and same["rot_api"] == motion
        assert other["prec"] == "Reverse"
