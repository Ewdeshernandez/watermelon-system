from types import SimpleNamespace as NS

from core.remote_monitoring import config_bridge as CB
from core.remote_monitoring.config import (AcqSetup, BearingRow, ChannelRow, MachineConfig,
                                           setup_from_dict, setup_to_dict)


def _setup(**kw):
    return AcqSetup(machine=MachineConfig(name="RK", rotation="CCW", n_bearings=2),
                    channels=[ChannelRow(bnc_port=22, point_label="1Y_D", plane=1, sensor_type="proximity", angle_deg=45),
                              ChannelRow(bnc_port=23, point_label="1X_D", plane=1, sensor_type="proximity", angle_deg=45)],
                    layout={"machines": [{"type": "motor", "name": "Rotor kit", "bearings": 2}]}, **kw)


def test_bearings_roundtrip_and_old_json_without_them():
    s = _setup(bearings=[BearingRow(n=1, clearance=6.0, clearance_unit="mil", clearance_source="oem",
                                    rotation="CW", slow_roll_rpm=300)])
    back = setup_from_dict(setup_to_dict(s))
    assert back.bearings[0].clearance == 6.0 and back.bearings[0].rotation == "CW"
    assert setup_from_dict({"machine": {"name": "old"}}).bearings == []


def test_ensure_bearings_one_row_per_train_bearing_keeps_data():
    s = _setup(bearings=[BearingRow(n=1, clearance=6.0)])
    CB.ensure_bearings(s)
    assert [b.n for b in s.bearings] == [1, 2]
    s2 = _setup(); s2.layout = {}; s2.machine.n_bearings = 2
    s2.channels.append(ChannelRow(bnc_port=24, point_label="5Y_D", plane=5, sensor_type="proximity"))
    assert len(CB.ensure_bearings(s2).bearings) == 5     # sin tren dibujado: hasta el cojinete con sondas
    assert s.bearings[0].clearance == 6.0 and s.bearings[1].equipment == "Rotor kit"
    assert "bearings" in CB.normalize(s) and len(CB.normalize(s)["bearings"]) == 2


def test_missing_clearance_warns_in_validation():
    d = setup_to_dict(_setup())
    codes = {f["code"]: f for f in CB.findings(d)}
    assert codes["bearing_clearance"]["level"] == "warn"
    d2 = setup_to_dict(_setup(bearings=[BearingRow(n=1, clearance=6.0)]))
    assert "bearing_clearance" not in {f["code"] for f in CB.findings(d2)}


def test_analysis_reads_bearing_data_from_machines(monkeypatch):
    from core import rd_figures as RF
    import core.remote_monitoring.config as C
    s = _setup(bearings=[BearingRow(n=1, clearance=6.0, clearance_unit="mil", clearance_source="est",
                                    rotation="CW", slow_roll_rpm=350)])
    monkeypatch.setattr(C, "find_setup_cloud_by_instance", lambda iid, client=None: {"setup": s})
    RF._CFG_SETUP_CACHE.clear(); RF._CFG_ANG_CACHE.clear()
    v, src = RF.bearing_clearance("1", "rk", unit="µm")
    assert abs(v - 152.4) < 1e-6 and src == "est"
    assert RF.bearing_clearance("1", "rk", unit="mil")[0] == 6.0
    assert RF.bearing_clearance("2", "rk") is None                  # sin dato → None (no inventar)
    assert RF.bearing_rotation("1", "rk") == "CW"                   # el del cojinete
    assert RF.bearing_rotation("2", "rk") is None                   # sin giro propio → no inventa
    assert RF.bearing_rotation("2", "rk", inherit=True) == "CCW"    # opcional: el de la máquina
    assert RF.bearing_slow_roll("1", "rk") == 350
    RF._CFG_SETUP_CACHE.clear(); RF._CFG_ANG_CACHE.clear()
