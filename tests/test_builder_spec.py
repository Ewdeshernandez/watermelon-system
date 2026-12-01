"""Constructor de tren → config de máquina (spec_to_channels + merge)."""

import json
from pathlib import Path

from core.remote_monitoring.builder_spec import (
    canonical_label,
    display_label,
    merge_builder_spec,
    spec_to_channels,
)
from core.remote_monitoring.modbus_binding import modbus_map_from_setup, setup_from_modbus_map

ROOT = Path(__file__).resolve().parents[1]

SPEC = {
    "machines": [{"type": "turb", "name": "Turbine", "bearings": 2, "bearing_type": "journal"},
                 {"type": "gen", "name": "Generator", "bearings": 2, "bearing_type": "journal"}],
    "keyphasors": 0, "aux": [],
    "sensors": [
        {"comp": "Turbine", "n": "KPH", "k": "kph", "ang": "1/rev"},
        {"comp": "Turbine", "n": "1XD", "k": "prox", "ang": "45°R"},
        {"comp": "Turbine", "n": "1YD", "k": "prox", "ang": "45°L"},
        {"comp": "Turbine", "n": "1HD", "k": "accel", "ang": "H carcasa"},
        {"comp": "Generator", "n": "3XD", "k": "prox", "ang": "45°R"},
        {"comp": "Generator", "n": "3YD", "k": "prox", "ang": "45°L"},
        {"comp": "Auxiliar", "n": "LB0011", "k": "accel", "ang": "aux"},
    ],
}


def test_labels():
    assert canonical_label("1XD") == "1X_D"
    assert canonical_label("2ZDa") == "2Z_Da"
    assert canonical_label("KPH") == "KPH"
    assert canonical_label("1A") == "1A"
    assert display_label("1Y_D") == "1YD"


def test_spec_to_channels_order_and_angles():
    chs = spec_to_channels(SPEC)
    assert [c.point_label for c in chs] == ["KPH", "1Y_D", "1X_D", "1H_D", "3Y_D", "3X_D", "LB0011"]
    assert [c.bnc_port for c in chs] == list(range(1, 8))
    x = next(c for c in chs if c.point_label == "1X_D")
    assert (x.angle_deg, x.side, x.sensor_type, x.plane, x.direction) == (45.0, "R", "proximity", 1, "X")
    assert next(c for c in chs if c.point_label == "1H_D").sensor_type == "accelerometer"


def test_merge_keeps_live_contract():
    raw = json.loads((ROOT / "data" / "modbus_maps" / "sgt300b.json").read_text(encoding="utf-8"))
    setup = setup_from_modbus_map(raw, name="SGT300B")
    new, rep = merge_builder_spec(setup, SPEC, add_new=True)
    assert "LB0011" in rep["added"] and "1X_D" in rep["matched"]
    # Lo que alimenta Live queda intacto: el mapa Modbus generado no cambia.
    assert modbus_map_from_setup(new) == raw
    # Nada se borra en silencio.
    assert len(new.channels) == len(setup.channels) + len(rep["added"])
    assert new.layout == SPEC


def test_modbus_machine_only_suggests_new_probes():
    raw = json.loads((ROOT / "data" / "modbus_maps" / "sgt300b.json").read_text(encoding="utf-8"))
    setup = setup_from_modbus_map(raw, name="SGT300B")
    spec = dict(SPEC, sensors=SPEC["sensors"] + [{"comp": "Caja", "n": "3XD", "k": "prox", "ang": "45°R"}])
    new, rep = merge_builder_spec(setup, spec)
    assert rep["added"] == []
    assert "3X_D" in rep["suggested"] and "LB0011" in rep["suggested"]
    assert len(new.channels) == len(setup.channels)
    _, rep2 = merge_builder_spec(setup, spec, add_new=True)
    assert "3X_D" in rep2["added"]


def test_typed_casing_labels():
    assert canonical_label("4YA") == "4Y_A"
    assert canonical_label("4XV") == "4X_V"
    assert display_label("4Y_V") == "4YV"


def test_rebuild_drops_leftovers_not_feeding_live():
    """Sobrantes de una sesión anterior (sin variable ni Modbus) no se arrastran:
    el tren dibujado manda y los BNC nuevos arrancan en 1."""
    from core.remote_monitoring.config import AcqSetup, MachineConfig
    old = spec_to_channels({"sensors": [{"n": "1XA", "k": "accel"}, {"n": "1YA", "k": "accel"},
                                        {"n": "KPH", "k": "kph"}]})
    for i, c in enumerate(old):
        c.bnc_port = 21 + i
    live = spec_to_channels({"sensors": [{"n": "9XD", "k": "prox", "ang": "45°R"}]})[0]
    live.variable, live.bnc_port = "9XD Bomba", 8
    setup = AcqSetup(machine=MachineConfig(name="Rotor Kit"), channels=old + [live])
    one = {"machines": [{"type": "rotor", "name": "Rotor", "bearings": 1}],
           "sensors": [{"n": "KPH", "k": "kph"}, {"n": "1YD", "k": "prox", "ang": "45°L"},
                       {"n": "1XD", "k": "prox", "ang": "45°R"}]}
    new, rep = merge_builder_spec(setup, one)
    assert sorted(rep["removed"]) == ["1X_A", "1Y_A"]
    assert rep["not_in_train"] == ["9X_D"]                 # alimenta Live → se queda
    labels = {c.point_label: c.bnc_port for c in new.channels}
    assert labels == {"KPH": 21, "9X_D": 8, "1Y_D": 1, "1X_D": 2}


def test_default_phase_reference_and_orbit_pair():
    chs = {c.point_label: c for c in spec_to_channels(SPEC)}
    assert chs["KPH"].keyphasor_ref == "" and chs["KPH"].pair_ref == ""
    assert chs["1X_D"].keyphasor_ref == "KPH" and chs["1X_D"].pair_ref == "1Y_D"
    assert chs["1Y_D"].pair_ref == "1X_D" and chs["3Y_D"].pair_ref == "3X_D"
    assert chs["1H_D"].keyphasor_ref == "KPH" and chs["1H_D"].pair_ref == ""


CASE_HW = [{"slot": s, "kind": "vb"} for s in range(1, 6)] + [{"slot": 6, "kind": "px"}]


def test_bncs_follow_detected_hardware():
    """Maleta: WM-VB (9234) en ranuras 1-5, WM-PX (9229) en la 6 → KPH/1Y/1X = 21/22/23."""
    from core.remote_monitoring.builder_spec import fit_bncs_to_hardware
    from core.remote_monitoring.config import AcqSetup, MachineConfig
    one = {"sensors": [{"n": "KPH", "k": "kph"}, {"n": "1YD", "k": "prox", "ang": "45°L"},
                       {"n": "1XD", "k": "prox", "ang": "45°R"}, {"n": "1HA", "k": "accel"}]}
    setup = AcqSetup(machine=MachineConfig(name="RK"), channels=spec_to_channels(one))
    new, moved = fit_bncs_to_hardware(setup, CASE_HW)
    bnc = {c.point_label: c.bnc_port for c in new.channels}
    assert bnc["KPH"] == 21 and bnc["1Y_D"] == 22 and bnc["1X_D"] == 23
    assert 1 <= bnc["1H_A"] <= 20
    # ya bien ubicadas → no se mueven
    again, moved2 = fit_bncs_to_hardware(new, CASE_HW)
    assert moved2 == [] and {c.point_label: c.bnc_port for c in again.channels} == bnc
    # sin hardware detectado (web) → no cambia nada
    assert fit_bncs_to_hardware(setup, None)[1] == []


def test_handle_build_reports_bnc_moves():
    from core.remote_monitoring import config_bridge as cb
    spec = {"machines": [{"type": "rotor", "name": "Rotor Kit", "bearings": 1}],
            "sensors": [{"n": "KPH", "k": "kph"}, {"n": "1YD", "k": "prox", "ang": "45°L"},
                        {"n": "1XD", "k": "prox", "ang": "45°R"}]}
    out = cb.handle_build(cb.normalize(cb.blank_setup("RK")), spec, hw=CASE_HW)
    assert [c["bnc_port"] for c in out["setup"]["channels"]] == [21, 22, 23]
    assert ["KPH", 1, 21] in out["report"]["bnc"]
