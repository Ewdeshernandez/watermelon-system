"""Maleta: 'Apply & measure' / máquina guardada → hardware REAL, nunca simulado."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.modal.acq_backend import ChannelConfig
from core.remote_monitoring.ni_stream_source import phys_channel_for

ROOT = Path(__file__).resolve().parents[1]


def test_phys_channel_resolves_real_chassis_name():
    ch = ChannelConfig(name="1Y", coupling="DC", sensitivity_mv_per_eu=200.0, bnc_port=6)                   # slot 2, ai1
    assert phys_channel_for("cDAQ1", ch, []) == "cDAQ1Mod2/ai1"
    assert phys_channel_for("cDAQ1", ch, ["cDAQ1", "cDAQ1Mod1", "cDAQ1Mod2"]) == "cDAQ1Mod2/ai1"
    names = ["cDAQ9185-1F2A3B", "cDAQ9185-1F2A3BMod1", "cDAQ9185-1F2A3BMod2"]
    assert phys_channel_for("cDAQ1", ch, names) == "cDAQ9185-1F2A3BMod2/ai1"
    # ambiguo (2 chasis con Mod2) → nombre por defecto, el driver avisa
    assert phys_channel_for("cDAQ1", ch, ["A", "AMod2", "B", "BMod2"]) == "cDAQ1Mod2/ai1"


@pytest.fixture(scope="module")
def field():
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    sys.path.insert(0, str(ROOT / "native"))
    spec = importlib.util.spec_from_file_location("wm_field_t", ROOT / "native" / "watermelon_field.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _machine_file(tmp_path):
    from core.remote_monitoring.sim_machine import SensorSpec, SimMachine
    m = SimMachine(name="Rotor_Kit", fs=5120.0, sensors=[
        SensorSpec("KPH", "keyphasor", 1, 1.0),
        SensorSpec("1Y", "prox", 2, 200.0, 45.0, side="L", gap=-9.5),
        SensorSpec("1X", "prox", 3, 200.0, 45.0, side="R", gap=-9.5),
        SensorSpec("3V", "accel", 9, 100.0)])
    p = tmp_path / "m.json"
    m.save(str(p))
    return str(p)


def test_machine_file_uses_real_hardware(field, tmp_path):
    args = SimpleNamespace(machine_file=_machine_file(tmp_path), sim=False, scenario="",
                           defect="", chassis="cDAQ1", fs=0, machine="")
    agent = field.build_agent(args)
    assert type(agent.source).__name__ == "NIStreamSource"
    chans = {c.name: c for c in agent.source.config.channels}
    assert chans["1Y"].voltage_range >= 16 and chans["KPH"].voltage_range >= 16
    assert chans["3V"].voltage_range == 5.0
    assert agent.source.config.chassis_name == "cDAQ1" and agent.instance_id == "rotor_kit"   # id de Live (slug), no el nombre


def test_machine_file_sim_only_when_launched_in_test_mode(field, tmp_path):
    args = SimpleNamespace(machine_file=_machine_file(tmp_path), sim=True, scenario="",
                           defect="", chassis="cDAQ1", fs=0, machine="")
    assert type(field.build_agent(args).source).__name__ == "SimulatedStreamSource"


def test_module_fit_error_points_prox_to_the_9229():
    from core.modal.acq_backend import ChannelConfig
    from core.remote_monitoring.ni_stream_source import module_fit_error

    def ch(bnc, name, vr):
        c = ChannelConfig(bnc_port=bnc, name=name, coupling="DC", sensitivity_mv_per_eu=200.0)
        c.voltage_range = vr
        return c
    info = {"cDAQ1Mod1": {"type": "NI 9234", "vmax": 5.0},
            "cDAQ1Mod2": {"type": "NI 9229", "vmax": 60.0}}
    msg = module_fit_error([ch(1, "KPH", 16), ch(2, "1Y_D", 16)], info, "cDAQ1")
    assert "1YD (BNC 2)" in msg and "NI 9234" in msg and "BNC 5–8 (NI 9229)" in msg
    assert module_fit_error([ch(5, "1Y_D", 16)], info, "cDAQ1") is None
    assert module_fit_error([ch(1, "1Y_D", 16)], {}, "cDAQ1") is None
