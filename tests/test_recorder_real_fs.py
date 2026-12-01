import json
import os

import numpy as np

from core.remote_monitoring import recorder as R


def _rec(tmp_path, monkeypatch, fs_source=None, fs=12800.0):
    monkeypatch.setattr(R, "_persist_root", lambda: str(tmp_path))
    return R.TransientRecorder("inst", fs, [{"name": "KPH"}, {"name": "1Y_D"}],
                               rec_id="r1", fs_source=fs_source)


def test_recorder_takes_real_hardware_fs(tmp_path, monkeypatch):
    # el DAQ arranca en otro hilo: al crear el grabador aún dice 12800, luego el 9229 da 16667
    real = {"fs": 12800.0}
    rec = _rec(tmp_path, monkeypatch, fs_source=lambda: real["fs"])
    real["fs"] = 50000.0 / 3
    rec.append(np.zeros((2, 1667), np.float32))
    rec.stop()
    m = json.load(open(os.path.join(rec.dir, "manifest.json")))
    assert abs(m["fs"] - 50000 / 3) < 1e-6 and m["sample_rate_hz"] == m["fs"] and m["fs_real"]
    assert abs(m["duration_s"] - 1667 / (50000 / 3)) < 1e-9


def test_fix_manifest_fs_from_block_timing(tmp_path, monkeypatch):
    rec = _rec(tmp_path, monkeypatch)                 # grabación vieja: sin fs_source
    rec.stop()
    d = rec.dir
    with open(os.path.join(d, "index.jsonl"), "w") as f:   # 10 bloques/s de 1667 → 16670 Hz reales
        for i in range(300):
            f.write(json.dumps({"seq": i, "off": i * 1667, "n": 1667, "ts": 1000.0 + i * 0.1}) + "\n")
    m = json.load(open(os.path.join(d, "manifest.json")))
    m.pop("fs_real", None); m["samples"] = 300 * 1667
    json.dump(m, open(os.path.join(d, "manifest.json"), "w"))
    assert abs(R.fix_manifest_fs(d) - 50000 / 3) < 1e-6
    m = json.load(open(os.path.join(d, "manifest.json")))
    assert m["fs_requested"] == 12800.0 and abs(m["fs"] - 50000 / 3) < 1e-6
    assert R.fix_manifest_fs(d) is None               # idempotente


def test_fix_manifest_fs_leaves_correct_runs(tmp_path, monkeypatch):
    rec = _rec(tmp_path, monkeypatch, fs=5120.0)
    rec.stop()
    d = rec.dir
    with open(os.path.join(d, "index.jsonl"), "w") as f:
        for i in range(300):
            f.write(json.dumps({"seq": i, "off": i * 512, "n": 512, "ts": 1000.0 + i * 0.1}) + "\n")
    m = json.load(open(os.path.join(d, "manifest.json"))); m.pop("fs_real", None)
    json.dump(m, open(os.path.join(d, "manifest.json"), "w"))
    assert R.fix_manifest_fs(d) is None


def test_recordings_use_live_instance_id():
    from core.remote_monitoring.sim_machine import SimMachine, inst_slug, live_instance_id
    assert inst_slug("Rotor Kit Siga Group") == "rotor_kit_siga_group"
    assert inst_slug("Compresor Ñandú #2") == "compresor_nandu_2"
    assert live_instance_id(SimMachine(name="Rotor Kit Siga Group")) == "rotor_kit_siga_group"
    assert live_instance_id(SimMachine(name="X", instance_id="sgt300b")) == "sgt300b"
