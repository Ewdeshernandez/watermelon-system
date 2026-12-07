"""Spool (local disk buffer) of the System1 robot uploader.

No network, no real Supabase: a fake storage client records uploads and can be
told to fail (internet down)."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

AGENT_DIR = Path(__file__).resolve().parents[1] / "tools" / "system1_agent"
sys.path.insert(0, str(AGENT_DIR))
import s1_agent  # noqa: E402


class FakeStorage:
    def __init__(self):
        self.down = False
        self.fail_keys: set[str] = set()
        self.uploaded: list[str] = []
        self.blobs: dict[str, bytes] = {}

    # supabase-py shape: client.storage.from_(bucket).upload(key, data, file_options=...)
    @property
    def storage(self):
        return self

    def from_(self, bucket):
        assert bucket == s1_agent.BUCKET
        return self

    def upload(self, key, data, file_options=None):
        if self.down or key in self.fail_keys:
            raise TimeoutError("timed out")
        self.uploaded.append(key)
        self.blobs[key] = data


class ListReader:
    caps: list = []

    def __init__(self, cfg):
        pass

    def fetch_new(self):
        return list(ListReader.caps)


def _cap(point: str, when: datetime) -> s1_agent.RawCapture:
    t = np.arange(64) / 1000.0
    return s1_agent.RawCapture(
        "turbina_sgt300_b", point, when, t,
        {"X": np.sin(t), "Y": np.cos(t), "KPH": np.zeros(64)}, {"rpm": 14000})


@pytest.fixture()
def agent(tmp_path, monkeypatch):
    monkeypatch.setattr(s1_agent, "STATE_DB", tmp_path / "state.db")
    monkeypatch.setattr(s1_agent, "SPOOL_DIR", tmp_path / "spool")
    monkeypatch.setattr(s1_agent, "System1CsvFolderReader", ListReader)
    fake = FakeStorage()
    monkeypatch.setattr(s1_agent, "_supabase", lambda cfg: fake)
    ListReader.caps = []
    return fake


T0 = datetime(2026, 12, 7, 10, 0, 0, tzinfo=timezone.utc)


def test_network_down_keeps_every_hour_and_drains_oldest_first(agent):
    agent.down = True
    for h in range(3):  # 3 hourly exports while internet is down
        ListReader.caps = [_cap("BRG1", T0 + timedelta(hours=h)),
                           _cap("BRG2", T0 + timedelta(hours=h))]
        st = s1_agent.run_once({}, source="csv")
        assert st["spooled"] == 2 and st["uploaded"] == 0
    assert st["pending"] == 6
    assert agent.uploaded == []

    agent.down = False
    ListReader.caps = [_cap("BRG1", T0 + timedelta(hours=2))]  # same set: dedup
    st = s1_agent.run_once({}, source="csv")
    assert st["spooled"] == 0
    assert st["uploaded"] == 6 and st["pending"] == 0
    hours = [k.split("/")[2][:6] for k in agent.uploaded]
    assert hours == sorted(hours)  # oldest first
    assert agent.uploaded[0] == "turbina_sgt300_b/20261207/100000__BRG1.csv"
    assert not list((s1_agent.SPOOL_DIR).rglob("*.csv"))


def test_uploaded_bytes_are_the_capture_csv(agent):
    cap = _cap("BRG1", T0)
    ListReader.caps = [cap]
    s1_agent.run_once({}, source="csv")
    key = s1_agent.remote_key(cap)
    body = agent.blobs[key].decode()
    assert body.startswith(f"# {s1_agent.CAPTURE_VERSION}")
    assert "# point=BRG1" in body and "\nt_s,X,Y,KPH\n" in body


def test_drain_stops_after_consecutive_failures(agent):
    agent.down = True
    ListReader.caps = [_cap(f"BRG{i}", T0) for i in range(1, 6)]
    st = s1_agent.run_once({}, source="csv")
    assert st["failed"] == s1_agent.SPOOL_STOP_AFTER  # did not hammer all 5
    assert st["pending"] == 5


def test_poison_file_is_quarantined_and_does_not_block(agent):
    bad = _cap("BRG1", T0)
    good = _cap("BRG2", T0 + timedelta(minutes=1))
    agent.fail_keys.add(s1_agent.remote_key(bad))
    ListReader.caps = [bad, good]
    cfg = {"spool": {"max_attempts": 2, "stop_after": 5}}
    st = s1_agent.run_once(cfg, source="csv")
    assert st["uploaded"] == 1 and st["pending"] == 1
    ListReader.caps = []
    st = s1_agent.run_once(cfg, source="csv")
    assert st["quarantined"] == 1 and st["pending"] == 0
    assert (s1_agent.SPOOL_DIR / "_failed" / s1_agent.remote_key(bad)).exists()


def test_spool_cap_drops_oldest(agent, monkeypatch):
    agent.down = True
    ListReader.caps = [_cap("BRG1", T0 + timedelta(hours=h)) for h in range(4)]
    size = len(ListReader.caps[0].to_csv().encode())
    cfg = {"spool": {"max_mb": (2.5 * size) / (1024 * 1024)}}
    st = s1_agent.run_once(cfg, source="csv")
    assert st["dropped"] == 2 and st["pending"] == 2
    left = sorted(p.name for p in s1_agent.SPOOL_DIR.rglob("*.csv"))
    assert left == ["120000__BRG1.csv", "130000__BRG1.csv"]  # newest kept


def test_dry_run_touches_neither_spool_nor_network(agent):
    ListReader.caps = [_cap("BRG1", T0)]
    st = s1_agent.run_once({}, source="csv", dry=True)
    assert st["uploaded"] == 1
    assert agent.uploaded == [] and not s1_agent.SPOOL_DIR.exists()
