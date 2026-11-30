"""Versionado de la config de máquina: lógica pura."""

import json
from pathlib import Path

from core.remote_monitoring.config import setup_to_dict
from core.remote_monitoring.modbus_binding import setup_from_modbus_map
from core.remote_monitoring.setup_versions import (
    diff_is_empty,
    diff_specs,
    next_version,
    publish_conflict,
    published_row,
)

ROOT = Path(__file__).resolve().parents[1]


def _spec():
    raw = json.loads((ROOT / "data" / "modbus_maps" / "sgt300b.json").read_text(encoding="utf-8"))
    return setup_to_dict(setup_from_modbus_map(raw, name="SGT300B"))


def test_next_version_and_published():
    rows = [{"version": 1, "status": "superseded"}, {"version": 2, "status": "published"},
            {"version": 3, "status": "draft"}]
    assert next_version(rows) == 4
    assert next_version([]) == 1
    assert published_row(rows)["version"] == 2


def test_publish_requires_base_equal_current():
    rows = [{"version": 2, "status": "published"}]
    ok = {"version": 3, "status": "draft", "base_version": 2}
    stale = {"version": 4, "status": "draft", "base_version": 1}
    assert publish_conflict(rows, ok) is None
    assert "publicada es v2" in publish_conflict(rows, stale)
    assert publish_conflict(rows, {"version": 2, "status": "published"})
    # Primera publicación: sin publicada previa → libre.
    assert publish_conflict([], {"version": 1, "status": "draft", "base_version": None}) is None


def test_diff_detects_sensor_changes():
    a = _spec()
    b = json.loads(json.dumps(a))
    assert diff_is_empty(diff_specs(a, b))
    ch = next(c for c in b["channels"] if c["point_label"] == "1X_D")
    ch["angle_deg"] = 60.0
    b["channels"].append(dict(ch, point_label="LB0011"))
    b["channels"] = [c for c in b["channels"] if c["point_label"] != "2Y_D"] if any(
        c["point_label"] == "2Y_D" for c in b["channels"]) else b["channels"]
    b["source"] = "ni"
    d = diff_specs(a, b)
    assert d["added"] == ["LB0011"]
    assert any(s.startswith("1X_D:") and "angle_deg" in s for s in d["changed"])
    assert "source 'modbus'→'ni'" in d["source"]


# ---------------------------------------------------------------------
# Campo → nube: sin sobrescritura silenciosa
# ---------------------------------------------------------------------
from core.remote_monitoring import setup_versions as SV  # noqa: E402
from core.remote_monitoring.config import setup_from_dict  # noqa: E402
from core.remote_monitoring.config_bridge import versions_view  # noqa: E402

_ROWS = [{"version": 7, "status": "draft", "base_version": 6},
         {"version": 6, "status": "published"}, {"version": 5, "status": "superseded"}]


def test_plan_field_upload_cases():
    assert SV.plan_field_upload([], None, "spot")["kind"] == "first"
    p = SV.plan_field_upload(_ROWS, 6, "spot")
    assert p["kind"] == "publish" and p["publish"] and p["base"] == 6
    assert SV.plan_field_upload(_ROWS, 6, "online")["kind"] == "online_draft"
    stale = SV.plan_field_upload(_ROWS, 4, "spot")
    assert stale["kind"] == "stale" and not stale["publish"] and stale["base"] == 4
    clash = SV.plan_field_upload(_ROWS, None, "spot")
    assert clash["kind"] == "name_clash" and not clash["publish"]
    # base 0 nunca pasa el chequeo de publicación
    assert SV.publish_conflict(_ROWS + [{"version": 8, "status": "draft", "base_version": 0}],
                               {"version": 8, "status": "draft", "base_version": 0})
    assert "v6" in SV.upload_message(stale, 8) and "v4" in SV.upload_message(stale, 8)


def test_versions_view_marks_stale_drafts():
    v = {r["v"]: r for r in versions_view(_ROWS + [{"version": 8, "status": "draft", "base_version": 6}])}
    assert v[7]["stale"] is False and v[8]["stale"] is False
    v = {r["v"]: r for r in versions_view([{"version": 9, "status": "draft", "base_version": 4}] + _ROWS)}
    assert v[9]["stale"] is True and v[6]["stale"] is False


class _Q:
    def __init__(self, db, name):
        self.db, self.name, self.f, self.op, self.payload = db, name, [], "select", None

    def select(self, *_a, **_k):
        return self

    def eq(self, k, v):
        self.f.append((k, v)); return self

    def order(self, k, desc=False):
        self.okey, self.odesc = k, desc; return self

    def limit(self, _n):
        return self

    def single(self):
        return self

    def insert(self, row):
        self.op, self.payload = "insert", row; return self

    def update(self, row):
        self.op, self.payload = "update", row; return self

    def upsert(self, row):
        self.op, self.payload = "upsert", row; return self

    def execute(self):
        rows = self.db.setdefault(self.name, [])
        match = [r for r in rows if all(r.get(k) == v for k, v in self.f)]
        if self.op == "insert":
            rows.append(dict(self.payload, id=len(rows) + 1))
        elif self.op == "update":
            for r in match:
                r.update(self.payload)
        elif self.op == "upsert":
            rows[:] = [r for r in rows if r.get("id") != self.payload["id"]] + [dict(self.payload)]
        out = sorted(match, key=lambda r: r.get(getattr(self, "okey", "id")) or 0,
                     reverse=getattr(self, "odesc", False))
        return type("R", (), {"data": out})()


class _Client:
    def __init__(self):
        self.db = {}

    def table(self, name):
        return _Q(self.db, name)


def test_field_upload_publishes_only_from_current_version():
    c = _Client()
    setup = setup_from_dict(_spec())
    setup.mode = "spot"
    r = SV.field_upload(setup, "sgt300b", None, author="t", client=c)       # 1ª vez → publica v1
    assert r["ok"] and r["published"] == 1
    r = SV.field_upload(setup, "sgt300b", 1, author="t", client=c)          # parte de v1 → publica v2
    assert r["published"] == 2
    r = SV.field_upload(setup, "sgt300b", 1, author="t", client=c)          # versión vieja → borrador
    assert r["ok"] and r["published"] is None and "v2" in r["text"]
    st = {x["version"]: x["status"] for x in c.db["rm_setup_versions"]}
    assert st == {1: "superseded", 2: "published", 3: "draft"}
    r = SV.field_upload(setup, "sgt300b", None, author="t", client=c)       # mismo nombre, no cargada
    assert r["published"] is None and "already exists" in r["text"]


def test_pending_queue_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_PERSIST_DIR", str(tmp_path))
    setup = setup_from_dict(_spec())
    assert SV.read_pending() is None
    SV.queue_pending(setup, "sgt300b", 6)
    p = SV.read_pending()
    assert p["sid"] == "sgt300b" and p["base"] == 6 and setup_from_dict(p["setup"]).channels
    SV.clear_pending()
    assert SV.read_pending() is None
