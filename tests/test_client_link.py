from core.remote_monitoring import client_link as CL
from core.remote_monitoring.config import AcqSetup, MachineConfig

REG = {"_meta": {"version": "1.0.0"}, "admins": [], "specialists": [], "clients": [
    {"id": "parex_sgt300", "display_name": "Parex", "asset_tags": ["SGT300A", "SGT300B"]},
    {"id": "cliente_demo", "display_name": "Cliente Demo", "asset_tags": ["TG-DEMO-01"]},
    {"id": "siga_group_sas", "display_name": "Siga Group SAS", "asset_tags": []},
]}


def test_choices_hide_demo_and_sort():
    assert CL.choices(REG) == [{"id": "parex_sgt300", "name": "Parex"},
                               {"id": "siga_group_sas", "name": "Siga Group SAS"}]
    assert CL.choices(None) == []


def test_resolve_by_id_or_old_free_text():
    opts = CL.choices(REG)
    assert CL.resolve(opts, "siga_group_sas") == "siga_group_sas"
    assert CL.resolve(opts, "", "  siga group sas ") == "siga_group_sas"
    assert CL.resolve(opts, "", "Cliente nuevo") == ""
    assert CL.resolve(opts, "ghost", "") == ""


def test_assign_moves_tag_to_one_client_only():
    reg, ch = CL.assign(REG, "siga_group_sas", "rk-siga-01")
    assert ch and reg["clients"][2]["asset_tags"] == ["RK-SIGA-01"]
    assert REG["clients"][2]["asset_tags"] == []            # no muta la entrada
    reg2, ch2 = CL.assign(reg, "siga_group_sas", "RK-SIGA-01")
    assert not ch2                                          # ya estaba
    moved, ch3 = CL.assign(REG, "siga_group_sas", "SGT300B")
    assert ch3 and moved["clients"][0]["asset_tags"] == ["SGT300A"]
    assert CL.assign(REG, "no_existe", "X")[1] is False


class _Q:
    def __init__(self, db, name):
        self.db, self.name, self.f, self.payload = db, name, [], None

    def select(self, *_a, **_k): return self
    def eq(self, k, v): self.f.append((k, v)); return self
    def limit(self, _n): return self

    def upsert(self, row, **_k):
        self.payload = row; return self

    def execute(self):
        rows = self.db.setdefault(self.name, [])
        if self.payload is not None:
            rows[:] = [r for r in rows if r.get("key") != self.payload["key"]] + [dict(self.payload)]
            return type("R", (), {"data": [self.payload]})()
        return type("R", (), {"data": [r for r in rows if all(r.get(k) == v for k, v in self.f)]})()


class _Client:
    def __init__(self, reg):
        self.db = {CL.SETTINGS: [{"key": CL.REG_KEY, "value": reg}]}

    def table(self, name): return _Q(self.db, name)


def _setup(**m):
    return AcqSetup(machine=MachineConfig(name="Rotor Kit", tag="RK-SIGA-01", **m), channels=[])


def test_link_machine_assigns_and_reports():
    c = _Client(REG)
    r = CL.link_machine(_setup(client="Siga Group SAS", client_id="siga_group_sas"), c, sync_live=False)
    assert r["ok"] and r["assigned"] and r["client"] == "Siga Group SAS"
    saved = c.db[CL.SETTINGS][0]["value"]
    assert saved["clients"][2]["asset_tags"] == ["RK-SIGA-01"]
    assert "assigned to Siga Group SAS" in CL.link_message(r)


def test_link_machine_client_not_created_changes_nothing():
    c = _Client(REG)
    r = CL.link_machine(_setup(client="Otra Empresa"), c, sync_live=False)
    assert not r["ok"] and r["reason"] == "client not created"
    assert c.db[CL.SETTINGS][0]["value"] == REG
    assert "create the client" in CL.link_message(r)


def test_link_machine_offline():
    class _Off:
        def table(self, _n): raise ConnectionError("no net")
    r = CL.link_machine(_setup(client_id="siga_group_sas"), _Off(), sync_live=False)
    assert not r["ok"]
