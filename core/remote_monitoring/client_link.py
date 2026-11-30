"""
core/remote_monitoring/client_link.py
=====================================

Máquina ↔ cliente. En Machines (campo y web) el cliente se ELIGE de la lista
de clientes creados en Administración → Clientes; no se escribe a mano. Al
publicar, la máquina queda asignada sola a ese cliente (su tag entra en
`asset_tags`) y se crea/actualiza su activo de Live.

Regla: el cliente se crea PRIMERO en la web (personas, correos, facturación).
La maleta solo elige; si el cliente no existe, no se inventa uno.

Funciones puras (testeables) + I/O con un cliente Supabase explícito, para
que la maleta (credenciales embebidas, sin Streamlit) y la web usen lo mismo.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

REG_KEY = "clients_registry"
SETTINGS = "wm_billing_settings"


# ---------------------------------------------------------------- puras

def _is_demo(c: Dict[str, Any]) -> bool:
    tags = [str(t).upper() for t in (c.get("asset_tags") or [])]
    return "demo" in str(c.get("id", "")).lower() or any(t.startswith("TG-DEMO") for t in tags)


def choices(registry: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Clientes reales para el selector: [{id, name}] ordenados por nombre."""
    out = []
    for c in (registry or {}).get("clients") or []:
        if not isinstance(c, dict) or not str(c.get("id", "")).strip() or _is_demo(c):
            continue
        out.append({"id": str(c["id"]).strip(),
                    "name": str(c.get("display_name") or c["id"]).strip()})
    return sorted(out, key=lambda x: x["name"].lower())


def resolve(opts: List[Dict[str, str]], client_id: str = "", name: str = "") -> str:
    """id del cliente elegido: por id, o por nombre (máquinas anteriores al
    selector guardaban solo el texto). '' si no corresponde a ninguno."""
    ids = {o["id"] for o in opts or []}
    if client_id and client_id in ids:
        return client_id
    n = (name or "").strip().lower()
    if not n:
        return ""
    for o in opts or []:
        if o["name"].strip().lower() == n or o["id"].lower() == n:
            return o["id"]
    return ""


def assign(registry: Dict[str, Any], client_id: str, tag: str) -> Tuple[Dict[str, Any], bool]:
    """Pone `tag` en los asset_tags de `client_id` y lo quita de cualquier otro
    cliente (una máquina pertenece a un solo cliente). No muta la entrada."""
    reg = json.loads(json.dumps(registry or {}))
    t = (tag or "").strip().upper()
    if not t or not client_id:
        return reg, False
    clients = reg.get("clients") or []
    if not any(c.get("id") == client_id for c in clients):
        return reg, False
    changed = False
    for c in clients:
        tags = [str(x) for x in (c.get("asset_tags") or [])]
        has = any(x.strip().upper() == t for x in tags)
        if c.get("id") == client_id and not has:
            c["asset_tags"] = tags + [t]
            changed = True
        elif c.get("id") != client_id and has:
            c["asset_tags"] = [x for x in tags if x.strip().upper() != t]
            changed = True
    return reg, changed


# ---------------------------------------------------------------- I/O

def _sb(client: Any = None) -> Any:
    if client is not None:
        return client
    from core.remote_monitoring.config import _rm_client
    return _rm_client()


def read_registry(client: Any = None) -> Optional[Dict[str, Any]]:
    c = _sb(client)
    if c is None:
        return None
    try:
        r = c.table(SETTINGS).select("value").eq("key", REG_KEY).limit(1).execute()
        rows = getattr(r, "data", None) or []
        v = rows[0]["value"] if rows else None
        return v if isinstance(v, dict) and isinstance(v.get("clients"), list) else None
    except Exception:  # noqa: BLE001
        return None


def _cache_path():
    from core.remote_monitoring.config import _setups_dir
    return _setups_dir().parent / "clients_cache.json"


def fetch_choices(client: Any = None) -> List[Dict[str, str]]:
    """Lista de clientes de la nube; sin conexión, la última que se vio en este
    equipo (la maleta trabaja sin internet)."""
    reg = read_registry(client)
    if reg is not None:
        opts = choices(reg)
        try:
            p = _cache_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(opts, ensure_ascii=False), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        return opts
    try:
        p = _cache_path()
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    except Exception:  # noqa: BLE001
        return []


def _sync_live(setup: Any, client: Any) -> Dict[str, Any]:
    """Crea/actualiza el activo de Live con ESTE cliente Supabase (la maleta no
    tiene st.secrets, así que el repositorio por defecto sería el local)."""
    from core import instance_repository as ir
    from core.remote_monitoring.instance_sync import sync_instance
    repo = ir.SupabaseRepository.__new__(ir.SupabaseRepository)
    repo._client, repo._bucket, repo._table = client, "instance-documents", "instances"
    prev = ir._REPOSITORY_CACHE
    ir._REPOSITORY_CACHE = repo
    try:
        return sync_instance(setup)
    finally:
        ir._REPOSITORY_CACHE = prev


def link_machine(setup: Any, client: Any = None, sync_live: bool = True) -> Dict[str, Any]:
    """Tras publicar: asigna la máquina a su cliente y (opcional) crea su Live.
    Devuelve {ok, client, assigned, live, reason}. Nunca lanza."""
    c = _sb(client)
    if c is None:
        return {"ok": False, "reason": "offline"}
    m = setup.machine
    out: Dict[str, Any] = {"ok": True, "client": "", "assigned": False, "live": None}
    if sync_live:
        try:
            out["live"] = _sync_live(setup, c)
        except Exception as e:  # noqa: BLE001
            out["live"] = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
    reg = read_registry(c)
    if reg is None:
        return {**out, "ok": False, "reason": "client list not available"}
    opts = choices(reg)
    cid = resolve(opts, getattr(m, "client_id", ""), m.client)
    if not cid:
        return {**out, "ok": False, "reason": "client not created"}
    out["client"] = next(o["name"] for o in opts if o["id"] == cid)
    if not (m.tag or "").strip():
        return {**out, "ok": False, "reason": "machine has no tag"}
    new, changed = assign(reg, cid, m.tag)
    if changed:
        meta = dict(new.get("_meta") or {})
        meta["last_updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        new["_meta"] = meta
        try:
            c.table(SETTINGS).upsert({"key": REG_KEY, "value": new,
                                      "updated_at": datetime.now(timezone.utc).isoformat()},
                                     on_conflict="key").execute()
        except Exception as e:  # noqa: BLE001
            return {**out, "ok": False, "reason": f"{type(e).__name__}: {e}"}
    out["assigned"] = True
    return out


def link_message(r: Dict[str, Any]) -> str:
    """Texto corto para el toast tras publicar."""
    parts = []
    if r.get("client"):
        parts.append(f"assigned to {r['client']}" if r.get("assigned") else f"client {r['client']}")
    elif r.get("reason") == "client not created":
        parts.append("no client assigned — create the client in Administración → Clientes, then publish again")
    live = r.get("live") or {}
    if live.get("ok") and live.get("created"):
        parts.append("Live asset created")
    elif live and not live.get("ok") and live.get("reason"):
        parts.append(f"Live asset not updated: {live['reason']}")
    if r.get("reason") and r.get("reason") not in ("client not created", "offline") and not r.get("client"):
        parts.append(f"client not assigned: {r['reason']}")
    return (" · " + " · ".join(parts)) if parts else ""
