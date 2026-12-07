"""Smoke test of the public API (watermelon-api on Render).

Runs the real ASGI app (all middleware) in-process and checks the endpoints the
site collectors and the web depend on. No network, no secrets, no writes.

    python tools/api_smoke.py              # smoke only
    python tools/api_smoke.py --check-lock # also: every installed package is pinned

Born from the 2026-12-04 outage: an unpinned fastapi upgrade made EVERY request
return 500 on Render (even /docs) and live data stopped arriving for 7 h.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LOCK = ROOT / "requirements-api-lock.txt"

# Tooling that lives in any venv and is not part of the API runtime.
_TOOLING = {"pip", "setuptools", "wheel"}


def _norm(name: str) -> str:
    return name.strip().lower().replace("_", "-").replace(".", "-")


def check_lock() -> list[str]:
    from importlib.metadata import distributions

    pinned = {}
    for line in LOCK.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            name, ver = line.split("==", 1)
            pinned[_norm(name)] = ver.strip()
    errors = []
    for dist in distributions():
        name = _norm(dist.metadata["Name"] or "")
        if not name or name in _TOOLING:
            continue
        if name not in pinned:
            errors.append(f"{name}=={dist.version} installed but NOT pinned in {LOCK.name}")
        elif pinned[name] != dist.version:
            errors.append(f"{name}: installed {dist.version} != lock {pinned[name]}")
    return errors


def smoke() -> list[str]:
    os.environ.setdefault("WATERMELON_API_KEYS", "smoke-test-key")
    from fastapi.testclient import TestClient

    from api.app import app

    client = TestClient(app, raise_server_exceptions=False)
    checks = [
        ("GET", "/v1/health", None, 200),
        ("GET", "/docs", None, 200),
        ("GET", "/openapi.json", None, 200),
        ("GET", "/v1/public/plans", None, 200),
        # Collector ingest without a key must be rejected cleanly, never 500.
        ("POST", "/v1/ingest/live", {}, 401),
    ]
    errors = []
    for method, path, body, want in checks:
        resp = client.request(method, path, json=body)
        status = "ok " if resp.status_code == want else "ERR"
        print(f"  {status} {method:4} {path:22} -> {resp.status_code} (want {want})")
        if resp.status_code != want:
            errors.append(f"{method} {path}: {resp.status_code} != {want}: {resp.text[:300]}")
    health = client.get("/v1/health").json() if not errors else {}
    if health and health.get("status") != "ok":
        errors.append(f"/v1/health status={health.get('status')!r}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-lock", action="store_true")
    args = ap.parse_args()

    errors: list[str] = []
    if args.check_lock:
        lock_errors = check_lock()
        print(f"lock: {'ok' if not lock_errors else f'{len(lock_errors)} problem(s)'}")
        errors += lock_errors
    print("smoke:")
    errors += smoke()
    for e in errors:
        print("FAIL:", e)
    print("API smoke PASSED" if not errors else "API smoke FAILED")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
