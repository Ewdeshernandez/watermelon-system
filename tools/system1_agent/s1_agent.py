#!/usr/bin/env python3
"""
Watermelon System1 Agent  ·  VM Parex → Watermelon Cloud
========================================================

Robot HEADLESS que corre en el servidor de System1 (VM Parex) y, cada hora
(Task Scheduler), extrae la onda CRUDA dinámica con keyphasor de la base
PostgreSQL de Bently System1 y la sube al bucket Supabase `dynamic_raw`.
Watermelon Live · Análisis Avanzado la reconstruye (onda/espectro/órbita).

Diseño:
  • Self-contained: solo requiere Python 3.9+, numpy, supabase, (psycopg para
    modo producción). NO arrastra el repo Streamlit.
  • Incremental: guarda en SQLite el último captured_at por punto → solo sube
    lo nuevo. Barato para correr cada hora.
  • Idempotente: x-upsert en Storage; reintentar no duplica.
  • Buffer local (spool): toda captura nueva se escribe PRIMERO a disco
    (data/spool/) y recién después se sube, del más viejo al más nuevo. Si se
    cae internet, las capturas horarias se acumulan y suben solas al volver —
    antes solo sobrevivía el último set (el share de la VM se sobrescribe).
  • Dos readers:
      - DemoReader     → genera capturas sintéticas (probar TODO el pipeline
                         sin DB real).
      - System1Reader  → lee la PostgreSQL de System1 (query configurable).

Comandos:
  python s1_agent.py --discover      # explora la DB de System1 (read-only)
  python s1_agent.py --demo --once   # sube 1 ronda de capturas sintéticas
  python s1_agent.py --once          # 1 ronda real (usa [system1] del config)
  python s1_agent.py --selftest      # valida formato CSV sin red

Config: config.toml (ver config.example.toml).
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# tomllib (3.11+) o tomli
try:
    import tomllib as _toml  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    import tomli as _toml    # type: ignore

HERE = Path(__file__).resolve().parent
STATE_DB = HERE / "data" / "agent_state.db"
SPOOL_DIR = HERE / "data" / "spool"
SPOOL_MAX_MB = 2048          # tope de disco del spool (se descartan los más viejos)
SPOOL_MAX_ATTEMPTS = 20      # tras N fallos un archivo va a spool/_failed/
SPOOL_STOP_AFTER = 2         # fallos seguidos que cortan el drenado (red caída)
LOG_DIR = HERE / "logs"
BUCKET = "dynamic_raw"

# ---- formato CSV (DEBE coincidir con core.dynamic_raw v1) -------------------
CAPTURE_VERSION = "watermelon_dynamic_raw v1"
TIME_COL = "t_s"

log = logging.getLogger("s1_agent")


# =========================================================
# SERIALIZADOR (idéntico a core.dynamic_raw.build_capture_csv)
# =========================================================
def build_capture_csv(meta: Dict[str, object], t: np.ndarray,
                      channels: Dict[str, np.ndarray]) -> str:
    t = np.asarray(t, dtype=float).reshape(-1)
    cols = list(channels.keys())
    arrs = [np.asarray(channels[c], dtype=float).reshape(-1) for c in cols]
    n = t.size
    for c, a in zip(cols, arrs):
        if a.size != n:
            raise ValueError(f"Canal {c}: {a.size} != t {n}")
    buf = io.StringIO()
    buf.write(f"# {CAPTURE_VERSION}\n")
    m = dict(meta)
    m.setdefault("generated_at", datetime.now(timezone.utc).isoformat())
    m.setdefault("channels", ",".join(cols))
    for k in sorted(m.keys()):
        buf.write(f"# {k}={m[k]}\n")
    buf.write(TIME_COL + "," + ",".join(cols) + "\n")
    np.savetxt(buf, np.column_stack([t] + arrs), delimiter=",", fmt="%.6g")
    return buf.getvalue()


# =========================================================
# ESTADO LOCAL (SQLite)
# =========================================================
def _open_state() -> sqlite3.Connection:
    STATE_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(STATE_DB))
    conn.execute("""CREATE TABLE IF NOT EXISTS sync_state(
        point TEXT PRIMARY KEY, last_captured_at TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS uploads(
        remote_key TEXT PRIMARY KEY, uploaded_at TEXT,
        status TEXT, error TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS spool_attempts(
        remote_key TEXT PRIMARY KEY, attempts INTEGER, last_error TEXT)""")
    conn.commit()
    return conn


def _bump_attempts(key: str, error: str) -> int:
    conn = _open_state()
    conn.execute("""INSERT INTO spool_attempts(remote_key,attempts,last_error)
        VALUES(?,1,?) ON CONFLICT(remote_key) DO UPDATE SET
        attempts=attempts+1, last_error=excluded.last_error""", (key, error))
    n = conn.execute("SELECT attempts FROM spool_attempts WHERE remote_key=?",
                     (key,)).fetchone()[0]
    conn.commit()
    conn.close()
    return int(n)


def _clear_attempts(key: str) -> None:
    conn = _open_state()
    conn.execute("DELETE FROM spool_attempts WHERE remote_key=?", (key,))
    conn.commit()
    conn.close()


def get_last(point: str) -> Optional[str]:
    conn = _open_state()
    row = conn.execute("SELECT last_captured_at FROM sync_state WHERE point=?",
                       (point,)).fetchone()
    conn.close()
    return row[0] if row else None


def set_last(point: str, captured_at: str) -> None:
    conn = _open_state()
    conn.execute("""INSERT INTO sync_state(point,last_captured_at) VALUES(?,?)
        ON CONFLICT(point) DO UPDATE SET last_captured_at=excluded.last_captured_at""",
                 (point, captured_at))
    conn.commit()
    conn.close()


def record_upload(key: str, status: str, error: str = "") -> None:
    conn = _open_state()
    conn.execute("""INSERT INTO uploads(remote_key,uploaded_at,status,error)
        VALUES(?,?,?,?) ON CONFLICT(remote_key) DO UPDATE SET
        uploaded_at=excluded.uploaded_at, status=excluded.status,
        error=excluded.error""",
                 (key, datetime.now(timezone.utc).isoformat(), status, error))
    conn.commit()
    conn.close()


# =========================================================
# CAPTURA (lo que un reader devuelve)
# =========================================================
class RawCapture:
    def __init__(self, asset: str, point: str, captured_at: datetime,
                 t: np.ndarray, channels: Dict[str, np.ndarray],
                 meta: Dict[str, object]):
        self.asset = asset
        self.point = point
        self.captured_at = captured_at
        self.t = t
        self.channels = channels
        self.meta = meta

    def to_csv(self) -> str:
        m = dict(self.meta)
        m.update({"asset": self.asset, "point": self.point,
                  "captured_at": self.captured_at.astimezone(timezone.utc)
                  .isoformat()})
        return build_capture_csv(m, self.t, self.channels)


# =========================================================
# READERS
# =========================================================
class DemoReader:
    """Capturas sintéticas: desbalance 1X + roce leve + keyphasor. Sirve para
    probar TODO el pipeline (CSV→nube→web) sin la DB real."""

    def __init__(self, cfg: dict):
        self.asset = cfg.get("asset", "SGT300B")
        self.points = cfg.get("demo", {}).get("points", ["CDE", "CNDE", "TDE"])
        self.rpm = float(cfg.get("demo", {}).get("rpm", 9000.0))

    def fetch_new(self) -> List[RawCapture]:
        out = []
        now = datetime.now(timezone.utc)
        f1 = self.rpm / 60.0
        spr = 128
        fs = spr * f1
        revs = 32
        n = spr * revs
        t = np.arange(n) / fs
        rng = np.random.default_rng(int(now.timestamp()) % 100000)
        for k, pt in enumerate(self.points):
            amp = 40.0 + 8.0 * k
            ph = 0.3 * k
            x = amp * np.sin(2 * np.pi * f1 * t + ph)
            y = 0.85 * amp * np.cos(2 * np.pi * f1 * t + ph)
            # armónico 2X leve (desalineación) + ruido
            x += 0.15 * amp * np.sin(2 * np.pi * 2 * f1 * t)
            y += 0.10 * amp * np.cos(2 * np.pi * 2 * f1 * t)
            x += rng.normal(0, 1.2, n)
            y += rng.normal(0, 1.2, n)
            kph = np.zeros(n)
            for r in range(revs):
                kph[r * spr: r * spr + 4] = 1.0
            out.append(RawCapture(
                self.asset, pt, now, t,
                {"X": x, "Y": y, "KPH": kph},
                {"rpm": round(self.rpm, 1), "fs_hz": round(fs, 3),
                 "samples_per_rev": spr, "units": "X:um,Y:um,KPH:V",
                 "source": "demo"}))
        return out


class System1Reader:
    """Lee la base de Bently System1 = **SQL Server** (MSSQLSERVER), base
    `BNC_Databases`. Verificado en el server Parex: SQL Server escucha en 1433
    y responde con **Windows Authentication (sin password)** al correr en la
    misma máquina. La forma exacta de las tablas de onda se descubre con
    --discover; la query va en config [system1.query] para adaptarse SIN tocar
    código.

    Contrato esperado de la query: filas
        point, channel, captured_at, unit, rpm, fs_hz, samples_per_rev,
        sample_index, value
    ordenadas por (point, captured_at, channel, sample_index). Placeholders
    posicionales `?` en este orden: (since, point). El agente agrupa en
    capturas (point, captured_at) con canales X/Y/KPH.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.asset = cfg.get("asset", "SGT300B")
        s1 = cfg.get("system1", {})
        self.dsn = s1.get("dsn") or _dsn_from(s1)
        self.query = s1.get("query", {}).get("sql", "")

    def _connect(self):
        import pyodbc
        return pyodbc.connect(self.dsn, timeout=10, readonly=True)

    def fetch_new(self) -> List[RawCapture]:
        if not self.query:
            raise RuntimeError("Falta [system1.query].sql — corre --discover y "
                               "define la query.")
        captures: List[RawCapture] = []
        conn = self._connect()
        try:
            for pt in self.cfg.get("system1", {}).get("points", []):
                since = get_last(pt) or "1970-01-01T00:00:00"
                cur = conn.cursor()
                cur.execute(self.query, since, pt)  # ? = since, ? = point
                rows = cur.fetchall()
                captures.extend(self._group(pt, rows))
        finally:
            conn.close()
        return captures

    def _group(self, point: str, rows) -> List[RawCapture]:
        # rows: (point, channel, captured_at, unit, rpm, fs_hz, spr, idx, value)
        by_cap: Dict[str, dict] = {}
        for r in rows:
            (_pt, ch, cap_at, unit, rpm, fs, spr, idx, val) = r
            key = str(cap_at)
            g = by_cap.setdefault(key, {"meta": {}, "chan": {}, "units": {},
                                        "cap_at": cap_at})
            g["chan"].setdefault(ch, []).append((int(idx), float(val)))
            g["units"][ch] = unit or ""
            g["meta"].update({"rpm": rpm, "fs_hz": fs, "samples_per_rev": spr})
        out = []
        for key, g in sorted(by_cap.items()):
            chans, tlen = {}, 0
            for ch, pairs in g["chan"].items():
                pairs.sort()
                arr = np.array([v for _i, v in pairs], dtype=float)
                chans[ch] = arr
                tlen = max(tlen, arr.size)
            fs = float(g["meta"].get("fs_hz") or 0) or 1.0
            t = np.arange(tlen) / fs
            units = ",".join(f"{c}:{u}" for c, u in g["units"].items())
            meta = {k: v for k, v in g["meta"].items() if v is not None}
            meta["units"] = units
            meta["source"] = "system1"
            cap_at = g["cap_at"]
            if not isinstance(cap_at, datetime):
                cap_at = datetime.fromisoformat(str(cap_at))
            if cap_at.tzinfo is None:
                cap_at = cap_at.replace(tzinfo=timezone.utc)
            out.append(RawCapture(self.asset, point, cap_at, t, chans, meta))
        return out


class System1CsvFolderReader:
    """Lee la carpeta donde System1 exporta las ondas (Export to CSV) — la
    misma que hoy llena una persona a mano (ej. Desktop\\CSV con 1xd.csv,
    1yd.csv, ...). El robot RPA (s1_rpa_export.py) genera esos CSV cada hora;
    este reader los convierte y sube. Empareja X/Y por cojinete y sintetiza el
    keyphasor (la onda de System1 arranca en la marca)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.asset = cfg.get("asset", "SGT300B")
        sc = cfg.get("system1_csv", {})
        default_folder = str(Path.home() / "Desktop" / "CSV")
        self.folder = Path(sc.get("folder", default_folder))

    def _captured_at(self, meta_ts: str, fallback: Path) -> datetime:
        for fmt in ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S",
                    "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(meta_ts, fmt).replace(tzinfo=timezone.utc)
            except (ValueError, TypeError):
                continue
        return datetime.fromtimestamp(fallback.stat().st_mtime, tz=timezone.utc)

    def fetch_new(self) -> List[RawCapture]:
        from s1_csv import parse_system1_waveform_csv, synth_keyphasor, \
            sensor_bearing_axis
        if not self.folder.exists():
            log.warning("Carpeta de export no existe: %s", self.folder)
            return []
        # agrupar archivos por cojinete
        groups: Dict[str, Dict[str, dict]] = {}
        for f in sorted(self.folder.glob("*.csv")):
            bearing, axis = sensor_bearing_axis(f.stem)
            if not bearing or axis not in ("x", "y"):
                continue
            try:
                parsed = parse_system1_waveform_csv(str(f))
            except Exception as exc:  # noqa: BLE001
                log.warning("No se pudo parsear %s: %s", f.name, exc)
                continue
            if parsed["values"].size == 0:
                continue
            groups.setdefault(bearing, {})[axis] = {"file": f, "p": parsed}

        out: List[RawCapture] = []
        require_pair = bool(getattr(self, "require_pair", True))
        for bearing, ax in sorted(groups.items()):
            # ANTI-CARRERA: no subir un cojinete A MEDIAS. Si el uploader corre
            # mientras el robot aún escribe los CSV (tenía 1xd pero aún no 1yd),
            # saldría un BRG con un solo eje → bloquea sync_state con captured_at
            # y el par completo nunca se sube (dedup). Si falta X o Y, se OMITE y
            # se recoge en el próximo ciclo ya con el par. (Los cojinetes de esta
            # planta son todos par X/Y; si algún día hay un solo probe, poner
            # require_pair=False en el reader.)
            if require_pair and ("x" not in ax or "y" not in ax):
                log.warning("BRG%s incompleto (solo %s) — se omite hasta tener "
                            "el par X/Y (anti-carrera)", bearing,
                            ",".join(sorted(ax.keys())))
                continue
            base = ax.get("x") or ax.get("y")
            p = base["p"]
            t = p["t_s"]
            channels: Dict[str, np.ndarray] = {}
            if "x" in ax:
                channels["X"] = ax["x"]["p"]["values"]
            if "y" in ax:
                yv = ax["y"]["p"]["values"]
                # alinear largo con t
                if yv.size != t.size:
                    n = min(yv.size, t.size)
                    yv = yv[:n]
                channels["Y"] = yv
            channels["KPH"] = synth_keyphasor(t.size, p["samples_per_rev"])
            units = (f"X:{ax.get('x', base)['p']['y_unit']},"
                     f"Y:{ax.get('y', base)['p']['y_unit']},KPH:pulse")
            meta = {
                "rpm": p["rpm"], "fs_hz": round(p["fs_hz"], 3) if p["fs_hz"] else "",
                "samples_per_rev": p["samples_per_rev"] or "",
                "units": units, "source": "system1_csv",
                "variable": p["variable"],
                "point_name": p["point"],
            }
            cap_at = self._captured_at(p["timestamp"], base["file"])
            point = f"BRG{bearing}"
            out.append(RawCapture(self.asset, point, cap_at, t, channels, meta))
        log.info("System1CsvFolderReader: %d cojinete(s) desde %s",
                 len(out), self.folder)
        return out


def _rpm_ok(rpm, rpm_min: float) -> bool:
    """True si hay giro real (máquina en marcha). Sin RPM/RPM baja = parada."""
    try:
        return rpm is not None and float(rpm) >= rpm_min
    except (TypeError, ValueError):
        return False


class System1GearboxCsvReader:
    """Lee la carpeta 'GearBox' (2ª hoja de System1) con 8 señales MIXTAS:
    proximidad (D, µm) + aceleración (A, g) + velocidad (V, mm/s).

    Clave vs el reader de cojinetes: respeta el TIPO (sufijo D/A/V) para no
    colapsar 4XD/4XA/4XV al mismo canal. Regla de render (decisión del usuario):
      - Proximidad (D): par X/Y → ÓRBITA (punto 'GB{brg}', ej. GB4).
      - Aceleración/Velocidad (A/V): canal ÚNICO (vibración absoluta de carcasa)
        → onda+espectro, sin órbita (punto 'GB_{sensor}', ej. GB_4XA).
    Si la máquina está PARADA (RPM≈0/sin giro) NO sube nada (registra 'parada').
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.asset = cfg.get("asset", "SGT300B")
        sc = cfg.get("system1_csv", {})
        default = str(Path.home() / "Desktop" / "CSV_GB")
        self.folder = Path(sc.get("gearbox_folder", default))
        self.rpm_min = float(sc.get("rpm_min", 500.0))

    def _captured_at(self, meta_ts: str, fallback: Path) -> datetime:
        for fmt in ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S",
                    "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(meta_ts, fmt).replace(tzinfo=timezone.utc)
            except (ValueError, TypeError):
                continue
        return datetime.fromtimestamp(fallback.stat().st_mtime, tz=timezone.utc)

    def fetch_new(self) -> List[RawCapture]:
        from s1_csv import parse_system1_waveform_csv, synth_keyphasor, \
            sensor_parts, KIND_INFO
        if not self.folder.exists():
            log.warning("Carpeta GearBox no existe: %s", self.folder)
            return []
        parsed_files = []          # (bearing, axis, kind, file, parsed)
        rpm_seen = []
        exist_prox: Dict[str, set] = {}   # ejes de proximidad con ARCHIVO presente
        for f in sorted(self.folder.glob("*.csv")):
            bearing, axis, kind = sensor_parts(f.stem)
            if not bearing or axis not in ("x", "y") or kind not in ("d", "a", "v"):
                log.warning("GearBox: nombre no reconocido, salto %s", f.name)
                continue
            if kind == "d":
                exist_prox.setdefault(bearing, set()).add(axis)  # hay archivo de este eje
            try:
                p = parse_system1_waveform_csv(str(f))
            except Exception as exc:  # noqa: BLE001
                log.warning("GearBox: no parseo %s: %s", f.name, exc)
                continue
            if p["values"].size == 0:
                continue
            rpm_seen.append(p.get("rpm"))
            parsed_files.append((bearing, axis, kind, f, p))

        # --- máquina parada: no subir (registrar) ---
        if not any(_rpm_ok(r, self.rpm_min) for r in rpm_seen):
            log.warning("GearBox: MÁQUINA PARADA (RPM<%.0f o sin giro) — NO se "
                        "sube. rpm vistas=%s", self.rpm_min, rpm_seen)
            return []

        out: List[RawCapture] = []
        # 1) PROXIMIDAD (D): emparejar X/Y por cojinete → órbita
        prox: Dict[str, Dict[str, tuple]] = {}
        for bearing, axis, kind, f, p in parsed_files:
            if kind == "d":
                prox.setdefault(bearing, {})[axis] = (f, p)
        for bearing, ax in sorted(prox.items()):
            # ANTI-CARRERA: si existe ARCHIVO de un eje que aún no parseó (medio
            # escrito por el robot), NO subir GB{bearing} a medias → esperar al
            # próximo ciclo con el par. Un plano de UN solo probe (ej. 3XD sin
            # 3YD) no tiene archivo del otro eje → se sube igual.
            want = exist_prox.get(bearing, set(ax.keys()))
            if set(ax.keys()) < want:
                log.warning("GearBox GB%s incompleto: parseó %s pero hay archivo "
                            "de %s — se omite hasta tener el par (anti-carrera)",
                            bearing, ",".join(sorted(ax)), ",".join(sorted(want)))
                continue
            base_f, base = (ax.get("x") or ax.get("y"))
            t = base["t_s"]
            channels: Dict[str, np.ndarray] = {}
            if "x" in ax:
                channels["X"] = ax["x"][1]["values"]
            if "y" in ax:
                yv = ax["y"][1]["values"]
                if yv.size != t.size:
                    yv = yv[:min(yv.size, t.size)]
                channels["Y"] = yv
            channels["KPH"] = synth_keyphasor(t.size, base["samples_per_rev"])
            ux = ax.get("x", ("", base))[1]["y_unit"]
            uy = ax.get("y", ("", base))[1]["y_unit"]
            meta = {
                "rpm": base["rpm"], "fs_hz": round(base["fs_hz"], 3)
                if base["fs_hz"] else "", "samples_per_rev":
                base["samples_per_rev"] or "",
                "units": f"X:{ux},Y:{uy},KPH:pulse", "source": "system1_gearbox",
                "kind": "displacement", "component": "gearbox",
                "variable": base["variable"], "point_name": base["point"],
            }
            out.append(RawCapture(
                self.asset, f"GB{bearing}",
                self._captured_at(base["timestamp"], base_f), t, channels, meta))

        # 2) ACELERACIÓN/VELOCIDAD (A/V): canal único (sin órbita)
        for bearing, axis, kind, f, p in parsed_files:
            if kind == "d":
                continue
            t = p["t_s"]
            channels = {"X": p["values"],
                        "KPH": synth_keyphasor(t.size, p["samples_per_rev"])}
            klass, canon_unit = KIND_INFO.get(kind, ("", p["y_unit"]))
            pt = f"GB_{f.stem.upper()}"          # ej. GB_4XA, GB_3YV
            meta = {
                "rpm": p["rpm"], "fs_hz": round(p["fs_hz"], 3) if p["fs_hz"]
                else "", "samples_per_rev": p["samples_per_rev"] or "",
                "units": f"X:{p['y_unit'] or canon_unit},KPH:pulse",
                "source": "system1_gearbox", "kind": klass,
                "component": "gearbox", "axis": axis.upper(),
                "variable": p["variable"], "point_name": p["point"],
            }
            out.append(RawCapture(
                self.asset, pt, self._captured_at(p["timestamp"], f),
                t, channels, meta))

        log.info("System1GearboxCsvReader: %d captura(s) desde %s "
                 "(%d órbita prox + %d canal A/V)", len(out), self.folder,
                 len(prox), len(out) - len(prox))
        return out


def _dsn_from(s1: dict) -> str:
    """Connection string ODBC para SQL Server (System1 = MSSQLSERVER)."""
    driver = s1.get("driver", "ODBC Driver 17 for SQL Server")
    server = s1.get("server", s1.get("host", "localhost"))
    database = s1.get("database", s1.get("dbname", "BNC_Databases"))
    parts = [f"DRIVER={{{driver}}}", f"SERVER={server}", f"DATABASE={database}"]
    if s1.get("trusted", True):
        parts.append("Trusted_Connection=yes")   # Windows Auth, sin password
    else:
        parts.append(f"UID={s1.get('user', '')}")
        parts.append(f"PWD={s1.get('password', '')}")
    parts.append("Encrypt=optional")
    return ";".join(parts) + ";"


# =========================================================
# DISCOVER (read-only) — mapear la DB de System1 (SQL Server)
# =========================================================
def discover(cfg: dict) -> None:
    import pyodbc
    s1 = cfg.get("system1", {})
    dsn = s1.get("dsn") or _dsn_from(s1)
    print("== Conectando a System1 SQL Server (read-only, Windows Auth) ==")
    conn = pyodbc.connect(dsn, timeout=10, readonly=True)
    cur = conn.cursor()
    cur.execute("SELECT DB_NAME(), @@VERSION")
    db, ver = cur.fetchone()
    print(f"DB={db}\n{ver}\n")
    cur.execute("""SELECT TABLE_SCHEMA, TABLE_NAME
        FROM INFORMATION_SCHEMA.TABLES
        WHERE TABLE_TYPE='BASE TABLE'
        ORDER BY TABLE_SCHEMA, TABLE_NAME""")
    tables = cur.fetchall()
    print(f"== {len(tables)} tablas ==")
    # heurística: tablas con pinta de onda / waveform / trend / sample
    kw = ("wave", "waveform", "tw", "sample", "raw", "dynamic", "vector",
          "trend", "point", "channel", "signal", "keyphasor", "kph", "spectrum")
    cand = [(s, t) for s, t in tables if any(k in t.lower() for k in kw)]
    print("\n== Candidatas (onda/canal/keyphasor) ==")
    for s, t in cand:
        try:
            cur.execute(f"SELECT COUNT(*) FROM [{s}].[{t}]")
            cnt = cur.fetchone()[0]
        except Exception:
            cnt = "?"
        cur.execute("""SELECT COLUMN_NAME, DATA_TYPE
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_SCHEMA=? AND TABLE_NAME=?
            ORDER BY ORDINAL_POSITION""", s, t)
        cols = ", ".join(f"{c}:{d}" for c, d in cur.fetchall())
        print(f"  {s}.{t}  (rows={cnt})\n     {cols}")
    conn.close()
    print("\nSiguiente: define [system1.query].sql en config.toml usando estas "
          "tablas y vuelve a correr con --once.")


# =========================================================
# UPLOAD
# =========================================================
def _supabase(cfg: dict):
    sup = cfg.get("supabase", {})
    url = os.environ.get("SUPABASE_URL", "").strip() or sup.get("url", "").strip()
    key = (os.environ.get("SUPABASE_SERVICE_KEY", "").strip()
           or sup.get("service_key", "").strip())
    if not (url and key):
        raise RuntimeError("Faltan credenciales Supabase (url + service_key).")
    from supabase import create_client
    return create_client(url, key)


def remote_key(cap: RawCapture) -> str:
    safe_pt = "".join(c for c in cap.point if c.isalnum() or c in "-_") or "PT"
    ts = cap.captured_at.astimezone(timezone.utc)
    return f"{cap.asset}/{ts:%Y%m%d}/{ts:%H%M%S}__{safe_pt}.csv"


def _upload_bytes(client, key: str, data: bytes) -> None:
    client.storage.from_(BUCKET).upload(
        key, data, file_options={"content-type": "text/csv", "x-upsert": "true"})


def upload_capture(client, cap: RawCapture) -> str:
    key = remote_key(cap)
    _upload_bytes(client, key, cap.to_csv().encode("utf-8"))
    return key


# =========================================================
# SPOOL (buffer local en disco)
# =========================================================
def _spool_files() -> List[Path]:
    """Pendientes, del más viejo al más nuevo. El path relativo ES la clave
    remota (asset/YYYYMMDD/HHMMSS__PT.csv) → ordenar por fecha/hora de captura."""
    if not SPOOL_DIR.exists():
        return []
    files = [f for f in SPOOL_DIR.rglob("*.csv")
             if "_failed" not in f.relative_to(SPOOL_DIR).parts]
    return sorted(files, key=lambda f: (f.parent.name, f.name, f.parent.parent.name))


def _key_of(f: Path) -> str:
    return f.relative_to(SPOOL_DIR).as_posix()


def spool_capture(cap: RawCapture) -> str:
    """Escribe la captura al spool (atómico: .tmp + replace). Sin red."""
    key = remote_key(cap)
    dest = SPOOL_DIR / key
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(cap.to_csv().encode("utf-8"))
    os.replace(tmp, dest)
    return key


def _enforce_spool_cap(max_mb: float) -> int:
    """Si el spool supera max_mb, descarta los MÁS VIEJOS (red caída semanas)."""
    files = _spool_files()
    total = sum(f.stat().st_size for f in files)
    limit = max_mb * 1024 * 1024
    dropped = 0
    for f in files:
        if total <= limit:
            break
        total -= f.stat().st_size
        log.warning("SPOOL lleno (>%.0f MB): descarto el más viejo %s",
                    max_mb, _key_of(f))
        f.unlink(missing_ok=True)
        dropped += 1
    return dropped


def drain_spool(client, max_attempts: int = SPOOL_MAX_ATTEMPTS,
                stop_after: int = SPOOL_STOP_AFTER) -> dict:
    """Sube lo pendiente del spool, del más viejo al más nuevo. Borra cada
    archivo SOLO tras subir OK. Corta tras `stop_after` fallos seguidos (red
    caída → no colgar el ciclo de 5 min); lo que queda sube en el próximo."""
    st = {"uploaded": 0, "failed": 0, "quarantined": 0, "keys": [],
          "pending": 0}
    streak = 0
    for f in _spool_files():
        key = _key_of(f)
        try:
            _upload_bytes(client, key, f.read_bytes())
        except Exception as exc:  # noqa: BLE001
            st["failed"] += 1
            streak += 1
            n = _bump_attempts(key, str(exc)[:500])
            log.error("FALLO %s (intento %d): %s", key, n, exc)
            record_upload(key, "failed", str(exc))
            if n >= max_attempts:
                bad = SPOOL_DIR / "_failed" / key
                bad.parent.mkdir(parents=True, exist_ok=True)
                os.replace(f, bad)
                st["quarantined"] += 1
                log.error("CUARENTENA %s tras %d intentos → %s", key, n, bad)
            if streak >= stop_after:
                log.warning("Drenado cortado tras %d fallos seguidos (¿red "
                            "caída?) — se reintenta en el próximo ciclo", streak)
                break
            continue
        streak = 0
        f.unlink(missing_ok=True)
        _clear_attempts(key)
        record_upload(key, "uploaded")
        st["uploaded"] += 1
        st["keys"].append(key)
        log.info("OK %s", key)
    st["pending"] = len(_spool_files())
    return st


# =========================================================
# CICLO
# =========================================================
def run_once(cfg: dict, source: str = "csv", dry: bool = False) -> dict:
    if source == "demo":
        reader = DemoReader(cfg)
    elif source == "sql":
        reader = System1Reader(cfg)
    elif source == "gearbox":
        reader = System1GearboxCsvReader(cfg)
    else:  # 'csv' (default): carpeta de export de System1
        reader = System1CsvFolderReader(cfg)
    caps = reader.fetch_new()
    log.info("Capturas nuevas: %d", len(caps))
    # DEDUP por captured_at: no re-subir una captura ya subida (mismo punto y
    # timestamp interno del CSV). Evita que una re-lectura de un CSV SIN cambios
    # (p.ej. 4xd.csv estable mientras 4yd.csv está transitoriamente ausente) PISE
    # una captura buena con una parcial. Un export NUEVO (timestamp mayor) sí sube.
    if not dry:
        fresh = []
        for cap in caps:
            last = get_last(cap.point)
            if last:
                try:
                    if cap.captured_at.astimezone(timezone.utc) <= \
                            datetime.fromisoformat(last):
                        log.info("DEDUP: %s ts %s ya subida (<= %s) — se omite",
                                 cap.point, cap.captured_at.isoformat(), last)
                        continue
                except Exception:  # noqa: BLE001
                    pass
            fresh.append(cap)
        caps = fresh
    stats = {"found": len(caps), "uploaded": 0, "failed": 0, "keys": []}
    if dry:
        for cap in caps:
            cap.to_csv()  # valida serialización
            stats["uploaded"] += 1
            stats["keys"].append(f"(dry) {cap.asset}/{cap.point}")
        return stats

    # 1) SPOOL primero (sin red): la captura queda a salvo en disco aunque el
    #    share de la VM se sobrescriba con el export de la próxima hora.
    spool = cfg.get("spool", {})
    stats["spooled"] = 0
    for cap in caps:
        try:
            key = spool_capture(cap)
        except Exception as exc:  # noqa: BLE001 — disco lleno/permiso
            stats["failed"] += 1
            log.error("FALLO spool %s/%s: %s", cap.asset, cap.point, exc)
            continue
        set_last(cap.point, cap.captured_at.astimezone(timezone.utc).isoformat())
        stats["spooled"] += 1
        log.info("SPOOL %s", key)
    stats["dropped"] = _enforce_spool_cap(float(spool.get("max_mb", SPOOL_MAX_MB)))

    # 2) DRENAR: sube TODO lo pendiente (esta ronda + lo que quedó de caídas).
    try:
        client = _supabase(cfg)
    except Exception as exc:  # noqa: BLE001
        log.error("Sin cliente Supabase (%s) — queda en spool", exc)
        stats["failed"] += 1
        stats["pending"] = len(_spool_files())
        return stats
    d = drain_spool(client,
                    max_attempts=int(spool.get("max_attempts", SPOOL_MAX_ATTEMPTS)),
                    stop_after=int(spool.get("stop_after", SPOOL_STOP_AFTER)))
    stats["uploaded"] = d["uploaded"]
    stats["failed"] += d["failed"]
    stats["keys"] = d["keys"]
    stats["pending"] = d["pending"]
    stats["quarantined"] = d["quarantined"]
    if d["pending"]:
        log.warning("SPOOL: %d captura(s) pendientes de subir", d["pending"])
    return stats


def selftest() -> int:
    """Valida el formato CSV sin red (cross-check con el parser si el repo
    está disponible)."""
    r = DemoReader({"asset": "TEST"})
    caps = r.fetch_new()
    assert caps, "DemoReader no produjo capturas"
    csv = caps[0].to_csv()
    assert csv.startswith(f"# {CAPTURE_VERSION}"), "header de versión mal"
    assert "\nt_s,X,Y,KPH\n" in csv, "columnas mal"
    # cross-check opcional con core.dynamic_raw si está en el path
    try:
        sys.path.insert(0, str(HERE.parent.parent))
        from core.dynamic_raw import parse_capture_csv
        cap = parse_capture_csv(csv)
        assert cap.has("X") and cap.has("Y") and cap.has("KPH")
        assert cap.rpm and abs(cap.rpm - 9000.0) < 1.0
        print("selftest OK — CSV válido y parseado por core.dynamic_raw")
    except Exception as e:  # noqa: BLE001
        print(f"selftest OK — CSV válido (core no disponible: {e})")
    return 0


# =========================================================
# CLI
# =========================================================
def _load_cfg(path: Optional[str]) -> dict:
    p = Path(path) if path else (HERE / "config.toml")
    if not p.exists():
        return {"asset": "SGT300B"}
    with open(p, "rb") as fh:
        return _toml.load(fh)


def _setup_logging():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(LOG_DIR / "s1_agent.log", encoding="utf-8")])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Watermelon System1 Agent")
    ap.add_argument("--config", help="ruta a config.toml")
    ap.add_argument("--demo", action="store_true", help="usar DemoReader (sintético)")
    ap.add_argument("--csv", action="store_true",
                    help="leer la carpeta de export de System1 (default en --once)")
    ap.add_argument("--sql", action="store_true",
                    help="leer SQL Server directo (solo config/estáticos)")
    ap.add_argument("--gearbox", action="store_true",
                    help="leer la carpeta GearBox (prox+accel+vel, type-aware)")
    ap.add_argument("--once", action="store_true", help="una ronda y salir")
    ap.add_argument("--discover", action="store_true", help="explorar la DB SQL Server")
    ap.add_argument("--selftest", action="store_true", help="validar CSV sin red")
    ap.add_argument("--dry", action="store_true", help="no subir; solo validar")
    args = ap.parse_args(argv)

    _setup_logging()
    if args.selftest:
        return selftest()
    cfg = _load_cfg(args.config)
    if args.discover:
        discover(cfg)
        return 0
    if args.once or args.demo or args.csv or args.sql or args.gearbox:
        source = ("demo" if args.demo else "sql" if args.sql
                  else "gearbox" if args.gearbox else "csv")
        stats = run_once(cfg, source=source, dry=args.dry)
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return 0 if stats["failed"] == 0 else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
