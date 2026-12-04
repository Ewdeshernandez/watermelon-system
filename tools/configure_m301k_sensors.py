"""
tools/configure_m301k_sensors.py
================================

Configura el MAPA DE SENSORES de las dos turbinas del tren
Solar Mars 100 + compresor centrífugo (Ecopetrol · CPF Floreña):

    M301K-23A001   (m301k_23a001)
    M301K-23A002   (m301k_23a002)

Fuente de los datos (HMI del cliente + tabla de orientación Solar Rev 5):

  TURBINA (Solar Mars 100) — sondas de proximidad Bently, unidad mil pp
    · Orientación (offset desde TDC, columna Mars 100):
        Y = 0°  (TDC, sin lado)
        X = 90° L
      (cojinetes 1-3 vienen de la tabla; 4-5 se asumen igual, confirmado
       por el cliente: "todos los cojinetes de turbina igual".)
    · Setpoints radiales (Y y X):  Alarm 2.50 / Danger(Shutdown) 4.00
        excepción cojinete 2 (NDE driver):  Alarm 2.50 / Danger 3.20

  TURBINA — sondas axiales / thrust (unidad mil, bipolar)
    · GP Axial (extremo cojinete 1):  Hi 4.0/7.0   Lo -20.0/-23.0
    · PT Axial (extremo cojinete 5):  Hi 4.0/7.0   Lo -20.0/-23.0

  COMPRESOR CENTRÍFUGO (HPC) — sondas a 45° ortogonal, unidad mil pp
    · Orientación:  Y = 45° L,  X = 45° R
    · Setpoints radiales (Y y X):  Alarm 3.00 / Danger 3.50
    · HPC Axial (mil, bipolar):  Hi 14.0/19.0   Lo -14.0/-19.0

  Keyphasor:  GP Tach → orientación 150° L (informativo).

NOTA IMPORTANTE — límites bipolares (Lo) de las sondas axiales:
  El mapa de sensores de Watermelon guarda por-sensor SOLO el umbral Hi
  (alarm / danger). En las sondas axiales cargamos el Hi como
  alarm/danger y dejamos el detalle bipolar completo (Hi+Lo) en el campo
  `notes`. Si necesitás que el Lo también dispare alarma, hay que
  agregar soporte bipolar por-sensor (feature aparte).

El script es IDEMPOTENTE:
  - Ajusta las sondas radiales existentes (ángulo/lado/setpoints).
  - Agrega las 3 axiales (GP, PT, HPC) si no existen; si ya existen las
    actualiza en vez de duplicar.
  - Fija la orientación del keyphasor.

Uso:
    python tools/configure_m301k_sensors.py            # DRY-RUN (solo muestra el plan)
    python tools/configure_m301k_sensors.py --apply    # escribe a Supabase (prod)

Backend: usa la MISMA ruta de guardado de la app (update_instance_header),
por lo que escribe al mismo Supabase que watermelonsystem.app.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

# --- Permitir correr desde la raíz del repo -------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# --- Autocargar credenciales Supabase a env (para que backend = prod) -----
def _bootstrap_supabase_env() -> None:
    """Lee .streamlit/secrets.toml y exporta SUPABASE_URL/SERVICE_KEY/BUCKET
    a os.environ si no están ya definidas. Así el script escribe al mismo
    Supabase que la app sin que tengas que exportar nada a mano."""
    if os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_KEY"):
        return
    path = ROOT / ".streamlit" / "secrets.toml"
    if not path.exists():
        return
    cfg = {}
    # 1) Intento con parser TOML nativo (py3.11+) o tomli.
    try:
        try:
            import tomllib as _toml  # py3.11+
        except ModuleNotFoundError:
            import tomli as _toml  # type: ignore
        with open(path, "rb") as fh:
            cfg = _toml.load(fh).get("supabase", {}) or {}
    except Exception:
        # 2) Fallback: parseo mínimo de la sección [supabase].
        try:
            txt = path.read_text(encoding="utf-8")
            m = re.search(r"(?ms)^\[supabase\]\s*(.*?)(?=^\[|\Z)", txt)
            if m:
                for line in m.group(1).splitlines():
                    mm = re.match(r'\s*([A-Za-z_]+)\s*=\s*["\']?([^"\'#]+)', line)
                    if mm:
                        cfg[mm.group(1).strip()] = mm.group(2).strip()
        except Exception:
            cfg = {}
    if cfg.get("url"):
        os.environ.setdefault("SUPABASE_URL", str(cfg["url"]).strip())
    if cfg.get("service_key"):
        os.environ.setdefault("SUPABASE_SERVICE_KEY", str(cfg["service_key"]).strip())
    if cfg.get("bucket"):
        os.environ.setdefault("SUPABASE_BUCKET", str(cfg["bucket"]).strip())


_bootstrap_supabase_env()

INSTANCES = ["m301k_23a001", "m301k_23a002"]


def _is_compressor(sensor: dict) -> bool:
    """Las sondas del compresor (driven) tienen 'driven' en el plane_label
    (DE driven / NDE driven). Las de turbina dicen 'driver'."""
    return "driven" in (sensor.get("plane_label") or "").lower()


def _configure_sensors(sensors: list) -> list:
    """Devuelve la lista de sensores ya ajustada (radiales + axiales)."""
    from core.sensor_map import new_sensor

    sensors = [dict(s) for s in (sensors or [])]  # copia defensiva

    # --- 1) Ajustar radiales existentes + keyphasor ----------------------
    for s in sensors:
        stype = (s.get("sensor_type") or "").lower()
        direction = (s.get("direction") or "").upper()
        plane = int(s.get("plane") or 0)

        if stype == "keyphasor":
            # GP Tach: 150° L (informativo)
            s["angle_deg"] = 150.0
            s["side"] = "L"
            continue

        if direction not in ("X", "Y"):
            continue  # axiales ya existentes se tratan abajo

        if _is_compressor(s):
            # Compresor: 45° ortogonal, Y=L / X=R ; A 3.00 / D 3.50
            s["angle_deg"] = 45.0
            s["side"] = "L" if direction == "Y" else "R"
            s["alarm"] = 3.00
            s["danger"] = 3.50
            s["unit_native"] = "mil pp"
        else:
            # Turbina Mars 100: Y=0° (TDC), X=90° L ; A 2.50 / D 4.00
            if direction == "Y":
                s["angle_deg"] = 0.0
                s["side"] = ""
            else:  # X
                s["angle_deg"] = 90.0
                s["side"] = "L"
            s["alarm"] = 2.50
            s["danger"] = 3.20 if plane == 2 else 4.00   # cojinete 2 = NDE driver
            s["unit_native"] = "mil pp"

    # --- 2) Axiales / thrust (idempotente por plane_label) ---------------
    axials = [
        {
            "plane": 1, "plane_label": "GP Axial (thrust)",
            "pattern": "*Eng*GP*Ax*", "alarm": 4.0, "danger": 7.0,
            "notes": "Axial GP · bipolar mil: Alarm Hi 4.0 / Shutdown Hi 7.0 / "
                     "Alarm Lo -20.0 / Shutdown Lo -23.0",
        },
        {
            "plane": 5, "plane_label": "PT Axial (thrust)",
            "pattern": "*Eng*PT*Ax*", "alarm": 4.0, "danger": 7.0,
            "notes": "Axial PT · bipolar mil: Alarm Hi 4.0 / Shutdown Hi 7.0 / "
                     "Alarm Lo -20.0 / Shutdown Lo -23.0",
        },
        {
            "plane": 6, "plane_label": "HPC Axial (thrust)",
            "pattern": "*HPC*Ax*", "alarm": 14.0, "danger": 19.0,
            "notes": "Axial HPC · bipolar mil: Alarm Hi 14.0 / Shutdown Hi 19.0 / "
                     "Alarm Lo -14.0 / Shutdown Lo -19.0",
        },
    ]

    for ax in axials:
        existing = next(
            (s for s in sensors
             if (s.get("plane_label") or "").lower() == ax["plane_label"].lower()
             and (s.get("direction") or "").lower() in ("axial", "ax")),
            None,
        )
        if existing is not None:
            existing.update(
                plane=ax["plane"], direction="axial", sensor_type="proximity",
                unit_native="mil", alarm=ax["alarm"], danger=ax["danger"],
                angle_deg=0.0, side="", csv_match_pattern=ax["pattern"],
                notes=ax["notes"],
            )
        else:
            sensors.append(new_sensor(
                plane=ax["plane"], plane_label=ax["plane_label"], side="",
                angle_deg=0.0, direction="axial", sensor_type="proximity",
                unit_native="mil", alarm=ax["alarm"], danger=ax["danger"],
                csv_match_pattern=ax["pattern"], notes=ax["notes"],
            ))

    return sensors


def _print_plan(iid: str, sensors: list) -> None:
    print(f"\n== {iid}  ·  {len(sensors)} sensores ==")
    print(f"   {'pl':>2} {'plano':<20} {'dir':<6} {'ang':>4} {'lado':<4} "
          f"{'alarm':>6} {'danger':>6}  unidad")
    for s in sensors:
        print(f"   {int(s.get('plane') or 0):>2} "
              f"{(s.get('plane_label') or ''):<20.20} "
              f"{str(s.get('direction') or ''):<6} "
              f"{float(s.get('angle_deg') or 0):>4.0f} "
              f"{(s.get('side') or '-'):<4} "
              f"{float(s.get('alarm') or 0):>6.2f} "
              f"{float(s.get('danger') or 0):>6.2f}  "
              f"{s.get('unit_native') or ''}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Configura sensores M301K-23A001/A002")
    parser.add_argument("--apply", action="store_true",
                        help="Escribe a Supabase. Sin la flag = dry-run (solo muestra).")
    args = parser.parse_args()

    try:
        from core.instance_state import (
            get_instance, update_instance_header, get_active_backend_name,
        )
    except Exception as exc:
        print(f"ERROR importando core.instance_state: {exc}")
        return 1

    backend = get_active_backend_name()
    mode = "APPLY (escribe)" if args.apply else "DRY-RUN (no escribe)"
    print(f"Backend activo: {backend}   |   Modo: {mode}")
    if backend != "supabase":
        print("  ⚠  El backend NO es Supabase. Revisá que .streamlit/secrets.toml "
              "tenga [supabase] url + service_key, o exportá SUPABASE_URL / "
              "SUPABASE_SERVICE_KEY antes de correr.")

    n_ok = 0
    for iid in INSTANCES:
        inst = get_instance(iid)
        if inst is None:
            print(f"\n[!] {iid} no existe en la DB — omitido.")
            continue
        new_sensors = _configure_sensors(getattr(inst, "sensors", []) or [])
        _print_plan(iid, new_sensors)
        if args.apply:
            ok = update_instance_header(iid, sensors=new_sensors)
            print(f"   → guardado en Supabase: {ok}")
            n_ok += 1 if ok else 0

    if not args.apply:
        print("\nDRY-RUN. Si el plan está bien, aplicá con:")
        print("    python tools/configure_m301k_sensors.py --apply")
    else:
        print(f"\nListo. Instancias actualizadas: {n_ok}. "
              "Recargá watermelonsystem.app (Cmd+Shift+R) para ver los cambios.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
