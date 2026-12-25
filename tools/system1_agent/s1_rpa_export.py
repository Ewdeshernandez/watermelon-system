#!/usr/bin/env python3
"""
Watermelon System1 RPA Exporter — reemplaza a la persona
========================================================

Automatiza el 'clic derecho → Export to CSV' de las formas de onda en el cliente
System1, para que NADIE tenga que hacerlo a mano. Corre en el server Parex, cada
hora (Task Scheduler), y deja los CSV en la carpeta que el agente sube
(s1_agent.py --csv).

Por qué pywinauto: pone el nombre de archivo por **UIA SetValue**, NO por
teclado — así esquiva el remapeo de layout del RDP/VMware anidado.

Flujo por cada punto configurado:
  1. Seleccionar el tag de onda en el árbol de System1 (por nombre).
  2. Clic derecho sobre la gráfica → menú → 'Export to CSV'.
  3. En el diálogo Save As: fijar carpeta + nombre → Save.

Comandos:
  python s1_rpa_export.py --inspect     # vuelca el árbol UIA de System1 (para
                                         # afinar selectores la 1ª vez)
  python s1_rpa_export.py --run          # exporta todos los puntos del config
  python s1_rpa_export.py --run --dry    # simula (no exporta), loguea pasos

Config: config.toml → [rpa] (ver config.example.toml).

Requiere: pip install pywinauto  (solo Windows).
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from pathlib import Path
from typing import List

# Windows en la VM imprime en cp1252: un print() con caracteres no-ASCII (→, …)
# lanza UnicodeEncodeError y MATA el robot — mataba la auto-recuperación del cruce
# de pestañas (Export csv1 ↔ csv2) justo al loguear "CRUCE ... → reintento".
# Forzamos UTF-8 en stdout/stderr (equivale a PYTHONUTF8=1) para que ningún print
# vuelva a crashear por un carácter no-ASCII. Debe correr ANTES de cualquier print.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # py3.7+
    except Exception:  # noqa: BLE001
        pass

try:
    import tomllib as _toml  # py311+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as _toml    # type: ignore

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE / "logs"
TPL_DIR = HERE / "templates"          # plantillas de etiquetas de nodo (PNG)
log = logging.getLogger("s1_rpa")

WINDOW_TITLE_RE = r".*System 1.*"
EXPORT_MENU_TEXT = "Export to CSV"


def _find_template(screen_img, tpl_path: Path, thr: float = 0.80):
    """Busca una plantilla en la captura de pantalla (matchTemplate).

    Devuelve (score, cx, cy) del mejor match en coords de PANTALLA (= pixeles de
    la captura de escritorio ImageGrab). None si no supera el umbral.
    """
    import numpy as np
    import cv2
    if not tpl_path.exists():
        log.warning("plantilla no existe: %s", tpl_path)
        return None
    scr = cv2.cvtColor(np.array(screen_img), cv2.COLOR_RGB2GRAY)
    tpl = cv2.imread(str(tpl_path), cv2.IMREAD_GRAYSCALE)
    if tpl is None:
        return None
    res = cv2.matchTemplate(scr, tpl, cv2.TM_CCOEFF_NORMED)
    _minv, maxv, _minl, maxl = cv2.minMaxLoc(res)
    h, w = tpl.shape[:2]
    cx, cy = maxl[0] + w // 2, maxl[1] + h // 2
    if maxv < thr:
        return (maxv, cx, cy)   # devuelve igual, el llamador decide por score
    return (maxv, cx, cy)


def _load_cfg(path: str | None) -> dict:
    p = Path(path) if path else (HERE / "config.toml")
    if not p.exists():
        return {}
    with open(p, "rb") as fh:
        return _toml.load(fh)


def _hide_console():
    """Minimiza la ventana de consola (cmd.exe de la tarea) para que NO tape
    System1 en la captura ni intercepte los clics."""
    try:
        import ctypes
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 6)   # SW_MINIMIZE
    except Exception:  # noqa: BLE001
        pass


def _force_foreground(win):
    """Trae System1 al FRENTE aunque otra ventana esté encima. Windows bloquea
    SetForegroundWindow desde background, así que se adjunta el hilo de la
    ventana en primer plano + ALT truco, se maximiza y se sube al tope."""
    try:
        import win32gui, win32con, win32process, win32api, ctypes
        hwnd = int(win.handle)
        try:
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
        except Exception:  # noqa: BLE001
            pass
        fg = win32gui.GetForegroundWindow()
        if fg and fg != hwnd:
            t_fg, _ = win32process.GetWindowThreadProcessId(fg)
            t_me = win32api.GetCurrentThreadId()
            t_wn, _ = win32process.GetWindowThreadProcessId(hwnd)
            for a, b in ((t_me, t_fg), (t_me, t_wn)):
                try:
                    ctypes.windll.user32.AttachThreadInput(a, b, True)
                except Exception:  # noqa: BLE001
                    pass
            try:
                # ALT despierta el permiso de foreground
                win32api.keybd_event(0x12, 0, 0, 0)
                win32api.keybd_event(0x12, 0, win32con.KEYEVENTF_KEYUP, 0)
                win32gui.BringWindowToTop(hwnd)
                win32gui.SetForegroundWindow(hwnd)
            except Exception:  # noqa: BLE001
                pass
            for a, b in ((t_me, t_fg), (t_me, t_wn)):
                try:
                    ctypes.windll.user32.AttachThreadInput(a, b, False)
                except Exception:  # noqa: BLE001
                    pass
    except Exception:  # noqa: BLE001
        pass


def _connect():
    from pywinauto import Application
    _hide_console()
    app = Application(backend="uia").connect(title_re=WINDOW_TITLE_RE, timeout=20)
    win = app.window(title_re=WINDOW_TITLE_RE)
    try:
        win.maximize()
    except Exception:  # noqa: BLE001
        pass
    _force_foreground(win)
    try:
        win.set_focus()
    except Exception:  # noqa: BLE001
        pass
    time.sleep(0.6)
    return app, win


def inspect(cfg: dict) -> int:
    """Lista TreeItems (tags de onda) y panes grandes (candidatos a gráfica).

    En vez de volcar todo el árbol (enorme y lento), enumera lo que el RPA
    necesita: los nodos seleccionables del árbol (con su rectángulo) y los
    contenedores grandes donde se dibuja la onda (para fijar plot_xy).
    """
    app, win = _connect()
    r = win.rectangle()
    print("== System1 window ==")
    print("WINDOW rect L%d T%d R%d B%d  (w=%d h=%d)" % (
        r.left, r.top, r.right, r.bottom, r.width(), r.height()))

    def _rect(c):
        try:
            return c.rectangle()
        except Exception:  # noqa: BLE001
            return None

    def _txt(c):
        try:
            t = c.window_text()
        except Exception:  # noqa: BLE001
            t = ""
        return (t or "").strip()

    # --- TreeItems: los tags de onda seleccionables ---
    print("\n== TreeItems (tag candidatos) ==")
    n = 0
    for ct in ("TreeItem", "ListItem"):
        try:
            items = win.descendants(control_type=ct)
        except Exception as exc:  # noqa: BLE001
            print("  (err %s: %s)" % (ct, exc))
            continue
        for it in items:
            t = _txt(it)
            rc = _rect(it)
            if not t:
                continue
            n += 1
            if rc is not None:
                print("  [%s] '%s'  @cx=%d cy=%d" % (
                    ct, t, (rc.left + rc.right) // 2, (rc.top + rc.bottom) // 2))
            else:
                print("  [%s] '%s'" % (ct, t))
    if n == 0:
        print("  (ninguno — el árbol puede ser Custom/Pane; ver panes abajo)")

    # --- Panes/Custom grandes: candidatos a área de gráfica (para plot_xy) ---
    print("\n== Contenedores grandes (candidatos a gráfica, plot_xy) ==")
    cands = []
    for ct in ("Pane", "Custom", "Document", "Image", "Group"):
        try:
            for c in win.descendants(control_type=ct):
                rc = _rect(c)
                if rc is None:
                    continue
                area = rc.width() * rc.height()
                if area <= 0:
                    continue
                cands.append((area, ct, _txt(c), rc))
        except Exception:  # noqa: BLE001
            pass
    cands.sort(key=lambda c: c[0], reverse=True)
    for area, ct, t, rc in cands[:12]:
        # offset del CENTRO del control relativo a la esquina de la ventana
        ox = (rc.left + rc.right) // 2 - r.left
        oy = (rc.top + rc.bottom) // 2 - r.top
        print("  [%s] area=%d  rect(L%d T%d R%d B%d)  plot_xy=[%d,%d]  '%s'" % (
            ct, area, rc.left, rc.top, rc.right, rc.bottom, ox, oy, t[:40]))

    # --- TODOS los controles con texto (para hallar selectores de onda) ---
    print("\n== Controles con texto (buscar tags de onda tipo 1XD/1YD) ==")
    seen = 0
    try:
        alld = win.descendants()
    except Exception as exc:  # noqa: BLE001
        alld = []
        print("  (err descendants: %s)" % exc)
    for c in alld:
        t = _txt(c)
        if not t or len(t) > 60:
            continue
        try:
            ct = c.element_info.control_type
        except Exception:  # noqa: BLE001
            ct = "?"
        rc = _rect(c)
        seen += 1
        if seen > 120:
            print("  ... (cortado en 120)")
            break
        if rc is not None:
            print("  [%s] '%s'  @cx=%d cy=%d" % (
                ct, t, (rc.left + rc.right) // 2, (rc.top + rc.bottom) // 2))
        else:
            print("  [%s] '%s'" % (ct, t))
    return 0


def _select_tree_tag(win, tag_name: str) -> bool:
    """Selecciona en el árbol el tag de onda por nombre (substring)."""
    from pywinauto.findwindows import ElementNotFoundError
    try:
        item = win.child_window(title_re=f".*{tag_name}.*",
                                control_type="TreeItem")
        item.click_input()
        time.sleep(0.6)
        return True
    except (ElementNotFoundError, Exception) as exc:  # noqa: BLE001
        log.warning("No hallé el tag '%s' en el árbol: %s", tag_name, exc)
        return False


def _export_current_plot(app, win, plot_xy, out_dir: Path, out_name: str,
                         dry: bool) -> bool:
    """Clic derecho en la gráfica → 'Export to CSV' → Save As con nombre."""
    from pywinauto import mouse
    x, y = plot_xy
    rect = win.rectangle()
    px, py = rect.left + x, rect.top + y
    if dry:
        log.info("[dry] right-click (%d,%d) → %s → %s\\%s.csv",
                 px, py, EXPORT_MENU_TEXT, out_dir, out_name)
        return True
    mouse.right_click(coords=(px, py))
    time.sleep(0.5)
    # menú contextual
    try:
        win.child_window(title=EXPORT_MENU_TEXT,
                         control_type="MenuItem").click_input()
    except Exception as exc:  # noqa: BLE001
        log.warning("No hallé '%s' en el menú: %s", EXPORT_MENU_TEXT, exc)
        return False
    time.sleep(0.8)
    # diálogo Save As
    try:
        dlg = app.window(title_re="Save As", top_level_only=False)
        full = str(out_dir / f"{out_name}.csv")
        edit = dlg.child_window(class_name="Edit")
        edit.set_edit_text(full)      # UIA SetValue → sin teclado
        time.sleep(0.2)
        dlg.child_window(title="Save", control_type="Button").click_input()
        time.sleep(0.6)
        # posible confirmación de sobreescritura
        try:
            conf = app.window(title_re="(Confirm Save As|Save As)")
            conf.child_window(title="Yes", control_type="Button").click_input()
        except Exception:  # noqa: BLE001
            pass
        return True
    except Exception as exc:  # noqa: BLE001
        log.error("Falló el Save As de %s: %s", out_name, exc)
        return False


def run(cfg: dict, dry: bool) -> int:
    rpa = cfg.get("rpa", {})
    points: List[dict] = rpa.get("points", [])
    out_dir = Path(rpa.get("out_folder",
                           str(Path.home() / "Desktop" / "CSV")))
    plot_xy = tuple(rpa.get("plot_xy", [640, 360]))  # offset dentro de la ventana
    if not points:
        log.error("Config [rpa].points vacío — nada que exportar.")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    app, win = _connect()
    ok = fail = 0
    for pt in points:
        tag = pt.get("tag", "")
        name = pt.get("name", tag)
        log.info("Exportando %s (tag=%s)", name, tag)
        if not dry and not _select_tree_tag(win, tag):
            fail += 1
            continue
        if _export_current_plot(app, win, plot_xy, out_dir, name, dry):
            ok += 1
        else:
            fail += 1
        time.sleep(0.5)
    log.info("RPA export: %d OK, %d fallidos → %s", ok, fail, out_dir)
    return 0 if fail == 0 else 1


def shot(cfg: dict, out_path: str) -> int:
    """Captura la ventana de System1 a PNG (pixeles nativos, para mapear coords).

    UIA no expone el contenido de System1 (canvas propietario); el RPA irá por
    coordenadas de pantalla. Esta imagen sirve para leer la posición de cada
    nodo del árbol y el centro de la gráfica. El origen (0,0) del PNG = esquina
    top-left de la ventana; coord de pantalla = px_img + win.left.
    """
    app, win = _connect()
    r = win.rectangle()
    img = win.capture_as_image()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(p))
    print("SHOT %s  (%dx%d)  win.left=%d win.top=%d" % (
        p, img.width, img.height, r.left, r.top))
    print("MAP: screen_x = img_x + (%d) ; screen_y = img_y + (%d)" % (
        r.left, r.top))
    return 0


def rclick(cfg: dict, x: int, y: int) -> int:
    """Clic derecho en (x,y) pantalla y vuelca los MenuItem del popup.

    Sirve para descubrir el texto exacto del 'Export to CSV' (y si hay submenú).
    """
    from pywinauto import mouse, Desktop
    _connect()  # trae System1 al frente
    time.sleep(0.4)
    mouse.right_click(coords=(x, y))
    time.sleep(0.8)
    _grab_screen(r"C:\WM_wave\s1.png")   # ve el menú (ventana aparte)
    print("== MenuItems tras right-click en (%d,%d) ==" % (x, y))
    seen = 0
    try:
        for w in Desktop(backend="uia").windows():
            try:
                for mi in w.descendants(control_type="MenuItem"):
                    t = (mi.window_text() or "").strip()
                    if t:
                        seen += 1
                        print("  MenuItem: '%s'" % t)
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        print("  (err: %s)" % exc)
    if seen == 0:
        print("  (ninguno — el menú puede ser owner-drawn/no-UIA)")
    return 0


def _grab():
    """Captura TODO el escritorio a memoria (sin tocar disco). Incluye
    popups/menús/diálogos (ventanas aparte que NO salen en capture_as_image).
    Requiere sesión interactiva (la tarea /it la provee)."""
    from PIL import ImageGrab
    return ImageGrab.grab(all_screens=True)


def _grab_screen(path: str):
    """Igual que _grab() pero guarda a disco (para inspección). Reintenta si el
    archivo está bloqueado (lo lee el host por SMB)."""
    img = _grab()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(5):
        try:
            img.save(str(p))
            break
        except PermissionError:
            time.sleep(0.4)
    return img


def click_probe(cfg: dict, x: int, y: int, out_png: str) -> int:
    """Clic izquierdo en (x,y) y captura de pantalla COMPLETA (ve popups)."""
    from pywinauto import mouse
    app, win = _connect()
    time.sleep(0.3)
    mouse.click(coords=(x, y))
    time.sleep(0.8)
    img = _grab_screen(out_png)
    print("CLICK (%d,%d) -> pantalla completa %s (%dx%d)" % (
        x, y, out_png, img.width, img.height))
    return 0


def _tree_scroll_top(win, tree_x: int, tree_y: int, ticks: int = 40) -> None:
    """Lleva el árbol de System1 a su tope con la rueda del mouse.

    El árbol es un canvas sin scroll UIA; scrolleamos por rueda para tener un
    estado determinista (los offsets de cada nodo son estables desde el tope).
    """
    from pywinauto import mouse
    r = win.rectangle()
    sx, sy = r.left + tree_x, r.top + tree_y
    mouse.move(coords=(sx, sy))
    time.sleep(0.2)
    for _ in range(ticks):
        mouse.scroll(coords=(sx, sy), wheel_dist=1)  # +1 = arriba
        time.sleep(0.15)                              # lento: evita aceleración
    time.sleep(0.4)


def treetop(cfg: dict, out_png: str) -> int:
    """Scroll del árbol al tope + recaptura (para calibrar coords fijas)."""
    app, win = _connect()
    # tree_x/tree_y = offset dentro de la ventana sobre el panel del árbol
    tx = int(cfg.get("rpa", {}).get("tree_x", 100))
    ty = int(cfg.get("rpa", {}).get("tree_y", 300))
    _tree_scroll_top(win, tx, ty)
    img = win.capture_as_image()
    p = Path(out_png)
    p.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(p))
    print("TREETOP scroll@(%d,%d) -> %s (%dx%d)" % (tx, ty, p, img.width, img.height))
    return 0


def pick(cfg: dict, downticks: int, x: int, y: int, out_png: str) -> int:
    """Topea el árbol -> baja N ticks -> clic (x,y) -> recaptura.

    Estado determinista: siempre parte del tope (scroll saturado), baja un número
    fijo de ticks (0 = turbina visible desde el tope; N = trae el generador a una
    posición fija), y clica la coord del nodo. Así la coord es reproducible sin
    importar el estado previo del árbol.
    """
    from pywinauto import mouse
    app, win = _connect()
    tx = int(cfg.get("rpa", {}).get("tree_x", 100))
    ty = int(cfg.get("rpa", {}).get("tree_y", 300))
    _tree_scroll_top(win, tx, ty)                       # canónico: tope
    if downticks:
        r = win.rectangle()
        sx, sy = r.left + tx, r.top + ty
        for _ in range(abs(downticks)):
            mouse.scroll(coords=(sx, sy),
                         wheel_dist=-1 if downticks > 0 else 1)  # -1 = abajo
            time.sleep(0.15)                          # lento: scroll determinista
        time.sleep(0.3)
    mouse.click(coords=(x, y))                          # x,y = pantalla absoluta
    time.sleep(0.8)
    img = win.capture_as_image()
    p = Path(out_png)
    p.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(p))
    print("PICK down=%d click(%d,%d) -> %s (%dx%d)" % (
        downticks, x, y, p, img.width, img.height))
    return 0


# Clases Chromium (pgAdmin/Azure) tienen árboles UIA enormes → lentísimas de
# enumerar. NO contienen el menú de System1, así que se saltan. La ventana
# principal de System1 SÍ se enumera: el popup del menú vive en su árbol WPF.
_HEAVY_CLASSES = {"Chrome_WidgetWin_1"}


def _click_menuitem(text: str, app=None, timeout: float = 3.0) -> bool:
    """Clic en un MenuItem por título, RÁPIDO: itera Desktop saltando ventanas
    pesadas (Chromium) y la principal de System1 (árbol WPF enorme). El popup del
    menú es liviano → se halla y se invoca al instante, antes de que se cierre.
    invoke() dispara sin mover mouse/foco (click_input cerraría el popup)."""
    from pywinauto import Desktop
    end = time.time() + timeout
    while time.time() < end:
        try:
            wins = Desktop(backend="uia").windows()
        except Exception:  # noqa: BLE001
            wins = []
        for w in wins:
            try:
                cls = w.element_info.class_name
            except Exception:  # noqa: BLE001
                cls = ""
            if cls in _HEAVY_CLASSES:
                continue
            try:
                items = w.descendants(control_type="MenuItem")
            except Exception:  # noqa: BLE001
                continue
            for mi in items:
                try:
                    if (mi.window_text() or "").strip() != text:
                        continue
                except Exception:  # noqa: BLE001
                    continue
                for how in ("invoke", "select", "click"):
                    try:
                        if how == "invoke":
                            mi.invoke()
                        elif how == "select":
                            mi.select()
                        else:
                            mi.click_input()
                        return True
                    except Exception:  # noqa: BLE001
                        continue
        time.sleep(0.2)
    return False


def _dismiss_dialogs(app=None):
    """Cierra un Save As colgado (Cancel/ESC) de una corrida previa, incluido
    el diálogo Win32 #32770 (que UIA a veces no ve)."""
    from pywinauto import Application
    from pywinauto.keyboard import send_keys
    # win32: cerrar #32770 con Cancel (o ESC)
    for _ in range(3):
        try:
            a = Application(backend="win32").connect(
                class_name="#32770", timeout=0.6)
            d = a.window(class_name="#32770")
            if not d.exists():
                break
            done = False
            for tt in ("Cancel", "&Cancel", "Cancelar", "&Cancelar"):
                try:
                    b = d.child_window(title=tt, class_name="Button")
                    if b.exists():
                        b.click_input()
                        done = True
                        break
                except Exception:  # noqa: BLE001
                    continue
            if not done:
                try:
                    d.set_focus()
                    send_keys("{ESC}")
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(0.5)
        except Exception:  # noqa: BLE001
            break
    # Cerrar el "Shutdown Event Tracker" de Windows Server: tras un apagado o
    # reinicio inesperado sale ese modal ("Why did the computer shut down
    # unexpectedly?"), ROBA EL FOCO y el nombre que el robot teclea para el Save
    # As se va a SU caja → Save As vacío → export falla SOLO tras reiniciar.
    # El registro (ShutdownReasonOn=0) lo desactiva, pero esto es el cinturón:
    # si aparece, lo cancelamos. Buscar por título en el escritorio y dar Cancel.
    try:
        from pywinauto import Desktop
        for _ in range(3):
            found = False
            for be in ("win32", "uia"):
                try:
                    w = Desktop(backend=be).window(title="Shutdown Event Tracker")
                    if w.exists(timeout=0.4):
                        found = True
                        try:
                            w.set_focus()
                        except Exception:  # noqa: BLE001
                            pass
                        clicked = False
                        for tt in ("Cancel", "&Cancel", "Cancelar", "&Cancelar"):
                            try:
                                b = w.child_window(title=tt, class_name="Button")
                                if b.exists(timeout=0.3):
                                    b.click_input()
                                    clicked = True
                                    break
                            except Exception:  # noqa: BLE001
                                continue
                        if not clicked:
                            try:
                                send_keys("{ESC}")
                            except Exception:  # noqa: BLE001
                                pass
                        time.sleep(0.4)
                except Exception:  # noqa: BLE001
                    continue
            if not found:
                break
    except Exception:  # noqa: BLE001
        pass
    # Cerrar cualquier menú contextual owner-drawn colgado: ESC a la ventana de
    # System1. Si un right-click→Export quedó a medias, su menú tapa el siguiente
    # canal y el robot reporta "no hallé 'Export to CSV'". ESC lo descarta.
    try:
        if app is not None:
            w = app.top_window()
            w.set_focus()
            send_keys("{ESC}{ESC}")
            time.sleep(0.2)
    except Exception:  # noqa: BLE001
        pass


def _find_save_button(w):
    """Devuelve el botón Save/Guardar de una ventana (Button o SplitButton)."""
    for ct in ("Button", "SplitButton"):
        for title in ("Save", "Guardar", "&Save", "&Guardar"):
            try:
                b = w.child_window(title=title, control_type=ct)
                if b.exists(timeout=0.15):
                    return b
            except Exception:  # noqa: BLE001
                continue
    return None


def _is_file_dialog(w) -> bool:
    """True si w es un diálogo de archivo estándar de Windows (class #32770)
    o tiene botón Save/Guardar."""
    try:
        if w.element_info.class_name == "#32770":
            return True
    except Exception:  # noqa: BLE001
        pass
    return _find_save_button(w) is not None


def _find_file_dialog(app):
    """Busca el diálogo Save As (#32770) vía app y Desktop. None si no está."""
    from pywinauto import Desktop
    # 1) rápido: por clase, vía app (incluye diálogos propios) y Desktop
    for finder in (
        lambda: app.window(class_name="#32770") if app is not None else None,
        lambda: Desktop(backend="uia").window(class_name="#32770"),
    ):
        try:
            d = finder()
            if d is not None and d.exists(timeout=0.3):
                return d
        except Exception:  # noqa: BLE001
            continue
    # 2) fallback: iterar top-level, clase primero (rápido), botón después
    try:
        for w in Desktop(backend="uia").windows():
            try:
                if w.element_info.class_name == "#32770":
                    return w
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    return None


def _set_clipboard(text: str) -> bool:
    """Pone `text` en el portapapeles (para pegar con Ctrl+V). INMUNE al layout
    del teclado: en RDP/VM anidado el layout Latin American remapea '\\'→'}' y
    ':'→'ñ', así que teclear la ruta del Save As la corrompe y el robot se
    congela. Pegar por portapapeles escribe el texto verbatim."""
    try:
        import win32clipboard  # pywin32
        win32clipboard.OpenClipboard()
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardText(text, win32clipboard.CF_UNICODETEXT)
        win32clipboard.CloseClipboard()
        return True
    except Exception:  # noqa: BLE001
        try:
            win32clipboard.CloseClipboard()
        except Exception:  # noqa: BLE001
            pass
        return False


def _save_as_win32(full_path: str, timeout: float = 25.0) -> bool:
    """Maneja el diálogo Save As con backend WIN32 (el diálogo de archivo es un
    #32770 clásico Win32; el backend uia lo ve mal). Fija el nombre en la caja
    Edit y da Save. Fallback: teclear el path + Enter en el campo enfocado."""
    from pywinauto import Application
    from pywinauto.keyboard import send_keys
    end = time.time() + timeout
    dlg = None
    while time.time() < end and dlg is None:
        try:
            app32 = Application(backend="win32").connect(
                class_name="#32770", timeout=1)
            dlg = app32.window(class_name="#32770")
            if not dlg.exists():
                dlg = None
        except Exception:  # noqa: BLE001
            dlg = None
            time.sleep(0.5)
    if dlg is None:
        log.error("win32: no apareció el diálogo #32770")
        return False
    try:
        dlg.set_focus()
    except Exception:  # noqa: BLE001
        pass
    time.sleep(0.3)
    # FORZAR en-US en la VENTANA del Save As (inmune a que el guest revierta a
    # Latin American en cada reinicio — eso rompía el tecleo de la ruta: \->}, :->ñ).
    # Carga el layout 00000409 y pide el cambio a la ventana vía
    # WM_INPUTLANGCHANGEREQUEST → el tecleo posterior sale correcto sin depender
    # del layout de la sesión. Es por-ventana, no se revierte.
    try:
        import ctypes as _ct
        _hkl = _ct.windll.user32.LoadKeyboardLayoutW("00000409", 0x00000001)  # KLF_ACTIVATE
        _ct.windll.user32.PostMessageW(int(dlg.handle), 0x0050, 0, _hkl)      # WM_INPUTLANGCHANGEREQUEST
        _ct.windll.user32.ActivateKeyboardLayout(_hkl, 0)
        time.sleep(0.25)
    except Exception:  # noqa: BLE001
        pass
    # Caja de nombre: localizar el Edit (clásico o dentro del ComboBox).
    filled = False
    _edit = None
    for finder in (
        lambda: dlg.child_window(class_name="Edit"),
        lambda: dlg.child_window(class_name="ComboBox").child_window(
            class_name="Edit"),
    ):
        try:
            _e = finder()
            if _e.exists():
                _edit = _e
                break
        except Exception:  # noqa: BLE001
            continue
    # 1) PRIMARIO: pegar por portapapeles (Ctrl+A + Ctrl+V). INMUNE al layout
    #    del teclado (el RDP/VM anidado en Latin American remapea '\' ':' al
    #    teclear → nombre corrupto → freeze). Ctrl+A/Ctrl+V no dependen del layout.
    if _set_clipboard(full_path):
        try:
            if _edit is not None:
                _edit.set_focus()
            send_keys("^a^v")
            time.sleep(0.25)
            try:
                _cur = _edit.window_text() if _edit is not None else ""
            except Exception:  # noqa: BLE001
                _cur = ""
            if (_cur or "").strip():
                filled = True
        except Exception:  # noqa: BLE001
            pass
    # 2) set_edit_text (WM_SETTEXT, no teclea → tampoco depende del layout)
    if not filled and _edit is not None:
        try:
            _edit.set_edit_text(full_path)
            filled = True
        except Exception:  # noqa: BLE001
            pass
    # 3) último recurso: teclear (depende del layout; puede fallar en LAA)
    if not filled:
        try:
            send_keys("^a{DELETE}")
            send_keys(full_path.replace("(", "{(}").replace(")", "{)}"),
                      with_spaces=True, pause=0.01)
            filled = True
        except Exception:  # noqa: BLE001
            pass
    time.sleep(0.4)

    def _confirm_overwrite():
        # El 'already exists · Replace?' es OTRO #32770 (hermano del Save As). Hay
        # que recorrer TODOS los #32770 y dar Yes en el que tenga ese botón; si se
        # agarra el primero (el Save As, sin 'Yes') se queda colgado. Fallback: Alt+Y.
        from pywinauto import Desktop
        try:
            wins = Desktop(backend="win32").windows(class_name="#32770",
                                                    top_level_only=False)
        except Exception:  # noqa: BLE001
            wins = []
        for c in wins:
            for tt in ("&Yes", "Yes", "&Sí", "Sí", "&Reemplazar", "Reemplazar"):
                try:
                    yb = c.child_window(title=tt, class_name="Button")
                    if yb.exists():
                        yb.click_input()
                        return
                except Exception:  # noqa: BLE001
                    continue
        # último recurso: Alt+Y (acelerador Yes) sobre el diálogo en foco
        try:
            from pywinauto.keyboard import send_keys as _sk
            _sk("%y")
        except Exception:  # noqa: BLE001
            pass

    # Guardar: clic REAL en el botón Save (b.click() por mensaje no dispara).
    # Verifico por existencia del archivo; reintento con Alt+S y Enter.
    tgt = Path(full_path)
    for attempt in range(4):
        clicked = False
        for title in ("&Save", "Save", "&Guardar", "Guardar"):
            try:
                b = dlg.child_window(title=title, class_name="Button")
                if b.exists():
                    b.click_input()
                    clicked = True
                    break
            except Exception:  # noqa: BLE001
                continue
        if not clicked:
            try:
                dlg.set_focus()
                send_keys("%s")            # Alt+S = acelerador Save
            except Exception:  # noqa: BLE001
                pass
        time.sleep(0.6)
        _confirm_overwrite()
        # esperar a que aparezca el archivo
        for _ in range(6):
            if tgt.exists():
                return True
            time.sleep(0.4)
        # aún no: reintento con Enter en el diálogo enfocado
        try:
            dlg.set_focus()
            send_keys("{ENTER}")
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.6)
        _confirm_overwrite()
        if tgt.exists():
            return True
    return tgt.exists()


def _save_as(app, full_path: str, timeout: float = 25.0) -> bool:
    """Intenta primero backend WIN32 (fiable para #32770). Si falla, cae al
    método UIA."""
    if _save_as_win32(full_path, timeout=timeout):
        return True
    from pywinauto import Desktop
    end = time.time() + 4
    dlg = None
    save_btn = None
    while time.time() < end and dlg is None:
        dlg = _find_file_dialog(app)
        if dlg is not None:
            save_btn = _find_save_button(dlg)
        if dlg is None:
            time.sleep(0.3)
    if dlg is None:
        log.error("no apareció el diálogo Save As. Ventanas top-level:")
        try:
            for w in Desktop(backend="uia").windows():
                try:
                    log.error("  win: '%s' class=%s", w.window_text(),
                              w.element_info.class_name)
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass
        return False
    # caja de nombre de archivo: ComboBox/Edit "File name" o el primer Edit
    edit = None
    for finder in (
        lambda: dlg.child_window(title_re="(File name|Nombre).*",
                                 control_type="Edit"),
        lambda: dlg.child_window(title_re="(File name|Nombre).*",
                                 control_type="ComboBox"),
        lambda: dlg.child_window(class_name="Edit"),
    ):
        try:
            e = finder()
            if e.exists(timeout=0.4):
                edit = e
                break
        except Exception:  # noqa: BLE001
            continue
    if edit is None:
        try:
            edit = dlg.descendants(control_type="Edit")[0]
        except Exception:  # noqa: BLE001
            edit = None
    if edit is None:
        log.error("no hallé la caja de nombre en Save As")
        return False
    ok_set = False
    for setter in ("set_edit_text", "set_text", "type_keys"):
        try:
            if setter == "type_keys":
                edit.click_input()
                edit.type_keys(full_path, with_spaces=True, set_foreground=True)
            else:
                getattr(edit, setter)(full_path)
            ok_set = True
            break
        except Exception:  # noqa: BLE001
            continue
    if not ok_set:
        log.error("no pude fijar el nombre")
        return False
    time.sleep(0.4)
    try:
        save_btn.click_input()
        return True
    except Exception:  # noqa: BLE001
        try:
            from pywinauto.keyboard import send_keys
            send_keys("{ENTER}")
            return True
        except Exception:  # noqa: BLE001
            return False


def _csv_point_name(path: str) -> str:
    """Lee el 'Point Name' del header de un CSV de System1 (sin numpy)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            head = fh.read(4000)
        for line in head.splitlines():
            if line.lower().replace(" ", "").startswith("pointname,"):
                return line.split(",", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return ""


def _csv_is_valid(path: str) -> bool:
    """Export válido: archivo con tamaño real + al menos 2 filas de datos
    numéricos (x,y). Un Save As que falló o cayó en hoja sin datos deja un CSV
    vacío/parcial → NO debe tratarse como OK ni subirse."""
    try:
        if Path(path).stat().st_size < 64:
            return False
        rows = 0
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                p = line.split(",")
                if len(p) >= 2:
                    try:
                        float(p[0]); float(p[1]); rows += 1
                    except ValueError:
                        continue
                if rows >= 2:
                    return True
        return False
    except Exception:  # noqa: BLE001
        return False


def _split_chan(s: str):
    """'1YD'/'1yd'/'2XD TURBINA'/'6XA GEARBOX' → (cojinete, eje, letra). None si no."""
    m = re.match(r"(\d+)\s*([XYZ])\s*([A-Z]?)", (s or "").upper().replace(" ", ""))
    return (m.group(1), m.group(2), m.group(3)) if m else None


def _channel_matches(expected: str, point_name: str) -> bool:
    """¿El 'Point Name' del CSV corresponde al canal esperado (nombre del tile)?
    ESTRICTO: mismo nº de cojinete Y mismo eje (X/Y/Z). Antes era startswith y
    dejaba colar un canal distinto que empezara igual (p.ej. otro '1Y…'). Si la
    letra de medición está en ambos, también debe coincidir. Sin dato → no bloquea
    (el header raro no debe tumbar un export válido)."""
    e, p = _split_chan(expected), _split_chan(point_name)
    if not (point_name or "").strip():
        return True                      # sin Point Name legible → no bloquea
    if e is None or p is None:
        return False                     # hay texto pero no parsea → sospechoso
    if e[0] != p[0] or e[1] != p[1]:     # cojinete y eje DEBEN coincidir
        return False
    if e[2] and p[2] and e[2] != p[2]:   # letra de medición (D/A) si ambas existen
        return False
    return True


def export_one(cfg: dict, x: int, y: int, name: str, out_dir: str) -> int:
    """Exporta UNA gráfica: clic-derecho (x,y) → Export to CSV → Save As nombre."""
    from pywinauto import mouse
    app, win = _connect()
    _dismiss_dialogs(app)                    # cierra Save As colgado previo
    win.set_focus()
    time.sleep(0.3)
    # Ruta ABSOLUTA siempre: si out_dir es relativa (ej. 'csv') se ancla a la base
    # (cfg[rpa].base_dir, def C:\WM_wave). Si no, el Save As la interpreta relativa a
    # la carpeta que recuerde (p.ej. csvgb de un export previo) → 'Path does not exist'.
    outp = Path(out_dir)
    if not outp.is_absolute():
        base = (cfg.get("rpa", {}) or {}).get("base_dir") or r"C:\WM_wave"
        outp = Path(base) / out_dir
    outp.mkdir(parents=True, exist_ok=True)
    full = str(outp / f"{name}.csv")
    try:
        if outp.joinpath(f"{name}.csv").exists():
            outp.joinpath(f"{name}.csv").unlink()   # limpio para verificar
    except Exception:  # noqa: BLE001
        pass
    ok = False
    clicked_any = False
    # Si el right-click cae justo al borde del plot, el menú no sale. Reintenta
    # con pequeños desplazamientos hacia adentro (sirve para tiles al borde como
    # 6xd). ESC antes de cada intento cierra cualquier menú colgado.
    from pywinauto.keyboard import send_keys as _sk
    offsets = [(0, 0), (-12, -12), (12, 12), (0, -18), (-18, 0)]
    for intento, (dx, dy) in enumerate(offsets):
        if intento > 0:
            try:
                _sk("{ESC}")
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.2)
        mouse.right_click(coords=(x + dx, y + dy))
        time.sleep(0.7)
        clicked = _click_menuitem(EXPORT_MENU_TEXT, app=app)
        clicked_any = clicked_any or clicked
        if not clicked:
            continue
        time.sleep(2.0)
        ok = _save_as(app, full)
        if ok:
            break
    if not clicked_any:
        print("EXPORT %s: no hallé 'Export to CSV' en el menú" % name)
    time.sleep(1.2)
    exists = Path(full).exists()
    # SANIDAD: un Save As fallido o en hoja sin datos deja un CSV vacío/parcial.
    # Sin filas numéricas no es un export válido → borrar y marcar FAIL (reintento).
    if exists and not _csv_is_valid(full):
        try:
            Path(full).unlink()
        except Exception:  # noqa: BLE001
            pass
        exists = False
        print("EXPORT %s: archivo vacío/sin datos → FAIL (se reintenta), %s" % (name, full))
    # BLINDAJE ANTI-CRUCE: si las pestañas (Export CSV1/CSV2) quedaron en otro
    # orden, (x,y) cae en la hoja equivocada y el archivo tendría OTRO canal.
    # Leemos 'Point Name' del CSV y, si NO coincide con el nombre esperado,
    # BORRAMOS el archivo y marcamos FAIL → jamás se suben datos cruzados.
    crossed = False
    if exists:
        chan = _csv_point_name(full)
        if chan and not _channel_matches(name, chan):
            crossed = True
            try:
                Path(full).unlink()
            except Exception:  # noqa: BLE001
                pass
            exists = False
            print("EXPORT %s: *** CRUZADO *** el CSV era de '%s' (hoja/pestañas "
                  "en mal orden). Borrado, NO se sube." % (name, chan))
    print("EXPORT %s: menu=%s saveas=%s archivo=%s%s (%s)" % (
        name, clicked_any, ok, exists, " CRUZADO" if crossed else "", full))
    _grab_screen(r"C:\WM_wave\s1.png")
    if crossed:
        return 2          # señal de CRUCE → export_all aborta la hoja
    return 0 if exists else 1


def cropfile(src: str, name: str, x0: int, y0: int, x1: int, y1: int) -> int:
    """Recorta [x0:x1,y0:y1] de un PNG existente → templates/NAME.png.
    Sirve para plantillas de menús (el menú se cierra si se regraba)."""
    from PIL import Image
    img = Image.open(src)
    TPL_DIR.mkdir(parents=True, exist_ok=True)
    crop = img.crop((x0, y0, x1, y1))
    out = TPL_DIR / f"{name}.png"
    crop.save(str(out))
    print("CROPFILE %s [%d,%d,%d,%d] -> %s (%dx%d)" % (
        name, x0, y0, x1, y1, out, crop.width, crop.height))
    return 0


def _menu_click_by_template(name: str, thr: float = 0.72) -> bool:
    """Con el menú abierto: captura, halla la etiqueta del item por imagen y
    hace un click de MOUSE REAL en su centro (dispara el comando WPF; invoke UIA
    no lo hacía)."""
    from pywinauto import mouse
    tpl = TPL_DIR / f"{name}.png"
    if not tpl.exists():
        return False
    img = _grab()
    m = _find_template(img, tpl, thr)
    if m is not None and m[0] >= thr:
        _s, cx, cy = m
        mouse.click(coords=(cx, cy))
        return True
    return False


# Grilla 4x2 de la hoja "Export csv1" de System1 (coords de pantalla del CENTRO
# de cada gráfica). Fila1 = turbina, Fila2 = generador. Calibrado 1740x882.
DEFAULT_TILES = [
    {"name": "1yd", "x": 384, "y": 405},
    {"name": "1xd", "x": 742, "y": 405},
    {"name": "2yd", "x": 1100, "y": 405},
    {"name": "2xd", "x": 1458, "y": 405},
    {"name": "5yd", "x": 384, "y": 680},
    {"name": "5xd", "x": 742, "y": 680},
    {"name": "6yd", "x": 1100, "y": 680},
    {"name": "6xd", "x": 1458, "y": 680},
]


# Coord de pantalla (frame VM 1718x920) del CENTRO de la pestaña 'Export csv1'.
# Los tabs de plots de System1 son owner-drawn (WPF/canvas) y NO exponen texto
# por UIA, así que la activación va por coordenada, igual que las 8 tiles.
# ⚠️ FRÁGIL: la posición del tab cambia si se agregan/quitan/renombran hojas.
# Layout actual (2026-09-23, tabs 'Export csv1 | GearBox | Plot'):
#   Export csv1 → (272,165)   GearBox → (445,165)
# El cron pasa --sheet-xy explícito por hoja; este DEFAULT es solo fallback.
# (Pendiente: activar por PLANTILLA de imagen para que no dependa de la coord.)
DEFAULT_SHEET_XY = (272, 165)


def _activate_sheet(win, sheet_name: str, cfg: dict | None = None) -> bool:
    """Hace clic en la pestaña de plots (ej 'Export csv1') para GARANTIZAR que la
    hoja correcta esté activa antes de exportar.

    Por qué: alguien pudo dejar OTRA hoja abierta y encima (órbita, overview,
    Export csv2…). El RPA exporta por coordenada fija de la parrilla 4×2 de
    'Export csv1'; si está otra hoja, el clic-derecho cae en la gráfica
    equivocada y su menú NO tiene 'Export to CSV' → 0/8. Aquí buscamos el
    control por su TEXTO en el árbol UIA de System1 (robusto al tamaño de
    ventana) y lo clicamos. Fallback: coord de pantalla en cfg[rpa].sheet_xy.
    """
    if not sheet_name:
        return False
    target = sheet_name.strip().lower()
    try:
        cands = win.descendants()
    except Exception:  # noqa: BLE001
        cands = []
    best = None                       # (area, ctrl, rect) — el más chico = pestaña
    for c in cands:
        try:
            t = (c.window_text() or "").strip()
        except Exception:  # noqa: BLE001
            continue
        if not t:
            continue
        tl = t.lower()
        # exacto o 'Export csv1' contenido; NO matchea 'Export csv2'
        if tl == target or target in tl:
            try:
                rc = c.rectangle()
                if rc.width() <= 0 or rc.height() <= 0:
                    continue
            except Exception:  # noqa: BLE001
                continue
            area = rc.width() * rc.height()
            if best is None or area < best[0]:
                best = (area, c, rc)
    from pywinauto import mouse
    if best is not None:
        _area, ctrl, rc = best
        cx, cy = (rc.left + rc.right) // 2, (rc.top + rc.bottom) // 2
        clicked = False
        try:
            ctrl.click_input()
            clicked = True
        except Exception:  # noqa: BLE001
            try:
                mouse.click(coords=(cx, cy))
                clicked = True
            except Exception:  # noqa: BLE001
                clicked = False
        if clicked:
            time.sleep(1.2)            # deja que la hoja se dibuje
            log.info("pestaña '%s' activada @ (%d,%d)", sheet_name, cx, cy)
            print("SHEET '%s': activada @ (%d,%d)" % (sheet_name, cx, cy))
            return True
    # 2º camino: PLANTILLA de imagen de la pestaña (templates/tab_<hoja>.png,
    # capturar con --maketpl). Encuentra la pestaña esté donde esté → inmune a
    # que alguien (o el ⚡ Quick) corra las pestañas. Si la plantilla EXISTE pero
    # no aparece en pantalla, NO se clica a ciegas: mejor abortar que clicar en
    # la '×' de otra hoja o en el ⚡ y desordenar System1.
    slug = "tab_" + "".join(ch if ch.isalnum() else "_" for ch in target)
    if (TPL_DIR / f"{slug}.png").exists():
        if _menu_click_by_template(slug, thr=0.85):
            time.sleep(1.2)
            log.info("pestaña '%s' activada por plantilla %s", sheet_name, slug)
            print("SHEET '%s': activada por plantilla %s" % (sheet_name, slug))
            return True
        log.warning("pestaña '%s': plantilla %s NO encontrada → no clico a ciegas",
                    sheet_name, slug)
        print("SHEET '%s': plantilla %s NO encontrada, aborto (sin clic a ciegas)"
              % (sheet_name, slug))
        return False
    # fallback: coordenada de pantalla (config o default validado en vivo).
    # System1 no expone el tab por UIA, así que ESTE es el camino normal.
    xy = (cfg or {}).get("rpa", {}).get("sheet_xy") or DEFAULT_SHEET_XY
    try:
        mouse.click(coords=(int(xy[0]), int(xy[1])))
        time.sleep(1.2)
        log.info("pestaña '%s' activada por coord %s", sheet_name, tuple(xy))
        print("SHEET '%s': activada por coord %s" % (sheet_name, tuple(xy)))
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("no pude activar la pestaña '%s': %s", sheet_name, exc)
        print("SHEET '%s': NO activada (%s)" % (sheet_name, exc))
        return False


def nav_to_export(cfg: dict) -> int:
    """Clic por coordenada SGT300A(árbol) → Plots → Export CSV1. Deja System1
    parado en la hoja de export tras un arranque EN FRÍO: la base abre en la
    vista de inicio y la pestaña 'Export CSV1' no existe hasta seleccionar
    máquina + Plots, así que el --expall por sí solo no la encuentra. Coords en
    cfg[rpa] (nav_tree/nav_plots/nav_sheet), defaults del guest 1718×839."""
    from pywinauto import mouse
    rpa = (cfg or {}).get("rpa", {})
    nav_tree  = tuple(rpa.get("nav_tree",  [130, 128]))
    nav_plots = tuple(rpa.get("nav_plots", [555, 78]))
    nav_sheet = tuple(rpa.get("nav_sheet", [357, 116]))
    try:
        app, win = _connect()
        _dismiss_dialogs(app)        # cierra Shutdown Event Tracker / colgados
        win.set_focus()
    except Exception:  # noqa: BLE001
        pass
    time.sleep(1.0)
    try:
        mouse.click(coords=nav_tree);  time.sleep(1.5)
        mouse.click(coords=nav_plots); time.sleep(1.5)
        mouse.click(coords=nav_sheet); time.sleep(1.0)
        log.info("nav: SGT300A->Plots->Export CSV1 %s %s %s",
                 nav_tree, nav_plots, nav_sheet)
        print("NAV: SGT300A->Plots->Export CSV1 OK")
        return 0
    except Exception as exc:  # noqa: BLE001
        log.warning("nav falló: %s", exc)
        print("NAV: falló (%s)" % exc)
        return 1


def export_all(cfg: dict, out_dir: str, sheet: str | None = None,
               names: list | None = None, sheet_xy=None) -> int:
    """Exporta las 8 gráficas de la hoja (clic-derecho→Export→Save As) por
    coordenada fija. Sin árbol ni scroll.

    Antes de nada ACTIVA la hoja correcta ('Export csv1' por defecto) por si
    quedó otra encima — así el robot no depende de que un humano la deje abierta.

    - sheet: etiqueta humana de la hoja (para log; la activación es por coord).
    - sheet_xy: coord de pantalla del tab a clicar (para hojas distintas de la
      primera, ej. 'GearBox'). Si None usa DEFAULT_SHEET_XY/cfg.
    - names: 8 nombres de archivo que reemplazan los de DEFAULT_TILES (mismas
      posiciones de la parrilla 4×2). Para la 2ª hoja del gearbox.
    """
    rpa = cfg.get("rpa", {})
    sheet = sheet or rpa.get("sheet", "Export csv1")
    tiles = rpa.get("tiles", DEFAULT_TILES)
    if names:
        # reasigna nombres a las posiciones fijas de la parrilla (por orden)
        tiles = [{"x": DEFAULT_TILES[i]["x"], "y": DEFAULT_TILES[i]["y"],
                  "name": nm} for i, nm in enumerate(names[:len(DEFAULT_TILES)])]
    # coord de activación: explícita (sheet_xy) tiene prioridad
    if sheet_xy is not None:
        rpa = dict(rpa); rpa["sheet_xy"] = list(sheet_xy)
        cfg = dict(cfg); cfg["rpa"] = rpa
    # traer System1 al frente + activar la hoja de exportación
    try:
        app, win = _connect()
        _dismiss_dialogs(app)                 # cierra Save As colgado previo
        if sheet and not _activate_sheet(win, sheet, cfg):
            print("EXPORTALL: hoja '%s' no activable → aborto sin clicar "
                  "gráficas" % sheet)
            return 2
    except Exception as exc:  # noqa: BLE001
        log.warning("preparación de hoja falló: %s", exc)
    # Reintenta los canales FALLIDOS hasta 3 pasadas. Tras un reinicio System1
    # está FRÍO → el 1er Save As tarda más del timeout → ese canal falla y a
    # veces deja un diálogo trabado → cascada. Entre pasadas: cierra colgados,
    # reactiva la hoja y espera (calienta). Una pasada caliente recupera, igual
    # que correr a mano minutos después. Solo reexporta lo pendiente.
    status = {t["name"]: "FAIL" for t in tiles}

    # Posiciones X candidatas de la sub-pestaña de export. Si alguien arrastró la
    # pestaña (Export CSV1 ↔ CSV2 ↔ GearBox…), el robot cicla por TODAS hasta que
    # el canal probado coincida. Configurable: cfg[rpa].sheet_xy_candidates.
    # 2026-12-25: por defecto SIN candidatas. Ciclar posiciones a ciegas (272 =
    # botón ⚡ Quick, 445 = borde/'×' entre pestañas) desordenaba las hojas de
    # System1 y encadenaba cruces (BRG1/GB4 perdidos dic-2026). Ante un cruce se
    # ABORTA la hoja de inmediato; solo se cicla si cfg[rpa] lo pide explícito.
    # System1 INVIERTE el orden de las pestañas Export CSV1/CSV2 durante el
    # export (visto en vivo 25-dic). Por eso sí se prueban los CENTROS de las
    # dos pestañas de export (357 y 472 en el guest de SGT300B) — seguros, no
    # caen en la '×' ni en el ⚡. Nunca más 272/445.
    _cand_x = list(rpa.get("sheet_xy_candidates", [357, 472]))
    _cur0 = (cfg.get("rpa", {}) or {}).get("sheet_xy") or DEFAULT_SHEET_XY
    _tab_y = int(_cur0[1])
    # arranca por la coord actual; luego las candidatas que no sean esa
    _cx0 = int(_cur0[0])
    _candidates = [_cx0] + [cx for cx in _cand_x if abs(cx - _cx0) > 8]

    def _set_sheet_xy(xy):
        nonlocal cfg
        rr = dict(cfg.get("rpa", {})); rr["sheet_xy"] = list(xy)
        cfg = dict(cfg); cfg["rpa"] = rr

    flips = 0
    _cand_i = 0
    for attempt in range(3):
        pending = [t for t in tiles if status[t["name"]] != "OK"]
        if not pending:
            break
        if attempt > 0:
            try:
                app, win = _connect()
                _dismiss_dialogs(app)             # cierra Save As/menú colgado
                if sheet:
                    _activate_sheet(win, sheet, cfg)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(8.0)                       # deja calentar System1
            log.info("EXPORTALL: pasada %d, reintentando %d pendientes",
                     attempt + 1, len(pending))
        i = 0
        while i < len(pending):
            t = pending[i]
            rc = export_one(cfg, int(t["x"]), int(t["y"]), t["name"], out_dir)
            if rc == 0:
                status[t["name"]] = "OK"
                i += 1
            elif rc == 2:
                # CRUCE: la hoja activa no es la esperada (pestañas arrastradas).
                # AUTO-CORREGIR: probar la SIGUIENTE posición candidata de tab y
                # reintentar ESTE MISMO tile. Se ciclan TODAS las candidatas; si
                # ninguna coincide, abortar (sin subir nada cruzado — el blindaje
                # ya borró el CSV).
                _cand_i += 1
                if _cand_i >= len(_candidates):
                    print("EXPORTALL: *** CRUCE PERSISTENTE tras probar %d posiciones "
                          "de pestaña %s *** aborto hoja '%s' (sin datos cruzados). "
                          "Revisa el orden de las pestañas en System1." % (
                              len(_candidates), _candidates, sheet))
                    return 2
                flips += 1
                alt = (_candidates[_cand_i], _tab_y)
                _set_sheet_xy(alt)
                print("EXPORTALL: CRUCE en '%s' → pruebo pestaña en %s (candidata %d/%d) "
                      "y reintento." % (t["name"], alt, _cand_i + 1, len(_candidates)))
                try:
                    _dismiss_dialogs(app)
                    _activate_sheet(win, sheet, cfg)
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(1.0)
                # NO avanzar i: reintenta el mismo tile con la hoja ya corregida.
            else:
                i += 1          # fallo normal → lo recoge la siguiente pasada
            time.sleep(0.5)
    ok = sum(1 for v in status.values() if v == "OK")
    results = ["%s=%s" % (t["name"], status[t["name"]]) for t in tiles]
    print("EXPORTALL: %d/%d  [%s]" % (ok, len(tiles), " ".join(results)))
    return 0 if ok == len(tiles) else 1


def maketpl(cfg: dict, name: str, x0: int, y0: int, x1: int, y1: int) -> int:
    """Captura escritorio y recorta [x0:x1, y0:y1] como templates/NAME.png."""
    _connect()
    time.sleep(0.3)
    img = _grab_screen(r"C:\WM_wave\s1.png")   # también deja la full para ver
    TPL_DIR.mkdir(parents=True, exist_ok=True)
    crop = img.crop((x0, y0, x1, y1))
    out = TPL_DIR / f"{name}.png"
    crop.save(str(out))
    print("MAKETPL %s = [%d,%d,%d,%d] -> %s (%dx%d)" % (
        name, x0, y0, x1, y1, out, crop.width, crop.height))
    return 0


def findtpl(cfg: dict, name: str) -> int:
    """Busca templates/NAME.png en la pantalla actual; imprime score+centro."""
    _connect()
    time.sleep(0.3)
    img = _grab_screen(r"C:\WM_wave\s1.png")
    r = _find_template(img, TPL_DIR / f"{name}.png", thr=0.0)
    if r is None:
        print("FIND %s: plantilla ausente" % name)
        return 1
    score, cx, cy = r
    print("FIND %s: score=%.3f centro=(%d,%d)" % (name, score, cx, cy))
    return 0


def _select_by_template(win, cfg: dict, name: str,
                        thr: float = 0.78, max_iter: int = 44) -> bool:
    """Trae el nodo a la vista y lo clica, por búsqueda de imagen BIDIRECCIONAL.

    El wheel scroll de System1 es de dirección/monto inconsistente, así que no
    se asume ni tope ni dirección: en cada paso busca la etiqueta; si no está,
    scrollea; si la región del árbol NO cambió (llegó a un extremo), invierte la
    dirección. Así recorre todo el árbol y encuentra el nodo esté donde esté.
    """
    from pywinauto import mouse
    import numpy as np
    tx = int(cfg.get("rpa", {}).get("tree_x", 100))
    ty = int(cfg.get("rpa", {}).get("tree_y", 300))
    tree_w = int(cfg.get("rpa", {}).get("tree_w", 340))  # ancho panel árbol (px)
    r = win.rectangle()
    sx, sy = r.left + tx, r.top + ty
    tpl = TPL_DIR / f"{name}.png"
    sign = -1
    prev_tree = None
    for _i in range(max_iter):
        img = _grab()                    # memoria: NO tocar disco en el loop
        m = _find_template(img, tpl, thr)
        if m is not None and m[0] >= thr:
            score, cx, cy = m
            mouse.click(coords=(cx, cy))
            time.sleep(0.7)
            log.info("select %s: score=%.3f @ (%d,%d) iter=%d",
                     name, score, cx, cy, _i)
            return True
        tree_region = np.array(img)[:, :tree_w].copy()
        if prev_tree is not None and np.array_equal(tree_region, prev_tree):
            sign = -sign                 # árbol no se movió: extremo → invertir
            log.info("select %s: extremo, invierto dirección -> %d", name, sign)
        prev_tree = tree_region
        for _ in range(3):
            mouse.scroll(coords=(sx, sy), wheel_dist=sign)
            time.sleep(0.15)
        time.sleep(0.25)
    log.warning("select %s: NO encontrado tras %d iter", name, max_iter)
    return False


def keys_probe(cfg: dict, seq: str, out_png: str) -> int:
    """Enfoca el árbol (clic) y envía una secuencia de teclas; recaptura.

    Las teclas virtuales (HOME/DOWN/ENTER) no sufren el remapeo de layout del
    RDP anidado (eso solo afecta al TEXTO). Sirve para validar navegación por
    teclado del árbol: {HOME}{DOWN 9}{ENTER} debería seleccionar 2YD TURBINA NDE.
    """
    from pywinauto import mouse
    from pywinauto.keyboard import send_keys
    app, win = _connect()
    tx = int(cfg.get("rpa", {}).get("tree_x", 100))
    ty = int(cfg.get("rpa", {}).get("tree_y", 300))
    r = win.rectangle()
    mouse.click(coords=(r.left + tx, r.top + ty))   # foco al árbol
    time.sleep(0.4)
    send_keys(seq, pause=0.03)
    time.sleep(0.8)
    img = win.capture_as_image()
    p = Path(out_png)
    p.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(p))
    print("KEYS '%s' -> recaptura %s (%dx%d)" % (seq, p, img.width, img.height))
    return 0


def _setup_logging():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(LOG_DIR / "s1_rpa.log", encoding="utf-8")])


def open_welcome(cfg, db_name: str = "PAREX A", timeout: float = 3600.0) -> int:
    """Tras reiniciar: abre la base de System1 sin intervención. El diálogo de
    bienvenida es un HIJO de 'System 1' (Dialog 'Open Enterprise', base
    PRESELECCIONADA + botón 'Open'). Clica Open y REINTENTA: si el server aún
    inicializa, System1 muestra 'Error: Could not open selected enterprise' → se
    clica OK, se espera 30 s y se vuelve a Open, hasta que la base abre (o
    `timeout`). System1 + su server tardan varios minutos tras el boot."""
    from pywinauto import Application
    log.info("open_welcome: abriendo base (hasta %ds, reintenta si el server no "
             "está listo)...", int(timeout))
    end = time.time() + timeout
    while time.time() < end:
        try:
            app = Application(backend="uia").connect(
                title_re=".*System ?1.*", timeout=2)
            win = app.window(title_re=".*System ?1.*")
            dlg = win.child_window(title="Open Enterprise")
            if not dlg.exists(timeout=1):
                time.sleep(5)
                continue
            # Seleccionar la fila (best-effort; ya suele venir preseleccionada).
            try:
                row = dlg.child_window(title_re=f".*{db_name}.*")
                if row.exists(timeout=0.6):
                    row.click_input()
                    time.sleep(0.4)
            except Exception:  # noqa: BLE001
                pass
            # Clic en Open.
            clicked = False
            for t in ("Open", "&Open", "Abrir", "&Abrir"):
                try:
                    b = dlg.child_window(title=t, control_type="Button")
                    if b.exists(timeout=1):
                        b.click_input()
                        clicked = True
                        break
                except Exception:  # noqa: BLE001
                    continue
            if not clicked:
                time.sleep(5)
                continue
            # Tras Open: si el server aún inicializa sale 'Error: Could not open
            # selected enterprise' (modal, su OK es el botón POR DEFECTO). En vez
            # de cazar ese diálogo (se anida/parpadea), mandamos Enter cada ~1s
            # por 10s para cerrarlo apenas aparezca, y chequeamos si la base
            # abrió = el diálogo 'Open Enterprise' se cerró.
            from pywinauto.keyboard import send_keys as _sk
            opened = False
            for _ in range(10):
                time.sleep(1)
                try:
                    _sk("{ENTER}")
                except Exception:  # noqa: BLE001
                    pass
                try:
                    if not dlg.exists(timeout=0.5):
                        opened = True
                        break
                except Exception:  # noqa: BLE001
                    opened = True
                    break
            if opened:
                # Dejar System1 LISTO para el robot: navegar por COORDENADA
                # (los tabs/árbol son owner-drawn, no exponen UIA) →
                # clic SGT300A (árbol izq) → Plots (tab) → Export CSV1 (sub-tab).
                # Coords del guest 1718×839 (configurables en cfg[rpa]).
                try:
                    from pywinauto import mouse
                    rpa = (cfg or {}).get("rpa", {})
                    nav_tree  = tuple(rpa.get("nav_tree",  [130, 128]))
                    nav_plots = tuple(rpa.get("nav_plots", [555, 78]))
                    nav_sheet = tuple(rpa.get("nav_sheet", [357, 116]))
                    # Tras abrir la base, el ÁRBOL de máquinas tarda en poblar;
                    # un wait corto hacía que el clic al nodo cayera en vacío →
                    # System1 quedaba sin máquina/Plots. Esperar más + 2 pasadas
                    # (clics idempotentes) deja la VM lista al boot, sin manual.
                    time.sleep(10)
                    for _ in range(2):
                        mouse.click(coords=nav_tree);  time.sleep(2.0)
                        mouse.click(coords=nav_plots); time.sleep(2.0)
                        mouse.click(coords=nav_sheet); time.sleep(1.5)
                    log.info("open_welcome: navegado SGT300A->Plots->Export CSV1 "
                             "%s %s %s (2 pasadas)", nav_tree, nav_plots, nav_sheet)
                    print("OPENWELCOME: navegado a Export CSV1")
                except Exception:  # noqa: BLE001
                    pass
                log.info("open_welcome: base '%s' abierta OK", db_name)
                print("OPENWELCOME: base abierta (%s)" % db_name)
                return 0
            log.info("open_welcome: server aún inicializando → reintento en 30s")
            time.sleep(30)
            continue
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)
    log.warning("open_welcome: no se pudo abrir la base en %ds", int(timeout))
    print("OPENWELCOME: timeout (base no abrió)")
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Watermelon System1 RPA Exporter")
    ap.add_argument("--config")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--shot", metavar="PNG", nargs="?",
                    const=r"C:\WM_wave\s1.png",
                    help="captura la ventana de System1 a PNG y sale")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--rclick", nargs=2, type=int, metavar=("X", "Y"),
                    help="right-click en (X,Y) pantalla y volcar menú")
    ap.add_argument("--click", nargs=2, type=int, metavar=("X", "Y"),
                    help="left-click en (X,Y) pantalla y recapturar")
    ap.add_argument("--treetop", action="store_true",
                    help="scroll del árbol al tope + recaptura")
    ap.add_argument("--keys", metavar="SEQ",
                    help="clic al árbol + send_keys(SEQ) + recaptura")
    ap.add_argument("--pick", nargs=3, type=int, metavar=("DOWNTICKS", "X", "Y"),
                    help="topea árbol + baja N ticks + clic (X,Y) + recaptura")
    ap.add_argument("--maketpl", nargs=5,
                    metavar=("NAME", "X0", "Y0", "X1", "Y1"),
                    help="recorta la pantalla y guarda templates/NAME.png")
    ap.add_argument("--find", metavar="NAME",
                    help="busca templates/NAME.png en pantalla; imprime score")
    ap.add_argument("--seltest", metavar="NAME",
                    help="selecciona el nodo NAME por imagen + recaptura")
    ap.add_argument("--topshot", action="store_true",
                    help="satura scroll arriba (tope) + captura de escritorio")
    ap.add_argument("--grab", action="store_true",
                    help="solo captura de escritorio (sin interactuar)")
    ap.add_argument("--exp1", nargs=4, metavar=("X", "Y", "NAME", "OUTDIR"),
                    help="exporta UNA gráfica: right-click (X,Y)->CSV->NAME")
    ap.add_argument("--expall", metavar="OUTDIR",
                    help="exporta las 8 gráficas de la hoja a OUTDIR")
    ap.add_argument("--sheet", metavar="NAME", default=None,
                    help="pestaña de plots a activar antes de exportar "
                         "(def 'Export csv1'); a prueba de 'Export csv2'")
    ap.add_argument("--actsheet", metavar="NAME",
                    help="SOLO activa la pestaña NAME + screenshot (diagnóstico)")
    ap.add_argument("--sheet-xy", dest="sheet_xy", nargs=2, type=int,
                    metavar=("X", "Y"),
                    help="coord de pantalla del tab a clicar (ej. GearBox); "
                         "si falta usa DEFAULT_SHEET_XY (Export csv1)")
    ap.add_argument("--names", metavar="a,b,c,...",
                    help="8 nombres de archivo separados por coma que reemplazan "
                         "los de la parrilla (para la hoja GearBox)")
    ap.add_argument("--nav", action="store_true",
                    help="navega SGT300A(árbol)->Plots->Export CSV1 por coord "
                         "(cfg[rpa] nav_tree/nav_plots/nav_sheet). Deja System1 "
                         "listo para exportar tras un arranque en frío.")
    ap.add_argument("--openwelcome", nargs="?", const="PAREX A", metavar="DBNAME",
                    help="espera el diálogo Welcome de System1 y abre la base "
                         "(preseleccionada) → clic Open. Def 'PAREX A'. Para el "
                         "arranque de la VM (deja la base cargada sin intervención)")
    args = ap.parse_args(argv)
    _setup_logging()
    cfg = _load_cfg(args.config)
    if args.nav:
        return nav_to_export(cfg)
    if args.openwelcome is not None:
        return open_welcome(cfg, db_name=args.openwelcome)
    if args.shot:
        return shot(cfg, args.shot)
    if args.treetop:
        return treetop(cfg, r"C:\WM_wave\s1.png")
    if args.keys:
        return keys_probe(cfg, args.keys, r"C:\WM_wave\s1.png")
    if args.pick:
        return pick(cfg, args.pick[0], args.pick[1], args.pick[2],
                    r"C:\WM_wave\s1.png")
    if args.maketpl:
        n, x0, y0, x1, y1 = args.maketpl
        return maketpl(cfg, n, int(x0), int(y0), int(x1), int(y1))
    if args.find:
        return findtpl(cfg, args.find)
    if args.exp1:
        x, y, name, outd = args.exp1
        return export_one(cfg, int(x), int(y), name, outd)
    if args.actsheet:
        app, win = _connect()
        if args.sheet_xy:
            rpa = dict(cfg.get("rpa", {})); rpa["sheet_xy"] = list(args.sheet_xy)
            cfg = dict(cfg); cfg["rpa"] = rpa
        ok = _activate_sheet(win, args.actsheet, cfg)
        _grab_screen(r"C:\WM_wave\s1.png")
        print("ACTSHEET %s: %s" % (args.actsheet, "OK" if ok else "NO"))
        return 0 if ok else 1
    if args.expall:
        names = [s.strip() for s in args.names.split(",")] if args.names else None
        return export_all(cfg, args.expall, sheet=args.sheet, names=names,
                          sheet_xy=args.sheet_xy)
    if args.grab:
        _connect()
        img = _grab_screen(r"C:\WM_wave\s1.png")
        print("GRAB -> C:\\WM_wave\\s1.png (%dx%d)" % (img.width, img.height))
        return 0
    if args.topshot:
        app, win = _connect()
        tx = int(cfg.get("rpa", {}).get("tree_x", 100))
        ty = int(cfg.get("rpa", {}).get("tree_y", 300))
        _tree_scroll_top(win, tx, ty)
        img = _grab_screen(r"C:\WM_wave\s1.png")
        print("TOPSHOT -> C:\\WM_wave\\s1.png (%dx%d)" % (img.width, img.height))
        return 0
    if args.seltest:
        app, win = _connect()
        ok = _select_by_template(win, cfg, args.seltest)
        _grab_screen(r"C:\WM_wave\s1.png")
        print("SELTEST %s: %s" % (args.seltest, "OK" if ok else "NO"))
        return 0 if ok else 1
    if args.rclick:
        return rclick(cfg, args.rclick[0], args.rclick[1])
    if args.click:
        return click_probe(cfg, args.click[0], args.click[1],
                           r"C:\WM_wave\s1.png")
    if args.inspect:
        return inspect(cfg)
    if args.run:
        return run(cfg, dry=args.dry)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
