"""
pages/02_Remote_Monitoring.py — RETIRADO (2026-12-01)
=====================================================

Remote Monitoring quedó cubierto por los módulos que ya existen:

  · Configuración de la máquina  → Machines
  · Adquisición en vivo (NI)     → app de campo Watermelon Rotordynamics (maletín)
  · Análisis de las capturas     → Rotodinámica → «Mediciones Watermelon»
  · Monitoreo continuo           → Live Monitoring

Fuera del menú. Esta página solo redirige a Rotodinámica para que los enlaces
viejos no queden rotos. La lógica histórica sigue en core/remote_monitoring/ui.py.
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Watermelon System | Rotodinámica", page_icon="🍉", layout="wide")

from core.auth import require_login  # noqa: E402

require_login()
st.session_state["an_src2"] = "Mediciones Watermelon"
try:
    st.switch_page("pages/02_Analysis.py")
except Exception:  # noqa: BLE001
    st.info("Remote Monitoring se unificó en **Rotodinámica → Mediciones Watermelon**.")
    st.page_link("pages/02_Analysis.py", label="Abrir Rotodinámica →")
