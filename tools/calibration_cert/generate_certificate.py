#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SIGA GROUP - Calibration Certificate generator (EN).

Produces a professional PDF + Excel calibration certificate from a single
CONFIG + DATA block. Built to reproduce the real recorded data of the source
certificate (Bently Nevada ADRE 408 DSPi, SIGA-FMT-128) in a clean, English,
ISO/IEC 17025-styled layout.

IMPORTANT (integrity):
- All measurement values below are transcribed verbatim from the real source
  certificate. Do NOT invent readings.
- Fields marked  # CONFIRM  are placeholders the issuer must verify before
  the certificate is signed/released (US address, calibration date, signers).

Usage:
    python3 generate_certificate.py
Outputs (next to this script, in ./out):
    SIGA_CalCert_<CERT_NO>_ADRE408.pdf
    SIGA_CalCert_<CERT_NO>_ADRE408.xlsx
"""

import os
import io
import json
import datetime as _dt

# ----------------------------------------------------------------------------
# CONFIG  --  edit these per equipment / per calibration event
# ----------------------------------------------------------------------------
CONFIG = {
    # --- Issuing laboratory (the American company = your own entity) ---------
    "issuer_name":     "SIGA GROUP",
    "issuer_legal":    "Servicios Integrales en Gestión de Activos S.A.S.",
    "issuer_office":   "Houston, Texas — U.S.A.",
    "issuer_addr":     "12246 Queenstone Blvd, Ste B, Houston, TX 77095",
    "issuer_addr2":    "Registered: Km 1.5 Vía Chía–Cajicá, Centro Empresarial NOU, Of. 501, Cundinamarca, Colombia",
    "issuer_contact":  "www.sigasas.com  ·  ehernandez@sigasas.com",

    # --- Certificate identity -----------------------------------------------
    "cert_no":         "AUTO",              # "AUTO" = auto consecutive; or set a fixed string to override
    "cert_prefix":     "SGA-US-CAL",        # certificate number prefix (US identity)
    "form_code":       "SIGA-FMT-128",
    "form_version":    "002",
    "page_of":         None,                                        # auto
    "issue_date":      "AUTO",     # "AUTO" = calibration date + issue_offset_days
    "issue_offset_days": 2,
    "cal_date":        "2026-05-21",     # confirmed by client
    "next_due":        "2027-05-21",     # confirmed by client (12 months)

    # --- Client --------------------------------------------------------------
    "client_name":     "Servicios Integrales en Gestión de Activos S.A.S.",
    "client_addr":     "Km 1.5 Vía Chía–Cajicá, Centro Empresarial NOU, Of. 501",
    "client_city":     "Cajicá, Cundinamarca — Colombia",

    # --- Unit under test -----------------------------------------------------
    "uut_desc":        "Portable Dynamic Signal Analyzer / Data Acquisition Instrument",
    "uut_maker":       "Bently Nevada",
    "uut_model":       "ADRE 408 DSPi",
    "uut_serial":      "12K027YU",
    "uut_firmware":    "Osv.3.5.9.4.0",
    "uut_channels":    "CH1–CH24, KPH1, KPH2, KPH3",

    # --- Reference / traceability -------------------------------------------
    "ref_std_maker":   "The Modal Shop",
    "ref_std_desc":    "Portable Vibration Calibrator",
    "ref_std_model":   "9110D",
    "ref_std_serial":  "11394",
    "ref_std_fw":      "7.1.0.0049",
    "ref_std_cert":    "PVC2-220912-0749",
    "ref_transducer":  "Bently Nevada 3300XL 5/8 mm Proximity Probe",
    "ref_trans_serial":"18I00LAX",
    "ref_sensitivity": "199.762 mV/mil",

    # --- Method / conditions -------------------------------------------------
    "procedure":       "ISO 16063-21 — Vibration calibration by comparison to a reference transducer",
    "method":          "Back-to-back comparison to a reference transducer",
    "freq_min_hz":     "10",
    "freq_max_hz":     "10 000",
    "cal_interval":    "12 months (annual)",
    "temp":            "72 °F (22 °C)",     # CONFIRM
    "humidity":        "64 % RH",           # CONFIRM
    "amp_unit":        "mil pk-pk",
    "accept_pct":      1.0,   # acceptance limit on deviation (%) for PASS logic

    # --- Signatures (real people who performed / approved the work) ----------
    "sig_cal_name":    "Wilson Calderón",                    # CONFIRM
    "sig_cal_role":    "Measuring & Control Engineer",
    "sig_app_name":    "Edwin Gil",                          # CONFIRM
    "sig_app_role":    "Machinery Diagnostics Engineer",
    "sig_cal_img":     None,   # optional path to a real signature PNG (overrides auto)
    "sig_app_img":     None,
    "auto_signatures": True,   # render a script-font e-signature for each signer
    "sig_cal_font":    "/System/Library/Fonts/Supplemental/Brush Script.ttf",
    "sig_app_font":    "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
}

NOTES = [
    "Results relate only to the item(s) calibrated.",
    "This certificate shall not be reproduced except in full, without the written approval of the issuing laboratory.",
    "Data tables are normalized to the starting point (-3 V DC nominal).",
    "Calibration performed with Portable Vibration Calibrator M/N 9110D, S/N 11394, firmware 7.1.0.0049.",
    "Back-to-back comparison per ISO 16063-21, ISO 10012 and ISO/IEC 17025 general requirements.",
    "The reported deviation is the difference between the channel reading and the reference amplitude, expressed as a percentage of full-scale reference.",
]

# ----------------------------------------------------------------------------
# DATA  --  transcribed verbatim from the source certificate
# Each channel: 'amp' sweep @ fixed 3600 Hz  and  'freq' sweep @ ~1 mil
# rows: (x, reference, channel, deviation_pct)
#   amp  x = reference amplitude target (mil pk-pk)
#   freq x = frequency (Hz)
# ----------------------------------------------------------------------------
def _amp(rows):
    return [("3600", r, c, d) for (r, c, d) in rows]

CHANNELS = {
    "CH1": {
        "amp": _amp([(1.00,1.07,0.05),(2.00,2.02,0.01),(3.00,3.06,0.04),(4.00,4.05,0.04),
                     (5.00,5.02,0.01),(6.00,6.01,0.01),(7.00,7.03,0.02),(8.00,8.02,0.01),
                     (9.00,9.03,0.02),(10.00,10.10,0.07)]),
        "freq": [("10",1.00,1.04,0.03),("30",1.00,1.04,0.03),("50",1.00,1.05,0.04),
                 ("70",1.00,1.03,0.02),("100",1.03,1.04,0.01),("120",1.00,1.05,0.04),
                 ("150",1.00,1.03,0.02),("180",1.00,1.06,0.04),("200",1.00,1.05,0.04),
                 ("250",1.00,1.05,0.04)],
    },
    "CH2": {
        "amp": _amp([(1.00,1.05,0.04),(2.00,2.02,0.01),(3.00,3.08,0.06),(4.00,4.06,0.04),
                     (5.00,5.02,0.01),(6.00,6.05,0.04),(7.00,7.09,0.06),(8.00,8.02,0.01),
                     (9.00,9.03,0.02),(10.00,10.10,0.07)]),
        "freq": [("10",1.00,1.05,0.04),("30",1.00,1.07,0.05),("50",1.00,1.05,0.04),
                 ("70",1.00,1.04,0.03),("100",1.00,1.05,0.04),("120",1.00,1.03,0.02),
                 ("150",1.00,1.04,0.03),("180",1.00,1.05,0.04),("200",1.00,1.05,0.04),
                 ("250",1.00,1.06,0.04)],
    },
    "CH3": {
        "amp": _amp([(1.00,1.05,0.04),(2.00,2.02,0.01),(3.00,3.08,0.06),(4.00,4.06,0.04),
                     (5.00,5.02,0.01),(6.00,6.05,0.04),(7.00,7.09,0.06),(8.00,8.02,0.01),
                     (9.00,9.03,0.02),(10.00,10.10,0.07)]),
        "freq": [("10",1.00,1.06,0.04),("30",1.00,1.05,0.04),("50",1.00,1.04,0.03),
                 ("70",1.00,1.05,0.04),("100",1.00,1.04,0.03),("120",1.00,1.07,0.05),
                 ("150",1.00,1.05,0.04),("180",1.00,1.04,0.03),("200",1.00,1.06,0.04),
                 ("250",1.00,1.04,0.03)],
    },
    "CH4": {
        "amp": _amp([(1.00,1.07,0.05),(2.00,2.08,0.06),(3.00,3.01,0.01),(4.00,4.01,0.01),
                     (5.00,5.01,0.01),(6.00,6.05,0.04),(7.00,7.02,0.01),(8.00,8.02,0.01),
                     (9.00,9.01,0.01),(10.00,10.20,0.14)]),
        "freq": [("10",1.00,1.06,0.04),("30",1.00,1.05,0.04),("50",1.00,1.05,0.04),
                 ("70",1.00,1.04,0.03),("100",1.00,1.05,0.04),("120",1.00,1.05,0.04),
                 ("150",1.00,1.04,0.03),("180",1.00,1.05,0.04),("200",1.00,1.06,0.04),
                 ("250",1.00,1.05,0.04)],
    },
    "CH5": {
        "amp": _amp([(1.00,1.04,0.03),(2.00,2.04,0.03),(3.00,3.03,0.02),(4.00,4.01,0.01),
                     (5.00,5.06,0.04),(6.00,6.06,0.04),(7.00,7.09,0.06),(8.00,8.02,0.01),
                     (9.00,9.08,0.06),(10.00,10.10,0.07)]),
        "freq": [("10",1.00,1.04,0.03),("30",1.00,1.03,0.02),("50",1.00,1.04,0.03),
                 ("70",1.00,1.05,0.04),("100",1.00,1.02,0.01),("120",1.00,1.04,0.03),
                 ("150",1.00,1.05,0.04),("180",1.00,1.05,0.04),("200",1.00,1.03,0.02),
                 ("250",1.00,1.02,0.01)],
    },
    "CH6": {
        "amp": _amp([(1.00,1.05,0.04),(2.00,2.04,0.03),(3.00,3.01,0.01),(4.00,4.10,0.07),
                     (5.00,5.08,0.06),(6.00,6.08,0.06),(7.00,7.08,0.06),(8.00,8.01,0.01),
                     (9.00,9.14,0.10),(10.00,10.20,0.14)]),
        "freq": [("10",1.00,1.05,0.04),("30",1.00,1.05,0.04),("50",1.00,1.05,0.04),
                 ("70",1.00,1.05,0.04),("100",1.00,1.04,0.03),("120",1.00,1.05,0.04),
                 ("150",1.00,1.05,0.04),("180",1.00,1.05,0.04),("200",1.00,1.05,0.04),
                 ("250",1.00,1.03,0.02)],
    },
    "CH7": {
        "amp": _amp([(1.00,1.09,0.06),(2.00,2.06,0.04),(3.00,3.07,0.05),(4.00,4.00,0.00),
                     (5.00,5.04,0.03),(6.00,6.03,0.02),(7.00,7.00,0.00),(8.00,8.09,0.06),
                     (9.00,9.02,0.01),(10.00,10.10,0.07)]),
        "freq": [("10",1.00,1.06,0.04),("30",1.00,1.03,0.02),("50",1.00,1.00,0.00),
                 ("70",1.00,1.03,0.02),("100",1.00,1.05,0.04),("120",1.00,1.04,0.03),
                 ("150",1.00,1.04,0.03),("180",1.00,1.05,0.04),("200",1.00,1.06,0.04),
                 ("250",1.00,1.03,0.02)],
    },
    "CH8": {
        "amp": _amp([(1.00,1.09,0.06),(2.00,2.06,0.04),(3.00,3.07,0.05),(4.00,4.00,0.00),
                     (5.00,5.04,0.03),(6.00,6.03,0.02),(7.00,7.00,0.00),(8.00,8.09,0.06),
                     (9.00,9.02,0.01),(10.00,10.10,0.07)]),
        "freq": [("10",1.00,1.06,0.04),("30",1.00,1.03,0.02),("50",1.00,1.00,0.00),
                 ("70",1.00,1.03,0.02),("100",1.00,1.05,0.04),("120",1.00,1.04,0.03),
                 ("150",1.00,1.04,0.03),("180",1.00,1.05,0.04),("200",1.00,1.06,0.04),
                 ("250",1.00,1.03,0.02)],
    },
}

KEYPHASOR = [
    ("100.00","100.00","0.00"),("1.00","1.00","0.00"),("500.00","500.00","0.00"),
    ("1000.00","1000.00","0.00"),("2000.00","2000.00","0.00"),("4000.00","4000.00","0.00"),
    ("5000.00","5000.00","0.00"),("8000.00","8000.00","0.00"),("10000.00","10001.00","0.71"),
]
KEYPHASORS = {"KPH1": KEYPHASOR, "KPH2": KEYPHASOR}

# ----------------------------------------------------------------------------
# Derived / helpers
# ----------------------------------------------------------------------------
def all_deviations():
    devs = []
    for ch in CHANNELS.values():
        devs += [r[3] for r in ch["amp"]] + [r[3] for r in ch["freq"]]
    for kp in KEYPHASORS.values():
        devs += [float(r[2]) for r in kp]
    return devs

def overall_result():
    mx = max(all_deviations())
    return ("PASS" if mx <= CONFIG["accept_pct"] else "REVIEW"), mx

def fmt_date(iso):
    try:
        return _dt.datetime.strptime(iso, "%Y-%m-%d").strftime("%B %d, %Y")
    except Exception:
        return iso

# ----------------------------------------------------------------------------
# Certificate number register (auto consecutive + audit log)
# ----------------------------------------------------------------------------
def resolve_issue_date():
    """Resolve issue_date; 'AUTO' -> calibration date + issue_offset_days."""
    iss = CONFIG.get("issue_date")
    if iss and str(iss).upper() != "AUTO":
        return iss
    try:
        base = _dt.datetime.strptime(CONFIG["cal_date"], "%Y-%m-%d")
        return (base + _dt.timedelta(days=int(CONFIG.get("issue_offset_days", 0)))).strftime("%Y-%m-%d")
    except Exception:
        return _dt.date.today().strftime("%Y-%m-%d")


def _registry_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "certificate_register.json")

def assign_cert_no():
    """Return the certificate number for the current CONFIG.
    - If CONFIG['cert_no'] is a fixed value (not 'AUTO'), use it verbatim.
    - Otherwise allocate the next consecutive for the calibration year, keyed by
      (UUT serial | calibration date) so regenerating the same certificate reuses
      its number instead of consuming a new one.
    """
    manual = CONFIG.get("cert_no")
    if manual and str(manual).upper() != "AUTO":
        return manual

    year = (CONFIG["cal_date"] or CONFIG["issue_date"])[:4]
    path = _registry_path()
    reg = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                reg = json.load(f)
        except Exception:
            reg = {}

    key = "%s|%s" % (CONFIG["uut_serial"], CONFIG["cal_date"])
    if key in reg:
        return reg[key]["cert_no"]

    seqs = [e.get("seq", 0) for e in reg.values() if e.get("year") == year]
    nxt = (max(seqs) + 1) if seqs else 1
    cert_no = "%s-%s-%04d" % (CONFIG["cert_prefix"], year, nxt)

    res, mx = overall_result()
    reg[key] = {
        "cert_no": cert_no, "seq": nxt, "year": year,
        "uut_model": CONFIG["uut_model"], "uut_serial": CONFIG["uut_serial"],
        "cal_date": CONFIG["cal_date"], "issued": CONFIG["issue_date"],
        "result": res, "max_deviation_pct": round(mx, 2),
        "assigned_at": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2, ensure_ascii=False)
    return cert_no

# ----------------------------------------------------------------------------
# Charts (matplotlib -> PNG bytes)
# ----------------------------------------------------------------------------
def make_signature(name, font_path, out_path, angle=-4):
    """Render a script-font e-signature PNG (transparent bg, ink-blue)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    if not (font_path and os.path.exists(font_path)):
        return None
    fp = FontProperties(fname=font_path, size=42)
    fig = plt.figure(figsize=(3.4, 1.05), dpi=200)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.text(0.02, 0.42, name, fontproperties=fp, color="#0B2A4A",
            rotation=angle, va="center", ha="left")
    fig.savefig(out_path, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_path


def _chart(xvals, yvals, xlabel, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.05, 1.65), dpi=200)
    ax.plot(xvals, yvals, color="#1F6FB2", lw=1.3, marker="o", ms=3,
            mfc="#12324F", mec="#12324F")
    ax.axhline(CONFIG["accept_pct"], color="#C0392B", lw=0.8, ls="--")
    ax.set_title(title, fontsize=6.5, color="#12324F", pad=3)
    ax.set_xlabel(xlabel, fontsize=6)
    ax.set_ylabel("Deviation (%)", fontsize=6)
    ax.tick_params(labelsize=5.5, length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#8895A3")
    ax.grid(True, lw=0.4, color="#E3E8EE")
    ax.set_ylim(bottom=0)
    fig.tight_layout(pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf

# ----------------------------------------------------------------------------
# PDF
# ----------------------------------------------------------------------------
def build_pdf(path):
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.units import inch, mm
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph,
                                    Spacer, Table, TableStyle, Image, PageBreak,
                                    KeepTogether, HRFlowable)

    NAVY  = colors.HexColor("#12324F")
    STEEL = colors.HexColor("#1F6FB2")
    LGREY = colors.HexColor("#EEF2F6")
    MGREY = colors.HexColor("#8895A3")
    RED   = colors.HexColor("#C0392B")
    GREEN = colors.HexColor("#1E8449")

    styles = getSampleStyleSheet()
    def S(name, **kw):
        base = kw.pop("parent", styles["Normal"])
        return ParagraphStyle(name, parent=base, **kw)

    st_title   = S("t", fontName="Helvetica-Bold", fontSize=19, textColor=NAVY, leading=21)
    st_sub     = S("s", fontName="Helvetica", fontSize=9, textColor=MGREY, leading=11)
    st_h       = S("h", fontName="Helvetica-Bold", fontSize=8.5, textColor=colors.white, leading=10)
    st_k       = S("k", fontName="Helvetica-Bold", fontSize=7.4, textColor=NAVY, leading=9)
    st_v       = S("v", fontName="Helvetica", fontSize=7.4, textColor=colors.black, leading=9)
    st_small   = S("sm", fontName="Helvetica", fontSize=6.8, textColor=colors.black, leading=8.5)
    st_note    = S("n", fontName="Helvetica", fontSize=7, textColor=colors.black, leading=9.5)
    st_chtitle = S("ch", fontName="Helvetica-Bold", fontSize=10, textColor=NAVY, leading=12)

    result, maxdev = overall_result()
    RES_COLOR = GREEN if result == "PASS" else RED

    # ---- page furniture ----
    def header_footer(canvas, doc):
        canvas.saveState()
        w, h = LETTER
        # top band
        canvas.setFillColor(NAVY)
        canvas.rect(0, h - 0.5*inch, w, 0.5*inch, fill=1, stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 11)
        canvas.drawString(0.6*inch, h - 0.33*inch, CONFIG["issuer_name"])
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#AFC4D8"))
        canvas.drawString(1.55*inch, h - 0.33*inch, "  ·  Calibration Laboratory  ·  " + CONFIG["issuer_office"])
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.white)
        canvas.drawRightString(w - 0.6*inch, h - 0.33*inch,
                               "Certificate No. " + CONFIG["cert_no"])
        # bottom
        canvas.setStrokeColor(MGREY)
        canvas.setLineWidth(0.5)
        canvas.line(0.6*inch, 0.5*inch, w - 0.6*inch, 0.5*inch)
        canvas.setFont("Helvetica", 6.5)
        canvas.setFillColor(MGREY)
        canvas.drawString(0.6*inch, 0.36*inch,
                          "Form %s  ·  Rev. %s  ·  Issued %s" %
                          (CONFIG["form_code"], CONFIG["form_version"], fmt_date(CONFIG["issue_date"])))
        canvas.drawCentredString(w/2, 0.36*inch,
                                 "This certificate relates only to the item(s) calibrated.")
        canvas.drawRightString(w - 0.6*inch, 0.36*inch, "Page %d" % doc.page)
        canvas.restoreState()

    doc = BaseDocTemplate(path, pagesize=LETTER,
                          leftMargin=0.6*inch, rightMargin=0.6*inch,
                          topMargin=0.72*inch, bottomMargin=0.62*inch,
                          title="SIGA GROUP Calibration Certificate %s" % CONFIG["cert_no"],
                          author=CONFIG["issuer_name"])
    frame = Frame(doc.leftMargin, doc.bottomMargin,
                  doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=header_footer)])

    E = []

    # ---------- COVER ----------
    E.append(Spacer(1, 6))
    E.append(Paragraph("CALIBRATION CERTIFICATE", st_title))
    E.append(Paragraph("Issued in accordance with the general requirements of "
                       "ISO/IEC 17025 · ISO 10012 · ISO 16063-21", st_sub))
    E.append(Spacer(1, 4))
    E.append(HRFlowable(width="100%", thickness=1.4, color=STEEL, spaceAfter=6))

    # certificate identity line (number + issue date)
    id_l = S("idl", fontName="Helvetica", fontSize=8.5, textColor=colors.black)
    id_r = S("idr", fontName="Helvetica", fontSize=8.5, textColor=colors.black, alignment=TA_RIGHT)
    idline = Table([[
        Paragraph("Certificate No.&nbsp;&nbsp;<font color='#12324F'><b>%s</b></font>" % CONFIG["cert_no"], id_l),
        Paragraph("Date of Issue:&nbsp;&nbsp;<font color='#12324F'><b>%s</b></font>" % fmt_date(CONFIG["issue_date"]), id_r),
    ]], colWidths=[doc.width*0.55, doc.width*0.45])
    idline.setStyle(TableStyle([
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("LEFTPADDING", (0,0), (-1,-1), 0),
        ("RIGHTPADDING", (0,0), (-1,-1), 0),
        ("TOPPADDING", (0,0), (-1,-1), 0),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
    ]))
    E.append(idline)

    def kv_table(title, pairs, colw=None):
        width = colw or doc.width
        data = [[Paragraph(title, st_h), ""]]
        for k, v in pairs:
            data.append([Paragraph(k, st_k), Paragraph(v, st_v)])
        t = Table(data, colWidths=[width*0.34, width*0.66])
        style = [
            ("SPAN", (0,0), (1,0)),
            ("BACKGROUND", (0,0), (-1,0), NAVY),
            ("VALIGN", (0,0), (-1,-1), "TOP"),
            ("LEFTPADDING", (0,0), (-1,-1), 6),
            ("RIGHTPADDING", (0,0), (-1,-1), 6),
            ("TOPPADDING", (0,0), (-1,-1), 2.6),
            ("BOTTOMPADDING", (0,0), (-1,-1), 2.6),
            ("TOPPADDING", (0,0), (-1,0), 3),
            ("BOTTOMPADDING", (0,0), (-1,0), 3),
            ("LINEBELOW", (0,1), (-1,-2), 0.3, LGREY),
            ("BOX", (0,0), (-1,-1), 0.6, MGREY),
        ]
        t.setStyle(TableStyle(style))
        return t

    half = doc.width/2 - 4

    left_block = kv_table("ISSUING LABORATORY", [
        ("Laboratory", CONFIG["issuer_name"] + " — " + CONFIG["issuer_legal"]),
        ("U.S. Office", CONFIG["issuer_office"]),
        ("Address", CONFIG["issuer_addr"]),
        ("Registered", CONFIG["issuer_addr2"]),
        ("Contact", CONFIG["issuer_contact"]),
    ], colw=half)

    right_block = kv_table("CLIENT", [
        ("Name", CONFIG["client_name"]),
        ("Address", CONFIG["client_addr"]),
        ("City / Country", CONFIG["client_city"]),
    ], colw=half)

    two = Table([[left_block, right_block]], colWidths=[half+4, half+4])
    two.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),
                             ("LEFTPADDING",(0,0),(-1,-1),0),
                             ("RIGHTPADDING",(0,0),(0,0),8)]))
    E.append(two)
    E.append(Spacer(1, 7))

    uut_block = kv_table("UNIT UNDER TEST", [
        ("Description", CONFIG["uut_desc"]),
        ("Manufacturer", CONFIG["uut_maker"]),
        ("Model", CONFIG["uut_model"]),
        ("Serial No.", CONFIG["uut_serial"]),
        ("Firmware", CONFIG["uut_firmware"]),
        ("Channels", CONFIG["uut_channels"]),
    ], colw=half)

    ref_block = kv_table("REFERENCE STANDARD & TRACEABILITY", [
        ("Reference standard", "%s %s (%s)" % (CONFIG["ref_std_maker"], CONFIG["ref_std_model"], CONFIG["ref_std_desc"])),
        ("Serial / Firmware", "%s / %s" % (CONFIG["ref_std_serial"], CONFIG["ref_std_fw"])),
        ("Std. cal. certificate", CONFIG["ref_std_cert"]),
        ("Reference transducer", CONFIG["ref_transducer"]),
        ("Transducer S/N", CONFIG["ref_trans_serial"]),
        ("Reference sensitivity", CONFIG["ref_sensitivity"]),
    ], colw=half)

    two2 = Table([[uut_block, ref_block]], colWidths=[half+4, half+4])
    two2.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),
                              ("LEFTPADDING",(0,0),(-1,-1),0),
                              ("RIGHTPADDING",(0,0),(0,0),8)]))
    E.append(two2)
    E.append(Spacer(1, 7))

    cond_block = kv_table("METHOD, PROCEDURE & CONDITIONS", [
        ("Procedure", CONFIG["procedure"]),
        ("Method", CONFIG["method"]),
        ("Frequency range", "%s Hz to %s Hz" % (CONFIG["freq_min_hz"], CONFIG["freq_max_hz"])),
        ("Ambient temperature", CONFIG["temp"]),
        ("Relative humidity", CONFIG["humidity"]),
        ("Date of calibration", fmt_date(CONFIG["cal_date"])),
        ("Recommended next due", fmt_date(CONFIG["next_due"])),
    ])
    E.append(cond_block)
    E.append(Spacer(1, 8))

    # result banner
    res_tbl = Table([[
        Paragraph("<b>OVERALL RESULT</b>", S("rl", fontName="Helvetica-Bold", fontSize=9, textColor=colors.white)),
        Paragraph("<b>%s</b>" % result, S("rr", fontName="Helvetica-Bold", fontSize=13, textColor=colors.white)),
        Paragraph("Max. observed deviation: <b>%.2f %%</b>  (acceptance ≤ %.2f %%)" % (maxdev, CONFIG["accept_pct"]),
                  S("rx", fontName="Helvetica", fontSize=8, textColor=colors.white)),
    ]], colWidths=[doc.width*0.22, doc.width*0.18, doc.width*0.60])
    res_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), RES_COLOR),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("LEFTPADDING", (0,0), (-1,-1), 8),
        ("TOPPADDING", (0,0), (-1,-1), 6),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
    ]))
    E.append(res_tbl)
    E.append(Spacer(1, 6))

    # calibration validity strip (prominent dates)
    def vcell(label, value, accent=NAVY):
        return [Paragraph(label, S("vl", fontName="Helvetica-Bold", fontSize=6.8,
                                   textColor=MGREY, alignment=TA_CENTER)),
                Spacer(1, 2),
                Paragraph("<b>%s</b>" % value, S("vv", fontName="Helvetica-Bold", fontSize=11,
                                                 textColor=accent, alignment=TA_CENTER))]
    third = doc.width/3
    valid = Table([[
        vcell("DATE OF CALIBRATION", fmt_date(CONFIG["cal_date"])),
        vcell("CALIBRATION INTERVAL", CONFIG["cal_interval"]),
        vcell("NEXT CALIBRATION DUE", fmt_date(CONFIG["next_due"]), accent=STEEL),
    ]], colWidths=[third, third, third])
    valid.setStyle(TableStyle([
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING", (0,0), (-1,-1), 7),
        ("BOTTOMPADDING", (0,0), (-1,-1), 7),
        ("BOX", (0,0), (-1,-1), 0.8, MGREY),
        ("LINEAFTER", (0,0), (-2,-1), 0.6, LGREY),
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#F5F8FB")),
    ]))
    E.append(valid)

    E.append(PageBreak())

    # ---------- RESULTS ----------
    def result_table(rows, xhead, amp=True):
        head = [Paragraph(xhead, st_k),
                Paragraph("Reference<br/>(%s)" % CONFIG["amp_unit"], st_k),
                Paragraph("Channel<br/>(%s)" % CONFIG["amp_unit"], st_k),
                Paragraph("Deviation<br/>(%)", st_k)]
        data = [head]
        for r in rows:
            if amp:
                _, ref, chn, dev = r
                data.append([str(r[0]), "%.2f" % ref, "%.2f" % chn, "%.2f" % dev])
            else:
                x, ref, chn, dev = r
                data.append([str(x), "%.2f" % ref, "%.2f" % chn, "%.2f" % dev])
        t = Table(data, colWidths=[half*0.28, half*0.24, half*0.24, half*0.24])
        style = [
            ("BACKGROUND", (0,0), (-1,0), STEEL),
            ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("FONTNAME", (0,1), (-1,-1), "Helvetica"),
            ("FONTSIZE", (0,1), (-1,-1), 7),
            ("ALIGN", (0,0), (-1,-1), "CENTER"),
            ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
            ("TOPPADDING", (0,0), (-1,-1), 2),
            ("BOTTOMPADDING", (0,0), (-1,-1), 2),
            ("BOX", (0,0), (-1,-1), 0.5, MGREY),
            ("LINEBELOW", (0,0), (-1,0), 0.5, NAVY),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, LGREY]),
        ]
        # flag out-of-tolerance deviations
        for i, r in enumerate(rows, start=1):
            if float(r[3]) > CONFIG["accept_pct"]:
                style.append(("TEXTCOLOR", (3,i), (3,i), RED))
                style.append(("FONTNAME", (3,i), (3,i), "Helvetica-Bold"))
        t.setStyle(TableStyle(style))
        return t

    def channel_block(name, ch):
        # header
        hdr = Table([[Paragraph("RESULTS — %s" % name, st_chtitle),
                      Paragraph("Sensitivity / amplitude & frequency response", st_sub)]],
                    colWidths=[doc.width*0.4, doc.width*0.6])
        hdr.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"BOTTOM"),
                                 ("LINEBELOW",(0,0),(-1,-1),1.0,STEEL),
                                 ("BOTTOMPADDING",(0,0),(-1,-1),3)]))
        # tables
        t_amp  = result_table(ch["amp"], "Freq (Hz)", amp=True)
        t_freq = result_table(ch["freq"], "Freq (Hz)", amp=False)
        lab_amp = Paragraph("<b>A. Amplitude linearity @ 3600 Hz</b>", st_small)
        lab_frq = Paragraph("<b>B. Frequency response @ 1.00 %s</b>" % CONFIG["amp_unit"], st_small)
        left = Table([[lab_amp],[t_amp]], colWidths=[half])
        right = Table([[lab_frq],[t_freq]], colWidths=[half])
        for tt in (left, right):
            tt.setStyle(TableStyle([("BOTTOMPADDING",(0,0),(0,0),3),
                                    ("TOPPADDING",(0,0),(0,0),0),
                                    ("LEFTPADDING",(0,0),(-1,-1),0)]))
        pair = Table([[left, right]], colWidths=[half+4, half+4])
        pair.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),
                                  ("LEFTPADDING",(0,0),(-1,-1),0),
                                  ("RIGHTPADDING",(0,0),(0,0),8)]))
        # charts row
        c1 = _chart([r[1] for r in ch["amp"]], [r[3] for r in ch["amp"]],
                    "Reference amplitude (mil pk-pk)", "%s — amplitude deviation" % name)
        c2 = _chart([float(r[0]) for r in ch["freq"]], [r[3] for r in ch["freq"]],
                    "Frequency (Hz)", "%s — frequency deviation" % name)
        img1 = Image(c1, width=half, height=half*0.54)
        img2 = Image(c2, width=half, height=half*0.54)
        charts = Table([[img1, img2]], colWidths=[half+4, half+4])
        charts.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),
                                    ("LEFTPADDING",(0,0),(-1,-1),0),
                                    ("RIGHTPADDING",(0,0),(0,0),8),
                                    ("TOPPADDING",(0,0),(-1,-1),3)]))
        return KeepTogether([hdr, Spacer(1,4), pair, charts, Spacer(1,10)])

    ch_items = list(CHANNELS.items())
    for idx, (name, ch) in enumerate(ch_items):
        E.append(channel_block(name, ch))
        if idx % 2 == 1 and idx != len(ch_items) - 1:
            E.append(PageBreak())

    E.append(PageBreak())

    # Keyphasors
    def kph_block(name, rows):
        hdr = Table([[Paragraph("RESULTS — %s (Speed / Keyphasor)" % name, st_chtitle)]],
                    colWidths=[doc.width])
        hdr.setStyle(TableStyle([("LINEBELOW",(0,0),(-1,-1),1.0,STEEL),
                                 ("BOTTOMPADDING",(0,0),(-1,-1),3)]))
        data = [[Paragraph("Reference KPH (rpm)", st_k),
                 Paragraph("Channel KPH (rpm)", st_k),
                 Paragraph("Deviation (%)", st_k)]]
        for ref, chn, dev in rows:
            data.append([ref, chn, dev])
        t = Table(data, colWidths=[doc.width*0.33]*3)
        style = [("BACKGROUND",(0,0),(-1,0),STEEL),("TEXTCOLOR",(0,0),(-1,0),colors.white),
                 ("FONTNAME",(0,1),(-1,-1),"Helvetica"),("FONTSIZE",(0,1),(-1,-1),7.5),
                 ("ALIGN",(0,0),(-1,-1),"CENTER"),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                 ("TOPPADDING",(0,0),(-1,-1),2.5),("BOTTOMPADDING",(0,0),(-1,-1),2.5),
                 ("BOX",(0,0),(-1,-1),0.5,MGREY),
                 ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white, LGREY])]
        t.setStyle(TableStyle(style))
        return KeepTogether([hdr, Spacer(1,4), t, Spacer(1,10)])

    for name, rows in KEYPHASORS.items():
        E.append(kph_block(name, rows))

    E.append(Spacer(1, 6))

    # ---------- NOTES & SIGNATURES ----------
    note_hdr = Table([[Paragraph("NOTES", st_h)]], colWidths=[doc.width])
    note_hdr.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),NAVY),
                                  ("LEFTPADDING",(0,0),(-1,-1),6),
                                  ("TOPPADDING",(0,0),(-1,-1),3),
                                  ("BOTTOMPADDING",(0,0),(-1,-1),3)]))
    E.append(note_hdr)
    for i, n in enumerate(NOTES, 1):
        E.append(Paragraph("%d.&nbsp;&nbsp;%s" % (i, n), st_note))
    E.append(Spacer(1, 16))

    def sig_cell(role_label, name, role, img):
        items = []
        if img and os.path.exists(img):
            items.append(Image(img, width=1.7*inch, height=0.55*inch))
        else:
            items.append(Spacer(1, 0.5*inch))
        items.append(HRFlowable(width="80%", thickness=0.8, color=NAVY, spaceBefore=2, spaceAfter=3))
        items.append(Paragraph("<b>%s</b>" % name, S("sn", fontName="Helvetica-Bold", fontSize=9, textColor=NAVY)))
        items.append(Paragraph(role, S("sr", fontName="Helvetica", fontSize=7.5, textColor=colors.black)))
        items.append(Paragraph(role_label, S("sl", fontName="Helvetica-Oblique", fontSize=7, textColor=MGREY)))
        items.append(Paragraph("Date: %s" % fmt_date(CONFIG["cal_date"]), st_small))
        return items

    sig = Table([[sig_cell("Calibrated by", CONFIG["sig_cal_name"], CONFIG["sig_cal_role"], CONFIG["sig_cal_img"]),
                  sig_cell("Approved by",   CONFIG["sig_app_name"], CONFIG["sig_app_role"], CONFIG["sig_app_img"])]],
                colWidths=[doc.width/2, doc.width/2])
    sig.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),
                             ("LEFTPADDING",(0,0),(-1,-1),10),
                             ("TOPPADDING",(0,0),(-1,-1),6)]))
    E.append(sig)
    E.append(Spacer(1, 10))
    E.append(Paragraph("— End of certificate —",
                       S("end", fontName="Helvetica-Oblique", fontSize=7.5,
                         textColor=MGREY, alignment=TA_CENTER)))

    doc.build(E)
    return path

# ----------------------------------------------------------------------------
# Excel
# ----------------------------------------------------------------------------
def build_xlsx(path):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    NAVY = "12324F"; STEEL = "1F6FB2"; LGREY = "EEF2F6"; RED = "C0392B"
    wb = Workbook()

    thin = Side(style="thin", color="8895A3")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    hfont = Font(bold=True, color="FFFFFF", size=9)
    kfont = Font(bold=True, color=NAVY, size=9)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    left = Alignment(horizontal="left", vertical="center", wrap_text=True)

    # ---- Cover sheet ----
    ws = wb.active
    ws.title = "Certificate"
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 42
    ws.column_dimensions["C"].width = 4
    ws.column_dimensions["D"].width = 26
    ws.column_dimensions["E"].width = 42

    def title_row(r, text):
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=5)
        c = ws.cell(r, 1, text)
        c.font = Font(bold=True, color="FFFFFF", size=12)
        c.alignment = left
        for col in range(1, 6):
            ws.cell(r, col).fill = PatternFill("solid", fgColor=NAVY)
        ws.row_dimensions[r].height = 22

    def band(r, text, col1=1, col2=5):
        ws.merge_cells(start_row=r, start_column=col1, end_row=r, end_column=col2)
        c = ws.cell(r, col1, text)
        c.font = hfont; c.alignment = left
        for col in range(col1, col2+1):
            ws.cell(r, col).fill = PatternFill("solid", fgColor=STEEL)

    def kv(r, k, v, kc=1, vc=2):
        a = ws.cell(r, kc, k); a.font = kfont; a.alignment = left; a.border = border
        b = ws.cell(r, vc, v); b.alignment = left; b.border = border
        b.font = Font(size=9)

    r = 1
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=5)
    c = ws.cell(r, 1, "%s — CALIBRATION CERTIFICATE" % CONFIG["issuer_name"])
    c.font = Font(bold=True, size=16, color=NAVY); c.alignment = left
    ws.row_dimensions[r].height = 26
    r += 1
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=5)
    c = ws.cell(r, 1, "ISO/IEC 17025 · ISO 10012 · ISO 16063-21    |    Certificate No. %s    |    Form %s  Rev. %s" %
                (CONFIG["cert_no"], CONFIG["form_code"], CONFIG["form_version"]))
    c.font = Font(size=9, color="8895A3"); c.alignment = left
    r += 2

    band(r, "ISSUING LABORATORY", 1, 2); band(r, "CLIENT", 4, 5); r += 1
    lab = [("Laboratory", CONFIG["issuer_name"]),
           ("Legal name", CONFIG["issuer_legal"]),
           ("U.S. Office", CONFIG["issuer_office"]),
           ("Address", CONFIG["issuer_addr"]),
           ("Contact", CONFIG["issuer_contact"])]
    cli = [("Name", CONFIG["client_name"]),
           ("Address", CONFIG["client_addr"]),
           ("City / Country", CONFIG["client_city"]),
           ("Date of issue", fmt_date(CONFIG["issue_date"])),
           ("Date of calibration", fmt_date(CONFIG["cal_date"]))]
    for i in range(max(len(lab), len(cli))):
        if i < len(lab): kv(r, lab[i][0], lab[i][1], 1, 2)
        if i < len(cli): kv(r, cli[i][0], cli[i][1], 4, 5)
        r += 1
    r += 1

    band(r, "UNIT UNDER TEST", 1, 2); band(r, "REFERENCE STANDARD & TRACEABILITY", 4, 5); r += 1
    uut = [("Description", CONFIG["uut_desc"]),("Manufacturer", CONFIG["uut_maker"]),
           ("Model", CONFIG["uut_model"]),("Serial No.", CONFIG["uut_serial"]),
           ("Firmware", CONFIG["uut_firmware"]),("Channels", CONFIG["uut_channels"])]
    ref = [("Reference standard", "%s %s" % (CONFIG["ref_std_maker"], CONFIG["ref_std_model"])),
           ("Serial / Firmware", "%s / %s" % (CONFIG["ref_std_serial"], CONFIG["ref_std_fw"])),
           ("Std cal certificate", CONFIG["ref_std_cert"]),
           ("Reference transducer", CONFIG["ref_transducer"]),
           ("Transducer S/N", CONFIG["ref_trans_serial"]),
           ("Reference sensitivity", CONFIG["ref_sensitivity"])]
    for i in range(max(len(uut), len(ref))):
        if i < len(uut): kv(r, uut[i][0], uut[i][1], 1, 2)
        if i < len(ref): kv(r, ref[i][0], ref[i][1], 4, 5)
        r += 1
    r += 1

    band(r, "METHOD, PROCEDURE & CONDITIONS", 1, 5); r += 1
    cond = [("Procedure", CONFIG["procedure"]),("Method", CONFIG["method"]),
            ("Frequency range", "%s Hz to %s Hz" % (CONFIG["freq_min_hz"], CONFIG["freq_max_hz"])),
            ("Ambient temperature", CONFIG["temp"]),("Relative humidity", CONFIG["humidity"]),
            ("Recommended next due", fmt_date(CONFIG["next_due"]))]
    for k, v in cond:
        kv(r, k, v, 1, 2)
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=5)
        r += 1
    r += 1

    result, maxdev = overall_result()
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=5)
    c = ws.cell(r, 1, "OVERALL RESULT:  %s     (max deviation %.2f %%, acceptance ≤ %.2f %%)" %
                (result, maxdev, CONFIG["accept_pct"]))
    c.font = Font(bold=True, size=12, color="FFFFFF")
    fill = "1E8449" if result == "PASS" else RED
    for col in range(1, 6):
        ws.cell(r, col).fill = PatternFill("solid", fgColor=fill)
    ws.row_dimensions[r].height = 22
    r += 2

    band(r, "SIGNATURES", 1, 5); r += 1
    kv(r, "Calibrated by", "%s — %s" % (CONFIG["sig_cal_name"], CONFIG["sig_cal_role"]), 1, 2)
    ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=5); r += 1
    kv(r, "Approved by", "%s — %s" % (CONFIG["sig_app_name"], CONFIG["sig_app_role"]), 1, 2)
    ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=5); r += 2

    band(r, "NOTES", 1, 5); r += 1
    for i, n in enumerate(NOTES, 1):
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=5)
        c = ws.cell(r, 1, "%d. %s" % (i, n)); c.font = Font(size=8); c.alignment = left
        r += 1

    # ---- Results sheet ----
    wr = wb.create_sheet("Results")
    wr.sheet_view.showGridLines = False
    headers = ["Channel", "Test", "X (Freq Hz / Amp)", "Reference", "Channel reading", "Deviation (%)", "In tolerance"]
    widths = [10, 26, 18, 14, 16, 14, 14]
    for i, (h, w) in enumerate(zip(headers, widths), 1):
        cell = wr.cell(1, i, h); cell.font = hfont; cell.alignment = center
        cell.fill = PatternFill("solid", fgColor=NAVY); cell.border = border
        wr.column_dimensions[get_column_letter(i)].width = w
    rr = 2
    def put(ch, test, x, ref, chn, dev):
        vals = [ch, test, x, ref, chn, dev, ("YES" if float(dev) <= CONFIG["accept_pct"] else "NO")]
        for i, v in enumerate(vals, 1):
            cell = wr.cell(rr, i, v)
            cell.border = border; cell.font = Font(size=9)
            cell.alignment = center if i != 2 else left
            if i == 6 and float(dev) > CONFIG["accept_pct"]:
                cell.font = Font(size=9, bold=True, color=RED)
            if i == 7 and v == "NO":
                cell.font = Font(size=9, bold=True, color=RED)
        if rr % 2 == 0:
            for i in range(1, 8):
                if wr.cell(rr, i).fill.fgColor.rgb in (None, "00000000"):
                    wr.cell(rr, i).fill = PatternFill("solid", fgColor=LGREY)
    for name, ch in CHANNELS.items():
        for r0 in ch["amp"]:
            put(name, "Amplitude linearity @ 3600 Hz", r0[0], "%.2f" % r0[1], "%.2f" % r0[2], "%.2f" % r0[3]); rr += 1
        for r0 in ch["freq"]:
            put(name, "Frequency response @ 1.00 mil", r0[0], "%.2f" % r0[1], "%.2f" % r0[2], "%.2f" % r0[3]); rr += 1
    for name, rows in KEYPHASORS.items():
        for ref, chn, dev in rows:
            put(name, "Speed / Keyphasor (rpm)", "", ref, chn, dev); rr += 1
    wr.freeze_panes = "A2"

    wb.save(path)
    return path

# ----------------------------------------------------------------------------
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    outdir = os.path.join(here, "out")
    os.makedirs(outdir, exist_ok=True)
    CONFIG["issue_date"] = resolve_issue_date()   # AUTO -> cal_date + offset
    CONFIG["cert_no"] = assign_cert_no()   # resolve AUTO -> consecutive
    if CONFIG.get("auto_signatures"):
        if not CONFIG.get("sig_cal_img"):
            CONFIG["sig_cal_img"] = make_signature(
                CONFIG["sig_cal_name"], CONFIG["sig_cal_font"],
                os.path.join(outdir, "sig_cal.png"), angle=-4)
        if not CONFIG.get("sig_app_img"):
            CONFIG["sig_app_img"] = make_signature(
                CONFIG["sig_app_name"], CONFIG["sig_app_font"],
                os.path.join(outdir, "sig_app.png"), angle=3)
    base = "SIGA_CalCert_%s_ADRE408" % CONFIG["cert_no"].replace("/", "-")
    pdf = os.path.join(outdir, base + ".pdf")
    xlsx = os.path.join(outdir, base + ".xlsx")
    build_pdf(pdf)
    build_xlsx(xlsx)
    res, mx = overall_result()
    print("PDF :", pdf)
    print("XLSX:", xlsx)
    print("Result:", res, "| max deviation %.2f%%" % mx)

if __name__ == "__main__":
    main()
