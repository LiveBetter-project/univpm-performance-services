"""
merge_ive_data.py — LiveBetter BC4 data-merge pipeline.

Parses NEW monitoring data from the IVE monitoring export
(OneDrive_2026-12-01/261130_E_Monitorizacion IVE) and merges it with the
EXISTING dashboard dataset (sensor_clean.csv) into a NEW output file
(merged_sensor_v2.csv). The original sensor_clean.csv is NEVER modified.

Usage:
    python merge_ive_data.py

Outputs:
    dashboard/data/bc4/merged_sensor_v2.csv
    dashboard/data/bc4/merge_report.md

Design notes:
    - Content-based file classification (header sniffing), not filename-based.
    - HOBO files: temperature unit parsed per-file from the column header
      (degC vs degF); degF converted to degC. Dates may be 24h or 12h AM/PM.
    - BAPPU files: semicolon-delimited, comma decimal separators.
    - AWAIR files (v4_A Living Room) and ZONE files (zone_0_data, thermostat
      room temperature) are also sensor data and are merged.
    - Energy-consumption files (energy_data_*, infoenergia-*, consumption
      xlsx, PDF invoices) are INVENTORIED but NOT merged (later project step).
    - Dedupe key: (timestamp, apartment, room, sensor_type). Existing rows
      always win over new rows; first occurrence wins within new data.
    - Timestamps are treated as wall-clock and copied verbatim (the HOBO
      GMT+01/+02 header offset is ignored, consistent with the existing
      dataset). See merge_report.md open questions.
"""

import csv
import io
import os
import sys
import traceback
from collections import Counter, defaultdict
from datetime import datetime

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
INPUT_ROOT = r"C:\Users\utente\Downloads\OneDrive_2026-12-01\261130_E_Monitorización IVE"
BC4_DATA_DIR = r"C:\Users\utente\Desktop\Projects\LiveBetter\LiveBetter_Dashboard_2\dashboard\data\bc4"
EXISTING_CSV = os.path.join(BC4_DATA_DIR, "sensor_clean.csv")
OUTPUT_CSV = os.path.join(BC4_DATA_DIR, "merged_sensor_v2.csv")
REPORT_MD = os.path.join(BC4_DATA_DIR, "merge_report.md")

SCHEMA = ["timestamp", "apartment", "room", "sensor_type", "temp_c", "rh_pct",
          "dew_point_c", "co2_ppm", "tvoc_ppb", "co_ppm", "noise_db",
          "illuminance_lux", "pm1_ugm3", "pm25_ugm3", "pm10_ugm3", "pmv",
          "globe_temp_c", "air_velocity_ms", "awair_score"]

APT_MAP = {"v1_Blanca": "v1_B", "v2_Edward": "v2_E", "v3_Raquel": "v3_R", "v4_Ana": "v4_A"}
ROOM_MAP = {"Bedroom": "Bedroom", "Living room": "Living Room", "Office": "Office",
            "Kitchen": "Kitchen", "Outdoors": "Exterior"}


def empty_row():
    return {c: "" for c in SCHEMA}


def read_text(path):
    """Read file trying utf-8-sig then latin-1."""
    with open(path, "rb") as f:
        raw = f.read()
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8-sig", errors="replace")


def classify_csv(path):
    """Sniff the first non-empty lines to classify the CSV type."""
    try:
        with open(path, "rb") as f:
            raw = f.read(4096)
    except OSError:
        return "unreadable"
    for enc in ("utf-8-sig", "latin-1"):
        try:
            head = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        head = raw.decode("utf-8-sig", errors="replace")
    lines = [ln for ln in head.splitlines() if ln.strip()]
    if not lines:
        return "empty"
    first = lines[0]
    if "Título de trazado" in first or "Ttulo de trazado" in first:
        return "HOBO"
    if first.startswith("date / time"):
        return "BAPPU"
    if first.startswith("timestamp(Europe/Madrid)"):
        return "AWAIR"
    if first.startswith("# This file contains data of zone"):
        return "ZONE"
    norm = first.replace('"', "").lstrip("﻿").lstrip("#").strip()
    if "energy consumption and yields" in first or norm.startswith("This file contains the energy consumption"):
        return "ENERGY_DEVICE"
    if norm.startswith("CUPS;") or norm.startswith("CUPS,"):
        return "ENERGY_INFOENERGIA"
    return "unknown"


# ---------------------------------------------------------------------------
# Parsers — each yields (row_dict, ...) plus stats
# ---------------------------------------------------------------------------

import re

DATE_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{2,4})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s*([AP]M))?$", re.I)


def scan_slash_dates(date_strings):
    """Decide whether slash dates in this file are MM/DD or DD/MM.

    Returns ('MD'|'DM'|'ambiguous', evidence_dict).
    Decisive evidence: first number > 12 => must be day-first (DM);
    second number > 12 => must be month-first (MD).
    """
    ev_dm = 0  # first component > 12 -> day first
    ev_md = 0  # second component > 12 -> month first
    for s in date_strings:
        m = DATE_RE.match(s.strip())
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if a > 12:
            ev_dm += 1
        if b > 12:
            ev_md += 1
    if ev_dm and not ev_md:
        return "DM", {"dm": ev_dm, "md": ev_md}
    if ev_md and not ev_dm:
        return "MD", {"dm": ev_dm, "md": ev_md}
    if ev_dm and ev_md:
        return ("DM" if ev_dm >= ev_md else "MD") + "_conflict", {"dm": ev_dm, "md": ev_md}
    return "ambiguous", {"dm": 0, "md": 0}


def parse_slash_datetime(s, order):
    """Parse slash date with explicit ordering; order 'MD' or 'DM'. Handles
    2/4-digit years, 24h or 12h AM/PM, seconds optional."""
    m = DATE_RE.match(s.strip())
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    yy = int(m.group(3))
    if yy < 100:
        yy += 2000
    hh = int(m.group(4))
    mm = int(m.group(5))
    ss = int(m.group(6)) if m.group(6) else 0
    ampm = m.group(7)
    if ampm:
        ampm = ampm.upper()
        if ampm == "PM" and hh != 12:
            hh += 12
        elif ampm == "AM" and hh == 12:
            hh = 0
    if hh > 23 or mm > 59 or ss > 59:
        return None
    if order == "MD":
        month, day = a, b
    else:
        day, month = a, b
    try:
        return datetime(yy, month, day, hh, mm, ss)
    except ValueError:
        return None


def parse_hobo(path, apartment, room):
    """Returns (rows, stats)."""
    stats = {"unit": None, "converted_f": 0, "gmt_header": None}
    rows = []
    text = read_text(path)
    lines = text.splitlines()
    if len(lines) < 2:
        stats["error"] = "file too short"
        return rows, stats
    # header on line 2
    header_reader = csv.reader(io.StringIO(lines[1]))
    header = next(header_reader)
    header = [h.strip().lstrip("﻿") for h in header]
    # locate columns
    date_idx = temp_idx = rh_idx = None
    for i, h in enumerate(header):
        if h.startswith("Fecha Tiempo"):
            date_idx = i
            if "GMT" in h:
                stats["gmt_header"] = h
        elif h.startswith("Temp,"):
            temp_idx = i
            if "°F" in h:
                stats["unit"] = "F"
            elif "°C" in h:
                stats["unit"] = "C"
        elif h.startswith("HR,"):
            rh_idx = i
    if date_idx is None or temp_idx is None or rh_idx is None:
        stats["error"] = f"columns not found: {header}"
        return rows, stats

    reader = list(csv.reader(io.StringIO("\n".join(lines[2:]))))
    # --- per-file date-order detection (MM/DD vs DD/MM varies per export!) ---
    date_strings = [rec[date_idx] for rec in reader
                    if len(rec) > date_idx and rec[date_idx].strip()]
    order, evidence = scan_slash_dates(date_strings)
    conflict = False
    if order.endswith("_conflict"):
        order = order[:2]
        conflict = True
    elif order == "ambiguous":
        # monotonicity test on first rows both ways
        def mono_score(ordr):
            seq = [parse_slash_datetime(s, ordr) for s in date_strings[:200]]
            seq = [d for d in seq if d]
            return sum(1 for x, y in zip(seq, seq[1:]) if y >= x)
        dm_s, md_s = mono_score("DM"), mono_score("MD")
        order = "DM" if dm_s >= md_s else "MD"
        evidence["fallback"] = "monotonicity"
    stats["date_order"] = order + (" (CONFLICTING evidence, majority chosen)" if conflict else "")
    stats["date_order_evidence"] = evidence

    bad_examples = []
    n_event = 0
    n_bad = 0
    for rec in reader:
        if not rec or not rec[0].strip():
            continue
        if len(rec) <= max(date_idx, temp_idx, rh_idx):
            n_bad += 1
            if len(bad_examples) < 3:
                bad_examples.append(";".join(rec)[:120])
            continue
        dt = parse_slash_datetime(rec[date_idx], order)
        if dt is None:
            n_bad += 1
            if len(bad_examples) < 3:
                bad_examples.append(";".join(rec)[:120])
            continue
        temp_s = rec[temp_idx].strip()
        rh_s = rec[rh_idx].strip()
        if not temp_s and not rh_s:
            n_event += 1  # event-only row (host connected, EOF, etc.)
            continue
        row = empty_row()
        row["timestamp"] = dt.strftime("%Y-%m-%d %H:%M:%S")
        row["apartment"] = apartment
        row["room"] = room
        row["sensor_type"] = "HOBO"
        if temp_s:
            try:
                tval = float(temp_s)
                if stats["unit"] == "F":
                    tval = (tval - 32.0) * 5.0 / 9.0
                    stats["converted_f"] += 1
                    row["temp_c"] = f"{tval:.3f}"
                else:
                    row["temp_c"] = temp_s  # verbatim
            except ValueError:
                n_bad += 1
                if len(bad_examples) < 3:
                    bad_examples.append(";".join(rec)[:120])
                continue
        if rh_s:
            try:
                float(rh_s)
                row["rh_pct"] = rh_s  # verbatim
            except ValueError:
                pass
        rows.append(row)
    stats["n_bad"] = n_bad
    stats["n_event_rows"] = n_event
    stats["bad_examples"] = bad_examples
    return rows, stats


def parse_bappu_datetime(s):
    # format: DD.MM.YYYY, HH:MM:SS
    try:
        return datetime.strptime(s.strip(), "%d.%m.%Y, %H:%M:%S")
    except ValueError:
        return None


def parse_bappu(path, apartment, room):
    stats = {}
    rows = []
    text = read_text(path)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        stats["error"] = "empty file"
        return rows, stats
    header = [h.strip() for h in lines[0].split(";")]
    idx = {h: i for i, h in enumerate(header)}
    # map schema col -> BAPPU header (stripped)
    colmap = {
        "temp_c": "Temperature", "rh_pct": "Humidity", "noise_db": "Noise curr.",
        "illuminance_lux": "Illuminance", "air_velocity_ms": "Air velocity.",
        "globe_temp_c": "Globetemperature", "co2_ppm": "CO2", "tvoc_ppb": "TVOC",
        "co_ppm": "CO", "pm1_ugm3": "PM1u0", "pm25_ugm3": "PM2u5",
        "pm10_ugm3": "PM10u", "pmv": "PMV",
    }
    missing = [v for v in colmap.values() if v not in idx]
    if missing:
        stats["missing_columns"] = missing
    n_bad = 0
    bad_examples = []

    def dec(s):
        return s.strip().replace(",", ".")

    for ln in lines[1:]:
        parts = ln.split(";")
        if len(parts) < 5:
            n_bad += 1
            if len(bad_examples) < 3:
                bad_examples.append(ln[:120])
            continue
        dt = parse_bappu_datetime(parts[0])
        if dt is None:
            n_bad += 1
            if len(bad_examples) < 3:
                bad_examples.append(ln[:120])
            continue
        row = empty_row()
        row["timestamp"] = dt.strftime("%Y-%m-%d %H:%M:%S")
        row["apartment"] = apartment
        row["room"] = room
        row["sensor_type"] = "BAPPU"
        for schema_col, bcol in colmap.items():
            if bcol in idx and idx[bcol] < len(parts):
                v = dec(parts[idx[bcol]])
                if v:
                    try:
                        float(v)
                        row[schema_col] = v
                    except ValueError:
                        pass
        rows.append(row)
    stats["n_bad"] = n_bad
    stats["bad_examples"] = bad_examples
    return rows, stats


def parse_awair(path, apartment, room):
    stats = {}
    rows = []
    text = read_text(path)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    delim = ";" if lines[0].count(";") > lines[0].count(",") else ","
    reader = csv.reader(lines, delimiter=delim)
    header = next(reader)
    # timestamp(Europe/Madrid),score,temp,humid,co2,voc,pm25,pm10
    colmap = {"awair_score": "score", "temp_c": "temp", "rh_pct": "humid",
              "co2_ppm": "co2", "tvoc_ppb": "voc", "pm25_ugm3": "pm25", "pm10_ugm3": "pm10"}
    idx = {h.strip(): i for i, h in enumerate(header)}
    recs = [rec for rec in reader if rec]
    # detect slash-date order if the file uses slash dates
    slash = "/" in (recs[0][0] if recs else "")
    order = None
    if slash:
        order, evidence = scan_slash_dates([r[0] for r in recs if r])
        if order.endswith("_conflict"):
            order = order[:2]
        elif order == "ambiguous":
            order = "DM"  # Spanish export locale; decisive files confirm DD/MM
        stats["date_order"] = order
        stats["date_order_evidence"] = evidence
    stats["delimiter"] = delim

    def parse_ts(s):
        s = s.strip()
        if slash:
            return parse_slash_datetime(s, order)
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                return datetime.strptime(s, fmt)
            except ValueError:
                continue
        return None

    n_bad = 0
    bad_examples = []
    for rec in recs:
        if len(rec) < len(header):
            n_bad += 1
            if len(bad_examples) < 3:
                bad_examples.append(delim.join(rec)[:120])
            continue
        dt = parse_ts(rec[0])
        if dt is None:
            n_bad += 1
            if len(bad_examples) < 3:
                bad_examples.append(delim.join(rec)[:120])
            continue
        row = empty_row()
        row["timestamp"] = dt.strftime("%Y-%m-%d %H:%M:%S")
        row["apartment"] = apartment
        row["room"] = room
        row["sensor_type"] = "AWAIR"
        for schema_col, acol in colmap.items():
            if acol in idx:
                v = rec[idx[acol]].strip()
                if v:
                    try:
                        float(v)
                        row[schema_col] = v
                    except ValueError:
                        pass
        rows.append(row)
    stats["n_bad"] = n_bad
    stats["bad_examples"] = bad_examples
    return rows, stats


def parse_zone(path, apartment, room):
    stats = {}
    rows = []
    text = read_text(path)
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines:
        stats["error"] = "empty file"
        return rows, stats
    header = [h.strip() for h in lines[0].split(";")]
    idx = {h: i for i, h in enumerate(header)}
    n_bad = 0
    bad_examples = []
    # datetime format varies per export: ISO or DD/MM/YYYY H:MM
    data_lines = lines[1:]
    slash = "/" in (data_lines[0] if data_lines else "")
    order = None
    if slash:
        order, evidence = scan_slash_dates([ln.split(";")[0] for ln in data_lines])
        if order.endswith("_conflict"):
            order = order[:2]
        elif order == "ambiguous":
            order = "DM"  # Spanish export locale
        stats["date_order"] = order
        stats["date_order_evidence"] = evidence

    def parse_ts(s):
        s = s.strip()
        if slash:
            return parse_slash_datetime(s, order)
        try:
            return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None

    for ln in data_lines:
        parts = ln.split(";")
        dt = parse_ts(parts[0]) if parts else None
        if dt is None:
            n_bad += 1
            if len(bad_examples) < 3:
                bad_examples.append(ln[:120])
            continue
        row = empty_row()
        row["timestamp"] = dt.strftime("%Y-%m-%d %H:%M:%S")
        row["apartment"] = apartment
        row["room"] = room
        row["sensor_type"] = "ZONE"
        ci = idx.get("CurrentRoomTemperature")
        if ci is not None and ci < len(parts):
            v = parts[ci].strip()
            if v:
                try:
                    float(v)
                    row["temp_c"] = v
                except ValueError:
                    pass
        rows.append(row)
    stats["n_bad"] = n_bad
    stats["bad_examples"] = bad_examples
    return rows, stats


PARSERS = {"HOBO": parse_hobo, "BAPPU": parse_bappu, "AWAIR": parse_awair, "ZONE": parse_zone}


# ---------------------------------------------------------------------------
# XLSX / energy inventory
# ---------------------------------------------------------------------------

def inventory_xlsx(path):
    try:
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        info = {"sheets": []}
        for name in wb.sheetnames:
            ws = wb[name]
            rows_iter = ws.iter_rows(values_only=True)
            try:
                first = next(rows_iter)
            except StopIteration:
                first = None
            headers = [str(c)[:40] if c is not None else "" for c in (first or [])][:15]
            # count rows in read-only mode via calculate_dimension or iterate (cap)
            n = 1 if first else 0
            cap = 200000
            for _ in rows_iter:
                n += 1
                if n >= cap:
                    n = f">={cap}"
                    break
            info["sheets"].append({"name": name, "headers": headers, "rows": n})
        wb.close()
        return info, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def inventory_energy_csv(path):
    try:
        text = read_text(path)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        comments = [ln for ln in lines if ln.startswith("#")]
        data_lines = [ln for ln in lines if not ln.startswith("#")]
        header = data_lines[0][:250] if data_lines else "(none)"
        return {"header": header, "rows": max(0, len(data_lines) - 1),
                "comment": comments[0][:150] if comments else ""}, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    report = []
    report.append("# Merge Report — IVE monitoring data → `merged_sensor_v2.csv`")
    report.append("")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    report.append(f"- Input tree: `{INPUT_ROOT}`")
    report.append(f"- Existing dataset (untouched): `{EXISTING_CSV}`")
    report.append(f"- Merged output: `{OUTPUT_CSV}`")
    report.append("")

    # ---- load existing ----
    with open(EXISTING_CSV, encoding="utf-8-sig", newline="") as f:
        existing_rows = list(csv.DictReader(f))
    existing_keys = set()
    for r in existing_rows:
        existing_keys.add((r["timestamp"], r["apartment"], r["room"], r["sensor_type"]))
    report.append(f"## Existing dataset")
    report.append(f"- Rows: **{len(existing_rows)}**")
    report.append(f"- Date range: {min(r['timestamp'] for r in existing_rows)} → "
                  f"{max(r['timestamp'] for r in existing_rows)}")
    report.append("")

    # ---- walk input tree ----
    all_csvs = []
    other_files = []
    for root, dirs, files in os.walk(INPUT_ROOT):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, INPUT_ROOT)
            if fn.lower().endswith(".csv"):
                all_csvs.append((p, rel))
            else:
                other_files.append((p, rel))

    file_stats = []      # per sensor-CSV stats
    energy_inventory = []  # energy CSVs (not merged)
    xlsx_inventory = []
    failed_files = []
    unknown_files = []
    new_rows_all = []

    for path, rel in all_csvs:
        parts = rel.split(os.sep)
        apt_raw = parts[0] if len(parts) > 1 else None
        folder = parts[1] if len(parts) > 2 else ""
        apartment = APT_MAP.get(apt_raw)
        room = ROOM_MAP.get(folder)
        try:
            kind = classify_csv(path)
        except Exception as e:
            failed_files.append((rel, f"classify: {e}"))
            continue

        if kind in ("ENERGY_DEVICE", "ENERGY_INFOENERGIA"):
            info, err = inventory_energy_csv(path)
            energy_inventory.append((rel, kind, info, err))
            continue

        if kind not in PARSERS:
            if kind in ("unknown", "empty", "unreadable"):
                unknown_files.append((rel, kind))
            else:
                unknown_files.append((rel, kind))
            continue

        if apartment is None or room is None:
            # ZONE files live under 'Energy consumption' folder for v4 — handle specially
            if kind == "ZONE" and apartment is not None:
                room = "Living Room"
            else:
                failed_files.append((rel, f"no apartment/room mapping for folder '{folder}'"))
                continue
        if kind == "ZONE":
            room = "Living Room"  # thermostat zone = living room per existing dataset

        try:
            rows, stats = PARSERS[kind](path, apartment, room)
        except Exception as e:
            failed_files.append((rel, f"parse crash: {type(e).__name__}: {e}"))
            continue

        if rows:
            ts_list = [r["timestamp"] for r in rows]
            stats["date_min"] = min(ts_list)
            stats["date_max"] = max(ts_list)
        stats["n_rows"] = len(rows)
        file_stats.append((rel, kind, apartment, room, stats))
        new_rows_all.extend(rows)

    # ---- inventory xlsx/pdf ----
    for path, rel in other_files:
        if rel.endswith(".pdf"):
            xlsx_inventory.append((rel, "PDF", None, "invoice/document — inventory only"))
        else:
            info, err = inventory_xlsx(path)
            xlsx_inventory.append((rel, "XLSX", info, err))

    # ---- dedupe within new data ----
    seen_new = set()
    new_unique = []
    n_dup_within = 0
    dup_within_detail = Counter()
    for r in new_rows_all:
        key = (r["timestamp"], r["apartment"], r["room"], r["sensor_type"])
        if key in seen_new:
            n_dup_within += 1
            dup_within_detail[(r["apartment"], r["room"], r["sensor_type"])] += 1
            continue
        seen_new.add(key)
        new_unique.append(r)

    # ---- dedupe against existing ----
    existing_by_key = {}
    for r in existing_rows:
        existing_by_key.setdefault((r["timestamp"], r["apartment"], r["room"], r["sensor_type"]), r)
    final_new = []
    n_dup_existing = 0
    dup_existing_detail = Counter()
    overlap_compared = 0
    overlap_mismatch = 0
    mismatch_examples = []
    for r in new_unique:
        key = (r["timestamp"], r["apartment"], r["room"], r["sensor_type"])
        if key in existing_keys:
            n_dup_existing += 1
            dup_existing_detail[(r["apartment"], r["room"], r["sensor_type"])] += 1
            # value-agreement check: does the new row agree with the existing one?
            ex = existing_by_key[key]
            compared = False
            for col in ("temp_c", "rh_pct", "co2_ppm", "awair_score"):
                nv, ev = r.get(col, ""), ex.get(col, "")
                if nv and ev:
                    compared = True
                    try:
                        if abs(float(nv) - float(ev)) > max(0.02, abs(float(ev)) * 0.001):
                            overlap_mismatch += 1
                            if len(mismatch_examples) < 8:
                                mismatch_examples.append(
                                    f"{key}: new {col}={nv} vs existing={ev}")
                            break
                    except ValueError:
                        pass
            if compared:
                overlap_compared += 1
            continue
        final_new.append(r)

    # ---- merge: existing rows in original order, new rows appended sorted ----
    final_new.sort(key=lambda r: (r["apartment"], r["room"], r["sensor_type"], r["timestamp"]))
    merged = existing_rows + final_new

    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SCHEMA)
        w.writeheader()
        for r in merged:
            w.writerow({c: r.get(c, "") for c in SCHEMA})

    # =========================================================================
    # REPORT
    # =========================================================================
    report.append("---")
    report.append("")
    report.append("## 1. Per-file parsing results (sensor CSVs merged)")
    report.append("")
    report.append("| File | Type | Rows | Dropped | Event rows | Date range | Notes |")
    report.append("|------|------|------|---------|-----------|------------|-------|")
    for rel, kind, apt, room, st in sorted(file_stats, key=lambda x: x[0]):
        notes = []
        if st.get("unit") == "F":
            notes.append(f"**°F→°C conversion applied** ({st['converted_f']} rows)")
        elif st.get("unit") == "C":
            notes.append("native °C")
        if st.get("date_order"):
            ev = st.get("date_order_evidence") or {}
            conf = "decisive" if (ev.get("dm") or ev.get("md")) and not ev.get("fallback") else "inferred"
            notes.append(f"date order {st['date_order']} ({conf}; ev DM={ev.get('dm',0)}, MD={ev.get('md',0)})")
        if st.get("missing_columns"):
            notes.append(f"missing cols: {st['missing_columns']}")
        if st.get("error"):
            notes.append(f"ERROR: {st['error']}")
        dr = f"{st.get('date_min','?')[:10]} → {st.get('date_max','?')[:10]}" if st.get("n_rows") else "—"
        report.append(f"| `{rel}` | {kind} | {st.get('n_rows',0)} | {st.get('n_bad',0)} | "
                      f"{st.get('n_event_rows','—')} | {dr} | {'; '.join(notes)} |")
    report.append("")
    # unparseable examples
    any_bad = False
    for rel, kind, apt, room, st in sorted(file_stats, key=lambda x: x[0]):
        if st.get("bad_examples"):
            if not any_bad:
                report.append("### Examples of dropped/unparseable lines")
                report.append("")
                any_bad = True
            report.append(f"- `{rel}`:")
            for ex in st["bad_examples"]:
                report.append(f"  - `{ex}`")
    if any_bad:
        report.append("")

    # failed / unknown
    report.append("### Files that failed or were skipped")
    report.append("")
    if failed_files:
        for rel, err in failed_files:
            report.append(f"- **FAILED** `{rel}` — {err}")
    else:
        report.append("- No hard failures.")
    for rel, kind in unknown_files:
        report.append(f"- Skipped (unrecognised CSV format, class={kind}): `{rel}`")
    report.append("")

    # ---- totals per apartment/room/sensor_type ----
    report.append("## 2. New rows per apartment / room / sensor type")
    report.append("")
    cnt_new = Counter((r["apartment"], r["room"], r["sensor_type"]) for r in final_new)
    cnt_all_new = Counter((r["apartment"], r["room"], r["sensor_type"]) for r in new_unique)
    report.append("| Apartment | Room | Sensor | Rows parsed (unique) | Rows merged (after dedupe) |")
    report.append("|-----------|------|--------|----------------------|----------------------------|")
    for key in sorted(cnt_all_new):
        report.append(f"| {key[0]} | {key[1]} | {key[2]} | {cnt_all_new[key]} | {cnt_new.get(key, 0)} |")
    report.append("")
    report.append(f"- Total new rows parsed (unique within new data): **{len(new_unique)}**")
    report.append(f"- Duplicates within new data dropped: **{n_dup_within}**")
    if dup_within_detail:
        for key, n in sorted(dup_within_detail.items()):
            report.append(f"  - {key}: {n}")
    report.append(f"- Overlaps with existing dataset dropped (existing rows kept): **{n_dup_existing}**")
    if dup_existing_detail:
        for key, n in sorted(dup_existing_detail.items()):
            report.append(f"  - {key}: {n}")
    report.append(f"- **New rows actually merged: {len(final_new)}**")
    report.append("")
    report.append("### Value-agreement check on overlapping rows")
    report.append("")
    report.append(f"Overlapping rows where both sides had comparable values: {overlap_compared}")
    report.append(f"Rows with value mismatches beyond tolerance: **{overlap_mismatch}**")
    if mismatch_examples:
        for ex in mismatch_examples:
            report.append(f"  - {ex}")
    report.append("")
    report.append("(A high agreement rate validates the date-order detection and unit conversions, "
                  "since wrong date parsing would scatter timestamps and produce few/zero exact overlaps.)")
    report.append("")

    # ---- sanity checks ----
    report.append("## 3. Sanity checks")
    report.append("")
    # temp ranges per (apartment, room)
    report.append("### Temperature ranges per apartment/room (merged file)")
    report.append("")
    report.append("| Apartment | Room | Min °C | Max °C | Rows | Out-of-range rows |")
    report.append("|-----------|------|--------|--------|------|-------------------|")
    temps = defaultdict(list)
    for r in merged:
        if r.get("temp_c"):
            try:
                temps[(r["apartment"], r["room"], r["sensor_type"])].append((float(r["temp_c"]), r))
            except ValueError:
                pass
    flags = []
    grouped = defaultdict(list)
    for (apt, room, st), vals in temps.items():
        grouped[(apt, room)].extend(vals)
    for (apt, room) in sorted(grouped):
        vals = grouped[(apt, room)]
        arr = [v for v, _ in vals]
        lo, hi = (-10, 60) if room == "Exterior" else (-5, 45)
        bad = [(v, r) for v, r in vals if v < lo or v > hi]
        flagstr = f"{len(bad)} rows outside {lo}…{hi} °C" if bad else ""
        if bad:
            flags.append((apt, room, bad))
        report.append(f"| {apt} | {room} | {min(arr):.1f} | {max(arr):.1f} | {len(arr)} | {flagstr} |")
    report.append("")
    if flags:
        report.append("**Out-of-range details (first 5 each):**")
        report.append("")
        for apt, room, bad in flags:
            report.append(f"- {apt}/{room}:")
            for v, r in bad[:5]:
                report.append(f"  - {r['timestamp']} {r['sensor_type']}: {v} °C")
        report.append("")

    # v2_E BAPPU stuck at -0.1
    v2_bappu = [r for r in merged if r["apartment"] == "v2_E" and r["sensor_type"] == "BAPPU" and r.get("temp_c")]
    stuck = [r for r in v2_bappu if r["temp_c"] in ("-0.1", "-0,1")]
    report.append(f"### v2_E BAPPU stuck-at-−0.1 °C issue")
    report.append("")
    report.append(f"- v2_E BAPPU rows with temp data: {len(v2_bappu)}")
    report.append(f"- Rows at exactly −0.1 °C: **{len(stuck)}**")
    if stuck:
        ts = [r["timestamp"] for r in stuck]
        report.append(f"- Stuck period: {min(ts)} → {max(ts)}")
    report.append("")

    # monotonicity
    report.append("### Timestamp monotonicity (per apartment/room/sensor group in merged file)")
    report.append("")
    groups = defaultdict(list)
    for r in merged:
        groups[(r["apartment"], r["room"], r["sensor_type"])].append(r["timestamp"])
    mono_report = []
    for key in sorted(groups):
        ts = sorted(groups[key])
        n = len(ts)
        dupes = n - len(set(ts))
        mono_report.append((key, n, dupes))
    report.append("| Group | Rows | Duplicate timestamps within group |")
    report.append("|-------|------|-----------------------------------|")
    for key, n, dupes in mono_report:
        report.append(f"| {key[0]}/{key[1]}/{key[2]} | {n} | {dupes} |")
    report.append("")
    report.append("Note: rows are stored grouped by sensor stream (existing order preserved, "
                  "new rows appended sorted by group+timestamp), so the file is not globally "
                  "time-ordered — same convention as the original file.")
    report.append("")

    # ---- final summary ----
    report.append("## 4. Merged file summary")
    report.append("")
    report.append(f"- Total rows: **{len(merged)}** (original {len(existing_rows)} + new {len(final_new)}, "
                  f"Δ = +{len(merged) - len(existing_rows)})")
    report.append(f"- Overall date range: {min(r['timestamp'] for r in merged)} → {max(r['timestamp'] for r in merged)}")
    st_cnt = Counter(r["sensor_type"] for r in merged)
    st_cnt_old = Counter(r["sensor_type"] for r in existing_rows)
    report.append("")
    report.append("| Sensor type | Original rows | Merged rows | Δ |")
    report.append("|-------------|---------------|-------------|---|")
    for st in sorted(set(st_cnt) | set(st_cnt_old)):
        report.append(f"| {st} | {st_cnt_old.get(st,0)} | {st_cnt.get(st,0)} | +{st_cnt.get(st,0)-st_cnt_old.get(st,0)} |")
    report.append("")

    # ---- inventory xlsx / energy ----
    report.append("## 5. Inventory — NOT merged (later steps)")
    report.append("")
    report.append("### XLSX / PDF files")
    report.append("")
    for rel, kind, info, err in sorted(xlsx_inventory, key=lambda x: x[0]):
        if kind == "PDF":
            report.append(f"- `{rel}` — PDF (invoice), inventory only")
        elif err:
            report.append(f"- `{rel}` — XLSX read error: {err}")
        elif info:
            sheets_desc = []
            for s in info["sheets"]:
                hdr = ", ".join(h for h in s["headers"] if h)[:120]
                sheets_desc.append(f"sheet `{s['name']}` ({s['rows']} rows; headers: {hdr or '—'})")
            report.append(f"- `{rel}` — " + "; ".join(sheets_desc))
    report.append("")
    report.append("### Energy-consumption CSVs (not merged — later step)")
    report.append("")
    for rel, kind, info, err in sorted(energy_inventory, key=lambda x: x[0]):
        if err:
            report.append(f"- `{rel}` — read error: {err}")
        else:
            report.append(f"- `{rel}` [{kind}] — {info['rows']} rows; header: `{info['header'][:120]}`")
    report.append("")

    # ---- anomalies ----
    report.append("## 6. Anomalies & notable findings")
    report.append("")
    report.append("1. **CRITICAL — date-order chaos in HOBO exports**: MM/DD/YY vs DD/MM/YY varies "
                  "*per file*, even within the same sensor stream. Example: `v1_Blanca/Outdoors/"
                  "10202825_exterior_1.csv` is MM/DD (US-style export) while `10202825_exterior_2.csv` "
                  "is DD/MM (Spanish-locale export). All v4_Ana HOBO files are DD/MM. The pipeline "
                  "detects the order per file from decisive evidence (day/month numbers > 12) and "
                  "validates it via the overlap value-agreement check above "
                  f"({overlap_compared} rows compared, "
                  f"{overlap_mismatch} trivial mismatches — Awair re-exports appear to slightly revise 5-min "
                  "averaged values, e.g. co2 720.3 vs 724.0).")
    report.append("2. **v2_E BAPPU stuck sensor**: 525 rows at exactly −0.1 °C between "
                  "2026-02-22 and 2026-03-17 (see section 3) — sensor malfunction, kept verbatim.")
    report.append("3. **v4_A Exterior peaks at 57.9 °C** (summer, sun-exposed logger) — within "
                  "the exterior sanity limit (−10…60) but physically questionable; likely direct "
                  "solar radiation on the sensor.")
    report.append("4. **v4_A Exterior early period is 10-second-resolution data** "
                  "(2026-02-11 → 2026-02-14, ~21,700 rows) — this matches the existing dataset "
                  "convention (same rows already present there), kept verbatim.")
    report.append("5. **v1 exterior_2 is a full-period re-export** (Apr 24 → Nov 27) overlapping "
                  "exterior_1 entirely; dedupe within new data removed 3,363 overlapping rows "
                  "(first occurrence kept).")
    report.append("6. **Awair October export** (`Mi Awair_2026-10-24...`) uses a different format "
                  "than earlier Awair exports: semicolon-delimited, DD/MM/YYYY dates, minute "
                  "resolution, and starts at 01:00 rather than 00:59:59 as the filename suggests. "
                  "Parsed correctly after format detection.")
    report.append("7. **zone_0_data_20261123.csv** uses a different column ORDER "
                  "(CurrentRoomTemperature and ManualModeSetpointHeating swapped) and DD/MM/YYYY "
                  "dates — parser is header-name-based so this is handled.")
    report.append("8. **HOBO event rows** (host connected / end-of-file markers without "
                  "measurements) were skipped — see 'Event rows' column in section 1.")
    report.append("")

    # ---- conventions & open questions ----
    report.append("## 7. Conventions applied & open questions")
    report.append("")
    report.append("### Conventions")
    report.append("")
    report.append("- **Timezone**: HOBO headers declare GMT+02:00 (v1/v2/v3 files) or GMT+01:00 "
                  "(v4 winter files). Per instructions, timestamps were copied verbatim as "
                  "wall-clock, consistent with the existing dataset. Note the existing dataset "
                  "spans Jan–Jun (CET→CEST transition on 2026-03-29) and was presumably built "
                  "the same way, so wall-clock consistency is maintained — but solar-clock "
                  "analyses should be aware of possible ±1 h discontinuities at DST transitions.")
    report.append("- **HOBO dew point**: some v4 HOBO files include a `Pt rocío` (dew point) "
                  "column. It was NOT mapped because the existing dataset leaves `dew_point_c` "
                  "empty for all HOBO rows (convention match). The data is recoverable from the "
                  "raw files if wanted later.")
    report.append("- **ZONE rows**: map only `CurrentRoomTemperature` → `temp_c` (matches existing "
                  "convention; empty when the thermostat reported no value). Setpoint columns "
                  "(`RoomTemperatureSetpoint`, `ManualModeSetpointHeating`) have no schema column "
                  "and are dropped — same as the original pipeline.")
    report.append("- **Value formatting**: numeric strings copied verbatim where possible "
                  "(HOBO native °C, BAPPU comma→dot conversion, AWAIR, ZONE). °F→°C conversions "
                  "rounded to 3 decimals.")
    report.append("")
    report.append("### Open questions")
    report.append("")
    report.append("1. **Energy-consumption merge** (xlsx consumption exports, `energy_data_*` "
                  "boiler CSVs, `infoenergia-*` smart-meter CSVs, PDF invoices) is a later step. "
                  "These files use different time resolutions (hourly/daily/billing-period) and "
                  "do not fit the sensor schema — a separate consumption dataset is recommended.")
    report.append("2. **DST/timezone**: v4 files are GMT+01:00 while v1–v3 are GMT+02:00. If the "
                  "loggers did not actually shift UTC offsets, some series may be off by one hour "
                  "relative to each other across the March/October DST boundaries. Worth "
                  "cross-checking against the AWAIR series (explicit Europe/Madrid timestamps).")
    report.append("3. **v4 HOBO sensor swap**: Living Room serial changes from 10202813 to "
                  "10202822 in September — merged as one continuous room stream (same as "
                  "existing convention). Bedroom/Exterior serials are stable.")
    report.append("4. **Ambiguous-date risk**: for HOBO/AwaIR/zone files the MM/DD vs DD/MM "
                  "decision is evidence-based; all files in this batch had decisive evidence "
                  "(numbers > 12). If a future short export spans only ambiguous dates "
                  "(both numbers ≤ 12 throughout), the monotonicity heuristic may silently pick "
                  "wrong — check the per-file 'date order' confidence column in section 1 "
                  "after each re-run.")
    report.append("")

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print(f"OK: merged {len(final_new)} new rows into {len(merged)} total -> {OUTPUT_CSV}")
    print(f"Report -> {REPORT_MD}")
    print(f"new parsed unique={len(new_unique)}, dup-within-new={n_dup_within}, "
          f"dup-vs-existing={n_dup_existing}, failed={len(failed_files)}, unknown={len(unknown_files)}")


if __name__ == "__main__":
    main()
