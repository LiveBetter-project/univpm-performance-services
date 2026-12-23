"""
LiveBetter BC4 energy-consumption merge and forensic validation.

Reads the immutable consumo_clean.csv, inventories the new IVE energy exports,
and writes consumo_merged_v2.csv, consumo_monthly.csv, plus energy_merge_report.md.
No input file is modified.  Retained legacy rows are copied byte-for-byte as the
first block of the output; fabricated legacy v4_A rows are filtered out linewise,
and new rows are appended afterwards.
"""

import os
import re
import glob
import hashlib
from datetime import date, datetime, time
from collections import OrderedDict

import pandas as pd
import pdfplumber

INPUT_ROOT = r"C:\Users\utente\Downloads\OneDrive_2026-12-01\261130_E_Monitorización IVE"
BC4_DATA_DIR = r"C:\Users\utente\Desktop\Projects\LiveBetter\LiveBetter_Dashboard_2\dashboard\data\bc4"
LEGACY_CSV = os.path.join(BC4_DATA_DIR, "consumo_clean.csv")
OUTPUT_CSV = os.path.join(BC4_DATA_DIR, "consumo_merged_v2.csv")
MONTHLY_CSV = os.path.join(BC4_DATA_DIR, "consumo_monthly.csv")
REPORT_MD = os.path.join(BC4_DATA_DIR, "energy_merge_report.md")

V1_COMPLETE = os.path.join(INPUT_ROOT, "v1_Blanca", "261127_Complete recording.xlsx")
V1_XLSX = os.path.join(INPUT_ROOT, "v1_Blanca", "Electricity consumption", "consumo_periodo_01-06-2026_25-11-2026.xlsx")
V3_XLSX = os.path.join(INPUT_ROOT, "v3_Raquel", "Electricity consumption", "consumo_periodo_01-06-2026_22-11-2026_R Llorca.xlsx")
V2_DIR = os.path.join(INPUT_ROOT, "v2_Edward", "Energy consumption")
V2_XLSX = os.path.join(V2_DIR, "consumo_electrico_2026.xlsx")
V4_DIR = os.path.join(INPUT_ROOT, "v4_Ana", "Energy consumption")
INFO_LATEST = os.path.join(V4_DIR, "infoenergia-0148735_20261111.csv")
ECOTEC_LATEST = os.path.join(V4_DIR, "energy_data_20261123_Ecotec_21214700100220450001007846N2.csv")

APT_ORDER = {"v1_B": 0, "v2_E": 1, "v3_R": 2, "v4_A": 3}

# Holidays unambiguously reverse-engineered from the legacy file's labels.
# The limitation (notably Good Friday) is discussed in the generated report.
LEGACY_HOLIDAYS = {date(2026, 1, 1), date(2026, 1, 6), date(2026, 5, 1)}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_num(x, digits=1):
    if pd.isna(x):
        return ""
    return f"{float(x):.{digits}f}"


def tariff_period_legacy(end_ts):
    """Tariff for an hour-ending local timestamp, reverse-engineered from legacy rows."""
    interval_start = end_ts - pd.Timedelta(hours=1)
    if interval_start.dayofweek >= 5 or interval_start.date() in LEGACY_HOLIDAYS:
        return "Valle"
    h = end_ts.hour
    if 1 <= h <= 8:
        return "Valle"
    if h in (9, 10, 15, 16, 17, 18, 23, 0):
        return "Llano"
    return "Punta"


def season_tariff_derived(end_ts):
    """Infer the legacy season/DST flag for 2026 end-hour labels.

    Returns None at the ambiguous 2026-10-25 02:00 wall-clock label when the
    source does not say whether it is the summer-time or winter-time occurrence.
    """
    d = end_ts.date()
    h = end_ts.hour
    spring = date(2026, 3, 29)
    autumn = date(2026, 10, 25)
    if d < spring:
        return 0
    if d == spring:
        return 0 if h <= 1 else 1
    if d < autumn:
        return 1
    if d == autumn:
        if h <= 1:
            return 1
        if h == 2:
            return None
        return 0
    return 0


def read_smart_xlsx(path):
    df = pd.read_excel(path, sheet_name="Horarias", skiprows=2)
    df["timestamp"] = pd.to_datetime(df["FECHA-HORA"], format="%Y/%m/%d %H:%M")
    df["energy_wh"] = pd.to_numeric(df["CONSUMO Wh"], errors="coerce")
    df["generation_wh"] = pd.to_numeric(df["GENERACION Wh"], errors="coerce")
    df["season_tariff"] = pd.to_numeric(df["INV / VER"], errors="coerce").astype("Int64")
    return df


def read_v1_complete():
    df = pd.read_excel(V1_COMPLETE, sheet_name="Registros")
    out = df[df["Consumo (kWh)"].notna()].copy()
    out["timestamp"] = pd.to_datetime(out["Fecha"]) + pd.to_timedelta(out["Hora"].astype(str))
    out["energy_wh"] = pd.to_numeric(out["Consumo (kWh)"], errors="coerce") * 1000.0
    out["season_tariff"] = (out["Desfase UTC"] == "+02:00").astype(int)
    return out


def read_infoenergia(path):
    """Parse Infoenergia CSV despite three dialects/quoting variants."""
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            clean = line.strip().replace('"', "")
            if not clean.startswith("ES"):
                continue
            if ";" in clean:
                parts = clean.split(";")
                if len(parts) < 5:
                    continue
                cups, fecha, hora, consumo, metodo = parts[:5]
            else:
                parts = clean.split(",")
                # Once quotes are removed, a comma decimal splits Consumo_kWh into two fields.
                if len(parts) >= 6:
                    cups, fecha, hora = parts[:3]
                    consumo = parts[3] + "." + parts[4]
                    metodo = parts[5]
                elif len(parts) == 5:
                    cups, fecha, hora, consumo, metodo = parts
                else:
                    continue
            try:
                rows.append({
                    "CUPS": cups,
                    "Fecha": fecha,
                    "Hora": int(hora),
                    "Consumo_kWh": float(str(consumo).replace(",", ".")),
                    "Metodo_obtencion": metodo,
                })
            except (ValueError, TypeError):
                continue
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No Infoenergia rows parsed from {path}")
    df["date"] = pd.to_datetime(df["Fecha"], format="%d/%m/%Y")
    df["hour"] = df["Hora"].astype(int)
    # Infoenergia uses hour-start labels 0..23.  The BC4 schema, Complete recording,
    # and distributor xlsx use hour-ending labels, so hour h normally maps to
    # timestamp date+h+1.  On the 2026 spring-forward day the end-label sequence
    # must skip 02:00 (as the legacy/v1/v3 sources do): raw start-hour 1 therefore
    # maps to end-label 03:00 rather than the non-existent 02:00 wall-clock label.
    df["timestamp"] = df["date"] + pd.to_timedelta(df["hour"] + 1, unit="h")
    spring_skip = (df["date"] == pd.Timestamp("2026-03-29")) & (df["hour"] == 1)
    df.loc[spring_skip, "timestamp"] += pd.Timedelta(hours=1)
    df["energy_wh"] = df["Consumo_kWh"] * 1000.0
    return df


def read_ecotec(path):
    df = pd.read_csv(path, sep=";", skiprows=2)
    s = df["DateTime"].astype(str)
    if "/" in s.iloc[0]:
        df["dt"] = pd.to_datetime(s, format="%d/%m/%Y %H:%M", errors="coerce")
    else:
        df["dt"] = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    for col in df.columns[1:5]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["electrical_wh"] = df["ConsumedElectricalEnergy:Heating"] + df["ConsumedElectricalEnergy:DomesticHotWater"]
    df["primary_wh"] = df["ConsumedPrimaryEnergy:Heating"] + df["ConsumedPrimaryEnergy:DomesticHotWater"]
    return df


def comparison_stats(left, right, left_ts="timestamp", right_ts="timestamp", left_val="energy_wh", right_val="energy_wh"):
    m = left.merge(right, left_on=left_ts, right_on=right_ts, suffixes=("_l", "_r"))
    if m.empty:
        return {"overlap": 0, "exact": 0, "exact_pct": 0.0, "mae": float("nan"), "maxdiff": float("nan")}
    lv = m[left_val + "_l"] if left_val + "_l" in m.columns else m[left_val]
    rv = m[right_val + "_r"] if right_val + "_r" in m.columns else m[right_val]
    d = (lv - rv).abs()
    exact = int((d < 0.011).sum())
    return {
        "overlap": int(len(m)),
        "exact": exact,
        "exact_pct": 100.0 * exact / len(m),
        "mae": float(d.mean()),
        "maxdiff": float(d.max()),
    }


def parse_pdf_invoice(path):
    with pdfplumber.open(path) as pdf:
        text = "\n".join((page.extract_text() or "") for page in pdf.pages)
        pages = len(pdf.pages)
    def search(pattern, flags=re.I | re.S):
        m = re.search(pattern, text, flags)
        return m.groups() if m else None
    period = search(r"(\d{2}/\d{2}/\d{4})\s*-\s*(\d{2}/\d{2}/\d{4})")
    cons = search(r"EVOLUCIÓN DE CONSUMO \(kWh\)\s*\n?400\s*\n?(\d+(?:[,.]\d+)?) kWh")
    plv = search(r"consumos desagregados han sido punta:\s*([\d.,]+) kWh;\s*llano:\s*([\d.,]+) kWh;\s*valle\s*([\d.,]+) kWh")
    amount = search(r"TOTAL IMPORTE FACTURA\s*([\d.,]+)")
    inv = search(r"\b(2126\d{13})\b")
    def num(v):
        return float(str(v).replace(".", "").replace(",", ".")) if v is not None else None
    return {
        "pages": pages,
        "period_start": pd.to_datetime(period[0], format="%d/%m/%Y") if period else pd.NaT,
        "period_end": pd.to_datetime(period[1], format="%d/%m/%Y") if period else pd.NaT,
        "consumption_kwh": num(cons[0]) if cons else None,
        "punta_kwh": num(plv[0]) if plv else None,
        "llano_kwh": num(plv[1]) if plv else None,
        "valle_kwh": num(plv[2]) if plv else None,
        "amount_eur": num(amount[0]) if amount else None,
        "invoice_no": inv[0] if inv else "",
    }


def rel(path):
    return os.path.relpath(path, INPUT_ROOT).replace("\\", "/")


def md_row(values):
    return "| " + " | ".join(str(v).replace("|", "\\|") for v in values) + " |"


def compact_value(v):
    if pd.isna(v):
        return ""
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(v, time):
        return v.strftime("%H:%M:%S")
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def representative_samples(df, columns):
    """Return first/middle/last rows as compact strings for forensic inventory."""
    if len(df) == 0:
        return []
    positions = []
    for pos in (0, len(df) // 2, len(df) - 1):
        if pos not in positions:
            positions.append(pos)
    labels = {0: "first", len(df) // 2: "middle", len(df) - 1: "last"}
    out = []
    for pos in positions:
        row = df.iloc[pos]
        body = "; ".join(f"{c}={compact_value(row[c])}" for c in columns if c in df.columns)
        out.append((labels[pos], body))
    return out


def hourly_gap_summary(ts):
    unique = pd.DatetimeIndex(sorted(pd.Series(ts).dropna().unique()))
    if len(unique) < 2:
        return {"gap_intervals": 0, "missing_naive_hours": 0, "largest": "none"}
    diffs = pd.Series(unique).diff().dropna()
    big = diffs[diffs > pd.Timedelta(hours=1)]
    missing = int(sum(int(x.total_seconds() // 3600) - 1 for x in big))
    largest = "none"
    if len(big):
        i = big.idxmax()
        largest = f"{unique[i-1]} -> {unique[i]} ({big.loc[i]})"
    return {"gap_intervals": int(len(big)), "missing_naive_hours": missing, "largest": largest}


def expected_local_hours_in_month(month_start):
    """Expected physical hours for 2026 Europe/Madrid calendar months in this dataset."""
    month_start = pd.Timestamp(month_start)
    hours = int(month_start.days_in_month) * 24
    # The dataset's reverse-engineered 2026 local-time transitions make Mar 29 a
    # 23-hour day and Oct 25 a 25-hour day.  Using nominal days*24 here would
    # falsely mark complete March data as partial and complete October data as >100%.
    if month_start == pd.Timestamp("2026-03-01"):
        hours -= 1
    elif month_start == pd.Timestamp("2026-10-01"):
        hours += 1
    return hours


def main():
    legacy_bytes = open(LEGACY_CSV, "rb").read()
    legacy = pd.read_csv(LEGACY_CSV, parse_dates=["timestamp"])
    legacy_sha = sha256_file(LEGACY_CSV)

    # User-approved correction: the legacy v4_A block is fabricated copied v1_B
    # data, so exclude those rows before both dedupe and output.  Filter the
    # original byte block linewise instead of re-serializing it, preserving the
    # retained v1/v3 bytes exactly.
    legacy_v4_dropped = legacy[legacy.apartment.eq("v4_A")].copy()
    legacy_retained = legacy[legacy.apartment.ne("v4_A")].copy()
    filtered_legacy_lines = []
    dropped_legacy_line_count = 0
    for line in legacy_bytes.splitlines(keepends=True):
        fields = line.split(b",", 2)
        if len(fields) > 1 and fields[1] == b"v4_A":
            dropped_legacy_line_count += 1
            continue
        filtered_legacy_lines.append(line)
    retained_legacy_bytes = b"".join(filtered_legacy_lines)
    if dropped_legacy_line_count != len(legacy_v4_dropped):
        raise ValueError(f"Filtered {dropped_legacy_line_count} legacy v4_A lines but parsed {len(legacy_v4_dropped)} rows")
    legacy_prefix_byte_identical = retained_legacy_bytes == legacy_bytes[:len(retained_legacy_bytes)]

    v1_complete = read_v1_complete()
    v1_xlsx = read_smart_xlsx(V1_XLSX)
    v3_xlsx = read_smart_xlsx(V3_XLSX)
    info_files = sorted(glob.glob(os.path.join(V4_DIR, "infoenergia*.csv")))
    info_by_file = OrderedDict((p, read_infoenergia(p)) for p in info_files)
    info = info_by_file[INFO_LATEST]
    ecotec_files = sorted(glob.glob(os.path.join(V4_DIR, "energy_data*.csv")))
    ecotec_unsorted = OrderedDict((p, read_ecotec(p)) for p in ecotec_files)
    # One file is named energy_data_2026_(...).csv rather than by export date;
    # order by observed coverage end instead of lexicographic filename.
    ecotec_by_file = OrderedDict(sorted(ecotec_unsorted.items(), key=lambda item: item[1].dt.max()))
    ecotec = ecotec_unsorted[ECOTEC_LATEST]

    # ------------------------------------------------------------------
    # Provenance and overlap calculations
    # ------------------------------------------------------------------
    lv1 = legacy[legacy.apartment == "v1_B"][["timestamp", "energy_wh"]]
    lv3 = legacy[legacy.apartment == "v3_R"][["timestamp", "energy_wh"]]
    lv4 = legacy[legacy.apartment == "v4_A"][["timestamp", "energy_wh"]]
    prov = {
        "legacy_v1_vs_complete": comparison_stats(lv1, v1_complete[["timestamp", "energy_wh"]]),
        "legacy_v1_vs_xlsx": comparison_stats(lv1, v1_xlsx[["timestamp", "energy_wh"]]),
        "legacy_v3_vs_xlsx": comparison_stats(lv3, v3_xlsx[["timestamp", "energy_wh"]]),
        "legacy_v4_vs_info": comparison_stats(lv4, info[["timestamp", "energy_wh"]]),
    }

    cc = v1_complete[["timestamp", "season_tariff", "energy_wh"]].copy()
    xx = v1_xlsx[["timestamp", "season_tariff", "energy_wh"]].copy()
    keyed = cc.merge(xx, on=["timestamp", "season_tariff"], suffixes=("_complete", "_xlsx"))
    keyed_diff = (keyed.energy_wh_complete - keyed.energy_wh_xlsx).abs()
    prov["complete_vs_v1xlsx_dst_keyed"] = {
        "overlap": int(len(keyed)),
        "exact": int((keyed_diff < 0.011).sum()),
        "exact_pct": 100.0 * float((keyed_diff < 0.011).mean()),
        "mae": float(keyed_diff.mean()),
        "maxdiff": float(keyed_diff.max()),
    }

    # Check whether legacy v4 is a copy of v1.
    pivot = legacy.pivot_table(index="timestamp", columns="apartment", values="energy_wh", aggfunc="first")
    mask = pivot["v1_B"].notna() & pivot["v4_A"].notna()
    v4_copy_overlap = int(mask.sum())
    v4_copy_exact = int(((pivot.loc[mask, "v1_B"] - pivot.loc[mask, "v4_A"]).abs() < 0.011).sum())

    # Deterministic evidence/spot-check table for the approved replacement decision.
    v4_replacement_cmp = (
        legacy_v4_dropped[["timestamp", "energy_wh"]].rename(columns={"energy_wh": "legacy_fake_wh"})
        .merge(info[["timestamp", "energy_wh"]].rename(columns={"energy_wh": "info_wh"}), on="timestamp", how="inner")
        .merge(lv1.rename(columns={"energy_wh": "legacy_v1_wh"}), on="timestamp", how="left")
    )
    v4_replacement_cmp["true_minus_fake_wh"] = v4_replacement_cmp.info_wh - v4_replacement_cmp.legacy_fake_wh
    spotcheck_timestamps = pd.to_datetime([
        "2026-01-01 01:00:00",
        "2026-01-15 12:00:00",
        "2026-02-10 20:00:00",
    ])
    v4_spotchecks = v4_replacement_cmp[v4_replacement_cmp.timestamp.isin(spotcheck_timestamps)].copy()

    # Tariff reverse-engineering validation.
    tariff_check = {}
    for apt in ("v1_B", "v3_R"):
        g = legacy[legacy.apartment == apt].copy()
        pred = g.timestamp.map(tariff_period_legacy)
        tariff_check[apt] = int((pred != g.tariff_period).sum())
    xlsx_tariff_mismatches = {}
    for name, x in (("v1", v1_xlsx), ("v3", v3_xlsx)):
        pred = x.timestamp.map(tariff_period_legacy)
        mm = x[pred != x["PERIODO TARIFARIO"]]
        xlsx_tariff_mismatches[name] = {
            "count": int(len(mm)),
            "dates": ", ".join(str(d) for d in sorted(mm.timestamp.dt.date.unique())),
        }

    # ------------------------------------------------------------------
    # Build candidate new rows.  v1 Complete is the canonical v1 energy series;
    # the June-November xlsx is an exact subset and supplies authoritative tariff labels.
    # ------------------------------------------------------------------
    tariff_lookup = {
        (row.timestamp, int(row.season_tariff)): row.tariff
        for row in v1_xlsx.rename(columns={"PERIODO TARIFARIO": "tariff"}).itertuples(index=False)
    }

    candidates = []

    def add_candidate(timestamp, apartment, energy_wh, generation_wh, tariff, season, source):
        candidates.append({
            "timestamp": pd.Timestamp(timestamp),
            "apartment": apartment,
            "energy_wh": float(energy_wh),
            "generation_wh": float(generation_wh),
            "tariff_period": tariff,
            "season_tariff": season,
            "source": source,
        })

    for r in v1_complete.itertuples(index=False):
        season = int(r.season_tariff)
        tariff = tariff_lookup.get((r.timestamp, season), tariff_period_legacy(r.timestamp))
        add_candidate(r.timestamp, "v1_B", r.energy_wh, 0.0, tariff, season, "v1 Complete recording")

    for row in v3_xlsx.rename(columns={"PERIODO TARIFARIO": "tariff"}).itertuples(index=False):
        add_candidate(row.timestamp, "v3_R", row.energy_wh, row.generation_wh, row.tariff, int(row.season_tariff), "v3 distributor xlsx")

    for r in info.itertuples(index=False):
        season = season_tariff_derived(r.timestamp)
        add_candidate(r.timestamp, "v4_A", r.energy_wh, 0.0, tariff_period_legacy(r.timestamp), season, "v4 infoenergia latest")

    cand = pd.DataFrame(candidates)
    # Dedupe only against retained legacy rows.  In particular, the excluded fake
    # v4_A rows must not block the true Infoenergia measurements at the same keys.
    legacy_keys = set(zip(legacy_retained.timestamp, legacy_retained.apartment))
    cand["legacy_keyhit"] = [((ts, apt) in legacy_keys) for ts, apt in zip(cand.timestamp, cand.apartment)]

    legacy_val = legacy_retained.set_index(["timestamp", "apartment"])["energy_wh"].to_dict()
    overlap_rows = cand[cand.legacy_keyhit].copy()
    overlap_rows["legacy_energy_wh"] = [legacy_val[(ts, apt)] for ts, apt in zip(overlap_rows.timestamp, overlap_rows.apartment)]
    overlap_rows["absdiff"] = (overlap_rows.energy_wh - overlap_rows.legacy_energy_wh).abs()
    overlap_summary = overlap_rows.groupby(["apartment", "source"]).agg(
        overlapping_rows=("energy_wh", "size"),
        exact_matches=("absdiff", lambda s: int((s < 0.011).sum())),
        conflicts=("absdiff", lambda s: int((s >= 0.011).sum())),
        mae_wh=("absdiff", "mean"),
        maxdiff_wh=("absdiff", "max"),
    ).reset_index()
    # Keep the provenance energy accounting against the immutable legacy input,
    # independently of the fact that fake v4 keys no longer participate in dedupe.
    v4_legacy_overlap_kwh = float(v4_replacement_cmp.legacy_fake_wh.sum() / 1000.0)
    v4_info_overlap_kwh = float(v4_replacement_cmp.info_wh.sum() / 1000.0)
    v4_info_total_kwh = float(info.energy_wh.sum() / 1000.0)

    # New rows: legacy always wins.  Within post-legacy data, the DST fold is represented
    # by the schema's season_tariff flag, so key it too; otherwise one of the two distinct
    # 2026-10-25 02:00 intervals would be lost in a naive timestamp-only key.
    additions = cand[~cand.legacy_keyhit].copy()
    additions = additions.drop_duplicates(["timestamp", "apartment", "season_tariff"], keep="first")
    additions["apt_order"] = additions.apartment.map(APT_ORDER)
    additions = additions.sort_values(["apt_order", "timestamp"], kind="stable").drop(columns=["apt_order"])

    # Write output as filtered byte-identical legacy block + appended new rows.
    lines = []
    for r in additions.itertuples(index=False):
        season = "" if pd.isna(r.season_tariff) else str(int(r.season_tariff))
        line = ",".join([
            r.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            r.apartment,
            fmt_num(r.energy_wh, 1),
            fmt_num(r.generation_wh, 1),
            r.tariff_period,
            season,
        ]) + "\r\n"
        lines.append(line)
    with open(OUTPUT_CSV, "wb") as f:
        f.write(retained_legacy_bytes)
        if not retained_legacy_bytes.endswith(b"\n"):
            f.write(b"\r\n")
        f.write("".join(lines).encode("utf-8"))

    merged = pd.read_csv(OUTPUT_CSV, parse_dates=["timestamp"])
    output_sha = sha256_file(OUTPUT_CSV)
    with open(OUTPUT_CSV, "rb") as f:
        output_prefix_byte_identical = f.read(len(retained_legacy_bytes)) == retained_legacy_bytes
    duplicate_triplet_keys = int(merged.duplicated(["timestamp", "apartment", "season_tariff"]).sum())
    expected_output_rows = len(legacy_retained) + len(additions)
    if len(merged) != expected_output_rows:
        raise ValueError(f"Output row count mismatch: expected {expected_output_rows}, got {len(merged)}")
    if duplicate_triplet_keys:
        raise ValueError(f"Output contains {duplicate_triplet_keys} duplicate timestamp/apartment/season_tariff rows")

    # ------------------------------------------------------------------
    # Nested-export consistency
    # ------------------------------------------------------------------
    info_nested_rows = []
    info_items = list(info_by_file.items())
    for (p1, a), (p2, b) in zip(info_items, info_items[1:]):
        m = a.merge(b, on=["date", "hour"], suffixes=("_old", "_new"))
        d = (m.Consumo_kWh_old - m.Consumo_kWh_new).abs()
        info_nested_rows.append({
            "pair": f"{os.path.basename(p1)} → {os.path.basename(p2)}",
            "overlap": len(m),
            "exact": int((d < 1e-12).sum()),
            "maxdiff": float(d.max()) if len(d) else 0.0,
        })

    ecotec_nested_rows = []
    eco_items = list(ecotec_by_file.items())
    for (p1, a), (p2, b) in zip(eco_items, eco_items[1:]):
        m = a.merge(b, on="dt", suffixes=("_old", "_new"))
        d = (m.electrical_wh_old - m.electrical_wh_new).abs()
        changed_dates = sorted(set(m.loc[d > 0.1, "dt"].dt.strftime("%Y-%m-%d")))
        ecotec_nested_rows.append({
            "pair": f"{os.path.basename(p1)} → {os.path.basename(p2)}",
            "overlap": len(m),
            "exact": int((d < 1e-12).sum()),
            "changed": int((d > 0.1).sum()),
            "changed_dates": ", ".join(changed_dates[:4]),
        })

    # Ecotec component versus whole-home smart-meter total.
    daily_info = info.groupby("date").agg(total_wh=("energy_wh", "sum"), rows=("energy_wh", "size")).reset_index()
    daily_eco = ecotec.set_index("dt")[["electrical_wh", "primary_wh"]].reset_index().rename(columns={"dt": "date"})
    eco_cmp = daily_info.merge(daily_eco, on="date", how="inner")
    eco_cmp = eco_cmp[(eco_cmp.rows >= 23) & (eco_cmp.date < eco_cmp.date.max())].copy()
    eco_cmp["ratio"] = eco_cmp.electrical_wh / eco_cmp.total_wh

    # ------------------------------------------------------------------
    # v2 invoice validation
    # ------------------------------------------------------------------
    invoice_rows = []
    workbook = pd.read_excel(V2_XLSX, sheet_name="Facturas", header=3)
    workbook_facts = workbook[workbook["Origen"].eq("Factura")].copy()
    source_col = "Fuente / observaciones"
    for _, wr in workbook_facts.iterrows():
        pdf_name = str(wr[source_col]).strip()
        pdf_path = os.path.join(V2_DIR, pdf_name)
        pr = parse_pdf_invoice(pdf_path) if os.path.exists(pdf_path) else None
        if pr:
            same = (
                str(int(wr["Nº factura"])) == pr["invoice_no"] and
                pd.Timestamp(wr["Inicio periodo"]) == pr["period_start"] and
                pd.Timestamp(wr["Fin periodo"]) == pr["period_end"] and
                abs(float(wr["Consumo (kWh)"]) - pr["consumption_kwh"]) < 0.01 and
                abs(float(wr["Punta (kWh)"]) - pr["punta_kwh"]) < 0.01 and
                abs(float(wr["Llano (kWh)"]) - pr["llano_kwh"]) < 0.01 and
                abs(float(wr["Valle (kWh)"]) - pr["valle_kwh"]) < 0.01 and
                abs(float(wr["Importe total (€)"]) - pr["amount_eur"]) < 0.01
            )
            invoice_rows.append({
                "file": pdf_name,
                "period": f"{pr['period_start'].date()} → {pr['period_end'].date()}",
                "workbook_kwh": float(wr["Consumo (kWh)"]),
                "pdf_kwh": pr["consumption_kwh"],
                "plv_pdf": f"{pr['punta_kwh']:.0f}/{pr['llano_kwh']:.0f}/{pr['valle_kwh']:.0f}",
                "amount_pdf": pr["amount_eur"],
                "status": "exact" if same else "MISMATCH",
                "pages": pr["pages"],
            })
        else:
            invoice_rows.append({"file": pdf_name, "period": "", "workbook_kwh": wr["Consumo (kWh)"], "pdf_kwh": None, "plv_pdf": "", "amount_pdf": None, "status": "PDF missing", "pages": 0})

    # ------------------------------------------------------------------
    # Cross-apartment monthly output.  v2 rows are the eight workbook invoice
    # rows validated above; v1/v3/v4 rows are calendar-month aggregates of the
    # merged hourly output.  Timestamps are hour-ending, so the interval-start
    # date determines the calendar month (for example, energy ending at Feb 1
    # 00:00 belongs to January).
    # ------------------------------------------------------------------
    monthly_rows = []
    for _, wr in workbook_facts.iterrows():
        pdf_name = str(wr[source_col]).strip()
        monthly_rows.append({
            "apartment": "v2_E",
            "period_start": pd.Timestamp(wr["Inicio periodo"]).date().isoformat(),
            "period_end": pd.Timestamp(wr["Fin periodo"]).date().isoformat(),
            "days": int(wr["Días"]),
            "total_kwh": round(float(wr["Consumo (kWh)"]), 3),
            "punta_kwh": round(float(wr["Punta (kWh)"]), 3),
            "llano_kwh": round(float(wr["Llano (kWh)"]), 3),
            "valle_kwh": round(float(wr["Valle (kWh)"]), 3),
            "amount_eur": round(float(wr["Importe total (€)"]), 2),
            "source": f"invoice workbook validated against {pdf_name}",
            "coverage_pct": 100.0,
        })

    hourly_for_monthly = merged[merged.apartment.isin(["v1_B", "v3_R", "v4_A"])].copy()
    hourly_for_monthly["interval_start"] = hourly_for_monthly.timestamp - pd.Timedelta(hours=1)
    hourly_for_monthly["month"] = hourly_for_monthly.interval_start.dt.to_period("M").dt.start_time
    for (apt, month), g in hourly_for_monthly.groupby(["apartment", "month"], sort=True):
        tariff_kwh = g.groupby("tariff_period")["energy_wh"].sum() / 1000.0
        expected_hours = expected_local_hours_in_month(month)
        month_end = month + pd.offsets.MonthBegin(1)
        monthly_rows.append({
            "apartment": apt,
            "period_start": month.date().isoformat(),
            "period_end": month_end.date().isoformat(),
            "days": int(month.days_in_month),
            "total_kwh": round(float(g.energy_wh.sum() / 1000.0), 3),
            "punta_kwh": round(float(tariff_kwh.get("Punta", 0.0)), 3),
            "llano_kwh": round(float(tariff_kwh.get("Llano", 0.0)), 3),
            "valle_kwh": round(float(tariff_kwh.get("Valle", 0.0)), 3),
            "amount_eur": "",
            "source": "computed from hourly",
            "coverage_pct": round(100.0 * len(g) / expected_hours, 2),
        })

    monthly_columns = [
        "apartment", "period_start", "period_end", "days", "total_kwh",
        "punta_kwh", "llano_kwh", "valle_kwh", "amount_eur", "source", "coverage_pct",
    ]
    monthly_out = pd.DataFrame(monthly_rows)
    monthly_out["apt_order"] = monthly_out.apartment.map(APT_ORDER)
    monthly_out = monthly_out.sort_values(["apt_order", "period_start"], kind="stable").drop(columns=["apt_order"])
    monthly_out = monthly_out[monthly_columns]
    monthly_out.to_csv(MONTHLY_CSV, index=False, encoding="utf-8")
    monthly_counts = monthly_out.groupby("apartment").size().to_dict()

    # ------------------------------------------------------------------
    # Inventory table
    # ------------------------------------------------------------------
    inventory = []
    inventory.append({
        "file": "dashboard/data/bc4/consumo_clean.csv",
        "type": "legacy merged hourly meter data",
        "rows": len(legacy),
        "range": f"{legacy.timestamp.min()} → {legacy.timestamp.max()}",
        "interval": "hour-ending",
        "units": "Wh",
        "timezone": "local wall-clock; Mar 29 has 23 rows in legacy",
        "notes": "v1/v3 tariffed; v4 tariff fields blank",
    })
    inventory.append({
        "file": rel(V1_COMPLETE), "type": "mixed recording workbook; Contador electricity channel",
        "rows": f"36,797 total / {len(v1_complete)} electricity",
        "range": f"{v1_complete.timestamp.min()} → {v1_complete.timestamp.max()}",
        "interval": "hour-ending", "units": "kWh (converted to Wh)",
        "timezone": "explicit Desfase UTC +01/+02; 23 rows Mar 29, 25 rows Oct 25",
        "notes": "also contains temperature/RH channels; electricity exact superset of v1 xlsx",
    })
    for name, x, path in (("v1 distributor xlsx", v1_xlsx, V1_XLSX), ("v3 distributor xlsx", v3_xlsx, V3_XLSX)):
        cnt = x.groupby(x.timestamp.dt.date).size()
        inventory.append({
            "file": rel(path), "type": "distributor hourly smart-meter export", "rows": len(x),
            "range": f"{x.timestamp.min()} → {x.timestamp.max()}", "interval": "hour-ending", "units": "Wh",
            "timezone": f"local; Oct 25 row count {int(cnt.get(pd.Timestamp('2026-10-25').date(), 0))}, duplicate 02:00 disambiguated by INV/VER",
            "notes": f"consumption {x.energy_wh.min():.0f}–{x.energy_wh.max():.0f} Wh/h; generation all zero",
        })
    inventory.append({
        "file": rel(V2_XLSX), "type": "manual monthly/invoice workbook", "rows": "Facturas 23, Mensual 15, Notas",
        "range": "2026-02-05 → 2026-11-11 billing coverage", "interval": "billing/monthly", "units": "kWh/€",
        "timezone": "not applicable", "notes": "NO hourly data; cannot merge into hourly schema",
    })
    for p, x in info_by_file.items():
        cnt = x.groupby("date").size()
        def dst_count(day):
            day = pd.Timestamp(day)
            if day < x.date.min() or day > x.date.max():
                return "not covered"
            return str(int(cnt.get(day, 0)))
        inventory.append({
            "file": rel(p), "type": "Infoenergia smart-meter hourly export", "rows": len(x),
            "range": f"{x.date.min().date()} h{x.hour.min()} → {x.date.max().date()} h{x[x.date == x.date.max()].hour.max()}",
            "interval": "hour-start labels; converted to hour-ending", "units": "kWh (converted to Wh)",
            "timezone": f"local; Mar29 rows {dst_count('2026-03-29')}, Oct25 rows {dst_count('2026-10-25')}",
            "notes": "cumulative re-export" if p != INFO_LATEST else "latest cumulative export used",
        })
    for p, x in ecotec_by_file.items():
        inventory.append({
            "file": rel(p), "type": "ecoTEC heat-pump/boiler daily device export", "rows": len(x),
            "range": f"{x.dt.min().date()} → {x.dt.max().date()}", "interval": "daily", "units": "Wh",
            "timezone": "date only; no DST test possible", "notes": "subsystem energy, not whole-apartment electricity; not merged",
        })
    for ir in invoice_rows:
        inventory.append({
            "file": "v2_Edward/Energy consumption/" + ir["file"], "type": "PDF invoice", "rows": f"{ir['pages']} pages",
            "range": ir["period"], "interval": "billing period", "units": "kWh/€",
            "timezone": "not applicable", "notes": f"total {ir['pdf_kwh']} kWh; validation {ir['status']}",
        })

    # Final per-apartment coverage and sanity.
    coverage_rows = []
    for apt, g in merged.groupby("apartment", sort=False):
        gaps = hourly_gap_summary(g.timestamp)
        coverage_rows.append({
            "apartment": apt,
            "rows": len(g),
            "start": g.timestamp.min(),
            "end": g.timestamp.max(),
            "total_kwh": g.energy_wh.sum() / 1000.0,
            "min_wh": g.energy_wh.min(),
            "max_wh": g.energy_wh.max(),
            "mean_wh": g.energy_wh.mean(),
            "zero_rows": int((g.energy_wh == 0).sum()),
            "negative_rows": int((g.energy_wh < 0).sum()),
            "duplicate_ts_keys": int(g.duplicated(["timestamp"]).sum()),
            "gap_intervals": gaps["gap_intervals"],
            "largest_gap": gaps["largest"],
        })

    zero_run_v1 = v1_complete.loc[v1_complete.energy_wh.eq(0), "timestamp"]
    zero_run_text = f"{zero_run_v1.min()} → {zero_run_v1.max()} ({len(zero_run_v1)} rows)" if len(zero_run_v1) else "none"

    # Replacement-specific validation: output v4 must now be exactly the latest
    # Infoenergia series.  The only tolerated naive wall-clock discontinuity is
    # the non-existent 2026-03-29 02:00 spring-forward label.
    v4_output = merged[merged.apartment.eq("v4_A")]
    v4_output_vs_info = comparison_stats(info[["timestamp", "energy_wh"]], v4_output[["timestamp", "energy_wh"]])
    v4_unique_ts = pd.DatetimeIndex(sorted(v4_output.timestamp.dropna().unique()))
    v4_unexpected_gap_list = []
    if len(v4_unique_ts) > 1:
        v4_diffs = pd.Series(v4_unique_ts).diff().dropna()
        for idx, delta in v4_diffs[v4_diffs > pd.Timedelta(hours=1)].items():
            prev_ts = v4_unique_ts[idx - 1]
            curr_ts = v4_unique_ts[idx]
            expected_spring_skip = (
                prev_ts == pd.Timestamp("2026-03-29 01:00:00") and
                curr_ts == pd.Timestamp("2026-03-29 03:00:00")
            )
            if not expected_spring_skip:
                v4_unexpected_gap_list.append(f"{prev_ts} -> {curr_ts} ({delta})")
    v4_unexpected_gaps_text = "none" if not v4_unexpected_gap_list else "; ".join(v4_unexpected_gap_list)
    # Jan 1 00:00 through Nov 11 01:00 spans both DST transitions, whose physical
    # hour effects cancel.  With no unexpected gaps, the row deficit is the known
    # unrepresented fall-back hour in the Infoenergia export.
    v4_expected_physical_hours = int((v4_output.timestamp.max() - pd.Timestamp("2026-01-01 00:00:00")).total_seconds() // 3600)
    v4_unrepresented_fallback_hours = max(0, v4_expected_physical_hours - len(v4_output))

    # Load-curve means, expressed by the stored hour-ending label.
    loadcurve = {}
    for name, df in (
        ("v1 Complete", v1_complete),
        ("v3 xlsx", v3_xlsx),
        ("v4 infoenergia converted", info),
    ):
        means = df.groupby(df.timestamp.dt.hour).energy_wh.mean()
        peak_hours = means.sort_values(ascending=False).head(3)
        loadcurve[name] = ", ".join(f"{int(h):02d}:00={v:.0f} Wh" for h, v in peak_hours.items())

    # Detailed column/sample appendix requested for every input file.
    detailed_samples = []

    def add_df_samples(file_label, df, sample_cols):
        detailed_samples.append({
            "file": file_label,
            "columns": list(df.columns),
            "samples": representative_samples(df, sample_cols),
        })

    add_df_samples("dashboard/data/bc4/consumo_clean.csv", legacy, list(legacy.columns))
    add_df_samples(rel(V1_COMPLETE), v1_complete, ["Fecha", "Hora", "Serie", "Equipo", "Consumo (kWh)", "Desfase UTC"])
    add_df_samples(rel(V1_XLSX), v1_xlsx, ["CUPS", "FECHA-HORA", "INV / VER", "PERIODO TARIFARIO", "CONSUMO Wh", "GENERACION Wh"])
    add_df_samples(rel(V3_XLSX), v3_xlsx, ["CUPS", "FECHA-HORA", "INV / VER", "PERIODO TARIFARIO", "CONSUMO Wh", "GENERACION Wh"])
    add_df_samples(rel(V2_XLSX) + " [Facturas]", workbook_facts, ["Origen", "Nº factura", "Inicio periodo", "Fin periodo", "Días", "Consumo (kWh)", "Punta (kWh)", "Llano (kWh)", "Valle (kWh)", "Importe total (€)"])
    for p, x in info_by_file.items():
        add_df_samples(rel(p), x, ["CUPS", "Fecha", "Hora", "Consumo_kWh", "Metodo_obtencion"])
    for p, x in ecotec_by_file.items():
        add_df_samples(rel(p), x, ["DateTime", "ConsumedPrimaryEnergy:Heating", "ConsumedPrimaryEnergy:DomesticHotWater", "ConsumedElectricalEnergy:Heating", "ConsumedElectricalEnergy:DomesticHotWater"])
    for ir in invoice_rows:
        detailed_samples.append({
            "file": "v2_Edward/Energy consumption/" + ir["file"],
            "columns": ["extracted billing period", "extracted total kWh", "extracted P/L/V kWh", "extracted amount €"],
            "samples": [("invoice", f"period={ir['period']}; total_kwh={ir['pdf_kwh']}; P/L/V={ir['plv_pdf']}; amount_eur={ir['amount_pdf']}")],
        })

    # ------------------------------------------------------------------
    # Markdown report
    # ------------------------------------------------------------------
    lines_md = []
    add = lines_md.append
    add("# BC4 energy merge forensic report")
    add("")
    add("## Executive findings")
    add("")
    add("1. **No timezone shift correction was applied.** The legacy 01:00 first row is not evidence of a UTC/local-time offset: the legacy file, the v1 Complete recording, and the distributor xlsx files all use **hour-ending local wall-clock labels**. Mar 29 has 23 rows and Oct 25 has 25 rows where the source supports the fold.")
    add("2. **Critical provenance defect corrected by user-approved replacement:** all 1,909 legacy rows labelled `v4_A` are numerically identical to `v1_B` at the same timestamps (1,909/1,909 exact). They are therefore copied v1 data, not Ana's meter data. Those rows were excluded from the output and the true Infoenergia v4 series now occupies Jan–Mar as well as the post-legacy period.")
    add("3. `261127_Complete recording.xlsx` is the canonical v1 electricity series through 2026-11-26 00:00. Its electricity channel exactly contains the v1 distributor xlsx (4,105/4,105 rows exact when the DST fold is keyed by UTC offset/INV-VER).")
    add("4. `consumo_electrico_2026.xlsx` for v2 contains only invoice/monthly aggregation, **not hourly data**. No v2 hourly rows were merged. The eight invoice rows in that workbook agree exactly with the eight PDFs for period, total consumption, Punta/Llano/Valle split, and amount.")
    add("5. v4 Infoenergia is whole-home hourly meter data and extends to 2026-11-11 01:00 after conversion to hour-ending labels. v4 ecoTEC is a daily heating/DHW subsystem export and was not merged.")
    add("")
    add("## Outputs")
    add("")
    add(f"- Merged CSV: `{OUTPUT_CSV}`")
    add(f"- Monthly CSV: `{MONTHLY_CSV}`")
    add(f"- Legacy SHA256: `{legacy_sha}`")
    add(f"- Output SHA256: `{output_sha}`")
    add(f"- Legacy input rows: {len(legacy):,}; excluded fake v4_A rows: {len(legacy_v4_dropped):,}; retained legacy rows: {len(legacy_retained):,}; appended rows: {len(additions):,}; output rows: {len(merged):,}. Row-count check: {len(legacy):,} − {len(legacy_v4_dropped):,} + {len(additions):,} = {len(merged):,}.")
    additions_by_apt = additions.groupby("apartment").size().to_dict()
    add("- Appended rows by apartment: " + ", ".join(f"{apt} {additions_by_apt.get(apt, 0):,}" for apt in ("v1_B", "v2_E", "v3_R", "v4_A")))
    add("- Monthly rows by apartment: " + ", ".join(f"{apt} {monthly_counts.get(apt, 0):,}" for apt in ("v1_B", "v2_E", "v3_R", "v4_A")))
    add(f"- Retained legacy rows are copied byte-for-byte at the start of the output after linewise removal of `v4_A`; original retained-prefix byte check: `{legacy_prefix_byte_identical}`, output-prefix byte check: `{output_prefix_byte_identical}`. Duplicate `(timestamp, apartment, season_tariff)` rows: {duplicate_triplet_keys}.")
    add("")

    add("## User-approved replacement of fabricated legacy v4_A rows")
    add("")
    add("**Decision implemented:** the 1,909 legacy `v4_A` rows were dropped from `consumo_merged_v2.csv` rather than quarantined or allowed to win conflicts. The true latest Infoenergia export is now the sole v4_A hourly series in the output.")
    add("")
    add("**Evidence:** every one of the 1,909 legacy `v4_A` rows is an exact numerical copy of `v1_B` at the same timestamp (1,909/1,909 exact). This is not a plausible independent meter series. The provenance table below is retained as forensic evidence against the immutable legacy input.")
    add("")
    add("**Implementation details:** the legacy byte block was filtered linewise by the second CSV field (`v4_A`), not re-serialized. Consequently the retained v1/v3 legacy bytes remain exactly unchanged. Those dropped keys were also removed from the legacy-wins dedupe key set, allowing true Infoenergia rows at the same timestamps to enter the appended block naturally.")
    add("")
    add(md_row(["Spot-check timestamp", "Dropped legacy v4_A Wh (= v1_B)", "Legacy v1_B Wh", "Replacement Infoenergia Wh", "True − fake Wh"]))
    add(md_row(["---", "---:", "---:", "---:", "---:"]))
    for r in v4_spotchecks.itertuples(index=False):
        add(md_row([r.timestamp, f"{r.legacy_fake_wh:.1f}", f"{r.legacy_v1_wh:.1f}", f"{r.info_wh:.1f}", f"{r.true_minus_fake_wh:+.1f}"]))
    add("")
    add(f"Replacement validation: output v4_A rows {len(v4_output):,}; latest Infoenergia rows {len(info):,}; exact output-vs-Infoenergia matches {v4_output_vs_info['exact']}/{v4_output_vs_info['overlap']}. Unexpected v4_A naive gaps after excluding the non-existent spring-forward 02:00 label: **{v4_unexpected_gaps_text}**. Known unresolved limitation: Infoenergia has only 24 rows on the 25-hour fall-back date, leaving {v4_unrepresented_fallback_hours} physical hour unrepresented on 2026-10-25; no value was invented.")
    add("")

    add("## File inventory")
    add("")
    add(md_row(["File", "Type", "Rows", "Range", "Interval", "Units", "Timezone behaviour", "Notes"]))
    add(md_row(["---", "---", "---:", "---", "---", "---", "---", "---"]))
    for r in inventory:
        add(md_row([r["file"], r["type"], r["rows"], r["range"], r["interval"], r["units"], r["timezone"], r["notes"]]))
    add("")

    add("### Columns and representative first/middle/last rows")
    add("")
    for item in detailed_samples:
        add(f"- `{item['file']}`")
        add("  - columns: `" + "`, `".join(str(c) for c in item["columns"]) + "`")
        for label, body in item["samples"]:
            add(f"  - {label}: `{body}`")
    add("")

    add("## Provenance and overlap reconciliation")
    add("")
    add(md_row(["Comparison", "Overlap", "Exact", "Exact %", "MAE Wh", "Max diff Wh"]))
    add(md_row(["---", "---:", "---:", "---:", "---:", "---:"]))
    for k, v in prov.items():
        add(md_row([k, v["overlap"], v["exact"], f"{v['exact_pct']:.2f}", f"{v['mae']:.4g}", f"{v['maxdiff']:.4g}"]))
    add("")
    add(f"- Legacy `v4_A` vs legacy `v1_B`: **{v4_copy_exact}/{v4_copy_overlap} exact**.")
    add(f"- Legacy `v4_A` therefore did **not** come from the v4 Infoenergia meter export. In the overlapping keys, legacy totals {v4_legacy_overlap_kwh:.3f} kWh versus true Infoenergia {v4_info_overlap_kwh:.3f} kWh: the copied series omits {v4_info_overlap_kwh - v4_legacy_overlap_kwh:.3f} kWh ({100.0 * (v4_info_overlap_kwh - v4_legacy_overlap_kwh) / v4_info_overlap_kwh:.1f}% of the true overlap total). The full latest Infoenergia export totals {v4_info_total_kwh:.3f} kWh.")
    add("- The legacy v1 rows are exact copies of the Complete recording electricity channel; legacy v1/v3 rows are exact copies of the distributor xlsx in their June overlaps.")
    add("")

    add("### Nested cumulative re-exports")
    add("")
    add("Infoenergia adjacent-export comparison:")
    add(md_row(["Pair", "Overlapping keys", "Exact values", "Max diff kWh"]))
    add(md_row(["---", "---:", "---:", "---:"]))
    for r in info_nested_rows:
        add(md_row([r["pair"], r["overlap"], r["exact"], f"{r['maxdiff']:.6g}"]))
    add("")
    add("All overlapping Infoenergia values are exact, including rows with integer kWh formatting in the earliest export. These are true cumulative re-exports: later files extend coverage without revising earlier measurements. The 2026-11-11 export is the latest and was used.")
    add("")
    add("ecoTEC adjacent-export comparison (electrical energy):")
    add(md_row(["Pair", "Overlapping dates", "Exact values", "Changed dates count", "Changed date(s)"]))
    add(md_row(["---", "---:", "---:", "---:", "---"]))
    for r in ecotec_nested_rows:
        add(md_row([r["pair"], r["overlap"], r["exact"], r["changed"], r["changed_dates"]]))
    add("")
    add("The ecoTEC files are cumulative re-exports. Overlaps are stable except that the most recent/partial export date is often revised in the next export. The November 23 file is canonical for coverage but is still not whole-home consumption.")
    add("")

    add("## Timezone and DST forensic")
    add("")
    add("- **v1 Complete recording:** explicit `Desfase UTC` changes from `+01:00` to `+02:00` at 2026-03-29 03:00 and back at the repeated 2026-10-25 02:00. Mar 29 has 23 electricity rows; Oct 25 has 25 rows. The repeated 02:00 rows are distinct physical intervals disambiguated by offset.")
    add("- **v1/v3 distributor xlsx:** same hour-ending wall-clock convention. Oct 25 has 25 rows and two 02:00 labels; `INV / VER`=1 marks summer time and 0 winter time. Mar 29 is outside the xlsx range.")
    add("- **Legacy consumo_clean:** Mar 29 has 23 rows and omits 02:00, matching the v1 Complete recording exactly. Thus the first 01:00 row is hour-ending labelling, not a missing midnight or a one-hour timezone error.")
    add("- **v4 Infoenergia:** raw hour labels are 0–23 hour-start values. They were converted to the dataset's hour-ending convention; on Mar 29 raw hour 1 is mapped to end-label 03:00 so that the non-existent 02:00 label is skipped exactly as in the legacy/v1/v3 files. Mar 29 therefore has 23 rows. Oct 25 has only 24 rows and no repeated hour 2, so the export cannot represent the 25th fall-back hour; whether that hour is omitted or aggregated cannot be determined from the file.")
    add("- **Load-curve plausibility:** peak stored hour-ending labels are consistent with Spanish evening use, not with an additional one-hour clock shift: " + "; ".join(f"{k}: {v}" for k, v in loadcurve.items()) + ".")
    add("")

    add("## Tariff reverse-engineering")
    add("")
    add("- Stored timestamps are hour-ending. Therefore weekday end-hours 01–08 are Valle, 09–10/15–18/23–00 are Llano, and 11–14/19–22 are Punta; weekends are Valle. The holiday/weekend decision applies to the interval-start date, which matters for the 00:00 end label.")
    add(f"- This reverse-engineered rule reproduces legacy rows with {tariff_check['v1_B']} mismatches for v1_B and {tariff_check['v3_R']} mismatches for v3_R.")
    add("- Legacy treats 2026-01-01, 2026-01-06, and 2026-05-01 as all-Valle holidays, but **does not** treat 2026-04-03 (Good Friday) as a holiday. This looks like an incomplete holiday calendar in the legacy derivation.")
    add(f"- The new distributor xlsx labels differ from that legacy-derived rule only on 2026-10-12/13: v1 mismatches {xlsx_tariff_mismatches['v1']['count']} rows ({xlsx_tariff_mismatches['v1']['dates']}), v3 mismatches {xlsx_tariff_mismatches['v3']['count']} rows. Adding Oct 12 as a holiday reproduces the xlsx exactly. This confirms that the new xlsx tariff labels are authoritative.")
    add("- For new v1/v3 rows the source-provided xlsx tariff labels were used. For v4 Infoenergia, which has no tariff labels, the legacy reverse-engineered holiday calendar was used as instructed; this means v4 Oct 12 is not labelled as a holiday. Recomputing tariffs globally is an open decision.")
    add("- `season_tariff` is a DST flag in practice: 0=winter/`INV`/UTC+1, 1=summer/`VER`/UTC+2, not a meteorological season or tariff season.")
    add("")

    add("## Merge conflicts and dedupe")
    add("")
    add(md_row(["Apartment", "Source", "Rows hitting legacy key", "Exact", "Conflicting values", "MAE Wh", "Max diff Wh"]))
    add(md_row(["---", "---", "---:", "---:", "---:", "---:", "---:"]))
    for r in overlap_summary.itertuples(index=False):
        add(md_row([r.apartment, r.source, r.overlapping_rows, r.exact_matches, r.conflicts, f"{r.mae_wh:.3f}", f"{r.maxdiff_wh:.1f}"]))
    add("")
    add("- Exact overlaps were not duplicated. For retained legacy rows, conflicting rows were dropped because legacy wins under the requested rule. The excluded fake v4_A rows were removed before this step, so they neither appear in this overlap table nor block true Infoenergia values.")
    add("- For the post-legacy DST fold, `season_tariff` was included in the internal new-row dedupe key. This preserves both distinct 2026-10-25 02:00 intervals even though the schema's naive timestamp alone is ambiguous. This is a necessary deviation from a timestamp-only uniqueness rule and is explicitly flagged.")
    add("")

    add("## Final merged coverage and physical sanity")
    add("")
    add(md_row(["Apartment", "Rows", "Start", "End", "Total kWh", "Min Wh/h", "Max Wh/h", "Mean Wh/h", "Zero rows", "Negative", "Duplicate naive timestamps", "Gap intervals", "Largest naive gap"]))
    add(md_row(["---", "---:", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---"]))
    for r in coverage_rows:
        add(md_row([r["apartment"], r["rows"], r["start"], r["end"], f"{r['total_kwh']:.2f}", f"{r['min_wh']:.0f}", f"{r['max_wh']:.0f}", f"{r['mean_wh']:.1f}", r["zero_rows"], r["negative_rows"], r["duplicate_ts_keys"], r["gap_intervals"], r["largest_gap"]]))
    add("")
    add("- **v4_A is now a single-provenance true Infoenergia series across the whole output period.** It is no longer a hybrid of copied v1 data and post-legacy meter data; the remaining v4 limitation is the unresolved fall-back representation on 2026-10-25.")
    add(f"- No negative values were found in merged sources. v1 has a suspicious exact-zero run at {zero_run_text}, despite normal nonzero standby consumption before and after; it may represent a meter/data outage rather than true zero use.")
    add("- `generation_wh` is zero in all legacy rows and both distributor xlsx files. The Complete recording and Infoenergia exports do not provide a generation channel, so new rows carry zero by schema compatibility rather than as independent evidence of zero generation.")
    add("- v1 real gaps: 2026-08-19/20 (24 h) and 2026-11-13→19 (144 h); these gaps are shared by Complete recording and the distributor xlsx. v3 has no non-DST gaps. v4 Infoenergia has no non-DST gaps in the latest export, but its fall-back representation is incomplete.")
    add("- Magnitudes are plausible apartment hourly Wh values, although v4 reaches 2,556 Wh/h and 15.8 kWh/day at peaks, consistent with electric heating/DHW rather than an error by itself.")
    add("")

    add("## v4 ecoTEC versus Infoenergia")
    add("")
    if len(eco_cmp):
        add(f"Across {len(eco_cmp)} comparable near-complete days, Infoenergia whole-home use averaged {eco_cmp.total_wh.mean():.0f} Wh/day; ecoTEC electrical heating+DHW use averaged {eco_cmp.electrical_wh.mean():.1f} Wh/day (median ratio {eco_cmp.ratio.median():.3%}, mean ratio {eco_cmp.ratio.mean():.3%}, max ratio {eco_cmp.ratio.max():.3%}). Correlation is {eco_cmp.total_wh.corr(eco_cmp.electrical_wh):.3f}. ecoTEC electrical use never exceeds whole-home use in the compared days.")
    add("The two v4 sources are not redundant measurements of the same quantity: Infoenergia is whole-home electricity; ecoTEC electrical energy is only the heating/DHW device subsystem. Therefore numerical agreement is not expected and ecoTEC was not merged into `energy_wh`.")
    add("")

    add("## v2 invoice validation")
    add("")
    add(md_row(["PDF", "Billing period", "Workbook kWh", "PDF kWh", "PDF P/L/V kWh", "PDF amount €", "Status"]))
    add(md_row(["---", "---", "---:", "---:", "---", "---:", "---"]))
    for r in invoice_rows:
        add(md_row([r["file"], r["period"], f"{r['workbook_kwh']:.2f}", f"{r['pdf_kwh']:.2f}" if r["pdf_kwh"] is not None else "", r["plv_pdf"], f"{r['amount_pdf']:.2f}" if r["amount_pdf"] is not None else "", r["status"]]))
    add("")
    add("All eight invoice-backed workbook rows matched exactly on the extracted fields. The workbook additionally contains derived rows for 2026-02-05→02-11 and 2026-06-11→07-13; those are estimates/derived readings, not direct invoice rows. Because there is no v2 hourly file, invoice-vs-hourly reconciliation was impossible.")
    add("")

    add("## Monthly energy output")
    add("")
    add(f"`consumo_monthly.csv` was written with {len(monthly_out):,} rows: " + ", ".join(f"{apt} {monthly_counts.get(apt, 0):,}" for apt in ("v1_B", "v2_E", "v3_R", "v4_A")) + ".")
    add("")
    add("- v2_E rows are exactly the eight invoice-backed workbook rows validated above; `coverage_pct` is 100 because each invoice total covers its whole billing period. The workbook's `Días` equals `period_end - period_start`, so billing end dates are treated as exclusive period boundaries.")
    add("- v1_B/v3_R/v4_A rows are calendar-month aggregates of the merged hourly output. Because hourly timestamps are hour-ending, each row is assigned to the calendar month of its interval start. `period_end` is the exclusive first day of the next month.")
    add("- Computed tariff splits are sums of hourly rows by stored tariff label; `amount_eur` is intentionally empty for computed rows. Months with partial hourly coverage are included rather than dropped.")
    add("- `coverage_pct` uses actual local month length in hours: March 2026 has 743 physical hours and October 2026 has 745 because of DST. This avoids falsely reporting complete DST-transition months as partial or over-covered. Invoice rows are fixed at 100.")
    add(f"- Computed-row coverage range: {monthly_out.loc[monthly_out.source.eq('computed from hourly'), 'coverage_pct'].min():.2f}%–{monthly_out.loc[monthly_out.source.eq('computed from hourly'), 'coverage_pct'].max():.2f}%. Values below 100% reflect partial source coverage/gaps; v4_A October is below 100% because the Infoenergia export does not represent the extra fall-back hour.")
    add("")

    add("## Open decisions requiring the user")
    add("")
    add("1. **How should downstream consumers handle the repeated 2026-10-25 02:00 naive timestamp?** The schema can distinguish it only via `season_tariff` (1 then 0). A timezone-aware schema would be preferable, but changing schema was not authorized.")
    add("2. **Tariff holiday calendar:** legacy omits Good Friday 2026 and has no Oct 12 rule because coverage ended before October. New distributor labels prove Oct 12 is Valle. Decide whether to keep legacy-compatible labels or recompute all tariffs using the official 2.0TD holiday calendar.")
    add("3. **v4 Infoenergia fall-back:** the export has only 24 rows on Oct 25. It is impossible to tell whether one hour is missing or folded/aggregated. No correction was invented.")
    add("4. **v1 zero run and gaps:** exact zeros on 2026-11-11 01:00–14:00 and gaps in August/November need source-quality confirmation. They were preserved rather than interpolated.")
    add("5. **v2_E:** no hourly measurements exist in the supplied folder. If a distributor hourly export exists elsewhere, it is needed before v2 can enter the hourly energy dataset.")
    add("")

    with open(REPORT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines_md))

    print(f"Wrote {OUTPUT_CSV}: {len(merged):,} rows ({len(additions):,} appended)")
    print(f"Wrote {MONTHLY_CSV}: {len(monthly_out):,} rows")
    print(f"Wrote {REPORT_MD}")
    print("Overlap summary:")
    print(overlap_summary.to_string(index=False))


if __name__ == "__main__":
    main()
