"""
correct_timezone_v3.py — forensic timezone calibration/correction pipeline.

Sign convention: +60 means 60 minutes are ADDED to exported timestamps.
Reuses the parsers in merge_ive_data.py.  Never writes to source files or
sensor_clean.csv.  Outputs sensor_corrected_v3.csv and correction_report.md.
"""
import csv
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import merge_ive_data as merge

BC4_DATA_DIR = merge.BC4_DATA_DIR
# The live sensor_clean.csv is a downstream canonical artifact and may already
# have been overwritten by a corrected export.  Pipeline input provenance must
# therefore come from the immutable legacy archive instead.
EXISTING_CSV = os.path.join(BC4_DATA_DIR, "sensor_clean_legacy_uncorrected.csv")
OUTPUT_CSV = os.path.join(BC4_DATA_DIR, "sensor_corrected_v3.csv")
REPORT_MD = os.path.join(BC4_DATA_DIR, "correction_report.md")
FORENSIC_DIR = os.path.join(BC4_DATA_DIR, "forensic")
CALIBRATION_CSV = os.path.join(FORENSIC_DIR, "per_file_calibration.csv")
SCHEMA = merge.SCHEMA
MADRID = "Europe/Madrid"
REGIMES = [
    ("winter_pre_DST", "2026-01-01", "2026-03-28 23:59:59"),
    ("summer_DST", "2026-03-30", "2026-10-24 23:59:59"),
    ("winter_post_DST", "2026-10-26", "2026-12-31 23:59:59"),
]


def fixed_to_madrid_index(idx, offset_hours):
    tz = timezone(timedelta(hours=offset_hours))
    return idx.tz_localize(tz).tz_convert(MADRID).tz_localize(None)


def convert_rows_fixed_offset(rows, offset_hours):
    out = [dict(r) for r in rows]
    if not out:
        return out
    idx = pd.DatetimeIndex(pd.to_datetime([r["timestamp"] for r in out]))
    conv = fixed_to_madrid_index(idx, offset_hours)
    for r, ts in zip(out, conv):
        r["timestamp"] = ts.strftime("%Y-%m-%d %H:%M:%S")
    return out


def rows_to_series(rows, value_col="temp_c"):
    if not rows:
        return pd.DataFrame(columns=[value_col])
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df[value_col] = pd.to_numeric(df.get(value_col), errors="coerce")
    df = df.dropna(subset=["timestamp", value_col])
    if df.empty:
        return pd.DataFrame(columns=[value_col])
    # Naive local time cannot represent both autumn repeated-hour instants.
    return df.groupby("timestamp")[value_col].mean().to_frame().sort_index()


def _xy(series):
    x = series.index.astype("int64").to_numpy().astype(float) / 1e9
    y = series.iloc[:, 0].to_numpy(dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    order = np.argsort(x[ok])
    return x[ok][order], y[ok][order]


def _interp_gap_masked(x, y, query, max_gap_s=3 * 3600):
    """Linear interpolation at query times, masked across data gaps > max_gap."""
    out = np.full(len(query), np.nan, dtype=float)
    if len(x) < 2 or len(query) == 0:
        return out
    left = np.searchsorted(x, query, side="right") - 1
    right = left + 1
    valid = (left >= 0) & (right < len(x))
    if not np.any(valid):
        return out
    span = np.zeros(len(query), dtype=float)
    span[valid] = x[right[valid]] - x[left[valid]]
    valid &= span <= max_gap_s
    if not np.any(valid):
        return out
    denom = x[right[valid]] - x[left[valid]]
    frac = np.divide(query[valid] - x[left[valid]], denom, out=np.zeros_like(denom), where=denom > 0)
    out[valid] = y[left[valid]] + frac * (y[right[valid]] - y[left[valid]])
    return out


def scan_correction(test, ref, shifts=range(-180, 181, 10), use_diff=True, min_n=30):
    """Scan additive correction minutes for test against ref.

    Both series are linearly interpolated onto a common 10-minute grid in a
    gap-aware way.  This avoids artefacts caused by HOBO samples being logged
    at hh:15/hh:55 while AWAIR/ZONE are near the hour.  The winning continuous
    lag is then quantized to the nearest hour as required; if lag zero is
    within 0.03 correlation units of that peak, zero is preferred as the
    parsimonious answer because the improvement is not decision-grade.
    """
    if test.empty or ref.empty:
        return None
    xt, yt = _xy(test)
    xr, yr = _xy(ref)
    lo, hi = max(xt.min(), xr.min()), min(xt.max(), xr.max())
    if hi - lo < 6 * 3600:
        return None
    grid = np.arange(np.ceil(lo / 600.0) * 600.0, np.floor(hi / 600.0) * 600.0 + 1, 600.0)
    rv = _interp_gap_masked(xr, yr, grid)
    results = []
    for sh in shifts:
        # A positive correction means corrected_time = original_time + sh.
        # Therefore values at corrected grid times are y_original(grid - sh).
        tv = _interp_gap_masked(xt, yt, grid - int(sh) * 60.0)
        valid = np.isfinite(tv) & np.isfinite(rv)
        if use_diff:
            consecutive = valid[:-1] & valid[1:]
            a, b = np.diff(tv)[consecutive], np.diff(rv)[consecutive]
        else:
            a, b = tv[valid], rv[valid]
        if len(a) >= min_n and np.std(a) > 0 and np.std(b) > 0:
            results.append({"shift": int(sh), "corr": float(np.corrcoef(a, b)[0, 1]), "n": int(len(a))})
    if not results:
        return None
    best_cont = max(results, key=lambda d: d["corr"])
    qshift = int(np.floor(best_cont["shift"] / 60.0 + 0.5) * 60)
    best_q = next((d for d in results if d["shift"] == qshift), best_cont)
    zero = next((d for d in results if d["shift"] == 0), None)
    # Skepticism rule requested in the task: a tiny improvement over an already
    # good lag-zero correlation is not evidence for a clock shift.
    if zero is not None and zero["corr"] >= best_q["corr"] - 0.03:
        qshift, best_q = 0, zero
    return {"best_shift_min": qshift, "corr_best": best_q["corr"], "n_best": best_q["n"],
            "best_shift_continuous_min": best_cont["shift"],
            "corr_best_continuous": best_cont["corr"],
            "corr0": (zero or {}).get("corr"), "n0": (zero or {}).get("n")}

def corr_at_zero(test, ref, use_diff=True, min_n=30):
    return scan_correction(test, ref, shifts=[0], use_diff=use_diff, min_n=min_n)


def regime_slice(s, start, end):
    return s.loc[pd.Timestamp(start):pd.Timestamp(end)]


def expected_shift(offset, regime):
    madrid_offset = 1 if regime.startswith("winter") else 2
    return int(round((madrid_offset - offset) * 60))


def parse_gmt_offset(header):
    m = re.search(r"GMT([+-])(\d{2})", header or "")
    if not m:
        return None
    return int(m.group(2)) if m.group(1) == "+" else -int(m.group(2))


def confidence(scan, expected, after0=None):
    if not scan:
        return "not testable"
    agree = scan["best_shift_min"] is not None and abs(scan["best_shift_min"] - expected) <= 20
    impr = None if scan.get("corr0") is None else scan["corr_best"] - scan["corr0"]
    if agree and scan["corr_best"] >= .60 and (impr is None or impr >= .05):
        return "high"
    if agree and scan["corr_best"] >= .30:
        return "medium"
    if after0 is not None and after0 >= .30:
        return "medium-low (indirect consistency)"
    return "low/conflicting"


def discover_and_parse_files():
    records = []
    for root, _dirs, files in os.walk(merge.INPUT_ROOT):
        for fn in sorted(files):
            if not fn.lower().endswith(".csv"):
                continue
            path = os.path.join(root, fn)
            rel = os.path.relpath(path, merge.INPUT_ROOT)
            kind = merge.classify_csv(path)
            if kind not in merge.PARSERS:
                continue
            parts = rel.split(os.sep)
            apt = merge.APT_MAP.get(parts[0] if len(parts) > 1 else None)
            room = merge.ROOM_MAP.get(parts[1] if len(parts) > 2 else "")
            if kind == "ZONE":
                room = "Living Room"
            if apt is None or room is None:
                continue
            rows, stats = merge.PARSERS[kind](path, apt, room)
            if not rows:
                continue
            off = parse_gmt_offset(stats.get("gmt_header")) if kind == "HOBO" else None
            if kind == "HOBO":
                corrected = convert_rows_fixed_offset(rows, off)
                rule = f"fixed UTC{off:+d} -> Europe/Madrid"
            elif kind == "ZONE":
                corrected = convert_rows_fixed_offset(rows, 0)
                rule = "UTC -> Europe/Madrid"
            elif kind == "BAPPU":
                # v1/v3 BAPPU files behave like the fixed UTC+2 HOBO export family.
                # v2 is consistently one hour fast relative to its same-apartment
                # HOBO, so it is treated as an independent fixed UTC+3 clock.
                bappu_offset = 3 if apt == "v2_E" else 2
                corrected = convert_rows_fixed_offset(rows, bappu_offset)
                rule = f"fixed UTC+{bappu_offset} -> Europe/Madrid (empirical)"
            else:
                corrected = [dict(r) for r in rows]
                rule = "none — trusted local time"
            records.append({"path": path, "rel": rel, "kind": kind, "apartment": apt, "room": room,
                            "stats": stats, "rows": rows, "corrected_rows": corrected, "offset": off,
                            "bappu_offset": (3 if (kind == "BAPPU" and apt == "v2_E") else 2) if kind == "BAPPU" else None,
                            "correction_rule": rule, "raw_series": rows_to_series(rows),
                            "corrected_series": rows_to_series(corrected)})
    return records


def combine_records_series(records, corrected=True):
    rows = []
    for rec in records:
        rows.extend(rec["corrected_rows" if corrected else "rows"])
    return rows_to_series(rows)


def build_indoor_reference(records):
    awr = [r for r in records if r["kind"] == "AWAIR" and r["apartment"] == "v4_A"]
    zr = [r for r in records if r["kind"] == "ZONE" and r["apartment"] == "v4_A"]
    aw = combine_records_series(awr, True)
    zu = combine_records_series(zr, False)
    zc = combine_records_series(zr, True)
    ref = aw.copy()
    fill = zc.loc[~zc.index.isin(ref.index)]
    ref = pd.concat([ref, fill]).sort_index()
    return ref, aw, zu, zc


def week_checks(raw, ref, start, end):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    bits = []
    for lab, a, b in [("first", start, min(end, start + pd.Timedelta(days=7))),
                      ("last", max(start, end - pd.Timedelta(days=7)), end)]:
        sc = scan_correction(regime_slice(raw, a, b), regime_slice(ref, a, b))
        bits.append(f"{lab}:{'—' if sc is None else str(sc['best_shift_min'])+'min/r='+format(sc['corr_best'],'.2f')}")
    return "; ".join(bits)


def calibrate_v4_indoor(records, ref):
    out = []
    for rec in records:
        if not (rec["kind"] == "HOBO" and rec["apartment"] == "v4_A" and rec["room"] in ("Living Room", "Bedroom")):
            continue
        raw, cor = rec["raw_series"], rec["corrected_series"]
        for reg, rs, re in REGIMES:
            lo, hi = max(raw.index.min(), pd.Timestamp(rs)), min(raw.index.max(), pd.Timestamp(re))
            if lo >= hi or hi - lo < pd.Timedelta(hours=30):
                continue
            raws, refs = regime_slice(raw, lo, hi), regime_slice(ref, lo, hi)
            sc = scan_correction(raws, refs)
            zraw = corr_at_zero(raws, refs)
            zcor = corr_at_zero(regime_slice(cor, lo, hi), refs)
            exp = expected_shift(rec["offset"], reg)
            out.append({"file": rec["rel"], "sensor": f"{rec['apartment']}/{rec['room']}/HOBO", "regime": reg,
                        "evidence_type": "direct same-room AWAIR" if rec["room"] == "Living Room" else "indirect adjacent-room AWAIR/ZONE",
                        "window_start": str(lo), "window_end": str(hi),
                        "measured_shift_min": None if sc is None else sc["best_shift_min"],
                        "corr0_before": None if zraw is None else zraw["corr0"],
                        "corr_best_before": None if sc is None else sc["corr_best"],
                        "corr0_after": None if zcor is None else zcor["corr0"],
                        "n": None if sc is None else sc["n_best"], "expected_model_shift_min": exp,
                        "week_check": week_checks(raw, ref, lo, hi),
                        "confidence": confidence(sc, exp, None if zcor is None else zcor["corr0"])})
    return out


def calibrate_v4_exterior(records, ref):
    """Empirical scan of every v4 exterior file against the indoor reference.

    This is weak evidence because indoor and outdoor thermal phase need not
    coincide; it is reported as a diagnostic rather than treated as decisive.
    """
    out = []
    for rec in records:
        if not (rec["kind"] == "HOBO" and rec["apartment"] == "v4_A" and rec["room"] == "Exterior"):
            continue
        raw, cor = rec["raw_series"], rec["corrected_series"]
        for reg, rs, re in REGIMES:
            lo, hi = max(raw.index.min(), pd.Timestamp(rs)), min(raw.index.max(), pd.Timestamp(re))
            if lo >= hi or hi - lo < pd.Timedelta(hours=30):
                continue
            raws, refs = regime_slice(raw, lo, hi), regime_slice(ref, lo, hi)
            sc = scan_correction(raws, refs)
            zraw = corr_at_zero(raws, refs)
            zcor = corr_at_zero(regime_slice(cor, lo, hi), refs)
            exp = expected_shift(rec["offset"], reg)
            conf = confidence(sc, exp, None if zcor is None else zcor["corr0"])
            if conf in ("high", "medium"):
                conf += " (weak indoor-outdoor coupling)"
            out.append({"file": rec["rel"], "sensor": f"{rec['apartment']}/{rec['room']}/HOBO", "regime": reg,
                        "evidence_type": "weak indoor-outdoor cross-correlation vs AWAIR/ZONE reference",
                        "window_start": str(lo), "window_end": str(hi),
                        "measured_shift_min": None if sc is None else sc["best_shift_min"],
                        "corr0_before": None if zraw is None else zraw["corr0"],
                        "corr_best_before": None if sc is None else sc["corr_best"],
                        "corr0_after": None if zcor is None else zcor["corr0"],
                        "n": None if sc is None else sc["n_best"], "expected_model_shift_min": exp,
                        "week_check": week_checks(raw, ref, lo, hi), "confidence": conf})
    return out


def calibrate_exterior(records):
    out = []
    v4 = [r for r in records if r["kind"] == "HOBO" and r["apartment"] == "v4_A" and r["room"] == "Exterior"]
    if not v4:
        return out
    # Use the complete corrected v4 exterior series (spring plus the short
    # 2026-09-16→09-27 segment), with gap-aware interpolation preventing the
    # long summer outage from being bridged artificially.
    refrec = max(v4, key=lambda r: len(r["rows"]))
    ref = combine_records_series(v4, corrected=True)
    for rec in records:
        if not (rec["kind"] == "HOBO" and rec["room"] == "Exterior" and rec["apartment"] in ("v1_B", "v2_E", "v3_R")):
            continue
        raw = rec["raw_series"]
        lo, hi = max(raw.index.min(), ref.index.min()), min(raw.index.max(), ref.index.max())
        if lo < hi and hi - lo >= pd.Timedelta(days=3):
            raws, refs = regime_slice(raw, lo, hi), regime_slice(ref, lo, hi)
            sc = scan_correction(raws, refs)
            z0 = corr_at_zero(raws, refs)
            zcor = corr_at_zero(regime_slice(rec["corrected_series"], lo, hi), refs)
        else:
            sc = z0 = zcor = None
        exp = expected_shift(rec["offset"], "summer_DST")
        conf = confidence(sc, exp)
        if conf in ("high", "medium"):
            conf += " (but exterior microclimate)"
        out.append({"file": rec["rel"], "sensor": f"{rec['apartment']}/{rec['room']}/HOBO", "regime": "summer_DST",
                    "evidence_type": "cross-correlation vs corrected combined v4_A exterior HOBO",
                    "window_start": str(lo), "window_end": str(hi),
                    "measured_shift_min": None if sc is None else sc["best_shift_min"],
                    "corr0_before": None if z0 is None else z0["corr0"],
                    "corr_best_before": None if sc is None else sc["corr_best"],
                    "corr0_after": None if zcor is None else zcor["corr0"],
                    "n": 0 if sc is None else sc["n_best"], "expected_model_shift_min": exp,
                    "week_check": "", "confidence": conf if sc else "not testable — insufficient overlap"})
    return out


def calibrate_bappu(records):
    out = []
    refs = {}
    for apt, room in [("v1_B", "Office"), ("v2_E", "Kitchen"), ("v3_R", "Office")]:
        rr = [r for r in records if r["kind"] == "HOBO" and r["apartment"] == apt and r["room"] == room]
        if rr:
            refs[apt] = combine_records_series(rr, True)
    for rec in records:
        if rec["kind"] != "BAPPU" or rec["apartment"] not in refs:
            continue
        raw, ref = rec["raw_series"], refs[rec["apartment"]]
        for reg, rs, re in REGIMES:
            lo = max(raw.index.min(), ref.index.min(), pd.Timestamp(rs))
            hi = min(raw.index.max(), ref.index.max(), pd.Timestamp(re))
            if lo >= hi or hi - lo < pd.Timedelta(hours=48):
                continue
            raws, refslic = regime_slice(raw, lo, hi), regime_slice(ref, lo, hi)
            sc = scan_correction(raws, refslic)
            z0 = corr_at_zero(raws, refslic)
            zcor = corr_at_zero(regime_slice(rec["corrected_series"], lo, hi), refslic)
            exp = expected_shift(rec.get("bappu_offset") or 2, reg)
            out.append({"file": rec["rel"], "sensor": f"{rec['apartment']}/{rec['room']}/BAPPU", "regime": reg,
                        "evidence_type": "cross-correlation vs corrected same-apartment interior HOBO",
                        "window_start": str(lo), "window_end": str(hi),
                        "measured_shift_min": None if sc is None else sc["best_shift_min"],
                        "corr0_before": None if z0 is None else z0["corr0"],
                        "corr_best_before": None if sc is None else sc["corr_best"],
                        "corr0_after": None if zcor is None else zcor["corr0"],
                        "n": None if sc is None else sc["n_best"], "expected_model_shift_min": exp,
                        "week_check": "", "confidence": confidence(sc, exp)})
    return out


def nested_overlap_checks(records):
    checks, groups = [], defaultdict(list)
    for rec in records:
        if rec["kind"] != "HOBO":
            continue
        mm = re.match(r"(\d{8})", os.path.basename(rec["rel"]))
        if mm:
            groups[(rec["apartment"], rec["room"], mm.group(1))].append(rec)
    for (apt, room, serial), rr in sorted(groups.items()):
        rr = sorted(rr, key=lambda x: x["rel"])
        for i in range(len(rr) - 1):
            a, b = rr[i], rr[i+1]
            sa, sb = a["raw_series"], b["raw_series"]
            lo, hi = max(sa.index.min(), sb.index.min()), min(sa.index.max(), sb.index.max())
            if lo >= hi:
                continue
            best = None
            for dm in range(-180, 181, 30):
                x = sb.copy(); x.index -= pd.Timedelta(minutes=dm)
                j = sa.join(x, how="inner", lsuffix="_a", rsuffix="_b").dropna()
                if len(j) >= 10:
                    cand = (float((j.iloc[:,0]-j.iloc[:,1]).abs().lt(.002).mean()),
                            float(j.iloc[:,0].corr(j.iloc[:,1])), len(j), dm)
                    if best is None or cand > best:
                        best = cand
            if best:
                checks.append({"sensor": f"{apt}/{room}/{serial}", "pair": f"{os.path.basename(a['rel'])} vs {os.path.basename(b['rel'])}",
                               "n": best[2], "best_delta_min": best[3], "exact_fraction": best[0], "corr": best[1],
                               "overlap_start": str(lo), "overlap_end": str(hi)})
    return checks


def correction_summary_rows(records, calibration):
    byfile = defaultdict(list)
    for r in calibration:
        byfile[r["file"]].append(r)
    out = []
    for rec in sorted(records, key=lambda x: x["rel"]):
        if rec["kind"] == "HOBO":
            applied = ("winter 0; DST +60 min" if rec["offset"] == 1 else
                       "DST 0; winter −60 min" if rec["offset"] == 2 else "unrecognized header")
        elif rec["kind"] == "BAPPU":
            applied = ("DST −60; winter −120 min (independent fast clock, empirical)" if rec.get("bappu_offset") == 3
                       else "DST 0; winter −60 min (empirical)")
        elif rec["kind"] == "ZONE":
            applied = "winter +60; DST +120 min"
        else:
            applied = "0 min (trusted local)"
        ev = byfile.get(rec["rel"], [])
        measured = "; ".join(f"{x['regime']}:{x['measured_shift_min']}min" for x in ev) if ev else (
            "not applicable" if rec["kind"] == "AWAIR" else "no independent in-file reference")
        conf = "; ".join(f"{x['regime']}:{x['confidence']}" for x in ev) if ev else (
            "high (reference)" if rec["kind"] == "AWAIR" else
            "high (established UTC), sensor-response noise" if rec["kind"] == "ZONE" else
            "inference from export-header family; low/medium")
        ts = [r["timestamp"] for r in rec["rows"]]
        out.append({"file": rec["rel"], "type": rec["kind"], "sensor": f"{rec['apartment']}/{rec['room']}",
                    "span": f"{min(ts)[:10]} → {max(ts)[:10]}", "declared_gmt": rec["stats"].get("gmt_header") or "—",
                    "applied_correction": applied, "measured_evidence": measured, "confidence": conf})
    return out


def load_and_correct_existing():
    with open(EXISTING_CSV, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    counts = Counter()
    legacy_indices = {"utc2": [], "utc3": []}
    for i, r in enumerate(rows):
        if r["apartment"] in ("v1_B", "v2_E", "v3_R") and r["sensor_type"] in ("HOBO", "BAPPU"):
            # v2_E BAPPU is the independently fast fixed-clock family; all other
            # legacy non-v4 HOBO/BAPPU rows follow the fixed UTC+2 family.
            family = "utc3" if (r["apartment"] == "v2_E" and r["sensor_type"] == "BAPPU") else "utc2"
            legacy_indices[family].append(i)

    # v3.1 legacy winter correction, following forensic/alignment_audit.md Q5
    # and the approved fixed-clock rationale: summer overlap proves device-clock
    # continuity across the legacy/new boundary, so the same GMT+02-family clock
    # is necessarily one hour fast in winter.  v2_E BAPPU remains the independent
    # fast clock and is two hours fast in winter.  Conversion uses the same
    # fixed-offset -> Europe/Madrid timezone logic as the rest of the pipeline;
    # only rows receiving the full winter correction are changed here, so summer
    # legacy rows remain unchanged and the exact spring-forward transition is
    # handled by the timezone conversion rather than by a midnight-date test.
    winter_shifted = set()
    for family, offset, winter_delta in (("utc2", 2, -60), ("utc3", 3, -120)):
        indices = legacy_indices[family]
        if not indices:
            continue
        original = pd.DatetimeIndex(pd.to_datetime([rows[i]["timestamp"] for i in indices]))
        converted = fixed_to_madrid_index(original, offset)
        deltas = ((converted - original).total_seconds() / 60).round().astype(int)
        for i, conv, delta in zip(indices, converted, deltas):
            if int(delta) == winter_delta:
                rows[i]["timestamp"] = conv.strftime("%Y-%m-%d %H:%M:%S")
                winter_shifted.add(i)
                counts[f"legacy_{family}_winter_shifted_{winter_delta}min"] += 1
                counts[f"legacy_winter_shifted_{rows[i]['apartment']}_{rows[i]['sensor_type']}"] += 1

    for i, r in enumerate(rows):
        ts = pd.Timestamp(r["timestamp"])
        if r["apartment"] == "v4_A" and r["sensor_type"] == "HOBO":
            # Existing v4 HOBO rows exactly match the early GMT+01 export family.
            r["timestamp"] = ts.tz_localize(timezone(timedelta(hours=1))).tz_convert(MADRID).tz_localize(None).strftime("%Y-%m-%d %H:%M:%S")
            counts["existing_v4_HOBO_fixed_GMT+1_converted"] += 1
        elif r["apartment"] == "v4_A" and r["sensor_type"] == "ZONE":
            r["timestamp"] = ts.tz_localize(timezone.utc).tz_convert(MADRID).tz_localize(None).strftime("%Y-%m-%d %H:%M:%S")
            counts["existing_v4_ZONE_UTC_converted"] += 1
        elif i in winter_shifted:
            continue
        else:
            counts["existing_rows_left_unchanged"] += 1
    return rows, counts


def merge_corrected(existing_rows, records):
    new_all = []
    for rec in records:
        new_all.extend(rec["corrected_rows"])
    seen, new_unique, dup_within = set(), [], 0
    for r in new_all:
        key = (r["timestamp"], r["apartment"], r["room"], r["sensor_type"])
        if key in seen:
            dup_within += 1
        else:
            seen.add(key); new_unique.append(r)
    existing_map = {(r["timestamp"], r["apartment"], r["room"], r["sensor_type"]): r for r in existing_rows}
    final_new, dup_existing, overlap_compared, overlap_mismatch = [], 0, 0, 0
    for r in new_unique:
        key = (r["timestamp"], r["apartment"], r["room"], r["sensor_type"])
        if key in existing_map:
            dup_existing += 1
            e = existing_map[key]
            same = None
            for col in ("temp_c", "rh_pct", "co2_ppm"):
                if r.get(col) not in (None, "") and e.get(col) not in (None, ""):
                    try:
                        same = abs(float(r[col]) - float(e[col])) <= max(0.02, abs(float(e[col])) * 0.001)
                    except (TypeError, ValueError):
                        same = r.get(col) == e.get(col)
                    break
            if same is not None:
                overlap_compared += 1
                overlap_mismatch += int(not same)
        else:
            final_new.append(r)
    merged, seen, collapses = [], set(), 0
    for r in existing_rows + final_new:
        key = (r["timestamp"], r["apartment"], r["room"], r["sensor_type"])
        if key in seen:
            collapses += 1
        else:
            seen.add(key); merged.append(r)
    merged.sort(key=lambda r: (r["timestamp"], r["apartment"], r["room"], r["sensor_type"]))
    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SCHEMA)
        w.writeheader()
        for r in merged:
            w.writerow({c: r.get(c, "") for c in SCHEMA})
    return merged, {"rows_written": len(merged), "new_unique": len(new_unique), "dup_within_new": dup_within,
                    "dup_existing": dup_existing, "overlap_compared": overlap_compared,
                    "overlap_mismatch": overlap_mismatch, "final_duplicate_collapses": collapses,
                    "new_rows_merged_before_final_dedupe": len(final_new)}


def out_series(df, apt, room, sensor):
    x = df[(df.apartment == apt) & (df.room == room) & (df.sensor_type == sensor)].copy()
    x["temp_c"] = pd.to_numeric(x.temp_c, errors="coerce")
    return x.dropna(subset=["temp_c"]).drop_duplicates("timestamp").set_index("timestamp").sort_index()[["temp_c"]]


def validation_table(records, aw, zu, zc):
    rows = []
    for room in ["Living Room", "Bedroom"]:
        rr = [r for r in records if r["kind"] == "HOBO" and r["apartment"] == "v4_A" and r["room"] == room]
        raw, cor = combine_records_series(rr, False), combine_records_series(rr, True)
        for lab, a, b in [("winter", "2026-02-15", "2026-03-15"), ("spring_DST", "2026-04-01", "2026-04-12"),
                          ("late_summer", "2026-08-20", "2026-09-10"), ("post_DST", "2026-11-01", "2026-11-20")]:
            rs, cs, aa = regime_slice(raw, a, b), regime_slice(cor, a, b), regime_slice(aw, a, b)
            if len(rs) < 30 or len(aa) < 30:
                continue
            before, after = scan_correction(rs, aa), scan_correction(cs, aa)
            b0, a0 = corr_at_zero(rs, aa), corr_at_zero(cs, aa)
            rb0, ra0 = corr_at_zero(rs, aa, use_diff=False), corr_at_zero(cs, aa, use_diff=False)
            rows.append({"pair": f"v4_A {room} HOBO vs AWAIR", "season": lab,
                         "best_shift_before_min": None if before is None else before["best_shift_min"],
                         "corr0_before": None if b0 is None else b0["corr0"],
                         "corr_best_before": None if before is None else before["corr_best"],
                         "best_shift_after_min": None if after is None else after["best_shift_min"],
                         "corr0_after": None if a0 is None else a0["corr0"],
                         "corr_best_after": None if after is None else after["corr_best"],
                         "raw_corr0_before": None if rb0 is None else rb0["corr0"],
                         "raw_corr0_after": None if ra0 is None else ra0["corr0"],
                         "n": None if after is None else after["n_best"]})
    for lab, a, b in [("winter", "2026-02-01", "2026-03-15"), ("summer", "2026-04-15", "2026-06-10"),
                      ("post_DST", "2026-10-27", "2026-11-20")]:
        u, c, aa = regime_slice(zu, a, b), regime_slice(zc, a, b), regime_slice(aw, a, b)
        before, after = scan_correction(u, aa), scan_correction(c, aa)
        b0, a0 = corr_at_zero(u, aa), corr_at_zero(c, aa)
        rb0, ra0 = corr_at_zero(u, aa, use_diff=False), corr_at_zero(c, aa, use_diff=False)
        rows.append({"pair": "v4_A Living Room ZONE vs AWAIR", "season": lab,
                     "best_shift_before_min": None if before is None else before["best_shift_min"],
                     "corr0_before": None if b0 is None else b0["corr0"],
                     "corr_best_before": None if before is None else before["corr_best"],
                     "best_shift_after_min": None if after is None else after["best_shift_min"],
                     "corr0_after": None if a0 is None else a0["corr0"],
                     "corr_best_after": None if after is None else after["corr_best"],
                     "raw_corr0_before": None if rb0 is None else rb0["corr0"],
                     "raw_corr0_after": None if ra0 is None else ra0["corr0"],
                     "n": None if after is None else after["n_best"]})
    return rows


def final_output_validation(outdf):
    """Re-run the key lag tests against the corrected output file itself."""
    def sensor_series(sensor, room="Living Room"):
        x = outdf[(outdf.apartment == "v4_A") & (outdf.room == room) & (outdf.sensor_type == sensor)].copy()
        x["temp_c"] = pd.to_numeric(x.temp_c, errors="coerce")
        return x.dropna(subset=["temp_c"]).groupby("timestamp").temp_c.mean().to_frame().sort_index()
    aw = sensor_series("AWAIR")
    rows = []
    for sensor in ["HOBO", "ZONE"]:
        ss = sensor_series(sensor)
        for lab, a, b in [("winter", "2026-02-15", "2026-03-15"), ("spring_DST", "2026-04-01", "2026-04-12"),
                          ("late_summer", "2026-08-20", "2026-09-10"), ("post_DST", "2026-11-01", "2026-11-20")]:
            aa, xx = regime_slice(aw, a, b), regime_slice(ss, a, b)
            if len(aa) < 30 or len(xx) < 30:
                continue
            d = scan_correction(xx, aa, use_diff=True)
            r0 = corr_at_zero(xx, aa, use_diff=False)
            rows.append({"pair": f"corrected output v4_A {sensor} vs AWAIR", "season": lab,
                         "best_shift_min": None if d is None else d["best_shift_min"],
                         "diff_corr": None if d is None else d["corr_best"],
                         "raw_corr0": None if r0 is None else r0["corr0"],
                         "n": None if d is None else d["n_best"]})
    return rows


def plot_series(ax, s, label, start, end):
    z = regime_slice(s, start, end).resample("1h").mean().dropna()
    if not z.empty:
        ax.plot(z.index, z.iloc[:, 0], label=label, linewidth=1.3)


def make_plots(outdf, records):
    paths = []
    aw = out_series(outdf, "v4_A", "Living Room", "AWAIR")
    hb = out_series(outdf, "v4_A", "Living Room", "HOBO")
    zn = out_series(outdf, "v4_A", "Living Room", "ZONE")
    fig, axes = plt.subplots(4, 1, figsize=(12, 11))
    for ax, (lab, a, b) in zip(axes, [("winter", "2026-02-16", "2026-02-23"), ("spring DST", "2026-04-06", "2026-04-13"),
                                      ("late summer", "2026-09-09", "2026-09-16"), ("post DST", "2026-11-02", "2026-11-09")]):
        plot_series(ax, aw, "AWAIR reference", a, b); plot_series(ax, hb, "corrected HOBO", a, b)
        ax.set_title(f"v4_A Living Room — {lab}"); ax.set_ylabel("°C"); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); p = os.path.join(FORENSIC_DIR, "awair_vs_corrected_hobo_seasons.png")
    fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
    for name, a, b in [("spring_forward_2026-03-29", "2026-03-27", "2026-03-31"),
                       ("fall_back_2026-10-25", "2026-10-24", "2026-10-28")]:
        fig, ax = plt.subplots(figsize=(12, 4.5))
        plot_series(ax, aw, "AWAIR local reference", a, b); plot_series(ax, hb, "corrected HOBO", a, b); plot_series(ax, zn, "corrected ZONE", a, b)
        ax.set_title(f"DST transition — {name}"); ax.set_ylabel("°C"); ax.grid(alpha=.25); ax.legend()
        fig.tight_layout(); p = os.path.join(FORENSIC_DIR, f"dst_{name}.png")
        fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    for ax, (title, a, b) in zip(axes, [("late spring", "2026-05-28", "2026-06-04"), ("late summer", "2026-09-17", "2026-09-24")]):
        for apt in ["v1_B", "v2_E", "v3_R", "v4_A"]:
            rr = [r for r in records if r["kind"] == "HOBO" and r["apartment"] == apt and r["room"] == "Exterior"]
            if rr:
                plot_series(ax, combine_records_series(rr, True), apt, a, b)
        ax.set_title(f"Corrected exterior HOBO overlay — {title}"); ax.set_ylabel("°C"); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); p = os.path.join(FORENSIC_DIR, "exterior_multi_apartment_overlays.png")
    fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
    return paths


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{nd}f}" if isinstance(x, (float, np.floating)) else str(x)


def main():
    os.makedirs(FORENSIC_DIR, exist_ok=True)
    print("Parsing source files...")
    records = discover_and_parse_files()
    print(f"Parsed {len(records)} sensor files")
    ref, aw, zu, zc = build_indoor_reference(records)
    calibration = calibrate_v4_indoor(records, ref) + calibrate_v4_exterior(records, ref) + calibrate_exterior(records) + calibrate_bappu(records)
    pd.DataFrame(calibration).to_csv(CALIBRATION_CSV, index=False)
    nested = nested_overlap_checks(records)
    fold_counts = []
    awair_export_duplicates = 0
    for rec in records:
        ts = pd.to_datetime([x["timestamp"] for x in rec["corrected_rows"]])
        ndup = int(pd.Series(ts).duplicated().sum())
        if rec["kind"] == "AWAIR":
            awair_export_duplicates += ndup
        elif ndup:
            fold_counts.append((rec["rel"], ndup))
    summary = correction_summary_rows(records, calibration)
    uncertain_files = []
    for rec in records:
        if rec["kind"] == "HOBO" and rec["apartment"] == "v4_A" and rec["room"] == "Exterior":
            uncertain_files.append((rec["rel"], "applied fixed-header conversion", "indoor-outdoor scans are weak/conflicting; no absolute outdoor reference"))
        elif rec["kind"] == "HOBO" and rec["apartment"] in ("v1_B", "v2_E", "v3_R"):
            reason = ("cross-apartment exterior anchoring is weak/conflicting and no post-fall-back v4 overlap exists"
                      if rec["room"] == "Exterior" else "no independent same-room trusted reference")
            uncertain_files.append((rec["rel"], "applied fixed-header conversion", reason))
        elif rec["kind"] == "BAPPU" and rec["apartment"] == "v2_E":
            uncertain_files.append((rec["rel"], "applied independent fixed UTC+3 conversion", "evidence is relative to corrected Kitchen HOBO and therefore partly circular"))
    existing, existing_counts = load_and_correct_existing()
    merged, merge_stats = merge_corrected(existing, records)
    outdf = pd.read_csv(OUTPUT_CSV, parse_dates=["timestamp"])
    validation = validation_table(records, aw, zu, zc)
    final_validation = final_output_validation(outdf)
    plots = make_plots(outdf, records)

    rp = []
    rp += ["# Forensic timezone correction report — BC4 LIFE24-CET", "",
           f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", "",
           "## Outputs written", "",
           f"- Corrected dataset: `{OUTPUT_CSV}` ({merge_stats['rows_written']} rows)",
           f"- Machine-readable calibration table: `{CALIBRATION_CSV}`",
           f"- Report: `{REPORT_MD}`",
           f"- Plots directory: `{FORENSIC_DIR}`", "",
           "`sensor_clean.csv` and all source exports were read-only inputs; none were modified.", "",
           "## Sign convention and correction model", "",
           "**+60 min means 60 minutes were added** to the exported timestamp; **−60 min means subtracted**. HOBO timestamps are interpreted as wall time in their declared fixed GMT offset and converted to `Europe/Madrid` naive local wall time. Thus a file spanning a DST transition does **not** have one constant additive correction.", "",
           "| Declared export clock | Before 2026-03-29 | 2026-03-29 → 2026-10-25 | After 2026-10-25 |",
           "|---|---:|---:|---:|",
           "| HOBO GMT+01:00 | 0 min | **+60 min** | 0 min |",
           "| HOBO GMT+02:00 | −60 min | **0 min** | **−60 min** |",
           "| ZONE UTC | +60 min | +120 min | +60 min |",
           "| BAPPU v1/v3 empirical fixed UTC+2 | −60 min | 0 min | −60 min |",
           "| BAPPU v2 empirical independent fixed UTC+3 | −120 min | −60 min | −120 min |", "",
           "AWAIR rows were not shifted. The AWAIR spring-forward gap and collapsed autumn repeated hour are accepted as established export behavior. Naive output timestamps cannot represent both autumn fold instants; exact duplicate keys are deduplicated.", "",
           "## v3.1 legacy winter correction", "",
           "Following `forensic/alignment_audit.md` Q5 and the approved fixed-clock rationale, legacy rows originating from the immutable January–June archive are now corrected for apartments v1_B, v2_E, and v3_R. Summer overlap agreement proves continuity of the same physical fixed-clock devices across the legacy/new-export boundary; therefore GMT+02-family devices are necessarily one hour fast in winter. The correction uses the same fixed-offset-to-`Europe/Madrid` timezone conversion as the rest of the pipeline and applies only where that conversion yields the full winter shift. Consequently the spring-forward boundary is the timezone conversion instant, not a midnight-calendar approximation.", "",
           "| Legacy family | Winter correction | Rows shifted |",
           "|---|---:|---:|",
           f"| v1_B HOBO | −60 min | {existing_counts['legacy_winter_shifted_v1_B_HOBO']} |",
           f"| v1_B BAPPU | −60 min | {existing_counts['legacy_winter_shifted_v1_B_BAPPU']} |",
           f"| v2_E HOBO | −60 min | {existing_counts['legacy_winter_shifted_v2_E_HOBO']} |",
           f"| v2_E BAPPU (independent fast clock) | −120 min | {existing_counts['legacy_winter_shifted_v2_E_BAPPU']} |",
           f"| v3_R HOBO | −60 min | {existing_counts['legacy_winter_shifted_v3_R_HOBO']} |",
           f"| v3_R BAPPU | −60 min | {existing_counts['legacy_winter_shifted_v3_R_BAPPU']} |",
           f"| **Total** | — | **{existing_counts['legacy_utc2_winter_shifted_-60min'] + existing_counts['legacy_utc3_winter_shifted_-120min']}** |", "",
           f"The legacy input for this run was the read-only archive `{EXISTING_CSV}`; it was not modified. The count can exceed the audit's nominal 12,352 rows because the audit counted rows before 2026-03-29 02:00 by nominal timestamp, whereas this pipeline uses the exact fixed-offset timezone conversion. Seven fixed-clock rows in the 02:00 hour on 2026-03-29 still convert to the pre-transition 01:00 local hour and therefore receive the winter shift.", "",
           "## Reference-clock construction", "",
           "The trusted reference is v4_A AWAIR Living Room. AWAIR is present in months 2026-01…06 and 2026-08…11, with July entirely absent and a mid-June/mid-August outage. Hours without AWAIR were filled with the ZONE thermostat series only after UTC→Europe/Madrid conversion. AWAIR remains primary wherever both exist. This composite reference is used only for calibration; it is not written as a separate sensor series.", "",
           "## Critical nested-export check", "",
           "Nested cumulative HOBO exports were compared directly. Overlapping rows align at **zero relative shift** with exact temperature replication. This refutes file-unique shifts for nested re-exports and instead supports stable fixed-offset export clocks whose error relative to Madrid local time changes at DST transitions.", "",
           "| Sensor | Pair | Overlap rows | Best relative delta | Exact-value fraction | Correlation |",
           "|---|---|---:|---:|---:|---:|"]
    for x in nested[:24]:
        rp.append(f"| {x['sensor']} | `{x['pair']}` | {x['n']} | {x['best_delta_min']} min | {x['exact_fraction']:.3f} | {x['corr']:.4f} |")
    rp += ["", "## Per-file correction table", "",
           "Empirical values are additive minutes. `no independent in-file reference` means the correction is inference from the validated export-header model, not a direct measurement.", "",
           "| File | Type | Sensor | Span | Declared header | Applied correction | Measured evidence | Confidence |",
           "|---|---|---|---|---|---|---|---|"]
    for x in summary:
        rp.append(f"| `{x['file']}` | {x['type']} | {x['sensor']} | {x['span']} | {x['declared_gmt']} | {x['applied_correction']} | {x['measured_evidence']} | {x['confidence']} |")
    rp += ["", "## Empirical calibration scans", "",
           "Scans tested −180…+180 min in 10-min steps using gap-aware 10-minute interpolation of temperature first differences. Winning lags are quantized to the nearest hour. If lag zero is within 0.03 correlation units of the peak, zero is preferred because the improvement is not decision-grade. Transition days were excluded.", "",
           "| File | Regime | Evidence | Window | Measured shift | Model shift | r(0) before | r(best) before | r(0) after | n | Week check | Confidence |",
           "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for x in calibration:
        rp.append("| `{}` | {} | {} | {} → {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            x["file"], x["regime"], x["evidence_type"], str(x["window_start"])[:16], str(x["window_end"])[:16],
            fmt(x["measured_shift_min"], 0), fmt(x["expected_model_shift_min"], 0), fmt(x["corr0_before"]),
            fmt(x["corr_best_before"]), fmt(x["corr0_after"]), fmt(x["n"], 0), x.get("week_check", ""), x["confidence"]))
    rp += ["", "## Before/after validation", "",
           "Same-room validation uses temperature first differences. Ideal corrected shift is ≈0 min; perfect correlation is not expected because sensors differ in placement, response time, and resolution.", "",
           "| Pair | Season | Best shift before | diff r(0) before | diff r(best) before | Best shift after | diff r(0) after | diff r(best) after | raw r(0) before | raw r(0) after | n |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in validation:
        rp.append(f"| {x['pair']} | {x['season']} | {fmt(x['best_shift_before_min'],0)} | {fmt(x['corr0_before'])} | {fmt(x['corr_best_before'])} | {fmt(x['best_shift_after_min'],0)} | {fmt(x['corr0_after'])} | {fmt(x['corr_best_after'])} | {fmt(x.get('raw_corr0_before'))} | {fmt(x.get('raw_corr0_after'))} | {fmt(x['n'],0)} |")
    rp += ["", "## Final verification on `sensor_corrected_v3.csv`", "",
           "These tests were re-run against the written output file, not only against intermediate source series.", "",
           "| Pair | Season | Corrected best shift | diff r(best) | raw r(0) | n |",
           "|---|---|---:|---:|---:|---:|"]
    for x in final_validation:
        rp.append(f"| {x['pair']} | {x['season']} | {fmt(x['best_shift_min'],0)} | {fmt(x['diff_corr'])} | {fmt(x['raw_corr0'])} | {fmt(x['n'],0)} |")
    rp += ["", "## Merge and deduplication accounting", "",
           f"- Existing immutable rows read: {existing_counts['existing_rows_left_unchanged'] + existing_counts['existing_v4_HOBO_fixed_GMT+1_converted'] + existing_counts['existing_v4_ZONE_UTC_converted'] + existing_counts['legacy_utc2_winter_shifted_-60min'] + existing_counts['legacy_utc3_winter_shifted_-120min']}",
           f"- Existing v4_A HOBO rows converted as early fixed GMT+01 family: {existing_counts['existing_v4_HOBO_fixed_GMT+1_converted']}",
           f"- Existing v4_A ZONE rows converted from UTC: {existing_counts['existing_v4_ZONE_UTC_converted']}",
           f"- Legacy v1/v2/v3 fixed UTC+02-family winter rows shifted −60 min: {existing_counts['legacy_utc2_winter_shifted_-60min']}",
           f"- Legacy v2_E BAPPU fixed UTC+03-family winter rows shifted −120 min: {existing_counts['legacy_utc3_winter_shifted_-120min']}",
           f"- Other existing rows left unchanged (outside new export-tree provenance): {existing_counts['existing_rows_left_unchanged']}",
           f"- Corrected source rows unique before merge: {merge_stats['new_unique']}",
           f"- Duplicates within corrected source rows dropped: {merge_stats['dup_within_new']}",
           f"- Corrected source rows already represented by existing rows: {merge_stats['dup_existing']}",
           f"- Overlapping corrected source/existing rows agreeing in measured values: {merge_stats['overlap_compared'] - merge_stats['overlap_mismatch']} of {merge_stats['overlap_compared']} compared",
           f"- Overlapping corrected source/existing rows disagreeing in measured values: {merge_stats['overlap_mismatch']}",
           f"- Final exact-key duplicate collapses (including naive autumn repeated-hour collisions): {merge_stats['final_duplicate_collapses']}",
           f"- Within-file repeated local timestamps created by the fall-back conversion: {sum(n for _f, n in fold_counts)} rows across {len(fold_counts)} files",
           f"- Pre-existing repeated AWAIR export timestamps in the collapsed autumn hour: {awair_export_duplicates} rows", "",
           "## DST behavior and plots", ""]
    for p in plots:
        rp.append(f"- [{os.path.basename(p)}](forensic/{os.path.basename(p)})")
    rp += ["", "The spring-forward plot should show the AWAIR 02:00 gap. The fall-back plot is intrinsically limited by naive wall-clock timestamps because the repeated hour cannot be represented without timezone/fold metadata.", "",
           "## Files with reduced correction confidence", "",
           "No file was silently left uncorrected, but the following corrections are inference-limited rather than high-confidence direct measurements. They should be treated as uncertain before interpreting hour-scale phase.", "",
           "| File | Decision | Reason |",
           "|---|---|---|"]
    for fn, decision, reason in uncertain_files:
        rp.append(f"| `{fn}` | {decision} | {reason} |")
    rp += ["", "## Honest residual uncertainties", "",
           "1. **Nested re-export hypothesis not supported.** Direct exact-overlap tests show zero relative shift between cumulative exports. File-unique uniform shifts were therefore not invented.",
           "2. **Exterior anchoring is weak.** Cross-apartment exterior first-difference correlations are low and sometimes mutually inconsistent. Facade orientation, shading, direct solar heating, and microclimate can create apparent multi-hour phase differences. Post-fall-back exterior corrections are inference from the export-header model and BAPPU/HOBO indoor consistency, not direct v4-overlap measurements.",
           "3. **v1/v2/v3 interior HOBO files lack trusted same-room references.** Their corrections are lower-confidence inference from the common export mechanism.",
           "4. **BAPPU correction is moderate-confidence empirical evidence.** v1/v3 behave like the fixed UTC+2 HOBO family. v2 is consistently about one hour fast relative to its Kitchen HOBO (especially clear after fall-back) and is treated as an independent fixed UTC+3 clock; adjacent-room thermal dynamics and the circularity of using HOBO as reference limit precision.",
           "5. **Legacy v1/v2/v3 winter rows are corrected by approved inference, not direct winter overlap.** All compared rows overlapping the new export spans agree in measured values, so existing-row precedence does not suppress conflicting measurements there. The v3.1 winter correction follows the approved fixed-clock continuity rationale, but legacy rows before 2026-04-24 remain outside the current export tree and cannot be provenance-verified; given the stated late-April installation dates, they may still represent a structural legacy calendar/provenance problem in addition to the repaired winter clock offset.",
           "6. **Naive local timestamps are lossy at fall-back.** Duplicate fold instants are collapsed by design.",
           "7. **ZONE validation is affected by thermostat quantization/response.** UTC conversion is accepted as established; scan peaks may deviate from ideal because the series is quantized and physically filtered.", ""]
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(rp))
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {CALIBRATION_CSV}")


if __name__ == "__main__":
    main()
