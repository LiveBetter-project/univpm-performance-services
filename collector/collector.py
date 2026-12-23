#!/usr/bin/env python3
"""
LiveBetter sensor collector — unified real-time data store.

Polls every run (systemd timer, 5-min cadence):
  - Awair device 15272          (BC4, Valencia)   -> /v1 .../air-data/latest
  - Netatmo Home Coach          (BC1, Budapest)   -> /api/gethomecoachsdata
  - Open-Meteo current weather  for BOTH sites    -> outdoor conditions

Writes one row per site per run into SQLite (sensors.db), so each timestamp
carries indoor readings + the site's outdoor weather together.

Each Netatmo device is stored as its own site key "bc1/<device_name>"
so the dashboard can expose all of them individually.
"""

import json
import os
import re
import sqlite3
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_FILE = os.path.join(BASE_DIR, ".env")
DB_PATH = os.environ.get("SENSORS_DB", os.path.join(BASE_DIR, "sensors.db"))
STATE_PATH = os.path.join(BASE_DIR, "state.json")

AWAIR_DEVICE = "awair-r2/15272"
AWAIR_URL = f"https://developer-apis.awair.is/v1/users/self/devices/{AWAIR_DEVICE}/air-data/latest"
NETATMO_TOKEN_URL = "https://api.netatmo.com/oauth2/token"
NETATMO_HC_URL = "https://api.netatmo.com/api/gethomecoachsdata"
NETATMO_ST_URL = "https://api.netatmo.com/api/getstationsdata"
METEO_URL = "https://api.open-meteo.com/v1/forecast"

SITES = {
    "bc1": {"lat": 47.464, "lon": 19.024, "name": "HelloParks PT3 (Páty, HU)"},
    "bc4": {"lat": 39.469, "lon": -0.383, "name": "Apartment (Valencia, ES)"},
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
  id                  INTEGER PRIMARY KEY AUTOINCREMENT,
  site                TEXT    NOT NULL,
  ts_utc              INTEGER NOT NULL,
  source              TEXT    NOT NULL,
  temperature_c       REAL,
  humidity_pct        REAL,
  co2_ppm             REAL,
  tvoc_ppb            REAL,
  pm25_ugm3           REAL,
  pm10_ugm3           REAL,
  noise_db            REAL,
  pressure_hpa        REAL,
  score               INTEGER,
  outdoor_temp_c      REAL,
  outdoor_humidity_pct REAL,
  outdoor_weather_code INTEGER,
  collected_at        INTEGER NOT NULL,
  UNIQUE (site, ts_utc)
);
CREATE INDEX IF NOT EXISTS idx_readings_site_ts ON readings (site, ts_utc);
"""


def load_env():
    env = {}
    if os.path.exists(ENV_FILE):
        for line in open(ENV_FILE):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    env.update(os.environ)
    return env


def load_state():
    if os.path.exists(STATE_PATH):
        try:
            return json.load(open(STATE_PATH))
        except Exception:
            return {}
    return {}


def save_state(state):
    with open(STATE_PATH, "w") as f:
        json.dump(state, f, indent=2)


def http_json(url, headers=None, data=None):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def netatmo_token(env, state):
    cached = state.get("netatmo_access")
    if cached and cached["expires_at"] > datetime.now(timezone.utc).timestamp():
        return cached["token"]
    body = urllib.parse.urlencode({
        "grant_type": "refresh_token",
        "refresh_token": state.get("netatmo_refresh", env["NETATMO_REFRESH_TOKEN"]),
        "client_id": env["NETATMO_CLIENT_ID"],
        "client_secret": env["NETATMO_CLIENT_SECRET"],
    }).encode()
    resp = http_json(NETATMO_TOKEN_URL,
                     {"Content-Type": "application/x-www-form-urlencoded"}, body)
    if resp.get("refresh_token"):
        state["netatmo_refresh"] = resp["refresh_token"]  # tokens may rotate
    state["netatmo_access"] = {
        "token": resp["access_token"],
        "expires_at": datetime.now(timezone.utc).timestamp() + resp["expires_in"] - 60,
    }
    return resp["access_token"]


def fetch_bc1(env, state):
    """Return [(device_label, row), ...] — one row per Netatmo device."""
    rows = []
    for attempt in range(2):
        token = netatmo_token(env, state)
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        devices = []
        errors = []
        for name, url in (("homecoach", NETATMO_HC_URL), ("stations", NETATMO_ST_URL)):
            try:
                devices += http_json(url, headers).get("body", {}).get("devices", [])
            except Exception as e:
                errors.append(f"{name}: {e}")
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        if devices or attempt == 1:
            break
        # No devices and at least one failure — cached access token may be
        # dead; drop it and retry once with a fresh token.
        state.pop("netatmo_access", None)
    for d in devices:
        dash = d.get("dashboard_data", {})
        m = re.search(r"\d+\.\d+\.\d+", d.get("station_name") or "")
        label = m.group(0) if m else (d.get("_id") or "device").replace("/", "-")
        rows.append((label, {
            "ts_utc": dash.get("time_utc") or int(datetime.now(timezone.utc).timestamp()),
            "source": "netatmo",
            "temperature_c": dash.get("Temperature"),
            "humidity_pct": dash.get("Humidity"),
            "co2_ppm": dash.get("CO2"),
            "noise_db": dash.get("Noise"),
            "pressure_hpa": dash.get("Pressure"),
            "score": dash.get("health_idx"),
        }))
    return rows


def fetch_bc4(env):
    resp = http_json(AWAIR_URL, {"Authorization": f"Bearer {env['AWAIR_TOKEN']}"})
    points = resp.get("data") or []
    if not points:
        return None
    p = points[0]
    s = {x["comp"]: x["value"] for x in p.get("sensors", [])}
    ts = p.get("timestamp")
    ts_utc = int(datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()) if ts \
        else int(datetime.now(timezone.utc).timestamp())
    return {
        "ts_utc": ts_utc,
        "source": "awair",
        "temperature_c": s.get("temp"),
        "humidity_pct": s.get("humid"),
        "co2_ppm": s.get("co2"),
        "tvoc_ppb": s.get("voc"),
        "pm25_ugm3": s.get("pm25"),
        "pm10_ugm3": s.get("pm10"),
        "score": p.get("score"),
    }


def fetch_outdoor(lat, lon):
    params = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,weather_code",
    })
    cur = http_json(f"{METEO_URL}?{params}").get("current", {})
    return {
        "outdoor_temp_c": cur.get("temperature_2m"),
        "outdoor_humidity_pct": cur.get("relative_humidity_2m"),
        "outdoor_weather_code": cur.get("weather_code"),
    }


def insert(conn, site, row, outdoor):
    cols = ["site", "ts_utc", "source", "temperature_c", "humidity_pct",
            "co2_ppm", "tvoc_ppb", "pm25_ugm3", "pm10_ugm3", "noise_db",
            "pressure_hpa", "score", "outdoor_temp_c",
            "outdoor_humidity_pct", "outdoor_weather_code", "collected_at"]
    vals = [site, row["ts_utc"], row["source"], row.get("temperature_c"),
            row.get("humidity_pct"), row.get("co2_ppm"), row.get("tvoc_ppb"),
            row.get("pm25_ugm3"), row.get("pm10_ugm3"), row.get("noise_db"),
            row.get("pressure_hpa"), row.get("score"),
            outdoor.get("outdoor_temp_c"), outdoor.get("outdoor_humidity_pct"),
            outdoor.get("outdoor_weather_code"),
            int(datetime.now(timezone.utc).timestamp())]
    conn.execute(
        f"INSERT OR REPLACE INTO readings ({','.join(cols)}) "
        f"VALUES ({','.join('?' * len(cols))})", vals)


def main():
    env = load_env()
    state = load_state()
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)

    results = {}
    try:
        results["bc1"] = fetch_bc1(env, state)
        save_state(state)
    except Exception as e:
        print(f"bc1 fetch failed: {e}", file=sys.stderr)
    try:
        results["bc4"] = fetch_bc4(env)
    except Exception as e:
        print(f"bc4 fetch failed: {e}", file=sys.stderr)

    jobs = []
    for label, row in results.get("bc1") or []:
        jobs.append((f"bc1/{label}", row))
    if results.get("bc4"):
        jobs.append(("bc4", results["bc4"]))

    outdoor_cache = {}
    for site, row in jobs:
        base = site.split("/", 1)[0]
        if base not in outdoor_cache:
            try:
                s = SITES[base]
                outdoor_cache[base] = fetch_outdoor(s["lat"], s["lon"])
            except Exception as e:
                print(f"{base} outdoor failed: {e}", file=sys.stderr)
                outdoor_cache[base] = {}
        outdoor = outdoor_cache[base]
        insert(conn, site, row, outdoor)
        print(f"{site}: {row['temperature_c']} C, {row['humidity_pct']} %RH, "
              f"{row.get('co2_ppm')} ppm @ {row['ts_utc']}")

    conn.commit()
    export_snapshot(conn)
    conn.close()


def export_snapshot(conn, hours=24):
    """Write a JSON read-model the dashboard API serves directly."""
    cutoff = int(datetime.now(timezone.utc).timestamp()) - hours * 3600
    cols = [c[1] for c in conn.execute("PRAGMA table_info(readings)")]
    out = {"exported_at": int(datetime.now(timezone.utc).timestamp())}
    sites = [r[0] for r in conn.execute(
        "SELECT DISTINCT site FROM readings ORDER BY site")]
    for site in sites:
        latest = conn.execute(
            "SELECT * FROM readings WHERE site=? ORDER BY ts_utc DESC LIMIT 1",
            (site,)).fetchone()
        hist = conn.execute(
            "SELECT * FROM readings WHERE site=? AND ts_utc>=? ORDER BY ts_utc",
            (site, cutoff)).fetchall()
        out[site] = {
            "latest": dict(zip(cols, latest)) if latest else None,
            "history": [dict(zip(cols, r)) for r in hist],
        }
    with open(os.path.join(BASE_DIR, "live_sensors.json"), "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
