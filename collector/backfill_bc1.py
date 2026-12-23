#!/usr/bin/env python3
"""Backfill BC1 Netatmo history into sensors.db via getmeasure (1hour scale).
Outdoor weather backfilled from Open-Meteo archive API. Idempotent (INSERT OR IGNORE)."""
import json, sqlite3, time, urllib.request, urllib.parse, sys
from datetime import datetime, timezone, timedelta

DB = '/root/demo_LiveBetter/collector/sensors.db'
DAYS = int(sys.argv[1]) if len(sys.argv) > 1 else 120
CHUNK = 14 * 86400
LIMIT = 500

DEVICES = {
 '70:ee:50:77:80:90': '4.32.23',
 '70:ee:50:aa:8e:c6': '4.32.29',
 '70:ee:50:96:3c:90': '4.32.24',
 '70:ee:50:aa:95:20': '4.32.03',
 '70:ee:50:aa:92:5c': '4.32.15',
 '70:ee:50:96:2d:1c': '4.32.32',
 '70:ee:50:96:70:86': '4.32.10',
}

def env():
    return {k.strip(): v.strip() for k, v in
            (l.split('=', 1) for l in open('/root/demo_LiveBetter/collector/.env')
             if '=' in l and not l.startswith('#'))}

def http_json(url, headers=None, data=None):
    req = urllib.request.Request(url, headers=headers or {}, data=data)
    return json.load(urllib.request.urlopen(req, timeout=30))

def token(e):
    body = urllib.parse.urlencode({
        'grant_type': 'refresh_token',
        'refresh_token': e['NETATMO_REFRESH_TOKEN'],
        'client_id': e['NETATMO_CLIENT_ID'],
        'client_secret': e['NETATMO_CLIENT_SECRET']}).encode()
    return http_json('https://api.netatmo.com/oauth2/token',
                     {'Content-Type': 'application/x-www-form-urlencoded'}, body)['access_token']

def getmeasure(at, dev, begin, end):
    url = ('https://api.netatmo.com/api/getmeasure'
           f'?device_id={dev}&module_id={dev}&scale=1hour'
           '&type=Temperature,Humidity,CO2,Noise,Pressure'
           f'&date_begin={begin}&date_end={end}&limit={LIMIT}&optimize=false')
    for attempt in range(5):
        try:
            r = http_json(url, {'Authorization': f'Bearer {at}', 'Accept': 'application/json'})
            return r.get('body') or {}
        except Exception as ex:
            wait = 10 * (attempt + 1)
            print(f'  retry {attempt+1}/5 in {wait}s: {ex}')
            time.sleep(wait)
    return {}

def outdoor_archive(begin, end):
    """Open-Meteo archive -> {hour_ts: (temp, rh, wcode)}"""
    d0 = datetime.fromtimestamp(begin, timezone.utc).date()
    d1 = datetime.fromtimestamp(end, timezone.utc).date()
    url = ('https://archive-api.open-meteo.com/v1/archive'
           '?latitude=47.464&longitude=19.024'
           f'&start_date={d0}&end_date={d1}'
           '&hourly=temperature_2m,relative_humidity_2m,weather_code&timezone=UTC')
    h = http_json(url).get('hourly', {})
    out = {}
    for i, t in enumerate(h.get('time', [])):
        ts = int(datetime.fromisoformat(t).replace(tzinfo=timezone.utc).timestamp())
        out[ts] = (h['temperature_2m'][i], h['relative_humidity_2m'][i], h['weather_code'][i])
    return out

def main():
    e = env()
    at = token(e)
    now = int(time.time())
    begin_all = now - DAYS * 86400
    wx = outdoor_archive(begin_all, now)
    print(f'outdoor archive: {len(wx)} hourly points')

    conn = sqlite3.connect(DB)
    cur = conn.cursor()
    total = 0
    for dev, name in DEVICES.items():
        site = f'bc1/{name}'
        inserted = 0
        end = now
        while end > begin_all:
            begin = max(end - CHUNK, begin_all)
            body = getmeasure(at, dev, begin, end)
            for ts_s, v in body.items():
                ts = int(ts_s)
                if len(v) < 4: continue
                temp, hum, co2, noise = v[0], v[1], v[2], v[3]
                pres = v[4] if len(v) > 4 else None
                # outdoor for the hour containing ts
                hour_ts = ts - (ts % 3600)
                o = wx.get(hour_ts)
                cur.execute('''INSERT OR IGNORE INTO readings
                    (site, ts_utc, source, temperature_c, humidity_pct, co2_ppm,
                     noise_db, pressure_hpa, outdoor_temp_c, outdoor_humidity_pct,
                     outdoor_weather_code, collected_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)''',
                    (site, ts, 'netatmo', temp, hum, co2, noise, pres,
                     o[0] if o else None, o[1] if o else None,
                     o[2] if o else None, now))
                inserted += cur.rowcount
            if not body: break
            oldest = min(int(t) for t in body)
            end = oldest - 1
            time.sleep(0.4)
        total += inserted
        print(f'{site}: +{inserted} rows')
    conn.commit()
    print(f'TOTAL inserted: {total}')

main()
