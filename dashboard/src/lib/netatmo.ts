const TOKEN_URL = "https://api.netatmo.com/oauth2/token";
const STATIONS_URL = "https://api.netatmo.com/api/getstationsdata";
const HOMES_URL = "https://api.netatmo.com/api/homesdata";
const HOMECOACH_URL = "https://api.netatmo.com/api/gethomecoachsdata";

interface TokenResponse {
  access_token: string;
  refresh_token: string;
  expires_in: number;
}

let cachedToken: string | null = null;
let tokenExpiry = 0;

async function refreshToken(): Promise<string> {
  const res = await fetch(TOKEN_URL, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({
      grant_type: "refresh_token",
      refresh_token: process.env.NETATMO_REFRESH_TOKEN!,
      client_id: process.env.NETATMO_CLIENT_ID!,
      client_secret: process.env.NETATMO_CLIENT_SECRET!,
    }),
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Token refresh failed (${res.status}): ${text}`);
  }

  const data: TokenResponse = await res.json();
  cachedToken = data.access_token;
  tokenExpiry = Date.now() + (data.expires_in - 60) * 1000;

  if (process.env.NETATMO_REFRESH_TOKEN !== data.refresh_token) {
    process.env.NETATMO_REFRESH_TOKEN = data.refresh_token;
  }

  return data.access_token;
}

async function getAccessToken(): Promise<string> {
  if (cachedToken && Date.now() < tokenExpiry) return cachedToken;
  return refreshToken();
}

export interface NetatmoModule {
  id: string;
  name: string;
  type: string;
  battery_percent?: number;
  data: {
    temperature?: number;
    humidity?: number;
    co2?: number;
    pressure?: number;
    noise?: number;
    rain?: number;
    wind_strength?: number;
    gust_strength?: number;
    timestamp: number;
  };
}

export interface NetatmoStation {
  id: string;
  name: string;
  type: string;
  city: string;
  country: string;
  wifi_status: string;
  indoor: {
    temperature?: number;
    humidity?: number;
    co2?: number;
    pressure?: number;
    noise?: number;
    timestamp: number;
  };
  modules: NetatmoModule[];
}

export interface NetatmoData {
  stations: NetatmoStation[];
  raw: unknown;
}

function parseStation(device: any): NetatmoStation {
  const dash = device.dashboard_data || {};
  const m = /(\d+\.\d+\.\d+)/.exec(device.station_name || "");
  return {
    id: device._id,
    name: m ? `BC1 — Room ${m[1]}` : "BC1 device",
    type: device.type,
    city: device.place?.city || "Unknown",
    country: device.place?.country || "",
    wifi_status:
      device.wifi_status <= 70 ? "Good" : device.wifi_status <= 85 ? "Medium" : "Low",
    indoor: {
      temperature: dash.Temperature,
      humidity: dash.Humidity,
      co2: dash.CO2,
      pressure: dash.Pressure,
      noise: dash.Noise,
      timestamp: dash.time_utc || 0,
    },
    modules: (device.modules || []).map((mod: any) => {
      const modDash = mod.dashboard_data || {};
      return {
        id: mod._id,
        name: mod.module_name || "Unnamed",
        type: mod.type,
        battery_percent: mod.battery_percent,
        data: {
          temperature: modDash.Temperature,
          humidity: modDash.Humidity,
          co2: modDash.CO2,
          pressure: modDash.Pressure,
          noise: modDash.Noise,
          rain: modDash.Rain,
          wind_strength: modDash.WindStrength,
          gust_strength: modDash.GustStrength,
          timestamp: modDash.time_utc || 0,
        },
      };
    }),
  };
}

export async function getStationsData(): Promise<NetatmoData> {
  const token = await getAccessToken();
  const headers = { Authorization: `Bearer ${token}`, Accept: "application/json" };

  // Weather stations and Home Coach devices (e.g., the BC1 Smart Indoor Air
  // Quality Monitor) use separate endpoints and scopes — whichever scope the
  // app holds determines which endpoints answer. Fetch both tolerantly and
  // merge; fail only if neither endpoint responds.
  const devices: any[] = [];
  let raw: unknown = {};
  let lastError = "";
  for (const [name, url] of [
    ["getstationsdata", STATIONS_URL],
    ["gethomecoachsdata", HOMECOACH_URL],
  ] as const) {
    try {
      const res = await fetch(url, { headers });
      const json = await res.json();
      if (res.ok) {
        devices.push(...(json.body?.devices || []));
        raw = json;
      } else {
        lastError = `${name} failed (${res.status}): ${JSON.stringify(json)}`;
      }
    } catch (err) {
      lastError = `${name} failed: ${err}`;
    }
  }

  if (devices.length === 0 && lastError) throw new Error(lastError);

  return {
    stations: devices.map(parseStation),
    raw,
  };
}

export async function getHomesData(): Promise<unknown> {
  const token = await getAccessToken();
  const res = await fetch(HOMES_URL, {
    headers: { Authorization: `Bearer ${token}`, Accept: "application/json" },
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`homesdata failed (${res.status}): ${text}`);
  }

  const json = await res.json();
  return json.body?.homes || [];
}
