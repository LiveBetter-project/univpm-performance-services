const BASE_URL = "https://developer-apis.awair.is/v1";

function authHeaders() {
  return {
    Authorization: `Bearer ${process.env.AWAIR_TOKEN}`,
    Accept: "application/json",
  };
}

export interface AwairDevice {
  name: string;
  deviceId: number;
  deviceType: string;
  deviceUUID: string;
  latitude: number;
  longitude: number;
  preference: string;
  locationName: string;
  roomType: string;
  spaceType: string;
  macAddress: string;
  timezone: string;
}

export interface AwairSensor {
  comp: string;
  value: number;
}

export interface AwairIndex {
  comp: string;
  value: number;
}

export interface AwairDataPoint {
  timestamp: string;
  score: number;
  sensors: AwairSensor[];
  indices: AwairIndex[];
}

export interface AwairLatestResponse {
  devices: AwairDevice[];
  latest: AwairDataPoint[];
}

export async function getDevices(): Promise<AwairDevice[]> {
  const res = await fetch(`${BASE_URL}/users/self/devices`, {
    headers: authHeaders(),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`getDevices failed (${res.status}): ${text}`);
  }
  const json = await res.json();
  return json.devices || [];
}

export async function getLatestAirData(
  deviceType: string,
  deviceId: number
): Promise<AwairDataPoint[]> {
  const res = await fetch(
    `${BASE_URL}/users/self/devices/${deviceType}/${deviceId}/air-data/latest`,
    { headers: authHeaders() }
  );
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`getLatestAirData failed (${res.status}): ${text}`);
  }
  const json = await res.json();
  return json.data || [];
}

export async function get5MinAvgAirData(
  deviceType: string,
  deviceId: number,
  limit = 288
): Promise<AwairDataPoint[]> {
  const res = await fetch(
    `${BASE_URL}/users/self/devices/${deviceType}/${deviceId}/air-data/5-min-avg?limit=${limit}&desc=true`,
    { headers: authHeaders() }
  );
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`get5MinAvgAirData failed (${res.status}): ${text}`);
  }
  const json = await res.json();
  return json.data || [];
}

export async function get15MinAvgAirData(
  deviceType: string,
  deviceId: number,
  _limit = 672
): Promise<AwairDataPoint[]> {
  const to = new Date();
  const from = new Date(to.getTime() - 7 * 24 * 60 * 60 * 1000);
  const fromStr = from.toISOString();
  const toStr = to.toISOString();
  const res = await fetch(
    `${BASE_URL}/users/self/devices/${deviceType}/${deviceId}/air-data/15-min-avg?from=${fromStr}&to=${toStr}`,
    { headers: authHeaders() }
  );
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`get15MinAvgAirData failed (${res.status}): ${text}`);
  }
  const json = await res.json();
  return json.data || [];
}

export interface AwairFullData {
  devices: AwairDevice[];
  latest: { [deviceUUID: string]: AwairDataPoint[] };
}

export async function getAllAwairData(): Promise<AwairFullData> {
  const devices = await getDevices();
  const latest: { [deviceUUID: string]: AwairDataPoint[] } = {};

  for (const device of devices) {
    const data = await getLatestAirData(device.deviceType, device.deviceId);
    latest[device.deviceUUID] = data;
  }

  return { devices, latest };
}
