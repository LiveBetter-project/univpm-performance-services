import { NextResponse } from "next/server";
import { getDevices, get15MinAvgAirData, type AwairDataPoint } from "@/lib/awair";
import { requireAccount } from "@/lib/api-guard";
import { hasRole } from "@/lib/study-auth";

export const dynamic = "force-dynamic";
export const revalidate = 0;

interface HistoryCacheEntry {
  data: { [deviceUUID: string]: AwairDataPoint[] };
  expiry: number;
}

let historyCache: HistoryCacheEntry | null = null;
const CACHE_TTL = 60 * 60 * 1000;

export async function GET() {
  const auth = await requireAccount({ bcs: ["BC4"] });
  if (auth instanceof NextResponse) return auth;
  if (!hasRole(auth, "admin") && !hasRole(auth, "facility_manager") &&
      !auth.rooms.some(r => r.apartment === "v4_A")) {
    return NextResponse.json({ error: "access restricted" }, { status: 403 });
  }
  try {
    if (historyCache && Date.now() < historyCache.expiry) {
      return NextResponse.json({ devices: [], history: historyCache.data, cached: true });
    }

    const devices = await getDevices();
    const history: { [deviceUUID: string]: AwairDataPoint[] } = {};

    for (const device of devices) {
      const data = await get15MinAvgAirData(device.deviceType, device.deviceId, 672);
      history[device.deviceUUID] = data;
    }

    historyCache = { data: history, expiry: Date.now() + CACHE_TTL };
    return NextResponse.json({ devices, history, cached: false });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Unknown error";
    return NextResponse.json(
      { error: message, devices: [], history: {} },
      { status: 500 }
    );
  }
}
