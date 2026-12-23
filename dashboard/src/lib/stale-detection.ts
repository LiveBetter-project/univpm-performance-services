import { readFile } from "node:fs/promises";
import { cetHour } from "@/lib/tz";

// Stale-sensor detection + honest fallback estimation.
// Server-side only — never import from client components.
//
// A site is "stale" when its latest reading is older than STALE_AFTER_SEC.
// Estimated fallbacks are the site's own median values for the same
// hour-of-day (CET/CEST) taken from the history arrays already present in the
// collector snapshot. Estimates are never mixed into real readings — they
// live in a separate `estimates` object next to an `estimated` flag.

export const STALE_AFTER_SEC = 30 * 60; // 30 minutes

export const SNAPSHOT_PATH =
  process.env.SENSORS_SNAPSHOT ||
  "/root/demo_LiveBetter/collector/live_sensors.json";

export interface SensorSample {
  ts_utc: number;
  temperature_c: number | null;
  humidity_pct: number | null;
  co2_ppm: number | null;
  tvoc_ppb: number | null;
  pm25_ugm3: number | null;
  pm10_ugm3: number | null;
  noise_db: number | null;
  pressure_hpa: number | null;
  [key: string]: unknown;
}

export interface SiteSnapshot {
  latest: SensorSample | null;
  history: SensorSample[];
  stale?: boolean;
  estimated?: boolean;
  estimates?: Record<string, number>;
}

// Indoor metrics eligible for hour-of-day median estimation.
export const ESTIMABLE_KEYS = [
  "temperature_c", "humidity_pct", "co2_ppm", "tvoc_ppb",
  "pm25_ugm3", "pm10_ugm3", "noise_db", "pressure_hpa",
] as const;

// Minimum same-hour samples required before a median is emitted.
const MIN_ESTIMATE_SAMPLES = 3;

export async function readSnapshot(): Promise<Record<string, unknown>> {
  const raw = await readFile(SNAPSHOT_PATH, "utf-8");
  return JSON.parse(raw) as Record<string, unknown>;
}

export function isStale(latest: SensorSample | null, nowSec: number): boolean {
  if (!latest || typeof latest.ts_utc !== "number") return false;
  return nowSec - latest.ts_utc > STALE_AFTER_SEC;
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2;
}

// Median per metric over history rows from the same hour-of-day as
// `nowSec`. Both pilot sites (BC1 Hungary, BC4 Spain) observe CET/CEST, so
// the hour is matched in Central European Time — see lib/tz.ts.
// Metrics with fewer than MIN_ESTIMATE_SAMPLES samples are omitted.
export function hourMedianEstimates(
  history: SensorSample[],
  nowSec: number
): Record<string, number> {
  const hour = cetHour(nowSec);
  const sameHour = history.filter(
    r => cetHour(r.ts_utc) === hour);
  const out: Record<string, number> = {};
  for (const key of ESTIMABLE_KEYS) {
    const vals = sameHour
      .map(r => r[key])
      .filter((v): v is number => typeof v === "number");
    if (vals.length >= MIN_ESTIMATE_SAMPLES) {
      out[key] = Math.round(median(vals) * 10) / 10;
    }
  }
  return out;
}

// Annotate every site entry in a live-sensors response with `stale` and,
// when possible, hour-of-day median `estimates` behind an `estimated` flag.
// Real readings in `latest`/`history` are never modified.
export function annotateSites(
  out: Record<string, unknown>,
  nowSec: number
): void {
  for (const [key, val] of Object.entries(out)) {
    if (key === "exported_at" || key === "devices") continue;
    const site = val as SiteSnapshot | undefined;
    if (!site || typeof site !== "object" || !("latest" in site)) continue;
    if (!isStale(site.latest, nowSec)) continue;
    site.stale = true;
    const estimates = hourMedianEstimates(site.history ?? [], nowSec);
    if (Object.keys(estimates).length > 0) {
      site.estimated = true;
      site.estimates = estimates;
    }
  }
}

// Sites in the snapshot whose latest reading is older than the stale
// threshold (site key + timestamp of the last reading).
export function staleSites(
  snapshot: Record<string, unknown>,
  nowSec: number
): { site: string; lastTs: number }[] {
  const out: { site: string; lastTs: number }[] = [];
  for (const [key, val] of Object.entries(snapshot)) {
    if (key === "exported_at" || key === "devices") continue;
    const site = val as SiteSnapshot | undefined;
    if (!site || typeof site !== "object" || !("latest" in site)) continue;
    if (isStale(site.latest, nowSec)) {
      out.push({ site: key, lastTs: site.latest!.ts_utc });
    }
  }
  return out;
}
