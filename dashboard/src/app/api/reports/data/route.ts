import { NextRequest, NextResponse } from "next/server";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { getPool } from "@/lib/db";
import { requireAccount } from "@/lib/api-guard";
import { hasRole } from "@/lib/study-auth";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const BC4_SENSOR_CSV = path.join(process.cwd(), "data", "bc4", "sensor_clean.csv");

// GET /api/reports/data?bc=BC4&from=YYYY-MM-DD&to=YYYY-MM-DD
// Staff only (facility_manager / admin). FM is always scoped to their own
// business case; admins may request either BC. `to` is inclusive.
// Aggregates comfort votes from MySQL and, for BC4, the sensor history CSV.
// Min/max/mean are always computed over ALL rows in the period, never over
// the downsampled chart series.
export async function GET(req: NextRequest) {
  const auth = await requireAccount();
  if (auth instanceof NextResponse) return auth;
  if (!hasRole(auth, "facility_manager") && !hasRole(auth, "admin")) {
    return NextResponse.json({ error: "staff only" }, { status: 403 });
  }

  const url = new URL(req.url);
  const from = url.searchParams.get("from") ?? "";
  const to = url.searchParams.get("to") ?? "";
  if (!/^\d{4}-\d{2}-\d{2}$/.test(from) || !/^\d{4}-\d{2}-\d{2}$/.test(to) || from > to) {
    return NextResponse.json({ error: "invalid from/to dates" }, { status: 400 });
  }

  let bc = auth.bc;
  if (hasRole(auth, "admin")) {
    const reqBc = url.searchParams.get("bc");
    if (reqBc === "BC1" || reqBc === "BC4") bc = reqBc;
  }

  // --- Votes (MySQL) ---
  // created_at is a MySQL TIMESTAMP; compare against inclusive day bounds.
  const pool = getPool();
  const [voteRows] = await pool.query<any[]>(
    `SELECT thermal, visual, acoustic, air_quality, general
     FROM votes
     WHERE business_case = ? AND created_at >= ? AND created_at < DATE_ADD(?, INTERVAL 1 DAY)`,
    [bc, from, to]
  );

  const domainKeys = ["thermal", "visual", "acoustic", "air_quality", "general"] as const;
  const domains: Record<string, { avg: number | null; n: number }> = {};
  const distribution: Record<string, number> = {};
  for (let v = -3; v <= 3; v++) distribution[String(v)] = 0;
  for (const key of domainKeys) {
    let sum = 0, n = 0;
    for (const row of voteRows) {
      const val = row[key];
      if (typeof val === "number" && !isNaN(val)) { sum += val; n++; }
      if (key === "general" && typeof val === "number" && val >= -3 && val <= 3) {
        distribution[String(val)]++;
      }
    }
    domains[key] = { avg: n > 0 ? sum / n : null, n };
  }

  // --- Sensors ---
  // BC4: parse the cleaned history CSV and filter by period. Timestamps are
  // naive "YYYY-MM-DD HH:mm:ss" strings — lexicographic comparison is safe
  // for this fixed format. BC1: live-only (Netatmo snapshot), no history.
  let sensors: unknown = null;
  let sensorNote: string | null = null;

  if (bc === "BC4") {
    try {
      const csv = await readFile(BC4_SENSOR_CSV, "utf-8");
      const lines = csv.split("\n");
      const header = lines[0].split(",");
      const iTs = header.indexOf("timestamp");
      const iTemp = header.indexOf("temp_c");
      const iRh = header.indexOf("rh_pct");
      const iCo2 = header.indexOf("co2_ppm");
      // Inclusive day range as naive datetime bounds.
      const lo = `${from} 00:00:00`;
      const hi = `${to} 23:59:59`;

      const temp = new Stat(), rh = new Stat(), co2 = new Stat();
      const byDay = new Map<string, { sum: number; n: number }>();
      let rowsInPeriod = 0;

      for (let i = 1; i < lines.length; i++) {
        const line = lines[i];
        if (!line.trim()) continue;
        const cols = line.split(",");
        const ts = cols[iTs];
        if (!ts || ts < lo || ts > hi) continue;
        rowsInPeriod++;
        const t = parseFloat(cols[iTemp]);
        if (!isNaN(t)) {
          temp.add(t);
          const day = ts.slice(0, 10);
          const agg = byDay.get(day) ?? { sum: 0, n: 0 };
          agg.sum += t; agg.n++;
          byDay.set(day, agg);
        }
        const h = parseFloat(cols[iRh]);
        if (!isNaN(h)) rh.add(h);
        const c = parseFloat(cols[iCo2]);
        if (!isNaN(c)) co2.add(c);
      }

      const timeline = [...byDay.entries()]
        .sort((a, b) => (a[0] < b[0] ? -1 : 1))
        .map(([day, agg]) => ({ day, temp: round2(agg.sum / agg.n) }));

      sensors = {
        rows: rowsInPeriod,
        temp: temp.result(),
        rh: rh.result(),
        co2: co2.result(),
        timeline,
      };
    } catch {
      sensorNote = "sensor dataset unavailable";
    }
  } else {
    // BC1: only live Netatmo readings exist — no queryable indoor history.
    sensorNote = "bc1_live_only";
  }

  return NextResponse.json({
    bc,
    from,
    to,
    generatedAt: new Date().toISOString(),
    votes: { count: voteRows.length, domains, distribution },
    sensors,
    sensorNote,
  });
}

class Stat {
  sum = 0;
  n = 0;
  min = Infinity;
  max = -Infinity;
  add(v: number) {
    this.sum += v;
    this.n++;
    if (v < this.min) this.min = v;
    if (v > this.max) this.max = v;
  }
  result() {
    if (this.n === 0) return null;
    return { avg: round2(this.sum / this.n), min: round2(this.min), max: round2(this.max), n: this.n };
  }
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}
