import { NextResponse } from "next/server";
import { getPool } from "@/lib/db";
import { requireAccount } from "@/lib/api-guard";
import { buildSiteAccess, isMissingTable } from "@/lib/site-access";
import { readSnapshot, staleSites } from "@/lib/stale-detection";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

// GET /api/alerts — open + acknowledged alerts visible to the caller.
// Detection is lazy: each call computes currently-stale sites from the
// collector snapshot, opens alerts for newly stale sites (never duplicating
// an already open/acknowledged alert for the same site+type), and resolves
// alerts for sites that recovered. Fails soft with an empty list when the
// alerts table has not been migrated yet.
export async function GET() {
  const auth = await requireAccount();
  if (auth instanceof NextResponse) return auth;
  const acc = auth;

  const pool = getPool();

  try {
    // 1. Compute currently-stale sites (best effort — an unreadable
    //    snapshot must not hide already-stored alerts).
    const nowSec = Math.floor(Date.now() / 1000);
    let stale: { site: string; lastTs: number }[] = [];
    try {
      stale = staleSites(await readSnapshot(), nowSec);
    } catch {
      stale = [];
    }

    // 2. Sync sensor_stale alerts with reality.
    const [openRows] = await pool.query<any[]>(
      `SELECT id, site FROM alerts
       WHERE alert_type = 'sensor_stale' AND status IN ('open','acknowledged')`);
    const openBySite = new Map<string, any>(
      openRows.map(r => [r.site as string, r]));
    const staleKeys = new Set(stale.map(s => s.site));

    for (const s of stale) {
      if (openBySite.has(s.site)) continue;
      const ageMin = Math.round((nowSec - s.lastTs) / 60);
      const severity = ageMin > 360 ? "critical" : "warning";
      await pool.query(
        `INSERT INTO alerts (alert_type, severity, site, message)
         VALUES ('sensor_stale', ?, ?, ?)`,
        [severity, s.site,
          `No sensor reading for ${ageMin} minutes (site ${s.site}).`]);
    }
    for (const row of openRows) {
      if (!staleKeys.has(row.site)) {
        await pool.query(
          `UPDATE alerts SET status = 'resolved', resolved_at = NOW()
           WHERE id = ? AND status IN ('open','acknowledged')`,
          [row.id]);
      }
    }

    // 3. Return alerts visible to the caller (same scoping as live sensors).
    const allowed = await buildSiteAccess(acc);
    const [rows] = await pool.query<any[]>(
      `SELECT id, alert_type, severity, site, message, status,
              created_at, resolved_at
       FROM alerts
       WHERE status IN ('open','acknowledged')
       ORDER BY created_at DESC, id DESC
       LIMIT 200`);
    const alerts = rows.filter(r => allowed(r.site));
    return NextResponse.json({ alerts });
  } catch (err) {
    if (isMissingTable(err)) return NextResponse.json({ alerts: [] });
    return NextResponse.json(
      { error: `alerts unavailable: ${err}` },
      { status: 503 }
    );
  }
}
