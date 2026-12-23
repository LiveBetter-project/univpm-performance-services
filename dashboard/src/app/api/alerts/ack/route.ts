import { NextRequest, NextResponse } from "next/server";
import { getPool } from "@/lib/db";
import { requireAccount } from "@/lib/api-guard";
import { buildSiteAccess, isMissingTable } from "@/lib/site-access";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

// POST /api/alerts/ack — body: { id: number }
// Marks an open alert as acknowledged. The caller must be allowed to see
// the alert's site (same scoping as the sensor routes).
export async function POST(req: NextRequest) {
  const auth = await requireAccount();
  if (auth instanceof NextResponse) return auth;
  const acc = auth;

  let id: number;
  try {
    const body = await req.json();
    id = Number(body?.id);
  } catch {
    return NextResponse.json({ error: "invalid body" }, { status: 400 });
  }
  if (!Number.isInteger(id) || id <= 0) {
    return NextResponse.json({ error: "invalid alert id" }, { status: 400 });
  }

  const pool = getPool();
  try {
    const [rows] = await pool.query<any[]>(
      "SELECT id, site, status FROM alerts WHERE id = ?", [id]);
    const alert = rows[0];
    if (!alert) {
      return NextResponse.json({ error: "alert not found" }, { status: 404 });
    }

    const allowed = await buildSiteAccess(acc);
    if (!allowed(alert.site)) {
      return NextResponse.json({ error: "no access" }, { status: 403 });
    }

    if (alert.status === "open") {
      await pool.query(
        "UPDATE alerts SET status = 'acknowledged' WHERE id = ? AND status = 'open'",
        [id]);
    }
    return NextResponse.json({ ok: true });
  } catch (err) {
    if (isMissingTable(err)) {
      return NextResponse.json({ error: "alert not found" }, { status: 404 });
    }
    return NextResponse.json(
      { error: `alerts unavailable: ${err}` },
      { status: 503 }
    );
  }
}
