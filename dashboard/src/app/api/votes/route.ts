import { NextRequest, NextResponse } from "next/server";
import { getPool } from "@/lib/db";
import { getSessionAccount, hasRole } from "@/lib/study-auth";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

// GET /api/votes?room_id=N&limit=200
// occupant  → only their own votes
// FM/admin  → all votes (incl. legacy rows with account_id NULL)
export async function GET(req: NextRequest) {
  const acc = await getSessionAccount();
  if (!acc) {
    return NextResponse.json({ error: "not authenticated" }, { status: 401 });
  }
  const canSeeAll = hasRole(acc, "facility_manager") || hasRole(acc, "admin");
  const isOccupant = hasRole(acc, "occupant");
  if (!canSeeAll && !isOccupant) {
    return NextResponse.json({ error: "no access" }, { status: 403 });
  }

  const url = new URL(req.url);
  const roomId = Number(url.searchParams.get("room_id"));
  const limit = Math.min(Number(url.searchParams.get("limit")) || 200, 1000);

  const pool = getPool();
  const conds: string[] = [];
  const params: unknown[] = [];

  if (!canSeeAll) {
    conds.push("v.account_id = ?");
    params.push(acc.id);
  } else {
    // FM sees only their own business case; admin sees everything.
    if (!hasRole(acc, "admin")) {
      conds.push("v.business_case = ?");
      params.push(acc.bc);
    }
    if (Number.isInteger(roomId) && roomId > 0) {
      conds.push("v.room_id = ?");
      params.push(roomId);
    }
  }
  const where = conds.length ? `WHERE ${conds.join(" AND ")}` : "";

  const [rows] = await pool.query<any[]>(
    `SELECT v.id, v.business_case, v.apartment, v.room, v.room_id,
            v.account_id, a.display_name AS voter, a.participant_no,
            v.thermal, v.visual, v.acoustic, v.air_quality, v.general,
            v.comment, v.legacy, v.created_at
     FROM votes v
     LEFT JOIN accounts a ON a.id = v.account_id
     ${where}
     ORDER BY v.created_at DESC, v.id DESC
     LIMIT ?`,
    [...params, limit]);

  const scope = !canSeeAll ? "mine" : hasRole(acc, "admin") ? "all" : "bc";
  return NextResponse.json({ votes: rows, scope });
}
