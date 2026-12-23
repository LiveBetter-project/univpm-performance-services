import { NextRequest, NextResponse } from "next/server";
import { getPool } from "@/lib/db";
import { getSessionAccount } from "@/lib/study-auth";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const EVENT_TYPES = new Set(["login", "page_view", "click", "vote_submit"]);
const PAGE_MAX = 255;
const METADATA_MAX = 4000;

// POST /api/events — disclosed behaviour tracking (participant guide).
// Any authenticated study account may record events. Tracking must never
// break the app: every failure after auth still returns 204.
export async function POST(req: NextRequest) {
  const acc = await getSessionAccount();
  if (!acc) {
    return NextResponse.json({ error: "not authenticated" }, { status: 401 });
  }

  try {
    const body = await req.json();

    const eventType = String(body?.event_type ?? "");
    if (!EVENT_TYPES.has(eventType)) return new NextResponse(null, { status: 204 });

    const page = typeof body?.page === "string" && body.page
      ? body.page.slice(0, PAGE_MAX)
      : null;

    const dur = Number(body?.duration_ms);
    const durationMs = Number.isFinite(dur) && dur >= 0 && dur < 24 * 60 * 60 * 1000
      ? Math.round(dur)
      : null;

    let metadata: string | null = null;
    if (body?.metadata && typeof body.metadata === "object") {
      const s = JSON.stringify(body.metadata);
      if (s.length <= METADATA_MAX) metadata = s;
    }

    const pool = getPool();
    await pool.query(
      `INSERT INTO user_events (account_id, event_type, page, duration_ms, metadata)
       VALUES (?,?,?,?,?)`,
      [acc.id, eventType, page, durationMs, metadata]);
  } catch {
    // Swallow — tracking is best-effort by design.
  }
  return new NextResponse(null, { status: 204 });
}
