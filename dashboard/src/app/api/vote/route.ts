import { NextRequest, NextResponse } from "next/server";
import { getPool } from "@/lib/db";
import { getSessionAccount, hasRole } from "@/lib/study-auth";
import { rateLimit } from "@/lib/ratelimit";
import { isVotingEnabled } from "@/lib/settings";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const SCALE_7 = [-3, -2, -1, 0, 1, 2, 3];
const COMMENT_MAX = 2000;

interface VoteBody {
  room_id?: number;
  thermal?: number;
  visual?: number;
  acoustic?: number;
  air_quality?: number;
  general?: number;
  comment?: string;
}

function inScale7(v: unknown): v is number {
  return typeof v === "number" && SCALE_7.includes(v);
}
function inGeneral(v: unknown): v is number {
  return typeof v === "number" && Number.isInteger(v) && v >= 0 && v <= 10;
}

export async function POST(req: NextRequest) {
  const acc = await getSessionAccount();
  if (!acc) {
    return NextResponse.json({ error: "not authenticated" }, { status: 401 });
  }
  // FM-only accounts cannot vote; dual-role accounts vote as occupant.
  if (!hasRole(acc, "occupant")) {
    return NextResponse.json({ error: "voting requires the occupant role" }, { status: 403 });
  }
  if (!rateLimit(`vote:${acc.id}`, 30, 60 * 60 * 1000)) {
    return NextResponse.json({ error: "vote rate limit reached" }, { status: 429 });
  }
  if (!(await isVotingEnabled())) {
    return NextResponse.json(
      { error: "Voting is currently paused by the study administrators" },
      { status: 403 });
  }

  let body: VoteBody;
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ error: "invalid JSON body" }, { status: 400 });
  }

  const comment = typeof body.comment === "string" ? body.comment.trim() : "";
  if (!comment || comment.length > COMMENT_MAX) {
    return NextResponse.json(
      { error: `comment is required (1–${COMMENT_MAX} chars)` }, { status: 400 });
  }
  if (!inScale7(body.thermal) || !inScale7(body.visual) ||
      !inScale7(body.acoustic) || !inScale7(body.air_quality) ||
      !inGeneral(body.general)) {
    return NextResponse.json({ error: "invalid rating values" }, { status: 400 });
  }

  // Resolve room server-side: occupant must vote for one of THEIR rooms.
  let roomId: number;
  if (acc.rooms.length === 1) {
    roomId = acc.rooms[0].id;
  } else {
    const requested = Number(body.room_id);
    const allowed = acc.rooms.some(r => r.id === requested);
    if (!allowed) {
      return NextResponse.json(
        { error: "room_id must be one of your assigned rooms" }, { status: 403 });
    }
    roomId = requested;
  }

  const pool = getPool();
  const [meta] = await pool.query<any[]>(
    `SELECT bc.name AS bc, ap.name AS apartment, r.name AS room
     FROM rooms r
     JOIN apartments ap ON ap.id = r.apartment_id
     JOIN business_cases bc ON bc.id = ap.business_case_id
     WHERE r.id = ?`,
    [roomId]);
  if (!meta[0]) {
    return NextResponse.json({ error: "unknown room" }, { status: 400 });
  }

  await pool.query(
    `INSERT INTO votes
       (business_case, apartment, room, room_id, account_id,
        thermal, visual, acoustic, air_quality, general, comment, legacy)
     VALUES (?,?,?,?,?,?,?,?,?,?,?,0)`,
    [meta[0].bc, meta[0].apartment, meta[0].room, roomId, acc.id,
     body.thermal, body.visual, body.acoustic, body.air_quality,
     body.general, comment]);

  // Disclosed behaviour tracking — best-effort, never blocks the vote.
  pool.query(
    `INSERT INTO user_events (account_id, event_type, page, metadata)
     VALUES (?,?,?,?)`,
    [acc.id, "vote_submit", "/vote", JSON.stringify({ room_id: roomId })])
    .catch(() => {});

  return NextResponse.json({ ok: true });
}
