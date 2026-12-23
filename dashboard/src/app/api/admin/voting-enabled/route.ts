import { NextRequest, NextResponse } from "next/server";
import { getSessionAccount, hasRole } from "@/lib/study-auth";
import { isVotingEnabled, setSetting } from "@/lib/settings";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

// GET /api/admin/voting-enabled — admin only.
export async function GET() {
  const acc = await getSessionAccount();
  if (!acc) {
    return NextResponse.json({ error: "not authenticated" }, { status: 401 });
  }
  if (!hasRole(acc, "admin")) {
    return NextResponse.json({ error: "admin role required" }, { status: 403 });
  }
  return NextResponse.json({ voting_enabled: await isVotingEnabled() });
}

// POST /api/admin/voting-enabled { enabled: boolean } — admin only.
export async function POST(req: NextRequest) {
  const acc = await getSessionAccount();
  if (!acc) {
    return NextResponse.json({ error: "not authenticated" }, { status: 401 });
  }
  if (!hasRole(acc, "admin")) {
    return NextResponse.json({ error: "admin role required" }, { status: 403 });
  }

  let enabled: boolean;
  try {
    const body = await req.json();
    enabled = body?.enabled;
  } catch {
    return NextResponse.json({ error: "invalid JSON body" }, { status: 400 });
  }
  if (typeof enabled !== "boolean") {
    return NextResponse.json({ error: "enabled must be a boolean" }, { status: 400 });
  }

  await setSetting("voting_enabled", enabled ? "1" : "0");
  return NextResponse.json({ ok: true, voting_enabled: enabled });
}
