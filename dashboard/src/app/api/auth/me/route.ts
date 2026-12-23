import { NextResponse } from "next/server";
import { getSessionAccount } from "@/lib/study-auth";
import { isVotingEnabled } from "@/lib/settings";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

export async function GET() {
  const acc = await getSessionAccount();
  if (!acc) return NextResponse.json({ error: "not authenticated" }, { status: 401 });
  return NextResponse.json({
    id: acc.id,
    username: acc.username,
    display_name: acc.display_name,
    bc: acc.bc,
    participant_no: acc.participant_no,
    roles: acc.roles,
    rooms: acc.rooms,
    voting_enabled: await isVotingEnabled(),
  });
}
