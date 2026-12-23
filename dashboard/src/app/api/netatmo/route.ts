import { NextResponse } from "next/server";
import { getStationsData } from "@/lib/netatmo";
import { requireAccount } from "@/lib/api-guard";
import { hasRole } from "@/lib/study-auth";

export const dynamic = "force-dynamic";
export const revalidate = 0;

// Returns all BC1 stations — restrict to BC1 staff (FM/admin). Per-room
// filtering for occupants is not implemented on this endpoint.
export async function GET() {
  const auth = await requireAccount();
  if (auth instanceof NextResponse) return auth;
  const isBc1Staff = hasRole(auth, "admin") ||
    (hasRole(auth, "facility_manager") && auth.bc === "BC1");
  if (!isBc1Staff) {
    return NextResponse.json({ error: "restricted to BC1 facility staff" }, { status: 403 });
  }
  try {
    const data = await getStationsData();
    return NextResponse.json(data);
  } catch (err) {
    const message = err instanceof Error ? err.message : "Unknown error";
    return NextResponse.json({ error: message, stations: [] }, { status: 500 });
  }
}
