import { NextResponse } from "next/server";
import { getSessionAccount, hasRole, type SessionAccount } from "./study-auth";

// Guard for study-scoped API routes.
// - No session            → 401
// - Session, wrong BC     → 403 (admins bypass the BC check)
// - bcs omitted           → any authenticated study account passes
export async function requireAccount(
  opts: { bcs?: string[] } = {}
): Promise<SessionAccount | NextResponse> {
  const acc = await getSessionAccount();
  if (!acc) {
    return NextResponse.json({ error: "not authenticated" }, { status: 401 });
  }
  if (
    opts.bcs &&
    !hasRole(acc, "admin") &&
    !opts.bcs.includes(acc.bc)
  ) {
    return NextResponse.json(
      { error: `access restricted to ${opts.bcs.join(" / ")}` },
      { status: 403 }
    );
  }
  return acc;
}
