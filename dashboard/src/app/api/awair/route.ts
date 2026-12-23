import { NextResponse } from "next/server";
import { getAllAwairData } from "@/lib/awair";
import { requireAccount } from "@/lib/api-guard";
import { hasRole } from "@/lib/study-auth";

export const dynamic = "force-dynamic";
export const revalidate = 0;

// The Awair device is installed in BC4 apartment v4_A: BC4 staff (FM/admin)
// and v4_A occupants may read it; other accounts get 403.
export async function GET() {
  const auth = await requireAccount({ bcs: ["BC4"] });
  if (auth instanceof NextResponse) return auth;
  if (!hasRole(auth, "admin") && !hasRole(auth, "facility_manager") &&
      !auth.rooms.some(r => r.apartment === "v4_A")) {
    return NextResponse.json({ error: "access restricted" }, { status: 403 });
  }
  try {
    const data = await getAllAwairData();
    return NextResponse.json(data);
  } catch (err) {
    const message = err instanceof Error ? err.message : "Unknown error";
    return NextResponse.json(
      { error: message, devices: [], latest: {} },
      { status: 500 }
    );
  }
}
