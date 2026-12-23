import { NextRequest, NextResponse } from "next/server";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { requireAccount } from "@/lib/api-guard";
import { hasRole } from "@/lib/study-auth";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const DATA_DIR = path.join(process.cwd(), "data", "bc1");
const FILES = new Set([
  "electricity_daily.csv",
  "temperature_daily.csv",
  "meter_metadata.csv",
]);

// GET /api/bc1-data?file=<name> — building-level BC1 energy/climate data.
// Restricted to BC1 facility staff (FM) and admins; occupants and BC4
// accounts get 403.
export async function GET(req: NextRequest) {
  const auth = await requireAccount();
  if (auth instanceof NextResponse) return auth;
  const isStaff = hasRole(auth, "admin") ||
    (hasRole(auth, "facility_manager") && auth.bc === "BC1");
  if (!isStaff) {
    return NextResponse.json({ error: "access restricted" }, { status: 403 });
  }

  const file = new URL(req.url).searchParams.get("file") ?? "";
  if (!FILES.has(file)) {
    return NextResponse.json({ error: "unknown file" }, { status: 400 });
  }
  try {
    const csv = await readFile(path.join(DATA_DIR, file), "utf-8");
    return new NextResponse(csv, {
      headers: {
        "Content-Type": "text/csv",
        "Content-Disposition": `attachment; filename=${file}`,
      },
    });
  } catch {
    return NextResponse.json({ error: "dataset unavailable" }, { status: 503 });
  }
}
