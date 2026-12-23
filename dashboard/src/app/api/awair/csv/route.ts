import { NextResponse } from "next/server";
import { promises as fs } from "fs";
import path from "path";
import { requireAccount } from "@/lib/api-guard";
import { hasRole } from "@/lib/study-auth";

export const dynamic = "force-dynamic";

const CSV_FILE = path.join(process.cwd(), "data", "awair_log.csv");

export async function GET() {
  const auth = await requireAccount({ bcs: ["BC4"] });
  if (auth instanceof NextResponse) return auth;
  if (!hasRole(auth, "admin") && !hasRole(auth, "facility_manager") &&
      !auth.rooms.some(r => r.apartment === "v4_A")) {
    return NextResponse.json({ error: "access restricted" }, { status: 403 });
  }
  try {
    const content = await fs.readFile(CSV_FILE, "utf-8");
    return new Response(content, {
      headers: {
        "Content-Type": "text/csv",
        "Content-Disposition": "attachment; filename=awair_log.csv",
      },
    });
  } catch {
    return NextResponse.json(
      { error: "No CSV data found. Data is logged when the Awair page is visited." },
      { status: 404 }
    );
  }
}
