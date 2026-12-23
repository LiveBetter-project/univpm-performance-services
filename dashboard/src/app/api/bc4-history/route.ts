import { NextRequest, NextResponse } from "next/server";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { requireAccount } from "@/lib/api-guard";
import { hasRole } from "@/lib/study-auth";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const DATA_DIR = path.join(process.cwd(), "data", "bc4");
const FILES: Record<string, string> = {
  sensors: "sensor_clean.csv",
  votes: "votes_bc4.csv",
};

// GET /api/bc4-history?type=sensors|votes
// BC4 accounts + admins only. Occupants receive rows filtered to their own
// apartment; facility managers and admins receive the full BC4 dataset.
export async function GET(req: NextRequest) {
  const auth = await requireAccount({ bcs: ["BC4"] });
  if (auth instanceof NextResponse) return auth;

  const type = new URL(req.url).searchParams.get("type") ?? "";
  const file = FILES[type];
  if (!file) {
    return NextResponse.json({ error: "unknown type" }, { status: 400 });
  }

  try {
    const csv = await readFile(path.join(DATA_DIR, file), "utf-8");
    if (hasRole(auth, "admin") || hasRole(auth, "facility_manager")) {
      return csvResponse(csv, file);
    }

    const apts = new Set(auth.rooms.map(r => r.apartment));
    const lines = csv.split("\n");
    const aptIdx = lines[0].split(",").indexOf("apartment");
    if (aptIdx < 0) return csvResponse(csv, file);
    const kept = lines.slice(1).filter(l => {
      if (!l.trim()) return true;
      return apts.has(l.split(",")[aptIdx]);
    });
    return csvResponse([lines[0], ...kept].join("\n"), file);
  } catch {
    return NextResponse.json({ error: "dataset unavailable" }, { status: 503 });
  }
}

function csvResponse(csv: string, file: string) {
  return new NextResponse(csv, {
    headers: {
      "Content-Type": "text/csv",
      "Content-Disposition": `attachment; filename=${file}`,
    },
  });
}
