import { NextRequest, NextResponse } from "next/server";
import { getPool } from "@/lib/db";
import { getSessionAccount, hasRole } from "@/lib/study-auth";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

// GET /api/energy?bc=BC1&month=2026-01&limit=500
// FM → own business case only; admin → any BC (default: all).
// Occupants → 403.
export async function GET(req: NextRequest) {
  const acc = await getSessionAccount();
  if (!acc) {
    return NextResponse.json({ error: "not authenticated" }, { status: 401 });
  }
  const isAdmin = hasRole(acc, "admin");
  const isFM = hasRole(acc, "facility_manager");
  if (!isAdmin && !isFM) {
    return NextResponse.json({ error: "access restricted" }, { status: 403 });
  }

  const url = new URL(req.url);
  const bcFilter = url.searchParams.get("bc") || "";
  const month = url.searchParams.get("month") || "";
  const limit = Math.min(Number(url.searchParams.get("limit")) || 500, 2000);

  const pool = getPool();
  const conds: string[] = [];
  const params: unknown[] = [];

  if (!isAdmin) {
    conds.push("e.bc_id = ?");
    params.push(acc.bc_id);
  } else if (bcFilter) {
    conds.push("bc.name = ?");
    params.push(bcFilter);
  }
  if (/^\d{4}-\d{2}$/.test(month)) {
    conds.push("e.month = ?");
    params.push(month);
  }

  const where = conds.length ? `WHERE ${conds.join(" AND ")}` : "";
  const [rows] = await pool.query(
    `SELECT e.id, bc.name AS bc, e.month, e.site_label, e.kwh, e.source,
            e.uploaded_by, e.updated_at
     FROM energy_readings e JOIN business_cases bc ON bc.id = e.bc_id
     ${where}
     ORDER BY e.month DESC, bc.name, e.site_label
     LIMIT ?`,
    [...params, limit]
  );
  return NextResponse.json({ readings: rows });
}

// POST /api/energy  { bc?: "BC1"|"BC4", month: "YYYY-MM",
//                     site_label: string, kwh: number }
// FM → own BC only (bc field ignored); admin → may target any BC.
export async function POST(req: NextRequest) {
  const acc = await getSessionAccount();
  if (!acc) {
    return NextResponse.json({ error: "not authenticated" }, { status: 401 });
  }
  const isAdmin = hasRole(acc, "admin");
  const isFM = hasRole(acc, "facility_manager");
  if (!isAdmin && !isFM) {
    return NextResponse.json({ error: "access restricted" }, { status: 403 });
  }

  let body: { bc?: string; month?: string; site_label?: string; kwh?: number };
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ error: "invalid JSON" }, { status: 400 });
  }

  const month = String(body.month || "");
  const siteLabel = String(body.site_label || "").trim();
  const kwh = Number(body.kwh);
  if (!/^\d{4}-\d{2}$/.test(month)) {
    return NextResponse.json({ error: "month must be YYYY-MM" }, { status: 400 });
  }
  if (!siteLabel || siteLabel.length > 128) {
    return NextResponse.json({ error: "site_label required (max 128 chars)" }, { status: 400 });
  }
  if (!Number.isFinite(kwh) || kwh < 0 || kwh > 1e9) {
    return NextResponse.json({ error: "kwh must be a number >= 0" }, { status: 400 });
  }

  const pool = getPool();
  let bcId = acc.bc_id;
  if (isAdmin && body.bc) {
    const [bcs] = await pool.query(
      "SELECT id FROM business_cases WHERE name = ?", [body.bc]
    ) as unknown as [Array<{ id: number }>, unknown];
    if (!bcs.length) {
      return NextResponse.json({ error: "unknown business case" }, { status: 400 });
    }
    bcId = bcs[0].id;
  }

  await pool.query(
    `INSERT INTO energy_readings (bc_id, month, site_label, kwh, uploaded_by)
     VALUES (?, ?, ?, ?, ?)
     ON DUPLICATE KEY UPDATE kwh = VALUES(kwh), uploaded_by = VALUES(uploaded_by)`,
    [bcId, month, siteLabel, kwh, acc.username]
  );
  return NextResponse.json({ ok: true });
}
